"""Background services: input scanning, live zone preview, analysis runs, exports. Everything that touches an
MDAnalysis Universe happens off the GUI thread, with its own Universe (they are not thread safe)."""
from __future__ import annotations

import json
import os
import threading
import traceback
import warnings
from typing import Callable, Dict, List, Optional, Tuple, TypedDict

import numpy as np
from PyQt6 import QtCore

from engine.models import ProjectConfig, SolventConfig


class LoadCancelledError(Exception):
    """Raised internally when a background Universe load/scan is cancelled."""


class ScenePayload(TypedDict, total=False):
    token: int
    ok: bool
    error: str
    trace: str
    frame: int
    time_ps: float
    solute_xyz: np.ndarray
    solute_roles: np.ndarray
    solvent_xyz: np.ndarray
    solvent_h: Optional[np.ndarray]
    solvent_state: np.ndarray
    solvent_labels: List[str]
    solvent_resindex: np.ndarray
    box: Optional[np.ndarray]
    center: np.ndarray
    n_in_zone: int
    n_solvent_total: int
    n_entered: int
    n_left: int
    n_anchor: int
    total_solute_atoms: int
    shown_solute_atoms: int
    total_solvent_molecules: int
    shown_solvent_molecules: int
    is_subsampled: bool


# ------------------------------------------------------------------------------------------------ scanning
def _guess_probe(species: List[dict]) -> str:
    picked: List[str] = []
    for sp in species:
        if sp["kind"] != "water":
            continue
        upper_to_raw: Dict[str, str] = {}
        for raw in sp["atom_names"]:
            upper_to_raw.setdefault(str(raw).upper(), str(raw))
        chosen: Optional[str] = None
        for cand in ("OW", "OH2", "O", "OW1", "OH"):
            if cand in upper_to_raw:
                chosen = upper_to_raw[cand]
                break
        if chosen is None:
            for up, raw in upper_to_raw.items():
                if up.startswith("O"):
                    chosen = raw
                    break
        if chosen is not None and chosen not in picked:
            picked.append(chosen)
    if picked:
        return "name " + " ".join(picked)
    return "name O OW OH2"


def describe_open_error(exc: Exception, topology: str, trajectory: Optional[str]) -> str:
    """A message a researcher can act on (MDAnalysis errors are often empty or cryptic)."""
    msg = str(exc).strip()
    low = msg.lower()
    names = os.path.basename(topology) + (f" + {os.path.basename(trajectory)}" if trajectory else "")
    if "number of atoms" in low or "atoms in" in low and "!=" in low:
        return f"The trajectory and the topology do not describe the same system ({msg}). Use the topology the trajectory was written from."
    if isinstance(exc, (FileNotFoundError, IsADirectoryError)):
        return msg or f"File not found: {names}"
    ext = os.path.splitext(topology)[1] or "file"
    vague = not msg or isinstance(exc, (StopIteration, EOFError, IndexError, UnicodeDecodeError, KeyError))
    why = (f"the file is empty, truncated or not a valid {ext} file" if vague else msg)
    return (f"Could not read {names}: {why}. Supported topologies: .gro .pdb .psf .prmtop/.parm7 .tpr .mol2 .xyz; "
            "trajectories: .xtc .trr .dcd .nc .crd .trj .lammpstrj.")


def open_universe(topology: str, trajectory: Optional[str]):
    import MDAnalysis as mda

    try:
        return mda.Universe(topology, trajectory) if trajectory else mda.Universe(topology)
    except Exception as exc:
        raise ValueError(describe_open_error(exc, topology, trajectory)) from exc


def _summarize_universe(
    u,
    topology: str,
    trajectory: Optional[str],
    progress: Optional[Callable[[int, int, str], None]] = None,
    cancel: Optional[Callable[[], bool]] = None,
) -> Dict[str, object]:
    from engine.periodic import box_from_dimensions
    from engine.solvent import detect_solvent_species
    from engine.timing import SOURCE_ASSUMED, assess_timing, detect_time_source

    if cancel and cancel():
        raise LoadCancelledError()
    if progress:
        progress(2, 4, "Reading trajectory timing…")
    n_atoms, n_frames = len(u.atoms), len(u.trajectory)
    ts0 = u.trajectory[0]
    box = box_from_dimensions(ts0.dimensions)
    source = detect_time_source(u)
    idx = sorted(set(list(range(min(n_frames, 60))) + [n_frames - 1])) if n_frames > 1 else [0]
    times: List[float] = []
    for k, i in enumerate(idx):
        if k % 10 == 0 and cancel and cancel():
            raise LoadCancelledError()
        times.append(float(u.trajectory[i].time))
    timing = assess_timing(idx, times, source)
    u.trajectory[0]
    if cancel and cancel():
        raise LoadCancelledError()
    if progress:
        progress(3, 4, "Detecting solvent & solute components…")
    species = detect_solvent_species(u)
    water_names = [s["resname"] for s in species if s["kind"] == "water"]
    ion_names = [s["resname"] for s in species if s["kind"] == "ion"]
    comps: List[Dict[str, object]] = []
    n_prot = len(u.select_atoms("protein"))
    if n_prot:
        comps.append({"label": "Protein", "selection": "protein", "n_atoms": n_prot, "kind": "protein"})
    try:
        n_nuc = len(u.select_atoms("nucleic"))
    except Exception:
        n_nuc = 0
    if n_nuc:
        comps.append({"label": "Nucleic acid", "selection": "nucleic", "n_atoms": n_nuc, "kind": "nucleic"})
    prot_names = set(u.select_atoms("protein").residues.resnames) if n_prot else set()
    for sp in species:
        if sp["kind"] == "water":
            continue
        name = sp["resname"]
        if sp["kind"] == "ion":
            comps.append({"label": f"Ion {name}", "selection": f"resname {name}", "n_atoms": sp["n_residues"], "kind": "ion"})
        elif sp["n_residues"] <= 40 and sp["atoms_per_residue"] >= 3 and name not in {"ACE", "NME", "NMA"}:
            if name not in prot_names:
                comps.append({"label": f"{name} ({sp['n_residues']}×{sp['atoms_per_residue']} atoms)", "selection": f"resname {name}",
                              "n_atoms": sp["n_residues"] * sp["atoms_per_residue"], "kind": "ligand"})
    notes: List[str] = []
    if box is None:
        notes.append("No periodic box in the inputs: distances will not be periodic.")
    if not water_names:
        notes.append("No water-like residues were found: set the solvent manually (Advanced).")
    if cancel and cancel():
        raise LoadCancelledError()
    if progress:
        progress(4, 4, "Preparing preview…")
    return {
        "topology": topology, "trajectory": trajectory, "n_atoms": n_atoms, "n_frames": n_frames,
        "box": None if box is None else [float(x) for x in box.dims],
        "min_image_limit": None if box is None else float(box.min_image_limit),
        "timing": timing.to_dict(), "time_source": source, "time_assumed": source == SOURCE_ASSUMED,
        "species": species, "water_resnames": water_names, "ion_resnames": ion_names,
        "probe_selection": _guess_probe(species), "components": comps, "notes": notes,
    }


def scan_inputs(topology: str, trajectory: Optional[str]) -> Dict[str, object]:
    """Open the inputs and summarise everything the first screen needs. Raises with a readable message."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if not os.path.isfile(topology):
            raise FileNotFoundError(f"Topology not found: {topology}")
        if trajectory and not os.path.isfile(trajectory):
            raise FileNotFoundError(f"Trajectory not found: {trajectory}")
        u = open_universe(topology, trajectory)
        return _summarize_universe(u, topology, trajectory)


def place_near_anchors(anchor_pos: np.ndarray, anchor_disp: np.ndarray, probe_pos: np.ndarray, box, radius: float, cap: int = 4000):
    """Pick the solvent to draw: every molecule within ``radius`` of *any* anchor atom (minimum image), each placed next to the
    anchor atom it is nearest to, so a shell stays whole wherever the anchor sits in the periodic cell. Returns
    ``(selected probe indices, displayed positions for all probes (NaN where not shown), distance to the nearest anchor)``."""
    from MDAnalysis.lib import distances

    from engine.periodic import minimum_image

    dims = None if box is None else np.asarray(box.dims, dtype=np.float32)
    pairs, d = distances.capped_distance(np.asarray(anchor_pos, np.float32), np.asarray(probe_pos, np.float32), max_cutoff=float(radius),
                                         box=dims, return_distances=True)
    shown = np.full((len(probe_pos), 3), np.nan)
    dist = np.full(len(probe_pos), np.inf)
    if len(pairs) == 0:
        return np.empty(0, np.int64), shown, dist
    order = np.lexsort((d, pairs[:, 1]))
    pj, ai, dd = pairs[order, 1], pairs[order, 0], np.asarray(d)[order]
    first = np.concatenate([[True], pj[1:] != pj[:-1]])
    pj, ai, dd = pj[first], ai[first], dd[first]
    vec = np.asarray(probe_pos, np.float64)[pj] - np.asarray(anchor_pos, np.float64)[ai]
    if box is not None:
        vec = minimum_image(vec, box)
    shown[pj] = np.asarray(anchor_disp, np.float64)[ai] + vec
    dist[pj] = dd
    sel = pj if len(pj) <= cap else pj[np.argsort(dd)[:cap]]
    return np.sort(sel), shown, dist


# ------------------------------------------------------------------------------------------------ preview
class PreviewWorker(QtCore.QObject):
    loaded = QtCore.pyqtSignal(object)
    loadFailed = QtCore.pyqtSignal(str)
    loadResult = QtCore.pyqtSignal(int, object)
    loadError = QtCore.pyqtSignal(int, str)
    loadCancelled = QtCore.pyqtSignal(int)
    loadProgress = QtCore.pyqtSignal(int, int, int, str)
    sceneReady = QtCore.pyqtSignal(object)
    curveReady = QtCore.pyqtSignal(object)
    selectionInfo = QtCore.pyqtSignal(object)
    stepDone = QtCore.pyqtSignal()

    def __init__(self, latest: Dict[str, int]):
        super().__init__()
        self._u = None
        self._loaded_key = None
        self._latest = latest
        self._cache_key = None
        self._solvent = None
        self._sel_cache: Dict[str, object] = {}
        self._cancel_lock = threading.Lock()

    def _is_cancelled(
        self,
        kind: str,
        tok: int,
        cancel_ev: Optional[threading.Event] = None,
        legacy: bool = False,
    ) -> bool:
        return bool((cancel_ev is not None and cancel_ev.is_set()) or (not legacy and self._latest.get(kind) != tok))

    # --------------------------------------------------------------------------------------- load
    @QtCore.pyqtSlot(str, object)
    def load(self, topology: str, trajectory) -> None:
        tok = int(self._latest.get("load", 0))
        self.load_request({"token": tok, "topology": topology, "trajectory": trajectory, "cancel": threading.Event(), "_legacy": True})

    @QtCore.pyqtSlot(object)
    def load_request(self, req: dict) -> None:
        tok = int(req.get("token", 0))
        topology = str(req["topology"])
        trajectory = req.get("trajectory")
        cancel_ev = req.get("cancel")
        legacy = bool(req.get("_legacy", False))

        def _is_cancelled() -> bool:
            return self._is_cancelled("load", tok, cancel_ev=cancel_ev, legacy=legacy)

        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                if not os.path.isfile(topology):
                    raise FileNotFoundError(f"Topology not found: {topology}")
                if trajectory and not os.path.isfile(trajectory):
                    raise FileNotFoundError(f"Trajectory not found: {trajectory}")
                if _is_cancelled():
                    raise LoadCancelledError()
                self.loadProgress.emit(tok, 1, 4, "Opening topology & trajectory…")
                u = open_universe(topology, trajectory)
                if _is_cancelled():
                    raise LoadCancelledError()
                summary = _summarize_universe(
                    u,
                    topology,
                    trajectory,
                    progress=lambda c, t, m: self.loadProgress.emit(tok, int(c), int(t), str(m)),
                    cancel=_is_cancelled,
                )
            with self._cancel_lock:
                if _is_cancelled():
                    raise LoadCancelledError()
                self._u = u
                self._loaded_key = (topology, trajectory)
                self._cache_key, self._solvent, self._sel_cache = None, None, {}
            self.loadResult.emit(tok, summary)
            if legacy:
                self.loaded.emit(summary)
        except LoadCancelledError:
            self.loadCancelled.emit(tok)
        except Exception as exc:
            if _is_cancelled():
                self.loadCancelled.emit(tok)
            else:
                msg = str(exc) or f"{type(exc).__name__} while reading the files"
                self.loadError.emit(tok, msg)
                if legacy:
                    self.loadFailed.emit(msg)
        finally:
            self.stepDone.emit()

    # --------------------------------------------------------------------------------------- helpers
    def _get_solvent(self, solvent_cfg: dict):
        from engine.solvent import build_solvent

        key = repr(sorted(solvent_cfg.items(), key=lambda kv: kv[0]))
        if key != self._cache_key:
            self._solvent = build_solvent(self._u, SolventConfig.from_dict(solvent_cfg))
            self._cache_key = key
        return self._solvent

    def _selection(self, text: str, updating: bool = False):
        from engine.models import SelectionSpec
        from engine.resolver import resolve_selection

        key = (text, updating)
        if key not in self._sel_cache:
            if len(self._sel_cache) > 64:
                self._sel_cache.clear()
            self._sel_cache[key] = resolve_selection(self._u, SelectionSpec(label="x", selection=text, updating=updating))
        return self._sel_cache[key]

    # --------------------------------------------------------------------------------------- selection info
    @QtCore.pyqtSlot(object)
    def selection_info(self, req: dict) -> None:
        try:
            if self._u is None or self._latest.get("selection") != req["token"]:
                return
            text = (req.get("selection") or "").strip()
            out = {"token": req["token"], "selection": text, "ok": False, "n_atoms": 0, "n_residues": 0, "resnames": [], "message": ""}
            if not text:
                out["message"] = "Type a selection, or pick one of the detected parts above."
                self.selectionInfo.emit(out)
                return
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    from engine.resolver import sanitize_selection_string
                    g = self._u.select_atoms(sanitize_selection_string(text))
                out.update(ok=len(g) > 0, n_atoms=len(g), n_residues=len(g.residues),
                           resnames=sorted(set(map(str, g.residues.resnames)))[:6])
                out["message"] = "" if len(g) else "This selection matches no atoms."
            except Exception as exc:
                out["message"] = f"Selection error: {exc}"
            self.selectionInfo.emit(out)
        finally:
            self.stepDone.emit()

    # --------------------------------------------------------------------------------------- scene
    @QtCore.pyqtSlot(object)
    def request_scene(self, req: dict) -> None:
        try:
            if self._u is None or self._latest.get("scene") != req["token"]:
                return
            out: Dict[str, object] = {"token": req["token"], "ok": False}
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    out = self._scene(req)
            except Exception as exc:
                out = {"token": req["token"], "ok": False, "error": str(exc), "trace": traceback.format_exc(limit=3)}
            self.sceneReady.emit(out)
        finally:
            self.stepDone.emit()

    def _scene(self, req: dict) -> Dict[str, object]:
        from engine.models import SOZDefinition
        from engine.periodic import box_from_dimensions, minimum_image
        from engine.soz_eval import EvaluationContext, evaluate_mask_at, _Items

        u = self._u
        frame = int(max(0, min(req["frame"], len(u.trajectory) - 1)))
        solvent = self._get_solvent(req["solvent"])
        lay = solvent.layout
        zone = req.get("zone")
        selections = {}
        soz = None
        if zone:
            sels = {k: v for k, v in zone["selections"].items()}
            from engine.models import SelectionSpec
            from engine.resolver import resolve_selection

            for label, spec in sels.items():
                selections[label] = self._selection(spec["selection"], bool(spec.get("updating")))
            soz = SOZDefinition.from_dict(zone["soz"])
        ctx = EvaluationContext(u, solvent, selections)

        def membership(f: int) -> np.ndarray:
            ts = u.trajectory[f]
            pos = ts.positions
            box = box_from_dimensions(ts.dimensions)
            return evaluate_mask_at(soz.root, ctx, pos, box, _Items(solvent, pos, box))

        mask = membership(frame) if soz is not None and selections else np.zeros(lay.n_solvent, bool)
        prev = req.get("prev_frame")
        prev_mask = membership(int(prev)) if (prev is not None and soz is not None and selections) else None
        ts = u.trajectory[frame]
        pos = ts.positions
        box = box_from_dimensions(ts.dimensions)

        anchor_idx = np.asarray(selections["anchor"].group.indices, dtype=np.int64) if "anchor" in selections else np.empty(0, np.int64)
        solvent_atoms = set(map(int, lay.all_idx.tolist()))
        # solute: every non-solvent atom (downsampled), anchor flagged
        n_atoms = len(u.atoms)
        is_solvent = np.zeros(n_atoms, bool)
        is_solvent[lay.all_idx] = True
        solute_idx = np.flatnonzero(~is_solvent)
        total_solute_atoms = int(len(solute_idx))
        if len(solute_idx) > 20000:
            if len(anchor_idx) < 20000:
                budget = 20000 - len(anchor_idx)
                non_anchor = solute_idx[~np.isin(solute_idx, anchor_idx)] if len(anchor_idx) else solute_idx
                pick = (
                    non_anchor[np.linspace(0, len(non_anchor) - 1, min(budget, len(non_anchor)), dtype=int)]
                    if (len(non_anchor) and budget > 0)
                    else np.empty(0, np.int64)
                )
                keep = np.unique(np.concatenate([pick, anchor_idx]))
                solute_idx = keep[~is_solvent[keep]]
            else:
                solute_idx = solute_idx[np.linspace(0, len(solute_idx) - 1, 20000, dtype=int)]
        shown_solute_atoms = int(len(solute_idx))
        center = pos[anchor_idx].mean(axis=0) if len(anchor_idx) else (pos[solute_idx].mean(axis=0) if len(solute_idx) else np.zeros(3))
        sx = np.asarray(pos[solute_idx], dtype=np.float64)
        # make the solute whole & centred in the box for display
        if box is not None and len(sx) > 1 and len(anchor_idx):
            sx = center + minimum_image(sx - center, box)
        roles = np.zeros(len(solute_idx), np.uint8)
        if len(anchor_idx):
            roles[np.isin(solute_idx, anchor_idx)] = 1
        # solvent (probe atoms). With an anchor: the molecules near any anchor atom, each drawn beside its nearest anchor atom, so big solutes
        # and several separate anchors (ions, ligands) all show whole shells. Without one: a ball around the solute.
        pxyz, owner = (pos[lay.probe_idx], lay.probe_owner)
        pxyz = np.asarray(pxyz, dtype=np.float64)
        if len(anchor_idx):
            from engine.soz_eval import max_cutoff_angstrom

            reach = max_cutoff_angstrom(soz.root) if soz is not None else 3.5
            a_pos = np.asarray(pos[anchor_idx], dtype=np.float64)
            a_disp = center + minimum_image(a_pos - center, box) if box is not None else a_pos
            sel, wrapped, _dist = place_near_anchors(a_pos, a_disp, pxyz, box, max(reach + 8.0, 12.0))
        else:
            wrapped = center + minimum_image(pxyz - center, box) if box is not None else pxyz
            dist = np.linalg.norm(wrapped - center, axis=1)
            sel = np.flatnonzero(dist <= 16.0)
            if len(sel) > 4000:
                sel = sel[np.argsort(dist[sel])[:4000]]
        # one probe per molecule for display
        first_per_mol = {}
        for k in sel:
            first_per_mol.setdefault(int(owner[k]), int(k))
        ks = np.array(sorted(first_per_mol.values()), dtype=np.int64)
        ord_sel = owner[ks] if len(ks) else np.empty(0, np.int64)
        state = np.zeros(len(ks), np.uint8)
        if len(ks):
            inside = mask[ord_sel]
            state[inside] = 1
            if prev_mask is not None:
                state[inside & ~prev_mask[ord_sel]] = 2
                state[(~inside) & prev_mask[ord_sel]] = 3
        labels = [solvent.record_by_resindex[int(lay.resindex_by_ord[o])].display_id for o in ord_sel]
        # hydrogens of the displayed waters (3-atom molecules only), kept attached to their wrapped oxygen
        hyd = None
        if len(ks):
            try:
                n_atoms_mol = np.bincount(lay.all_owner, minlength=lay.n_solvent)
                order = np.argsort(lay.all_owner, kind="stable")
                starts = np.concatenate([[0], np.cumsum(n_atoms_mol)[:-1]])
                hyd = np.full((len(ks), 2, 3), np.nan, dtype=np.float32)
                for row, (k, o) in enumerate(zip(ks, ord_sel)):
                    if n_atoms_mol[o] != 3:
                        continue
                    members = lay.all_idx[order[starts[o]: starts[o] + 3]]
                    others = [a for a in members if a != lay.probe_idx[k]][:2]
                    if len(others) == 2:
                        o_true = pxyz[k]
                        for j, a in enumerate(others):
                            d = np.asarray(pos[a], dtype=np.float64) - o_true
                            if box is not None:
                                d = minimum_image(d[None, :], box)[0]
                            hyd[row, j] = (wrapped[k] + d).astype(np.float32)
            except Exception:
                hyd = None
        total_solvent_molecules = int(lay.n_solvent)
        shown_solvent_molecules = int(len(ks))
        is_subsampled = bool(
            shown_solute_atoms < total_solute_atoms or shown_solvent_molecules < total_solvent_molecules
        )
        return {
            "token": req["token"], "ok": True, "frame": frame, "time_ps": float(ts.time),
            "solute_xyz": sx.astype(np.float32), "solute_roles": roles,
            "solvent_xyz": wrapped[ks].astype(np.float32), "solvent_h": hyd, "solvent_state": state, "solvent_labels": labels,
            "solvent_resindex": lay.resindex_by_ord[ord_sel].astype(np.int64),
            "box": None if box is None else np.asarray(box.dims, dtype=np.float64), "center": center.astype(np.float32),
            "n_in_zone": int(mask.sum()), "n_solvent_total": total_solvent_molecules,
            "n_entered": int((mask & ~prev_mask).sum()) if prev_mask is not None else 0,
            "n_left": int((~mask & prev_mask).sum()) if prev_mask is not None else 0,
            "n_anchor": int(len(anchor_idx)),
            "total_solute_atoms": total_solute_atoms,
            "shown_solute_atoms": shown_solute_atoms,
            "total_solvent_molecules": total_solvent_molecules,
            "shown_solvent_molecules": shown_solvent_molecules,
            "is_subsampled": is_subsampled,
        }

    # --------------------------------------------------------------------------------------- cutoff curve
    @QtCore.pyqtSlot(object)
    def request_curve(self, req: dict) -> None:
        try:
            if self._u is None or self._latest.get("curve") != req["token"]:
                return
            out: Dict[str, object] = {"token": req["token"], "ok": False}
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    out = self._curve(req)
            except Exception as exc:
                out = {"token": req["token"], "ok": False, "error": str(exc)}
            self.curveReady.emit(out)
        finally:
            self.stepDone.emit()

    def _curve(self, req: dict) -> Dict[str, object]:
        from MDAnalysis.lib import distances

        from engine.periodic import box_from_dimensions

        u = self._u
        frame = int(max(0, min(req["frame"], len(u.trajectory) - 1)))
        solvent = self._get_solvent(req["solvent"])
        lay = solvent.layout
        sel = self._selection(req["anchor"])
        ts = u.trajectory[frame]
        box = box_from_dimensions(ts.dimensions)
        dims = None if box is None else np.asarray(box.dims, dtype=np.float32)
        seed = np.asarray(ts.positions[np.asarray(sel.group.indices, dtype=np.int64)], dtype=np.float32)
        items = np.asarray(ts.positions[lay.probe_idx], dtype=np.float32)
        r_max = float(req.get("r_max", 12.0))
        pairs, dist = distances.capped_distance(seed, items, max_cutoff=r_max, box=dims, return_distances=True)
        nearest = np.full(lay.n_solvent, np.inf)
        if len(pairs):
            np.minimum.at(nearest, lay.probe_owner[pairs[:, 1]], dist)
        return {"token": req["token"], "ok": True, "nearest": nearest[np.isfinite(nearest)], "frame": frame}


class SeriesWorker(PreviewWorker):
    """Occupancy of the current zone over a sample of frames, on its own thread and Universe so that dragging the
    cutoff never waits for it (latest request wins; an obsolete request stops after the frame it is on)."""

    seriesReady = QtCore.pyqtSignal(object)

    @QtCore.pyqtSlot(str, object)
    def open(self, topology: str, trajectory) -> None:
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                self._u = open_universe(topology, trajectory)
            self._loaded_key = (topology, trajectory)
            self._cache_key, self._solvent, self._sel_cache = None, None, {}
        except Exception:
            self._u = None
            self._loaded_key = None

    @QtCore.pyqtSlot(object)
    def request_series(self, req: dict) -> None:
        tok = req["token"]
        cancel_ev = req.get("cancel")
        idle_ev = req.get("idle_event")
        inputs = req.get("_inputs")

        def _aborted() -> bool:
            return bool(self._latest.get("series") != tok or (cancel_ev is not None and cancel_ev.is_set()))

        while idle_ev is not None and not idle_ev.is_set():
            if _aborted():
                return
            idle_ev.wait(timeout=0.05)
        if _aborted():
            return
        if inputs is not None and (self._u is None or self._loaded_key != inputs):
            try:
                topo, traj = inputs
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    self._u = open_universe(topo, traj)
                self._loaded_key = inputs
                self._cache_key, self._solvent, self._sel_cache = None, None, {}
            except Exception as exc:
                self._u = None
                self._loaded_key = None
                if not _aborted():
                    self.seriesReady.emit({"token": tok, "ok": False, "error": str(exc)})
                return
        if self._u is None or _aborted():
            return
        out: Dict[str, object] = {"token": tok, "ok": False}
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                out = self._series(req, tok, _aborted, idle_ev)
                if out is None:
                    return
        except Exception as exc:
            out = {"token": tok, "ok": False, "error": str(exc)}
        if not _aborted():
            self.seriesReady.emit(out)

    def _series(self, req: dict, tok: int, _aborted: Callable[[], bool], idle_ev) -> Optional[Dict[str, object]]:
        from engine.models import SOZDefinition
        from engine.periodic import box_from_dimensions
        from engine.soz_eval import EvaluationContext, _Items, evaluate_mask_at

        u = self._u
        solvent = self._get_solvent(req["solvent"])
        zone = req["zone"]
        selections = {label: self._selection(spec["selection"], bool(spec.get("updating")))
                      for label, spec in zone["selections"].items()}
        soz = SOZDefinition.from_dict(zone["soz"])
        ctx = EvaluationContext(u, solvent, selections)
        frames, times, counts = [], [], []
        for f in req["frames"]:
            if _aborted():
                return None  # superseded or cancelled: stop without emitting
            while idle_ev is not None and not idle_ev.is_set():
                if _aborted():
                    return None
                idle_ev.wait(timeout=0.05)
            if _aborted():
                return None
            ts = u.trajectory[int(f)]
            pos = ts.positions
            box = box_from_dimensions(ts.dimensions)
            mask = evaluate_mask_at(soz.root, ctx, pos, box, _Items(solvent, pos, box))
            frames.append(int(f))
            times.append(float(ts.time))
            counts.append(int(mask.sum()))
        if _aborted():
            return None
        return {"token": tok, "ok": True, "frames": np.asarray(frames), "times": np.asarray(times),
                "n": np.asarray(counts, dtype=float)}


def _canon(obj) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), default=str)


def _dedup_key(kind: str, req: dict) -> tuple:
    if kind == "scene":
        return (int(req["frame"]), req.get("prev_frame"), _canon(req.get("solvent")), _canon(req.get("zone")))
    if kind == "selection":
        return (str(req.get("selection") or "").strip(),)
    if kind == "curve":
        return (int(req["frame"]), str(req.get("anchor") or "").strip(), float(req.get("r_max", 12.0)), _canon(req.get("solvent")))
    if kind == "series":
        return (tuple(int(f) for f in req.get("frames", [])), _canon(req.get("solvent")), _canon(req.get("zone")))
    return (repr(req),)


class PreviewService(QtCore.QObject):
    """Owns the preview thread. Call the ``ask_*`` methods from the GUI thread; results arrive as signals."""

    loaded = QtCore.pyqtSignal(object)
    loadFailed = QtCore.pyqtSignal(str)
    loadProgress = QtCore.pyqtSignal(int, int, str)
    loadCancelled = QtCore.pyqtSignal()
    sceneReady = QtCore.pyqtSignal(object)
    curveReady = QtCore.pyqtSignal(object)
    selectionInfo = QtCore.pyqtSignal(object)
    seriesReady = QtCore.pyqtSignal(object)
    _load = QtCore.pyqtSignal(object)
    _series = QtCore.pyqtSignal(object)
    _scene = QtCore.pyqtSignal(object)
    _curve = QtCore.pyqtSignal(object)
    _selinfo = QtCore.pyqtSignal(object)

    _PRIORITY = ("scene", "selection", "curve")

    def __init__(self, parent=None):
        super().__init__(parent)
        self.latest: Dict[str, int] = {}
        self._token = 0
        self._inputs: Optional[Tuple[str, Optional[str]]] = None
        self._load_cancel: Optional[threading.Event] = None
        self._series_cancel: Optional[threading.Event] = None
        self._preview_idle = threading.Event()
        self._preview_idle.set()
        self._load_active = False
        self._worker_busy = False
        self._active_worker_kind: Optional[str] = None
        self._pump_scheduled = False
        self._pending: Dict[str, Tuple[int, tuple, dict]] = {}
        self._inflight: Dict[str, Tuple[int, tuple]] = {}
        self._result_cache: Dict[str, Tuple[tuple, dict]] = {}

        self.thread = QtCore.QThread()
        self.worker = PreviewWorker(self.latest)
        self.worker.moveToThread(self.thread)
        self._load.connect(self.worker.load_request)
        self._scene.connect(self.worker.request_scene)
        self._curve.connect(self.worker.request_curve)
        self._selinfo.connect(self.worker.selection_info)
        self.worker.loadResult.connect(self._on_worker_loaded)
        self.worker.loadError.connect(self._on_worker_load_failed)
        self.worker.loadCancelled.connect(self._on_worker_load_cancelled)
        self.worker.loadProgress.connect(self._on_worker_load_progress)
        self.worker.sceneReady.connect(self._scene_ready)
        self.worker.curveReady.connect(self._curve_ready)
        self.worker.selectionInfo.connect(self._sel_ready)
        self.worker.stepDone.connect(self._on_step_done)
        self.thread.start()

        self.series_thread = QtCore.QThread()
        self.series_worker = SeriesWorker(self.latest)
        self.series_worker.moveToThread(self.series_thread)
        self._series.connect(self.series_worker.request_series)
        self.series_worker.seriesReady.connect(self._series_ready)
        self.series_thread.start()

    def _next(self, kind: str) -> int:
        self._token += 1
        self.latest[kind] = self._token
        return self._token

    def _update_idle(self) -> None:
        if self._load_active or self._worker_busy or bool(self._pending) or self._pump_scheduled:
            self._preview_idle.clear()
        else:
            self._preview_idle.set()

    def _reset_preview_state(self) -> None:
        for k in ("scene", "selection", "curve", "series"):
            self._next(k)
        self._pending.clear()
        self._inflight.clear()
        self._result_cache.clear()
        if self._series_cancel is not None:
            self._series_cancel.set()

    def load(self, topology: str, trajectory) -> None:
        self._reset_preview_state()
        self._inputs = (topology, trajectory)
        cancel_ev = threading.Event()
        with self.worker._cancel_lock:
            if self._load_cancel is not None:
                self._load_cancel.set()
            self._load_cancel = cancel_ev
            tok = self._next("load")
        self._load_active = True
        self._update_idle()
        self._load.emit({"token": tok, "topology": topology, "trajectory": trajectory, "cancel": cancel_ev})

    def cancel_load(self) -> None:
        with self.worker._cancel_lock:
            if self._load_cancel is not None:
                self._load_cancel.set()
            self._next("load")
        self._reset_preview_state()
        self._load_active = False
        self._active_worker_kind = None
        self._update_idle()

    def _enqueue(self, kind: str, req: dict, ready_fn: Callable[[dict], None]) -> None:
        key = _dedup_key(kind, req)
        pend = self._pending.get(kind)
        if pend is not None and pend[1] == key:
            return
        infl = self._inflight.get(kind)
        if pend is None and infl is not None and infl[0] == self.latest.get(kind) and infl[1] == key:
            return
        cached = self._result_cache.get(kind)
        if pend is None and infl is None and cached is not None and cached[0] == key:
            tok = self._next(kind)
            out = dict(cached[1], token=tok)
            QtCore.QTimer.singleShot(0, lambda o=out, fn=ready_fn: fn(o))
            return
        tok = self._next(kind)
        self._pending[kind] = (tok, key, dict(req, token=tok))
        self._schedule_pump()

    def _schedule_pump(self) -> None:
        if not self._pump_scheduled:
            self._pump_scheduled = True
            self._update_idle()
            QtCore.QTimer.singleShot(0, self._pump_worker)

    def _pump_worker(self) -> None:
        self._pump_scheduled = False
        if self._load_active or self._worker_busy:
            self._update_idle()
            return
        for kind in self._PRIORITY:
            item = self._pending.pop(kind, None)
            if item is None:
                continue
            tok, key, req = item
            if tok != self.latest.get(kind):
                continue
            self._worker_busy = True
            self._active_worker_kind = kind
            self._inflight[kind] = (tok, key)
            self._update_idle()
            if kind == "scene":
                self._scene.emit(req)
            elif kind == "selection":
                self._selinfo.emit(req)
            elif kind == "curve":
                self._curve.emit(req)
            return
        self._update_idle()

    def _on_step_done(self) -> None:
        if self._worker_busy:
            self._worker_busy = False
        if self._active_worker_kind is not None:
            self._inflight.pop(self._active_worker_kind, None)
            self._active_worker_kind = None
        if self._pending and not self._load_active:
            self._pump_worker()
        else:
            self._update_idle()

    def _on_worker_load_progress(self, tok: int, cur: int, tot: int, msg: str) -> None:
        if tok == self.latest.get("load"):
            self.loadProgress.emit(cur, tot, msg)

    def _on_worker_loaded(self, tok: int, summary: object) -> None:
        if tok != self.latest.get("load"):
            return
        self._load_active = False
        self._active_worker_kind = None
        self._update_idle()
        self.loaded.emit(summary)

    def _on_worker_load_failed(self, tok: int, msg: str) -> None:
        if tok != self.latest.get("load"):
            return
        self._load_active = False
        self._active_worker_kind = None
        self._update_idle()
        self.loadFailed.emit(msg)

    def _on_worker_load_cancelled(self, tok: int) -> None:
        if tok != self.latest.get("load"):
            return
        self._load_active = False
        self._active_worker_kind = None
        self._update_idle()
        self.loadCancelled.emit()

    def ask_series(self, req: dict) -> None:
        key = _dedup_key("series", req)
        infl = self._inflight.get("series")
        if infl is not None and infl[1] == key:
            return
        cached = self._result_cache.get("series")
        if infl is None and cached is not None and cached[0] == key:
            tok = self._next("series")
            out = dict(cached[1], token=tok)
            QtCore.QTimer.singleShot(0, lambda o=out: self._series_ready(o))
            return
        if self._series_cancel is not None:
            self._series_cancel.set()
        cancel_ev = threading.Event()
        self._series_cancel = cancel_ev
        tok = self._next("series")
        self._inflight["series"] = (tok, key)
        payload = dict(req, token=tok, cancel=cancel_ev, idle_event=self._preview_idle, _inputs=self._inputs)
        self._series.emit(payload)

    def ask_scene(self, req: dict) -> None:
        self._enqueue("scene", req, self._scene_ready)

    def ask_curve(self, req: dict) -> None:
        self._enqueue("curve", req, self._curve_ready)

    def ask_selection(self, selection: str) -> None:
        self._enqueue("selection", {"selection": selection}, self._sel_ready)

    # drop stale results & populate cache
    def _scene_ready(self, out):
        infl = self._inflight.get("scene")
        if infl is not None and infl[0] == out.get("token"):
            _, key = self._inflight.pop("scene")
            if out.get("ok"):
                self._result_cache["scene"] = (key, out)
        if out.get("token") == self.latest.get("scene"):
            self.sceneReady.emit(out)

    def _curve_ready(self, out):
        infl = self._inflight.get("curve")
        if infl is not None and infl[0] == out.get("token"):
            _, key = self._inflight.pop("curve")
            if out.get("ok"):
                self._result_cache["curve"] = (key, out)
        if out.get("token") == self.latest.get("curve"):
            self.curveReady.emit(out)

    def _series_ready(self, out):
        infl = self._inflight.get("series")
        if infl is not None and infl[0] == out.get("token"):
            _, key = self._inflight.pop("series")
            if out.get("ok"):
                self._result_cache["series"] = (key, out)
        if out.get("token") == self.latest.get("series"):
            self.seriesReady.emit(out)

    def _sel_ready(self, out):
        infl = self._inflight.get("selection")
        if infl is not None and infl[0] == out.get("token"):
            _, key = self._inflight.pop("selection")
            self._result_cache["selection"] = (key, out)
        if out.get("token") == self.latest.get("selection"):
            self.selectionInfo.emit(out)

    def shutdown(self) -> None:
        self.cancel_load()
        self._preview_idle.set()
        for th in (self.thread, self.series_thread):
            th.quit()
            th.wait(3000)


# ------------------------------------------------------------------------------------------------ generic tasks
class TaskWorker(QtCore.QObject):
    """Run ``fn(progress, cancelled)`` in a thread; emits progress/finished/failed."""

    progress = QtCore.pyqtSignal(int, int, str)
    finished = QtCore.pyqtSignal(object)
    failed = QtCore.pyqtSignal(str, str)

    def __init__(self, fn: Callable):
        super().__init__()
        self.fn = fn
        self.cancel_event = threading.Event()
        self.detached = False

    def cancel(self) -> None:
        self.cancel_event.set()

    @QtCore.pyqtSlot()
    def run(self) -> None:
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                result = self.fn(lambda c, t, m: self.progress.emit(int(c), int(t), str(m)), self.cancel_event.is_set)
            self.finished.emit(result)
        except Exception as exc:
            self.failed.emit(str(exc), traceback.format_exc(limit=6))


class TaskRunner(QtCore.QObject):
    """Owns one background task at a time."""

    progress = QtCore.pyqtSignal(int, int, str)
    finished = QtCore.pyqtSignal(object)
    failed = QtCore.pyqtSignal(str, str)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.thread: Optional[QtCore.QThread] = None
        self.worker: Optional[TaskWorker] = None
        self._active = False
        self._retired: List[Tuple[QtCore.QThread, TaskWorker]] = []

    @property
    def running(self) -> bool:
        return bool(self._active)

    def start(self, fn: Callable) -> None:
        if self.running:
            raise RuntimeError("A task is already running")
        self.thread = QtCore.QThread()
        self.worker = TaskWorker(fn)
        self.worker.moveToThread(self.thread)
        self.thread.started.connect(self.worker.run)
        self.worker.progress.connect(self._on_progress)
        self.worker.finished.connect(self._done)
        self.worker.failed.connect(self._failed)
        self._active = True
        self.thread.start()

    def cancel(self) -> None:
        if self.worker is not None:
            self.worker.cancel()

    def cancel_and_detach(self) -> None:
        """Cancel any active task and detach its signals so a new run can start immediately."""
        th, wk = self.thread, self.worker
        self.thread = None
        self.worker = None
        self._active = False
        if wk is not None:
            wk.detached = True
            wk.cancel()
            for sig, slot in (
                (wk.progress, self._on_progress),
                (wk.finished, self._done),
                (wk.failed, self._failed),
            ):
                try:
                    sig.disconnect(slot)
                except Exception:
                    pass
        if th is not None and wk is not None:
            if th.isFinished():
                wk.deleteLater()
                th.deleteLater()
            else:
                self._retired.append((th, wk))
                th.finished.connect(lambda t=th, w=wk: self._retire(t, w))
                th.quit()

    def _retire(self, th: QtCore.QThread, wk: TaskWorker) -> None:
        self._retired = [(t, w) for (t, w) in self._retired if t is not th]
        wk.deleteLater()
        th.deleteLater()

    def _cleanup(self) -> None:
        th, wk = self.thread, self.worker
        self.thread = None
        self.worker = None
        self._active = False
        if th is not None and wk is not None:
            if th.isFinished():
                wk.deleteLater()
                th.deleteLater()
            else:
                self._retired.append((th, wk))
                th.finished.connect(lambda t=th, w=wk: self._retire(t, w))
                th.quit()

    def _on_progress(self, cur: int, tot: int, msg: str) -> None:
        if getattr(self.sender(), "detached", False):
            return
        self.progress.emit(cur, tot, msg)

    def _done(self, result) -> None:
        if getattr(self.sender(), "detached", False):
            return
        self._cleanup()
        self.finished.emit(result)

    def _failed(self, msg: str, trace: str) -> None:
        if getattr(self.sender(), "detached", False):
            return
        self._cleanup()
        self.failed.emit(msg, trace)

    def shutdown(self, timeout_ms: int = 3000) -> None:
        self.cancel()
        items = list(self._retired)
        if self.thread is not None and self.worker is not None:
            items.append((self.thread, self.worker))
        self.thread = None
        self.worker = None
        self._active = False
        self._retired.clear()
        for th, wk in items:
            if not th.isFinished():
                th.quit()
                th.wait(timeout_ms)
            wk.deleteLater()
            th.deleteLater()
