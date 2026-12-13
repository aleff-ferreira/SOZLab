"""Session: the single source of truth for the Workbench (inputs, solvent, zone, run settings, results, history).

The window only renders this state and forwards user intent; tests drive the very same methods, so GUI behaviour
is checkable without pixels."""
from __future__ import annotations

import json
import math
import os
import threading
import time
from dataclasses import dataclass, field, fields
from typing import Callable, Dict, List, Literal, Optional

import numpy as np
import pandas as pd
from PyQt6 import QtCore

from app.workbench import model
from app.workbench.model import RunSpec, SolventSpec, ZoneSpec
from app.workbench.services import PreviewService, TaskRunner
from engine.analysis import AnalysisResult, SOZAnalysisEngine
from engine.models import InputConfig, ProjectConfig
from engine.units import to_internal_length

STEPS = [("import", "Import"), ("define", "Define"), ("run", "Run"), ("inspect", "Inspect"), ("export", "Export")]
ResultState = Literal["empty", "preview", "running", "complete", "partial_cancelled", "stale"]
_DEMO_WRITE_LOCK = threading.Lock()


@dataclass
class Issue:
    level: str  # "error" | "warn" | "info"
    code: str
    message: str
    fix_label: Optional[str] = None
    fix: Optional[Callable[[], None]] = None


@dataclass
class Snapshot:
    id: int
    label: str
    created: str
    settings: Dict[str, object]
    key: Dict[str, float]
    times_ps: np.ndarray
    n_solvent: np.ndarray
    survival: Optional[pd.DataFrame] = None
    run_id: str = ""
    pinned: bool = False


def _key_results(result: AnalysisResult) -> Dict[str, float]:
    name = next(iter(result.soz_results))
    s = result.soz_results[name].summary
    u = s.get("uncertainty", {})
    res = s.get("residence", {}).get("continuous", {})
    return {
        "mean_n": float(s["mean_n_solvent"]), "mean_n_se": float((u.get("mean_n_solvent") or {}).get("se", float("nan"))),
        "occupancy": float(s["occupancy_fraction"]), "tau": float(res.get("tau_survival_integral", float("nan"))),
        "tau_se": float((u.get("tau_survival_integral") or {}).get("se", float("nan"))),
        "entry_rate": float(s.get("entry_rate_per_time", float("nan"))), "n_frames": float(s["n_frames"]),
        "visits": float(res.get("n_visits", 0)), "censored": float(res.get("fraction_censored", float("nan"))),
    }


class Session(QtCore.QObject):
    inputsChanged = QtCore.pyqtSignal()          # topology / trajectory path changed (loading starts)
    summaryReady = QtCore.pyqtSignal(object)     # input summary dict
    summaryFailed = QtCore.pyqtSignal(str)
    loadProgress = QtCore.pyqtSignal(int, int, str)
    loadCancelled = QtCore.pyqtSignal()
    zoneChanged = QtCore.pyqtSignal()
    settingsChanged = QtCore.pyqtSignal()
    issuesChanged = QtCore.pyqtSignal(object)
    sceneReady = QtCore.pyqtSignal(object)
    curveReady = QtCore.pyqtSignal(object)
    selectionInfo = QtCore.pyqtSignal(object)
    seriesReady = QtCore.pyqtSignal(object)
    beforeRun = QtCore.pyqtSignal()
    runStarted = QtCore.pyqtSignal()
    runCancelling = QtCore.pyqtSignal()
    runProgress = QtCore.pyqtSignal(int, int, str)
    runLiveMetrics = QtCore.pyqtSignal(object)
    resultReady = QtCore.pyqtSignal(object)
    runFailed = QtCore.pyqtSignal(str)
    runCancelled = QtCore.pyqtSignal()
    stateChanged = QtCore.pyqtSignal()
    resultInvalidated = QtCore.pyqtSignal(str)
    taskProgress = QtCore.pyqtSignal(str, int, int, str)
    taskDone = QtCore.pyqtSignal(str, object)
    taskFailed = QtCore.pyqtSignal(str, str)
    taskSuperseded = QtCore.pyqtSignal()
    snapshotsChanged = QtCore.pyqtSignal()
    stepsChanged = QtCore.pyqtSignal()
    message = QtCore.pyqtSignal(str, str)        # text, kind
    _liveMetricsInternal = QtCore.pyqtSignal(object)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.topology: Optional[str] = None
        self.trajectory: Optional[str] = None
        self.summary: Optional[Dict[str, object]] = None
        self.solvent = SolventSpec()
        self.zone = ZoneSpec()
        self.run = RunSpec()
        self.result: Optional[AnalysisResult] = None
        self.last_complete_result: Optional[AnalysisResult] = None
        self.partial_result: Optional[AnalysisResult] = None
        self.run_project: Optional[ProjectConfig] = None
        self._last_complete_project: Optional[ProjectConfig] = None
        self._partial_project: Optional[ProjectConfig] = None
        self._pending_run_project: Optional[ProjectConfig] = None
        self.snapshots: List[Snapshot] = []
        self.exported = False
        self._last_complete_exported = False
        self._prev_exported = False
        self.running = False
        self.cancelling = False
        self.loading = False
        self.selection_ok: Optional[bool] = None
        self.selection_message = ""
        self._has_preview = False
        self._snap_counter = 0
        self._run_signature = ""
        self._last_complete_signature = ""
        self._partial_signature = ""
        self._pending_run_signature = ""
        self._run_epoch = 0
        self._pending_run_epoch = 0
        self._restore_run = False
        self.preview_frame = 0
        self.preview = PreviewService(self)
        self.preview.loaded.connect(self._on_loaded)
        self.preview.loadFailed.connect(self._on_load_failed)
        self.preview.loadProgress.connect(self.loadProgress)
        self.preview.loadCancelled.connect(self._on_load_cancelled)
        self.preview.sceneReady.connect(self.sceneReady)
        self.preview.curveReady.connect(self.curveReady)
        self.preview.selectionInfo.connect(self._on_selection_info)
        self.preview.seriesReady.connect(self._on_series_ready)
        self.runner = TaskRunner(self)
        self.runner.progress.connect(self.runProgress)
        self.runner.finished.connect(self._on_run_finished)
        self.runner.failed.connect(self._on_run_failed)
        self._liveMetricsInternal.connect(self._on_live_metrics)
        self.tasks = TaskRunner(self)
        self._task_name = ""
        self._task_epoch = 0
        self._pending_task_epoch = 0
        self._pending_task_name = ""
        self._pending_task_result: Optional[AnalysisResult] = None
        self.tasks.progress.connect(self._on_task_progress)
        self.tasks.finished.connect(self._on_task_finished)
        self.tasks.failed.connect(self._on_task_failed)

    # ------------------------------------------------------------------------------------ steps & state
    def result_state(self) -> ResultState:
        if self.running:
            return "running"
        if self.result is not None:
            if not getattr(self.result, "complete", True):
                return "partial_cancelled"
            if self.is_stale():
                return "stale"
            return "complete"
        if self.summary is not None and self._has_preview:
            return "preview"
        return "empty"

    def step_state(self) -> Dict[str, str]:
        has_in = self.summary is not None
        zone_ok = has_in and self.zone.is_defined and self.selection_ok is not False and not any(
            i.level == "error" for i in self.issues())
        has_res = self.result is not None
        is_partial = has_res and not getattr(self.result, "complete", True)
        is_stale = has_res and not is_partial and self.is_stale()

        st = {
            "import": "done" if has_in else "active",
            "define": "done" if zone_ok else ("active" if has_in else "pending"),
            "run": (
                "running" if self.running else
                "blocked" if not zone_ok else
                "active" if not has_res else
                "partial" if is_partial else
                "stale" if is_stale else
                "done"
            ),
            "inspect": (
                "blocked" if not has_res else
                "partial" if is_partial else
                "stale" if is_stale else
                "done"
            ),
            "export": (
                "blocked" if (self.running or not has_res) else
                "stale" if is_stale else
                "partial" if is_partial else
                "done" if self.exported else
                "ready"
            ),
        }
        return st

    def step_blocked_reason(self, step: str) -> str:
        st = self.step_state().get(step, "")
        if st not in ("blocked", "pending"):
            return ""
        if step == "define":
            return "Import a topology and trajectory first."
        if step == "run":
            if self.summary is None:
                return "Import a topology and trajectory first."
            errs = [i for i in self.issues() if i.level == "error"]
            if errs:
                return errs[0].message
            return "Define a valid zone and solvent first."
        if step == "inspect":
            return "Run the analysis first to inspect results."
        if step == "export":
            if self.running:
                return "Wait for the running analysis to finish before exporting."
            return "Run the analysis first before exporting."
        return ""

    # ------------------------------------------------------------------------------------ inputs
    def open_paths(self, paths: List[str]) -> bool:
        topo, traj, notes = model.classify_paths(paths)
        if topo is None:
            self.message.emit("I could not tell which file is the topology. Drop a .gro/.pdb/.psf/.tpr file (and optionally a trajectory).", "warn")
            return False
        for n in notes:
            self.message.emit(n, "info")
        self.open_inputs(topo, traj)
        return True

    def _supersede_active_run(self) -> None:
        self._run_epoch += 1
        self._pending_run_epoch = -1
        if self.running or self.runner.running:
            self.runner.cancel_and_detach()
        self.running = False
        self.cancelling = False
        self._pending_run_project = None
        self._pending_run_signature = ""

    def _supersede_active_task(self) -> None:
        was_active = bool(self.tasks.running or self._task_name or self._pending_task_name)
        self._task_epoch += 1
        self._pending_task_epoch = -1
        self._pending_task_name = ""
        self._pending_task_result = None
        self._task_name = ""
        if self.tasks.running:
            self.tasks.cancel_and_detach()
        if was_active:
            self.taskSuperseded.emit()

    def open_inputs(self, topology: str, trajectory: Optional[str], *, _restore_run: bool = False) -> None:
        self._supersede_active_run()
        self._supersede_active_task()
        self.topology, self.trajectory = topology, trajectory
        self._restore_run = bool(_restore_run)
        self.summary = None
        self.result = None
        self.last_complete_result = None
        self.partial_result = None
        self.run_project = None
        self._last_complete_project = None
        self._partial_project = None
        self._run_signature = ""
        self._last_complete_signature = ""
        self._partial_signature = ""
        self.exported = False
        self._last_complete_exported = False
        self._prev_exported = False
        self.selection_ok = None
        self.selection_message = ""
        self._has_preview = False
        self.snapshots.clear()
        self._snap_counter = 0
        self.loading = True
        if not self._restore_run:
            self.run.stride = 1
            self.run.frame_start = 0
            self.run.frame_stop = None
            self.run.output_dir = model.default_output_dir(topology)
        elif not self.run.output_dir:
            self.run.output_dir = model.default_output_dir(topology)
        self.snapshotsChanged.emit()
        self.inputsChanged.emit()
        self.stateChanged.emit()
        self.stepsChanged.emit()
        self.preview.load(topology, trajectory)

    def cancel_load(self) -> None:
        if not self.loading:
            return
        self.loading = False
        self._restore_run = False
        if self.summary is None:
            self.run.stride = 1
            self.run.frame_start = 0
            self.run.frame_stop = None
            self.run.output_dir = ""
        self.preview.cancel_load()
        self.loadCancelled.emit()
        self.stateChanged.emit()
        self.stepsChanged.emit()

    def use_demo(self, directory: str) -> None:
        """Generate the synthetic demo system (in a worker thread) and open it."""
        self._supersede_active_run()
        self._supersede_active_task()

        def job(progress, cancelled):
            from engine.synthetic import make_demo_system

            os.makedirs(directory, exist_ok=True)
            gro = os.path.join(directory, "demo.gro")
            xtc = os.path.join(directory, "demo.xtc")
            with _DEMO_WRITE_LOCK:
                if not (os.path.isfile(gro) and os.path.isfile(xtc)):
                    progress(0, 2, "Generating a synthetic hydrated solute…")
                    make_demo_system().write(directory, "demo", "xtc")
            return gro, xtc

        self._start_task("demo", job)

    def _on_demo_ready(self, paths) -> None:
        self.open_inputs(paths[0], paths[1])
        self.message.emit("Demo loaded: a synthetic solute in water (not a real simulation).", "info")

    def _on_task_progress(self, cur: int, tot: int, msg: str) -> None:
        if self._pending_task_epoch != self._task_epoch or not self._pending_task_name:
            return
        self.taskProgress.emit(self._pending_task_name, cur, tot, msg)

    def _on_task_finished(self, result) -> None:
        if self._pending_task_epoch != self._task_epoch or not self._pending_task_name:
            return
        name = self._pending_task_name
        expected_result = self._pending_task_result
        self._pending_task_epoch = -1
        self._pending_task_name = ""
        self._pending_task_result = None
        self._task_name = ""
        if name == "demo":
            self._on_demo_ready(result)
            return
        if name in ("export_data", "export_report"):
            if expected_result is not None and expected_result is self.last_complete_result:
                self._last_complete_exported = True
            if (
                not self.running
                and self.result is not None
                and (expected_result is None or expected_result is self.result)
            ):
                self.exported = True
                if self.result is self.last_complete_result:
                    self._last_complete_exported = True
                self.stateChanged.emit()
                self.stepsChanged.emit()
        self.taskDone.emit(name, result)

    def _on_task_failed(self, msg: str, trace: str) -> None:
        if self._pending_task_epoch != self._task_epoch or not self._pending_task_name:
            return
        name = self._pending_task_name
        self._pending_task_epoch = -1
        self._pending_task_name = ""
        self._pending_task_result = None
        self._task_name = ""
        self.taskFailed.emit(name, msg)

    def _on_loaded(self, summary: dict) -> None:
        self.loading = False
        self.summary = summary
        sv = self.solvent
        if sv.auto:
            if summary["water_resnames"]:
                sv.resnames = list(summary["water_resnames"])
            sv.probe_selection = summary["probe_selection"]
        # a sensible default anchor, so the first screen after import already shows a zone
        if not self.zone.anchor.strip() and summary["components"]:
            ligands = [c for c in summary["components"] if c["kind"] == "ligand"]
            pick = ligands[0] if ligands else summary["components"][0]
            self.zone.anchor = pick["selection"]
            self.zone.name = "Zone"
        if self._restore_run:  # settings came from a project file: they are the user's, not defaults to recompute
            self._restore_run = False
        else:
            self.run.frame_stop = None
            self.run.stride = 1
        self.summaryReady.emit(summary)
        self.zoneChanged.emit()
        self.stateChanged.emit()
        self.stepsChanged.emit()
        self._emit_issues()
        self.refresh_selection()

    def _on_load_failed(self, msg: str) -> None:
        self.loading = False
        self.summary = None
        self._restore_run = False
        if self.summary is None:
            self.run.stride = 1
            self.run.frame_start = 0
            self.run.frame_stop = None
            self.run.output_dir = ""
        self.summaryFailed.emit(msg)
        self.stateChanged.emit()
        self.stepsChanged.emit()

    def _on_load_cancelled(self) -> None:
        if not self.loading:
            return
        self.loading = False
        self._restore_run = False
        if self.summary is None:
            self.run.stride = 1
            self.run.frame_start = 0
            self.run.frame_stop = None
            self.run.output_dir = ""
        self.loadCancelled.emit()
        self.stateChanged.emit()
        self.stepsChanged.emit()

    def _on_series_ready(self, out) -> None:
        if isinstance(out, dict) and out.get("ok"):
            self._has_preview = True
            self.stateChanged.emit()
        self.seriesReady.emit(out)

    # ------------------------------------------------------------------------------------ zone
    def set_zone(self, **kw) -> None:
        changed = False
        for k, v in kw.items():
            if getattr(self.zone, k) != v:
                setattr(self.zone, k, v)
                changed = True
        if changed:
            self.result_stale()
            self.zoneChanged.emit()
            if "anchor" in kw:
                self.refresh_selection()
            self._emit_issues()
            if self.result is not None and self.is_stale():
                self.resultInvalidated.emit("zone")
            self.stateChanged.emit()
            self.stepsChanged.emit()

    def set_solvent(self, **kw) -> None:
        changed = False
        for k, v in kw.items():
            if getattr(self.solvent, k) != v:
                setattr(self.solvent, k, v)
                changed = True
        if kw and self.solvent.auto:
            self.solvent.auto = False
        if changed:
            self.result_stale()
            self.settingsChanged.emit()
            self._emit_issues()
            if self.result is not None and self.is_stale():
                self.resultInvalidated.emit("solvent")
            self.stateChanged.emit()
            self.stepsChanged.emit()

    def set_run(self, **kw) -> None:
        changed = False
        for k, v in kw.items():
            if getattr(self.run, k) != v:
                setattr(self.run, k, v)
                changed = True
        if changed:
            self.result_stale()
            self.settingsChanged.emit()
            self._emit_issues()
            if self.result is not None and self.is_stale():
                self.resultInvalidated.emit("run")
            self.stateChanged.emit()
            self.stepsChanged.emit()

    def result_stale(self) -> None:
        pass  # results are kept (and shown) until the next run; the Run card marks settings as changed

    def refresh_selection(self) -> None:
        if self.summary is None:
            return
        self.preview.ask_selection(self.zone.anchor)

    def _on_selection_info(self, info: dict) -> None:
        if info["selection"].strip() != self.zone.anchor.strip():
            return
        self.selection_ok = bool(info["ok"])
        self.selection_message = info["message"]
        self.selectionInfo.emit(info)
        self._emit_issues()
        self.stepsChanged.emit()

    # ------------------------------------------------------------------------------------ validation
    def effective_frames(self) -> int:
        if self.summary is None:
            return 0
        n = int(self.summary["n_frames"])
        stop = n if self.run.frame_stop is None else min(self.run.frame_stop, n)
        return max(0, len(range(max(self.run.frame_start, 0), stop, max(1, self.run.stride))))

    def effective_dt(self) -> Optional[float]:
        if self.summary is None:
            return None
        dt = self.run.dt_override if self.run.dt_override else self.summary["timing"].get("dt_median")
        if dt is None:
            return None
        return float(dt) * max(1, self.run.stride)

    def issues(self) -> List[Issue]:
        out: List[Issue] = []
        s = self.summary
        if s is None:
            return out
        for note in s.get("notes", []):
            out.append(Issue("warn", "input.note", note))
        if not self.zone.anchor.strip():
            out.append(Issue("error", "zone.anchor", "Choose what the zone surrounds: pick a part above or type a selection."))
        elif self.selection_ok is False:
            out.append(Issue("error", "zone.selection", self.selection_message or "The selection matches no atoms."))
        if self.zone.cutoff <= 0:
            out.append(Issue("error", "zone.cutoff", "The cutoff must be positive."))
        if any(float(r) <= 0 for r in self.zone.shells):
            out.append(Issue("error", "zone.shells", "All shell radii must be positive."))
        if self.zone.anchor_b.strip() and float(self.zone.cutoff_b) <= 0:
            out.append(Issue("error", "zone.cutoff_b", "The second cutoff must be positive."))
        lim = s.get("min_image_limit")
        if lim and self.zone.cutoff > lim:
            out.append(Issue("warn", "zone.halfbox", f"The cutoff {self.zone.cutoff:g} Å exceeds half the box ({lim:.1f} Å): the zone would overlap its own periodic image."))
        if s["water_resnames"] and not set(self.solvent.resnames) & set(s["water_resnames"]) and not self.solvent.include_ions:
            found = ", ".join(s["water_resnames"])
            out.append(Issue("error", "solvent.names", f"None of the solvent names match this system (found: {found}).", f"Use {found}",
                             lambda: self.set_solvent(resnames=list(s["water_resnames"]), probe_selection=s["probe_selection"])))
        if not s["water_resnames"] and not self.solvent.resnames:
            out.append(Issue("error", "solvent.none", "No solvent residues are defined."))
        n = self.effective_frames()
        if n == 0:
            out.append(Issue("error", "run.window", "The frame window selects no frames."))
        elif n == 1:
            out.append(Issue("warn", "run.oneframe", "One frame only: residence times and rates need at least two frames."))
        elif n > 3000 and self.run.stride == 1:
            suggested = max(2, n // 2000)
            dt = s["timing"].get("dt_median")
            dt_info = f", Δt_eff = {float(dt) * suggested:g} ps" if dt is not None else ""
            out.append(
                Issue(
                    "warn",
                    "run.large_trajectory",
                    f"Large trajectory ({n:,} frames at stride 1). Using all frames; stride {suggested} "
                    f"({n // suggested:,} samples{dt_info}) is faster but coarsens time resolution.",
                    f"Use stride {suggested}",
                    lambda s_val=suggested: self.set_run(stride=s_val),
                )
            )
        if s.get("time_assumed"):
            out.append(Issue("warn", "time.assumed", "This format has no time stamps: durations assume 1 ps per frame until you set the frame interval (Run settings → Advanced)."))
        if self.run.density and not (self.run.density_align or self.zone.anchor.strip()):
            out.append(Issue("error", "density.align", "A density map needs a selection to superpose on."))
        return out

    def _emit_issues(self) -> None:
        self.issuesChanged.emit(self.issues())

    def can_run(self) -> bool:
        return (self.summary is not None and not self.running and not self.loading and self.zone.is_defined
                and not any(i.level == "error" for i in self.issues()))

    # ------------------------------------------------------------------------------------ project
    def signature(self) -> str:
        """Everything that changes the numbers (not where they are written or UI-only flags)."""
        return json.dumps(
            {
                "z": self.zone.__dict__,
                "s": self.solvent.to_config().to_dict(),
                "r": {
                    k: v
                    for k, v in self.run.__dict__.items()
                    if k not in ("output_dir", "report_format")
                },
            },
            sort_keys=True,
            default=str,
        )

    def is_stale(self) -> bool:
        """True when results are on screen but the settings were changed after they were produced."""
        return self.result is not None and self.signature() != self._run_signature

    def window_frames(self) -> List[int]:
        if self.summary is None:
            return []
        n = int(self.summary["n_frames"])
        stop = n if self.run.frame_stop is None else min(self.run.frame_stop, n)
        return list(range(max(self.run.frame_start, 0), stop, max(1, self.run.stride)))

    def set_preview_frame(self, frame: int, prev: Optional[int] = None) -> None:
        self.preview_frame = int(frame)
        self.ask_scene(self.preview_frame, prev)

    def build_project(self) -> ProjectConfig:
        assert self.topology is not None
        inputs = InputConfig(topology=self.topology, trajectory=self.trajectory)
        return model.build_project(inputs, self.solvent, self.zone, self.run)

    def scene_request(self, frame: int, prev_frame: Optional[int] = None) -> dict:
        sels, soz = self.zone.compile() if self.zone.is_defined else ({}, None)
        zone = None
        if soz is not None:
            zone = {"selections": {k: v.to_dict() for k, v in sels.items()}, "soz": soz.to_dict()}
        return {"frame": frame, "prev_frame": prev_frame, "solvent": self.solvent.to_config().to_dict(), "zone": zone}

    def ask_scene(self, frame: int, prev_frame: Optional[int] = None) -> None:
        if self.summary is not None:
            self.preview.ask_scene(self.scene_request(frame, prev_frame))

    def ask_series(self, max_frames: int = 80) -> None:
        """Occupancy of the current zone over ~max_frames evenly spaced frames of the analysis window (live preview)."""
        if self.summary is None or not self.zone.is_defined or self.selection_ok is False:
            return
        n = int(self.summary["n_frames"])
        stop = n if self.run.frame_stop is None else min(self.run.frame_stop, n)
        window = list(range(max(self.run.frame_start, 0), stop, max(1, self.run.stride)))
        if not window:
            return
        if len(window) > max_frames:
            window = [window[int(round(i))] for i in np.linspace(0, len(window) - 1, max_frames)]
        sels, soz = self.zone.compile()
        zone = {"selections": {k: v.to_dict() for k, v in sels.items()}, "soz": soz.to_dict()}
        self.preview.ask_series({"frames": window, "solvent": self.solvent.to_config().to_dict(), "zone": zone})

    def ask_curve(self, frame: int) -> None:
        if self.summary is not None and self.zone.anchor.strip() and self.selection_ok is not False:
            self.preview.ask_curve({"frame": frame, "anchor": self.zone.anchor, "solvent": self.solvent.to_config().to_dict()})

    # ------------------------------------------------------------------------------------ run
    def start_run(self) -> None:
        self.beforeRun.emit()
        if not self.can_run():
            return
        project = self.build_project()
        epoch = self._run_epoch
        self._pending_run_epoch = epoch
        self._pending_run_project = project
        self._pending_run_signature = self.signature()
        self._prev_exported = self.exported
        self.running = True
        self.cancelling = False
        self.partial_result = None
        self._partial_project = None
        self._partial_signature = ""
        self.exported = False
        self.runStarted.emit()
        self.stateChanged.emit()
        self.stepsChanged.emit()
        cmd = "SOZLab Workbench"

        def job(progress, cancelled):
            from engine.analysis import RunCancelledError

            try:
                return SOZAnalysisEngine(project).run(
                    progress=progress,
                    cancel_flag=cancelled,
                    logger=None,
                    command_line=cmd,
                    use_cache=False,
                    write_density_to_output=False,
                    metrics_cb=lambda payload, ep=epoch: self._liveMetricsInternal.emit((ep, payload)),
                )
            except RunCancelledError:
                return None  # cancelled before the first frame: nothing to show, and not an error

        self.runner.start(job)

    def _on_live_metrics(self, payload: object) -> None:
        if isinstance(payload, tuple) and len(payload) == 2 and isinstance(payload[0], int):
            ep, data = payload
            if ep != self._run_epoch:
                return
            payload = data
        elif self._pending_run_epoch != self._run_epoch:
            return
        if self.running:
            self.runLiveMetrics.emit(payload)

    def cancel_run(self) -> None:
        if not self.running:
            return
        if not self.cancelling:
            self.cancelling = True
            self.runCancelling.emit()
            self.stateChanged.emit()
            self.stepsChanged.emit()
        self.runner.cancel()

    def _on_run_finished(self, result: Optional[AnalysisResult]) -> None:
        if self._pending_run_epoch != self._run_epoch:
            return
        self.running = False
        self.cancelling = False
        proj = self._pending_run_project
        sig = self._pending_run_signature
        self._pending_run_project = None
        self._pending_run_signature = ""
        if result is None:
            self.result = self.last_complete_result
            self.run_project = self._last_complete_project
            self._run_signature = self._last_complete_signature
            self.exported = self._last_complete_exported if self.result is not None else False
            msg = (
                "Run cancelled before any frame was analysed; previous complete results preserved."
                if self.last_complete_result is not None
                else "Run cancelled before any frame was analysed; nothing was kept."
            )
            self.message.emit(msg, "info")
            self.runCancelled.emit()
            self.stateChanged.emit()
            self.stepsChanged.emit()
            return
        if not getattr(result, "complete", True):
            self.partial_result = result
            self._partial_project = proj
            self._partial_signature = sig
            if self.last_complete_result is not None:
                self.result = self.last_complete_result
                self.run_project = self._last_complete_project
                self._run_signature = self._last_complete_signature
                self.exported = self._last_complete_exported
                self.message.emit(
                    "Run cancelled mid-way; previous complete results preserved (partial result available).",
                    "info",
                )
                self.runCancelled.emit()
                self.stateChanged.emit()
                self.stepsChanged.emit()
                return
            self.result = result
            self.run_project = proj
            self._run_signature = sig
            self.exported = False
            self.resultReady.emit(result)
            self.stateChanged.emit()
            self.stepsChanged.emit()
            return
        self.last_complete_result = result
        self._last_complete_project = proj
        self._last_complete_signature = sig
        self._last_complete_exported = False
        self.partial_result = None
        self._partial_project = None
        self._partial_signature = ""
        self.result = result
        self.run_project = proj
        self._run_signature = sig
        self.exported = False
        if result.soz_results:
            self._add_snapshot(result)
        self.resultReady.emit(result)
        self.stateChanged.emit()
        self.stepsChanged.emit()

    def _on_run_failed(self, msg: str, trace: str) -> None:
        if self._pending_run_epoch != self._run_epoch:
            return
        self.running = False
        self.cancelling = False
        self._pending_run_project = None
        self._pending_run_signature = ""
        if self.result is not None and self.result is self.last_complete_result:
            self.exported = self._last_complete_exported
        self.runFailed.emit(msg)
        self.stateChanged.emit()
        self.stepsChanged.emit()

    def restore_last_complete(self) -> bool:
        self.partial_result = None
        self._partial_project = None
        self._partial_signature = ""
        self.result = self.last_complete_result
        self.run_project = self._last_complete_project
        self._run_signature = self._last_complete_signature
        self.exported = self._last_complete_exported if self.result is not None else False
        if self.result is not None:
            self.resultReady.emit(self.result)
        self.stateChanged.emit()
        self.stepsChanged.emit()
        return self.result is not None

    def keep_partial_result(self) -> bool:
        if self.partial_result is None:
            return False
        self.result = self.partial_result
        self.run_project = self._partial_project
        self._run_signature = self._partial_signature
        self.exported = False
        self.resultReady.emit(self.result)
        self.stateChanged.emit()
        self.stepsChanged.emit()
        return True

    # ------------------------------------------------------------------------------------ history / compare
    def _add_snapshot(self, result: AnalysisResult) -> None:
        name = next(iter(result.soz_results))
        z = result.soz_results[name]
        self._snap_counter += 1
        a = self.run_project.analysis if self.run_project else None
        settings = {"zone": self.zone.describe(), "cutoff_A": self.zone.cutoff, "stride": a.stride if a else None,
                    "frames": int(result.qc_summary.get("frames_analysed", 0)),
                    "gap_time_ps": a.gap_tolerance_time if a else None, "blocks": a.uncertainty_blocks if a else None,
                    "density": bool(result.density_results)}
        snap = Snapshot(
            id=self._snap_counter, label=f"Run {self._snap_counter}", created=time.strftime("%H:%M:%S"), settings=settings,
            key=_key_results(result), times_ps=z.per_frame["time"].to_numpy(float) if not z.per_frame.empty else np.empty(0),
            n_solvent=z.per_frame["n_solvent"].to_numpy(float) if not z.per_frame.empty else np.empty(0),
            survival=z.survival, run_id=str(result.provenance.get("run_id", "")),
        )
        self.snapshots.append(snap)
        if len(self.snapshots) > 12:
            self.snapshots = [s for s in self.snapshots if s.pinned][-6:] + self.snapshots[-6:]
        self.snapshotsChanged.emit()

    def pin(self, snap_id: int, pinned: bool = True) -> None:
        for s in self.snapshots:
            if s.id == snap_id:
                s.pinned = pinned
        self.snapshotsChanged.emit()

    # ------------------------------------------------------------------------------------ export
    def export_data(self, directory: str) -> bool:
        assert self.result is not None and self.run_project is not None
        project = self.run_project
        result = self.result
        out_dir = directory

        def job(progress, cancelled):
            import copy

            from engine.export import export_results

            p = copy.deepcopy(project)
            p.outputs.output_dir = out_dir
            progress(0, 1, "Writing data…")
            return export_results(result, p, allow_partial=not result.complete)

        return self._start_task("export_data", job, result_ref=result)

    def export_report(self, directory: str) -> bool:
        assert self.result is not None and self.run_project is not None
        project, result, out_dir = self.run_project, self.result, directory

        def job(progress, cancelled):
            import copy

            from engine.export import export_results

            p = copy.deepcopy(project)
            p.outputs.output_dir = out_dir
            progress(0, 1, "Writing data and report…")
            paths = export_results(result, p, allow_partial=not result.complete,
                                   include_report=True, command_line="SOZLab Workbench")
            return paths["report"]

        return self._start_task("export_report", job, result_ref=result)

    def extract_frames(self, rule: str, directory: str, fmt: str = "xtc", min_run: int = 1, gap: int = 0) -> bool:
        assert self.result is not None and self.run_project is not None
        project, result = self.run_project, self.result
        name = next(iter(result.soz_results))

        def job(progress, cancelled):
            import MDAnalysis as mda

            from engine.extract import select_from_result, write_extracted_trajectory

            sel = select_from_result(result, name, rule, min_run_length=min_run, gap_tolerance=gap)
            if not sel.frame_indices:
                raise ValueError("The rule selects no frames. Lower the threshold.")
            u = mda.Universe(project.inputs.topology, project.inputs.trajectory)
            return write_extracted_trajectory(u, sel, directory, fmt=fmt, progress_cb=progress, cancel=cancelled,
                                              topology_path=project.inputs.topology, trajectory_path=project.inputs.trajectory)

        return self._start_task("extract", job)

    def preview_extraction(self, rule: str, min_run: int = 1, gap: int = 0):
        from engine.extract import select_from_result

        name = next(iter(self.result.soz_results))
        return select_from_result(self.result, name, rule, min_run_length=min_run, gap_tolerance=gap)

    def _start_task(self, name: str, job, *, result_ref: Optional[AnalysisResult] = None) -> bool:
        if self.tasks.running:
            self.message.emit("Another task is still running.", "warn")
            return False
        epoch = self._task_epoch
        prev_epoch = self._pending_task_epoch
        prev_name = self._pending_task_name
        prev_result = self._pending_task_result
        self._pending_task_epoch = epoch
        self._pending_task_name = name
        self._pending_task_result = result_ref
        try:
            self.tasks.start(job)
        except Exception:
            self._pending_task_epoch = prev_epoch
            self._pending_task_name = prev_name
            self._pending_task_result = prev_result
            raise
        if self._pending_task_epoch == epoch and self._pending_task_name == name:
            self._task_name = name
        return True

    # ------------------------------------------------------------------------------------ project files
    def save_project(self, path: str) -> None:
        """One file format for both front ends: a plain SOZLab project (what ``sozlab-cli run --project`` reads) plus a
        ``workbench`` block holding the Workbench's own state (zone chips, advanced settings). The CLI ignores the block."""
        data = self.build_project().to_dict()
        data["workbench"] = {"version": 1, "zone": dict(self.zone.__dict__), "solvent": dict(self.solvent.__dict__),
                             "run": dict(self.run.__dict__)}
        with open(path, "w", encoding="utf-8") as handle:
            json.dump(data, handle, indent=2, default=str)

    def load_project(self, path: str) -> None:
        with open(path, "r", encoding="utf-8") as handle:
            data = json.load(handle)
        if not isinstance(data, dict):
            raise ValueError("Project file must contain a JSON object.")
        inp = data["inputs"]
        if not isinstance(inp, dict) or not isinstance(inp.get("topology"), str) or not inp["topology"].strip():
            raise ValueError("Project inputs must specify a non-empty 'topology' path.")
        if inp.get("trajectory") is not None and not isinstance(inp.get("trajectory"), str):
            raise ValueError("Project 'trajectory' must be a string path or null.")
        wb = data.get("workbench")
        if wb is not None and not isinstance(wb, dict):
            raise ValueError("Project 'workbench' section must be a JSON object.")
        new_zone = ZoneSpec()
        new_solvent = SolventSpec()
        new_run = RunSpec()
        if wb is not None:
            for key in ("zone", "solvent", "run"):
                sub = wb.get(key)
                if sub is not None and not isinstance(sub, dict):
                    raise ValueError(f"Project 'workbench.{key}' section must be a JSON object.")
        if wb:
            for obj, key in ((new_zone, "zone"), (new_solvent, "solvent"), (new_run, "run")):
                valid_fields = {f.name for f in fields(obj)}
                for k, v in (wb.get(key) or {}).items():
                    if k in valid_fields:
                        setattr(obj, k, _coerce_wb_field(key, k, v, getattr(obj, k)))
            new_solvent.auto = False
        proj = None if wb else ProjectConfig.from_dict(data)
        self._supersede_active_run()
        self._supersede_active_task()

        self.zone = new_zone
        self.solvent = new_solvent
        self.run = new_run

        if not wb:  # a plain SOZLab project (CLI / v2.0 / v2.1)
            assert proj is not None
            _populate_zone_from_soz(self.zone, proj)
            self.solvent.resnames = list(proj.solvent.water_resnames)
            self.solvent.probe_selection = proj.solvent.probe.selection
            self.solvent.probe_position = proj.solvent.probe.position
            self.solvent.include_ions = bool(proj.solvent.include_ions)
            self.solvent.ion_resnames = list(proj.solvent.ion_resnames)
            self.solvent.auto = False  # the project names its solvent explicitly: do not overwrite it with detection

            self.run.frame_start = int(proj.analysis.frame_start)
            self.run.frame_stop = None if proj.analysis.frame_stop is None else int(proj.analysis.frame_stop)
            self.run.stride = max(1, int(proj.analysis.stride))
            self.run.gap_time = float(proj.analysis.gap_tolerance_time or 0.0)
            self.run.blocks = int(proj.analysis.uncertainty_blocks)
            self.run.stride_sensitivity = bool(proj.analysis.stride_sensitivity)
            self.run.workers = int(proj.analysis.workers or 0)
            self.run.dt_override = None if proj.analysis.dt_override is None else float(proj.analysis.dt_override)
            self.run.output_dir = str(proj.outputs.output_dir or "")
            self.run.report_format = str(proj.outputs.report_format or "html")
            self.run.write_per_frame = bool(proj.outputs.write_per_frame)
            if proj.density_maps:
                dm = proj.density_maps[0]
                self.run.density = True
                self.run.density_spacing = float(dm.grid_spacing)
                self.run.density_padding = float(dm.region_padding)
                self.run.density_species = str(dm.species_selection or "")
                self.run.density_align = str(dm.align_selection or "")
        self.open_inputs(inp["topology"], inp.get("trajectory"), _restore_run=True)

    def shutdown(self) -> None:
        self._supersede_active_run()
        self._supersede_active_task()
        self.loading = False
        self.preview.shutdown()
        self.runner.shutdown()
        self.tasks.shutdown()


def _coerce_wb_field(section: str, key: str, val: object, default: object) -> object:
    if section == "run" and key == "frame_stop":
        if val is None:
            return None
        if isinstance(val, bool) or not isinstance(val, int):
            raise ValueError(f"Invalid integer value for workbench.{section}.{key}: {val!r}")
        return int(val)
    if section == "run" and key == "dt_override":
        if val is None:
            return None
        if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(float(val)):
            raise ValueError(f"Invalid float value for workbench.{section}.{key}: {val!r}")
        return float(val)
    if isinstance(default, bool):
        if not isinstance(val, bool):
            raise ValueError(f"Invalid boolean value for workbench.{section}.{key}: {val!r}")
        return val
    if isinstance(default, int):
        if isinstance(val, bool) or not isinstance(val, int):
            raise ValueError(f"Invalid integer value for workbench.{section}.{key}: {val!r}")
        return int(val)
    if isinstance(default, float):
        if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(float(val)):
            raise ValueError(f"Invalid float value for workbench.{section}.{key}: {val!r}")
        return float(val)
    if isinstance(default, str):
        if not isinstance(val, str):
            raise ValueError(f"Invalid string value for workbench.{section}.{key}: {val!r}")
        return val
    if isinstance(default, list):
        if not isinstance(val, list):
            raise ValueError(f"Invalid list value for workbench.{section}.{key}: {val!r}")
        if section == "zone" and key == "shells":
            out_floats: List[float] = []
            for item in val:
                if isinstance(item, bool) or not isinstance(item, (int, float)) or not math.isfinite(float(item)):
                    raise ValueError(f"Invalid float element in workbench.{section}.{key}: {item!r}")
                out_floats.append(float(item))
            return out_floats
        out_strs: List[str] = []
        for item in val:
            if not isinstance(item, str):
                raise ValueError(f"Invalid string element in workbench.{section}.{key}: {item!r}")
            out_strs.append(item)
        return out_strs
    return val


def _populate_zone_from_soz(zone: ZoneSpec, proj: ProjectConfig) -> None:
    if not proj.sozs:
        return
    soz = proj.sozs[0]
    zone.name = soz.name
    root = soz.root

    def _apply_node(node, target: str) -> None:
        sel_label = node.params.get("selection_label") or node.params.get("seed_label") or node.params.get("seed")
        spec = proj.selections.get(sel_label) if sel_label else None
        sel_str = (spec.selection or "") if spec is not None else ""
        updating = bool(spec.updating) if spec is not None else False
        unit = str(node.params.get("unit", "A"))
        probe_mode = str(node.params.get("probe_mode", node.params.get("atom_mode", "probe")))
        if node.type == "distance":
            cut = to_internal_length(float(node.params.get("cutoff", 3.5)), unit)
            if target == "a":
                zone.anchor = sel_str
                zone.cutoff = cut
                zone.updating = updating
                zone.unit = "A"
                zone.probe_mode = probe_mode
            else:
                zone.anchor_b = sel_str
                zone.cutoff_b = cut
        elif node.type == "shell":
            shell_mode = str(node.params.get("mode", "chained")).lower()
            raw_cuts = [to_internal_length(float(c), unit) for c in (node.params.get("cutoffs") or [3.5])]
            cuts = raw_cuts if shell_mode == "chained" else sorted(raw_cuts)
            if target == "a":
                zone.anchor = sel_str
                zone.cutoff = cuts[0]
                zone.shells = cuts[1:]
                zone.shell_mode = shell_mode
                zone.updating = updating
                zone.unit = "A"
                zone.probe_mode = probe_mode
            else:
                zone.anchor_b = sel_str
                zone.cutoff_b = cuts[0]

    if root.type in ("and", "or") and len(root.children) >= 2:
        _apply_node(root.children[0], "a")
        _apply_node(root.children[1], "b")
        zone.combine = root.type.upper()
    elif root.type in ("distance", "shell"):
        _apply_node(root, "a")
