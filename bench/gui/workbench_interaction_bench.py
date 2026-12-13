"""Reproducible GUI interaction, latency, UI-freeze, cancellation, and memory benchmark for SOZLab Workbench.

Measures real WorkbenchWindow + Session interactions under QT_QPA_PLATFORM=offscreen across:
  - demo            (~/.local/share/amazoniaworks-sozlab/demo/demo.{gro,xtc} or generated)
  - large-synthetic (3,600 frames, 8,500 3-atom TIP3P SOL + 14-atom LIG = 25,514 atoms)
  - isovitexin      (real 83,499-atom, 501-frame MD trajectory if present on host)

Usage:
    QT_QPA_PLATFORM=offscreen /home/calderon/.local/share/amazoniaworks-sozlab/venv/bin/python \
        bench/gui/workbench_interaction_bench.py \
        --dataset demo --src-root /path/to/src --label baseline --out /path/to/out.json
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import platform
import shutil
import subprocess
import sys
import tempfile
import time
import warnings
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple


def _parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    repo_root = Path(__file__).resolve().parents[2]
    ap = argparse.ArgumentParser(description="Benchmark SOZLab Workbench end-to-end interactions.")
    ap.add_argument("--dataset", required=True, choices=["demo", "large-synthetic", "isovitexin"])
    ap.add_argument("--src-root", default=str(repo_root / "src"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--label", default="run")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--cancel-after-frames", type=int, default=15)
    ap.add_argument("--cache-dir", default="/tmp/sozlab_bench_cache")
    ap.add_argument("--skip-run", action="store_true", default=False)
    return ap.parse_args(argv)


def _configure_src_root(src_root_arg: str) -> Path:
    src_root = Path(src_root_arg).resolve()
    if not src_root.is_dir():
        print(f"ERROR: --src-root does not exist or is not a directory: {src_root}", file=sys.stderr)
        sys.exit(1)
    if not (src_root / "app").is_dir() or not (src_root / "engine").is_dir():
        print(f"ERROR: --src-root must contain 'app/' and 'engine/' packages: {src_root}", file=sys.stderr)
        sys.exit(1)

    repo_src = str((Path(__file__).resolve().parents[2] / "src").resolve())
    src_root_str = str(src_root)
    blocked = {repo_src, src_root_str}

    cleaned: List[str] = []
    for entry in sys.path:
        try:
            resolved = str(Path(entry).resolve()) if entry else ""
        except Exception:
            resolved = entry
        if resolved in blocked:
            continue
        cleaned.append(entry)
    sys.path[:] = [src_root_str] + cleaned

    prev_pp = os.environ.get("PYTHONPATH", "")
    pp_parts = [p for p in prev_pp.split(os.pathsep) if p] if prev_pp else []
    kept_pp: List[str] = []
    for p in pp_parts:
        try:
            resolved = str(Path(p).resolve())
        except Exception:
            resolved = p
        if resolved not in blocked:
            kept_pp.append(p)
    os.environ["PYTHONPATH"] = os.pathsep.join([src_root_str] + kept_pp)
    return src_root


def _read_proc_status_mb() -> Tuple[float, float]:
    """Read exact process VmRSS and VmHWM (MB) strictly from /proc/self/status."""
    vm_rss_kb = 0.0
    vm_hwm_kb = 0.0
    with open("/proc/self/status", "r", encoding="utf-8") as fh:
        for line in fh:
            if line.startswith("VmRSS:"):
                vm_rss_kb = float(line.split()[1])
            elif line.startswith("VmHWM:"):
                vm_hwm_kb = float(line.split()[1])
    return vm_rss_kb / 1024.0, vm_hwm_kb / 1024.0


def _git_commit_for(path: Path) -> str:
    try:
        res = subprocess.run(
            ["git", "-C", str(path), "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        if res.returncode == 0 and res.stdout.strip():
            return res.stdout.strip()
    except Exception:
        pass
    return "unknown"


def _ensure_demo_dataset(cache_dir: Path, seed: int) -> Tuple[str, str, str, float]:
    user_demo = Path.home() / ".local/share/amazoniaworks-sozlab/demo"
    gro = user_demo / "demo.gro"
    xtc = user_demo / "demo.xtc"
    if gro.is_file() and xtc.is_file():
        return str(gro), str(xtc), "resname LIG", 3.5

    demo_cache = cache_dir / "demo"
    c_gro = demo_cache / "demo.gro"
    c_xtc = demo_cache / "demo.xtc"
    if c_gro.is_file() and c_xtc.is_file():
        return str(c_gro), str(c_xtc), "resname LIG", 3.5

    from engine.synthetic import make_demo_system

    demo_cache.mkdir(parents=True, exist_ok=True)
    sys_demo = make_demo_system(n_waters=900, n_frames=200, box=30.0, seed=seed)
    g, x = sys_demo.write(str(demo_cache), "demo", "xtc")
    del sys_demo
    gc.collect()
    return g, x, "resname LIG", 3.5


def _ensure_large_synthetic_dataset(cache_dir: Path, seed: int) -> Tuple[str, str, str, float]:
    """Generate/load cached 3,600-frame, 25,514-atom TIP3P SOL + LIG trajectory using bounded RAM."""
    import MDAnalysis as mda
    import numpy as np
    from engine.synthetic import WATER_TEMPLATE, _build_universe, random_rotations

    n_solute = 14
    n_waters = 8500
    n_frames = 3600
    box_len = 65.0
    dt = 0.5
    diffusion = 0.25

    ds_dir = cache_dir / "large_synthetic_3600f_25514a"
    gro_path = ds_dir / "large.gro"
    xtc_path = ds_dir / "large.xtc"
    meta_path = ds_dir / "meta.json"
    expected_meta = {
        "n_solute_atoms": n_solute,
        "n_waters": n_waters,
        "n_atoms": n_solute + n_waters * 3,
        "n_frames": n_frames,
        "box": box_len,
        "dt": dt,
        "seed": seed,
    }
    if gro_path.is_file() and xtc_path.is_file() and meta_path.is_file():
        try:
            loaded_meta = json.loads(meta_path.read_text(encoding="utf-8"))
            if loaded_meta == expected_meta:
                return str(gro_path), str(xtc_path), "resname LIG", 4.0
        except Exception:
            pass

    ds_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    box_v = np.full(3, box_len, dtype=np.float64)
    center = box_v / 2.0

    # Compact solute cluster matching make_demo_system geometry
    atoms: List[np.ndarray] = []
    while len(atoms) < n_solute:
        cand = rng.normal(scale=2.0, size=3)
        if np.linalg.norm(cand) < 4.2 and all(np.linalg.norm(cand - a) > 1.5 for a in atoms):
            atoms.append(cand)
    solute_local = np.array(atoms, dtype=np.float64)
    solute_local -= solute_local.mean(axis=0)
    solute = (solute_local + center).astype(np.float32)

    # Initial oxygens avoiding close overlap with solute
    oxy = rng.uniform(0.0, 1.0, size=(n_waters, 3)) * box_v
    for _ in range(30):
        d = oxy[:, None, :] - solute[None, :, :]
        d -= np.round(d / box_v) * box_v
        bad = np.linalg.norm(d, axis=2).min(axis=1) < 2.4
        if not bad.any():
            break
        oxy[bad] = rng.uniform(0.0, 1.0, size=(int(bad.sum()), 3)) * box_v

    # Fixed rigid TIP3P orientation per water (O, H1, H2) keeps generation lightweight & fast
    rot = random_rotations(rng, n_waters)
    offsets = np.einsum("nij,aj->nai", rot, WATER_TEMPLATE).astype(np.float32)

    n_atoms = n_solute + n_waters * 3
    frame_pos = np.empty((1, n_atoms, 3), dtype=np.float32)
    frame_pos[0, :n_solute] = solute
    frame_pos[0, n_solute:] = (oxy.astype(np.float32)[:, None, :] + offsets).reshape(n_waters * 3, 3)
    frame_pos %= np.float32(box_len)

    u = _build_universe(n_solute, n_waters, 3, frame_pos, box_v, np.array([0.0, dt], dtype=np.float64))
    tmp_gro = ds_dir / ".tmp_large.gro"
    tmp_xtc = ds_dir / ".tmp_large.xtc"
    u.atoms.write(str(tmp_gro), file_format="gro")

    sigma = float(np.sqrt(2.0 * diffusion * dt))
    dims = np.array([box_len, box_len, box_len, 90.0, 90.0, 90.0], dtype=np.float32)
    buf = np.empty((n_atoms, 3), dtype=np.float32)
    buf[:n_solute] = solute

    with mda.Writer(str(tmp_xtc), n_atoms=n_atoms) as writer:
        for t in range(n_frames):
            buf[n_solute:] = (oxy.astype(np.float32)[:, None, :] + offsets).reshape(n_waters * 3, 3)
            buf %= np.float32(box_len)
            u.atoms.positions = buf
            u.trajectory.ts.dimensions = dims
            u.trajectory.ts.time = float(t * dt)
            writer.write(u.atoms)
            if t + 1 < n_frames:
                oxy = (oxy + rng.normal(scale=sigma, size=oxy.shape)) % box_v

    os.replace(tmp_gro, gro_path)
    os.replace(tmp_xtc, xtc_path)
    meta_path.write_text(json.dumps(expected_meta, indent=2), encoding="utf-8")

    del u, frame_pos, buf, oxy, offsets, rot, solute
    gc.collect()
    return str(gro_path), str(xtc_path), "resname LIG", 4.0


def _resolve_isovitexin_dataset() -> Tuple[str, str, str, float]:
    default_dir = "/home/calderon/md/runs/vitexin-isovitexin-stress-20261020/isovitexin"
    iso_dir = Path(os.environ.get("SOZLAB_ISOVITEXIN_DIR", default_dir))
    gro = iso_dir / "production.gro"
    xtc = iso_dir / "production.xtc"
    if not gro.is_file() or not xtc.is_file():
        print(
            f"ERROR: isovitexin dataset files missing under {iso_dir} "
            f"(expected production.gro and production.xtc).",
            file=sys.stderr,
        )
        sys.exit(1)
    return str(gro), str(xtc), "protein and resid 1-10", 3.5


def _prepare_dataset(name: str, cache_dir: Path, seed: int) -> Tuple[str, str, str, float]:
    if name == "demo":
        return _ensure_demo_dataset(cache_dir, seed)
    if name == "large-synthetic":
        return _ensure_large_synthetic_dataset(cache_dir, seed)
    if name == "isovitexin":
        return _resolve_isovitexin_dataset()
    raise ValueError(f"Unsupported dataset: {name}")


def main(argv: Optional[List[str]] = None) -> int:
    args = _parse_args(argv)
    src_root = _configure_src_root(args.src_root)
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    warnings.filterwarnings("ignore")

    import app  # noqa: E402
    import engine  # noqa: E402

    eng_file = Path(engine.__file__).resolve()
    app_file = Path(app.__file__).resolve()
    if not eng_file.is_relative_to(src_root) or not app_file.is_relative_to(src_root):
        print(
            f"ERROR: Import isolation failed. engine={eng_file}, app={app_file}, expected under {src_root}",
            file=sys.stderr,
        )
        return 1

    import numpy as np  # noqa: E402
    from PyQt6 import QtCore, QtWidgets  # noqa: E402
    from app.workbench.theme import Theme  # noqa: E402
    from app.workbench.window import WorkbenchWindow  # noqa: E402

    cache_dir = Path(args.cache_dir).resolve()
    gro_path, xtc_path, target_anchor, target_cutoff = _prepare_dataset(args.dataset, cache_dir, args.seed)
    gc.collect()

    qt_app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    theme = Theme.instance()
    theme.mode = "dark"
    theme.reduce_motion = True
    theme.apply(qt_app)

    tmp_demo = tempfile.mkdtemp(prefix="sozlab_bench_win_")
    win = WorkbenchWindow(demo_dir=tmp_demo)
    win.resize(1366, 800)
    win.show()

    def pump_ms(ms: float) -> None:
        deadline = time.perf_counter() + ms / 1000.0
        while time.perf_counter() < deadline:
            qt_app.processEvents()
            time.sleep(0.004)

    def wait_until(cond: Callable[[], bool], timeout_s: float, what: str, sleep_s: float = 0.004) -> None:
        deadline = time.perf_counter() + timeout_s
        while time.perf_counter() < deadline:
            qt_app.processEvents()
            if cond():
                return
            time.sleep(sleep_s)
        raise TimeoutError(f"Timed out after {timeout_s:.1f}s waiting for {what}")

    def flush_single_shot() -> None:
        done = {"ok": False}
        QtCore.QTimer.singleShot(0, lambda: done.__setitem__("ok", True))
        wait_until(lambda: done["ok"], 30.0, "event loop singleShot flush", sleep_s=0.001)

    class StallMonitor(QtCore.QObject):
        def __init__(self, parent=None):
            super().__init__(parent)
            self.timer = QtCore.QTimer(self)
            self.timer.setInterval(10)
            self.timer.timeout.connect(self._on_tick)
            self.active = False
            self.last_tick = time.perf_counter()
            self.max_freeze_ms = 0.0
            self.stall_count_gt_50ms = 0

        def start(self) -> None:
            self.last_tick = time.perf_counter()
            self.active = True
            self.timer.start()

        def stop(self) -> None:
            self.active = False
            self.timer.stop()

        def _on_tick(self) -> None:
            now = time.perf_counter()
            if self.active:
                gap_ms = (now - self.last_tick) * 1000.0
                if gap_ms > self.max_freeze_ms:
                    self.max_freeze_ms = gap_ms
                if gap_ms > 50.0:
                    self.stall_count_gt_50ms += 1
            self.last_tick = now

    stall = StallMonitor(win)
    pump_ms(120)

    vm_rss_before_mb, _ = _read_proc_status_mb()
    stall.start()

    session = win.session
    state: Dict[str, Any] = {
        "summary_t": None,
        "summary_failed": None,
        "scene_count": 0,
        "last_scene_t": None,
        "last_scene_out": None,
        "series_count": 0,
        "last_series_t": None,
        "sel_count": 0,
        "result_t": None,
        "result_obj": None,
        "result_freeze_s": 0.0,
        "run_failed": None,
        "progress_cur": 0,
        "run_cancelling_t": None,
        "run_cancelled_t": None,
    }

    def _on_summary(s: dict) -> None:
        if state["summary_t"] is None:
            state["summary_t"] = time.perf_counter()

    def _on_summary_failed(msg: str) -> None:
        state["summary_failed"] = msg

    def _on_scene(out: dict) -> None:
        if out.get("ok"):
            state["scene_count"] += 1
            state["last_scene_t"] = time.perf_counter()
            state["last_scene_out"] = out

    def _on_series(out: dict) -> None:
        if out.get("ok"):
            state["series_count"] += 1
            state["last_series_t"] = time.perf_counter()

    def _on_sel(_info: dict) -> None:
        state["sel_count"] += 1

    def _on_result(res: Any) -> None:
        now = time.perf_counter()
        state["result_t"] = now
        state["result_obj"] = res
        state["result_freeze_s"] = max(0.0, now - stall.last_tick)

    def _on_run_failed(msg: str) -> None:
        state["run_failed"] = msg

    def _on_progress(cur: int, tot: int, msg: str) -> None:
        state["progress_cur"] = cur

    def _on_cancelling() -> None:
        if state["run_cancelling_t"] is None:
            state["run_cancelling_t"] = time.perf_counter()

    def _on_cancelled() -> None:
        state["run_cancelled_t"] = time.perf_counter()

    session.summaryReady.connect(_on_summary)
    session.summaryFailed.connect(_on_summary_failed)
    session.sceneReady.connect(_on_scene)
    session.seriesReady.connect(_on_series)
    session.selectionInfo.connect(_on_sel)
    session.resultReady.connect(_on_result)
    session.runFailed.connect(_on_run_failed)
    session.runProgress.connect(_on_progress)
    session.runCancelled.connect(_on_cancelled)
    if hasattr(session, "runCancelling"):
        session.runCancelling.connect(_on_cancelling)

    try:
        # 1. Import & First Useful Preview
        t_open_0 = time.perf_counter()
        session.open_inputs(gro_path, xtc_path)
        wait_until(
            lambda: state["summary_failed"] is not None
            or (state["summary_t"] is not None and state["last_scene_t"] is not None and state["last_series_t"] is not None),
            timeout_s=180.0,
            what="import + first scene + first series",
        )
        if state["summary_failed"] is not None:
            raise RuntimeError(f"Import failed: {state['summary_failed']}")

        t_summary_s = float(state["summary_t"] - t_open_0)
        t_first_scene_s = float(state["last_scene_t"] - t_open_0)
        t_first_series_s = float(state["last_series_t"] - t_open_0)
        stride_default_after_open = int(session.run.stride)
        vm_rss_after_import_mb, _ = _read_proc_status_mb()

        # Ensure dataset's target anchor and cutoff are applied & settled before interaction probes
        if session.zone.anchor.strip() != target_anchor:
            c_scene0, c_ser0, c_sel0 = state["scene_count"], state["series_count"], state["sel_count"]
            win.zone_card.selection.setText(target_anchor)
            session.set_zone(anchor=target_anchor)
            wait_until(lambda: state["sel_count"] > c_sel0, 30.0, "target anchor selectionInfo")
            wait_until(
                lambda: state["scene_count"] > c_scene0 and state["series_count"] > c_ser0,
                120.0,
                "target anchor scene & series",
            )
        if abs(float(session.zone.cutoff) - target_cutoff) > 1e-6:
            c_scene0, c_ser0 = state["scene_count"], state["series_count"]
            win.zone_card.cutoff.setValue(target_cutoff)
            wait_until(
                lambda: state["scene_count"] > c_scene0 and state["series_count"] > c_ser0,
                120.0,
                "target cutoff scene & series",
            )
        pump_ms(320)

        # 2. Cutoff Change Latency
        probe_cutoff = round(target_cutoff + 1.0, 2)
        c_scene0, c_ser0 = state["scene_count"], state["series_count"]
        state["last_scene_t"] = None
        state["last_series_t"] = None
        t_cut_0 = time.perf_counter()
        win.zone_card.cutoff.setValue(probe_cutoff)
        wait_until(
            lambda: state["scene_count"] > c_scene0 and state["series_count"] > c_ser0,
            120.0,
            "cutoff change scene & series",
        )
        cutoff_change_scene_s = float(state["last_scene_t"] - t_cut_0)
        cutoff_change_series_s = float(state["last_series_t"] - t_cut_0)

        # Restore target cutoff and let preview settle
        c_scene0, c_ser0 = state["scene_count"], state["series_count"]
        win.zone_card.cutoff.setValue(target_cutoff)
        wait_until(
            lambda: state["scene_count"] > c_scene0 and state["series_count"] > c_ser0,
            120.0,
            "restore target cutoff scene & series",
        )
        pump_ms(320)

        # 3. Frame Scrub Latency (5 evenly spaced frames)
        wframes = session.window_frames()
        if len(wframes) > 5:
            scrub_indices = [int(x) for x in np.linspace(1, len(wframes) - 1, 5, dtype=int)]
        else:
            scrub_indices = [i % len(wframes) for i in range(1, 6)]
        # Ensure consecutive indices differ and first index differs from current slider value
        cur_slider = win.stage.slider.value()
        scrub_latencies: List[float] = []
        for idx in scrub_indices:
            if idx == cur_slider and len(wframes) > 1:
                idx = (idx + 1) % len(wframes)
            cur_slider = idx
            target_frame = wframes[idx]
            c_scene0 = state["scene_count"]
            t_sc_0 = time.perf_counter()
            win.stage.set_index(idx)
            wait_until(
                lambda tf=target_frame, c0=c_scene0: state["scene_count"] > c0
                and state["last_scene_out"] is not None
                and state["last_scene_out"].get("frame") == tf,
                60.0,
                f"frame scrub to {target_frame}",
            )
            scrub_latencies.append(time.perf_counter() - t_sc_0)
        frame_scrub_median_s = float(np.median(scrub_latencies))
        frame_scrub_p95_s = float(np.percentile(scrub_latencies, 95))

        # Return stage to frame 0 before run
        if len(wframes) > 1 and win.stage.slider.value() != 0:
            c_scene0 = state["scene_count"]
            win.stage.set_index(0)
            wait_until(lambda: state["scene_count"] > c_scene0, 60.0, "reset stage to frame 0")

        # Enforce stride=1 for equal-work comparison & configure temp output dir
        run_out_dir = os.path.join(tmp_demo, "run_out")
        os.makedirs(run_out_dir, exist_ok=True)
        if session.run.stride != 1:
            win.run_card.f_stride.set_value(1, emit=True)
            pump_ms(320)
        win.run_card.f_outdir.set_value(run_out_dir, emit=True)
        pump_ms(60)

        run_total_s: Optional[float] = None
        run_engine_s: Optional[float] = None
        run_mode: Optional[str] = None
        run_workers_used: Optional[int] = None
        run_completion_ui_freeze_s: Optional[float] = None
        tables_tab_switch_s: Optional[float] = None
        tables_mode_switch_s: Optional[float] = None
        mid_run_cancel_s: Optional[float] = None
        cancelling_feedback_ms: Optional[float] = None
        vm_rss_after_run_mb: Optional[float] = None
        cancel_stopped_cleanly: Optional[bool] = None
        result_mean_n_solvent: Optional[float] = None
        result_frames_analysed: Optional[int] = None

        if not args.skip_run:
            # 4. Full Run + UI Freeze Measurement
            win.results.tabbar.setCurrentIndex(0)
            pump_ms(40)
            state["result_t"] = None
            state["result_obj"] = None
            state["run_failed"] = None
            state["result_freeze_s"] = 0.0

            t_run_0 = time.perf_counter()
            session.start_run()
            wait_until(
                lambda: state["run_failed"] is not None
                or (state["result_obj"] is not None and not session.running),
                timeout_s=900.0,
                what="full analysis run",
            )
            if state["run_failed"] is not None:
                raise RuntimeError(f"Analysis run failed: {state['run_failed']}")

            t_before_flush = time.perf_counter()
            flush_single_shot()
            t_after_flush = time.perf_counter()
            run_total_s = float(state["result_t"] - t_run_0)
            run_completion_ui_freeze_s = float(
                max(state["result_freeze_s"], t_after_flush - t_before_flush)
            )

            res = state["result_obj"]
            rinfo = getattr(res, "run_info", {}) or {}
            run_engine_s = float(rinfo.get("seconds", 0.0))
            run_mode = str(rinfo.get("mode", "unknown"))
            run_workers_used = int(rinfo.get("workers_used", 1))
            soz_res = next(iter(res.soz_results.values()))
            result_mean_n_solvent = float(soz_res.summary["mean_n_solvent"])
            result_frames_analysed = int(
                res.qc_summary.get("frames_analysed", soz_res.summary.get("n_frames", 0))
            )
            vm_rss_after_run_mb, _ = _read_proc_status_mb()

            # 5. Tables Tab Switch & Mode Switch
            tables_idx = None
            for i in range(win.results.tabbar.count()):
                if win.results.tabbar.tabText(i) == "Tables":
                    tables_idx = i
                    break
            if tables_idx is None:
                raise RuntimeError("Could not find 'Tables' tab in ResultsPanel.tabbar")

            t_tab_0 = time.perf_counter()
            win.results.tabbar.setCurrentIndex(tables_idx)
            flush_single_shot()
            if len(soz_res.per_solvent) > 0:
                wait_until(
                    lambda: win.results.table.model.rowCount() > 0,
                    60.0,
                    "Tables tab row population",
                    sleep_s=0.001,
                )
            tables_tab_switch_s = float(time.perf_counter() - t_tab_0)

            t_mode_0 = time.perf_counter()
            win.results.table_mode.set_value("visits")
            flush_single_shot()
            tables_mode_switch_s = float(time.perf_counter() - t_mode_0)

            # Switch back to Occupancy tab before cancel probe
            win.results.tabbar.setCurrentIndex(0)
            pump_ms(40)

            # 6. Mid-Run Cancel Probe
            state["progress_cur"] = 0
            state["result_t"] = None
            state["result_obj"] = None
            state["run_failed"] = None
            state["run_cancelling_t"] = None
            state["run_cancelled_t"] = None

            t_r2_0 = time.perf_counter()
            session.start_run()

            def _cancel_trigger_ready() -> bool:
                if not session.running:
                    return True
                if state["progress_cur"] >= args.cancel_after_frames:
                    return True
                return (time.perf_counter() - t_r2_0) >= 0.25

            wait_until(_cancel_trigger_ready, 120.0, "cancel trigger threshold", sleep_s=0.001)

            def _has_cancelling_ui() -> bool:
                if state["run_cancelling_t"] is not None:
                    return True
                st_txt = win.runbar.status.text().lower()
                cb_txt = win.runbar.cancel_btn.text().lower()
                return "cancelling" in st_txt or "cancelling" in cb_txt

            t_cancel_0 = time.perf_counter()
            if session.running:
                session.cancel_run()
                qt_app.processEvents()
            t_feedback: Optional[float] = state["run_cancelling_t"]
            if t_feedback is None and _has_cancelling_ui():
                t_feedback = time.perf_counter()

            deadline = time.perf_counter() + 120.0
            while session.running and time.perf_counter() < deadline:
                qt_app.processEvents()
                if t_feedback is None and _has_cancelling_ui():
                    t_feedback = state["run_cancelling_t"] or time.perf_counter()
                time.sleep(0.002)

            if session.running:
                raise TimeoutError("Timed out waiting for session.running to become False after cancel_run()")
            t_cancel_done = time.perf_counter()
            mid_run_cancel_s = float(t_cancel_done - t_cancel_0)
            if t_feedback is not None:
                cancelling_feedback_ms = float(max(0.0, (t_feedback - t_cancel_0) * 1000.0))
            else:
                cancelling_feedback_ms = float(mid_run_cancel_s * 1000.0)
            cancel_stopped_cleanly = bool((not session.running) and (not session.runner.running))

        stall.stop()
        _, vm_hwm_mb = _read_proc_status_mb()
        if vm_rss_after_run_mb is None:
            vm_rss_after_run_mb = vm_rss_after_import_mb

        summary = session.summary or {}
        payload = {
            "schema_version": "1.0",
            "meta": {
                "label": args.label,
                "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                "src_root": str(src_root),
                "sozlab_version": str(getattr(engine, "__version__", "unknown")),
                "git_commit": _git_commit_for(src_root),
                "python": platform.python_version(),
                "cpu_count": os.cpu_count(),
            },
            "dataset": {
                "name": args.dataset,
                "topology": str(gro_path),
                "trajectory": str(xtc_path),
                "n_atoms": int(summary.get("n_atoms", 0)),
                "n_frames": int(summary.get("n_frames", 0)),
                "anchor": target_anchor,
                "cutoff_A": float(target_cutoff),
                "stride_default_after_open": stride_default_after_open,
                "stride_benchmarked": 1,
            },
            "metrics": {
                "t_summary_s": round(t_summary_s, 4),
                "t_first_scene_s": round(t_first_scene_s, 4),
                "t_first_series_s": round(t_first_series_s, 4),
                "cutoff_change_scene_s": round(cutoff_change_scene_s, 4),
                "cutoff_change_series_s": round(cutoff_change_series_s, 4),
                "frame_scrub_median_s": round(frame_scrub_median_s, 4),
                "frame_scrub_p95_s": round(frame_scrub_p95_s, 4),
                "run_total_s": round(run_total_s, 4) if run_total_s is not None else None,
                "run_engine_s": round(run_engine_s, 4) if run_engine_s is not None else None,
                "run_mode": run_mode,
                "run_workers_used": run_workers_used,
                "run_completion_ui_freeze_s": (
                    round(run_completion_ui_freeze_s, 4) if run_completion_ui_freeze_s is not None else None
                ),
                "max_ui_freeze_ms": round(stall.max_freeze_ms, 2),
                "stall_count_gt_50ms": int(stall.stall_count_gt_50ms),
                "tables_tab_switch_s": (
                    round(tables_tab_switch_s, 4) if tables_tab_switch_s is not None else None
                ),
                "tables_mode_switch_s": (
                    round(tables_mode_switch_s, 4) if tables_mode_switch_s is not None else None
                ),
                "mid_run_cancel_s": round(mid_run_cancel_s, 4) if mid_run_cancel_s is not None else None,
                "cancelling_feedback_ms": (
                    round(cancelling_feedback_ms, 2) if cancelling_feedback_ms is not None else None
                ),
                "vm_rss_before_mb": round(vm_rss_before_mb, 2),
                "vm_rss_after_import_mb": round(vm_rss_after_import_mb, 2),
                "vm_rss_after_run_mb": round(vm_rss_after_run_mb, 2),
                "vm_hwm_mb": round(vm_hwm_mb, 2),
            },
            "invariants": {
                "no_silent_downsampling_on_open": bool(stride_default_after_open == 1),
                "cancel_stopped_cleanly": cancel_stopped_cleanly,
                "result_mean_n_solvent": (
                    round(result_mean_n_solvent, 6) if result_mean_n_solvent is not None else None
                ),
                "result_frames_analysed": result_frames_analysed,
            },
        }

        out_path = Path(args.out).resolve()
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(payload, indent=2))
        return 0
    finally:
        stall.stop()
        for timer_obj in (
            getattr(win, "_preview_timer", None),
            getattr(win.stage, "timer", None),
            getattr(win.zone_card, "_debounce", None),
        ):
            if timer_obj is not None:
                try:
                    timer_obj.stop()
                except Exception:
                    pass
        scene = getattr(win.stage, "scene", None)
        if scene is not None:
            for attr in ("_settle_timer", "_inertia_timer", "_hover_timer", "_cam_emit_timer"):
                t_obj = getattr(scene, attr, None)
                if t_obj is not None:
                    try:
                        t_obj.stop()
                    except Exception:
                        pass

        if session.running:
            try:
                session.cancel_run()
                deadline = time.perf_counter() + 5.0
                while session.running and time.perf_counter() < deadline:
                    qt_app.processEvents()
                    time.sleep(0.01)
            except Exception:
                pass
        for runner in (getattr(session, "runner", None), getattr(session, "tasks", None)):
            if runner is not None and getattr(runner, "running", False):
                try:
                    runner.cancel()
                    if getattr(runner, "thread", None) is not None:
                        runner.thread.quit()
                        runner.thread.wait(5000)
                except Exception:
                    pass
        try:
            session.shutdown()
        except Exception:
            pass
        try:
            win.close()
        except Exception:
            pass
        qt_app.processEvents()
        shutil.rmtree(tmp_demo, ignore_errors=True)


if __name__ == "__main__":
    sys.exit(main())
