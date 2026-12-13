"""M1 F2 tests: worker pool cap, parallel==serial parity, cooperative mid-run cancel, TaskRunner & Session recovery."""
from __future__ import annotations

import os
import subprocess
import time

import pandas as pd
import pytest

from app.workbench.services import TaskRunner
from app.workbench.session import Session
from engine.analysis import SOZAnalysisEngine
from engine.density import run_solute_density
from engine.frames import DEFAULT_AUTO_WORKERS_CAP, DEFAULT_CHUNK, FrameEvaluator, resolve_worker_count, run_frames
from engine.models import (
    AnalysisOptions,
    DensityMapConfig,
    InputConfig,
    OutputConfig,
    ProbeConfig,
    ProjectConfig,
    SelectionSpec,
    SolventConfig,
    SOZDefinition,
    SOZNode,
)
from engine.synthetic import make_demo_system, make_ideal_gas_system


def _make_project(gro, xtc, out_dir, workers=1, parallel_min_seconds=10.0, cutoff=4.0, density=None):
    return ProjectConfig(
        inputs=InputConfig(topology=str(gro), trajectory=str(xtc)),
        solvent=SolventConfig(water_resnames=["SOL"], probe=ProbeConfig(selection="name OW", position="atom")),
        selections={"sel": SelectionSpec(label="sel", selection="resname LIG")},
        sozs=[SOZDefinition("Z", "test", SOZNode("distance", {"selection_label": "sel", "cutoff": cutoff, "unit": "A"}))],
        analysis=AnalysisOptions(workers=workers, parallel_min_seconds=parallel_min_seconds, store_min_distances=True),
        outputs=OutputConfig(output_dir=str(out_dir), write_per_frame=True),
        density_maps=list(density or []),
    )


def test_resolve_worker_count_cap_and_explicit_override(monkeypatch):
    assert DEFAULT_AUTO_WORKERS_CAP == 8
    assert DEFAULT_CHUNK == 12
    monkeypatch.setattr(os, "cpu_count", lambda: 64)
    assert resolve_worker_count(None) == 8
    assert resolve_worker_count(0) == 8
    assert resolve_worker_count(-3) == 8
    assert resolve_worker_count(16) == 16
    assert resolve_worker_count(128) == 64

    monkeypatch.setattr(os, "cpu_count", lambda: 4)
    assert resolve_worker_count(None) == 3

    monkeypatch.setattr(os, "cpu_count", lambda: 1)
    assert resolve_worker_count(None) == 1


def test_parallel_equals_serial_with_new_chunk_and_cap(tmp_path):
    gro, xtc = make_ideal_gas_system(n_waters=200, n_frames=100, box=24.0, seed=7).write(str(tmp_path), "eq", "xtc")
    r_ser = SOZAnalysisEngine(_make_project(gro, xtc, tmp_path / "ser", workers=1, parallel_min_seconds=0.0)).run(use_cache=False)
    r_par = SOZAnalysisEngine(_make_project(gro, xtc, tmp_path / "par", workers=4, parallel_min_seconds=0.0)).run(use_cache=False)
    assert r_ser.qc_summary["parallel"]["mode"] == "serial"
    assert r_par.qc_summary["parallel"]["mode"] == "parallel"
    zs, zp = r_ser.soz_results["Z"], r_par.soz_results["Z"]
    pd.testing.assert_frame_equal(zs.per_frame, zp.per_frame, check_exact=True)
    pd.testing.assert_frame_equal(zs.per_solvent, zp.per_solvent, check_exact=True)
    pd.testing.assert_frame_equal(zs.visits, zp.visits, check_exact=True)


def test_parallel_run_frames_cancel_is_responsive_and_clean(tmp_path):
    gro, xtc = make_ideal_gas_system(n_waters=500, n_frames=240, box=28.0, seed=11).write(str(tmp_path), "c", "xtc")
    proj = _make_project(gro, xtc, tmp_path / "out", workers=4, parallel_min_seconds=0.0)
    ev = FrameEvaluator(proj)
    frames = list(range(240))
    seen = []
    trip = {"t": None}

    def consume(rec):
        seen.append(rec.frame)

    def cancel():
        if len(seen) >= 15:
            if trip["t"] is None:
                trip["t"] = time.perf_counter()
            return True
        return False

    info = run_frames(proj, ev, frames, workers=4, consume=consume, cancel=cancel, parallel_min_seconds=0.0)
    lag = time.perf_counter() - (trip["t"] or time.perf_counter())
    assert info.cancelled is True
    assert info.mode == "parallel"
    assert 15 <= len(seen) < 240
    assert seen == list(range(len(seen)))  # strict contiguous prefix with zero gaps
    assert lag < 2.0, f"Parallel cancel took {lag:.3f}s after trip"

    # Verify zero lingering child processes from this process
    ps = subprocess.run(["pgrep", "-P", str(os.getpid())], capture_output=True, text=True)
    # Note: pgrep itself is a child of this process while running, so ignore its own PID if captured,
    # or check multiprocessing.active_children()
    import multiprocessing
    assert multiprocessing.active_children() == []
    assert ps.returncode in (0, 1)


def test_density_parallel_cancel_is_responsive(tmp_path):
    gro, xtc = make_ideal_gas_system(n_waters=300, n_frames=120, box=26.0, seed=4, n_solute_atoms=4).write(str(tmp_path), "d", "xtc")
    cfg = DensityMapConfig(name="w", species_selection="name OW", grid_spacing=2.0, align=True,
                           align_selection="resname LIG", grid_size=[16, 16, 16], conditioning_policy="strict")
    proj = _make_project(gro, xtc, tmp_path / "out", workers=3, parallel_min_seconds=0.0, density=[cfg])
    u = SOZAnalysisEngine(proj)._load_universe()
    seen_progress = []
    trip = {"t": None}

    def prog(done, total):
        seen_progress.append((done, total))

    def cancel():
        if seen_progress:
            if trip["t"] is None:
                trip["t"] = time.perf_counter()
            return True
        return False

    with pytest.raises(InterruptedError):
        run_solute_density(u, cfg, proj.analysis, str(tmp_path / "out"), proj.inputs,
                           workers=3, progress=prog, cancel=cancel, parallel_min_seconds=0.0)
    lag = time.perf_counter() - (trip["t"] or time.perf_counter())
    assert lag < 2.0


@pytest.mark.gui
def test_task_runner_cleanup_does_not_block_gui_thread(qtbot):
    runner = TaskRunner()
    try:
        def job(_progress, _cancelled):
            return 42

        with qtbot.waitSignal(runner.finished, timeout=10000) as blocker:
            runner.start(job)
        assert blocker.args[0] == 42
        assert runner.running is False

        # Directly verify _cleanup() does not block when a QThread has not yet finished
        from PyQt6 import QtCore
        from app.workbench.services import TaskWorker
        th = QtCore.QThread()
        wk = TaskWorker(lambda p, c: None)
        wk.moveToThread(th)
        th.start()
        runner.thread = th
        runner.worker = wk
        runner._active = True
        t0 = time.perf_counter()
        runner._cleanup()
        elapsed = time.perf_counter() - t0
        assert elapsed < 0.05, f"_cleanup blocked GUI thread for {elapsed:.3f}s"
        assert runner.running is False
    finally:
        runner.shutdown()


@pytest.mark.gui
def test_session_cancel_recovery_paths(qtbot, tmp_path):
    gro, xtc = make_demo_system(n_waters=100, n_frames=80, box=22.0, seed=3).write(str(tmp_path), "r", "xtc")
    s = Session()
    try:
        with qtbot.waitSignal(s.summaryReady, timeout=20000):
            s.open_inputs(gro, xtc)
        qtbot.waitUntil(lambda: s.selection_ok is not None, timeout=10000)

        # 1. Complete Run #1
        s.run.density = False
        with qtbot.waitSignal(s.resultReady, timeout=30000):
            s.start_run()
        res1 = s.result
        proj1 = s.run_project
        assert res1 is not None and res1.complete
        assert s.last_complete_result is res1
        assert s.result_state() == "complete"
        assert len(s.snapshots) == 1

        # Change cutoff -> Run #1 becomes stale
        s.set_zone(cutoff=4.5)
        assert s.is_stale() is True
        assert s.result_state() == "stale"

        # 2. Pre-frame-1 cancel of Run #2 must preserve Run #1's result, project, and stale state!
        import engine.analysis as an
        real_run = an.SOZAnalysisEngine.run
        orig_start = s.runner.start

        def run_zero_frames(fn):
            def wrapped(progress, cancelled):
                def fake_run(self, *a, **k):
                    raise an.RunCancelledError("cancelled before frame 1")
                an.SOZAnalysisEngine.run = fake_run
                try:
                    return fn(progress, cancelled)
                finally:
                    an.SOZAnalysisEngine.run = real_run
            return orig_start(wrapped)

        s.runner.start = run_zero_frames
        cancelling_hits = []
        s.runCancelling.connect(lambda: cancelling_hits.append(True))
        with qtbot.waitSignal(s.runCancelled, timeout=20000):
            s.start_run()
            s.cancel_run()
        assert len(cancelling_hits) == 1
        assert s.running is False and s.cancelling is False
        assert s.result is res1
        assert s.last_complete_result is res1
        assert s.run_project is proj1
        assert s.is_stale() is True
        assert s.result_state() == "stale"

        # 3. Mid-run cancel (>=1 frame) WITH prior last_complete_result preserves last_complete_result
        def run_partial(fn):
            def wrapped(progress, cancelled):
                state = {"n": 0}
                def patched(self, *a, **k):
                    def flag():
                        state["n"] += 1
                        return state["n"] > 15
                    k["cancel_flag"] = flag
                    return real_run(self, *a, **k)
                an.SOZAnalysisEngine.run = patched
                try:
                    return fn(progress, cancelled)
                finally:
                    an.SOZAnalysisEngine.run = real_run
            return orig_start(wrapped)

        s.runner.start = run_partial
        with qtbot.waitSignal(s.runCancelled, timeout=30000):
            s.start_run()
        assert s.result is res1
        assert s.last_complete_result is res1
        assert s.partial_result is not None and not s.partial_result.complete
        assert len(s.snapshots) == 1  # partial never added to snapshots

        # Explicit opt-in to partial, then restore_last_complete
        assert s.keep_partial_result() is True
        assert s.result is s.partial_result
        assert s.result_state() == "partial_cancelled"
        assert s.step_state()["run"] == "partial"

        assert s.restore_last_complete() is True
        assert s.result is res1
        assert s.partial_result is None
        assert s.result_state() == "stale"

        # 4. Mid-run cancel WITHOUT prior last_complete_result
        s.last_complete_result = None
        s._last_complete_project = None
        s._last_complete_signature = ""
        s.result = None
        s.snapshots.clear()
        with qtbot.waitSignal(s.resultReady, timeout=30000):
            s.start_run()
        assert s.result is not None and not s.result.complete
        assert s.result_state() == "partial_cancelled"
        assert s.snapshots == []
        assert s.restore_last_complete() is False
        assert s.result is None
        assert s.result_state() == "empty"
    finally:
        s.runner.start = orig_start
        s.shutdown()
