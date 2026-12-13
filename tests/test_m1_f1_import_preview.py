"""M1 F1 tests: single-pass import, priority scheduling, deduplication, cancellation, and subsampling telemetry."""
from __future__ import annotations

import os
import threading
import time

import MDAnalysis as mda
import numpy as np
import pytest

from app.workbench import services
from app.workbench.session import Session
from app.workbench.window import WorkbenchWindow
from engine.synthetic import make_demo_system


pytestmark = pytest.mark.gui


def test_single_universe_open_priority_order_and_dedup(qtbot, tmp_path, monkeypatch):
    gro, xtc = make_demo_system(n_waters=120, n_frames=30, box=22.0, seed=5).write(str(tmp_path), "sys", "xtc")

    counts = {"open_universe": 0, "request_curve": 0, "request_series": 0, "request_scene": 0}
    order = []

    orig_open = services.open_universe
    orig_curve = services.PreviewWorker._curve
    orig_series = services.SeriesWorker._series
    orig_scene = services.PreviewWorker._scene

    def counted_open(topology, trajectory):
        counts["open_universe"] += 1
        return orig_open(topology, trajectory)

    def counted_scene(self, req):
        counts["request_scene"] += 1
        return orig_scene(self, req)

    def counted_curve(self, req):
        counts["request_curve"] += 1
        return orig_curve(self, req)

    def counted_series(self, req, tok, _aborted, idle_ev):
        counts["request_series"] += 1
        return orig_series(self, req, tok, _aborted, idle_ev)

    monkeypatch.setattr(services, "open_universe", counted_open)
    monkeypatch.setattr(services.PreviewWorker, "_scene", counted_scene)
    monkeypatch.setattr(services.PreviewWorker, "_curve", counted_curve)
    monkeypatch.setattr(services.SeriesWorker, "_series", counted_series)

    win = WorkbenchWindow(demo_dir=str(tmp_path / "demo_cache"))
    qtbot.addWidget(win)
    s = win.session
    s.sceneReady.connect(lambda out: order.append("scene") if out.get("ok") else None)
    s.curveReady.connect(lambda out: order.append("curve") if out.get("ok") else None)
    s.seriesReady.connect(lambda out: order.append("series") if out.get("ok") else None)

    opens_before_series = {}

    def on_summary(_summary):
        opens_before_series["at_summary"] = counts["open_universe"]

    s.summaryReady.connect(on_summary)

    with qtbot.waitSignal(s.seriesReady, timeout=30000):
        s.open_inputs(gro, xtc)

    qtbot.waitUntil(lambda: "scene" in order and "curve" in order and "series" in order, timeout=10000)

    # Single-pass load: only 1 Universe opened by PreviewWorker.load (SeriesWorker did NOT open during load).
    assert opens_before_series["at_summary"] == 1
    # Priority order: scene arrives before curve and series.
    assert order[0] == "scene", f"Expected scene first, got {order}"
    assert order.index("scene") < order.index("curve")
    assert order.index("scene") < order.index("series")
    # Deduplication: curve and series each computed once despite _on_summary + _on_selection_info cascade.
    assert counts["request_curve"] == 1
    assert counts["request_series"] == 1
    assert counts["request_scene"] == 1
    # Total universe opens across entire import + preview: 1 (PreviewWorker) + 1 (lazy SeriesWorker) = 2.
    assert counts["open_universe"] == 2
    win.close()


def test_load_progress_phases_and_cancel_load_recovery(qtbot, tmp_path, monkeypatch):
    gro, xtc = make_demo_system(n_waters=80, n_frames=25, box=20.0, seed=9).write(str(tmp_path), "p", "xtc")
    s = Session()
    try:
        phases = []
        s.loadProgress.connect(lambda c, t, m: phases.append((c, t, m)))
        with qtbot.waitSignal(s.summaryReady, timeout=20000):
            s.open_inputs(gro, xtc)
        assert [p[0] for p in phases] == [1, 2, 3, 4]
        assert all(p[1] == 4 and p[2] for p in phases)

        # Now test cancelling an active load cleanly
        orig_summarize = services._summarize_universe

        def slow_summarize(u, topology, trajectory, progress=None, cancel=None):
            deadline = time.perf_counter() + 2.0
            while time.perf_counter() < deadline:
                if cancel and cancel():
                    raise services.LoadCancelledError()
                time.sleep(0.02)
            return orig_summarize(u, topology, trajectory, progress=progress, cancel=cancel)

        monkeypatch.setattr(services, "_summarize_universe", slow_summarize)
        cancelled_hits = []
        s.loadCancelled.connect(lambda: cancelled_hits.append(True))

        s.open_inputs(gro, xtc)
        assert s.loading is True
        assert s.summary is None
        s.cancel_load()
        assert s.loading is False
        assert len(cancelled_hits) == 1
        qtbot.waitUntil(lambda: s.preview._preview_idle.is_set(), timeout=10000)
        assert s.summary is None

        # Recover with a normal load afterwards
        monkeypatch.setattr(services, "_summarize_universe", orig_summarize)
        with qtbot.waitSignal(s.summaryReady, timeout=20000):
            s.open_inputs(gro, xtc)
        assert s.loading is False
        assert s.summary is not None
        assert s.summary["n_frames"] == 25
    finally:
        s.shutdown()


def test_scene_payload_subsampling_telemetry(qtbot, tmp_path):
    # 1. Small system: not subsampled
    gro_sm, xtc_sm = make_demo_system(n_waters=40, n_frames=5, box=20.0, seed=1).write(str(tmp_path / "sm"), "sm", "xtc")
    s = Session()
    try:
        with qtbot.waitSignal(s.summaryReady, timeout=20000):
            s.open_inputs(gro_sm, xtc_sm)
        with qtbot.waitSignal(s.sceneReady, timeout=20000) as blocker:
            s.ask_scene(0, None)
        out_sm = blocker.args[0]
        assert out_sm["ok"] is True
        assert out_sm["total_solute_atoms"] > 0
        assert out_sm["shown_solute_atoms"] == out_sm["total_solute_atoms"]
        assert out_sm["total_solvent_molecules"] == 40
        assert out_sm["shown_solvent_molecules"] <= 40
        assert out_sm["is_subsampled"] == (out_sm["shown_solvent_molecules"] < out_sm["total_solvent_molecules"])

        # 2. Large solute (> 20,000 atoms): must report subsampling accurately and cap <= 20,000
        n_anchor = 5
        n_other = 22000 - n_anchor
        n_sol = n_anchor + n_other
        n_wat = 10
        n_atoms = n_sol + 3 * n_wat
        resindices = np.concatenate([
            np.zeros(n_anchor, dtype=int),
            np.ones(n_other, dtype=int),
            np.repeat(np.arange(2, 2 + n_wat), 3),
        ])
        u = mda.Universe.empty(
            n_atoms,
            n_residues=2 + n_wat,
            atom_resindex=resindices,
            trajectory=True,
        )
        u.add_TopologyAttr("name", ["C1"] * n_anchor + ["CA"] * n_other + ["OW", "HW1", "HW2"] * n_wat)
        u.add_TopologyAttr("resname", ["LIG", "POP"] + ["SOL"] * n_wat)
        u.add_TopologyAttr("resid", np.arange(1, 3 + n_wat))
        u.add_TopologyAttr("segid", ["SYS"])
        rng = np.random.default_rng(42)
        coords = np.vstack([
            rng.uniform(12.0, 18.0, size=(n_anchor, 3)),
            rng.uniform(5.0, 25.0, size=(n_other, 3)),
            rng.uniform(0.0, 30.0, size=(3 * n_wat, 3)),
        ]).astype(np.float32)
        u.atoms.positions = coords
        u.dimensions = np.array([30.0, 30.0, 30.0, 90.0, 90.0, 90.0], dtype=np.float32)
        big_gro = str(tmp_path / "big.gro")
        u.atoms.write(big_gro)

        with qtbot.waitSignal(s.summaryReady, timeout=30000):
            s.open_inputs(big_gro, None)
        s.set_zone(anchor="resname LIG")
        with qtbot.waitSignal(s.sceneReady, timeout=30000) as blocker2:
            s.ask_scene(0, None)
        out_big = blocker2.args[0]
        assert out_big["ok"] is True
        assert out_big["total_solute_atoms"] == n_sol
        assert out_big["shown_solute_atoms"] <= 20000
        assert out_big["shown_solute_atoms"] < n_sol
        assert out_big["total_solvent_molecules"] == n_wat
        assert out_big["is_subsampled"] is True

        # 3. Large solvent (> 4,000 waters within reach): solvent subsampling telemetry
        gro_w, xtc_w = make_demo_system(n_waters=4200, n_frames=2, box=45.0, seed=7).write(str(tmp_path / "sw"), "sw", "xtc")
        with qtbot.waitSignal(s.summaryReady, timeout=30000):
            s.open_inputs(gro_w, xtc_w)
        s.set_zone(cutoff=15.0)
        with qtbot.waitSignal(s.sceneReady, timeout=30000) as blocker3:
            s.ask_scene(0, None)
        out_w = blocker3.args[0]
        assert out_w["ok"] is True
        assert out_w["total_solvent_molecules"] == 4200
        assert out_w["shown_solvent_molecules"] <= 4000
        assert out_w["shown_solvent_molecules"] < out_w["total_solvent_molecules"]
        assert out_w["is_subsampled"] is True
    finally:
        s.shutdown()


def test_preview_inflight_aba_dedup_race_scene_curve_and_selection(qtbot, tmp_path, monkeypatch):
    gro, xtc = make_demo_system(n_waters=60, n_frames=10, box=20.0, seed=13).write(str(tmp_path), "aba", "xtc")
    s = Session()
    try:
        with qtbot.waitSignal(s.summaryReady, timeout=20000):
            s.open_inputs(gro, xtc)
        s.set_zone(anchor="resname LIG", cutoff=3.5)
        qtbot.waitUntil(lambda: s.preview._preview_idle.is_set(), timeout=10000)

        # 1. ask_scene A -> B -> A while A is inflight
        scenes = []
        s.sceneReady.connect(scenes.append)
        orig_scene = s.preview.worker._scene
        sc_entered, sc_release = threading.Event(), threading.Event()
        sc_first = {"hit": False}

        def slow_scene(req):
            if req["frame"] == 2 and not sc_first["hit"]:
                sc_first["hit"] = True
                sc_entered.set()
                sc_release.wait(2.0)
            return orig_scene(req)

        monkeypatch.setattr(s.preview.worker, "_scene", slow_scene)
        s.ask_scene(2)
        qtbot.waitUntil(lambda: sc_entered.is_set(), timeout=5000)
        s.ask_scene(3)
        s.ask_scene(2)
        sc_release.set()
        qtbot.waitUntil(lambda: s.preview._preview_idle.is_set(), timeout=10000)
        qtbot.wait(50)
        assert scenes, "Expected sceneReady delivery after A->B->A scrub"
        assert [p.get("frame") for p in scenes] == [2]

        # 2. ask_curve A -> B -> A while A is inflight
        curves = []
        s.curveReady.connect(curves.append)
        orig_curve = s.preview.worker._curve
        cv_entered, cv_release = threading.Event(), threading.Event()
        cv_first = {"hit": False}

        def slow_curve(req):
            if req["frame"] == 2 and not cv_first["hit"]:
                cv_first["hit"] = True
                cv_entered.set()
                cv_release.wait(2.0)
            return orig_curve(req)

        monkeypatch.setattr(s.preview.worker, "_curve", slow_curve)
        s.ask_curve(2)
        qtbot.waitUntil(lambda: cv_entered.is_set(), timeout=5000)
        s.ask_curve(3)
        s.ask_curve(2)
        cv_release.set()
        qtbot.waitUntil(lambda: s.preview._preview_idle.is_set(), timeout=10000)
        qtbot.wait(50)
        assert curves, "Expected curveReady delivery after A->B->A scrub"
        assert [p.get("frame") for p in curves] == [2]

        # 3. ask_selection A -> B -> A while A is inflight
        import engine.resolver as resolver_mod

        sels = []
        s.preview.selectionInfo.connect(sels.append)
        orig_sanitize = resolver_mod.sanitize_selection_string
        sl_entered, sl_release = threading.Event(), threading.Event()
        sl_first = {"hit": False}

        def slow_sanitize(text):
            if text.strip() == "resid 1" and not sl_first["hit"]:
                sl_first["hit"] = True
                sl_entered.set()
                sl_release.wait(2.0)
            return orig_sanitize(text)

        monkeypatch.setattr(resolver_mod, "sanitize_selection_string", slow_sanitize)
        s.preview.ask_selection("resid 1")
        qtbot.waitUntil(lambda: sl_entered.is_set(), timeout=5000)
        s.preview.ask_selection("resname SOL")
        s.preview.ask_selection("resid 1")
        sl_release.set()
        qtbot.waitUntil(lambda: s.preview._preview_idle.is_set(), timeout=10000)
        qtbot.wait(50)
        assert sels, "Expected selectionInfo delivery after A->B->A scrub"
        assert [p.get("selection") for p in sels] == ["resid 1"]
    finally:
        s.shutdown()


def test_preview_worker_cancel_window_does_not_assign_cancelled_universe(qtbot, tmp_path, monkeypatch):
    gro, xtc = make_demo_system(n_waters=40, n_frames=5, box=20.0, seed=19).write(str(tmp_path), "cw", "xtc")
    orig_summarize = services._summarize_universe
    latest = {"load": 1}
    worker = services.PreviewWorker(latest)
    cancel_ev = threading.Event()
    results, cancelled = [], []
    worker.loadResult.connect(lambda tok, s: results.append(tok))
    worker.loadCancelled.connect(lambda tok: cancelled.append(tok))

    def cancel_right_before_return(u, topology, trajectory, progress=None, cancel=None):
        out = orig_summarize(u, topology, trajectory, progress=progress, cancel=cancel)
        cancel_ev.set()
        return out

    monkeypatch.setattr(services, "_summarize_universe", cancel_right_before_return)
    worker.load_request({"token": 1, "topology": gro, "trajectory": xtc, "cancel": cancel_ev})
    qtbot.wait(20)
    assert worker._u is None
    assert worker._loaded_key is None
    assert results == []
    assert cancelled == [1]
