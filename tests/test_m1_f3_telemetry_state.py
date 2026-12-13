"""M1 F3 tests: throttled live metrics with 0.00e+00 parity, result_state, is_stale, step_state, and snapshot reset."""
from __future__ import annotations

import pandas as pd
import pytest

from app.workbench.session import Session
from engine.analysis import SOZAnalysisEngine
from engine.models import (
    AnalysisOptions,
    InputConfig,
    OutputConfig,
    ProbeConfig,
    ProjectConfig,
    SelectionSpec,
    SolventConfig,
    SOZDefinition,
    SOZNode,
)
from engine.synthetic import make_demo_system


def test_engine_live_metrics_throttled_and_bitwise_identical(tmp_path):
    gro, xtc = make_demo_system(n_waters=120, n_frames=80, box=22.0, seed=13).write(str(tmp_path), "m", "xtc")
    proj = ProjectConfig(
        inputs=InputConfig(topology=gro, trajectory=xtc),
        solvent=SolventConfig(water_resnames=["SOL"], probe=ProbeConfig(selection="name OW", position="atom")),
        selections={"sel": SelectionSpec(label="sel", selection="resname LIG")},
        sozs=[SOZDefinition("Z", "test", SOZNode("distance", {"selection_label": "sel", "cutoff": 3.5, "unit": "A"}))],
        analysis=AnalysisOptions(workers=1, store_min_distances=True),
        outputs=OutputConfig(output_dir=str(tmp_path / "out"), write_per_frame=True),
    )

    baseline = SOZAnalysisEngine(proj).run(use_cache=False)
    metrics_events = []
    with_metrics = SOZAnalysisEngine(proj).run(
        use_cache=False,
        metrics_cb=lambda payload: metrics_events.append(payload),
        metrics_interval_s=0.05,
    )

    assert len(metrics_events) >= 1
    last = metrics_events[-1]
    assert last["done"] == 80 and last["total"] == 80 and last["frames_done"] == 80
    assert last["rate_fps"] > 0.0
    assert last["eta_s"] == pytest.approx(0.0, abs=1e-9)
    assert last["mean_occ"] == pytest.approx(baseline.soz_results["Z"].summary["mean_n_solvent"], abs=1e-12)
    sample = last["occ_series_sample"]
    assert len(sample["times"]) == 80 and len(sample["n"]) == 80

    # Bitwise numerical parity (0.00e+00 diff)
    zb, zm = baseline.soz_results["Z"], with_metrics.soz_results["Z"]
    pd.testing.assert_frame_equal(zb.per_frame, zm.per_frame, check_exact=True)
    pd.testing.assert_frame_equal(zb.per_solvent, zm.per_solvent, check_exact=True)
    pd.testing.assert_frame_equal(zb.visits, zm.visits, check_exact=True)


@pytest.mark.gui
def test_session_result_state_is_stale_step_state_and_snapshots_reset(qtbot, tmp_path):
    gro, xtc = make_demo_system(n_waters=100, n_frames=50, box=22.0, seed=19).write(str(tmp_path), "st", "xtc")
    s = Session()
    try:
        # Empty initial state
        assert s.result_state() == "empty"
        st0 = s.step_state()
        assert st0 == {"import": "active", "define": "pending", "run": "blocked", "inspect": "blocked", "export": "blocked"}
        assert s.step_blocked_reason("define")
        assert s.step_blocked_reason("run")
        assert s.step_blocked_reason("inspect")
        assert s.step_blocked_reason("export")

        # Load inputs -> preview
        with qtbot.waitSignal(s.summaryReady, timeout=20000):
            s.open_inputs(gro, xtc)
        qtbot.waitUntil(lambda: s.selection_ok is not None, timeout=10000)
        with qtbot.waitSignal(s.seriesReady, timeout=20000):
            s.ask_series()
        assert s.result_state() == "preview"
        st1 = s.step_state()
        assert st1["import"] == "done" and st1["define"] == "done" and st1["run"] == "active"
        assert st1["inspect"] == "blocked" and st1["export"] == "blocked"
        assert s.step_blocked_reason("import") == ""
        assert s.step_blocked_reason("define") == ""

        # Run with live metrics
        live_metrics = []
        s.runLiveMetrics.connect(lambda d: live_metrics.append(d))
        s.run.density = False
        with qtbot.waitSignal(s.resultReady, timeout=30000):
            s.start_run()
        assert len(live_metrics) >= 1
        assert s.result_state() == "complete"
        assert s.is_stale() is False
        assert s.step_state() == {"import": "done", "define": "done", "run": "done", "inspect": "done", "export": "ready"}
        assert len(s.snapshots) == 1

        # UI-only / output changes must NOT mark stale
        s.set_run(output_dir=str(tmp_path / "other_out"), report_format="markdown")
        s.set_solvent(auto=False)
        assert s.is_stale() is False
        assert s.result_state() == "complete"

        # Zone, solvent, and scientific run changes MUST mark stale & emit resultInvalidated
        invalidated = []
        s.resultInvalidated.connect(lambda reason: invalidated.append(reason))

        s.set_zone(cutoff=4.2)
        assert invalidated[-1] == "zone"
        assert s.is_stale() is True
        assert s.result_state() == "stale"
        assert s.step_state()["run"] == "stale"
        assert s.step_state()["inspect"] == "stale"
        assert s.step_state()["export"] == "stale"

        # Re-run to clear staleness, then test solvent and run invalidation
        with qtbot.waitSignal(s.resultReady, timeout=30000):
            s.start_run()
        assert s.is_stale() is False and len(s.snapshots) == 2

        s.set_solvent(include_ions=True)
        assert invalidated[-1] == "solvent"
        assert s.is_stale() is True

        with qtbot.waitSignal(s.resultReady, timeout=30000):
            s.start_run()
        assert s.is_stale() is False and len(s.snapshots) == 3

        s.set_run(stride=2)
        assert invalidated[-1] == "run"
        assert s.is_stale() is True

        # Opening new inputs must clear snapshots
        with qtbot.waitSignal(s.summaryReady, timeout=20000):
            s.open_inputs(gro, xtc)
        assert s.snapshots == []
        assert s.result is None
        assert s.last_complete_result is None
    finally:
        s.shutdown()
