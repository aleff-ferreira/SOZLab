"""Tier 3 Opaque-Box E2E Tests: Cross-Feature Pairwise Combinations (T3-01 to T3-10)."""
from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from PyQt6 import QtCore, QtWidgets
from PyQt6.QtTest import QTest

from tests.e2e.conftest import (
    create_window,
    load_inputs,
    run_analysis,
    run_bench,
    run_cli,
    wait_until,
    write_fast_tip3p_system,
)

pytestmark = [pytest.mark.e2e, pytest.mark.gui, pytest.mark.integration]


def _press_key(win, key, modifiers=QtCore.Qt.KeyboardModifier.NoModifier) -> None:
    app = QtWidgets.QApplication.instance()
    win.show()
    win.activateWindow()
    if app is not None:
        app.setActiveWindow(win)
        app.processEvents()
    QTest.keyClick(win, key, modifiers)
    if app is not None:
        app.processEvents()


def test_T3_01_workflow_reopen_12fields_stale_live_preview_and_verified_export(qtbot, loaded, tmp_path, monkeypatch):
    """E1 + E3 + E6: Run #1 -> save -> reopen fresh -> verify 12 fields -> edit cutoff (stale+preview) -> Run #2 -> export+verify."""
    from engine.export import verify_export

    loaded.session.set_zone(cutoff=3.5)
    loaded.session.set_run(
        frame_start=2,
        frame_stop=60,
        stride=1,
        gap_time=1.0,
        blocks=6,
        stride_sensitivity=True,
        workers=1,
        density=False,
    )
    run_analysis(qtbot, loaded)
    proj_path = tmp_path / "t301.json"
    loaded.session.save_project(str(proj_path))

    win2 = create_window(qtbot, tmp_path / "demo_cache_2")
    with qtbot.waitSignal(win2.session.summaryReady, timeout=30000):
        win2.session.load_project(str(proj_path))
    wait_until(qtbot, lambda: win2.session.selection_ok is not None, timeout=15000)
    assert win2.session.solvent.auto is False
    assert win2.run_card.f_start.value() == 2
    assert win2.run_card.f_stop.value() == 60
    assert win2.run_card.f_gap.value() == pytest.approx(1.0)
    assert win2.run_card.f_blocks.value() == 6

    # Run #1 in reopened window
    run_analysis(qtbot, win2)
    assert hasattr(win2.session, "result_state"), "M1 contract missing: Session.result_state"

    # Edit cutoff -> STALE + live PREVIEW + stale export gate
    with qtbot.waitSignal(win2.session.seriesReady, timeout=20000):
        win2.zone_card.cutoff.setValue(5.0)
    assert win2.session.is_stale() is True
    assert win2.session.result_state() == "stale"
    assert "STALE" in win2.results.banner.text().upper()
    assert "PREVIEW" in win2.results.timeline.caption.text().upper()
    assert win2.results.t_mean.property("trust") != "ok"

    # Run #2 clears stale and exports verified manifest
    run_analysis(qtbot, win2)
    assert win2.session.is_stale() is False
    out_dir = tmp_path / "t301_out"
    win2.right.show_page("export")
    win2.export.folder.setText(str(out_dir))
    with qtbot.waitSignal(win2.session.taskDone, timeout=60000):
        QTest.mouseClick(win2.export.save_data, QtCore.Qt.MouseButton.LeftButton)
    assert verify_export(str(out_dir)) == []


def test_T3_02_complex_zone_parity_gui_save_and_cli_run(qtbot, loaded, tmp_path):
    """E2 + E3 + E1: Complex zone (shells, anchor_b, AND, gap_time, blocks, stride) GUI -> save -> CLI parity."""
    loaded.session.set_zone(
        anchor="resname LIG",
        cutoff=3.5,
        shells=[3.5, 5.0],
        anchor_b="name C1",
        cutoff_b=4.5,
        combine="AND",
    )
    loaded.session.set_run(stride=2, gap_time=2.0, blocks=4, density=False)
    res = run_analysis(qtbot, loaded)

    gui_out = tmp_path / "gui_t302"
    with qtbot.waitSignal(loaded.session.taskDone, timeout=60000):
        loaded.session.export_data(str(gui_out))

    proj_path = tmp_path / "t302_proj.json"
    loaded.session.save_project(str(proj_path))
    cli_out = tmp_path / "cli_t302"
    proc = run_cli("run", "--project", str(proj_path), "--output", str(cli_out))
    assert proc.returncode == 0, proc.stderr

    soz_name = next(iter(res.soz_results))
    for fname in ("per_frame.csv", "visits.csv"):
        a = pd.read_csv(gui_out / f"soz_{soz_name}" / fname)
        b = pd.read_csv(cli_out / f"soz_{soz_name}" / fname)
        pd.testing.assert_frame_equal(a, b)
    sa = json.loads((gui_out / f"soz_{soz_name}" / "summary.json").read_text(encoding="utf-8"))
    sb = json.loads((cli_out / f"soz_{soz_name}" / "summary.json").read_text(encoding="utf-8"))
    assert sa["mean_n_solvent"] == pytest.approx(sb["mean_n_solvent"], rel=1e-12)
    pa = json.loads((gui_out / "provenance.json").read_text(encoding="utf-8"))
    pb = json.loads((cli_out / "provenance.json").read_text(encoding="utf-8"))
    assert pa["config_sha256"] == pb["config_sha256"]


def test_T3_03_stale_cancel_restore_r1_and_export_r1(qtbot, window, medium_files, tmp_path):
    """E4 + E6 + E1: Complete R1 -> edit cutoff (stale) -> start R2 -> cancel >=10 frames -> restore R1 -> export R1."""
    load_inputs(qtbot, window, medium_files[0], medium_files[1])
    s = window.session
    assert hasattr(s, "last_complete_result"), "M1 contract missing: Session.last_complete_result"
    assert hasattr(s, "restore_last_complete"), "M1 contract missing: Session.restore_last_complete"

    s.set_run(density=False, frame_stop=50)
    r1 = run_analysis(qtbot, window)
    snap1 = s.snapshots[0]

    window.zone_card.cutoff.setValue(5.5)
    assert s.is_stale() is True
    s.set_run(frame_stop=None, workers=1)

    progress_seen: list[int] = []
    s.runProgress.connect(lambda c, _t, _m: progress_seen.append(c))
    s.start_run()
    wait_until(qtbot, lambda: any(p >= 10 for p in progress_seen) or not s.running, timeout=30000)
    assert s.running
    s.cancel_run()
    wait_until(qtbot, lambda: not s.running, timeout=10000)

    assert s.last_complete_result is r1
    assert len(s.snapshots) == 1 and s.snapshots[0] is snap1

    s.restore_last_complete()
    assert s.result is r1
    assert s.is_stale() is True  # cutoff still 5.5 != R1's cutoff

    out_dir = tmp_path / "r1_export"
    with qtbot.waitSignal(s.taskDone, timeout=60000):
        s.export_data(str(out_dir))
    status = json.loads((out_dir / "run_status.json").read_text(encoding="utf-8"))
    assert status["status"] == "complete"
    assert status["frames_analysed"] == 50


def test_T3_04_cancel_keep_partial_export_isolated_and_cli_verify(qtbot, window, medium_files, tmp_path):
    """E4 + E1 + E2: Cancel mid-run -> keep_partial_result -> standard export refused -> allow_partial writes partial/ -> CLI verify."""
    from engine.export import PartialResultError, export_results

    load_inputs(qtbot, window, medium_files[0], medium_files[1])
    s = window.session
    assert hasattr(s, "keep_partial_result"), "M1 contract missing: Session.keep_partial_result"

    s.set_run(density=False, workers=1)
    progress_seen: list[int] = []
    s.runProgress.connect(lambda c, _t, _m: progress_seen.append(c))
    s.start_run()
    wait_until(qtbot, lambda: any(p >= 10 for p in progress_seen) or not s.running, timeout=30000)
    assert s.running
    s.cancel_run()
    wait_until(qtbot, lambda: not s.running, timeout=10000)

    s.keep_partial_result()
    assert "PARTIAL" in window.results.banner.text().upper()
    assert window.results.banner.isVisible()

    out_dir = tmp_path / "t304_out"
    proj = s.run_project
    proj.outputs.output_dir = str(out_dir)
    with pytest.raises(PartialResultError):
        export_results(s.result, proj, allow_partial=False)

    paths = export_results(s.result, proj, allow_partial=True)
    partial_dir = Path(paths["output_dir"])
    assert partial_dir == out_dir / "partial"
    status = json.loads((partial_dir / "run_status.json").read_text(encoding="utf-8"))
    assert status["status"] == "partial"

    proc = run_cli("verify", str(partial_dir))
    assert proc.returncode == 0, proc.stdout + proc.stderr


def test_T3_05_3500_frames_no_silent_downsample_cancel_and_stride2_parity(qtbot, window, large_3500_files, tmp_path):
    """E5 + E2 + E4: Load 3,500-frame traj (stride=1) -> cancel mid-run -> explicit stride=2 matches CLI."""
    from engine.analysis import write_project_json

    load_inputs(qtbot, window, large_3500_files[0], large_3500_files[1])
    s = window.session
    assert s.run.stride == 1, "M1 contract: 3,500 frames must keep stride=1"

    s.set_run(density=False, workers=1)
    progress_seen: list[int] = []
    s.runProgress.connect(lambda c, _t, _m: progress_seen.append(c))
    s.start_run()
    wait_until(qtbot, lambda: any(p >= 10 for p in progress_seen) or not s.running, timeout=30000)
    if s.running:
        s.cancel_run()
    wait_until(qtbot, lambda: not s.running, timeout=10000)

    # Now explicit stride=2 and verify CLI parity
    s.set_run(stride=2, density=False)
    res = run_analysis(qtbot, window)
    gui_out = tmp_path / "gui_s2"
    with qtbot.waitSignal(s.taskDone, timeout=60000):
        s.export_data(str(gui_out))

    proj_path = tmp_path / "t305.json"
    write_project_json(s.run_project, str(proj_path))
    cli_out = tmp_path / "cli_s2"
    proc = run_cli("run", "--project", str(proj_path), "--output", str(cli_out), "--stride", "2")
    assert proc.returncode == 0, proc.stderr

    soz_name = next(iter(res.soz_results))
    df_gui = pd.read_csv(gui_out / f"soz_{soz_name}" / "per_frame.csv")
    df_cli = pd.read_csv(cli_out / f"soz_{soz_name}" / "per_frame.csv")
    pd.testing.assert_frame_equal(df_gui[["frame", "n_solvent"]], df_cli[["frame", "n_solvent"]])


def test_T3_06_large_solute_subsampling_badge_stale_preview_and_cutoff_guide(qtbot, window, solute_22000_files):
    """E5 + E6 + E7: >20k-atom subsampling badge + cutoff edit -> badge updates + STALE + PREVIEW + CutoffGuide bounded."""
    payloads: list[dict] = []
    window.session.sceneReady.connect(payloads.append)
    load_inputs(qtbot, window, solute_22000_files[0], solute_22000_files[1])
    window.session.set_zone(anchor="resname LIG", cutoff=3.5)
    wait_until(qtbot, lambda: window.session.selection_ok is True, timeout=15000)
    payloads.clear()
    window.session.ask_scene(0)
    wait_until(qtbot, lambda: any(p.get("ok") for p in payloads), timeout=20000)
    out = [p for p in payloads if p.get("ok")][-1]
    assert out.get("is_subsampled") is True

    window.session.set_run(density=False)
    run_analysis(qtbot, window)

    base_items = len(window.zone_card.guide.plot.scene().items())
    payloads.clear()
    with qtbot.waitSignal(window.session.seriesReady, timeout=20000):
        window.zone_card.cutoff.setValue(5.2)
    wait_until(qtbot, lambda: any(p.get("ok") for p in payloads), timeout=15000)

    assert window.session.is_stale() is True
    assert "STALE" in window.results.banner.text().upper()
    assert "PREVIEW" in window.results.timeline.caption.text().upper()
    assert len(window.zone_card.guide.plot.scene().items()) <= base_items + 2


def test_T3_07_blocked_shortcuts_during_run_then_esc_cancel_unlocks_and_updates_stepper(qtbot, window, medium_files):
    """E7 + E4 + E6: Start run -> Ctrl+4/Ctrl+5 blocked with reason -> Esc cancels -> RunCard unlocked & Stepper accurate."""
    load_inputs(qtbot, window, medium_files[0], medium_files[1])
    s = window.session
    assert hasattr(s, "step_blocked_reason"), "M1 contract missing: Session.step_blocked_reason"
    s.set_run(density=False, workers=1)

    progress_seen: list[int] = []
    s.runProgress.connect(lambda c, _t, _m: progress_seen.append(c))
    s.start_run()
    wait_until(qtbot, lambda: any(p >= 5 for p in progress_seen) or not s.running, timeout=30000)
    assert s.running

    _press_key(window, QtCore.Qt.Key.Key_5, QtCore.Qt.KeyboardModifier.ControlModifier)
    assert s.step_blocked_reason("export").strip()
    assert window.right.keys[window.right.stack.currentIndex()] != "export" or not window.export.save_data.isEnabled()

    _press_key(window, QtCore.Qt.Key.Key_Escape)
    wait_until(qtbot, lambda: not s.running, timeout=10000)
    assert window.run_card.f_stride.isEnabled()
    assert s.step_state()["run"] in ("active", "ready", "partial", "stale")


def test_T3_08_lazy_tables_sort_and_reopen_clears_snapshots_and_tables(qtbot, window, tmp_path):
    """E7 + E1 + E3: 2,000+ waters lazy Tables -> switch & sort -> save -> reopen -> snapshots==[] & Tables cleared."""
    gro, xtc = write_fast_tip3p_system(tmp_path / "w2000", "w2000", n_solute=4, n_waters=2000, n_frames=12, box=45.0)
    load_inputs(qtbot, window, gro, xtc)
    window.session.set_run(density=False)
    assert window.results.tabbar.currentIndex() == 0
    run_analysis(qtbot, window)

    assert window.results.table.model.rowCount() == 0, "M2 contract: Tables must stay deferred until active"
    window.results.tabbar.setCurrentIndex(5)
    QtWidgets.QApplication.processEvents()
    assert window.results.table.model.rowCount() == 2000

    window.results.table.view.sortByColumn(3, QtCore.Qt.SortOrder.DescendingOrder)
    QtWidgets.QApplication.processEvents()
    assert window.results.table.model.rowCount() == 2000

    proj_path = tmp_path / "t308.json"
    window.session.save_project(str(proj_path))
    with qtbot.waitSignal(window.session.summaryReady, timeout=30000):
        window.session.load_project(str(proj_path))
    wait_until(qtbot, lambda: window.session.selection_ok is not None, timeout=15000)
    assert window.session.snapshots == []
    assert window.results.table.model.rowCount() == 0


def test_T3_09_input_tamper_detected_by_gui_and_cli_verify_and_extract(qtbot, window, demo_files, tmp_path):
    """E1 + E2 + E7: Export -> tamper input .xtc -> GUI verify_btn, GUI extract, CLI verify, CLI extract all reject."""
    gro = tmp_path / "t309.gro"
    xtc = tmp_path / "t309.xtc"
    shutil.copy2(demo_files[0], gro)
    shutil.copy2(demo_files[1], xtc)

    load_inputs(qtbot, window, str(gro), str(xtc))
    window.session.set_run(density=False)
    run_analysis(qtbot, window)

    out_dir = tmp_path / "t309_exp"
    window.right.show_page("export")
    window.export.folder.setText(str(out_dir))
    with qtbot.waitSignal(window.session.taskDone, timeout=60000):
        QTest.mouseClick(window.export.save_data, QtCore.Qt.MouseButton.LeftButton)

    # Mutate input trajectory
    with open(xtc, "r+b") as fh:
        fh.seek(200)
        fh.write(b"\xaa\xbb\xcc\xdd")

    # GUI verify_btn
    QTest.mouseClick(window.export.verify_btn, QtCore.Qt.MouseButton.LeftButton)
    QtWidgets.QApplication.processEvents()
    assert "✗" in window.export.exp_status.text(), "M2 contract: ExportPanel._verify must detect input tamper"

    # GUI extract
    window.export.n.setValue(1)
    with qtbot.waitSignal(window.session.taskFailed, timeout=30000):
        QTest.mouseClick(window.export.extract_btn, QtCore.Qt.MouseButton.LeftButton)

    # CLI verify & CLI extract
    assert run_cli("verify", str(out_dir)).returncode == 1
    ext_proc = run_cli("extract", "--from-results", str(out_dir), "--out", str(tmp_path / "cli_ext"))
    assert ext_proc.returncode == 3


def test_T3_10_bench_large_synthetic_matches_cli_and_preserves_stride1(tmp_path, bench_cache_dir):
    """E8 + E5 + E2: workbench_interaction_bench --dataset large-synthetic preserves stride=1 & matches CLI summary."""
    from engine.analysis import write_project_json
    from engine.models import (
        AnalysisOptions,
        ExtractionConfig,
        InputConfig,
        OutputConfig,
        ProbeConfig,
        ProjectConfig,
        SOZDefinition,
        SOZNode,
        SelectionSpec,
        SolventConfig,
    )

    out_json = tmp_path / "bench_t310.json"
    proc = run_bench("--dataset", "large-synthetic", "--cache-dir", str(bench_cache_dir), "--out", str(out_json), timeout=40)
    assert proc.returncode == 0, proc.stderr + proc.stdout
    data = json.loads(out_json.read_text(encoding="utf-8"))
    assert data["dataset"]["stride_default_after_open"] == 1
    assert data["invariants"]["no_silent_downsampling_on_open"] is True
    assert data["metrics"]["vm_hwm_mb"] < 3000.0

    # Cross-check benchmarked mean_n_solvent against CLI on the exact same files
    ds = data["dataset"]
    proj = ProjectConfig(
        inputs=InputConfig(topology=ds["topology"], trajectory=ds["trajectory"]),
        solvent=SolventConfig(water_resnames=["SOL"], probe=ProbeConfig(selection="name O OW OH2", position="atom")),
        selections={"anchor": SelectionSpec(label="anchor", selection=ds["anchor"])},
        sozs=[
            SOZDefinition(
                name="Zone",
                description="Large synthetic zone",
                root=SOZNode(
                    type="distance",
                    params={"selection_label": "anchor", "cutoff": float(ds["cutoff_A"]), "unit": "A"},
                ),
            )
        ],
        analysis=AnalysisOptions(stride=int(ds["stride_benchmarked"]), stride_sensitivity=False),
        outputs=OutputConfig(output_dir=str(tmp_path / "cli_t310")),
        extraction=ExtractionConfig(),
    )
    proj_path = tmp_path / "t310_cli.json"
    write_project_json(proj, str(proj_path))
    cli_out = tmp_path / "cli_t310"
    cli_proc = run_cli("run", "--project", str(proj_path), "--output", str(cli_out))
    assert cli_proc.returncode == 0, cli_proc.stderr
    sc = json.loads((cli_out / "soz_Zone" / "summary.json").read_text(encoding="utf-8"))
    assert data["invariants"]["result_mean_n_solvent"] == pytest.approx(sc["mean_n_solvent"], abs=1e-6)
    assert data["invariants"]["result_frames_analysed"] == sc["n_frames"]
