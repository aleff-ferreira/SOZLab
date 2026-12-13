"""Tier 4 Opaque-Box E2E Tests: Real-World Researcher Workflows (T4-01 to T4-06)."""
from __future__ import annotations

import json
import shutil
import time
from pathlib import Path

import MDAnalysis as mda
import numpy as np
import pandas as pd
import pytest
from PyQt6 import QtCore, QtWidgets
from PyQt6.QtTest import QTest

from tests.e2e.conftest import (
    ISOVITEXIN_DIR,
    create_window,
    load_inputs,
    run_analysis,
    run_cli,
    wait_until,
    write_fast_tip3p_system,
)

pytestmark = [pytest.mark.e2e, pytest.mark.gui, pytest.mark.integration]


def test_T4_01_first_time_researcher_demo_hydration_shell_workflow(qtbot, window, tmp_path):
    """T4-01: Demo -> 3D + preview -> CutoffGuide suggestion -> run -> tiles/units/trust/def -> export+report -> verify -> extract."""
    with qtbot.waitSignal(window.session.summaryReady, timeout=120000):
        QTest.mouseClick(window.import_card.drop.demo, QtCore.Qt.MouseButton.LeftButton)
    wait_until(qtbot, lambda: window.session.selection_ok is not None, timeout=15000)
    wait_until(qtbot, lambda: window.stage.scene.stats().get("n_solvent", 0) > 0, timeout=15000)

    # Wait for CutoffGuide suggestion and apply if present
    wait_until(qtbot, lambda: window.zone_card.suggest_btn.isVisible() or window.session.summary is not None, timeout=10000)
    if window.zone_card.suggest_btn.isVisible():
        QTest.mouseClick(window.zone_card.suggest_btn, QtCore.Qt.MouseButton.LeftButton)
        QtWidgets.QApplication.processEvents()

    window.session.set_run(density=False)
    res = run_analysis(qtbot, window)
    assert res.complete is True

    # Inspect tiles & TrustPanel definition chips
    assert window.results.t_mean.unit_label.text() == "molecules"
    assert window.results.t_occ.unit_label.text() == "% of frames"
    assert window.results.t_tau.unit_label.text() == "ps"
    assert window.results.t_rate.unit_label.text() == "per ps"
    window.right.show_page("trust")
    assert window.trust.list._lay.count() >= len(res.qc_summary["trust"])

    # Export data + HTML report -> verify -> extract frames
    out_dir = tmp_path / "t401_export"
    window.right.show_page("export")
    window.export.folder.setText(str(out_dir))
    with qtbot.waitSignal(window.session.taskDone, timeout=60000):
        QTest.mouseClick(window.export.save_report, QtCore.Qt.MouseButton.LeftButton)

    QTest.mouseClick(window.export.verify_btn, QtCore.Qt.MouseButton.LeftButton)
    QtWidgets.QApplication.processEvents()
    assert "✓" in window.export.exp_status.text()
    assert (out_dir / "report" / "report.html").is_file()

    z = next(iter(res.soz_results.values()))
    n_expected = int((z.per_frame["n_solvent"] >= 1).sum())
    window.export.n.setValue(1)
    with qtbot.waitSignal(window.session.taskDone, timeout=60000):
        QTest.mouseClick(window.export.extract_btn, QtCore.Qt.MouseButton.LeftButton)
    xtcs = list((out_dir / "extracted").glob("*.xtc"))
    assert len(xtcs) == 1
    u = mda.Universe(window.session.topology, str(xtcs[0]))
    assert len(u.trajectory) == n_expected


def test_T4_02_quantitative_brownian_diffusion_se_and_stride_sensitivity(qtbot, window, tmp_path):
    """T4-02: Brownian system -> stride=1 -> blocks=6, gap_time=1.0 -> GUI & CLI parity + validate."""
    from engine.synthetic import make_brownian_system

    d = tmp_path / "brownian_t402"
    gro, xtc = make_brownian_system(n_waters=500, n_frames=500, box=30.0, diffusion=0.25, dt=0.5, seed=9).write(
        str(d), "brownian", "xtc"
    )
    load_inputs(qtbot, window, gro, xtc)
    assert window.session.run.stride == 1
    assert "SOL" in window.session.summary["water_resnames"], "M1 contract: single-atom SOL must be detected as water"

    window.session.set_zone(cutoff=4.0)
    window.session.set_run(stride=1, blocks=6, gap_time=1.0, stride_sensitivity=True, density=False)
    res = run_analysis(qtbot, window)

    gui_out = tmp_path / "gui_t402"
    with qtbot.waitSignal(window.session.taskDone, timeout=60000):
        window.session.export_data(str(gui_out))

    proj_path = tmp_path / "t402_proj.json"
    window.session.save_project(str(proj_path))
    cli_out = tmp_path / "cli_t402"
    proc = run_cli("run", "--project", str(proj_path), "--output", str(cli_out))
    assert proc.returncode == 0, proc.stderr

    soz_name = next(iter(res.soz_results))
    sg = json.loads((gui_out / f"soz_{soz_name}" / "summary.json").read_text(encoding="utf-8"))
    sc = json.loads((cli_out / f"soz_{soz_name}" / "summary.json").read_text(encoding="utf-8"))
    assert sg["residence"]["continuous"]["tau_survival_integral"] == pytest.approx(
        sc["residence"]["continuous"]["tau_survival_integral"], rel=1e-12
    )
    assert sg["uncertainty"]["tau_survival_integral"]["se"] == pytest.approx(
        sc["uncertainty"]["tau_survival_integral"]["se"], rel=1e-12
    )
    assert [r["stride_multiplier"] for r in sg["stride_sensitivity"]] == [1, 2, 4]

    val_proc = run_cli("validate", "--project", str(proj_path), "--max-frames", "40")
    assert val_proc.returncode == 0, val_proc.stdout + val_proc.stderr


def test_T4_03_iterative_refinement_history_overlay_and_project_reopen(qtbot, loaded, tmp_path):
    """T4-03: Run #1 -> edit settings (STALE + PREVIEW) -> Run #2 -> overlay Run #1 -> save -> reopen fresh -> edit 1 field -> export+verify."""
    from app.workbench.window import WorkbenchWindow

    loaded.session.set_zone(cutoff=3.2)
    loaded.session.set_run(density=False)
    run_analysis(qtbot, loaded)

    # Edit cutoff + advanced run settings -> STALE + PREVIEW
    with qtbot.waitSignal(loaded.session.seriesReady, timeout=20000):
        loaded.zone_card.cutoff.setValue(4.8)
    loaded.session.set_run(gap_time=1.5, blocks=7, density=True, density_spacing=1.5, density_padding=8.0)
    assert loaded.session.is_stale() is True
    assert "STALE" in loaded.results.banner.text().upper()
    assert "PREVIEW" in loaded.results.timeline.caption.text().upper()
    assert loaded.results.t_mean.property("trust") != "ok"

    # Run #2 and overlay Run #1 via HistoryPanel button
    run_analysis(qtbot, loaded)
    assert len(loaded.session.snapshots) == 2
    loaded.right.show_page("runs")
    overlay_btns = [b for b in loaded.history.findChildren(QtWidgets.QPushButton) if "overlay" in b.text().lower()]
    assert overlay_btns
    QTest.mouseClick(overlay_btns[0], QtCore.Qt.MouseButton.LeftButton)
    QtWidgets.QApplication.processEvents()
    assert loaded.history.delta.isVisible()
    assert loaded.results.timeline._cmp is not None

    proj_path = tmp_path / "t403.json"
    loaded.session.save_project(str(proj_path))

    # Reopen in fresh WorkbenchWindow
    win2 = create_window(qtbot, tmp_path / "demo_cache_2")
    with qtbot.waitSignal(win2.session.summaryReady, timeout=30000):
        win2.session.load_project(str(proj_path))
    wait_until(qtbot, lambda: win2.session.selection_ok is not None, timeout=15000)

    assert win2.session.snapshots == []
    assert win2.run_card.f_gap.value() == pytest.approx(1.5)
    assert win2.run_card.f_blocks.value() == 7
    assert win2.run_card.f_density.value() is True

    # Adjust only frame_start=10 -> other 11 fields remain untouched
    win2.run_card.f_start.set_value(10, emit=True)
    assert win2.session.run.gap_time == pytest.approx(1.5)
    assert win2.session.run.blocks == 7
    assert win2.session.run.density is True

    run_analysis(qtbot, win2)
    out_dir = tmp_path / "t403_exp"
    with qtbot.waitSignal(win2.session.taskDone, timeout=60000):
        win2.session.export_data(str(out_dir))
    assert run_cli("verify", str(out_dir)).returncode == 0


def test_T4_04_large_3600_frame_25k_atom_inspection_cancel_and_restore(qtbot, window, large_synthetic_files):
    """T4-04: 3,600 frames x 25,514 atoms -> stride=1 & 3D subsampling badge -> scrub & cutoff -> R1 -> cancel R2 via Esc -> restore R1."""
    gro, xtc = large_synthetic_files
    payloads: list[dict] = []
    window.session.sceneReady.connect(payloads.append)

    load_inputs(qtbot, window, gro, xtc, timeout=60000)
    s = window.session
    assert s.run.stride == 1, "M1 contract: 3,600 frames must preserve stride=1"
    wait_until(qtbot, lambda: any(p.get("ok") for p in payloads), timeout=30000)
    out = [p for p in payloads if p.get("ok")][-1]
    assert out.get("is_subsampled") is True

    # Interactive frame scrub + cutoff change
    t_scrub = time.perf_counter()
    payloads.clear()
    window.stage.set_index(1800)
    wait_until(qtbot, lambda: any(p.get("ok") and p.get("frame") == 1800 for p in payloads), timeout=15000)
    assert time.perf_counter() - t_scrub < 5.0

    # Run #1 complete
    assert hasattr(s, "last_complete_result"), "M1 contract missing: Session.last_complete_result"
    assert hasattr(s, "restore_last_complete"), "M1 contract missing: Session.restore_last_complete"
    assert hasattr(s, "runCancelling"), "M1 contract missing: Session.runCancelling"
    s.set_run(density=False)
    r1 = run_analysis(qtbot, window, timeout=180000)
    assert r1.complete is True

    # Change cutoff -> start Run #2 -> cancel via Esc mid-run
    window.zone_card.cutoff.setValue(5.0)
    progress_seen: list[int] = []
    cancelling_hits: list[bool] = []
    s.runProgress.connect(lambda c, _t, _m: progress_seen.append(c))
    s.runCancelling.connect(lambda: cancelling_hits.append(True))

    s.start_run()
    wait_until(qtbot, lambda: any(p >= 10 for p in progress_seen) or not s.running, timeout=60000)
    if s.running:
        t0 = time.perf_counter()
        window.show()
        window.activateWindow()
        QtWidgets.QApplication.setActiveWindow(window)
        QTest.keyClick(window, QtCore.Qt.Key.Key_Escape)
        QtWidgets.QApplication.processEvents()
        assert len(cancelling_hits) >= 1
        wait_until(qtbot, lambda: not s.running, timeout=10000)
        assert time.perf_counter() - t0 < 5.0

    assert window.run_card.f_stride.isEnabled()
    s.restore_last_complete()
    assert s.result is r1


def test_T4_05_real_isovitexin_or_83k_fallback_lazy_tables_and_verify(qtbot, window, tmp_path):
    """T4-05: Real isovitexin (83,499 atoms x 501 frames, or 83k synthetic fallback) -> subsampling -> lazy Tables -> export+verify."""
    iso_gro = ISOVITEXIN_DIR / "production.gro"
    iso_xtc = ISOVITEXIN_DIR / "production.xtc"
    if iso_gro.is_file() and iso_xtc.is_file():
        gro, xtc = str(iso_gro), str(iso_xtc)
        anchor = "protein and resid 1-10"
        frame_stop = 50
    else:
        gro, xtc = write_fast_tip3p_system(
            tmp_path / "iso_fallback", "fb83k", n_solute=23000, n_waters=20000, n_frames=30, box=90.0
        )
        anchor = "resname LIG"
        frame_stop = 30

    payloads: list[dict] = []
    window.session.sceneReady.connect(payloads.append)
    load_inputs(qtbot, window, gro, xtc, timeout=60000)
    window.session.set_zone(anchor=anchor, cutoff=3.5)
    wait_until(qtbot, lambda: window.session.selection_ok is True, timeout=20000)
    payloads.clear()
    window.session.ask_scene(0)
    wait_until(qtbot, lambda: any(p.get("ok") for p in payloads), timeout=30000)
    out = [p for p in payloads if p.get("ok")][-1]
    assert out.get("is_subsampled") is True
    assert out["shown_solute_atoms"] <= 20000

    window.session.set_run(frame_stop=frame_stop, density=False)
    assert window.results.tabbar.currentIndex() == 0
    run_analysis(qtbot, window, timeout=180000)
    assert window.results.table.model.rowCount() == 0, "M2 contract: Tables must defer until active"

    window.results.tabbar.setCurrentIndex(5)
    QtWidgets.QApplication.processEvents()
    for mode in ("solvent", "visits", "frames"):
        window.results.table_mode.set_value(mode)
        QtWidgets.QApplication.processEvents()
    window.results.table.view.sortByColumn(0, QtCore.Qt.SortOrder.AscendingOrder)
    window.results.table.search.setText("SOL")
    QtWidgets.QApplication.processEvents()

    out_dir = tmp_path / "t405_exp"
    with qtbot.waitSignal(window.session.taskDone, timeout=60000):
        window.session.export_data(str(out_dir))
    assert run_cli("verify", str(out_dir)).returncode == 0


def test_T4_06_audit_trail_and_tamper_detection_recovery(qtbot, window, demo_files, tmp_path):
    """T4-06: Complete export -> copy+tamper traj -> GUI & CLI extract/verify detect -> restore traj -> verify passes."""
    gro = tmp_path / "t406.gro"
    xtc = tmp_path / "t406.xtc"
    shutil.copy2(demo_files[0], gro)
    shutil.copy2(demo_files[1], xtc)
    orig_bytes = xtc.read_bytes()

    load_inputs(qtbot, window, str(gro), str(xtc))
    window.session.set_run(density=False)
    run_analysis(qtbot, window)

    out_dir = tmp_path / "t406_exp"
    window.right.show_page("export")
    window.export.folder.setText(str(out_dir))
    with qtbot.waitSignal(window.session.taskDone, timeout=60000):
        QTest.mouseClick(window.export.save_data, QtCore.Qt.MouseButton.LeftButton)

    # Tamper 4 bytes
    with open(xtc, "r+b") as fh:
        fh.seek(200)
        fh.write(b"\x11\x22\x33\x44")

    window.export.n.setValue(1)
    with qtbot.waitSignal(window.session.taskFailed, timeout=30000) as blocker:
        QTest.mouseClick(window.export.extract_btn, QtCore.Qt.MouseButton.LeftButton)
    assert "changed" in blocker.args[1].lower() or "input" in blocker.args[1].lower()

    assert run_cli("extract", "--from-results", str(out_dir), "--out", str(tmp_path / "ext_fail")).returncode == 3
    assert run_cli("verify", str(out_dir)).returncode == 1
    QTest.mouseClick(window.export.verify_btn, QtCore.Qt.MouseButton.LeftButton)
    QtWidgets.QApplication.processEvents()
    assert "✗" in window.export.exp_status.text(), "M2 contract: ExportPanel._verify must detect input tamper"

    # Recover by restoring original trajectory
    xtc.write_bytes(orig_bytes)
    assert run_cli("verify", str(out_dir)).returncode == 0
    QTest.mouseClick(window.export.verify_btn, QtCore.Qt.MouseButton.LeftButton)
    QtWidgets.QApplication.processEvents()
    assert "✓" in window.export.exp_status.text()
