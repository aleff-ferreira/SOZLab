"""M2 F7 tests: Stepper gating, guarded shortcuts + Ctrl+K palette, RunBar cancel/recovery, ImportCard, RunCard 12-field hydration, ZoneCard slider."""
from __future__ import annotations

import dataclasses

import pytest
from PyQt6 import QtCore, QtWidgets
from PyQt6.QtTest import QTest

from app.workbench.widgets import Stepper
from app.workbench.window import CommandPaletteDialog
from tests.gui.conftest import load, run

pytestmark = pytest.mark.gui


def test_stepper_renders_all_states_and_gates_blocked_navigation(qtbot, window):
    st = window.stepper
    for state in ("pending", "ready", "active", "running", "done", "stale", "partial", "blocked"):
        st.set_state("run", state)
        st.set_reason("run", "Need zone" if state in ("blocked", "pending") else "")
        window.grab()
    window._sync_steps()

    assert window.session.step_state()["export"] == "blocked"
    assert window.session.step_blocked_reason("export")
    before_right = window.right.keys[window.right.stack.currentIndex()]

    window.stepper.stepClicked.emit("export")
    QtWidgets.QApplication.processEvents()
    after_right = window.right.keys[window.right.stack.currentIndex()]
    assert after_right == before_right and after_right != "export"
    assert "first" in window.status_label.text().lower() or "run" in window.status_label.text().lower()


def test_space_guarded_when_typing_and_ctrl_1_to_5_and_ctrl_k_palette(qtbot, loaded):
    s = loaded.session
    s.set_run(density=False)
    run(qtbot, loaded)
    qtbot.waitUntil(lambda: loaded.stage.play.isEnabled(), timeout=15000)

    loaded.show()
    loaded.activateWindow()
    loaded.run_card.open_advanced(True)
    loaded.results.tabbar.setCurrentIndex(loaded.results._tables_tab_idx)
    QtWidgets.QApplication.processEvents()

    for w in (loaded.zone_card.selection, loaded.zone_card.cutoff, loaded.run_card.f_stride.control, loaded.results.table.search):
        w.setFocus()
        QtWidgets.QApplication.processEvents()
        QTest.keyClick(w, QtCore.Qt.Key.Key_Space)
        QtWidgets.QApplication.processEvents()
        assert loaded.stage.play.isChecked() is False

    # Focusing StageView (proxy -> SceneView) allows Space to toggle play
    loaded.stage.setFocus()
    QtWidgets.QApplication.processEvents()
    QTest.keyClick(loaded.stage, QtCore.Qt.Key.Key_Space)
    QtWidgets.QApplication.processEvents()
    assert loaded.stage.play.isChecked() is True
    loaded.stage.play.setChecked(False)

    # Ctrl+1..5 navigation
    QTest.keyClick(loaded, QtCore.Qt.Key.Key_5, QtCore.Qt.KeyboardModifier.ControlModifier)
    assert loaded.right.keys[loaded.right.stack.currentIndex()] == "export"
    QTest.keyClick(loaded, QtCore.Qt.Key.Key_4, QtCore.Qt.KeyboardModifier.ControlModifier)
    assert loaded.right.keys[loaded.right.stack.currentIndex()] == "trust"

    # Ctrl+K opens non-blocking CommandPaletteDialog, filters, executes, and closes
    QTest.keyClick(loaded, QtCore.Qt.Key.Key_K, QtCore.Qt.KeyboardModifier.ControlModifier)
    QtWidgets.QApplication.processEvents()
    pal = getattr(loaded, "_palette", None)
    assert isinstance(pal, CommandPaletteDialog) and pal.isVisible()
    pal.search.setText("Cutoff distance")
    QtWidgets.QApplication.processEvents()
    assert pal.list.count() >= 1
    QTest.keyClick(pal.search, QtCore.Qt.Key.Key_Return)
    QtWidgets.QApplication.processEvents()
    assert not pal.isVisible()
    assert loaded.zone_card.cutoff.hasFocus()


def test_runbar_cancelling_live_metrics_and_recovery_row(qtbot, loaded):
    s = loaded.session
    s.set_run(density=False)
    r1 = run(qtbot, loaded)

    # Cancelling state preserves "Cancelling..." across refresh()
    s.running = True
    s.cancelling = True
    s.runCancelling.emit()
    loaded.runbar.refresh()
    assert not loaded.runbar.cancel_btn.isEnabled()
    assert "cancelling" in loaded.runbar.cancel_btn.text().lower()

    # Live metrics updates progress & status when not cancelling
    s.cancelling = False
    s.runLiveMetrics.emit({"done": 20, "total": 40, "rate_fps": 88.0, "eta_s": 0.2, "mean_occ": 2.75})
    assert loaded.runbar.progress.maximum() == 40
    assert loaded.runbar.progress.value() == 20
    assert "88 fps" in loaded.runbar.status.text()

    # Mid-run partial + preserved last_complete_result -> recovery_row offers toggle & dismiss
    s.running = False
    partial = dataclasses.replace(r1, complete=False)
    s.partial_result = partial
    s.last_complete_result = r1
    s.result = r1
    loaded.runbar.refresh()
    assert loaded.runbar.recovery_row.isVisibleTo(loaded) or loaded.runbar.recovery_row.isHidden() is False
    assert loaded.runbar.keep_partial_btn.isHidden() is False
    assert loaded.runbar.restore_btn.isHidden() is True
    assert loaded.runbar.dismiss_recovery_btn.toolTip()

    QTest.mouseClick(loaded.runbar.keep_partial_btn, QtCore.Qt.MouseButton.LeftButton)
    QtWidgets.QApplication.processEvents()
    assert s.result is partial
    assert loaded.runbar.restore_btn.isHidden() is False
    assert loaded.runbar.keep_partial_btn.isHidden() is True

    QTest.mouseClick(loaded.runbar.dismiss_recovery_btn, QtCore.Qt.MouseButton.LeftButton)
    QtWidgets.QApplication.processEvents()
    assert loaded.runbar.recovery_row.isHidden() is True


def test_import_card_progress_cancel_diagnosis_and_large_traj(qtbot, window):
    s = window.session
    ic = window.import_card

    # 1. Progress & cancel_load
    cancel_calls: list[bool] = []
    orig_cancel = s.cancel_load
    s.cancel_load = lambda: (cancel_calls.append(True), orig_cancel())[1]
    s.loading = True
    s.inputsChanged.emit()
    s.loadProgress.emit(2, 4, "Counting frames…")
    assert ic.loading_bar.maximum() == 4 and ic.loading_bar.value() == 2
    assert "Counting frames" in ic.loading_label.text()
    QTest.mouseClick(ic.cancel_load_btn, QtCore.Qt.MouseButton.LeftButton)
    assert cancel_calls == [True]
    assert ic.stack.currentIndex() == 0

    # 2. Structured error diagnosis
    assert "atom count" in ic._diagnose_open_error("Atom count mismatch: 100 vs 200").lower()
    assert "not be found" in ic._diagnose_open_error("FileNotFoundError: missing.xtc").lower()
    assert "format" in ic._diagnose_open_error("Unknown format .foo").lower()
    assert "empty" in ic._diagnose_open_error("File is empty or truncated").lower()

    # 3. Large trajectory 1-click choice
    s.summary = {
        "topology": "a.gro",
        "trajectory": "a.xtc",
        "n_atoms": 1000,
        "n_frames": 6000,
        "timing": {"dt_median": 2.0, "uniform": True},
        "box": [30, 30, 30, 90, 90, 90],
        "species": [{"resname": "SOL", "n_residues": 300, "kind": "water"}],
        "water_resnames": ["SOL"],
        "probe_selection": "name OW",
        "components": [{"label": "Ligand", "selection": "resname LIG", "n_atoms": 10, "kind": "ligand"}],
        "time_assumed": False,
        "notes": [],
        "min_image_limit": 15.0,
    }
    s.zone.anchor = "resname LIG"
    s.selection_ok = True
    s.summaryReady.emit(s.summary)
    QtWidgets.QApplication.processEvents()
    assert ic.large_traj_box.isHidden() is False
    assert s.run.stride == 1

    QTest.mouseClick(ic.large_traj_keep_btn, QtCore.Qt.MouseButton.LeftButton)
    assert ic.large_traj_box.isHidden() is True
    assert s.run.stride == 1

    ic._large_traj_dismissed = False
    ic._refresh_large_traj()
    assert ic.large_traj_box.isHidden() is False
    QTest.mouseClick(ic.large_traj_apply_btn, QtCore.Qt.MouseButton.LeftButton)
    assert s.run.stride > 1
    assert window.run_card.f_stride.value() == s.run.stride


def test_run_card_cancel_unlock_and_12_field_hydration(qtbot, loaded, tmp_path):
    s = loaded.session
    rc = loaded.run_card

    # runCancelled unlocks RunCard
    s.runStarted.emit()
    assert not rc.f_stride.isEnabled()
    s.runCancelled.emit()
    assert rc.f_stride.isEnabled() and rc.f_start.isEnabled()

    # 12-field project save/load hydration
    out_dir = str(tmp_path / "custom_out")
    s.set_run(
        frame_start=3,
        frame_stop=40,
        stride=2,
        gap_time=1.25,
        blocks=6,
        stride_sensitivity=False,
        workers=2,
        dt_override=0.5,
        density=True,
        density_spacing=1.5,
        density_padding=9.0,
        output_dir=out_dir,
    )
    p = tmp_path / "proj12.json"
    s.save_project(str(p))

    from app.workbench.window import WorkbenchWindow

    w2 = WorkbenchWindow(demo_dir=str(tmp_path / "demo_c"))
    qtbot.addWidget(w2)
    try:
        with qtbot.waitSignal(w2.session.summaryReady, timeout=30000):
            w2.session.load_project(str(p))
        qtbot.waitUntil(lambda: w2.session.selection_ok is not None, timeout=10000)

        rc2 = w2.run_card
        assert rc2.f_start.value() == 3
        assert rc2.f_stop.value() == 40
        assert rc2.f_stride.value() == 2
        assert rc2.f_gap.value() == pytest.approx(1.25)
        assert rc2.f_blocks.value() == 6
        assert rc2.f_sens.value() is False
        assert rc2.f_workers.value() == 2
        assert rc2.f_dt.value() == pytest.approx(0.5)
        assert rc2.f_dt.isHidden() is False
        assert rc2.f_density.value() is True
        assert rc2.f_spacing.value() == pytest.approx(1.5)
        assert rc2.f_padding.value() == pytest.approx(9.0)
        assert rc2.f_outdir.value() == out_dir

        # Editing 1 field keeps the other 11 intact
        rc2.f_stride.set_value(4, emit=True)
        assert w2.session.run.stride == 4
        assert w2.session.run.frame_start == 3
        assert w2.session.run.frame_stop == 40
        assert w2.session.run.dt_override == pytest.approx(0.5)
        assert w2.session.run.output_dir == out_dir
    finally:
        w2.close()


def test_zone_card_slider_scales_with_large_min_image_limit_and_syncs_solvent(qtbot, loaded):
    zc = loaded.zone_card
    s = loaded.session
    summary = dict(s.summary, min_image_limit=22.0)
    zc._on_summary(summary)
    assert zc.cutoff.maximum() >= 30.0
    assert zc.slider.maximum() >= 300
    zc.cutoff.setValue(25.0)
    QtWidgets.QApplication.processEvents()
    assert zc.slider.value() == 250

    # Cutoff > 12 A keeps line visible inside CutoffGuide x-range (both on slider change and _on_curve)
    zc.slider.setValue(185)
    QtWidgets.QApplication.processEvents()
    assert zc.cutoff.value() == pytest.approx(18.5)
    zc._on_curve({"ok": True, "nearest": [2.5, 3.0, 3.5, 4.0, 5.0, 8.0]})
    QtWidgets.QApplication.processEvents()
    x_lo, x_hi = zc.guide.plot.viewRange()[0]
    assert x_lo <= 18.5 <= x_hi, f"18.5 A cutoff outside guide xRange=({x_lo}, {x_hi})"

    s.set_solvent(resnames=["WAT"])
    QtWidgets.QApplication.processEvents()
    assert zc.f_names.value() == "WAT"


def test_reload_smaller_project_and_inputs_over_existing_window_does_not_clobber_run_spec(qtbot, tmp_path):
    from app.workbench.window import WorkbenchWindow
    from engine.synthetic import make_brownian_system

    big_dir = tmp_path / "big400"
    small_dir = tmp_path / "small200"
    big_dir.mkdir()
    small_dir.mkdir()
    g_big, x_big = make_brownian_system(n_frames=400, n_waters=30).write(str(big_dir), "big", "xtc")
    g_small, x_small = make_brownian_system(n_frames=200, n_waters=30).write(str(small_dir), "small", "xtc")

    # Save a 200-frame project with explicit (frame_start=3, frame_stop=40, stride=2)
    w_src = WorkbenchWindow(demo_dir=str(tmp_path / "demo_src"))
    qtbot.addWidget(w_src)
    proj_path = tmp_path / "small_proj.json"
    try:
        with qtbot.waitSignal(w_src.session.summaryReady, timeout=30000):
            w_src.session.open_inputs(g_small, x_small)
        qtbot.waitUntil(lambda: w_src.session.selection_ok is not None, timeout=10000)
        w_src.session.set_run(frame_start=3, frame_stop=40, stride=2, blocks=7)
        w_src.session.save_project(str(proj_path))
    finally:
        w_src.close()

    # Existing window opens 400-frame trajectory and sets larger frame_start/frame_stop/stride + large f_bcut
    w = WorkbenchWindow(demo_dir=str(tmp_path / "demo_main"))
    qtbot.addWidget(w)
    try:
        with qtbot.waitSignal(w.session.summaryReady, timeout=30000):
            w.session.open_inputs(g_big, x_big)
        qtbot.waitUntil(lambda: w.session.selection_ok is not None, timeout=10000)
        w.session.set_run(frame_start=50, frame_stop=350, stride=5)
        w.zone_card.f_bcut.set_value(28.0, emit=False)
        QtWidgets.QApplication.processEvents()
        assert w.run_card.f_stop.value() == 350

        # 1. Load 200-frame project into existing window -> must NOT clobber to (50, 200, 5)
        with qtbot.waitSignal(w.session.summaryReady, timeout=30000):
            w.session.load_project(str(proj_path))
        qtbot.waitUntil(lambda: w.session.selection_ok is not None, timeout=10000)
        qtbot.wait(300)  # allow any ZoneCard debounce timer window (220ms) to settle
        assert (w.session.run.frame_start, w.session.run.frame_stop, w.session.run.stride) == (3, 40, 2)
        assert w.session.run.blocks == 7
        assert (w.run_card.f_start.value(), w.run_card.f_stop.value(), w.run_card.f_stride.value()) == (3, 40, 2)

        # 2. Set larger window again on 400f, then plain open_inputs(200f) -> must reset cleanly to (0, None, 1)
        with qtbot.waitSignal(w.session.summaryReady, timeout=30000):
            w.session.open_inputs(g_big, x_big)
        qtbot.waitUntil(lambda: w.session.selection_ok is not None, timeout=10000)
        w.session.set_run(frame_start=50, frame_stop=350, stride=5)
        QtWidgets.QApplication.processEvents()

        with qtbot.waitSignal(w.session.summaryReady, timeout=30000):
            w.session.open_inputs(g_small, x_small)
        qtbot.waitUntil(lambda: w.session.selection_ok is not None, timeout=10000)
        QtWidgets.QApplication.processEvents()
        assert (w.session.run.frame_start, w.session.run.frame_stop, w.session.run.stride) == (0, None, 1)
        assert (w.run_card.f_start.value(), w.run_card.f_stop.value(), w.run_card.f_stride.value()) == (0, 0, 1)
    finally:
        w.close()


def test_zone_card_debounce_cancelled_on_inputs_changed_and_loading(qtbot, loaded, tmp_path):
    from app.workbench.window import WorkbenchWindow

    # Save a project with explicit cutoff_b=5.5
    s = loaded.session
    s.set_zone(anchor_b="resname SOL", cutoff_b=5.5)
    proj_path = tmp_path / "proj_bcut.json"
    s.save_project(str(proj_path))

    # On a second window already loaded with demo, arm ZoneCard._debounce right before slow load_project()
    w = WorkbenchWindow(demo_dir=str(tmp_path / "demo_debounce"))
    qtbot.addWidget(w)
    try:
        with qtbot.waitSignal(w.session.summaryReady, timeout=30000):
            w.session.open_inputs(s.topology, s.trajectory)
        qtbot.waitUntil(lambda: w.session.selection_ok is not None, timeout=10000)

        w.zone_card.f_bcut.set_value(16.0, emit=True)
        assert w.zone_card._debounce.isActive() is True

        orig_load = w.session.preview.load
        w.session.preview.load = lambda topo, traj: QtCore.QTimer.singleShot(320, lambda: orig_load(topo, traj))

        with qtbot.waitSignal(w.session.summaryReady, timeout=30000):
            w.session.load_project(str(proj_path))
            # Immediately after inputsChanged: debounce stopped & loading guard active
            assert w.session.loading is True
            assert w.zone_card._debounce.isActive() is False
            # Direct _push_advanced() call while loading must be ignored
            w.zone_card._push_advanced()
            assert w.session.zone.cutoff_b == pytest.approx(5.5)
            qtbot.wait(280)
            assert w.session.zone.cutoff_b == pytest.approx(5.5)

        qtbot.waitUntil(lambda: w.session.selection_ok is not None, timeout=10000)
        qtbot.wait(280)
        assert w.session.zone.cutoff_b == pytest.approx(5.5)
        assert w.zone_card.f_bcut.value() == pytest.approx(5.5)
    finally:
        w.close()
