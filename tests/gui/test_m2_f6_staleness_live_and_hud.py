"""M2 F6 tests: staleness honesty, live streaming telemetry, unblocked preview, export confirmation/verify, and 3D subsampling HUD."""
from __future__ import annotations

import dataclasses
from pathlib import Path

import numpy as np
import pytest
from PyQt6 import QtCore, QtWidgets
from PyQt6.QtTest import QTest

from tests.gui.conftest import load, run

pytestmark = pytest.mark.gui


def test_results_panel_lifecycle_live_metrics_stale_and_revert(qtbot, loaded):
    s = loaded.session
    s.set_run(density=False)

    # Empty / preview before run
    assert s.result_state() in ("empty", "preview")
    assert loaded.results.banner.isVisible()

    # Simulate live run telemetry
    s.running = True
    s.runStarted.emit()
    s.stateChanged.emit()
    s.runLiveMetrics.emit({
        "done": 35,
        "total": 70,
        "frames_done": 35,
        "rate_fps": 120.0,
        "eta_s": 0.3,
        "mean_occ": 3.5,
        "occ_series_sample": {"times": [0.0, 1.0, 2.0], "n": [3, 4, 3]},
    })
    QtWidgets.QApplication.processEvents()
    assert "35 / 70" in loaded.results.banner.text()
    assert "LIVE" in loaded.results.timeline.caption.text()
    assert loaded.results.t_mean.property("trust") == "preview"
    s.running = False

    # Real run -> complete
    run(qtbot, loaded)
    assert s.result_state() == "complete"
    assert not loaded.results.banner.isVisible()
    for tile in (loaded.results.t_mean, loaded.results.t_occ, loaded.results.t_tau, loaded.results.t_rate):
        assert tile.property("trust") != "stale"

    # Change cutoff -> stale banner + stale tiles (never green 'ok')
    loaded.zone_card.cutoff.setValue(5.2)
    QtWidgets.QApplication.processEvents()
    assert s.result_state() == "stale"
    assert loaded.results.banner.isVisible()
    assert "STALE" in loaded.results.banner.text().upper()
    for tile in (loaded.results.t_mean, loaded.results.t_occ, loaded.results.t_tau, loaded.results.t_rate):
        assert tile.property("trust") == "stale"
        assert tile.property("trust") != "ok"

    # Unblocked preview post-Run-1 updates timeline without erasing last_complete_result
    r1 = s.last_complete_result
    loaded.results.set_preview({"ok": True, "times": [0.0, 1.0, 2.0], "n": [9, 10, 11]})
    QtWidgets.QApplication.processEvents()
    assert "PREVIEW" in loaded.results.timeline.caption.text().upper()
    assert float(np.mean(loaded.results.timeline._n)) == pytest.approx(10.0)
    assert s.last_complete_result is r1
    assert loaded.results.t_mean.property("trust") == "stale"

    # Reverting cutoff restores complete state & full plots
    loaded.zone_card.cutoff.setValue(3.5)
    QtWidgets.QApplication.processEvents()
    assert s.result_state() == "complete"
    assert not loaded.results.banner.isVisible()
    assert len(loaded.results.timeline._n) == 70


def test_partial_cancelled_restore_and_pre_frame1_cancel_restores_ui(qtbot, loaded):
    s = loaded.session
    s.set_run(density=False)
    r1 = run(qtbot, loaded)

    # Simulate partial result from a mid-run cancel while r1 is last_complete_result
    partial = dataclasses.replace(r1, complete=False)
    s.set_zone(cutoff=4.8)
    s._pending_run_project = s.build_project()
    s._pending_run_signature = s.signature()
    s.running = True
    s.runStarted.emit()
    s._on_run_finished(partial)
    QtWidgets.QApplication.processEvents()

    assert s.result is r1
    assert s.partial_result is partial
    assert "STALE" in loaded.results.banner.text().upper()

    # Keep partial -> partial_cancelled with Restore button visible & no green 'ok' tile
    assert s.keep_partial_result() is True
    QtWidgets.QApplication.processEvents()
    assert s.result_state() == "partial_cancelled"
    assert "PARTIAL" in loaded.results.banner.text().upper()
    assert loaded.results.restore_btn.isVisible()
    for tile in (loaded.results.t_mean, loaded.results.t_occ, loaded.results.t_tau, loaded.results.t_rate):
        assert tile.property("trust") != "ok"

    # Late/pending set_preview while partial_cancelled is not stale must NOT overwrite partial results
    prev_caption = loaded.results.timeline.caption.text()
    prev_n = loaded.results.timeline._n.copy()
    prev_note = loaded.results.t_mean.note._full
    loaded.results.set_preview({"ok": True, "times": [0.0, 1.0, 2.0], "n": [99, 98, 97]})
    QtWidgets.QApplication.processEvents()
    assert loaded.results.timeline.caption.text() == prev_caption
    assert np.array_equal(loaded.results.timeline._n, prev_n)
    assert loaded.results.t_mean.note._full == prev_note
    assert loaded.results.t_mean.property("trust") != "stale"

    # If user subsequently edits parameters (is_stale() == True), live preview resumes with stale trust
    # and all 4 tiles + banner reflect PARTIAL + STALE
    loaded.zone_card.cutoff.setValue(6.0)
    QtWidgets.QApplication.processEvents()
    assert s.is_stale() is True
    assert "PARTIAL + STALE" in loaded.results.banner.text().upper()
    for tile in (loaded.results.t_mean, loaded.results.t_occ, loaded.results.t_tau, loaded.results.t_rate):
        assert tile.property("trust") == "stale"

    loaded.results.set_preview({"ok": True, "times": [0.0, 1.0, 2.0], "n": [12, 13, 14]})
    QtWidgets.QApplication.processEvents()
    assert "PREVIEW" in loaded.results.timeline.caption.text().upper()
    assert loaded.results.t_mean.property("trust") == "stale"

    # Reverting cutoff back (is_stale() == False) restores partial timeline, note, banner, and non-stale partial tiles
    loaded.zone_card.cutoff.setValue(4.8)
    QtWidgets.QApplication.processEvents()
    assert s.is_stale() is False
    assert "PREVIEW" not in loaded.results.timeline.caption.text().upper()
    assert loaded.results.timeline.caption.text() == prev_caption
    assert np.array_equal(loaded.results.timeline._n, prev_n)
    assert loaded.results.t_mean.note._full == prev_note
    assert "PARTIAL RESULT" in loaded.results.banner.text().upper()
    assert "STALE" not in loaded.results.banner.text().upper()
    for tile in (loaded.results.t_mean, loaded.results.t_occ, loaded.results.t_tau, loaded.results.t_rate):
        assert tile.property("trust") not in ("stale", "ok")

    # Clicking restore_btn restores r1
    QTest.mouseClick(loaded.results.restore_btn, QtCore.Qt.MouseButton.LeftButton)
    QtWidgets.QApplication.processEvents()
    assert s.result is r1
    assert not loaded.results.restore_btn.isVisible()


def test_export_panel_stale_gate_extract_dir_isolation_and_verify_inputs(qtbot, loaded, tmp_path, monkeypatch):
    s = loaded.session
    s.set_run(density=False)
    run(qtbot, loaded)

    # 1. Stale confirmation gate rejects when user says No
    loaded.zone_card.cutoff.setValue(5.0)
    QtWidgets.QApplication.processEvents()
    assert s.is_stale()

    prompts: list[str] = []
    monkeypatch.setattr(
        QtWidgets.QMessageBox,
        "question",
        staticmethod(lambda *a, **k: (prompts.append(str(a[1])), QtWidgets.QMessageBox.StandardButton.No)[1]),
    )
    out_dir = tmp_path / "exp"
    loaded.right.show_page("export")
    loaded.export.folder.setText(str(out_dir))
    QTest.mouseClick(loaded.export.save_data, QtCore.Qt.MouseButton.LeftButton)
    QtWidgets.QApplication.processEvents()
    assert prompts and not (out_dir / "manifest.json").exists()
    assert "stale" in loaded.export.exp_status.text().lower()

    # 2. Revert stale, export data, then extract frames into a separate folder -> _last_export_dir must stay intact for verify_btn
    loaded.zone_card.cutoff.setValue(3.5)
    QtWidgets.QApplication.processEvents()
    with qtbot.waitSignal(s.taskDone, timeout=60000):
        QTest.mouseClick(loaded.export.save_data, QtCore.Qt.MouseButton.LeftButton)
    assert loaded.export._last_export_dir == str(out_dir)

    ext_parent = tmp_path / "ext_parent"
    loaded.export.folder.setText(str(ext_parent))
    with qtbot.waitSignal(s.taskDone, timeout=60000):
        QTest.mouseClick(loaded.export.extract_btn, QtCore.Qt.MouseButton.LeftButton)
    assert loaded.export._last_export_dir == str(out_dir)

    QTest.mouseClick(loaded.export.verify_btn, QtCore.Qt.MouseButton.LeftButton)
    QtWidgets.QApplication.processEvents()
    assert "✓" in loaded.export.exp_status.text()

    # 3. Tamper input file -> verify_inputs detects it
    traj = Path(s.trajectory)
    orig = traj.read_bytes()
    try:
        with open(traj, "r+b") as fh:
            fh.seek(120)
            fh.write(b"\x01\x02\x03\x04")
        QTest.mouseClick(loaded.export.verify_btn, QtCore.Qt.MouseButton.LeftButton)
        QtWidgets.QApplication.processEvents()
        assert "✗" in loaded.export.exp_status.text()
        assert "input changed" in loaded.export.exp_status.text().lower()
    finally:
        traj.write_bytes(orig)


def test_stage_view_subsampling_hud_only_when_subsampled(qtbot, loaded):
    stage = loaded.stage
    base_payload = {
        "ok": True,
        "frame": 0,
        "time_ps": 0.0,
        "n_in_zone": 4,
        "n_entered": 0,
        "n_left": 0,
        "total_solute_atoms": 22000,
        "shown_solute_atoms": 20000,
        "total_solvent_molecules": 4500,
        "shown_solvent_molecules": 4000,
        "is_subsampled": True,
    }
    stage._on_scene(base_payload)
    hud_txt = " ".join(stage.scene._hud)
    assert "Showing 20,000 of 22,000 atoms / 4,000 of 4,500 waters" in hud_txt
    assert "Showing 20,000 of 22,000 atoms" in stage.readout.toolTip()

    not_sub = dict(base_payload, shown_solute_atoms=22000, shown_solvent_molecules=4500, is_subsampled=False)
    stage._on_scene(not_sub)
    combined = (" ".join(stage.scene._hud) + " " + stage.readout.text() + " " + stage.readout.toolTip()).lower()
    assert "showing" not in combined and "subsampl" not in combined

    stage._on_reset()
    assert stage.scene._hud == []
