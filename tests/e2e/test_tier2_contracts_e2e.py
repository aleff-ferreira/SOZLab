"""Tier 2 Opaque-Box E2E Tests: Boundary, Corner & Negative Cases (E1-E8, 44 items across 42 test functions)."""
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
    ROOT,
    create_window,
    load_inputs,
    run_analysis,
    run_bench,
    run_cli,
    wait_until,
)

pytestmark = [pytest.mark.e2e, pytest.mark.gui]


def _focus_and_key(win, widget, key, modifiers=QtCore.Qt.KeyboardModifier.NoModifier) -> None:
    app = QtWidgets.QApplication.instance()
    win.show()
    win.activateWindow()
    if app is not None:
        app.setActiveWindow(win)
    widget.setFocus()
    if app is not None:
        app.processEvents()
    QTest.keyClick(widget, key, modifiers)
    if app is not None:
        app.processEvents()


# ==================================================================================================== E1 Boundary / Negative
def test_T2_E1_01_nonexistent_topology_shows_recoverable_error(qtbot, window, tmp_path):
    missing = str(tmp_path / "does_not_exist.gro")
    with qtbot.waitSignal(window.session.summaryFailed, timeout=20000) as blocker:
        window.session.open_inputs(missing, None)
    assert "not found" in blocker.args[0].lower() or "no such" in blocker.args[0].lower()
    assert window.import_card.stack.currentIndex() == 3
    assert window.session.loading is False
    assert window.import_card.error_text.text().strip()


def test_T2_E1_02_mismatched_and_truncated_files_recover_cleanly(qtbot, window, demo_files, tmp_path):
    from engine.synthetic import make_demo_system

    other_dir = tmp_path / "other"
    make_demo_system(n_waters=40, n_frames=5, box=20.0, seed=3).write(str(other_dir), "o", "xtc")
    with qtbot.waitSignal(window.session.summaryFailed, timeout=20000):
        window.session.open_inputs(demo_files[0], str(other_dir / "o.xtc"))
    assert window.import_card.stack.currentIndex() == 3

    empty_xtc = tmp_path / "empty.xtc"
    empty_xtc.write_bytes(b"")
    with qtbot.waitSignal(window.session.summaryFailed, timeout=20000):
        window.session.open_inputs(demo_files[0], str(empty_xtc))
    assert window.import_card.stack.currentIndex() == 3

    # Window recovers cleanly on valid reload
    load_inputs(qtbot, window, demo_files[0], demo_files[1])
    assert window.import_card.stack.currentIndex() == 1


def test_T2_E1_03_unrecognised_extensions_rejected_with_warning(qtbot, window, tmp_path):
    txt = tmp_path / "notes.txt"
    md = tmp_path / "readme.md"
    txt.write_text("hello\n", encoding="utf-8")
    md.write_text("# hi\n", encoding="utf-8")

    messages: list[tuple[str, str]] = []
    window.session.message.connect(lambda m, k: messages.append((m, k)))
    ok = window.session.open_paths([str(txt), str(md)])
    assert ok is False
    assert window.session.summary is None
    assert any(k == "warn" for _m, k in messages)


def test_T2_E1_04_single_frame_topology_only_flags_oneframe(qtbot, window, demo_files):
    load_inputs(qtbot, window, demo_files[0], None)
    assert window.session.summary["n_frames"] == 1
    assert any(i.code == "run.oneframe" for i in window.session.issues())
    assert "1 frames" in window.import_card.line1.text().lower()
    tc = window.import_card.time_chip.text().lower()
    assert "single frame" in tc or "assumed" in tc

    window.session.set_run(density=False)
    res = run_analysis(qtbot, window)
    assert res.complete is True
    assert window.results.t_tau.value_label.text() == "n/a"
    assert window.results.t_rate.value_label.text() == "n/a"


def test_T2_E1_05_xyz_no_timestamps_assumed_then_dt_override_restores_timing(qtbot, window, xyz_trajectory_files):
    pdb, xyz = xyz_trajectory_files
    load_inputs(qtbot, window, pdb, xyz)
    s = window.session
    assert s.summary["time_assumed"] is True
    window.run_card.open_advanced(True)
    QtWidgets.QApplication.processEvents()
    assert window.run_card.f_dt.isVisible()

    # First run without dt_override -> timing not trusted
    s.set_zone(anchor="resname LIG", cutoff=5.0)
    s.set_run(density=False)
    res1 = run_analysis(qtbot, window)
    assert res1.qc_summary["timing"]["trusted"] is False
    assert window.results.t_tau.value_label.text() == "n/a"
    assert window.results.t_rate.value_label.text() == "n/a"

    # Set dt_override -> trusted timing restored
    window.run_card.f_dt.set_value(0.25, emit=True)
    res2 = run_analysis(qtbot, window)
    assert res2.qc_summary["timing"]["trusted"] is True
    assert res2.qc_summary["timing"]["source"] != "assumed"


def test_T2_E1_06_non_periodic_xyz_warns_and_still_exports_manifest(qtbot, window, xyz_trajectory_files, tmp_path):
    from engine.export import verify_export

    pdb, xyz = xyz_trajectory_files
    load_inputs(qtbot, window, pdb, xyz)
    s = window.session
    assert any("no periodic box" in i.message.lower() for i in s.issues())
    s.set_zone(anchor="resname LIG", cutoff=5.0)
    s.set_run(density=False)
    res = run_analysis(qtbot, window)
    assert res.qc_summary["pbc_used"] is False
    assert any("pbc" in it["id"] for it in res.qc_summary["trust"])

    out_dir = tmp_path / "xyz_export"
    with qtbot.waitSignal(s.taskDone, timeout=60000):
        s.export_data(str(out_dir))
    assert (out_dir / "manifest.json").is_file()
    assert verify_export(str(out_dir)) == []


# ==================================================================================================== E2 Boundary / Negative
def test_T2_E2_01_nonpositive_cutoff_blocks_run(qtbot, loaded):
    s = loaded.session
    s.set_zone(cutoff=0.0)
    assert any(i.code == "zone.cutoff" and i.level == "error" for i in s.issues())
    assert s.can_run() is False
    assert loaded.runbar.run_btn.isEnabled() is False

    s.set_zone(cutoff=-1.0)
    assert s.can_run() is False
    assert loaded.runbar.run_btn.isEnabled() is False


def test_T2_E2_02_zero_occupancy_cutoff_parity_and_trust_warning(qtbot, loaded, tmp_path):
    from engine.analysis import write_project_json

    s = loaded.session
    s.set_zone(cutoff=0.1)
    s.set_run(density=False)
    res = run_analysis(qtbot, loaded)
    soz_name = next(iter(res.soz_results))
    summ = res.soz_results[soz_name].summary
    assert summ["occupancy_fraction"] == 0.0
    assert summ["mean_n_solvent"] == 0.0
    assert any(it["id"] == "occupancy.zero" and it["level"] == "warning" for it in res.qc_summary["trust"])

    proj_path = tmp_path / "zero_occ.json"
    write_project_json(s.run_project, str(proj_path))
    cli_out = tmp_path / "cli_zero"
    proc = run_cli("run", "--project", str(proj_path), "--output", str(cli_out))
    assert proc.returncode == 0, proc.stderr
    sc = json.loads((cli_out / f"soz_{soz_name}" / "summary.json").read_text(encoding="utf-8"))
    assert sc["occupancy_fraction"] == 0.0
    assert sc["mean_n_solvent"] == 0.0


def test_T2_E2_03_cutoff_exceeding_min_image_limit_warns_and_syncs_slider(qtbot, loaded, tmp_path):
    from engine.analysis import write_project_json

    s = loaded.session
    lim = float(s.summary["min_image_limit"])
    big_cut = round(lim + 2.0, 2)
    loaded.zone_card.cutoff.setValue(big_cut)
    QtWidgets.QApplication.processEvents()

    assert any(i.code == "zone.halfbox" and i.level == "warn" for i in s.issues())
    assert loaded.zone_card.slider.maximum() >= int(round(big_cut * 10)), (
        "M2 contract: ZoneCard.slider maximum must stay synced with cutoff.maximum()"
    )
    assert loaded.zone_card.slider.value() == int(round(big_cut * 10))

    s.set_run(density=False, frame_stop=20)
    res = run_analysis(qtbot, loaded)
    gui_mean = res.soz_results[next(iter(res.soz_results))].summary["mean_n_solvent"]

    proj_path = tmp_path / "halfbox.json"
    write_project_json(s.run_project, str(proj_path))
    cli_out = tmp_path / "cli_hb"
    proc = run_cli("run", "--project", str(proj_path), "--output", str(cli_out))
    assert proc.returncode == 0, proc.stderr
    sc = json.loads((cli_out / "soz_Zone" / "summary.json").read_text(encoding="utf-8"))
    assert gui_mean == pytest.approx(sc["mean_n_solvent"], rel=1e-12)


@pytest.mark.parametrize("probe_pos", ["atom", "cog", "com"])
def test_T2_E2_04_straddling_water_across_pbc_all_probe_modes_match_cli(qtbot, window, straddling_files, tmp_path, probe_pos):
    from engine.analysis import write_project_json

    gro, xtc = straddling_files
    load_inputs(qtbot, window, gro, xtc)
    window.session.set_zone(cutoff=3.5)
    window.session.set_solvent(probe_position=probe_pos)
    window.session.set_run(density=False, stride_sensitivity=False)
    res = run_analysis(qtbot, window)
    pf = res.soz_results[next(iter(res.soz_results))].per_frame
    assert (pf["n_solvent"] == 1).all(), f"Expected n_solvent==1 for probe_position={probe_pos}"

    proj_path = tmp_path / f"straddle_{probe_pos}.json"
    write_project_json(window.session.run_project, str(proj_path))
    cli_out = tmp_path / f"cli_{probe_pos}"
    proc = run_cli("run", "--project", str(proj_path), "--output", str(cli_out))
    assert proc.returncode == 0, proc.stderr
    df_cli = pd.read_csv(cli_out / "soz_Zone" / "per_frame.csv")
    assert (df_cli["n_solvent"] == 1).all()


def test_T2_E2_05_single_atom_water_brownian_classified_and_cli_parity(qtbot, window, brownian_files, tmp_path):
    from engine.analysis import write_project_json

    gro, xtc = brownian_files
    load_inputs(qtbot, window, gro, xtc)
    assert "SOL" in window.session.summary["water_resnames"], (
        "M1 contract: single-atom SOL water in make_brownian_system must be classified as water, not ion"
    )
    window.session.set_zone(cutoff=4.0)
    window.session.set_run(density=False, frame_stop=100)
    res = run_analysis(qtbot, window)
    soz_name = next(iter(res.soz_results))
    gui_pf = res.soz_results[soz_name].per_frame
    gui_tau = res.soz_results[soz_name].summary["residence"]["continuous"]["tau_survival_integral"]

    proj_path = tmp_path / "brownian_1atom.json"
    write_project_json(window.session.run_project, str(proj_path))
    cli_out = tmp_path / "cli_brownian"
    proc = run_cli("run", "--project", str(proj_path), "--output", str(cli_out))
    assert proc.returncode == 0, proc.stderr
    cli_pf = pd.read_csv(cli_out / f"soz_{soz_name}" / "per_frame.csv")
    cli_summ = json.loads((cli_out / f"soz_{soz_name}" / "summary.json").read_text(encoding="utf-8"))
    np.testing.assert_array_equal(gui_pf["n_solvent"].to_numpy(int), cli_pf["n_solvent"].to_numpy(int))
    assert gui_tau == pytest.approx(cli_summ["residence"]["continuous"]["tau_survival_integral"], rel=1e-12)


# ==================================================================================================== E3 Boundary / Negative
def test_T2_E3_01_corrupt_json_open_project_shows_error_toast_no_crash(qtbot, window, tmp_path, monkeypatch):
    bad_json = tmp_path / "corrupt.json"
    bad_json.write_text("{not valid json", encoding="utf-8")
    monkeypatch.setattr(
        QtWidgets.QFileDialog,
        "getOpenFileName",
        staticmethod(lambda *_a, **_k: (str(bad_json), "SOZLab projects (*.json)")),
    )
    window.open_project()
    QtWidgets.QApplication.processEvents()
    assert window.session.summary is None
    assert "could not read" in window.status_label.text().lower() or "expecting" in window.status_label.text().lower()


def test_T2_E3_02_project_referencing_missing_topology_enters_error_state(qtbot, window, demo_files, tmp_path):
    load_inputs(qtbot, window, demo_files[0], demo_files[1])
    proj_path = tmp_path / "missing_topo_proj.json"
    window.session.save_project(str(proj_path))
    data = json.loads(proj_path.read_text(encoding="utf-8"))
    data["inputs"]["topology"] = str(tmp_path / "deleted.gro")
    proj_path.write_text(json.dumps(data, indent=2), encoding="utf-8")

    with qtbot.waitSignal(window.session.summaryFailed, timeout=20000):
        window.session.load_project(str(proj_path))
    assert window.import_card.stack.currentIndex() == 3
    assert window.session.loading is False


def test_T2_E3_03_legacy_v20_seeds_and_water_oxygen_names_load_and_match_cli(qtbot, window, demo_files, tmp_path):
    gro, xtc = demo_files
    v20 = {
        "version": "2.0",
        "inputs": {"topology": gro, "trajectory": xtc},
        "solvent": {
            "water_resnames": ["SOL"],
            "water_oxygen_names": ["OW"],
            "include_ions": False,
        },
        "seeds": {
            "lig": {"label": "lig", "selection": "resname LIG", "updating": False}
        },
        "sozs": [
            {
                "name": "legacy_shell",
                "root": {"type": "distance", "params": {"selection_label": "lig", "cutoff": 3.6, "unit": "A"}, "children": []},
            }
        ],
        "analysis": {"frame_start": 0, "frame_stop": 30, "stride": 1, "uncertainty_blocks": 3},
        "outputs": {"output_dir": str(tmp_path / "v20_out")},
    }
    v20_path = tmp_path / "legacy_v20.json"
    v20_path.write_text(json.dumps(v20, indent=2), encoding="utf-8")

    with qtbot.waitSignal(window.session.summaryReady, timeout=30000):
        window.session.load_project(str(v20_path))
    wait_until(qtbot, lambda: window.session.selection_ok is not None, timeout=15000)

    assert window.session.zone.anchor == "resname LIG"
    assert window.session.zone.cutoff == pytest.approx(3.6)
    res = run_analysis(qtbot, window)
    gui_out = tmp_path / "gui_v20"
    with qtbot.waitSignal(window.session.taskDone, timeout=60000):
        window.session.export_data(str(gui_out))

    cli_out = tmp_path / "cli_v20"
    proc = run_cli("run", "--project", str(v20_path), "--output", str(cli_out))
    assert proc.returncode == 0, proc.stderr
    soz_name = next(iter(res.soz_results))
    df_gui = pd.read_csv(gui_out / f"soz_{soz_name}" / "per_frame.csv")
    df_cli = pd.read_csv(cli_out / "soz_legacy_shell" / "per_frame.csv")
    pd.testing.assert_frame_equal(df_gui[["frame", "n_solvent"]], df_cli[["frame", "n_solvent"]])


def test_T2_E3_04_frame_window_and_dt_override_exact_restoration(qtbot, loaded, tmp_path):
    loaded.session.set_run(frame_start=10, frame_stop=50, stride=2, dt_override=0.2)
    p = tmp_path / "window_rt.json"
    loaded.session.save_project(str(p))

    loaded.session.set_run(frame_start=0, frame_stop=None, stride=1, dt_override=None)
    with qtbot.waitSignal(loaded.session.summaryReady, timeout=30000):
        loaded.session.load_project(str(p))
    wait_until(qtbot, lambda: loaded.session.selection_ok is not None, timeout=15000)

    assert loaded.session.window_frames() == list(range(10, 50, 2))
    assert loaded.session.effective_frames() == 20
    assert loaded.run_card.f_start.value() == 10
    assert loaded.run_card.f_stop.value() == 50
    assert loaded.run_card.f_dt.value() == pytest.approx(0.2)


def test_T2_E3_05_save_project_before_files_loaded_warns_and_writes_nothing(qtbot, window, tmp_path, monkeypatch):
    target = tmp_path / "should_not_exist.json"
    called: list[bool] = []

    def _fail_dialog(*_a, **_k):
        called.append(True)
        return (str(target), "SOZLab projects (*.json)")

    monkeypatch.setattr(QtWidgets.QFileDialog, "getSaveFileName", staticmethod(_fail_dialog))
    window.save_project()
    QtWidgets.QApplication.processEvents()
    assert not called
    assert not target.exists()
    assert "open some files first" in window.status_label.text().lower()


# ==================================================================================================== E4 Boundary / Negative
def test_T2_E4_01_cancel_when_idle_is_safe_noop(qtbot, loaded):
    loaded.session.set_run(density=False)
    res = run_analysis(qtbot, loaded)

    cancelled: list[bool] = []
    failed: list[str] = []
    loaded.session.runCancelled.connect(lambda: cancelled.append(True))
    loaded.session.runFailed.connect(failed.append)

    loaded.session.cancel_run()
    _focus_and_key(loaded, loaded, QtCore.Qt.Key.Key_Escape)
    QtWidgets.QApplication.processEvents()

    assert cancelled == []
    assert failed == []
    assert loaded.session.running is False
    assert loaded.session.result is res


def test_T2_E4_02_double_cancel_during_run_is_idempotent(qtbot, window, medium_files):
    load_inputs(qtbot, window, medium_files[0], medium_files[1])
    s = window.session
    assert hasattr(s, "runCancelling"), "M1 contract missing: Session.runCancelling"
    s.set_run(density=False, workers=1)

    progress_seen: list[int] = []
    s.runProgress.connect(lambda cur, _t, _m: progress_seen.append(cur))
    s.start_run()
    wait_until(qtbot, lambda: any(p >= 5 for p in progress_seen) or not s.running, timeout=30000)
    assert s.running

    s.cancel_run()
    s.cancel_run()
    QtWidgets.QApplication.processEvents()
    wait_until(qtbot, lambda: not s.running, timeout=10000)
    assert s.running is False


def test_T2_E4_03_cancel_mid_run_with_no_prior_result_preserves_none_and_supports_keep_or_discard(qtbot, window, medium_files, tmp_path):
    from engine.export import PartialResultError, export_results

    load_inputs(qtbot, window, medium_files[0], medium_files[1])
    s = window.session
    assert hasattr(s, "last_complete_result"), "M1 contract missing: Session.last_complete_result"
    assert hasattr(s, "keep_partial_result"), "M1 contract missing: Session.keep_partial_result"
    assert s.last_complete_result is None

    s.set_run(density=False, workers=1)
    progress_seen: list[int] = []
    s.runProgress.connect(lambda cur, _t, _m: progress_seen.append(cur))
    s.start_run()
    wait_until(qtbot, lambda: any(p >= 10 for p in progress_seen) or not s.running, timeout=30000)
    assert s.running
    s.cancel_run()
    wait_until(qtbot, lambda: not s.running, timeout=10000)

    assert s.last_complete_result is None
    s.keep_partial_result()
    assert s.result_state() == "partial_cancelled"
    proj = s.run_project
    proj.outputs.output_dir = str(tmp_path / "p_out")
    with pytest.raises(PartialResultError):
        export_results(s.result, proj, allow_partial=False)


def test_T2_E4_04_cancel_during_density_map_phase_exits_cleanly(qtbot, window, medium_files):
    load_inputs(qtbot, window, medium_files[0], medium_files[1])
    s = window.session
    s.set_run(frame_stop=120, density=True, density_spacing=0.25, density_padding=16.0, workers=1)

    saw_density: list[str] = []
    s.runProgress.connect(lambda _c, _t, msg: saw_density.append(msg) if "density" in msg.lower() else None)
    s.start_run()
    wait_until(qtbot, lambda: len(saw_density) > 0 or not s.running, timeout=35000)
    if s.running:
        s.cancel_run()
    wait_until(qtbot, lambda: not s.running, timeout=20000)
    assert s.running is False
    if s.result is not None:
        assert s.result.complete is False


def test_T2_E4_05_close_window_idle_and_while_running_shuts_down_threads(qtbot, window, medium_files, monkeypatch):
    # Case 1: close while idle
    win_idle = create_window(qtbot, Path(window.demo_dir))
    win_idle.close()
    QtWidgets.QApplication.processEvents()
    assert not win_idle.session.preview.thread.isRunning()
    assert not win_idle.session.preview.series_thread.isRunning()

    # Case 2: close while running (confirm Yes on modal dialog if triggered)
    load_inputs(qtbot, window, medium_files[0], medium_files[1])
    window.session.set_run(density=False, workers=1)
    progress_seen: list[int] = []
    window.session.runProgress.connect(lambda cur, _t, _m: progress_seen.append(cur))
    window.session.start_run()
    wait_until(qtbot, lambda: any(p >= 5 for p in progress_seen) or not window.session.running, timeout=30000)

    monkeypatch.setattr(
        QtWidgets.QMessageBox,
        "question",
        staticmethod(lambda *_a, **_k: QtWidgets.QMessageBox.StandardButton.Yes),
    )
    window.close()
    wait_until(qtbot, lambda: not window.session.running and not window.session.runner.running, timeout=15000)
    assert not window.session.preview.thread.isRunning()
    assert not window.session.preview.series_thread.isRunning()


# ==================================================================================================== E5 Boundary / Negative
def test_T2_E5_01_boundary_3000_frames_keeps_stride_1(qtbot, window, large_3000_files):
    load_inputs(qtbot, window, large_3000_files[0], large_3000_files[1])
    assert window.session.run.stride == 1
    assert window.session.effective_frames() == 3000


def test_T2_E5_02_boundary_3001_frames_keeps_stride_1_zero_silent_jump(qtbot, window, large_3001_files):
    load_inputs(qtbot, window, large_3001_files[0], large_3001_files[1])
    assert window.session.run.stride == 1, "M1 contract: 3001 frames must NOT silently jump to stride=2"
    assert window.run_card.f_stride.value() == 1
    assert window.session.effective_frames() == 3001


def test_T2_E5_03_explicit_stride_and_empty_frame_window_blocks_run(qtbot, window, large_3500_files):
    load_inputs(qtbot, window, large_3500_files[0], large_3500_files[1])
    window.session.set_run(stride=5)
    assert window.session.effective_frames() == 700
    assert window.session.can_run() is True

    window.session.set_run(frame_start=3500)
    assert window.session.effective_frames() == 0
    assert any(i.code == "run.window" and i.level == "error" for i in window.session.issues())
    assert window.session.can_run() is False


def test_T2_E5_04_solute_20000_vs_20001_subsampling_boundary(qtbot, window, solute_20000_files, solute_20001_files):
    payloads: list[dict] = []
    window.session.sceneReady.connect(payloads.append)
    load_inputs(qtbot, window, solute_20000_files[0], solute_20000_files[1])
    # Use cutoff=12.0 so 3D display radius (20.0 Å) covers all clustered waters -> no culling
    window.session.set_zone(anchor="resname LIG", cutoff=12.0)
    payloads.clear()
    window.session.ask_scene(0)
    wait_until(qtbot, lambda: any(p.get("ok") for p in payloads), timeout=20000)
    out_20k = [p for p in payloads if p.get("ok")][-1]
    assert "is_subsampled" in out_20k, "M1/M2 contract missing: ScenePayload.is_subsampled"
    assert out_20k["total_solute_atoms"] == 20000
    assert out_20k["shown_solute_atoms"] == 20000
    assert out_20k["shown_solvent_molecules"] == 30
    assert out_20k["is_subsampled"] is False

    payloads.clear()
    load_inputs(qtbot, window, solute_20001_files[0], solute_20001_files[1])
    wait_until(qtbot, lambda: any(p.get("ok") for p in payloads), timeout=20000)
    out_20k1 = [p for p in payloads if p.get("ok")][-1]
    assert out_20k1["total_solute_atoms"] == 20001
    assert out_20k1["shown_solute_atoms"] <= 20000
    assert out_20k1["is_subsampled"] is True


def test_T2_E5_05_short_stride_sensitivity_skips_too_few_samples_cleanly(qtbot, loaded):
    loaded.session.set_run(frame_stop=40, stride=2, stride_sensitivity=True, density=False)
    res = run_analysis(qtbot, loaded)
    sens = res.soz_results[next(iter(res.soz_results))].stride_sensitivity
    assert len(sens) == 1
    loaded.results.tabbar.setCurrentIndex(3)  # Sampling tab
    QtWidgets.QApplication.processEvents()
    assert loaded.results.stride.empty.isVisible() and "at least 2" in loaded.results.stride.empty.text().lower()


# ==================================================================================================== E6 Boundary / Negative
def test_T2_E6_01_editing_output_dir_only_does_not_mark_stale(qtbot, loaded, tmp_path):
    loaded.session.set_run(density=False)
    run_analysis(qtbot, loaded)
    assert loaded.session.is_stale() is False

    loaded.run_card.open_advanced(True)
    loaded.run_card.f_outdir.set_value(str(tmp_path / "another_dir"), emit=True)
    QtWidgets.QApplication.processEvents()
    assert loaded.session.is_stale() is False
    assert not loaded.runbar.stale.isVisible()


def test_T2_E6_02_editing_workers_only_preserves_consistency_between_session_and_ui(qtbot, loaded):
    loaded.session.set_run(density=False)
    run_analysis(qtbot, loaded)
    loaded.run_card.open_advanced(True)
    loaded.run_card.f_workers.set_value(2, emit=True)
    QtWidgets.QApplication.processEvents()
    assert loaded.runbar.stale.isVisible() == loaded.session.is_stale()


def test_T2_E6_03_editing_solvent_spec_marks_stale_and_updates_preview(qtbot, loaded):
    s = loaded.session
    assert hasattr(s, "result_state"), "M1 contract missing: Session.result_state"
    s.set_run(density=False)
    run_analysis(qtbot, loaded)

    s.set_solvent(include_ions=True)
    QtWidgets.QApplication.processEvents()
    assert s.is_stale() is True
    assert s.result_state() == "stale"
    assert loaded.results.banner.isVisible()
    assert "STALE" in loaded.results.banner.text().upper()
    assert loaded.results.t_mean.property("trust") != "ok"


def test_T2_E6_04_invalid_selection_post_run_marks_stale_blocks_run_without_crash(qtbot, loaded):
    loaded.session.set_run(density=False)
    run_analysis(qtbot, loaded)

    with qtbot.waitSignal(loaded.session.selectionInfo, timeout=10000):
        loaded.zone_card.selection.setText("resname NOPE")
        loaded.zone_card.selection.textEdited.emit("resname NOPE")
    QtWidgets.QApplication.processEvents()

    assert loaded.session.is_stale() is True
    assert loaded.session.can_run() is False
    assert loaded.results.banner.isVisible()


def test_T2_E6_05_switching_inputs_post_run_resets_result_and_clears_stale(qtbot, loaded, scripted_files):
    s = loaded.session
    assert hasattr(s, "last_complete_result"), "M1 contract missing: Session.last_complete_result"
    assert hasattr(s, "result_state"), "M1 contract missing: Session.result_state"
    s.set_run(density=False)
    run_analysis(qtbot, loaded)

    load_inputs(qtbot, loaded, scripted_files[0], scripted_files[1])
    assert s.result is None
    assert s.last_complete_result is None
    assert s.is_stale() is False
    assert s.result_state() in ("empty", "preview")
    assert "STALE" not in loaded.results.banner.text().upper()


# ==================================================================================================== E7 Boundary / Negative
def test_T2_E7_01_space_guarded_in_spinboxes_and_table_search(qtbot, loaded):
    loaded.session.set_run(density=False)
    run_analysis(qtbot, loaded)
    wait_until(qtbot, lambda: loaded.stage.play.isEnabled(), timeout=15000)

    loaded.run_card.open_advanced(True)
    loaded.results.tabbar.setCurrentIndex(5)
    QtWidgets.QApplication.processEvents()

    for widget in (loaded.run_card.f_stride.control, loaded.zone_card.cutoff, loaded.results.table.search):
        _focus_and_key(loaded, widget, QtCore.Qt.Key.Key_Space)
        assert loaded.stage.play.isChecked() is False, f"Space toggled Play inside {widget}"


def test_T2_E7_02_ctrl_4_and_ctrl_5_blocked_before_first_run(qtbot, loaded):
    assert hasattr(loaded.session, "step_blocked_reason"), "M1 contract missing: Session.step_blocked_reason"
    before_idx = loaded.right.stack.currentIndex()
    _focus_and_key(loaded, loaded, QtCore.Qt.Key.Key_5, QtCore.Qt.KeyboardModifier.ControlModifier)
    assert loaded.right.keys[loaded.right.stack.currentIndex()] != "export" or loaded.export.save_data.isEnabled() is False
    _focus_and_key(loaded, loaded, QtCore.Qt.Key.Key_4, QtCore.Qt.KeyboardModifier.ControlModifier)
    assert loaded.session.step_state()["inspect"] == "blocked"
    assert loaded.session.step_blocked_reason("export").strip()
    assert loaded.right.stack.currentIndex() == before_idx or loaded.right.keys[loaded.right.stack.currentIndex()] != "export"


def test_T2_E7_03_zone_slider_tracks_large_min_image_cutoff_maximum(qtbot, window, tmp_path):
    from tests.e2e.conftest import write_fast_tip3p_system

    gro, xtc = write_fast_tip3p_system(tmp_path / "bigbox", "bigbox", n_solute=4, n_waters=40, n_frames=5, box=40.0)
    load_inputs(qtbot, window, gro, xtc)
    assert window.zone_card.cutoff.maximum() >= 25.0
    assert window.zone_card.slider.maximum() >= 250, "M2 contract: ZoneCard.slider max must scale with cutoff max"
    window.zone_card.cutoff.setValue(25.0)
    QtWidgets.QApplication.processEvents()
    assert window.zone_card.slider.value() == 250


def test_T2_E7_04_table_chart_empty_visits_and_zero_match_filter(qtbot, loaded):
    loaded.session.set_zone(cutoff=0.1)
    loaded.session.set_run(density=False)
    run_analysis(qtbot, loaded)

    loaded.results.tabbar.setCurrentIndex(5)
    loaded.results.table_mode.set_value("visits")
    QtWidgets.QApplication.processEvents()
    assert loaded.results.table.model.rowCount() == 0

    loaded.results.table_mode.set_value("solvent")
    loaded.results.table.search.setText("ZZZ_NONE")
    QtWidgets.QApplication.processEvents()
    assert loaded.results.table.proxy.rowCount() == 0


def test_T2_E7_05_tampered_export_and_tampered_input_detected_gui_and_cli(qtbot, window, demo_files, tmp_path):
    gro = tmp_path / "d.gro"
    xtc = tmp_path / "d.xtc"
    shutil.copy2(demo_files[0], gro)
    shutil.copy2(demo_files[1], xtc)

    load_inputs(qtbot, window, str(gro), str(xtc))
    window.session.set_run(density=False)
    run_analysis(qtbot, window)

    out_dir = tmp_path / "exp"
    window.right.show_page("export")
    window.export.folder.setText(str(out_dir))
    with qtbot.waitSignal(window.session.taskDone, timeout=60000):
        QTest.mouseClick(window.export.save_data, QtCore.Qt.MouseButton.LeftButton)

    # Delete exported per_frame.csv -> both GUI and CLI detect
    pf = out_dir / "soz_Zone" / "per_frame.csv"
    pf_bytes = pf.read_bytes()
    pf.unlink()
    QTest.mouseClick(window.export.verify_btn, QtCore.Qt.MouseButton.LeftButton)
    QtWidgets.QApplication.processEvents()
    assert "✗" in window.export.exp_status.text()
    assert run_cli("verify", str(out_dir)).returncode == 1

    # Restore export, mutate input trajectory -> both CLI and GUI detect
    pf.write_bytes(pf_bytes)
    with open(xtc, "r+b") as fh:
        fh.seek(180)
        fh.write(b"\x01\x02\x03\x04")
    assert run_cli("verify", str(out_dir)).returncode == 1
    QTest.mouseClick(window.export.verify_btn, QtCore.Qt.MouseButton.LeftButton)
    QtWidgets.QApplication.processEvents()
    assert "✗" in window.export.exp_status.text(), "M2 contract: ExportPanel._verify must verify inputs too"


def test_T2_E7_06_extraction_impossible_rule_and_invalid_syntax(qtbot, loaded):
    loaded.session.set_run(density=False)
    run_analysis(qtbot, loaded)

    loaded.right.show_page("export")
    loaded.export.n.setMaximum(999999)
    loaded.export.n.setValue(99999)
    QtWidgets.QApplication.processEvents()
    assert loaded.export.extract_btn.isEnabled() is False
    assert "0" in loaded.export.preview.text()

    with pytest.raises(ValueError):
        loaded.session.preview_extraction("bad rule syntax")


# ==================================================================================================== E8 Boundary / Negative
def test_T2_E8_01_bench_invalid_dataset_exits_2(tmp_path):
    proc = run_bench("--dataset", "invalid_name", "--out", str(tmp_path / "x.json"))
    assert proc.returncode == 2
    assert "invalid choice" in (proc.stderr + proc.stdout).lower()


def test_T2_E8_02_bench_nonexistent_src_root_fails_fast(tmp_path):
    out_json = tmp_path / "bad_src.json"
    proc = run_bench("--dataset", "demo", "--src-root", str(tmp_path / "no_such_src"), "--out", str(out_json))
    assert proc.returncode != 0
    assert not out_json.exists()


def test_T2_E8_03_bench_creates_nested_out_parent_dirs(tmp_path, bench_cache_dir):
    nested = tmp_path / "a" / "b" / "c" / "out.json"
    proc = run_bench("--dataset", "demo", "--skip-run", "--cache-dir", str(bench_cache_dir), "--out", str(nested))
    assert proc.returncode == 0, proc.stderr + proc.stdout
    assert nested.is_file()
    assert json.loads(nested.read_text(encoding="utf-8"))["dataset"]["name"] == "demo"


def test_T2_E8_04_bench_missing_isovitexin_fails_without_traceback(tmp_path):
    proc = run_bench(
        "--dataset",
        "isovitexin",
        "--out",
        str(tmp_path / "missing_iso.json"),
        env_extra={"SOZLAB_ISOVITEXIN_DIR": str(tmp_path / "does_not_exist")},
    )
    assert proc.returncode != 0
    assert "traceback" not in proc.stderr.lower()


def test_T2_E8_05_bench_memory_uses_proc_self_status_not_ru_maxrss(tmp_path, bench_cache_dir):
    out_json = tmp_path / "mem.json"
    proc = run_bench("--dataset", "demo", "--cache-dir", str(bench_cache_dir), "--out", str(out_json))
    assert proc.returncode == 0, proc.stderr + proc.stdout
    m = json.loads(out_json.read_text(encoding="utf-8"))["metrics"]
    assert m["vm_rss_before_mb"] > 10.0
    assert 10.0 < m["vm_rss_after_run_mb"] <= m["vm_hwm_mb"] < 2000.0
