"""Tier 1 Opaque-Box E2E Tests: Feature Coverage (E1-E8, 43 tests)."""
from __future__ import annotations

import dataclasses
import json
import os
import re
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
    BENCH_SCRIPT,
    ISOVITEXIN_DIR,
    ROOT,
    create_window,
    load_inputs,
    run_analysis,
    run_bench,
    run_cli,
    wait_until,
    write_fast_tip3p_system,
)

pytestmark = [pytest.mark.e2e, pytest.mark.gui]


def _ensure_focused(win, widget=None) -> None:
    app = QtWidgets.QApplication.instance()
    win.show()
    win.activateWindow()
    if app is not None:
        app.setActiveWindow(win)
    if widget is not None:
        widget.setFocus()
    if app is not None:
        app.processEvents()


def _send_shortcut(win, key, modifiers=QtCore.Qt.KeyboardModifier.NoModifier, target=None) -> None:
    tgt = target or win
    _ensure_focused(win, tgt)
    QTest.keyClick(tgt, key, modifiers)
    app = QtWidgets.QApplication.instance()
    if app is not None:
        app.processEvents()


# ==================================================================================================== E1: End-to-End Workflow
def test_T1_E1_01_import_classifies_and_summarizes(qtbot, window, demo_files):
    gro, xtc = demo_files
    with qtbot.waitSignal(window.session.summaryReady, timeout=30000):
        assert window.session.open_paths([xtc, gro])
    wait_until(qtbot, lambda: window.session.selection_ok is not None, timeout=15000)

    assert window.import_card.stack.currentIndex() == 1
    line1 = window.import_card.line1.text()
    assert "atoms" in line1 and "70 frames" in line1
    assert window.session.zone.anchor == "resname LIG"
    assert window.session.step_state()["import"] == "done"


def test_T1_E1_02_define_live_preview_and_3d_stage(qtbot, loaded):
    wait_until(qtbot, lambda: loaded.stage.scene.stats().get("n_solvent", 0) > 0, timeout=15000)
    assert loaded.stage.stack.currentIndex() == 1
    assert loaded.stage.scene.stats()["n_solvent"] > 0

    with qtbot.waitSignal(loaded.session.seriesReady, timeout=20000):
        loaded.zone_card.cutoff.setValue(2.5)
    mean_small = float(np.mean(loaded.results.timeline._n))

    with qtbot.waitSignal(loaded.session.seriesReady, timeout=20000):
        loaded.zone_card.cutoff.setValue(5.0)
    mean_big = float(np.mean(loaded.results.timeline._n))

    assert mean_big > mean_small > 0.0
    assert loaded.session.step_state()["define"] == "done"


def test_T1_E1_03_run_populates_tiles_units_uncertainty_and_provenance(qtbot, loaded):
    loaded.session.set_run(density=False)
    with qtbot.waitSignal(loaded.session.resultReady, timeout=120000):
        QTest.mouseClick(loaded.runbar.run_btn, QtCore.Qt.MouseButton.LeftButton)

    res = loaded.session.result
    assert res is not None and res.complete is True
    for tile in (loaded.results.t_mean, loaded.results.t_occ, loaded.results.t_tau, loaded.results.t_rate):
        assert tile.value_label.text() not in ("–", "n/a", "")
        assert np.isfinite(float(tile.value_label.text()))
        assert "SE" in tile.sub.toolTip()
    assert loaded.results.t_mean.unit_label.text() == "molecules"
    assert loaded.results.t_occ.unit_label.text() == "% of frames"
    assert loaded.results.t_tau.unit_label.text() == "ps"
    assert loaded.results.t_rate.unit_label.text() == "per ps"
    assert loaded.prov_chip.isVisible()
    assert "run" in loaded.prov_chip.text() and "config" in loaded.prov_chip.text()


def test_T1_E1_04_inspect_all_six_tabs_and_table_modes(qtbot, loaded):
    loaded.session.set_run(density=True)
    res = run_analysis(qtbot, loaded)
    assert res.complete is True
    assert loaded.results.tabbar.count() == 6

    for idx in range(6):
        loaded.results.tabbar.setCurrentIndex(idx)
        QtWidgets.QApplication.processEvents()
        assert loaded.results.stack.currentIndex() == idx

    # Verify Density tab populated
    assert not loaded.results.density.empty.isVisible()

    # Verify all 3 table modes populate non-empty rows
    loaded.results.tabbar.setCurrentIndex(5)
    QtWidgets.QApplication.processEvents()
    for mode in ("solvent", "visits", "frames"):
        loaded.results.table_mode.set_value(mode)
        QtWidgets.QApplication.processEvents()
        assert loaded.results.table.model.rowCount() > 0, f"Empty table in mode={mode}"


def test_T1_E1_05_export_report_and_verify_from_gui(qtbot, loaded, tmp_path):
    from engine.export import verify_export

    loaded.session.set_run(density=False)
    run_analysis(qtbot, loaded)
    out_dir = tmp_path / "gui_export"
    loaded.right.show_page("export")
    loaded.export.folder.setText(str(out_dir))

    with qtbot.waitSignal(loaded.session.taskDone, timeout=60000):
        QTest.mouseClick(loaded.export.save_report, QtCore.Qt.MouseButton.LeftButton)

    assert (out_dir / "manifest.json").is_file()
    status = json.loads((out_dir / "run_status.json").read_text(encoding="utf-8"))
    assert status["status"] == "complete"
    for fname in ("metadata.json", "provenance.json", "DATA_DICTIONARY.md"):
        assert (out_dir / fname).is_file()
    soz_dir = out_dir / "soz_Zone"
    for fname in ("per_frame.csv", "per_solvent.csv", "visits.csv", "survival.csv", "summary.json"):
        assert (soz_dir / fname).is_file()
    assert (out_dir / "report" / "report.md").is_file()
    assert (out_dir / "report" / "report.html").is_file()
    assert verify_export(str(out_dir)) == []

    QTest.mouseClick(loaded.export.verify_btn, QtCore.Qt.MouseButton.LeftButton)
    QtWidgets.QApplication.processEvents()
    assert "✓" in loaded.export.exp_status.text()
    assert loaded.session.exported is True


def test_T1_E1_06_extract_frames_gui_and_reopen_in_mda(qtbot, loaded, tmp_path):
    loaded.session.set_run(density=False)
    res = run_analysis(qtbot, loaded)
    z = next(iter(res.soz_results.values()))
    n_expected = int((z.per_frame["n_solvent"] >= 1).sum())
    assert n_expected > 0

    out_root = tmp_path / "ext_root"
    loaded.right.show_page("export")
    loaded.export.folder.setText(str(out_root))
    loaded.export.n.setValue(1)
    QtWidgets.QApplication.processEvents()
    assert f"{n_expected}" in loaded.export.preview.text()

    with qtbot.waitSignal(loaded.session.taskDone, timeout=60000) as blocker:
        QTest.mouseClick(loaded.export.extract_btn, QtCore.Qt.MouseButton.LeftButton)
    assert blocker.args[0] == "extract"

    ext_dir = out_root / "extracted"
    xtcs = list(ext_dir.glob("*.xtc"))
    assert len(xtcs) == 1
    assert list(ext_dir.glob("*_ref.pdb"))
    assert list(ext_dir.glob("*_frames.csv"))
    assert list(ext_dir.glob("*_params.json"))

    u = mda.Universe(loaded.session.topology, str(xtcs[0]))
    assert len(u.trajectory) == n_expected


# ==================================================================================================== E2: GUI vs CLI Parity & Scientific Contracts
def test_T1_E2_01_gui_cli_bitwise_parity_and_config_sha256(qtbot, loaded, tmp_path):
    from engine.analysis import write_project_json

    s = loaded.session
    s.set_zone(cutoff=3.8)
    s.set_run(stride=1, density=False)
    run_analysis(qtbot, loaded)

    gui_out = tmp_path / "gui_out"
    with qtbot.waitSignal(s.taskDone, timeout=60000):
        s.export_data(str(gui_out))

    proj_path = tmp_path / "project.json"
    write_project_json(s.run_project, str(proj_path))
    cli_out = tmp_path / "cli_out"
    proc = run_cli("run", "--project", str(proj_path), "--output", str(cli_out))
    assert proc.returncode == 0, proc.stderr

    soz_name = next(iter(s.result.soz_results))
    df_gui = pd.read_csv(gui_out / f"soz_{soz_name}" / "per_frame.csv")
    df_cli = pd.read_csv(cli_out / f"soz_{soz_name}" / "per_frame.csv")
    pd.testing.assert_frame_equal(
        df_gui[["frame", "time", "n_solvent", "entries", "exits"]],
        df_cli[["frame", "time", "n_solvent", "entries", "exits"]],
    )
    assert (df_gui["solvent_ids"].fillna("") == df_cli["solvent_ids"].fillna("")).all()

    sg = json.loads((gui_out / f"soz_{soz_name}" / "summary.json").read_text(encoding="utf-8"))
    sc = json.loads((cli_out / f"soz_{soz_name}" / "summary.json").read_text(encoding="utf-8"))
    for key in ("mean_n_solvent", "occupancy_fraction", "entry_rate_per_time", "n_entry_events", "n_exit_events"):
        assert sg[key] == pytest.approx(sc[key], rel=1e-12), key
    for key in ("tau_survival_integral", "n_visits", "km_restricted_mean"):
        assert sg["residence"]["continuous"][key] == pytest.approx(sc["residence"]["continuous"][key], rel=1e-12), key

    pg = json.loads((gui_out / "provenance.json").read_text(encoding="utf-8"))
    pc = json.loads((cli_out / "provenance.json").read_text(encoding="utf-8"))
    assert pg["config_sha256"] == pc["config_sha256"]
    assert pg["inputs"]["trajectory"]["sha256"] == pc["inputs"]["trajectory"]["sha256"]


def test_T1_E2_02_scripted_known_answer_gui_and_cli(qtbot, window, scripted_files, tmp_path):
    from engine.analysis import write_project_json

    gro, xtc, presence = scripted_files
    load_inputs(qtbot, window, gro, xtc)
    window.session.set_zone(cutoff=4.0)
    window.session.set_run(stride=1, density=False)
    res = run_analysis(qtbot, window)

    gui_out = tmp_path / "gui"
    with qtbot.waitSignal(window.session.taskDone, timeout=60000):
        window.session.export_data(str(gui_out))

    proj_path = tmp_path / "scripted.json"
    write_project_json(window.session.run_project, str(proj_path))
    cli_out = tmp_path / "cli"
    proc = run_cli("run", "--project", str(proj_path), "--output", str(cli_out))
    assert proc.returncode == 0, proc.stderr

    soz_name = next(iter(res.soz_results))
    df_gui = pd.read_csv(gui_out / f"soz_{soz_name}" / "per_frame.csv")
    df_cli = pd.read_csv(cli_out / f"soz_{soz_name}" / "per_frame.csv")
    expected_n = presence.sum(axis=1)
    np.testing.assert_array_equal(df_gui["n_solvent"].to_numpy(int), expected_n)
    np.testing.assert_array_equal(df_cli["n_solvent"].to_numpy(int), expected_n)

    visits_gui = pd.read_csv(gui_out / f"soz_{soz_name}" / "visits.csv")
    visits_cli = pd.read_csv(cli_out / f"soz_{soz_name}" / "visits.csv")
    pd.testing.assert_frame_equal(visits_gui, visits_cli)

    expected_mean = float(expected_n.mean())
    assert float(window.results.t_mean.value_label.text()) == pytest.approx(expected_mean, rel=1e-3)
    expected_occ_pct = 100.0 * float((expected_n > 0).mean())
    assert float(window.results.t_occ.value_label.text()) == pytest.approx(expected_occ_pct, rel=1e-3)


def test_T1_E2_03_brownian_uncertainty_and_stride_sensitivity_parity(qtbot, window, brownian_files, tmp_path):
    from engine.analysis import write_project_json

    gro, xtc = brownian_files
    load_inputs(qtbot, window, gro, xtc)
    window.session.set_zone(cutoff=4.0)
    window.session.set_run(stride=1, blocks=5, stride_sensitivity=True, density=False)
    res = run_analysis(qtbot, window)

    gui_out = tmp_path / "gui"
    with qtbot.waitSignal(window.session.taskDone, timeout=60000):
        window.session.export_data(str(gui_out))

    proj_path = tmp_path / "brownian.json"
    write_project_json(window.session.run_project, str(proj_path))
    cli_out = tmp_path / "cli"
    proc = run_cli("run", "--project", str(proj_path), "--output", str(cli_out))
    assert proc.returncode == 0, proc.stderr

    soz_name = next(iter(res.soz_results))
    sg = json.loads((gui_out / f"soz_{soz_name}" / "summary.json").read_text(encoding="utf-8"))
    sc = json.loads((cli_out / f"soz_{soz_name}" / "summary.json").read_text(encoding="utf-8"))

    for key in ("mean_n_solvent", "occupancy_fraction", "tau_survival_integral", "entry_rate_per_time"):
        assert np.isfinite(sg["uncertainty"][key]["se"])
        assert sg["uncertainty"][key]["se"] == pytest.approx(sc["uncertainty"][key]["se"], rel=1e-12)

    assert len(sg["stride_sensitivity"]) == 3
    assert [r["stride_multiplier"] for r in sg["stride_sensitivity"]] == [1, 2, 4]
    assert len(sc["stride_sensitivity"]) == 3
    for ra, rb in zip(sg["stride_sensitivity"], sc["stride_sensitivity"]):
        assert ra.keys() == rb.keys()
        for k, va in ra.items():
            vb = rb[k]
            if isinstance(va, float) or isinstance(vb, float):
                assert va == pytest.approx(vb, rel=1e-12), k
            else:
                assert va == vb, k
    assert "coarser" in window.results.samp_text.text()


def test_T1_E2_04_density_map_parity_and_units(qtbot, loaded, tmp_path):
    from engine.analysis import write_project_json

    s = loaded.session
    s.set_run(stride=1, density=True, density_spacing=1.5, density_padding=8.0)
    run_analysis(qtbot, loaded)

    gui_out = tmp_path / "gui"
    with qtbot.waitSignal(s.taskDone, timeout=60000):
        s.export_data(str(gui_out))

    proj_path = tmp_path / "density.json"
    write_project_json(s.run_project, str(proj_path))
    cli_out = tmp_path / "cli"
    proc = run_cli("run", "--project", str(proj_path), "--output", str(cli_out), "--no-cache")
    assert proc.returncode == 0, proc.stderr

    dm_gui = json.loads((gui_out / "density_map_solvent_density" / "metadata.json").read_text(encoding="utf-8"))
    dm_cli = json.loads((cli_out / "density_map_solvent_density" / "metadata.json").read_text(encoding="utf-8"))
    assert dm_gui["density_unit"] == "Angstrom^-3"
    assert dm_gui["arrays_sha256"] == dm_cli["arrays_sha256"]

    g_npz = np.load(gui_out / "density_map_solvent_density" / "grid.npz")
    c_npz = np.load(cli_out / "density_map_solvent_density" / "grid.npz")
    for arr_key in ("grid", "se", "g", "reliable"):
        np.testing.assert_allclose(g_npz[arr_key], c_npz[arr_key], rtol=1e-12, atol=1e-12, equal_nan=True)

    loaded.results.tabbar.setCurrentIndex(4)
    QtWidgets.QApplication.processEvents()
    mode_texts = [b.text() for b in loaded.results.density.mode.findChildren(QtWidgets.QPushButton)]
    assert any("Å⁻³" in t for t in mode_texts) and any("kT" in t for t in mode_texts)


def test_T1_E2_05_cli_validate_and_verify_demo_project(demo_files, tmp_path):
    gro, xtc = demo_files
    tpl = json.loads((ROOT / "examples" / "demo_project.json").read_text(encoding="utf-8"))
    tpl["inputs"]["topology"] = gro
    tpl["inputs"]["trajectory"] = xtc
    out_dir = tmp_path / "cli_demo_results"
    tpl["outputs"]["output_dir"] = str(out_dir)

    proj_path = tmp_path / "demo_proj.json"
    proj_path.write_text(json.dumps(tpl, indent=2), encoding="utf-8")

    val_proc = run_cli("validate", "--project", str(proj_path), "--max-frames", "30")
    assert val_proc.returncode == 0, val_proc.stdout + val_proc.stderr

    run_proc = run_cli("run", "--project", str(proj_path), "--output", str(out_dir))
    assert run_proc.returncode == 0, run_proc.stderr

    ver_proc = run_cli("verify", str(out_dir))
    assert ver_proc.returncode == 0, ver_proc.stdout + ver_proc.stderr
    assert "Export files: intact" in ver_proc.stdout
    assert "Input files: identical to those analysed" in ver_proc.stdout


# ==================================================================================================== E3: Project Save & Reopen
def test_T1_E3_01_zone_spec_round_trip_fresh_window(qtbot, loaded, tmp_path):
    loaded.session.set_zone(
        anchor="resname LIG",
        cutoff=4.2,
        shells=[4.5, 6.0],
        anchor_b="name C1",
        cutoff_b=5.0,
        combine="OR",
        updating=True,
    )
    proj_path = tmp_path / "zone_rt.json"
    loaded.session.save_project(str(proj_path))

    win2 = create_window(qtbot, tmp_path / "demo_cache_2")
    with qtbot.waitSignal(win2.session.summaryReady, timeout=30000):
        win2.session.load_project(str(proj_path))
    wait_until(qtbot, lambda: win2.session.selection_ok is not None, timeout=15000)

    z = win2.session.zone
    assert z.anchor == "resname LIG"
    assert z.cutoff == pytest.approx(4.2)
    assert z.shells == [4.5, 6.0]
    assert z.anchor_b == "name C1"
    assert z.cutoff_b == pytest.approx(5.0)
    assert z.combine == "OR"
    assert z.updating is True

    zc = win2.zone_card
    assert zc.selection.text() == "resname LIG"
    assert zc.cutoff.value() == pytest.approx(4.2)
    assert zc.slider.value() == 42
    assert zc.f_shells.value() == "4.5, 6"
    assert zc.f_b.value() == "name C1"
    assert zc.f_bcut.value() == pytest.approx(5.0)
    assert zc.f_comb.value() == "OR"
    assert zc.f_dynamic.value() is True


def test_T1_E3_02_run_spec_12_fields_hydrated_and_preserved_on_edit(qtbot, loaded, tmp_path):
    out_dir = str(tmp_path / "custom_out")
    loaded.session.set_run(
        frame_start=5,
        frame_stop=55,
        stride=2,
        gap_time=1.5,
        blocks=7,
        stride_sensitivity=False,
        workers=2,
        dt_override=0.75,
        density=True,
        density_spacing=1.25,
        density_padding=10.0,
        output_dir=out_dir,
    )
    proj_path = tmp_path / "run_12_rt.json"
    loaded.session.save_project(str(proj_path))

    win2 = create_window(qtbot, tmp_path / "demo_cache_2")
    with qtbot.waitSignal(win2.session.summaryReady, timeout=30000):
        win2.session.load_project(str(proj_path))
    wait_until(qtbot, lambda: win2.session.selection_ok is not None, timeout=15000)

    rc = win2.run_card
    assert rc.f_start.value() == 5
    assert rc.f_stop.value() == 55
    assert rc.f_stride.value() == 2
    assert rc.f_gap.value() == pytest.approx(1.5)
    assert rc.f_blocks.value() == 7
    assert rc.f_sens.value() is False
    assert rc.f_workers.value() == 2
    assert rc.f_dt.value() == pytest.approx(0.75)
    assert rc.f_density.value() is True
    assert rc.f_spacing.value() == pytest.approx(1.25)
    assert rc.f_padding.value() == pytest.approx(10.0)
    assert rc.f_outdir.value() == out_dir

    # Editing one field must preserve the other 11 restored fields
    rc.f_stride.set_value(3, emit=True)
    r = win2.session.run
    assert r.stride == 3
    assert r.frame_start == 5
    assert r.frame_stop == 55
    assert r.gap_time == pytest.approx(1.5)
    assert r.blocks == 7
    assert r.stride_sensitivity is False
    assert r.workers == 2
    assert r.dt_override == pytest.approx(0.75)
    assert r.density is True
    assert r.density_spacing == pytest.approx(1.25)
    assert r.density_padding == pytest.approx(10.0)
    assert r.output_dir == out_dir


def test_T1_E3_03_solvent_spec_restored_with_auto_false(qtbot, loaded, tmp_path):
    loaded.session.set_solvent(
        resnames=["SOL"],
        probe_selection="name OW",
        probe_position="cog",
        include_ions=True,
    )
    proj_path = tmp_path / "solvent_rt.json"
    loaded.session.save_project(str(proj_path))

    win2 = create_window(qtbot, tmp_path / "demo_cache_2")
    with qtbot.waitSignal(win2.session.summaryReady, timeout=30000):
        win2.session.load_project(str(proj_path))
    wait_until(qtbot, lambda: win2.session.selection_ok is not None, timeout=15000)

    sv = win2.session.solvent
    assert sv.auto is False, "M1 contract: load_project must set solvent.auto=False"
    assert sv.resnames == ["SOL"]
    assert sv.probe_selection == "name OW"
    assert sv.probe_position == "cog"
    assert sv.include_ions is True
    assert win2.zone_card.f_probe.value() == "cog"
    assert win2.zone_card.f_ions.value() is True


def test_T1_E3_04_plain_cli_project_loads_and_matches_cli(qtbot, window, demo_files, tmp_path):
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

    gro, xtc = demo_files
    proj = ProjectConfig(
        inputs=InputConfig(topology=gro, trajectory=xtc),
        solvent=SolventConfig(water_resnames=["SOL"], probe=ProbeConfig(selection="name OW", position="atom")),
        selections={"solute": SelectionSpec(label="solute", selection="resname LIG")},
        sozs=[
            SOZDefinition(
                name="shell",
                description="First shell",
                root=SOZNode(type="distance", params={"selection_label": "solute", "cutoff": 4.7, "unit": "A"}),
            )
        ],
        analysis=AnalysisOptions(stride=3, uncertainty_blocks=4),
        outputs=OutputConfig(output_dir=str(tmp_path / "cli_out")),
        extraction=ExtractionConfig(),
    )
    cli_proj_path = tmp_path / "cli_only.json"
    write_project_json(proj, str(cli_proj_path))

    with qtbot.waitSignal(window.session.summaryReady, timeout=30000):
        window.session.load_project(str(cli_proj_path))
    wait_until(qtbot, lambda: window.session.selection_ok is not None, timeout=15000)

    assert window.session.zone.cutoff == pytest.approx(4.7)
    assert window.session.run.stride == 3
    assert window.session.solvent.auto is False
    assert window.session.solvent.resnames == ["SOL"]

    window.session.set_run(density=False)
    run_analysis(qtbot, window)
    gui_out = tmp_path / "gui_out"
    with qtbot.waitSignal(window.session.taskDone, timeout=60000):
        window.session.export_data(str(gui_out))

    cli_out = tmp_path / "cli_run"
    proc = run_cli("run", "--project", str(cli_proj_path), "--output", str(cli_out))
    assert proc.returncode == 0, proc.stderr

    soz_name = next(iter(window.session.result.soz_results))
    df_gui = pd.read_csv(gui_out / f"soz_{soz_name}" / "per_frame.csv")
    df_cli = pd.read_csv(cli_out / "soz_shell" / "per_frame.csv")
    pd.testing.assert_frame_equal(df_gui[["frame", "n_solvent"]], df_cli[["frame", "n_solvent"]])


def test_T1_E3_05_open_inputs_clears_prior_project_snapshots(qtbot, window, demo_files, scripted_files):
    load_inputs(qtbot, window, demo_files[0], demo_files[1])
    window.session.set_run(density=False)
    run_analysis(qtbot, window)
    window.zone_card.cutoff.setValue(4.4)
    run_analysis(qtbot, window)
    assert len(window.session.snapshots) == 2

    # Switch to Project B
    load_inputs(qtbot, window, scripted_files[0], scripted_files[1])
    assert window.session.snapshots == [], "M1 contract: open_inputs must clear prior snapshots"
    assert window.session.result is None
    assert window.session.exported is False


# ==================================================================================================== E4: Cancellation & Recovery
def test_T1_E4_01_cancel_before_frame_1_cleans_state_and_unlocks_runcard(qtbot, loaded):
    s = loaded.session
    assert hasattr(s, "runCancelling"), "M1 contract missing: Session.runCancelling"

    cancelling_hits: list[bool] = []
    cancelled_hits: list[bool] = []
    s.runCancelling.connect(lambda: cancelling_hits.append(True))
    s.runCancelled.connect(lambda: cancelled_hits.append(True))

    s.set_run(density=False)
    s.start_run()
    s.cancel_run()
    wait_until(qtbot, lambda: not s.running, timeout=30000)

    assert len(cancelling_hits) >= 1
    assert len(cancelled_hits) == 1
    assert s.result is None
    assert "cancel" in loaded.runbar.status.text().lower()
    assert loaded.run_card.f_stride.isEnabled(), "M2 contract: RunCard must unlock after runCancelled"
    assert loaded.run_card.f_start.isEnabled()


def test_T1_E4_02_mid_run_cancel_responsive_feedback_and_cleanup(qtbot, window, medium_files):
    load_inputs(qtbot, window, medium_files[0], medium_files[1])
    s = window.session
    assert hasattr(s, "runCancelling"), "M1 contract missing: Session.runCancelling"
    s.set_run(density=False, workers=1)

    cancelling_hits: list[float] = []
    progress_seen: list[int] = []
    s.runCancelling.connect(lambda: cancelling_hits.append(time.perf_counter()))
    s.runProgress.connect(lambda cur, _tot, _msg: progress_seen.append(cur))

    s.start_run()
    wait_until(qtbot, lambda: any(p >= 10 for p in progress_seen) or not s.running, timeout=30000)
    assert s.running, "Medium trajectory finished before mid-run cancel could trigger"

    t0 = time.perf_counter()
    QTest.mouseClick(window.runbar.cancel_btn, QtCore.Qt.MouseButton.LeftButton)
    QtWidgets.QApplication.processEvents()
    assert len(cancelling_hits) >= 1
    assert "cancell" in (window.runbar.cancel_btn.text() + " " + window.runbar.status.text()).lower()

    wait_until(qtbot, lambda: not s.running, timeout=10000)
    elapsed = time.perf_counter() - t0
    assert elapsed < 5.0
    assert window.run_card.f_stride.isEnabled()


def test_T1_E4_03_mid_run_cancel_preserves_last_complete_result_and_snapshots(qtbot, window, medium_files):
    load_inputs(qtbot, window, medium_files[0], medium_files[1])
    s = window.session
    assert hasattr(s, "last_complete_result"), "M1 contract missing: Session.last_complete_result"

    s.set_run(density=False, frame_stop=60)
    r1 = run_analysis(qtbot, window)
    assert r1.complete is True
    assert s.last_complete_result is r1
    assert len(s.snapshots) == 1
    snap1 = s.snapshots[0]

    # Run #2 over full trajectory and cancel mid-run
    s.set_zone(cutoff=4.8)
    s.set_run(frame_stop=None, workers=1)
    progress_seen: list[int] = []
    s.runProgress.connect(lambda cur, _tot, _msg: progress_seen.append(cur))
    s.start_run()
    wait_until(qtbot, lambda: any(p >= 10 for p in progress_seen) or not s.running, timeout=30000)
    assert s.running
    s.cancel_run()
    wait_until(qtbot, lambda: not s.running, timeout=10000)

    assert s.last_complete_result is r1
    assert len(s.snapshots) == 1 and s.snapshots[0] is snap1


def test_T1_E4_04_restore_last_complete_after_mid_run_cancel(qtbot, window, medium_files):
    load_inputs(qtbot, window, medium_files[0], medium_files[1])
    s = window.session
    assert hasattr(s, "restore_last_complete"), "M1 contract missing: Session.restore_last_complete"

    s.set_run(density=False, frame_stop=60)
    r1 = run_analysis(qtbot, window)

    s.set_zone(cutoff=4.8)
    s.set_run(frame_stop=None, workers=1)
    progress_seen: list[int] = []
    s.runProgress.connect(lambda cur, _tot, _msg: progress_seen.append(cur))
    s.start_run()
    wait_until(qtbot, lambda: any(p >= 10 for p in progress_seen) or not s.running, timeout=30000)
    assert s.running
    s.cancel_run()
    wait_until(qtbot, lambda: not s.running, timeout=10000)

    s.restore_last_complete()
    assert s.result is r1
    assert s.result_state() in ("complete", "stale")


def test_T1_E4_05_keep_partial_result_labels_partial_state(qtbot, window, medium_files):
    load_inputs(qtbot, window, medium_files[0], medium_files[1])
    s = window.session
    assert hasattr(s, "keep_partial_result"), "M1 contract missing: Session.keep_partial_result"
    assert hasattr(s, "result_state"), "M1 contract missing: Session.result_state"

    s.set_run(density=False, workers=1)
    progress_seen: list[int] = []
    s.runProgress.connect(lambda cur, _tot, _msg: progress_seen.append(cur))
    s.start_run()
    wait_until(qtbot, lambda: any(p >= 10 for p in progress_seen) or not s.running, timeout=30000)
    assert s.running
    s.cancel_run()
    wait_until(qtbot, lambda: not s.running, timeout=10000)

    s.keep_partial_result()
    assert s.result_state() == "partial_cancelled"
    assert window.results.banner.isVisible()
    assert "PARTIAL" in window.results.banner.text().upper()
    assert s.step_state()["run"] == "partial"
    assert s.snapshots == []


def test_T1_E4_06_partial_export_requires_allow_partial_and_isolates_subdir(qtbot, loaded, tmp_path):
    from engine.export import PartialResultError, export_results

    loaded.session.set_run(density=False)
    r = run_analysis(qtbot, loaded)
    partial_res = dataclasses.replace(r, complete=False)
    out_dir = tmp_path / "partial_exp"
    proj = loaded.session.run_project
    proj.outputs.output_dir = str(out_dir)

    with pytest.raises(PartialResultError):
        export_results(partial_res, proj, allow_partial=False)
    assert not (out_dir / "manifest.json").exists()

    paths = export_results(partial_res, proj, allow_partial=True)
    assert Path(paths["output_dir"]) == out_dir / "partial"
    assert not (out_dir / "manifest.json").exists()
    status = json.loads((out_dir / "partial" / "run_status.json").read_text(encoding="utf-8"))
    assert status["status"] == "partial"


# ==================================================================================================== E5: Zero Silent Downsampling & 3D Subsampling Badges
def test_T1_E5_01_zero_silent_downsampling_above_3000_frames(qtbot, window, large_3500_files):
    load_inputs(qtbot, window, large_3500_files[0], large_3500_files[1])
    assert window.session.run.stride == 1, "M1 contract: never silently set stride > 1 on >3000 frames"
    assert window.run_card.f_stride.value() == 1
    assert window.session.effective_frames() == 3500


def test_T1_E5_02_large_6000_frames_keeps_stride_1_with_non_mutating_advice(qtbot, window, large_6000_files):
    load_inputs(qtbot, window, large_6000_files[0], large_6000_files[1])
    assert window.session.run.stride == 1
    assert window.run_card.f_stride.value() == 1
    assert window.session.effective_frames() == 6000
    # Any advisory issue must be non-mutating
    for issue in window.session.issues():
        assert issue.level != "error"


def test_T1_E5_03_large_solute_22000_atoms_reports_subsampling_badge(qtbot, window, solute_22000_files):
    payloads: list[dict] = []
    window.session.sceneReady.connect(payloads.append)
    load_inputs(qtbot, window, solute_22000_files[0], solute_22000_files[1])
    wait_until(qtbot, lambda: any(p.get("ok") for p in payloads), timeout=20000)

    out = [p for p in payloads if p.get("ok")][-1]
    assert "is_subsampled" in out, "M1/M2 contract missing: ScenePayload.is_subsampled"
    assert out["is_subsampled"] is True
    assert out["total_solute_atoms"] == 22000
    assert out["shown_solute_atoms"] <= 20000
    hud_and_readout = (window.stage.readout.text() + " " + " ".join(getattr(window.stage.scene, "_hud", []) or [])).lower()
    assert "showing" in hud_and_readout or "subsampl" in hud_and_readout


def test_T1_E5_04_dense_solvent_4500_waters_subsampling_badge(qtbot, window, dense_solvent_4500_files):
    payloads: list[dict] = []
    window.session.sceneReady.connect(payloads.append)
    load_inputs(qtbot, window, dense_solvent_4500_files[0], dense_solvent_4500_files[1])
    # Clear anchor so no-anchor 4000-solvent display cap applies
    window.session.set_zone(anchor="")
    payloads.clear()
    window.session.ask_scene(0)
    wait_until(qtbot, lambda: any(p.get("ok") for p in payloads), timeout=20000)

    out = [p for p in payloads if p.get("ok")][-1]
    assert "is_subsampled" in out, "M1/M2 contract missing: ScenePayload.is_subsampled"
    assert out["total_solvent_molecules"] == 4500
    assert out["shown_solvent_molecules"] <= 4000
    assert out["is_subsampled"] is True
    hud_and_readout = (window.stage.readout.text() + " " + " ".join(getattr(window.stage.scene, "_hud", []) or [])).lower()
    assert "showing" in hud_and_readout


def test_T1_E5_05_demo_system_has_no_false_subsampling_badge(qtbot, window, demo_files, tmp_path):
    payloads: list[dict] = []
    window.session.sceneReady.connect(payloads.append)
    load_inputs(qtbot, window, demo_files[0], demo_files[1])
    wait_until(qtbot, lambda: any(p.get("ok") for p in payloads), timeout=20000)

    out_demo = [p for p in payloads if p.get("ok")][-1]
    assert "is_subsampled" in out_demo, "M1/M2 contract missing: ScenePayload.is_subsampled"
    assert out_demo["shown_solute_atoms"] == out_demo["total_solute_atoms"]
    assert out_demo["shown_solvent_molecules"] <= 4000
    assert out_demo["is_subsampled"] is (
        out_demo["shown_solute_atoms"] < out_demo["total_solute_atoms"]
        or out_demo["shown_solvent_molecules"] < out_demo["total_solvent_molecules"]
    )

    # Compact system where all waters sit inside the 3D display radius (no cap and no culling) -> is_subsampled is False
    gro_sm, xtc_sm = write_fast_tip3p_system(
        tmp_path / "compact",
        "compact",
        n_solute=4,
        n_waters=25,
        n_frames=3,
        box=32.0,
        dt=0.5,
        seed=99,
        cluster_waters_near_center=True,
    )
    payloads.clear()
    load_inputs(qtbot, window, gro_sm, xtc_sm)
    window.session.set_zone(cutoff=12.0)
    payloads.clear()
    window.session.ask_scene(0)
    wait_until(qtbot, lambda: any(p.get("ok") for p in payloads), timeout=20000)
    out_sm = [p for p in payloads if p.get("ok")][-1]
    assert out_sm["shown_solute_atoms"] == out_sm["total_solute_atoms"] == 4
    assert out_sm["shown_solvent_molecules"] == out_sm["total_solvent_molecules"] == 25
    assert out_sm["is_subsampled"] is False
    hud_and_readout = (window.stage.readout.text() + " " + " ".join(getattr(window.stage.scene, "_hud", []) or [])).lower()
    assert "showing" not in hud_and_readout and "subsampl" not in hud_and_readout


# ==================================================================================================== E6: Staleness Honesty & Live Preview
def test_T1_E6_01_cutoff_change_marks_stale_banner_and_step(qtbot, loaded):
    s = loaded.session
    assert hasattr(s, "result_state"), "M1 contract missing: Session.result_state"
    s.set_run(density=False)
    run_analysis(qtbot, loaded)
    assert s.result_state() == "complete"

    loaded.zone_card.cutoff.setValue(5.5)
    QtWidgets.QApplication.processEvents()
    assert s.is_stale() is True
    assert s.result_state() == "stale"
    assert s.step_state()["run"] == "stale"
    assert loaded.runbar.stale.isVisible()
    assert loaded.results.banner.isVisible()
    assert "STALE" in loaded.results.banner.text().upper()


def test_T1_E6_02_stale_tiles_never_show_green_ok_badge(qtbot, loaded):
    loaded.session.set_run(density=False)
    run_analysis(qtbot, loaded)
    loaded.zone_card.cutoff.setValue(5.5)
    QtWidgets.QApplication.processEvents()

    assert loaded.session.is_stale() is True
    for tile in (loaded.results.t_mean, loaded.results.t_occ, loaded.results.t_tau, loaded.results.t_rate):
        assert tile.property("trust") != "ok", "M2 contract: stale StatTile must not show trust='ok'"


def test_T1_E6_03_live_preview_unblocked_after_run1_preserving_last_complete(qtbot, loaded):
    s = loaded.session
    assert hasattr(s, "last_complete_result"), "M1 contract missing: Session.last_complete_result"
    loaded.zone_card.cutoff.setValue(2.5)
    s.set_run(density=False)
    r1 = run_analysis(qtbot, loaded)
    mean_r1 = float(np.mean(r1.soz_results[next(iter(r1.soz_results))].per_frame["n_solvent"]))

    with qtbot.waitSignal(s.seriesReady, timeout=20000):
        loaded.zone_card.cutoff.setValue(6.0)
    QtWidgets.QApplication.processEvents()

    assert "PREVIEW" in loaded.results.timeline.caption.text().upper()
    assert float(np.mean(loaded.results.timeline._n)) > mean_r1
    assert s.last_complete_result is r1


def test_T1_E6_04_export_panel_gates_stale_results(qtbot, loaded, tmp_path, monkeypatch):
    loaded.session.set_run(density=False)
    run_analysis(qtbot, loaded)
    loaded.zone_card.cutoff.setValue(5.5)
    QtWidgets.QApplication.processEvents()
    assert loaded.session.is_stale() is True

    prompts: list[str] = []

    def _reject(*args, **kwargs):
        prompts.append(" ".join(str(a) for a in args))
        return QtWidgets.QMessageBox.StandardButton.No

    monkeypatch.setattr(QtWidgets.QMessageBox, "question", staticmethod(_reject))
    monkeypatch.setattr(QtWidgets.QMessageBox, "warning", staticmethod(_reject))

    out_dir = tmp_path / "stale_export"
    loaded.right.show_page("export")
    loaded.export.folder.setText(str(out_dir))
    QTest.mouseClick(loaded.export.save_data, QtCore.Qt.MouseButton.LeftButton)
    QtWidgets.QApplication.processEvents()

    # Must NOT silently export stale results as current without confirmation
    assert not (out_dir / "manifest.json").exists()
    assert loaded.session.exported is False
    assert prompts or not loaded.export.save_data.isEnabled() or "stale" in loaded.export.exp_status.text().lower()


def test_T1_E6_05_reverting_or_rerunning_clears_stale(qtbot, loaded):
    s = loaded.session
    assert hasattr(s, "result_state"), "M1 contract missing: Session.result_state"
    loaded.zone_card.cutoff.setValue(3.5)
    s.set_run(density=False)
    run_analysis(qtbot, loaded)

    loaded.zone_card.cutoff.setValue(5.5)
    QtWidgets.QApplication.processEvents()
    assert s.is_stale() is True

    # Revert back to 3.5 -> stale clears
    loaded.zone_card.cutoff.setValue(3.5)
    QtWidgets.QApplication.processEvents()
    assert s.is_stale() is False
    assert s.result_state() == "complete"
    assert not loaded.runbar.stale.isVisible()

    # Change to 5.5 and run -> stale clears
    loaded.zone_card.cutoff.setValue(5.5)
    run_analysis(qtbot, loaded)
    assert s.is_stale() is False
    assert s.result_state() == "complete"
    assert not loaded.results.banner.isVisible()


# ==================================================================================================== E7: Navigation, Shortcuts & Verification
def test_T1_E7_01_blocked_stepper_click_surfaces_reason_and_refuses_empty_page(qtbot, window):
    s = window.session
    assert hasattr(s, "step_blocked_reason"), "M1 contract missing: Session.step_blocked_reason"
    assert s.step_state()["inspect"] == "blocked"
    reason = s.step_blocked_reason("inspect")
    assert reason.strip()

    before_key = window.right.keys[window.right.stack.currentIndex()]
    # Click "export" step on Stepper
    window.stepper.stepClicked.emit("export")
    QtWidgets.QApplication.processEvents()
    after_key = window.right.keys[window.right.stack.currentIndex()]
    assert after_key == before_key and after_key != "export"


def test_T1_E7_02_ctrl_1_to_5_and_ctrl_k_shortcuts(qtbot, loaded):
    loaded.session.set_run(density=False)
    run_analysis(qtbot, loaded)

    _send_shortcut(loaded, QtCore.Qt.Key.Key_5, QtCore.Qt.KeyboardModifier.ControlModifier)
    assert loaded.right.keys[loaded.right.stack.currentIndex()] == "export"

    _send_shortcut(loaded, QtCore.Qt.Key.Key_4, QtCore.Qt.KeyboardModifier.ControlModifier)
    assert loaded.right.keys[loaded.right.stack.currentIndex()] == "trust"

    _send_shortcut(loaded, QtCore.Qt.Key.Key_1, QtCore.Qt.KeyboardModifier.ControlModifier)
    _send_shortcut(loaded, QtCore.Qt.Key.Key_2, QtCore.Qt.KeyboardModifier.ControlModifier)
    _send_shortcut(loaded, QtCore.Qt.Key.Key_3, QtCore.Qt.KeyboardModifier.ControlModifier)
    assert loaded.run_card.f_stride.hasFocus() or loaded.run_card.f_stride.control.hasFocus()

    _send_shortcut(loaded, QtCore.Qt.Key.Key_K, QtCore.Qt.KeyboardModifier.ControlModifier)
    # Expect an active modal/popup quick-action dialog or palette opened by Ctrl+K
    popups = [
        w
        for w in QtWidgets.QApplication.topLevelWidgets()
        if w is not loaded and w.isVisible() and isinstance(w, (QtWidgets.QDialog, QtWidgets.QFrame))
    ]
    assert popups, "M2 contract missing: Ctrl+K quick jumper/palette"
    for p in popups:
        p.close()


def test_T1_E7_03_space_shortcut_guarded_when_typing(qtbot, loaded):
    wait_until(qtbot, lambda: loaded.stage.play.isEnabled(), timeout=15000)
    assert loaded.stage.play.isChecked() is False

    # Typing Space inside QLineEdit must insert space and NOT toggle play
    sel = loaded.zone_card.selection
    orig = sel.text()
    _ensure_focused(loaded, sel)
    sel.end(False)
    QTest.keyClick(sel, QtCore.Qt.Key.Key_Space)
    QtWidgets.QApplication.processEvents()
    assert loaded.stage.play.isChecked() is False, "M2 contract: Space must not toggle Play while typing"
    assert sel.text() == orig + " "

    # Pressing Space on non-typing StageView toggles Play
    _ensure_focused(loaded, loaded.stage)
    QTest.keyClick(loaded.stage, QtCore.Qt.Key.Key_Space)
    QtWidgets.QApplication.processEvents()
    assert loaded.stage.play.isChecked() is True
    loaded.stage.play.setChecked(False)


def test_T1_E7_04_cutoff_guide_does_not_leak_scene_items(qtbot, loaded):
    d = np.linspace(1.5, 11.5, 200)
    loaded.zone_card.guide.set_distances(d, 3.5)
    QtWidgets.QApplication.processEvents()
    baseline_count = len(loaded.zone_card.guide.plot.scene().items())

    for k in range(10):
        loaded.zone_card.guide.set_distances(d + 0.01 * k, 3.5)
        QtWidgets.QApplication.processEvents()

    after_count = len(loaded.zone_card.guide.plot.scene().items())
    assert after_count <= baseline_count + 2, f"CutoffGuide leaked scene items: {baseline_count} -> {after_count}"


def test_T1_E7_05_tables_tab_deferred_until_active_and_sortable(qtbot, loaded):
    loaded.session.set_run(density=False)
    assert loaded.results.tabbar.currentIndex() == 0  # Occupancy tab
    run_analysis(qtbot, loaded)

    # Deferred while Occupancy is active
    assert loaded.results.table.model.rowCount() == 0, "M2 contract: Tables tab must be lazy until active"

    loaded.results.tabbar.setCurrentIndex(5)
    QtWidgets.QApplication.processEvents()
    assert loaded.results.table.model.rowCount() > 0

    loaded.results.table.view.sortByColumn(0, QtCore.Qt.SortOrder.DescendingOrder)
    QtWidgets.QApplication.processEvents()
    assert loaded.results.table.model.rowCount() > 0


def test_T1_E7_06_export_panel_verify_checks_outputs_and_inputs(qtbot, window, demo_files, tmp_path):
    gro_copy = tmp_path / "demo.gro"
    xtc_copy = tmp_path / "demo.xtc"
    shutil.copy2(demo_files[0], gro_copy)
    shutil.copy2(demo_files[1], xtc_copy)

    load_inputs(qtbot, window, str(gro_copy), str(xtc_copy))
    window.session.set_run(density=False)
    run_analysis(qtbot, window)

    out_dir = tmp_path / "exp"
    window.right.show_page("export")
    window.export.folder.setText(str(out_dir))
    with qtbot.waitSignal(window.session.taskDone, timeout=60000):
        QTest.mouseClick(window.export.save_data, QtCore.Qt.MouseButton.LeftButton)

    # 1. Intact
    QTest.mouseClick(window.export.verify_btn, QtCore.Qt.MouseButton.LeftButton)
    QtWidgets.QApplication.processEvents()
    assert "✓" in window.export.exp_status.text()

    # 2. Tamper exported per_frame.csv
    pf = out_dir / "soz_Zone" / "per_frame.csv"
    orig_pf = pf.read_bytes()
    pf.write_bytes(orig_pf + b"#tamper\n")
    QTest.mouseClick(window.export.verify_btn, QtCore.Qt.MouseButton.LeftButton)
    QtWidgets.QApplication.processEvents()
    assert "✗" in window.export.exp_status.text()
    pf.write_bytes(orig_pf)

    # 3. Tamper input trajectory
    with open(xtc_copy, "r+b") as fh:
        fh.seek(200)
        fh.write(b"\xff\xfe\xfd\xfc")
    QTest.mouseClick(window.export.verify_btn, QtCore.Qt.MouseButton.LeftButton)
    QtWidgets.QApplication.processEvents()
    assert "✗" in window.export.exp_status.text(), "M2 contract: ExportPanel._verify must also verify_inputs"


# ==================================================================================================== E8: Reproducible Benchmark Harness
def test_T1_E8_01_bench_demo_runs_and_emits_schema(tmp_path, bench_cache_dir):
    out_json = tmp_path / "bench_demo.json"
    proc = run_bench("--dataset", "demo", "--cache-dir", str(bench_cache_dir), "--out", str(out_json))
    assert proc.returncode == 0, proc.stderr + proc.stdout
    data = json.loads(out_json.read_text(encoding="utf-8"))
    assert data["dataset"]["name"] == "demo"
    for key in (
        "t_summary_s",
        "t_first_scene_s",
        "t_first_series_s",
        "cutoff_change_scene_s",
        "cutoff_change_series_s",
        "frame_scrub_median_s",
        "run_total_s",
        "tables_tab_switch_s",
        "mid_run_cancel_s",
        "vm_rss_before_mb",
        "vm_hwm_mb",
    ):
        assert np.isfinite(float(data["metrics"][key])), key


def test_T1_E8_02_bench_large_synthetic_runs_without_silent_downsampling(tmp_path, bench_cache_dir):
    out_json = tmp_path / "bench_large.json"
    proc = run_bench(
        "--dataset",
        "large-synthetic",
        "--skip-run",
        "--cache-dir",
        str(bench_cache_dir),
        "--out",
        str(out_json),
        timeout=40,
    )
    assert proc.returncode == 0, proc.stderr + proc.stdout
    data = json.loads(out_json.read_text(encoding="utf-8"))
    assert data["dataset"]["name"] == "large-synthetic"
    assert data["dataset"]["n_frames"] >= 3500
    assert data["dataset"]["n_atoms"] >= 25000
    assert data["dataset"]["stride_default_after_open"] == 1
    assert data["invariants"]["no_silent_downsampling_on_open"] is True


def test_T1_E8_03_bench_respects_explicit_src_root(tmp_path, bench_cache_dir):
    out_json = tmp_path / "bench_src.json"
    ext_src = tmp_path / "ext_src"
    shutil.copytree(ROOT / "src", ext_src, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    ver_file = ext_src / "engine" / "_version.py"
    ver_text = ver_file.read_text(encoding="utf-8")
    assert '__version__ = "' in ver_text
    ver_file.write_text(
        re.sub(r'__version__\s*=\s*"[^"]+"', '__version__ = "2.2.0-e8-marker"', ver_text, count=1),
        encoding="utf-8",
    )
    proc = run_bench(
        "--dataset",
        "demo",
        "--cache-dir",
        str(bench_cache_dir),
        "--src-root",
        str(ext_src),
        "--out",
        str(out_json),
    )
    assert proc.returncode == 0, proc.stderr + proc.stdout
    data = json.loads(out_json.read_text(encoding="utf-8"))
    assert Path(data["meta"]["src_root"]).resolve() == ext_src.resolve()
    assert data["meta"]["sozlab_version"] == "2.2.0-e8-marker"


def test_T1_E8_04_bench_isovitexin_present_or_clean_diagnostic(tmp_path, bench_cache_dir):
    out_json = tmp_path / "bench_iso.json"
    has_iso = (ISOVITEXIN_DIR / "production.gro").is_file() and (ISOVITEXIN_DIR / "production.xtc").is_file()
    proc = run_bench(
        "--dataset",
        "isovitexin",
        "--skip-run",
        "--cache-dir",
        str(bench_cache_dir),
        "--out",
        str(out_json),
        timeout=40,
    )
    if has_iso:
        assert proc.returncode == 0, proc.stderr + proc.stdout
        data = json.loads(out_json.read_text(encoding="utf-8"))
        assert data["dataset"]["name"] == "isovitexin"
        assert data["dataset"]["n_atoms"] == 83499
    else:
        assert proc.returncode != 0
        assert "traceback" not in proc.stderr.lower()


def test_T1_E8_05_bench_json_invariants_and_proc_memory(tmp_path, bench_cache_dir):
    out_json = tmp_path / "bench_mem.json"
    proc = run_bench("--dataset", "demo", "--cache-dir", str(bench_cache_dir), "--out", str(out_json))
    assert proc.returncode == 0, proc.stderr + proc.stdout
    data = json.loads(out_json.read_text(encoding="utf-8"))
    assert "meta" in data and "dataset" in data and "metrics" in data and "invariants" in data
    inv = data["invariants"]
    assert isinstance(inv["no_silent_downsampling_on_open"], bool)
    assert isinstance(inv["cancel_stopped_cleanly"], bool)
    m = data["metrics"]
    assert m["vm_hwm_mb"] >= m["vm_rss_after_run_mb"] > 0
    assert m["vm_hwm_mb"] < 3000.0  # must come from /proc/self/status, not container ru_maxrss
