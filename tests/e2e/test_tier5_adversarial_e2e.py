"""Tier 5 Opaque-Box Adversarial E2E Tests (Gaps 1-7)."""
from __future__ import annotations

import dataclasses
import json
from pathlib import Path

import MDAnalysis as mda
import numpy as np
import pandas as pd
import pytest
from PyQt6 import QtCore, QtWidgets
from PyQt6.QtTest import QTest

from tests.e2e.conftest import (
    create_window,
    load_inputs,
    run_analysis,
    run_cli,
    wait_until,
)

pytestmark = [pytest.mark.e2e, pytest.mark.gui]


def _write_mixed_water_system(dirpath: Path) -> str:
    """Create a PDB with SOL (OW/HW1/HW2), crystal HOH (O/H1/H2), and LIG (with an OW atom)."""
    dirpath.mkdir(parents=True, exist_ok=True)
    n_atoms = 9  # 3 LIG + 3 SOL + 3 HOH
    u = mda.Universe.empty(
        n_atoms=n_atoms,
        n_residues=3,
        atom_resindex=[0, 0, 0, 1, 1, 1, 2, 2, 2],
        residue_segindex=[0, 0, 0],
        trajectory=True,
    )
    u.add_TopologyAttr("resname", ["LIG", "SOL", "HOH"])
    u.add_TopologyAttr("resid", [1, 2, 3])
    u.add_TopologyAttr("name", ["C1", "C2", "OW", "OW", "HW1", "HW2", "O", "H1", "H2"])
    u.add_TopologyAttr("element", ["C", "C", "O", "O", "H", "H", "O", "H", "H"])
    u.atoms.positions = np.array(
        [
            [12.0, 12.0, 12.0],
            [11.0, 12.0, 12.0],
            [13.0, 12.0, 12.0],
            [14.5, 12.0, 12.0],
            [15.2, 12.0, 12.0],
            [14.5, 12.7, 12.0],
            [12.0, 14.5, 12.0],
            [12.7, 14.5, 12.0],
            [12.0, 15.2, 12.0],
        ],
        dtype=np.float32,
    )
    u.dimensions = np.array([25.0, 25.0, 25.0, 90.0, 90.0, 90.0], dtype=np.float32)
    pdb = dirpath / "mixed_water.pdb"
    u.atoms.write(str(pdb))
    return str(pdb)


def test_T5_01_open_inputs_while_running_does_not_corrupt_new_project(qtbot, window, medium_files, demo_files):
    """Gap 1: Opening Project B while Project A is running cancels A and isolates epochs."""
    med_gro, med_xtc = medium_files
    demo_gro, demo_xtc = demo_files
    s = window.session

    load_inputs(qtbot, window, med_gro, med_xtc)
    s.set_run(density=False, workers=1)

    progress_seen: list[int] = []
    s.runProgress.connect(lambda c, _t, _m: progress_seen.append(c))
    s.start_run()
    wait_until(qtbot, lambda: any(p >= 5 for p in progress_seen) or not s.running, timeout=30000)
    assert s.running is True

    # Switch to Project B mid-run
    load_inputs(qtbot, window, demo_gro, demo_xtc)
    qtbot.wait(300)
    QtWidgets.QApplication.processEvents()

    assert s.topology == demo_gro
    assert s.summary is not None and int(s.summary["n_frames"]) == 70
    assert s.running is False
    assert s.result is None
    assert s.run_project is None
    assert window.export.save_data.isEnabled() is False
    assert window.run_card.f_stride.isEnabled() is True

    # Project B must still run cleanly immediately afterward
    s.set_run(density=False)
    res_b = run_analysis(qtbot, window)
    assert res_b.qc_summary["frames_analysed"] == 70
    assert s.run_project is not None and s.run_project.inputs.topology == demo_gro


def test_T5_02_partial_and_extracted_subdirs_do_not_break_complete_manifest_verify(qtbot, loaded, tmp_path):
    """Gap 2: partial/ and extracted/ subdirectories remain isolated from parent manifest.json."""
    from engine.export import export_results, verify_export

    s = loaded.session
    s.set_run(density=False)
    res = run_analysis(qtbot, loaded)

    # Case A: complete export first, then partial + extracted inside the same output folder
    out_a = tmp_path / "exp_a"
    with qtbot.waitSignal(s.taskDone, timeout=60000):
        s.export_data(str(out_a))
    assert verify_export(str(out_a)) == []

    partial_res = dataclasses.replace(res, complete=False)
    import copy

    p_copy = copy.deepcopy(s.run_project)
    p_copy.outputs.output_dir = str(out_a)
    export_results(partial_res, p_copy, allow_partial=True)

    loaded.right.show_page("export")
    loaded.export.folder.setText(str(out_a))
    with qtbot.waitSignal(s.taskDone, timeout=60000):
        QTest.mouseClick(loaded.export.extract_btn, QtCore.Qt.MouseButton.LeftButton)

    assert verify_export(str(out_a)) == []
    assert verify_export(str(out_a / "partial")) == []
    assert run_cli("verify", str(out_a)).returncode == 0
    assert run_cli("verify", str(out_a / "partial")).returncode == 0

    # Case B: partial exists BEFORE complete export -> complete manifest must not include partial/*
    out_b = tmp_path / "exp_b"
    p_b = copy.deepcopy(s.run_project)
    p_b.outputs.output_dir = str(out_b)
    export_results(partial_res, p_b, allow_partial=True)
    export_results(res, p_b, allow_partial=False)
    manifest_b = json.loads((out_b / "manifest.json").read_text(encoding="utf-8"))
    assert not any(k.startswith("partial/") for k in manifest_b["files"])
    assert verify_export(str(out_b)) == []


def test_T5_03_write_per_frame_false_reopen_renders_without_crash_and_extract_fails_cleanly(
    qtbot, window, demo_files, tmp_path
):
    """Gap 3: write_per_frame=False renders in Workbench without KeyError and extract_from_results raises ValueError."""
    from engine.export import verify_export
    from engine.extract import extract_from_results

    gro, xtc = demo_files
    proj_path = tmp_path / "no_pf.json"
    proj_path.write_text(
        json.dumps(
            {
                "version": "2.1",
                "inputs": {"topology": gro, "trajectory": xtc},
                "solvent": {"water_resnames": ["SOL"], "probe": {"selection": "name OW", "position": "atom"}},
                "selections": {"anchor": {"label": "anchor", "selection": "resname LIG", "updating": False}},
                "sozs": [{"name": "Zone", "root": {"type": "distance", "params": {"selection_label": "anchor", "cutoff": 3.5, "unit": "A"}}}],
                "analysis": {"frame_start": 0, "frame_stop": 30, "stride": 1, "uncertainty_blocks": 3},
                "outputs": {"output_dir": str(tmp_path / "out"), "write_per_frame": False},
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    with qtbot.waitSignal(window.session.summaryReady, timeout=30000):
        window.session.load_project(str(proj_path))
    wait_until(qtbot, lambda: window.session.selection_ok is not None, timeout=15000)
    assert window.session.run.write_per_frame is False

    res = run_analysis(qtbot, window)
    assert res.complete is True
    assert window.results.t_mean.value_label.text() != "–"
    window.results.tabbar.setCurrentIndex(5)
    window.results.table_mode.set_value("frames")
    QtWidgets.QApplication.processEvents()
    assert window.export.extract_btn.isEnabled() is False

    out_dir = tmp_path / "exp_nopf"
    with qtbot.waitSignal(window.session.taskDone, timeout=60000):
        window.session.export_data(str(out_dir))
    assert verify_export(str(out_dir)) == []

    with pytest.raises(ValueError, match="write_per_frame=False|empty"):
        extract_from_results(str(out_dir), None, "n_solvent>=1", str(tmp_path / "ext_nopf"))


def test_T5_04_cli_chained_shell_nm_units_and_probe_mode_preserved_across_reopen_and_edits(
    qtbot, window, demo_files, tmp_path
):
    """Gap 4: Chained shells, nm units, probe_mode, and small cutoffs are preserved accurately."""
    gro, xtc = demo_files
    cli_proj = tmp_path / "chained_nm.json"
    cli_proj.write_text(
        json.dumps(
            {
                "version": "2.0",
                "inputs": {"topology": gro, "trajectory": xtc},
                "solvent": {"water_resnames": ["SOL"], "water_oxygen_names": ["OW"]},
                "seeds": {"lig": {"label": "lig", "selection": "resname LIG", "updating": False}},
                "sozs": [
                    {
                        "name": "ChainedNM",
                        "root": {
                            "type": "shell",
                            "params": {
                                "selection_label": "lig",
                                "cutoffs": [0.35, 0.35],
                                "unit": "nm",
                                "mode": "chained",
                                "probe_mode": "cog",
                            },
                            "children": [],
                        },
                    }
                ],
                "analysis": {"frame_start": 0, "frame_stop": 25, "stride": 1, "uncertainty_blocks": 3},
                "outputs": {"output_dir": str(tmp_path / "gui_out")},
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    with qtbot.waitSignal(window.session.summaryReady, timeout=30000):
        window.session.load_project(str(cli_proj))
    wait_until(qtbot, lambda: window.session.selection_ok is not None, timeout=15000)

    s = window.session
    assert s.zone.shell_mode == "chained"
    assert s.zone.probe_mode == "cog"
    assert s.zone.unit == "A"
    assert s.zone.cutoff == pytest.approx(3.5)
    assert s.zone.shells == pytest.approx([3.5])
    assert window.zone_card.cutoff.value() == pytest.approx(3.5)

    res = run_analysis(qtbot, window)
    gui_pf = res.soz_results["ChainedNM"].per_frame
    gui_mean = res.soz_results["ChainedNM"].summary["mean_n_solvent"]

    cli_out = tmp_path / "cli_out"
    proc = run_cli("run", "--project", str(cli_proj), "--output", str(cli_out))
    assert proc.returncode == 0, proc.stderr
    cli_pf = pd.read_csv(cli_out / "soz_ChainedNM" / "per_frame.csv")
    cli_sum = json.loads((cli_out / "soz_ChainedNM" / "summary.json").read_text(encoding="utf-8"))
    np.testing.assert_array_equal(gui_pf["n_solvent"].to_numpy(int), cli_pf["n_solvent"].to_numpy(int))
    assert gui_mean == pytest.approx(cli_sum["mean_n_solvent"], rel=1e-12)

    # Editing an unrelated advanced control must NOT overwrite probe_mode='cog'
    window.zone_card.f_dynamic.set_value(True, emit=True)
    qtbot.wait(280)
    QtWidgets.QApplication.processEvents()
    assert s.zone.probe_mode == "cog"

    # Small valid cutoffs below 0.5 A must not be clamped
    window.zone_card.cutoff.setValue(0.15)
    QtWidgets.QApplication.processEvents()
    assert s.zone.cutoff == pytest.approx(0.15)


def test_T5_05_late_cancel_skips_stride_sensitivity_and_respects_cancel_flag(demo_files, tmp_path):
    """Gap 5: Late cancel at 'Per-frame evaluation complete' sets cancelled=True and skips _stride_sensitivity."""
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

    gro, xtc = demo_files
    proj = ProjectConfig(
        inputs=InputConfig(topology=gro, trajectory=xtc),
        solvent=SolventConfig(water_resnames=["SOL"], probe=ProbeConfig(selection="name OW", position="atom")),
        selections={"anchor": SelectionSpec(label="anchor", selection="resname LIG")},
        sozs=[SOZDefinition("Zone", "test", SOZNode("distance", {"selection_label": "anchor", "cutoff": 3.5, "unit": "A"}))],
        analysis=AnalysisOptions(stride=1, stride_sensitivity=True, workers=1, store_min_distances=False),
        outputs=OutputConfig(output_dir=str(tmp_path / "late_cancel_out"), write_per_frame=True),
    )

    flag = {"cancel": False}

    def progress(_cur: int, _tot: int, msg: str) -> None:
        if "Per-frame evaluation complete" in msg:
            flag["cancel"] = True

    res = SOZAnalysisEngine(proj).run(progress=progress, cancel_flag=lambda: flag["cancel"], use_cache=False)
    assert res.cancelled is True
    assert res.complete is False
    soz_res = res.soz_results["Zone"]
    assert soz_res.stride_sensitivity == []
    assert soz_res.summary["stride_sensitivity"] == []
    assert soz_res.summary["tau_extrapolation"]["valid"] is False


def test_T5_06_switching_projects_and_restore_none_clears_prov_chip_export_links_and_results(
    qtbot, loaded, scripted_files, tmp_path
):
    """Gap 6: Switching projects, failed loads, restore_last_complete()->False, and ZoneCard debounce flush."""
    s = loaded.session
    s.set_run(density=False)
    run_analysis(qtbot, loaded)

    out_a = tmp_path / "exp_a"
    loaded.right.show_page("export")
    loaded.export.folder.setText(str(out_a))
    with qtbot.waitSignal(s.taskDone, timeout=60000):
        QTest.mouseClick(loaded.export.save_data, QtCore.Qt.MouseButton.LeftButton)

    assert loaded.prov_chip.isVisible() is True
    assert loaded.export.links_host.isVisible() is True
    assert loaded.export._last_export_dir == str(out_a)

    # Switch to Project B -> prov_chip, export links, _last_export_dir, and cards reset cleanly
    with qtbot.waitSignal(s.summaryReady, timeout=30000):
        s.open_inputs(scripted_files[0], scripted_files[1])
        assert loaded.prov_chip.isVisible() is False
        assert loaded.prov_chip.text() == ""
        assert loaded.export.links_host.isVisible() is False
        assert loaded.export._last_export_dir is None
        assert loaded.zone_card.isEnabled() is False
        assert loaded.run_card.isEnabled() is False
    wait_until(qtbot, lambda: s.selection_ok is not None, timeout=15000)

    # Partial result with last_complete_result=None -> restore_last_complete() clears ResultsPanel completely
    s.set_run(density=False)
    r_full = run_analysis(qtbot, loaded)
    partial = dataclasses.replace(r_full, complete=False)
    s.last_complete_result = None
    s._last_complete_project = None
    s._last_complete_signature = ""
    s._pending_run_project = s.build_project()
    s._pending_run_signature = s.signature()
    s.running = True
    s._on_run_finished(partial)
    QtWidgets.QApplication.processEvents()
    assert s.result is partial
    assert loaded.results.t_mean.value_label.text() != "–"

    assert s.restore_last_complete() is False
    QtWidgets.QApplication.processEvents()
    assert s.result is None
    assert loaded.results._result is None
    assert loaded.results.t_mean.value_label.text() == "–"

    # Debounced invalid edit flushed synchronously on start_run()
    loaded.zone_card.f_names.set_value("BAD_NAME", emit=True)
    assert loaded.zone_card._debounce.isActive() is True
    s.start_run()
    assert s.running is False
    assert s.solvent.resnames == ["BAD_NAME"]

    # Failed load disables ZoneCard & RunCard
    with qtbot.waitSignal(s.summaryFailed, timeout=20000):
        s.open_inputs(str(tmp_path / "missing.gro"), None)
    assert s.summary is None
    assert loaded.zone_card.isEnabled() is False
    assert loaded.run_card.isEnabled() is False


def test_T5_07_run_with_density_does_not_mutate_existing_verified_export_before_export(qtbot, loaded, tmp_path):
    """Gap 6: GUI Run with density=True writes nothing into output_dir until explicit Export."""
    from engine.export import verify_export

    s = loaded.session
    exp_dir = tmp_path / "verified_dir"
    s.set_run(output_dir=str(exp_dir), density=False)
    run_analysis(qtbot, loaded)

    with qtbot.waitSignal(s.taskDone, timeout=60000):
        s.export_data(str(exp_dir))
    assert verify_export(str(exp_dir)) == []

    # Re-run with density=True into the SAME output_dir WITHOUT exporting
    s.set_run(density=True, density_spacing=2.0, density_padding=8.0)
    res2 = run_analysis(qtbot, loaded)
    assert "solvent_density" in res2.density_results
    assert not (exp_dir / "density_map_solvent_density").exists()
    assert verify_export(str(exp_dir)) == []
    assert run_cli("verify", str(exp_dir)).returncode == 0

    # Explicit Export now writes density_map_solvent_density and updates manifest cleanly
    with qtbot.waitSignal(s.taskDone, timeout=60000):
        s.export_data(str(exp_dir))
    assert (exp_dir / "density_map_solvent_density" / "grid.npz").is_file()
    assert verify_export(str(exp_dir)) == []


def test_T5_08_mixed_water_resnames_species_selection_precedence_dt_override_and_invalid_shells(
    qtbot, window, tmp_path
):
    """Gap 7: Mixed water oxygen probes, _species_selection parentheses, effective_dt override, and shell validation."""
    pdb = _write_mixed_water_system(tmp_path / "mixed")
    load_inputs(qtbot, window, pdb, None)
    s = window.session

    assert set(s.summary["water_resnames"]) == {"SOL", "HOH"}
    assert "OW" in s.solvent.probe_selection and "O" in s.solvent.probe_selection

    s.set_zone(anchor="resname LIG", cutoff=3.5)
    wait_until(qtbot, lambda: s.selection_ok is True, timeout=10000)
    s.set_run(density=False)
    res = run_analysis(qtbot, window)
    assert res.complete is True

    # Parenthesised species_selection must not match LIG OW
    s.set_solvent(resnames=["SOL"], probe_selection="name O or name OW")
    s.set_run(density=True)
    spec = s.build_project().density_maps[0].species_selection
    u = mda.Universe(pdb)
    matched = u.select_atoms(spec)
    assert set(matched.residues.resnames) == {"SOL"}

    # effective_dt honors dt_override
    s.set_run(dt_override=0.123, stride=2)
    assert s.effective_dt() == pytest.approx(0.246)

    # Invalid shells rejected by Session.issues() and can_run()
    s.set_zone(shells=[0.0, -2.0])
    assert any(i.code == "zone.shells" and i.level == "error" for i in s.issues())
    assert s.can_run() is False


def test_T5_09_open_inputs_and_use_demo_during_active_export_task_are_isolated(
    qtbot, demo_files, scripted_files, tmp_path
):
    """Gap 9 + Minor UX: Active Session.tasks jobs are superseded cleanly and verify_btn stays gated on exports."""
    win = create_window(qtbot, tmp_path / "demo_cache_a")
    load_inputs(qtbot, win, demo_files[0], demo_files[1])
    s = win.session
    s.set_run(density=False)
    run_analysis(qtbot, win)

    # (c) Extract frames without prior export -> verify_btn stays disabled and hidden until export completes
    ext_dir = tmp_path / "ext_only"
    win.right.show_page("export")
    win.export.folder.setText(str(ext_dir))
    assert win.export.verify_btn.isEnabled() is False
    assert win.export.verify_btn.isHidden() is True
    with qtbot.waitSignal(s.taskDone, timeout=60000):
        QTest.mouseClick(win.export.extract_btn, QtCore.Qt.MouseButton.LeftButton)
    assert win.export._last_export_dir is None
    assert win.export.links_host.isHidden() is False
    assert win.export.verify_btn.isEnabled() is False
    assert win.export.verify_btn.isHidden() is True

    with qtbot.waitSignal(s.taskDone, timeout=60000):
        QTest.mouseClick(win.export.save_data, QtCore.Qt.MouseButton.LeftButton)
    assert win.export._last_export_dir == str(ext_dir)
    assert win.export.verify_btn.isEnabled() is True
    assert win.export.verify_btn.isHidden() is False

    # (a) open_inputs(B) while export_report(A) is running -> B is completely isolated
    out_a = tmp_path / "out_a"
    win.export.folder.setText(str(out_a))
    QTest.mouseClick(win.export.save_report, QtCore.Qt.MouseButton.LeftButton)
    assert s.tasks.running is True
    assert win.export._busy is True

    with qtbot.waitSignal(s.summaryReady, timeout=30000):
        s.open_inputs(scripted_files[0], scripted_files[1])
    wait_until(qtbot, lambda: s.selection_ok is not None, timeout=15000)
    qtbot.wait(500)
    QtWidgets.QApplication.processEvents()

    assert s.topology == scripted_files[0]
    assert s.result is None
    assert s.exported is False
    assert win.export._last_export_dir is None
    assert win.export._busy is False
    assert win.export.links_host.isHidden() is True
    assert win.export.verify_btn.isEnabled() is False
    assert win.export.verify_btn.isHidden() is True
    assert win.task_bar.isHidden() is True

    # (b) load_demo()/use_demo() while export_report(A) is running -> zero RuntimeError, demo.gro loads cleanly
    win2 = create_window(qtbot, tmp_path / "demo_cache_b")
    load_inputs(qtbot, win2, demo_files[0], demo_files[1])
    s2 = win2.session
    s2.set_run(density=False)
    run_analysis(qtbot, win2)

    out_a2 = tmp_path / "out_a2"
    win2.right.show_page("export")
    win2.export.folder.setText(str(out_a2))
    QTest.mouseClick(win2.export.save_report, QtCore.Qt.MouseButton.LeftButton)
    assert s2.tasks.running is True
    assert win2.export._busy is True

    with qtbot.waitSignal(s2.summaryReady, timeout=60000):
        win2.load_demo()
        # Rapid second load_demo() also supersedes without RuntimeError
        win2.load_demo()
    wait_until(qtbot, lambda: s2.selection_ok is not None, timeout=15000)
    qtbot.wait(300)
    QtWidgets.QApplication.processEvents()

    assert s2.topology is not None and Path(s2.topology).name == "demo.gro"
    assert s2.exported is False
    assert win2.export._busy is False
    assert win2.export._last_export_dir is None
    assert win2.export.links_host.isHidden() is True
    assert win2.export.verify_btn.isEnabled() is False
    assert win2.export.verify_btn.isHidden() is True
    assert win2.task_bar.isHidden() is True


def test_T5_10_export_panel_task_overlap_failure_and_bad_project_guards(
    qtbot, demo_files, medium_files, tmp_path, monkeypatch
):
    """Gaps 10a-10d: ExportPanel task overlap, failure extract_btn gating, Run 2 race, and load_project validation."""
    import threading
    import engine.synthetic as synth_mod

    win1 = create_window(qtbot, tmp_path / "demo_cache_10a")
    load_inputs(qtbot, win1, demo_files[0], demo_files[1])
    s1 = win1.session
    s1.set_zone(cutoff=4.2)
    s1.set_run(density=False)
    run_analysis(qtbot, win1)

    # (a) Clicking save_data while use_demo fails keeps _busy=False, buttons enabled, progress hidden, exp_status clean
    win1.right.show_page("export")
    win1.export.folder.setText(str(tmp_path / "exp_10a"))
    assert win1.export.exp_status.text() == ""

    started_evt = threading.Event()
    release_evt = threading.Event()
    orig_make_demo = synth_mod.make_demo_system

    def _blocking_failing_demo():
        started_evt.set()
        release_evt.wait(timeout=10.0)
        raise PermissionError("Simulated unwritable demo directory")

    monkeypatch.setattr(synth_mod, "make_demo_system", _blocking_failing_demo)
    warns: list[tuple[str, str]] = []
    s1.message.connect(lambda text, kind: warns.append((text, kind)))

    try:
        win1.load_demo()
        wait_until(
            qtbot,
            lambda: started_evt.is_set() and "Generating" in win1.import_card.loading_label.text(),
            timeout=10000,
        )
        assert win1.export.exp_status.text() == ""
        assert win1.export.save_data.isEnabled() is True

        QTest.mouseClick(win1.export.save_data, QtCore.Qt.MouseButton.LeftButton)
        assert win1.export._busy is False
        assert win1.export.progress.isHidden() is True
        assert win1.export.exp_status.text() == ""
        assert any("Another task is still running" in m for m, _k in warns)

        with qtbot.waitSignal(s1.taskFailed, timeout=15000):
            release_evt.set()
    finally:
        release_evt.set()
        monkeypatch.setattr(synth_mod, "make_demo_system", orig_make_demo)

    QtWidgets.QApplication.processEvents()
    assert win1.export._busy is False
    assert win1.export.save_data.isEnabled() is True
    assert win1.export.save_report.isEnabled() is True
    assert win1.export.extract_btn.isEnabled() is True
    assert win1.export.progress.isHidden() is True
    assert win1.export.exp_status.text() == ""

    # (d) Malformed {"inputs": {}, "workbench": {"version": 1}} raises before superseding export or resetting zone
    out_d = tmp_path / "exp_10d"
    win1.export.folder.setText(str(out_d))
    QTest.mouseClick(win1.export.save_report, QtCore.Qt.MouseButton.LeftButton)
    assert s1.tasks.running is True
    assert win1.export._busy is True

    bad_wb = tmp_path / "bad_wb.json"
    bad_wb.write_text(json.dumps({"inputs": {}, "workbench": {"version": 1}}), encoding="utf-8")
    with pytest.raises((KeyError, ValueError)):
        s1.load_project(str(bad_wb))

    assert s1.zone.cutoff == pytest.approx(4.2)
    assert s1.tasks.running is True
    assert win1.export._busy is True

    with qtbot.waitSignal(s1.taskDone, timeout=60000):
        pass
    QtWidgets.QApplication.processEvents()
    assert s1.exported is True
    assert win1.export._busy is False
    assert win1.export.links_host.isHidden() is False

    win1._open_project_path(str(bad_wb))
    assert s1.zone.cutoff == pytest.approx(4.2)
    assert s1.exported is True

    # (b) Export failure on write_per_frame=False keeps extract_btn disabled
    s1.set_run(write_per_frame=False, density=False)
    run_analysis(qtbot, win1)
    assert win1.export.extract_btn.isEnabled() is False

    blocker = tmp_path / "blocker_file"
    blocker.write_text("not a directory", encoding="utf-8")
    win1.export.folder.setText(str(blocker / "subdir"))
    with qtbot.waitSignal(s1.taskFailed, timeout=30000):
        QTest.mouseClick(win1.export.save_data, QtCore.Qt.MouseButton.LeftButton)
    QtWidgets.QApplication.processEvents()
    assert win1.export._busy is False
    assert win1.export.exp_status.text().startswith("✗")
    assert win1.export.save_data.isEnabled() is True
    assert win1.export.extract_btn.isEnabled() is False

    # (c) Export completing while Run 2 (session.running=True) is active keeps buttons disabled and exported=False
    win2 = create_window(qtbot, tmp_path / "demo_cache_10c")
    load_inputs(qtbot, win2, medium_files[0], medium_files[1])
    s2 = win2.session
    s2.set_run(density=False, workers=1)
    run_analysis(qtbot, win2)

    out_c = tmp_path / "exp_10c"
    win2.right.show_page("export")
    win2.export.folder.setText(str(out_c))
    QTest.mouseClick(win2.export.save_report, QtCore.Qt.MouseButton.LeftButton)
    s2.start_run()
    with qtbot.waitSignal(s2.taskDone, timeout=60000):
        pass
    QtWidgets.QApplication.processEvents()

    assert s2.running is True
    assert s2.exported is False
    assert win2.export._busy is False
    assert win2.export.save_data.isEnabled() is False
    assert win2.export.save_report.isEnabled() is False
    assert win2.export.extract_btn.isEnabled() is False

    wait_until(qtbot, lambda: not s2.running, timeout=60000)


def test_T5_11_superseded_export_result_and_malformed_workbench_subkeys(
    qtbot, demo_files, medium_files, tmp_path, monkeypatch
):
    """Gaps 11a-11b: Superseded export UI/state isolation across R1->R2, P2->R1, pre-frame-1 cancel, and load_project sub-key validation."""
    import threading
    import engine.analysis as analysis_mod
    import engine.export as export_mod

    orig_export_results = export_mod.export_results
    orig_engine_run = analysis_mod.SOZAnalysisEngine.run

    # (a) R1 export finishing after R2 completes (s.result is R2, s.exported is False)
    win1 = create_window(qtbot, tmp_path / "demo_cache_11a")
    load_inputs(qtbot, win1, demo_files[0], demo_files[1])
    s1 = win1.session
    s1.set_zone(cutoff=3.5)
    s1.set_run(density=False)
    r1_a = run_analysis(qtbot, win1)

    exp_started_a = threading.Event()
    exp_release_a = threading.Event()

    def _gated_export_a(*args, **kwargs):
        exp_started_a.set()
        exp_release_a.wait(timeout=15.0)
        return orig_export_results(*args, **kwargs)

    monkeypatch.setattr(export_mod, "export_results", _gated_export_a)
    try:
        win1.right.show_page("export")
        win1.export.folder.setText(str(tmp_path / "exp_11a"))
        QTest.mouseClick(win1.export.save_data, QtCore.Qt.MouseButton.LeftButton)
        wait_until(qtbot, exp_started_a.is_set, timeout=10000)

        s1.set_zone(cutoff=4.5)
        r2_a = run_analysis(qtbot, win1)
        assert r2_a is not r1_a
        assert s1.result is r2_a
        assert s1.exported is False
        assert win1.export.exp_status.text() == ""
        assert win1.export.verify_btn.isHidden() is True

        with qtbot.waitSignal(s1.taskDone, timeout=30000):
            exp_release_a.set()
        QtWidgets.QApplication.processEvents()
    finally:
        exp_release_a.set()
        monkeypatch.setattr(export_mod, "export_results", orig_export_results)

    assert s1.result is r2_a
    assert s1.exported is False
    assert s1.step_state()["export"] == "ready"
    assert "✓ Saved" not in win1.export.exp_status.text()
    assert win1.export._last_export_dir is None
    assert win1.export.verify_btn.isEnabled() is False
    assert win1.export.verify_btn.isHidden() is True
    assert win1.export._busy is False

    # (b) Partial P2 export finishing after restore_last_complete() restores R1
    win2 = create_window(qtbot, tmp_path / "demo_cache_11b")
    load_inputs(qtbot, win2, medium_files[0], medium_files[1])
    s2 = win2.session
    s2.set_zone(cutoff=3.5)
    s2.set_run(density=False, workers=1)
    r1_b = run_analysis(qtbot, win2)

    s2.set_zone(cutoff=4.5)
    prog_b: list[int] = []
    s2.runProgress.connect(lambda c, _t, _m: prog_b.append(c))
    with qtbot.waitSignal(s2.runCancelled, timeout=30000):
        s2.start_run()
        wait_until(qtbot, lambda: any(p >= 5 for p in prog_b) or not s2.running, timeout=20000)
        if s2.running:
            s2.cancel_run()
    assert s2.partial_result is not None
    assert s2.keep_partial_result() is True
    assert s2.result is s2.partial_result

    exp_started_b = threading.Event()
    exp_release_b = threading.Event()

    def _gated_export_b(*args, **kwargs):
        exp_started_b.set()
        exp_release_b.wait(timeout=15.0)
        return orig_export_results(*args, **kwargs)

    monkeypatch.setattr(export_mod, "export_results", _gated_export_b)
    monkeypatch.setattr(
        QtWidgets.QMessageBox,
        "question",
        staticmethod(lambda *_a, **_k: QtWidgets.QMessageBox.StandardButton.Yes),
    )
    try:
        win2.right.show_page("export")
        win2.export.folder.setText(str(tmp_path / "exp_11b"))
        QTest.mouseClick(win2.export.save_data, QtCore.Qt.MouseButton.LeftButton)
        wait_until(qtbot, exp_started_b.is_set, timeout=10000)

        assert s2.restore_last_complete() is True
        assert s2.result is r1_b
        assert s2.exported is False

        with qtbot.waitSignal(s2.taskDone, timeout=30000):
            exp_release_b.set()
        QtWidgets.QApplication.processEvents()
    finally:
        exp_release_b.set()
        monkeypatch.setattr(export_mod, "export_results", orig_export_results)

    assert s2.result is r1_b
    assert s2.exported is False
    assert s2.step_state()["export"] == "stale"
    assert "✓ Saved" not in win2.export.exp_status.text()
    assert win2.export._last_export_dir is None
    assert win2.export.verify_btn.isEnabled() is False
    assert win2.export.verify_btn.isHidden() is True
    assert win2.export._busy is False

    # (c) R1 export finishing while R2 is running + (d) load_project() malformed workbench sub-keys
    win3 = create_window(qtbot, tmp_path / "demo_cache_11c")
    load_inputs(qtbot, win3, demo_files[0], demo_files[1])
    s3 = win3.session
    s3.set_zone(cutoff=4.2)
    s3.set_run(density=False)
    r1_c = run_analysis(qtbot, win3)

    exp_started_c = threading.Event()
    exp_release_c = threading.Event()
    run_started_c = threading.Event()
    run_release_c = threading.Event()

    def _gated_export_c(*args, **kwargs):
        exp_started_c.set()
        exp_release_c.wait(timeout=15.0)
        return orig_export_results(*args, **kwargs)

    def _gated_run_c(self_engine, *args, **kwargs):
        run_started_c.set()
        run_release_c.wait(timeout=15.0)
        return orig_engine_run(self_engine, *args, **kwargs)

    monkeypatch.setattr(export_mod, "export_results", _gated_export_c)
    monkeypatch.setattr(analysis_mod.SOZAnalysisEngine, "run", _gated_run_c)
    out_c = tmp_path / "exp_11c"
    try:
        win3.right.show_page("export")
        win3.export.folder.setText(str(out_c))
        QTest.mouseClick(win3.export.save_data, QtCore.Qt.MouseButton.LeftButton)
        wait_until(qtbot, exp_started_c.is_set, timeout=10000)

        # (d) Malformed workbench.zone / solvent / run raises ValueError before cancelling export or resetting zone
        for bad_key in ("zone", "solvent", "run"):
            bad_proj = tmp_path / f"bad_wb_{bad_key}.json"
            bad_proj.write_text(
                json.dumps(
                    {
                        "inputs": {"topology": demo_files[0], "trajectory": demo_files[1]},
                        "workbench": {"version": 1, bad_key: "not_a_dict"},
                    }
                ),
                encoding="utf-8",
            )
            with pytest.raises(ValueError):
                s3.load_project(str(bad_proj))
            assert s3.zone.cutoff == pytest.approx(4.2)
            assert s3.tasks.running is True
            assert win3.export._busy is True

        # (c) Start R2, finish R1 export while R2 is running, then cancel R2 before frame 1
        s3.start_run()
        wait_until(qtbot, run_started_c.is_set, timeout=10000)
        assert s3.running is True

        with qtbot.waitSignal(s3.taskDone, timeout=30000):
            exp_release_c.set()
        QtWidgets.QApplication.processEvents()
        assert s3.running is True
        assert s3.exported is False

        with qtbot.waitSignal(s3.runCancelled, timeout=30000):
            s3.cancel_run()
            run_release_c.set()
        QtWidgets.QApplication.processEvents()
    finally:
        exp_release_c.set()
        run_release_c.set()
        monkeypatch.setattr(export_mod, "export_results", orig_export_results)
        monkeypatch.setattr(analysis_mod.SOZAnalysisEngine, "run", orig_engine_run)

    assert s3.running is False
    assert s3.result is r1_c
    assert s3.exported is True
    assert s3.step_state()["export"] == "done"
    assert win3.export._last_export_dir == str(out_c)
    assert win3.export.verify_btn.isEnabled() is True
    assert win3.export.verify_btn.isHidden() is False


def test_T5_12_export_panel_per_result_isolation_and_workbench_field_validation(
    qtbot, demo_files, medium_files, tmp_path, monkeypatch
):
    """Gaps 12a-12b: Per-result ExportPanel isolation across R1/R2/P2, window toast suppression, and workbench field validation."""
    import threading
    import engine.export as export_mod

    # (a) R1 exported -> R2 completes (s.exported is False): ExportPanel resets verify_btn/links_host/_last_export_dir
    win1 = create_window(qtbot, tmp_path / "demo_cache_12a")
    load_inputs(qtbot, win1, demo_files[0], demo_files[1])
    s1 = win1.session
    s1.set_zone(cutoff=3.5)
    s1.set_run(density=False)
    r1_a = run_analysis(qtbot, win1)

    out_r1_a = tmp_path / "exp_12a_r1"
    win1.right.show_page("export")
    win1.export.folder.setText(str(out_r1_a))
    with qtbot.waitSignal(s1.taskDone, timeout=60000):
        QTest.mouseClick(win1.export.save_data, QtCore.Qt.MouseButton.LeftButton)
    QtWidgets.QApplication.processEvents()
    assert s1.exported is True
    assert win1.export._last_export_dir == str(out_r1_a)
    assert win1.export.verify_btn.isHidden() is False
    assert win1.export.verify_btn.isEnabled() is True
    assert win1.export.links_host.isHidden() is False

    s1.set_zone(cutoff=4.5)
    r2_a = run_analysis(qtbot, win1)
    assert r2_a is not r1_a
    assert s1.result is r2_a
    assert s1.exported is False
    assert s1.step_state()["export"] == "ready"
    assert win1.export._last_export_dir is None
    assert win1.export.verify_btn.isHidden() is True
    assert win1.export.verify_btn.isEnabled() is False
    assert win1.export.links_host.isHidden() is True
    win1.export._verify()
    assert "Every exported file matches" not in win1.export.exp_status.text()

    # (b) P2 exported -> restore_last_complete() restores unexported R1
    # (c) R1 exported -> P3 exported -> restore_last_complete() restores exported R1
    win2 = create_window(qtbot, tmp_path / "demo_cache_12bc")
    load_inputs(qtbot, win2, medium_files[0], medium_files[1])
    s2 = win2.session
    s2.set_zone(cutoff=3.5)
    s2.set_run(density=False, workers=1)
    r1_bc = run_analysis(qtbot, win2)

    monkeypatch.setattr(
        QtWidgets.QMessageBox,
        "question",
        staticmethod(lambda *_a, **_k: QtWidgets.QMessageBox.StandardButton.Yes),
    )

    s2.set_zone(cutoff=4.5)
    prog_b: list[int] = []
    s2.runProgress.connect(lambda c, _t, _m: prog_b.append(c))
    with qtbot.waitSignal(s2.runCancelled, timeout=30000):
        s2.start_run()
        wait_until(qtbot, lambda: any(p >= 5 for p in prog_b) or not s2.running, timeout=20000)
        if s2.running:
            s2.cancel_run()
    assert s2.partial_result is not None
    assert s2.keep_partial_result() is True

    out_p2 = tmp_path / "exp_12b_p2"
    win2.right.show_page("export")
    win2.export.folder.setText(str(out_p2))
    with qtbot.waitSignal(s2.taskDone, timeout=60000):
        QTest.mouseClick(win2.export.save_data, QtCore.Qt.MouseButton.LeftButton)
    QtWidgets.QApplication.processEvents()
    assert win2.export._last_export_dir == str(out_p2 / "partial")

    assert s2.restore_last_complete() is True
    QtWidgets.QApplication.processEvents()
    assert s2.result is r1_bc
    assert s2.exported is False
    assert win2.export._last_export_dir is None
    assert win2.export.verify_btn.isHidden() is True
    assert win2.export.verify_btn.isEnabled() is False
    assert win2.export.links_host.isHidden() is True

    # (c) Export R1, then export partial P3, then restore R1 -> R1's export folder is restored (not P3's partial/)
    s2.set_zone(cutoff=3.5)
    out_r1_c = tmp_path / "exp_12c_r1"
    win2.export.folder.setText(str(out_r1_c))
    with qtbot.waitSignal(s2.taskDone, timeout=60000):
        QTest.mouseClick(win2.export.save_data, QtCore.Qt.MouseButton.LeftButton)
    QtWidgets.QApplication.processEvents()
    assert s2.exported is True
    assert win2.export._last_export_dir == str(out_r1_c)

    s2.set_zone(cutoff=4.8)
    prog_c: list[int] = []
    s2.runProgress.connect(lambda c, _t, _m: prog_c.append(c))
    with qtbot.waitSignal(s2.runCancelled, timeout=30000):
        s2.start_run()
        wait_until(qtbot, lambda: any(p >= 5 for p in prog_c) or not s2.running, timeout=20000)
        if s2.running:
            s2.cancel_run()
    assert s2.partial_result is not None
    assert s2.keep_partial_result() is True

    out_p3 = tmp_path / "exp_12c_p3"
    win2.export.folder.setText(str(out_p3))
    with qtbot.waitSignal(s2.taskDone, timeout=60000):
        QTest.mouseClick(win2.export.save_data, QtCore.Qt.MouseButton.LeftButton)
    QtWidgets.QApplication.processEvents()
    assert win2.export._last_export_dir == str(out_p3 / "partial")

    assert s2.restore_last_complete() is True
    QtWidgets.QApplication.processEvents()
    assert s2.result is r1_bc
    assert s2.exported is True
    assert win2.export._last_export_dir == str(out_r1_c)
    assert win2.export.verify_btn.isHidden() is False
    assert win2.export.verify_btn.isEnabled() is True
    assert win2.export.links_host.isHidden() is False
    s2.set_zone(cutoff=3.5)
    QtWidgets.QApplication.processEvents()
    assert f"Saved to {out_r1_c}" in win2.export.exp_status.text()

    # (d) Superseded R1 export completing after R2 completes suppresses "Results saved" in status_label
    # (e) load_project() with invalid workbench sub-field types raises ValueError before mutating state or superseding tasks
    win3 = create_window(qtbot, tmp_path / "demo_cache_12de")
    load_inputs(qtbot, win3, demo_files[0], demo_files[1])
    s3 = win3.session
    s3.set_zone(cutoff=3.5)
    s3.set_run(density=False)
    r1_d = run_analysis(qtbot, win3)

    orig_export_results = export_mod.export_results
    exp_started = threading.Event()
    exp_release = threading.Event()

    def _gated_export(*args, **kwargs):
        exp_started.set()
        exp_release.wait(timeout=15.0)
        return orig_export_results(*args, **kwargs)

    monkeypatch.setattr(export_mod, "export_results", _gated_export)
    try:
        win3.right.show_page("export")
        win3.export.folder.setText(str(tmp_path / "exp_12d_r1"))
        QTest.mouseClick(win3.export.save_data, QtCore.Qt.MouseButton.LeftButton)
        wait_until(qtbot, exp_started.is_set, timeout=10000)

        # (e) Invalid workbench field types must raise ValueError before superseding active export or mutating zone
        for bad_wb in (
            {"version": 1, "zone": {"cutoff": "not_a_float"}},
            {"version": 1, "zone": {"updating": "yes"}},
            {"version": 1, "zone": {"shells": ["bad"]}},
            {"version": 1, "run": {"frame_stop": True}},
            {"version": 1, "run": {"stride": "2"}},
        ):
            bad_proj = tmp_path / "bad_wb_field.json"
            bad_proj.write_text(
                json.dumps({"inputs": {"topology": demo_files[0], "trajectory": demo_files[1]}, "workbench": bad_wb}),
                encoding="utf-8",
            )
            with pytest.raises(ValueError):
                s3.load_project(str(bad_proj))
            assert s3.zone.cutoff == pytest.approx(3.5)
            assert s3.tasks.running is True
            assert win3.export._busy is True

        s3.set_zone(cutoff=4.5)
        r2_d = run_analysis(qtbot, win3)
        assert r2_d is not r1_d
        assert s3.result is r2_d
        assert s3.exported is False

        with qtbot.waitSignal(s3.taskDone, timeout=30000):
            exp_release.set()
        QtWidgets.QApplication.processEvents()
    finally:
        exp_release.set()
        monkeypatch.setattr(export_mod, "export_results", orig_export_results)

    assert s3.result is r2_d
    assert s3.exported is False
    assert "Results saved" not in win3.status_label.text()
    assert win3.export._last_export_dir is None
    assert win3.export.verify_btn.isHidden() is True
    assert win3.export.verify_btn.isEnabled() is False

