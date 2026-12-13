"""M1 F4 tests: zero silent downsampling, project load_project restoration + CLI parity, single-atom SOL water."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
from pathlib import Path

import MDAnalysis as mda
import pandas as pd
import pytest

from app.workbench import model, services
from app.workbench.services import scan_inputs
from app.workbench.session import Session
from engine.analysis import write_project_json
from engine.solvent import _classify_residue, detect_solvent_species
from engine.synthetic import make_brownian_system, make_demo_system


ROOT = Path(__file__).resolve().parents[1]


def _cli(*args):
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join([str(ROOT), str(ROOT / "src"), env.get("PYTHONPATH", "")])
    return subprocess.run(
        [sys.executable, str(ROOT / "cli" / "sozlab_cli.py"), *args],
        capture_output=True,
        text=True,
        env=env,
        timeout=300,
    )


def test_single_atom_water_classification_preserves_ions_and_detects_sol(tmp_path):
    # Direct _classify_residue tests
    assert _classify_residue(["OW"], ["O"], resname="SOL") == "water"
    assert _classify_residue(["O"], ["O"], resname="HOH") == "water"
    assert _classify_residue(["OW"], None, resname="SOL") == "water"
    assert _classify_residue(["OW"], None) == "water"
    assert _classify_residue(["NA"], ["NA"], resname="NA") == "ion"
    assert _classify_residue(["CL"], ["CL"], resname="CL") == "ion"
    assert _classify_residue(["C1"], ["C"], resname="LIG") == "ion"

    # Synthetic Brownian system (50 single-atom SOL/OW + 1 LIG/C1)
    gro, xtc = make_brownian_system(n_waters=50, n_frames=20, box=30.0, seed=7).write(str(tmp_path), "br", "xtc")
    u = mda.Universe(gro, xtc)
    species = {sp["resname"]: sp for sp in detect_solvent_species(u)}
    assert species["SOL"]["kind"] == "water"
    assert species["LIG"]["kind"] == "ion"

    summary = scan_inputs(gro, xtc)
    assert summary["water_resnames"] == ["SOL"]
    assert summary["probe_selection"] == "name OW"
    assert any(c["selection"] == "resname LIG" for c in summary["components"])
    assert not any(c["selection"] == "resname SOL" for c in summary["components"])


@pytest.mark.gui
def test_no_silent_downsampling_above_3000_frames(qtbot, tmp_path):
    gro, xtc = make_brownian_system(n_waters=30, n_frames=3500, box=26.0, dt=0.5, seed=5).write(str(tmp_path), "big", "xtc")
    s = Session()
    try:
        with qtbot.waitSignal(s.summaryReady, timeout=30000):
            s.open_inputs(gro, xtc)
        qtbot.waitUntil(lambda: s.selection_ok is not None, timeout=10000)

        assert s.run.stride == 1
        assert s.summary["water_resnames"] == ["SOL"]
        assert s.zone.anchor == "resname LIG"
        assert s.effective_frames() == 3500
        assert s.effective_dt() == pytest.approx(0.5, rel=1e-3)

        large_issues = [i for i in s.issues() if i.code == "run.large_trajectory"]
        assert len(large_issues) == 1
        issue = large_issues[0]
        assert issue.level == "warn"
        assert "Δt_eff" in issue.message
        assert issue.fix is not None

        # Clicking the explicit fix switches stride and clears the large_trajectory issue
        issue.fix()
        assert s.run.stride == 2
        assert s.effective_dt() == pytest.approx(1.0, rel=1e-3)
        assert not any(i.code == "run.large_trajectory" for i in s.issues())
    finally:
        s.shutdown()


@pytest.mark.gui
def test_load_project_restores_all_fields_forces_solvent_auto_false_and_matches_cli(qtbot, tmp_path):
    gro, xtc = make_demo_system(n_waters=120, n_frames=40, box=22.0, seed=11).write(str(tmp_path), "p", "xtc")
    custom_out = str(tmp_path / "custom_out")

    s = Session()
    try:
        with qtbot.waitSignal(s.summaryReady, timeout=20000):
            s.open_inputs(gro, xtc)
        qtbot.waitUntil(lambda: s.selection_ok is not None, timeout=10000)

        # Configure non-default solvent + zone + all 12 RunSpec fields
        s.set_solvent(
            resnames=["SOL"],
            probe_selection="name OW HW1",
            probe_position="cog",
            include_ions=False,
        )
        # Deliberately set auto=True before saving to verify load_project forces auto=False
        s.solvent.auto = True
        s.set_zone(anchor="resname LIG", cutoff=4.2, shells=[5.5], updating=False)
        s.set_run(
            frame_start=2,
            frame_stop=36,
            stride=2,
            gap_time=1.0,
            blocks=4,
            stride_sensitivity=False,
            workers=1,
            dt_override=0.75,
            density=False,
            density_spacing=1.5,
            density_padding=8.0,
            output_dir=custom_out,
            report_format="markdown",
        )

        wb_path = str(tmp_path / "wb_proj.json")
        s.save_project(wb_path)
        cli_path = str(tmp_path / "cli_proj.json")
        write_project_json(s.build_project(), cli_path)

        # Load Workbench project into a fresh Session
        s2 = Session()
        try:
            with qtbot.waitSignal(s2.summaryReady, timeout=20000):
                s2.load_project(wb_path)
            qtbot.waitUntil(lambda: s2.selection_ok is not None, timeout=10000)
            assert s2.solvent.auto is False
            assert s2.solvent.probe_selection == "name OW HW1"
            assert s2.solvent.probe_position == "cog"
            assert s2.run.output_dir == custom_out
            assert (s2.run.frame_start, s2.run.frame_stop, s2.run.stride) == (2, 36, 2)
            assert (s2.run.gap_time, s2.run.blocks, s2.run.stride_sensitivity, s2.run.workers) == (1.0, 4, False, 1)
            assert s2.run.dt_override == pytest.approx(0.75)
        finally:
            s2.shutdown()

        # Load plain CLI project (with stale fields preset to confirm full reset & hydration)
        s3 = Session()
        try:
            s3.zone.anchor_b = "protein"
            s3.zone.shells = [9.0]
            s3.run.density = True
            with qtbot.waitSignal(s3.summaryReady, timeout=20000):
                s3.load_project(cli_path)
            qtbot.waitUntil(lambda: s3.selection_ok is not None, timeout=10000)
            assert s3.solvent.auto is False
            assert s3.zone.anchor_b == ""
            assert s3.zone.cutoff == pytest.approx(4.2)
            assert s3.zone.shells == [5.5]
            assert s3.solvent.probe_selection == "name OW HW1"
            assert s3.solvent.probe_position == "cog"
            assert (s3.run.frame_start, s3.run.frame_stop, s3.run.stride) == (2, 36, 2)
            assert s3.run.gap_time == pytest.approx(1.0)
            assert s3.run.blocks == 4
            assert s3.run.stride_sensitivity is False
            assert s3.run.workers == 1
            assert s3.run.dt_override == pytest.approx(0.75)
            assert s3.run.output_dir == custom_out
            assert s3.run.report_format == "markdown"
            assert s3.run.density is False

            # Verify GUI run vs CLI run parity on restored CLI project
            with qtbot.waitSignal(s3.resultReady, timeout=30000):
                s3.start_run()
            gui_out = str(tmp_path / "gui_export")
            with qtbot.waitSignal(s3.taskDone, timeout=30000):
                s3.export_data(gui_out)

            cli_out = str(tmp_path / "cli_export")
            r = _cli("run", "--project", cli_path, "--output", cli_out)
            assert r.returncode == 0, r.stderr

            name = next(iter(s3.result.soz_results))
            df_g = pd.read_csv(os.path.join(gui_out, f"soz_{name}", "per_frame.csv"))
            df_c = pd.read_csv(os.path.join(cli_out, f"soz_{name}", "per_frame.csv"))
            pd.testing.assert_frame_equal(df_g[["frame", "time", "n_solvent"]], df_c[["frame", "time", "n_solvent"]])
            assert (df_g["solvent_ids"] == df_c["solvent_ids"]).all()
            pg = json.load(open(os.path.join(gui_out, "provenance.json"), encoding="utf-8"))
            pc = json.load(open(os.path.join(cli_out, "provenance.json"), encoding="utf-8"))
            assert pg["config_sha256"] == pc["config_sha256"]
        finally:
            s3.shutdown()
    finally:
        s.shutdown()


@pytest.mark.gui
def test_failed_and_cancelled_load_project_resets_restore_run_and_run_spec(qtbot, tmp_path, monkeypatch):
    good_gro, good_xtc = make_demo_system(n_waters=60, n_frames=15, box=20.0, seed=21).write(
        str(tmp_path / "good"), "good", "xtc"
    )
    missing_gro = str(tmp_path / "missing.gro")
    stale_out_a = str(tmp_path / "stale_out_a")
    stale_out_b = str(tmp_path / "stale_out_b")

    bad_proj = tmp_path / "bad_proj.json"
    bad_proj.write_text(
        json.dumps(
            {
                "inputs": {"topology": missing_gro, "trajectory": None},
                "workbench": {
                    "version": 1,
                    "zone": {"anchor": "resname LIG", "cutoff": 4.2},
                    "run": {"stride": 7, "frame_start": 5, "frame_stop": 99, "output_dir": stale_out_a},
                },
            }
        ),
        encoding="utf-8",
    )

    good_proj = tmp_path / "good_proj.json"
    good_proj.write_text(
        json.dumps(
            {
                "inputs": {"topology": good_gro, "trajectory": good_xtc},
                "workbench": {
                    "version": 1,
                    "zone": {"anchor": "resname LIG", "cutoff": 4.2},
                    "run": {"stride": 7, "frame_start": 5, "frame_stop": 99, "output_dir": stale_out_b},
                },
            }
        ),
        encoding="utf-8",
    )

    # (a) Failed load_project followed by open_inputs(good_gro, good_xtc)
    s = Session()
    try:
        with qtbot.waitSignal(s.summaryFailed, timeout=20000):
            s.load_project(str(bad_proj))
        assert s._restore_run is False
        assert s.run.stride == 1
        assert s.run.frame_start == 0
        assert s.run.frame_stop is None
        assert s.run.output_dir == ""

        with qtbot.waitSignal(s.summaryReady, timeout=20000):
            s.open_inputs(good_gro, good_xtc)
        assert s._restore_run is False
        assert s.run.stride == 1
        assert s.run.frame_start == 0
        assert s.run.frame_stop is None
        assert s.run.output_dir == model.default_output_dir(good_gro)
    finally:
        s.shutdown()

    # (b) Cancelled load_project followed by open_inputs(good_gro, good_xtc)
    s2 = Session()
    try:
        orig_summarize = services._summarize_universe
        entered = threading.Event()
        release = threading.Event()

        def slow_summarize(u, topology, trajectory, progress=None, cancel=None):
            entered.set()
            while not release.is_set():
                if cancel and cancel():
                    raise services.LoadCancelledError()
                release.wait(0.02)
            return orig_summarize(u, topology, trajectory, progress=progress, cancel=cancel)

        monkeypatch.setattr(services, "_summarize_universe", slow_summarize)
        s2.load_project(str(good_proj))
        qtbot.waitUntil(lambda: entered.is_set(), timeout=10000)
        assert s2.loading is True
        s2.cancel_load()
        release.set()
        qtbot.waitUntil(lambda: s2.preview._preview_idle.is_set(), timeout=10000)
        assert s2.loading is False
        assert s2._restore_run is False
        assert s2.run.stride == 1
        assert s2.run.frame_start == 0
        assert s2.run.frame_stop is None
        assert s2.run.output_dir == ""

        monkeypatch.setattr(services, "_summarize_universe", orig_summarize)
        with qtbot.waitSignal(s2.summaryReady, timeout=20000):
            s2.open_inputs(good_gro, good_xtc)
        assert s2._restore_run is False
        assert s2.run.stride == 1
        assert s2.run.frame_start == 0
        assert s2.run.frame_stop is None
        assert s2.run.output_dir == model.default_output_dir(good_gro)
    finally:
        s2.shutdown()
