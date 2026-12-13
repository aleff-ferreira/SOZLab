"""Shared opaque-box fixtures, cached synthetic trajectories, CLI runner, and bulletproof Qt teardown."""
from __future__ import annotations

import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Callable, Tuple

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import MDAnalysis as mda
import numpy as np
import pytest
from PyQt6 import QtCore, QtWidgets

ROOT = Path(__file__).resolve().parents[2]
BENCH_SCRIPT = ROOT / "bench" / "gui" / "workbench_interaction_bench.py"
ISOVITEXIN_DIR = Path(
    os.environ.get(
        "SOZLAB_ISOVITEXIN_DIR",
        "/home/calderon/md/runs/vitexin-isovitexin-stress-20261020/isovitexin",
    )
)


def pytest_configure(config) -> None:
    config.addinivalue_line("markers", "e2e: opaque-box end-to-end tests")
    config.addinivalue_line("markers", "gui: UI interaction tests")
    config.addinivalue_line("markers", "integration: CLI/engine integration tests")


# ---------------------------------------------------------------------------------------------------- fast trajectory builders (public MDA + engine.synthetic)
def write_fast_tip3p_system(
    directory: Path,
    stem: str,
    *,
    n_solute: int = 14,
    n_waters: int = 400,
    n_frames: int = 70,
    box: float = 30.0,
    dt: float = 0.5,
    seed: int = 7,
    cluster_waters_near_center: bool = False,
) -> Tuple[str, str]:
    """Write a valid 3-atom TIP3P SOL + LIG synthetic system quickly using vectorized coordinates."""
    from engine.synthetic import WATER_TEMPLATE

    directory.mkdir(parents=True, exist_ok=True)
    gro = directory / f"{stem}.gro"
    xtc = directory / f"{stem}.xtc"
    if gro.is_file() and xtc.is_file():
        return str(gro), str(xtc)

    rng = np.random.default_rng(seed)
    n_atoms = n_solute + 3 * n_waters
    n_residues = 1 + n_waters

    atom_resindex = np.concatenate(
        [
            np.zeros(n_solute, dtype=np.int64),
            np.repeat(np.arange(1, 1 + n_waters, dtype=np.int64), 3),
        ]
    )
    resnames = ["LIG"] + ["SOL"] * n_waters
    resids = np.arange(1, n_residues + 1, dtype=np.int64)
    sol_names = [f"C{i + 1}" if i < 99 else f"A{i % 1000}" for i in range(n_solute)]
    wat_names = ["OW", "HW1", "HW2"] * n_waters
    atom_names = sol_names + wat_names

    u = mda.Universe.empty(
        n_atoms,
        n_residues=n_residues,
        atom_resindex=atom_resindex,
        trajectory=True,
    )
    u.add_TopologyAttr("name", atom_names)
    u.add_TopologyAttr("resname", resnames)
    u.add_TopologyAttr("resid", resids)

    center = np.full(3, box / 2.0, dtype=np.float64)
    if n_solute == 1:
        sol_local = np.zeros((1, 3), dtype=np.float64)
    else:
        theta = np.linspace(0, 2 * np.pi * max(1, n_solute // 12), n_solute, endpoint=False)
        phi = np.linspace(0.2, np.pi - 0.2, n_solute)
        r = 2.0 + 0.002 * np.arange(n_solute)
        sol_local = np.column_stack(
            [r * np.sin(phi) * np.cos(theta), r * np.sin(phi) * np.sin(theta), r * np.cos(phi)]
        )
    sol_pos = (center + sol_local).astype(np.float32)

    if cluster_waters_near_center:
        oxy0 = center + rng.uniform(-9.0, 9.0, size=(n_waters, 3))
    else:
        oxy0 = rng.uniform(0.0, box, size=(n_waters, 3))
    oxy0 = oxy0 % box

    # Vectorized Brownian steps over frames
    step_sigma = float(np.sqrt(2.0 * 0.25 * dt))
    if n_frames > 1:
        steps = rng.normal(scale=step_sigma, size=(n_frames - 1, n_waters, 3))
        oxy = np.empty((n_frames, n_waters, 3), dtype=np.float64)
        oxy[0] = oxy0
        oxy[1:] = (oxy0 + np.cumsum(steps, axis=0)) % box
    else:
        oxy = oxy0[None, :, :]

    # Broadcast rigid TIP3P offsets
    wat_rel = WATER_TEMPLATE.astype(np.float32)  # (3, 3)

    u.atoms.positions = np.vstack(
        [sol_pos, (oxy[0].astype(np.float32)[:, None, :] + wat_rel[None, :, :]).reshape(-1, 3)]
    )
    u.trajectory.ts.dimensions = np.array([box, box, box, 90.0, 90.0, 90.0], dtype=np.float32)
    u.atoms.write(str(gro))

    dims = np.array([box, box, box, 90.0, 90.0, 90.0], dtype=np.float32)
    with mda.Writer(str(xtc), n_atoms=n_atoms) as writer:
        for i in range(n_frames):
            wat_pos = (oxy[i].astype(np.float32)[:, None, :] + wat_rel[None, :, :]).reshape(-1, 3)
            u.atoms.positions = np.vstack([sol_pos, wat_pos])
            u.trajectory.ts.dimensions = dims
            u.trajectory.ts.time = float(i * dt)
            writer.write(u.atoms)

    return str(gro), str(xtc)


def write_no_pbc_no_ts_system(
    directory: Path,
    stem: str,
    *,
    n_waters: int = 30,
    n_frames: int = 25,
    box: float = 24.0,
    seed: int = 19,
) -> Tuple[str, str]:
    """Write a PDB (no CRYST1 box) + multi-frame .xyz trajectory (no periodic box and no timestamps)."""
    directory.mkdir(parents=True, exist_ok=True)
    pdb_path = directory / f"{stem}.pdb"
    xyz_path = directory / f"{stem}.xyz"
    if pdb_path.is_file() and xyz_path.is_file():
        return str(pdb_path), str(xyz_path)
    rng = np.random.default_rng(seed)
    n_atoms = 1 + n_waters
    center = np.array([box / 2.0, box / 2.0, box / 2.0])

    pdb_lines = [
        f"ATOM      1  C1  LIG A   1    {center[0]:8.3f}{center[1]:8.3f}{center[2]:8.3f}  1.00  0.00           C\n"
    ]
    pos_w = rng.uniform(4.0, box - 4.0, size=(n_waters, 3))
    for i, (x, y, z) in enumerate(pos_w, start=2):
        pdb_lines.append(
            f"ATOM  {i:5d}  OW  SOL A{i:4d}    {x:8.3f}{y:8.3f}{z:8.3f}  1.00  0.00           O\n"
        )
    pdb_lines.append("END\n")
    pdb_path.write_text("".join(pdb_lines), encoding="utf-8")

    xyz_lines = []
    for f in range(n_frames):
        xyz_lines.append(f"{n_atoms}\nframe {f}\n")
        xyz_lines.append(f"C {center[0]:.4f} {center[1]:.4f} {center[2]:.4f}\n")
        for x, y, z in pos_w:
            xyz_lines.append(f"O {x:.4f} {y:.4f} {z:.4f}\n")
        pos_w = np.clip(pos_w + rng.normal(scale=0.35, size=pos_w.shape), 2.0, box - 2.0)
    xyz_path.write_text("".join(xyz_lines), encoding="utf-8")
    return str(pdb_path), str(xyz_path)


# ---------------------------------------------------------------------------------------------------- session-scoped datasets
@pytest.fixture(scope="session")
def demo_files(tmp_path_factory) -> Tuple[str, str]:
    from engine.synthetic import make_demo_system

    d = tmp_path_factory.mktemp("e2e_demo")
    make_demo_system(n_waters=420, n_frames=70, box=26.0, seed=11).write(str(d), "demo", "xtc")
    return str(d / "demo.gro"), str(d / "demo.xtc")


@pytest.fixture(scope="session")
def medium_files(tmp_path_factory) -> Tuple[str, str]:
    """Medium trajectory (~1,000 waters x 800 frames) for reliable mid-run cancellation tests."""
    d = tmp_path_factory.mktemp("e2e_medium")
    return write_fast_tip3p_system(d, "medium", n_solute=14, n_waters=1000, n_frames=800, box=34.0, dt=0.5, seed=21)


@pytest.fixture(scope="session")
def scripted_files(tmp_path_factory):
    from engine.synthetic import make_scripted_system

    d = tmp_path_factory.mktemp("e2e_scripted")
    presence = np.array(
        [
            [True, False, False],
            [True, True, False],
            [True, True, True],
            [False, True, True],
            [False, False, True],
            [True, False, True],
            [True, False, False],
            [False, False, False],
            [False, True, False],
            [False, True, False],
        ],
        dtype=bool,
    )
    sys_obj = make_scripted_system(presence, n_bulk=40, box=40.0, inside_r=2.5, outside_min=8.0, dt=1.0, seed=5)
    gro, xtc = sys_obj.write(str(d), "scripted", "xtc")
    return gro, xtc, presence


@pytest.fixture(scope="session")
def brownian_files(tmp_path_factory) -> Tuple[str, str]:
    from engine.synthetic import make_brownian_system

    d = tmp_path_factory.mktemp("e2e_brownian")
    sys_obj = make_brownian_system(n_waters=400, n_frames=400, box=30.0, diffusion=0.25, dt=0.5, seed=5)
    return sys_obj.write(str(d), "brownian", "xtc")


@pytest.fixture(scope="session")
def straddling_files(tmp_path_factory) -> Tuple[str, str]:
    from engine.synthetic import make_straddling_water_system

    d = tmp_path_factory.mktemp("e2e_straddling")
    sys_obj = make_straddling_water_system(box=20.0, n_frames=5, seed=0)
    return sys_obj.write(str(d), "straddling", "xtc")


@pytest.fixture(scope="session")
def large_3000_files(tmp_path_factory) -> Tuple[str, str]:
    d = tmp_path_factory.mktemp("e2e_3000")
    return write_fast_tip3p_system(d, "n3000", n_solute=4, n_waters=30, n_frames=3000, box=24.0, dt=0.5, seed=31)


@pytest.fixture(scope="session")
def large_3001_files(tmp_path_factory) -> Tuple[str, str]:
    d = tmp_path_factory.mktemp("e2e_3001")
    return write_fast_tip3p_system(d, "n3001", n_solute=4, n_waters=30, n_frames=3001, box=24.0, dt=0.5, seed=32)


@pytest.fixture(scope="session")
def large_3500_files(tmp_path_factory) -> Tuple[str, str]:
    d = tmp_path_factory.mktemp("e2e_3500")
    return write_fast_tip3p_system(d, "n3500", n_solute=4, n_waters=30, n_frames=3500, box=24.0, dt=0.5, seed=33)


@pytest.fixture(scope="session")
def large_6000_files(tmp_path_factory) -> Tuple[str, str]:
    d = tmp_path_factory.mktemp("e2e_6000")
    return write_fast_tip3p_system(d, "n6000", n_solute=4, n_waters=30, n_frames=6000, box=24.0, dt=0.5, seed=34)


@pytest.fixture(scope="session")
def large_synthetic_files(tmp_path_factory) -> Tuple[str, str]:
    """Portable large trajectory: 3,600 frames x 8,500 TIP3P waters + 14 solute atoms = 25,514 atoms."""
    d = tmp_path_factory.mktemp("e2e_large_synthetic")
    return write_fast_tip3p_system(
        d, "large_synthetic", n_solute=14, n_waters=8500, n_frames=3600, box=65.0, dt=0.5, seed=7
    )


@pytest.fixture(scope="session")
def bench_cache_dir(tmp_path_factory) -> Path:
    return tmp_path_factory.mktemp("e2e_bench_cache")


@pytest.fixture(scope="session")
def solute_20000_files(tmp_path_factory) -> Tuple[str, str]:
    d = tmp_path_factory.mktemp("e2e_sol20000")
    return write_fast_tip3p_system(
        d,
        "s20000",
        n_solute=20000,
        n_waters=30,
        n_frames=3,
        box=60.0,
        dt=0.5,
        seed=41,
        cluster_waters_near_center=True,
    )


@pytest.fixture(scope="session")
def solute_20001_files(tmp_path_factory) -> Tuple[str, str]:
    d = tmp_path_factory.mktemp("e2e_sol20001")
    return write_fast_tip3p_system(d, "s20001", n_solute=20001, n_waters=30, n_frames=3, box=60.0, dt=0.5, seed=42)


@pytest.fixture(scope="session")
def solute_22000_files(tmp_path_factory) -> Tuple[str, str]:
    d = tmp_path_factory.mktemp("e2e_sol22000")
    return write_fast_tip3p_system(d, "s22000", n_solute=22000, n_waters=50, n_frames=3, box=60.0, dt=0.5, seed=43)


@pytest.fixture(scope="session")
def dense_solvent_4500_files(tmp_path_factory) -> Tuple[str, str]:
    d = tmp_path_factory.mktemp("e2e_solv4500")
    return write_fast_tip3p_system(
        d,
        "dense4500",
        n_solute=1,
        n_waters=4500,
        n_frames=3,
        box=60.0,
        dt=0.5,
        seed=44,
        cluster_waters_near_center=True,
    )


@pytest.fixture(scope="session")
def xyz_trajectory_files(tmp_path_factory) -> Tuple[str, str]:
    d = tmp_path_factory.mktemp("e2e_xyz")
    return write_no_pbc_no_ts_system(d, "no_box_no_ts", n_waters=30, n_frames=25, box=24.0, seed=19)


# ---------------------------------------------------------------------------------------------------- bulletproof Qt window fixture
def _stop_all_timers(win) -> None:
    for attr in ("_preview_timer",):
        t = getattr(win, attr, None)
        if t is not None:
            try:
                t.stop()
            except RuntimeError:
                pass
    try:
        for timer in win.findChildren(QtCore.QTimer):
            try:
                timer.stop()
            except RuntimeError:
                pass
    except RuntimeError:
        pass


def _safe_teardown_window(win) -> None:
    try:
        if getattr(win, "_e2e_torn_down", False):
            return
        win._e2e_torn_down = True
    except RuntimeError:
        return

    app = QtWidgets.QApplication.instance()
    _stop_all_timers(win)
    try:
        sess = getattr(win, "session", None)
    except RuntimeError:
        sess = None
    if sess is not None:
        if getattr(sess, "loading", False):
            try:
                sess.cancel_load()
            except Exception:
                pass
        if getattr(sess, "running", False):
            try:
                sess.cancel_run()
            except Exception:
                pass
            deadline = time.monotonic() + 15.0
            while getattr(sess, "running", False) and time.monotonic() < deadline:
                if app is not None:
                    app.processEvents()
                time.sleep(0.02)
        for runner_name in ("runner", "tasks"):
            runner = getattr(sess, runner_name, None)
            if runner is not None and getattr(runner, "running", False):
                try:
                    runner.cancel()
                except Exception:
                    pass
                th = getattr(runner, "thread", None)
                if th is not None:
                    th.quit()
                    th.wait(5000)

    # Guard against WorkbenchWindow.closeEvent modal QMessageBox if session.running stayed True
    orig_question = QtWidgets.QMessageBox.question
    try:
        if sess is not None and getattr(sess, "running", False):
            QtWidgets.QMessageBox.question = staticmethod(  # type: ignore[assignment]
                lambda *_a, **_k: QtWidgets.QMessageBox.StandardButton.Yes
            )
        if sess is not None:
            try:
                sess.shutdown()
            except Exception:
                pass
        try:
            win.close()
        except Exception:
            pass
    finally:
        QtWidgets.QMessageBox.question = orig_question  # type: ignore[assignment]
        if app is not None:
            app.processEvents()


def create_window(qtbot, demo_dir: Path | str, *, width: int = 1366, height: int = 768):
    from app.workbench.theme import Theme
    from app.workbench.window import WorkbenchWindow

    th = Theme.instance()
    th.mode, th.reduce_motion = "dark", True
    app = QtWidgets.QApplication.instance()
    if app is not None:
        th.apply(app)
    win = WorkbenchWindow(demo_dir=str(demo_dir))
    qtbot.addWidget(win, before_close_func=_safe_teardown_window)
    win.resize(width, height)
    win.show()
    if app is not None:
        app.setActiveWindow(win)
        app.processEvents()
    return win


@pytest.fixture
def window(qtbot, tmp_path):
    win = create_window(qtbot, tmp_path / "demo_cache")
    try:
        yield win
    finally:
        _safe_teardown_window(win)


@pytest.fixture
def loaded(qtbot, window, demo_files):
    return load_inputs(qtbot, window, demo_files[0], demo_files[1])


# ---------------------------------------------------------------------------------------------------- opaque-box helpers
def load_inputs(qtbot, win, topo: str, traj: str | None = None, timeout: int = 30000):
    with qtbot.waitSignal(win.session.summaryReady, timeout=timeout):
        win.session.open_inputs(topo, traj)
    qtbot.waitUntil(lambda: win.session.selection_ok is not None, timeout=15000)
    return win


def run_analysis(qtbot, win, timeout: int = 120000):
    s = win.session
    assert s.can_run(), (
        f"Cannot start analysis: issues={[(i.level, i.code, i.message) for i in s.issues()]}, "
        f"selection_ok={s.selection_ok}"
    )
    failures: list[str] = []
    cancelled: list[bool] = []
    done: list[object] = []

    def _on_fail(msg: str) -> None:
        failures.append(msg)

    def _on_cancel() -> None:
        cancelled.append(True)

    def _on_done(res: object) -> None:
        done.append(res)

    s.runFailed.connect(_on_fail)
    s.runCancelled.connect(_on_cancel)
    s.resultReady.connect(_on_done)
    try:
        s.start_run()
        qtbot.waitUntil(lambda: bool(done or failures or cancelled or not s.running), timeout=timeout)
    finally:
        for sig, fn in ((s.runFailed, _on_fail), (s.runCancelled, _on_cancel), (s.resultReady, _on_done)):
            try:
                sig.disconnect(fn)
            except Exception:
                pass
    assert not failures, f"Analysis run failed unexpectedly: {failures}"
    assert not cancelled, "Analysis run was cancelled unexpectedly"
    assert done, "Analysis run finished without emitting resultReady"
    return s.result


def run_cli(*args: str, timeout: int = 300, env_extra: dict | None = None) -> subprocess.CompletedProcess:
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join([str(ROOT), str(ROOT / "src"), env.get("PYTHONPATH", "")])
    if env_extra:
        env.update(env_extra)
    return subprocess.run(
        [sys.executable, str(ROOT / "cli" / "sozlab_cli.py"), *args],
        capture_output=True,
        text=True,
        env=env,
        timeout=timeout,
    )


def run_bench(*args: str, timeout: int = 240, env_extra: dict | None = None) -> subprocess.CompletedProcess:
    assert BENCH_SCRIPT.is_file(), f"Missing benchmark harness: {BENCH_SCRIPT}"
    env = dict(os.environ)
    env.setdefault("QT_QPA_PLATFORM", "offscreen")
    if env_extra:
        env.update(env_extra)
    return subprocess.run(
        [sys.executable, str(BENCH_SCRIPT), *args],
        capture_output=True,
        text=True,
        env=env,
        timeout=timeout,
    )


def wait_until(qtbot, pred: Callable[[], bool], timeout: int = 10000) -> None:
    qtbot.waitUntil(pred, timeout=timeout)
