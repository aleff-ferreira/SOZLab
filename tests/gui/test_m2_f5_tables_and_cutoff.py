"""M2 F5 tests: lazy/vectorized Tables tab, bounded column sizing, and CutoffGuide scene-item leak fix."""
from __future__ import annotations

import time
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from PyQt6 import QtCore, QtWidgets

from app.workbench.charts import CutoffGuide, TableChart
from app.workbench.panels_results import ResultsPanel
from app.workbench.session import Session

pytestmark = pytest.mark.gui


def _make_26k_result(*, with_visits: bool = True):
    n_sol = 26_496
    rng = np.random.default_rng(42)
    res_time = rng.uniform(1.0, 250.0, size=n_sol)
    res_time[::5] = np.nan  # 20% NaN
    per_solvent = pd.DataFrame({
        "solvent_id": np.arange(n_sol, dtype=np.int64),
        "resname": np.where(np.arange(n_sol) % 2 == 0, "SOL", "WAT"),
        "resid": np.arange(1, n_sol + 1, dtype=np.int64),
        "occupancy_pct": rng.uniform(0.0, 100.0, size=n_sol),
        "frames_present": rng.integers(0, 100, size=n_sol),
        "n_visits": rng.integers(0, 15, size=n_sol),
        "n_visits_complete": rng.integers(0, 10, size=n_sol),
        "mean_res_time_cont_complete": res_time,
        "max_res_time_cont": rng.uniform(0.0, 300.0, size=n_sol),
        "time_in_zone": rng.uniform(0.0, 500.0, size=n_sol),
        "entries": rng.integers(0, 20, size=n_sol),
    })
    per_frame = pd.DataFrame({
        "frame": np.arange(20, dtype=np.int64),
        "time": np.arange(20, dtype=float) * 2.0,
        "n_solvent": rng.integers(1, 10, size=20),
        "entries": rng.integers(0, 3, size=20),
        "exits": rng.integers(0, 3, size=20),
    })
    survival = pd.DataFrame({
        "tau": np.arange(10, dtype=float) * 2.0,
        "S_continuous": np.linspace(1.0, 0.1, 10),
        "S_intermittent": np.linspace(1.0, 0.2, 10),
        "origins_continuous": np.full(10, 50, dtype=int),
        "origins_intermittent": np.full(10, 50, dtype=int),
    })
    visits = (
        pd.DataFrame({
            "solvent_id": [0, 1, 2],
            "start_frame": [0, 2, 4],
            "end_frame": [5, 7, 9],
            "duration": [10.0, 10.0, 10.0],
        })
        if with_visits
        else None
    )
    summary = {
        "mean_n_solvent": 4.2,
        "median_n_solvent": 4.0,
        "max_n_solvent": 9,
        "occupancy_fraction": 1.0,
        "entry_rate_per_time": 0.5,
        "n_frames": 20,
        "dt": 2.0,
        "time_unit": "ps",
        "uncertainty": {
            "mean_n_solvent": {"se": 0.2},
            "occupancy_fraction": {"se": 0.01},
            "tau_survival_integral": {"se": 0.5},
            "entry_rate_per_time": {"se": 0.05},
        },
        "residence": {
            "continuous": {
                "tau_survival_integral": 6.5,
                "tau_survival_fit": 6.1,
                "tau_survival_fit_r2": 0.98,
                "km_restricted_mean": 6.3,
                "km_median": 5.0,
                "n_visits": 3,
                "n_visits_complete": 3,
                "fraction_censored": 0.0,
                "mean_visit_duration_complete": 10.0,
                "tau_survival_integral_converged": True,
            }
        },
        "gap_tolerance_time": 0.0,
        "stride_sensitivity": [],
    }
    soz_res = SimpleNamespace(
        summary=summary,
        per_frame=per_frame,
        per_solvent=per_solvent,
        visits=visits,
        survival=survival,
        stride_sensitivity=[],
    )
    return SimpleNamespace(
        complete=True,
        soz_results={"Zone": soz_res},
        density_results={},
        qc_summary={"trust": [], "timing": {"trusted": True, "source": "trajectory"}, "frames_analysed": 20, "total_frames": 20},
        warnings=[],
        provenance={"run_id": "test1234", "config_sha256": "abcd1234"},
    )


def test_lazy_tables_tab_deferred_until_active_and_clears(qtbot):
    s = Session()
    try:
        panel = ResultsPanel(s)
        qtbot.addWidget(panel)

        res = _make_26k_result(with_visits=True)
        s.result = res
        s._run_signature = s.signature()

        assert panel.tabbar.currentIndex() == 0
        panel.set_result(res)
        QtWidgets.QApplication.processEvents()
        # Deferred while on Occupancy tab
        assert panel.table.model.rowCount() == 0
        assert panel._table_dirty is True

        # Switching to Tables tab populates all 26,496 rows quickly
        t0 = time.perf_counter()
        panel.tabbar.setCurrentIndex(panel._tables_tab_idx)
        QtWidgets.QApplication.processEvents()
        elapsed = time.perf_counter() - t0
        assert panel.table.model.rowCount() == 26_496
        assert panel._table_dirty is False
        assert elapsed < 0.75, f"Lazy Tables tab switch took {elapsed:.3f}s"

        # clear() empties the table cleanly
        panel.clear()
        QtWidgets.QApplication.processEvents()
        assert panel.table.model.rowCount() == 0
        assert panel._table_dirty is False
    finally:
        s.shutdown()


def test_visits_mode_with_none_visits_does_not_fallback_to_solvent(qtbot):
    s = Session()
    try:
        panel = ResultsPanel(s)
        qtbot.addWidget(panel)

        res = _make_26k_result(with_visits=False)
        s.result = res
        s._run_signature = s.signature()
        panel.tabbar.setCurrentIndex(panel._tables_tab_idx)
        panel.set_result(res)
        panel.table_mode.set_value("visits")
        QtWidgets.QApplication.processEvents()
        assert panel.table.model.rowCount() == 0
    finally:
        s.shutdown()


def test_table_vectorized_sort_26496_rows_nan_last_filter_and_row_activated(qtbot):
    chart = TableChart("Filter…")
    qtbot.addWidget(chart)
    res = _make_26k_result(with_visits=True)
    df = res.soz_results["Zone"].per_solvent

    t0 = time.perf_counter()
    chart.set_frame(df)
    QtWidgets.QApplication.processEvents()
    assert time.perf_counter() - t0 < 0.5
    assert chart.model.rowCount() == 26_496

    col_nan = list(df.columns).index("mean_res_time_cont_complete")
    # Descending sort: finite values descending, NaNs last
    t1 = time.perf_counter()
    chart.view.sortByColumn(col_nan, QtCore.Qt.SortOrder.DescendingOrder)
    QtWidgets.QApplication.processEvents()
    sort_elapsed = time.perf_counter() - t1
    assert sort_elapsed < 0.35, f"Vectorized sort took {sort_elapsed:.3f}s"
    col_sorted = chart.model._df["mean_res_time_cont_complete"].to_numpy()
    n_finite = int(np.isfinite(col_sorted).sum())
    assert np.isfinite(col_sorted[:n_finite]).all()
    assert np.isnan(col_sorted[n_finite:]).all()
    assert col_sorted[0] >= col_sorted[n_finite - 1]

    # Ascending sort: finite values ascending, NaNs still last
    chart.view.sortByColumn(col_nan, QtCore.Qt.SortOrder.AscendingOrder)
    QtWidgets.QApplication.processEvents()
    col_sorted_asc = chart.model._df["mean_res_time_cont_complete"].to_numpy()
    assert np.isfinite(col_sorted_asc[:n_finite]).all()
    assert np.isnan(col_sorted_asc[n_finite:]).all()
    assert col_sorted_asc[0] <= col_sorted_asc[n_finite - 1]

    # Filter + rowActivated maps exact sorted/filtered row
    chart.search.setText("WAT")
    QtWidgets.QApplication.processEvents()
    assert chart.proxy.rowCount() == 26_496 // 2

    activated: list[dict] = []
    chart.rowActivated.connect(activated.append)
    idx0 = chart.proxy.index(0, 0)
    chart.view.clicked.emit(idx0)
    assert len(activated) == 1
    assert activated[0]["resname"] == "WAT"
    expected_id = chart.model._df.iloc[chart.proxy.mapToSource(idx0).row()]["solvent_id"]
    assert activated[0]["solvent_id"] == expected_id


def test_cutoff_guide_zero_scene_item_leak(qtbot):
    guide = CutoffGuide()
    qtbot.addWidget(guide)
    d = np.linspace(1.5, 11.5, 250)
    guide.set_distances(d, 3.5)
    QtWidgets.QApplication.processEvents()
    baseline = len(guide.plot.scene().items())

    for k in range(15):
        guide.set_distances(d + 0.01 * k, 3.5)
        QtWidgets.QApplication.processEvents()
    after = len(guide.plot.scene().items())
    assert after == baseline, f"CutoffGuide leaked items: {baseline} -> {after}"

    # Empty distances also clears right-axis curve without leaking
    guide.set_distances(np.array([1.0]), 3.5)
    guide.set_distances(d, 4.0)
    QtWidgets.QApplication.processEvents()
    assert len(guide.plot.scene().items()) == baseline


def test_cutoff_guide_expands_xrange_for_large_cutoff_without_leak(qtbot):
    guide = CutoffGuide()
    qtbot.addWidget(guide)
    d = np.linspace(1.5, 11.5, 250)
    guide.set_distances(d, 3.5)
    QtWidgets.QApplication.processEvents()
    baseline = len(guide.plot.scene().items())

    for k in range(5):
        guide.set_distances(d + 0.05 * k, 18.5)
        QtWidgets.QApplication.processEvents()

    x_lo, x_hi = guide.plot.viewRange()[0]
    assert x_lo <= 0.0 <= 18.5 <= x_hi, f"18.5 A cutoff hidden outside xRange=({x_lo}, {x_hi})"
    assert float(guide._line.value()) == pytest.approx(18.5)
    assert len(guide.plot.scene().items()) == baseline
