# SOZLab 2.2.0: Workbench Interaction & Trajectory Benchmark

End-to-end GUI interaction, time-to-first-preview, UI responsiveness, cancellation, memory, and scientific-invariant benchmark comparing the clean `2.1.0` baseline (`bae692c`) against the upgraded `2.2.0` Workbench implementation across three trajectories:

1. **`demo`** — 200 frames × 2,714 atoms (`resname LIG`, cutoff 3.5 Å), built-in hydrated ligand system.
2. **`large-synthetic`** — 3,600 frames × 25,514 atoms (`resname LIG`, cutoff 4.0 Å; 8,500 TIP3P waters + 14-atom solute), generated deterministically with `--seed 7`.
3. **`isovitexin`** — 501 frames × 83,499 atoms (`protein and resid 1-10`, cutoff 3.5 Å), real solvated protein production trajectory.

All raw JSON measurements are preserved in [`data/`](data/):
- Baseline (`bae692c`, `2.1.0`): [`workbench_bench_baseline_demo.json`](data/workbench_bench_baseline_demo.json), [`workbench_bench_baseline_large_synthetic.json`](data/workbench_bench_baseline_large_synthetic.json), [`workbench_bench_baseline_isovitexin.json`](data/workbench_bench_baseline_isovitexin.json)
- Upgraded (`2.2.0`): [`workbench_bench_upgraded_demo.json`](data/workbench_bench_upgraded_demo.json), [`workbench_bench_upgraded_large_synthetic.json`](data/workbench_bench_upgraded_large_synthetic.json), [`workbench_bench_upgraded_isovitexin.json`](data/workbench_bench_upgraded_isovitexin.json)

## Host & Environment

- **OS**: `Linux-7.0.0-44-generic-x86_64-with-glibc2.39` (`QT_QPA_PLATFORM=offscreen`, window `1366×800`)
- **CPU**: AMD Ryzen Threadripper 3970X 32-Core Processor (64 logical CPUs)
- **Runtime**: Python `3.12.3`, MDAnalysis `2.9.0`, NumPy `1.26.4`, pandas `2.2.2`, PyQt6 `6.7.1`, pyqtgraph `0.13.7`
- **Window & stride**: `stride_benchmarked = 1` on all datasets (equal-work comparison, `stride_default_after_open = 1`).

## Side-by-Side Raw Measurements

### 1. Time to First Useful Preview & Preview Interaction Latency

| metric | `demo` baseline | `demo` upgraded | `large-synthetic` baseline | `large-synthetic` upgraded | `isovitexin` baseline | `isovitexin` upgraded |
|---|---:|---:|---:|---:|---:|---:|
| `t_summary_s` (s) | 0.1161 | **0.0660** (−43.2%) | 0.8485 | **0.2641** (−68.9%) | 1.8657 | **0.6469** (−65.3%) |
| `t_first_scene_s` (s) | 0.2236 | **0.1412** (−36.9%) | 1.3917 | **0.4602** (−66.9%) | 12.4096 | **2.0364** (−83.6%) |
| `t_first_series_s` (s) | 0.5986 | **0.5318** (−11.2%) | 1.9415 | **1.2799** (−34.1%) | 18.0798 | **5.0845** (−71.9%) |
| `cutoff_change_scene_s` (s) | 0.0378 | 0.0604 | 0.0723 | 0.0748 | 0.2759 | **0.1251** (−54.7%) |
| `cutoff_change_series_s` (s) | 0.3360 | **0.3171** | 0.4826 | **0.4622** | 0.9906 | **0.8899** (−10.2%) |
| `frame_scrub_median_s` (s) | 0.0564 | 0.0606 | 0.0492 | 0.0569 | 0.1646 | **0.1344** (−18.3%) |
| `frame_scrub_p95_s` (s) | 0.0704 | **0.0680** | 0.0888 | **0.0613** (−31.0%) | 0.1836 | **0.1582** (−13.8%) |
| `tables_tab_switch_s` (s) | 0.0186 | 0.0347 | 0.0387 | **0.0230** (−40.6%) | 0.0190 | 0.0337 |
| `tables_mode_switch_s` (s) | 0.8233 | **0.0105** (78.4×) | 5.6153 | **0.0108** (519.9×) | 7.1371 | **0.0118** (604.8×) |

### 2. UI Responsiveness, Cancellation, Execution & Peak Memory

| metric | `demo` baseline | `demo` upgraded | `large-synthetic` baseline | `large-synthetic` upgraded | `isovitexin` baseline | `isovitexin` upgraded |
|---|---:|---:|---:|---:|---:|---:|
| `run_completion_ui_freeze_s` (s) | 1.8168 | **0.0660** (−96.4%) | 5.3037 | **0.0889** (−98.3%) | 10.9438 | **0.0839** (−99.2%) |
| `max_ui_freeze_ms` (ms) | 1881.57 | **112.56** (−94.0%) | 5621.24 | **196.14** (−96.5%) | 11022.80 | **624.19** (−94.3%) |
| `stall_count_gt_50ms` | 8 | **5** | 19 | 22 | 36 | **30** |
| `mid_run_cancel_s` (s) | 0.1124 | 0.1356 | 0.7650 | **0.7568** | 1.7884 | **1.7575** |
| `cancelling_feedback_ms` (ms) | 112.43 | **0.09** (−99.9%) | 764.99 | **0.08** (−99.99%) | 1788.40 | **0.06** (−99.997%) |
| `run_total_s` (s) | 2.4049 | **0.8131** (3.0×) | 11.3290 | **3.8664** (2.9×) | 17.6726 | **8.5460** (2.1×) |
| `run_engine_s` (s) | 0.1796 | 0.2511 | 3.8002 | **2.0296** | 2.7288 | 4.7666 |
| `run_mode` | `serial` | `serial` | `parallel` | `parallel` | `parallel` | `serial` |
| `run_workers_used` | 1 | 1 | 63 | **8** | 21 | **1** |
| `vm_rss_before_mb` (MB) | 243.28 | 240.89 | 240.75 | 241.48 | 240.43 | 241.01 |
| `vm_rss_after_import_mb` (MB) | 248.32 | **246.99** | 274.11 | 275.58 | 339.65 | **330.73** |
| `vm_rss_after_run_mb` (MB) | 263.97 | **261.39** | 346.06 | **342.05** | 466.22 | **444.62** |
| `vm_hwm_mb` (MB) | 264.32 | **261.78** | 346.07 | **342.07** | 467.33 | **451.28** (−16.05 MB) |

### 3. Scientific Invariant Parity

| invariant | `demo` baseline / upgraded | `large-synthetic` baseline / upgraded | `isovitexin` baseline / upgraded |
|---|---|---|---|
| `stride_default_after_open` | `1` / `1` | `1` / `1` | `1` / `1` |
| `no_silent_downsampling_on_open` | `true` / `true` | `true` / `true` | `true` / `true` |
| `cancel_stopped_cleanly` | `true` / `true` | `true` / `true` | `true` / `true` |
| `result_mean_n_solvent` | `12.705` / **`12.705`** | `33.364722` / **`33.364722`** | `76.944112` / **`76.944112`** |
| `result_frames_analysed` | `200` / **`200`** | `3600` / **`3600`** | `501` / **`501`** |

## What Drove the Gains

1. **Single-pass import & scene-first preview scheduling (`services.py`, `session.py`)**: Reuses the opened `mda.Universe` and solvent metadata from `scan_inputs` into `PreviewWorker`, prioritizes the first 3D `request_scene` before `request_curve`/`request_series`, and deduplicates redundant preview tokens. On the 83,499-atom `isovitexin` system, first 3D scene drops from **12.41 s → 2.04 s** (6.1× faster) and first series from **18.08 s → 5.08 s**.
2. **Deferred & vectorized `Tables` tab (`panels_results.py`)**: Defers `_fill_table` until the `Tables` tab is opened and sorts in pandas/NumPy rather than Python `QSortFilterProxyModel.lessThan` with unbounded column resizing. That collapses `run_completion_ui_freeze_s` from **1.82–10.94 s → 0.066–0.089 s** (up to 130× lower freeze) and `tables_mode_switch_s` from **0.82–7.14 s → 0.011–0.012 s** (up to 605× faster).
3. **Bounded worker pool & immediate cancellation feedback (`frames.py`, `density.py`, `session.py`, `widgets.py`)**: Caps `resolve_worker_count(None)` (avoiding the 63-worker spawn storm on `large-synthetic` and 21-worker spawn overhead on `isovitexin`), adds cooperative cancellation (`cancel_event`, `cancel_futures=True`), and emits `runCancelling()` immediately (< **0.1 ms** UI feedback vs. **112–1,788 ms** waiting for the worker thread to unwind).

## Reproduce

```bash
CACHE_DIR="$(mktemp -d)"

# Upgraded (current src/)
for ds in demo large-synthetic isovitexin; do
  QT_QPA_PLATFORM=offscreen python bench/gui/workbench_interaction_bench.py \
    --dataset "$ds" --src-root src --label upgraded --cache-dir "$CACHE_DIR" \
    --out "docs/evidence/data/workbench_bench_upgraded_${ds//-/_}.json"
done

# Baseline (clean bae692c worktree)
git worktree add "$CACHE_DIR/baseline_wt" bae692c
for ds in demo large-synthetic isovitexin; do
  QT_QPA_PLATFORM=offscreen python bench/gui/workbench_interaction_bench.py \
    --dataset "$ds" --src-root "$CACHE_DIR/baseline_wt/src" --label baseline --cache-dir "$CACHE_DIR" \
    --out "docs/evidence/data/workbench_bench_baseline_${ds//-/_}.json"
done
git worktree remove "$CACHE_DIR/baseline_wt"
rm -rf "$CACHE_DIR"
```
