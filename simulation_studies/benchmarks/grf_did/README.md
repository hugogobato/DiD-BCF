# grf-DiD (Wang 2022) Colab Benchmark

A **CATT-capable** competitor evaluated on the *same seeded panels* as DiD-BCF and exported in the shared summary schema (`method="wang"`), scored by `did_bcf_revision.metrics.compute_metrics` and `surface_metrics` side by side with DiD-BCF and the other benchmarks.

Each notebook is self-contained per scenario (mirroring [`../doubleml/`](../doubleml/)). Upload a single notebook to Colab and **Run all**: it installs R + `grf`, regenerates the seeded panels, runs the estimator, and exports the decomposed and CATT-surface metric tables (`grf_did_results_<slug>.zip`).

> **Naming update**: Notebooks and result archives were renamed from the earlier internal prefix `CFFE_Wang_*` to `grf_did_<slug>` to align with manuscript naming. See [`../r_estimators/`](../r_estimators/) for the underlying R scripts (`wang_grf.R`, `wang_pretrend.R`).

## Notebook inventory

| Notebooks | Manuscript scenario |
|---|---|
| `grf_did_canonical_{baseline,selection_observables,serial_correlation,strong_confounder}.ipynb`, `grf_did_sharp_null.ipynb` | Canonical designs & sharp null (5) |
| `grf_did_sample_size_sweep_iid_n{50,100,200,400,800,1600}.ipynb` | Sample-size sweep: independent errors (6) |
| `grf_did_sample_size_sweep_ar1_n{50,100,200,400,800,1600}.ipynb` | Sample-size sweep: AR(1) errors (6) |
| `grf_did_staggered_{baseline,amplified}_dynamics.ipynb` | Staggered adoption designs (2) |
| `grf_did_pretrend_*.ipynb` | Pre-trend diagnostic placebos across all 10 PT designs (`wang_pretrend.R`) |
| [`batch_notebooks/`](batch_notebooks/) | Batched pre-trend & degree execution runners and `batch_health_report.json` |

Previously dropped exploratory notebooks (`ramp_nt05`–`ramp_nt40`) are preserved in [`../../../Old_Simulation_Studies/Dropped_Scenarios/grf_did/`](../../../Old_Simulation_Studies/Dropped_Scenarios/grf_did/).

## The method

**grf-DiD (Wang, 2022)** (`method="wang"`): First-differences outcomes against the last pre-treatment period, then fits a `grf::causal_forest` per cohort-period cell `(g, t)` with never-treated controls. Per-observation `tau_hat(X)` with infinitesimal jackknife variance estimates yield both a CATT surface and `average_treatment_effect` $\mathrm{GATT}(g,t)$.

### Pre-trend placebo variant (`wang_pretrend.R`)

`grf_did_pretrend_*.ipynb` runs the same differencing recipe substituting pre-treatment periods for post-treatment periods to estimate $\Delta(k)$ in `did_bcf_revision.pretrend`.

## Why CFFE is not included

1. **The original CFFE R package does not build.** Upstream `MACKattenberg/cffe` omits the modified grf C++ `core/` implementation (`fe_trainer`, FE-aware `Data`, FE splits), ships broken stub symlinks in `grf/src/*`, and fails compilation in its own committed build log.
2. **Python `causalfe` diverges from Kattenberg et al.** It omits `grf` local-centering / R-learner orthogonalization, uses exact-greedy splits instead of gradient-based splitting, and uses a heuristic variance inflation factor rather than infinitesimal jackknife variance, yielding a time-invariant pooled forest.

Accordingly, the benchmark evaluates faithful `grf::causal_forest`-based grf-DiD (`wang`).

## Outputs

Per scenario $\times$ linearity degree, saved metrics use the shared summary schema (`summaries_wang_<scenario>_lin_<d>.csv`) and fold into [`../../results/benchmark_cell_metrics/`](../../results/benchmark_cell_metrics/) via [`../../benchmark_metrics.py`](../../benchmark_metrics.py).
