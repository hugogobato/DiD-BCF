# Final paper results: guide and schema reference

Use the completed results in `simulation_studies/results/aggregated/` and `empirical_application/results/`. Paths are relative to the Git repository root, the directory containing this file. A public checkout need not contain `../JBES_Submission/` to inspect, analyze, or re-plot these CSVs.

## Start here

| Purpose | Directory or file |
|---|---|
| Combined final simulation metrics and benchmark comparisons | [`simulation_studies/results/aggregated/`](simulation_studies/results/aggregated/) |
| Cell-level benchmark summaries by scenario and degree | [`simulation_studies/results/benchmark_cell_metrics/`](simulation_studies/results/benchmark_cell_metrics/) |
| TWFE and Goodman–Bacon decomposition outputs | [`simulation_studies/results/twfe_and_goodman_bacon/`](simulation_studies/results/twfe_and_goodman_bacon/) |
| Current minimum-wage (`mpdta`) application results & tables | [`empirical_application/results/`](empirical_application/results/), [`empirical_application/tables/`](empirical_application/tables/) |
| Paper figure and LaTeX table builders | [`simulation_studies/analysis/`](simulation_studies/analysis/) |
| Ready-made vector figures and LaTeX table fragments | [`simulation_studies/results/figures/`](simulation_studies/results/figures/), [`tables/`](simulation_studies/results/tables/) |
| Source, completeness, and numerical audits | [Main campaign analysis](simulation_studies/didbcf_campaigns/canonical_sweep_and_staggered_baseline/analysis_returned_20261014/), [non-main campaign analysis](simulation_studies/didbcf_campaigns/pretrend_sensitivity_and_application/analysis_returned_20261026/) |

The simulation CSVs are small enough to load directly in Python or R. No ZIP extraction, MCMC sampling, native compilation, or posterior-array export is needed to reproduce the paper's tables and figures.

## Simulation file dictionary

All files below are located in [`simulation_studies/results/aggregated/`](simulation_studies/results/aggregated/).

| File | Rows | Plotting and analysis use |
|---|---:|---|
| `main_scalar_metrics.csv` | 447 | Final DiD-BCF main-study ATT, cohort-time GATT, and event-time ES metrics, aggregated over replications. Contains only the final estimator. |
| `main_surface_metrics.csv` | 48 | Final treated CATT surface accuracy and pointwise interval metrics. One row per main simulation cell. |
| `metrics_all.csv` | 6,604 | Final DiD-BCF scalar metrics alongside retained benchmark and historical comparator rows. Filter `method`, `result_origin`, `setting`, `linearity_degree`, `N`, and target explicitly. |
| `surface_all.csv` | 592 | CATT surface comparisons across estimators. Some retained comparator cells do not have a final DiD-BCF counterpart. |
| `main_per_replication.csv` | 52,500 | Posterior summaries and realized truth for each main fit and scalar target, plus per-fit surface summaries. Useful for error distributions and Monte Carlo uncertainty. |
| `nonmain_per_replication.csv` | 172,378 | Diagnostic, pretrend-impact, prior-sensitivity, and application summaries. Keep `phase`, `spec`, and prior rate separate. |
| `nonmain_scalar_metrics.csv` | 888 | Separate aggregated diagnostic, pretrend-impact, and sensitivity metrics; rate-1 sensitivity anchors are supplied separately in `prior_sensitivity.csv`. |
| `nonmain_surface_metrics.csv` | 32 | Pretrend-impact and prior-sensitivity CATT surface metrics. |
| `pretrend_summary.csv` | 180 | Size and power of slope, subgroup-contrast, and any-lead diagnostics; includes all benchmark comparators and the 16,000-fit DoubleML subgroup completion. |
| `pretrend_profiles.csv` | 120 | Average lead estimates versus truth. `empirical_sd_error` is the across-replication standard deviation of estimation error. |
| `prior_sensitivity.csv` | 162 | Noise-prior rates 0.1, 1, and 10, with rate-1 anchors from the completed main study. |
| `prior_sensitivity_paired.csv` | 24 | Paired RMSE ratios and bias differences against rate 1, with fixed-seed 5,000-resample bootstrap intervals. |
| `sqrtn_all.csv` | 1,026 | Summaries of scaled scalar estimation error ($\sqrt{n}$-scaled) for sample-size figures. Do not interpret a stable curve alone as proof of a central limit theorem. |
| `coverage_grid.csv` | 712 | Method/cell availability and replication counts, not posterior interval coverage rates. |
| `provenance.json` | JSON | Source identities, counts, and SHA-256 checksums for this overlay. |

> **Note on `provenance.json`**: Five Goodman–Bacon / TWFE CSVs (`goodman_bacon_*_D_contamination.csv` and `twfe_event_study_D_contamination.csv`) remain inside `results/aggregated/` because their SHA-256 digests are recorded in `provenance.json`. The canonical renamed copies for all TWFE and Goodman–Bacon outputs reside in [`simulation_studies/results/twfe_and_goodman_bacon/`](simulation_studies/results/twfe_and_goodman_bacon/).

## Scenario `setting` keys vs. manuscript names

To preserve exact SHA-256 compatibility with sealed manifests, the internal `setting` column inside `metrics_all.csv`, `pretrend_summary.csv`, etc. retains the short keys listed in the [manuscript-to-repository crosswalk](README.md#manuscript-dgp-naming-vs-repository-files) (`B1_baseline` = `canonical_baseline`, `B1_strong_confounder` = `canonical_strong_confounder`, `B1_serial_corr` = `canonical_serial_correlation`, `B1_selection_obs` = `canonical_selection_observables`, `B1_null` = `sharp_null`, `B2_sweep` = `sample_size_sweep_iid`, `B2_sweep_serial` = `sample_size_sweep_ar1`, `D_staggered` = `staggered_baseline_dynamics`, `D_contamination` = `staggered_amplified_dynamics`, `PT_*` = `pretrend_*`).

## Select the estimator and target correctly

In these result files, `method="plain"` is the final structured DiD-BCF with the repaired native engine and proper $\mathrm{IG}(2,1)$ variance prior. The name is a retained storage label; display it as **DiD-BCF**. Main scalar rows have `result_origin="repaired_main_20261014"`; pretrend-impact scalar rows have `result_origin="repaired_nonmain_ptimpact_20261026"`. `main_scalar_metrics.csv` is the simplest source if no benchmark comparison is needed.

`method="pretrend"` is the final, separately fitted diagnostic model, with `result_origin="repaired_nonmain_pretrend_20261026"` in `metrics_all.csv`. It is not the treatment-effect estimator. `plain_historical` and `pretrend_historical` are superseded implementations and should appear only in explicitly labeled historical comparisons. `corrected` in the central overlay is an earlier posterior-correction comparator; it does not mean the repaired main sampler.

Other method labels are `twfe` (static TWFE), `twfe_es` (TWFE event-study placebo), `did_dr` (Callaway and Sant'Anna), `did2s` (Gardner), `doubleml` (DoubleML DR-DiD), `synthdid` (Synthetic DiD), and `wang` (grf-DiD). Retained benchmark rows have `result_origin="historical"` because these methods were not rerun with the repaired DiD-BCF engine. Their stored sample sizes and replication counts must remain visible.

Historical **reference-fold** comparators (explicitly separated from the final model) are preserved in [`Old_Simulation_Studies/Posterior_Correction_and_Reference_Fold/theory_calibration/results/`](Old_Simulation_Studies/Posterior_Correction_and_Reference_Fold/theory_calibration/results/). Analysis scripts select `task_estimator="reference_fold_convolution_rf"`, `method="reference_fold_convolution"`, and `point_summary="mean"`. The corresponding pretrend comparator is labeled `reference_fold_pretrend` in legacy diagnostic overlays (gated behind `--include-historical` in [`make_supplement_figures.py`](simulation_studies/analysis/make_supplement_figures.py) and [`make_simulation_tables.py`](simulation_studies/analysis/make_simulation_tables.py)).

The scalar target is identified by both `estimand_type` and `estimand_id`: `ATT/ATT` is the overall treated average, `GATT/g=4_t=4` is a cohort-time treated average, and `ES/k=0` is an event-time treated average. Do not relabel these empirical ATT/GATT/CATT metrics as population ATE/GATE/CATE without specifying the additional target/transport assumptions. CATT surface metrics average over treated observations; they live in `surface_all.csv` / `main_surface_metrics.csv`.

The main final grid has 48 cells and 5,100 fits: 100 replications per cell, except 200 in each of the three sharp-null cells. Final main sample sizes are 50, 100, 200, 400, and 800. Historical benchmark rows also include other cells, including `N=1600`, for which no final main DiD-BCF fit exists. Never extend the final DiD-BCF curve using an older DiD-BCF row.

## Metric and uncertainty conventions

`bias` is the mean of estimate minus each replication's realized truth. `rmse`, `mae`, `emp_sd`, `avg_post_sd`, `sd_ratio`, `cover90`, `cover95`, `len90`, `len95`, and `reject05` have their literal meanings; `sd_ratio` is average posterior SD divided by empirical estimate SD. `mape` can be missing or unstable for zero or near-zero effects. Missing values are not zeros.

In final scalar rows, `mcse_bias` is based on the standard deviation of replication-level estimation errors, divided by the square root of their count. `legacy_mcse_bias_estimate_sd` retains the older estimate-SD convention for comparison. `cover95_count`, `cover95_n`, and `cover95_wilson95_lower/upper` provide counts and Wilson intervals for coverage. A single posterior credible interval, Monte Carlo uncertainty across simulation replications, and a bootstrap interval for an RMSE ratio are distinct quantities.

The surface columns `surf_rmse_mean`, `surf_cover95_mean`, and `surf_len95_mean` evaluate each fit's treated-observation surface first and then average across fits. Their `_sd` columns measure across-fit dispersion, not posterior SDs.

For final pretrend rows, `slope_detect` and `subgroup_detect` are rejection rates using the stored smaller posterior sign tail, with rejection at `p_bayes < 0.025` (`Slope` rule and `X1` high-minus-low subgroup contrast rule). `anyk_detect` for final DiD-BCF is the Bonferroni any-lead rule (`PRE/any_bonf`); per-replication `PRE/any` supplies the unadjusted rule. In `pretrend_profiles.csv`, the mean estimate is `mean_true + bias`, and `empirical_sd_error` shows replication dispersion (200 replications per cell, except TWFE degree-3 `PT_violation_het20` which has 150 available replications and Callaway–Sant'Anna contrast cells noted in Tables S13–S14).

## Application files and filters

These files live in [`empirical_application/results/`](empirical_application/results/), with formatted LaTeX tables (`tab_application_estimates.tex`, `tab_application_prior_sensitivity.tex`, `tab_application_pretrend.tex`) in [`empirical_application/tables/`](empirical_application/tables/).

| File | Use |
|---|---|
| `application_primary_estimates.csv` | Eight primary group rows at rate 1 and seed bundle 0: four with unit random intercepts and four without. |
| `application_gates_rep0.csv` | Group posterior means and intervals for all three prior rates, both model specifications, bundle 0. |
| `application_gates_rep1.csv`, `application_gates_rep2.csv` | Same-panel computational repetitions for stability checks. |
| `application_contrasts_rep0.csv` | Pairwise population-group differences with posterior SD and intervals, all rates and both specifications. |
| `application_catt_rep0.csv` | County-year fitted-effect summaries, all three rates and both specifications. Filter before plotting. |
| `application_pretrend_diagnostics.csv` | Diagnostic posterior summaries for all nine rate/bundle combinations. |
| `application_bundle_rep*.json` | Compact seed-specific summaries and provenance. |

The primary specification is `spec="structured_rfx_unit"`, `sigma2_rate=1`, `rep=0`; the no-unit-intercept comparison is `spec="structured"`. The primary overall estimate is `-4.724160%`, with 95% posterior interval `[-7.329008%, -2.032059%]`, over 291 treated county-year observations (191 counties). Filter `application_catt_rep0.csv` to a single `(spec, sigma2_rate)` pair (291 rows) before plotting; never pool all 1,746 rows into one distribution.

## Minimal loading example

Run from the repository root:

```python
from pathlib import Path
import pandas as pd

sim = Path("simulation_studies/results/aggregated")
app = Path("empirical_application/results")

main = pd.read_csv(sim / "main_scalar_metrics.csv")
att = main.query("estimand_type == 'ATT' and estimand_id == 'ATT'")
iid_sweep = att.query("setting == 'B2_sweep'").sort_values(
    ["linearity_degree", "N"]
)

comparison = pd.read_csv(sim / "metrics_all.csv")
comparison = comparison[
    comparison["method"].isin(["plain", "twfe", "did_dr", "did2s",
                               "doubleml", "synthdid", "wang"])
    & comparison["estimand_type"].eq("ATT")
    & comparison["estimand_id"].eq("ATT")
    & comparison["setting"].eq("B2_sweep")
    & comparison["N"].isin(iid_sweep["N"].unique())
]

pretrend = pd.read_csv(sim / "pretrend_summary.csv")
pretrend = pretrend[pretrend["method"].isin(["pretrend", "twfe_es"])]
prior = pd.read_csv(sim / "prior_sensitivity.csv")
prior_att = prior.query("estimand_type == 'ATT' and estimand_id == 'ATT'")

primary = pd.read_csv(app / "application_primary_estimates.csv")
primary = primary.query("spec == 'structured_rfx_unit'")
catt = pd.read_csv(app / "application_catt_rep0.csv")
catt = catt.query("spec == 'structured_rfx_unit' and sigma2_rate == 1")
assert len(catt) == 291
```


## Revision Additions (Unified 9-Method Benchmarks & MPDTA Shrinkage Sensitivity)

- **Chib & Shimizu (2025/2026) BDID benchmark (8,700 fits)**: Implemented in [`simulation_studies/benchmarks/chib_shimizu_bdid/bdid.py`](simulation_studies/benchmarks/chib_shimizu_bdid/bdid.py) and executed across canonical/staggered designs (`run_bdid_benchmarks.py`, 1,500 + 200 $(X_1,X_4)$ check fits), sample-size sweeps & sharp null (`run_bdid_sweep_and_null.py`, 3,000 fits), and all 10 pre-trend diagnostic designs at $d \in \{1,3\}$ (`run_bdid_pretrend.py`, 4,000 fits with $\mathrm{prePT}=0$ and $G=2$ on $X_1$). Combined outputs reside in `simulation_studies/benchmarks/chib_shimizu_bdid/results/` (`bdid_all_scalar_metrics.csv`, `bdid_all_surface_metrics.csv`, `bdid_pretrend_summary.csv`).
- **LongBet (Wang, Martinez & Hahn 2024) benchmark (2,900 fits)**: Executed via the official `google/longbet` R package (`run_longbet_worker.R` / `run_longbet_benchmarks.py`, merged via `merge_all_longbet_results.py`) across canonical and staggered designs (1,500 fits), IID & AR(1) sample-size sweeps ($N \in \{50,100,400,800\}$, $d=1$, 800 fits), and sharp-null designs ($N=200$, $d \in \{1,2,3\}$, $R=200$, 600 fits). Combined outputs reside in `simulation_studies/benchmarks/longbet/results/` (`longbet_all_scalar_metrics.csv`, `longbet_all_surface_metrics.csv`). LongBet is marked `NA` in pre-trend tables because sequential ignorability structurally fixes pre-treatment effects to zero.
- **Unified 9-method figures and tables**: All analysis scripts in `simulation_studies/analysis/` (`make_main_figures.py`, `make_supplement_figures.py`, `make_simulation_tables.py`, `make_pretrend_and_sensitivity_assets.py`) append the BDID and LongBet summary CSVs in memory without modifying the sealed SHA-256 CSVs in `results/aggregated/`.
- **MPDTA DiD-BCF effect-forest shrinkage sensitivity**: Generated by [`empirical_application/run_effect_prior_and_chib_shimizu_comparison.py`](empirical_application/run_effect_prior_and_chib_shimizu_comparison.py) and [`empirical_application/make_revised_application_assets.py`](empirical_application/make_revised_application_assets.py), producing `fig_mpdta_prior_sensitivity.pdf`, `tab_application_effect_prior_sensitivity.tex`, and `tab_application_cohort_stratum_didbcf.tex` (DiD-BCF-only sensitivity tables and figure without vertical rules).
