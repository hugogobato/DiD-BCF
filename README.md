# DiD-BCF: Forests for Differences

[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

Official code, simulation benchmarks, empirical application, and reproducible result archives for **Forests for Differences: Beyond Parametric Difference-in-Differences**, by Hugo Gobato Souto and Francisco Louzada Neto ([arXiv:2505.09706](https://doi.org/10.48550/arXiv.2505.09706)).

**Difference-in-Differences Bayesian Causal Forests (DiD-BCF)** is a Bayesian nonparametric estimator for heterogeneous treatment effects in observational panel designs with common or staggered adoption. The outcome conditional mean separates the untreated baseline into a cohort-by-covariate level surface and a calendar-time-by-covariate trend surface, paired with a regularized post-treatment effect forest and optional unit random intercepts:

$$f(g, t, x) = a(g, x) + b(t, x) + \mathbf{1}\{t \ge g\}\,\bigl[\tau_{\mathrm{glb}} + \tau_{\mathrm{forest}}(g, k, x)\bigr], \qquad k = t - g.$$

All **14,327 planned final DiD-BCF fits** (5,100 main simulation fits and 9,227 pre-trend diagnostic, post-treatment violation, noise-prior sensitivity, and minimum-wage application fits), **300 sensitivity fits** under amplified staggered dynamics, **16,000 DoubleML pre-trend subgroup fits**, **1,700 Chib–Shimizu BDID fits** (1,500 main + 200 $(X_1, X_4)$ stratification sensitivity fits), **1,500 official LongBet fits**, **7 `mpdta` effect-forest shrinkage sensitivity & comparator fits**, and all R/Python benchmark suites are complete. Every table and figure in the revised manuscript can be reproduced directly from committed summary files without rerunning MCMC.

---

## Quick navigation

| Objective | Resource |
|---|---|
| Fit `StructuredDiDBCF` to a new panel | [Model usage guide](MODEL_USAGE.md), [`examples/fit_panel.py`](examples/fit_panel.py), [`didbcf_structured/`](didbcf_structured/README.md) |
| Map paper sections, tables, and figures to repo files | [Manuscript-to-repository crosswalk](#manuscript-to-repository-crosswalk) |
| Inspect metrics, estimator labels, and uncertainty rules | [Results guide](RESULTS_GUIDE.md) |
| Explore DGP scenarios, benchmarks, and DiD-BCF campaigns | [Simulation studies guide](simulation_studies/README.md) |
| Inspect the minimum-wage (`mpdta`) empirical application | [Empirical application guide](empirical_application/README.md) |
| Regenerate LaTeX tables and PDF figures | [Simulation results guide](simulation_studies/results/README.md) |
| Review superseded, dropped, and historical experiments | [Archive of prior studies](Old_Simulation_Studies/README.md), [Archive map](EXPERIMENT_ARCHIVE_MAP.md) |

---

## Using the proposed `didbcf_structured` model

### Python interface

After activating the verified repaired engine (see [Model usage guide](MODEL_USAGE.md)), the top-level estimator interface is exposed via [`didbcf_structured/`](didbcf_structured/):

```python
from didbcf_structured import StructuredDiDBCF, structured_estimands

model = StructuredDiDBCF(rfx="none").sample(
    panel,
    covariates=["X1", "X2", "X3", "X4", "X5"],
    effect_modifiers=["X1", "X2"],
    effect_by_cohort=True,
    num_gfr=50,
    num_burnin=0,
    num_mcmc=500,
    keep_every=5,
    num_chains=3,
    seed=0,
)
summary = structured_estimands(model)
```

- **Default priors and architecture**: 125 trees for the cohort-level forest $a(g, x)$, 125 trees for the calendar-trend forest $b(t, x)$, 100 regularized trees for $\tau_{\mathrm{forest}}(g, k, x)$, and an $\mathrm{IG}(2, 1)$ standardized working-error variance prior.
- **Unit random intercepts**: Simulations use `rfx="none"`; the county minimum-wage application uses `rfx="unit"` to absorb persistent unit-level shocks.
- **Pre-trend diagnostic**: An unconstrained auxiliary lead specification $f^{\mathrm{pl}}(g,t,x) = a(g,x) + b(t,x) + \mathbf{1}\{g \in \mathcal{G}\}\lambda_g(x, t-g)$ normalized at $k = -1$ is implemented in [`simulation_studies/did_bcf_revision/pretrend.py`](simulation_studies/did_bcf_revision/pretrend.py).

### Local reproduction setup

The final experiments pair `didbcf_structured` with a pinned native build of the repaired `stochtree` C++ core (`requirements-paper.txt` and `cmake`). Installing an unpatched upstream `stochtree` wheel does not reproduce the paper's exact engine controls. To prepare the isolated native build and score a custom panel CSV locally (tested on Python 3.12–3.14 on Linux):

```sh
python -m pip install -r requirements-paper.txt

python simulation_studies/didbcf_campaigns/pretrend_sensitivity_and_application/helpers/runtime.py prepare \
  --assignment simulation_studies/didbcf_campaigns/pretrend_sensitivity_and_application/assignments/local_application.json \
  --work /tmp/didbcf-native-work \
  --cache /tmp/didbcf-native-cache \
  --out /tmp/didbcf-native-setup

python examples/fit_panel.py \
  --panel /absolute/path/to/panel.csv \
  --setup /tmp/didbcf-native-work/setup_complete.json \
  --covariates X1 X2 X3 X4 X5 \
  --effect-modifiers X1 X2 \
  --rfx none --seed 0 \
  --out /absolute/path/to/didbcf-output
```

See [MODEL_USAGE.md](MODEL_USAGE.md) for input panel schema requirements (`unit_id`, `time`, `cohort`, `D`, `Y`, covariates), test execution, and Colab campaign reproduction.

---

## Manuscript-to-repository crosswalk

Every section, table, and figure in the manuscript (`main.tex` and `supplementary_material.tex`) maps directly to code and committed result assets in this repository.

### Main text

| Manuscript item | Topic | Code and primary inputs | Repository output |
|---|---|---|---|
| **Sections 2–3** | DiD-BCF model, pre-trend diagnostic, theoretical properties | [`didbcf_structured/`](didbcf_structured/), [`pretrend.py`](simulation_studies/did_bcf_revision/pretrend.py) | Library modules and model tests |
| **Section 4** | Simulation design, benchmark models, DGPs, metrics | [`data_generating_processes/`](simulation_studies/data_generating_processes/), [`benchmarks/`](simulation_studies/benchmarks/), [`benchmark_metrics.py`](simulation_studies/benchmark_metrics.py) | 19 DGP definitions and benchmark suites |
| **Figure 1** (Sec. 5.1) | Canonical DiD benchmarks: Pooled ATT RMSE ($d=1,3$) and 95% coverage ($d=1$) | [`make_main_figures.py`](simulation_studies/analysis/make_main_figures.py), [`metrics_all.csv`](simulation_studies/results/aggregated/metrics_all.csv) | [`fig_canonical_benchmarks.pdf`](simulation_studies/results/figures/fig_canonical_benchmarks.pdf) |
| **Figure 2** (Sec. 5.2) | Sample-size scaling of $\mathrm{GATT}(4,4)$ across $n \in \{50, \dots, 800\}$ ($d=1$) | [`make_main_figures.py`](simulation_studies/analysis/make_main_figures.py), [`metrics_all.csv`](simulation_studies/results/aggregated/metrics_all.csv) | [`fig_sweep_main.pdf`](simulation_studies/results/figures/fig_sweep_main.pdf) |
| **Figure 3** (Sec. 5.3) | Staggered adoption: event-study bias, RMSE, and 95% coverage ($d=1$) | [`make_main_figures.py`](simulation_studies/analysis/make_main_figures.py), [`metrics_all.csv`](simulation_studies/results/aggregated/metrics_all.csv) | [`fig_staggered_main.pdf`](simulation_studies/results/figures/fig_staggered_main.pdf) |
| **Figure 4** (Sec. 5.4) | Small-panel scaling and individual $\mathrm{CATT}$ surface RMSE across $n$ and $d$ | [`make_main_figures.py`](simulation_studies/analysis/make_main_figures.py), [`surface_all.csv`](simulation_studies/results/aggregated/surface_all.csv) | [`fig_smalln_main.pdf`](simulation_studies/results/figures/fig_smalln_main.pdf) |
| **Figure 5 & Table 1** (Sec. 5.5) | Head-to-head Bayesian competitor comparison: DiD-BCF vs. Chib–Shimizu BDID and LongBet ($d=1,3$) | [`make_bayesian_competitors_assets.py`](simulation_studies/analysis/make_bayesian_competitors_assets.py), [`chib_shimizu_bdid/results/`](simulation_studies/benchmarks/chib_shimizu_bdid/results/), [`longbet/results/`](simulation_studies/benchmarks/longbet/results/) | [`fig_bayesian_competitors.pdf`](simulation_studies/results/figures/fig_bayesian_competitors.pdf), [`tab_bayesian_competitors.tex`](simulation_studies/results/tables/tab_bayesian_competitors.tex) |
| **Table 2** (Sec. 5.7) | Pre-trend diagnostic rejection rates across methods ($d=1$) | [`make_pretrend_and_sensitivity_assets.py`](simulation_studies/analysis/make_pretrend_and_sensitivity_assets.py), [`pretrend_summary.csv`](simulation_studies/results/aggregated/pretrend_summary.csv) | [`tab_pretrend_main.tex`](simulation_studies/results/tables/tab_pretrend_main.tex) |
| **Section 6, Figure 6** | U.S. county minimum-wage application (`mpdta`), CATT KDE and population terciles | [`integrate_application.py`](simulation_studies/didbcf_campaigns/pretrend_sensitivity_and_application/analysis/integrate_application.py), [`empirical_application/`](empirical_application/) | [`fig_mpdta_gate_kde.pdf`](empirical_application/results/fig_mpdta_gate_kde.pdf) |
| **Section 6.1, Table 3 & Figure 7** | `mpdta` effect-forest shrinkage sensitivity and cohort-2004 reconciliation (DiD-BCF vs. BDID vs. LongBet) | [`run_effect_prior_and_chib_shimizu_comparison.py`](empirical_application/run_effect_prior_and_chib_shimizu_comparison.py), [`make_revised_application_assets.py`](empirical_application/make_revised_application_assets.py) | [`tab_application_effect_prior_and_comparators.tex`](empirical_application/tables/tab_application_effect_prior_and_comparators.tex), [`fig_mpdta_reconciliation.pdf`](empirical_application/results/fig_mpdta_reconciliation.pdf) |

### Supplementary Material

| Supplement item | Topic | Generator / primary source | Repository output |
|---|---|---|---|
| **Sections S1–S5** | Reparameterization, ws-BCF algorithm, benchmarks, metrics, DGP equations | [`didbcf_structured/`](didbcf_structured/), [`data_generating_processes/`](simulation_studies/data_generating_processes/), [`benchmark_metrics.py`](simulation_studies/benchmark_metrics.py) | Simulation scripts and documentation |
| **Tables S1–S2** (Sec. S6.1) | Canonical designs: decomposed Pooled ATT and $\mathrm{GATT}(4,4)$ ($d=1,2,3$) | [`make_simulation_tables.py`](simulation_studies/analysis/make_simulation_tables.py) | [`tab_b1_att.tex`](simulation_studies/results/tables/tab_b1_att.tex), [`tab_b1_gatt.tex`](simulation_studies/results/tables/tab_b1_gatt.tex) |
| **Table S3** (Sec. S6.2) | Sharp-null ($\tau \equiv 0$) bias, dispersion, coverage, and 5% rejection size | [`make_simulation_tables.py`](simulation_studies/analysis/make_simulation_tables.py) | [`tab_null.tex`](simulation_studies/results/tables/tab_null.tex) |
| **Tables S4–S5, Figs. S1–S3** (Sec. S6.3) | Full sample-size sweeps ($d=1,2,3$, IID and AR(1)), $\sqrt{n}$ scaling, spread calibration | [`make_simulation_tables.py`](simulation_studies/analysis/make_simulation_tables.py), [`make_supplement_figures.py`](simulation_studies/analysis/make_supplement_figures.py) | [`tab_sweep.tex`](simulation_studies/results/tables/tab_sweep.tex), [`tab_sweep_deg.tex`](simulation_studies/results/tables/tab_sweep_deg.tex), [`fig_sweep.pdf`](simulation_studies/results/figures/fig_sweep.pdf), [`fig_sqrtn.pdf`](simulation_studies/results/figures/fig_sqrtn.pdf), [`fig_calibration.pdf`](simulation_studies/results/figures/fig_calibration.pdf) |
| **Tables S6–S10, Figs. S4–S6** (Sec. S6.4) | Staggered adoption: ES, GATT summaries & cells, $d=2,3$, Goodman–Bacon weights | [`make_simulation_tables.py`](simulation_studies/analysis/make_simulation_tables.py), [`make_supplement_figures.py`](simulation_studies/analysis/make_supplement_figures.py) | [`tab_staggered*.tex`](simulation_studies/results/tables/), [`tab_bacon.tex`](simulation_studies/results/tables/tab_bacon.tex), [`fig_event_study.pdf`](simulation_studies/results/figures/fig_event_study.pdf), [`fig_es_bias.pdf`](simulation_studies/results/figures/fig_es_bias.pdf), [`fig_es_methods.pdf`](simulation_studies/results/figures/fig_es_methods.pdf) |
| **Tables S11–S12, Fig. S7** (Sec. S6.5) | Small panels ($n=50, 100$) average effects and CATT surface recovery ($d=1$) | [`make_simulation_tables.py`](simulation_studies/analysis/make_simulation_tables.py), [`make_supplement_figures.py`](simulation_studies/analysis/make_supplement_figures.py) | [`tab_smalln.tex`](simulation_studies/results/tables/tab_smalln.tex), [`tab_smalln_surface.tex`](simulation_studies/results/tables/tab_smalln_surface.tex), [`fig_smalln.pdf`](simulation_studies/results/figures/fig_smalln.pdf) |
| **Tables S13–S14, Figs. S8–S9** (Sec. S6.6) | Pre-trend diagnostic full 10-design matrix and lead profiles ($d=1$ and $d=3$) | [`make_pretrend_and_sensitivity_assets.py`](simulation_studies/analysis/make_pretrend_and_sensitivity_assets.py) | [`tab_pretrend.tex`](simulation_studies/results/tables/tab_pretrend.tex), [`tab_pretrend_d3.tex`](simulation_studies/results/tables/tab_pretrend_d3.tex), [`fig_pretrend.pdf`](simulation_studies/results/figures/fig_pretrend.pdf), [`fig_pretrend_d3.pdf`](simulation_studies/results/figures/fig_pretrend_d3.pdf) |
| **Table S15, Fig. S10** (Sec. S6.7) | Simulation working-error prior rate sensitivity ($\beta_\sigma \in \{0.1, 1, 10\}$) | [`make_pretrend_and_sensitivity_assets.py`](simulation_studies/analysis/make_pretrend_and_sensitivity_assets.py) | [`tab_prior_sensitivity.tex`](simulation_studies/results/tables/tab_prior_sensitivity.tex), [`fig_prior_sensitivity.pdf`](simulation_studies/results/figures/fig_prior_sensitivity.pdf) |
| **Tables S16–S20** (Sec. S6.8) | Empirical application (`mpdta`) estimates, variance & effect-forest prior sensitivity, pre-trend diagnostics, and 14-cell cohort-stratum reconciliation | [`integrate_application.py`](simulation_studies/didbcf_campaigns/pretrend_sensitivity_and_application/analysis/integrate_application.py), [`make_revised_application_assets.py`](empirical_application/make_revised_application_assets.py) | [`tab_application_*.tex`](empirical_application/tables/) |
| **Tables S21–S22** (Sec. S6.9) | Full Bayesian competitor benchmarks (BDID & LongBet vs. DiD-BCF across $d \in \{1,2,3\}$ and all 9 staggered cells) | [`make_bayesian_competitors_assets.py`](simulation_studies/analysis/make_bayesian_competitors_assets.py) | [`tab_bayesian_competitors_full.tex`](simulation_studies/results/tables/tab_bayesian_competitors_full.tex), [`tab_bayesian_staggered_cells.tex`](simulation_studies/results/tables/tab_bayesian_staggered_cells.tex) |
| **Table S23, Figs. S11–S12** (Sec. S6.10) | Conditional CATT surface accuracy across canonical designs and sample sizes | [`make_simulation_tables.py`](simulation_studies/analysis/make_simulation_tables.py), [`make_supplement_figures.py`](simulation_studies/analysis/make_supplement_figures.py) | [`tab_surface.tex`](simulation_studies/results/tables/tab_surface.tex), [`fig_surface.pdf`](simulation_studies/results/figures/fig_surface.pdf), [`fig_surface_sweep.pdf`](simulation_studies/results/figures/fig_surface_sweep.pdf) |

---

## Manuscript DGP naming vs. repository files

Active DGP scripts (`simulation_studies/data_generating_processes/`), TWFE notebooks, R estimator suites, DoubleML notebooks, grf-DiD notebooks, and cell metric summaries use human-readable **manuscript scenario slugs**, while aggregated CSV overlays preserve internal `setting` keys (`B1_baseline`, etc.) to maintain SHA-256 compatibility with sealed campaign manifests:

| Manuscript design | Repository slug | Internal `setting` key |
|---|---|---|
| Canonical: Baseline ($n=200$, $\sigma_u=1, c_u=1$) | `canonical_baseline` | `B1_baseline` |
| Canonical: Strong confounding ($\sigma_u=2, c_u=1.5$) | `canonical_strong_confounder` | `B1_strong_confounder` |
| Canonical: AR(1) serial correlation ($\rho=0.6$) | `canonical_serial_correlation` | `B1_serial_corr` |
| Canonical: Selection on observables | `canonical_selection_observables` | `B1_selection_obs` |
| Sharp null ($\tau_{it} \equiv 0$) | `sharp_null` | `B1_null` |
| Sample-size sweep: Independent errors ($n \in \{50,\dots,800\}$) | `sample_size_sweep_iid` | `B2_sweep` |
| Sample-size sweep: AR(1) serial correlation | `sample_size_sweep_ar1` | `B2_sweep_serial` |
| Staggered adoption: Baseline dynamics ($G_i \in \{4,5,6,\infty\}$) | `staggered_baseline_dynamics` | `D_staggered` |
| Staggered adoption: Amplified dynamics sensitivity (300 fits) | `staggered_amplified_dynamics` | `D_contamination` |
| Pre-trend size: Unconditional PT holds | `pretrend_parallel_hold` | `PT_hold` |
| Pre-trend discrimination: Conditional PT holds, unconditional fails | `pretrend_conditional_pt_only` | `PT_conditional` |
| Pre-trend linear group slopes ($\delta \in \{0.05, 0.10, 0.20, 0.40\}$) | `pretrend_group_slope_{005,010,020,040}` | `PT_violation_g{05,10,20,40}` |
| Pre-trend unobserved unit-effect slope ($\lambda = 0.20$) | `pretrend_unit_effect_slope_020` | `PT_violation_a20` |
| Pre-trend cancelling $X_1$ subgroup slopes ($\kappa \in \{\pm 0.10, \pm 0.20, \pm 0.40\}$) | `pretrend_cancelling_het_{010,020,040}` | `PT_violation_het{10,20,40}` |

---

## Repository structure

```text
DiD-BCF/
├── README.md                          # Repository overview & Manuscript-to-Repository Crosswalk
├── MODEL_USAGE.md                     # Local installation, native engine build, panel schema
├── RESULTS_GUIDE.md                   # Schema, estimator labels, and plotting filters
├── EXPERIMENT_ARCHIVE_MAP.md          # Complete history and file provenance of archived phases
├── requirements-paper.txt             # Exact Python dependencies used in final campaigns
├── didbcf_structured/                 # Proposed structured DiD-BCF Python package & unit tests
├── examples/fit_panel.py              # CLI wrapper to run the verified frozen model on a new panel
├── empirical_application/             # MPDTA dataset (mpdta.csv), application outputs, shrinkage sensitivity & tables (S16–S20)
├── simulation_studies/
│   ├── data_generating_processes/     # 19 modular DGP definitions (dgp_<slug>.py)
│   ├── did_bcf_revision/              # Shared config, pre-trend diagnostic, TWFE & runner modules
│   ├── didbcf_campaigns/              # Sealed campaign packages & returned metric archives:
│   │   ├── canonical_sweep_and_staggered_baseline/   # 5,100 main simulation fits
│   │   ├── staggered_amplified_dynamics/             # 300 amplified-staggered sensitivity fits
│   │   └── pretrend_sensitivity_and_application/     # 9,227 diagnostic, sensitivity & app fits
│   ├── benchmarks/                    # Benchmark workflows (twfe/, r_estimators/, doubleml/, grf_did/, chib_shimizu_bdid/, longbet/)
│   ├── analysis/                      # Publication figure/table builders and overlay builders
│   ├── results/                       # Combined CSV overlays, cell metrics, PDFs & LaTeX tables
│   ├── scripts/                       # Simulation orchestration, metric aggregation & scaffolding
│   └── tests/                         # Simulation suite unit & consistency tests
└── Old_Simulation_Studies/            # Transparent archive of superseded, dropped & pilot studies
```

---

## Regenerating manuscript figures and tables

All publication figures and LaTeX table fragments can be regenerated from the committed summary CSVs in [`simulation_studies/results/aggregated/`](simulation_studies/results/aggregated/) without running MCMC or R scripts:

```sh
python simulation_studies/analysis/make_main_figures.py
python simulation_studies/analysis/make_supplement_figures.py
python simulation_studies/analysis/make_pretrend_and_sensitivity_assets.py
python simulation_studies/analysis/make_simulation_tables.py
python simulation_studies/analysis/make_bayesian_competitors_assets.py
python empirical_application/make_revised_application_assets.py
```

By default these write into `simulation_studies/results/figures/` and `simulation_studies/results/tables/` (pass `--out-dir PATH` to preview elsewhere; maintainers alongside the LaTeX workspace can pass `--mirror-jbes`). See [`simulation_studies/results/README.md`](simulation_studies/results/README.md) for details on rebuilding result overlays via `overlay_builders/`.

---

## Research-process transparency

Prior iterations of the project are preserved under [`Old_Simulation_Studies/`](Old_Simulation_Studies/README.md) so the full research trajectory remains transparent:
- **Unrestricted baseline & sharp-null origins** ([`Original/`](Old_Simulation_Studies/Original/), [`Tau=0/`](Old_Simulation_Studies/Tau=0/)): Early `mu(D, t, X)` formulation that revealed weak identification along `(mu + c*tau*D, (1-c)*tau)`.
- **Early empirical application diagnostics** ([`Empirical_Study/`](Old_Simulation_Studies/Empirical_Study/)): Documentation of MCMC seed instability under the unrestricted model (`ATT_SEED_INSTABILITY.md`) and initial pre-repair structured estimates (`pre_repaired_202609/`).
- **Proper-prior & pre-trend development** ([`Revision_Proper_Prior_and_Pretrend/`](Old_Simulation_Studies/Revision_Proper_Prior_and_Pretrend/), [`Revision_DiD_BCF/`](Old_Simulation_Studies/Revision_DiD_BCF/)): Transition from improper `IG(0,0)` variance prior to `IG(2,1)`, pre-trend diagnostic design fixes, and repaired native sampler integration.
- **Posterior correction & reference-fold ablations** ([`Posterior_Correction_and_Reference_Fold/`](Old_Simulation_Studies/Posterior_Correction_and_Reference_Fold/)): Offline double-robust / reference-fold convolution calibration studies compared against the structured sampler.
- **Omitted scenarios** ([`Dropped_Scenarios/`](Old_Simulation_Studies/Dropped_Scenarios/)): Dual selection (`selection_both`) and Goodman–Bacon never-treated-share ramp sweeps (`ramp_nt*`) omitted from the final submitted manuscript.
- **Intermediate overlays** ([`Intermediate_Aggregates/`](Old_Simulation_Studies/Intermediate_Aggregates/)): Historical pre-repair metric collections and the main-only October 2026 intermediate overlay.

---

## Citation

```bibtex
@misc{souto2025forests,
  title  = {Forests for Differences: Beyond Parametric Difference-in-Differences},
  author = {Souto, Hugo Gobato and Louzada Neto, Francisco},
  year   = {2025},
  doi    = {10.48550/arXiv.2505.09706},
  url    = {https://arxiv.org/abs/2505.09706}
}
```
