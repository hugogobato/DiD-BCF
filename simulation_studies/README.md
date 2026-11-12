# Simulation Studies

This directory contains the data-generating processes (DGPs), benchmark workflows, sealed DiD-BCF execution campaigns, publication figure/table generators, and committed result summaries for **Sections 4–5** and **Supplementary Sections S3–S6** of the manuscript.

For fitting DiD-BCF to your own dataset, see [`../MODEL_USAGE.md`](../MODEL_USAGE.md). For schema definitions, estimator labels, and loading examples without rerunning experiments, see [`../RESULTS_GUIDE.md`](../RESULTS_GUIDE.md).

## Directory layout

| Subdirectory | Role |
|---|---|
| [`data_generating_processes/`](data_generating_processes/) | 19 modular DGP definitions (`dgp_<slug>.py`) named directly after the manuscript designs |
| [`did_bcf_revision/`](did_bcf_revision/) | Shared simulation config (`SCENARIO_SLUGS`), auxiliary pre-trend lead diagnostic (`pretrend.py`), TWFE & R runners, and metric evaluators |
| [`didbcf_campaigns/`](didbcf_campaigns/) | Sealed DiD-BCF Colab/local campaign packages, manifests, SHA-256 verification helpers, and returned metric ZIPs |
| [`benchmarks/`](benchmarks/) | Benchmark replication code and saved archives: [`twfe/`](benchmarks/twfe/), [`r_estimators/`](benchmarks/r_estimators/), [`doubleml/`](benchmarks/doubleml/), and [`grf_did/`](benchmarks/grf_did/) |
| [`analysis/`](analysis/) | Scripts to rebuild main/supplement figures, simulation LaTeX tables, and aggregated result overlays |
| [`results/`](results/) | Committed final overlays (`aggregated/`), benchmark cell tables, TWFE/Goodman–Bacon outputs, vector PDFs, and LaTeX tables |
| [`scripts/`](scripts/) | Campaign/benchmark orchestration helpers, Goodman–Bacon decomposition runner, and notebook scaffolders |
| [`tests/`](tests/) | Unit tests covering DGP parity, benchmark metrics, scenario slug mappings, and structured wrappers |

## Active campaigns

| Campaign package | Scope & job counts | Primary paper mapping |
|---|---|---|
| [`didbcf_campaigns/canonical_sweep_and_staggered_baseline/`](didbcf_campaigns/canonical_sweep_and_staggered_baseline/README.md) | **5,100 fits** across 48 cells (canonical designs, sharp null, IID & AR(1) sample-size sweeps, baseline staggered adoption; $d \in \{1,2,3\}$) | Main Figs. 1–4; Supp. Tables S1–S12, S19; Figs. S1–S7, S11–S12 |
| [`didbcf_campaigns/pretrend_sensitivity_and_application/`](didbcf_campaigns/pretrend_sensitivity_and_application/README.md) | **9,227 fits** (4,000 pre-trend diagnostic fits, 4,000 pre-trend post-treatment impact fits, 1,200 noise-prior sensitivity fits, 27 MPDTA application fits) | Main Table 1, Sec. 6, Fig. 5; Supp. Tables S13–S18; Figs. S8–S10 |
| [`didbcf_campaigns/staggered_amplified_dynamics/`](didbcf_campaigns/staggered_amplified_dynamics/README.md) | **300 repaired fits** for amplified staggered adoption (`staggered_amplified_dynamics` / internal key `D_contamination`; separate stress-test sensitivity outside the primary 5,100 main grid) | Internal robustness extension & Goodman–Bacon diagnostics (`twfe_and_goodman_bacon/`) |

All **14,327 planned final paper jobs** (plus 300 amplified-staggered sensitivity fits and 16,000 DoubleML pre-trend subgroup fits) are complete and verified.

## Benchmark estimators (`benchmarks/`)

- **`twfe/`**: Python TWFE and event-study notebooks per scenario and linearity degree (`twfe_<slug>_d<d>.ipynb`).
- **`r_estimators/`**: R estimator scripts (`did_dr_new.R`, `did2s.R`, `synthdid.R`, `DoubleML_did.R`, `wang_grf.R`, `wang_pretrend.R`, etc.) and metric summaries per scenario slug.
- **`doubleml/`**: Self-contained DoubleML DR-DiD Colab notebooks (`colab_notebooks/`, `full_grid_notebooks/`) and the 16,000-fit [`pretrend_subgroup_completion/`](benchmarks/doubleml/pretrend_subgroup_completion/README.md) extension.
- **`grf_did/`**: Self-contained grf-DiD (Wang, 2022) Colab notebooks (`grf_did_<slug>.ipynb`), batch notebooks, and saved result ZIPs; see [`benchmarks/grf_did/README.md`](benchmarks/grf_did/README.md) for why CFFE is excluded.

## Development archive note

Superseded prototypes, unpatched reruns, dropped scenarios (`selection_both`, Goodman–Bacon never-treated ramp sweeps), posterior-correction/reference-fold ablations, and historical intermediate overlays live in [`../Old_Simulation_Studies/`](../Old_Simulation_Studies/README.md).
