# Simulation Results and Publication Assets

This directory stores all final summarized simulation CSVs, cell-level benchmark tables, TWFE and Goodman–Bacon decomposition outputs, vector PDF figures, and LaTeX table fragments used in the manuscript.

For exact column dictionaries, method labels, target filters, and Python loading examples, see [`../../RESULTS_GUIDE.md`](../../RESULTS_GUIDE.md).

## Directory contents

| Folder | Contents |
|---|---|
| [`aggregated/`](aggregated/) | Consolidated scalar, surface, per-replication, pre-trend, prior-sensitivity, and $\sqrt{n}$-scaling overlays plus [`provenance.json`](aggregated/provenance.json) and [`RESULTS_REPORT.md`](aggregated/RESULTS_REPORT.md) |
| [`benchmark_cell_metrics/`](benchmark_cell_metrics/) | Per-scenario $\times$ degree metric and surface summaries (`{metrics,surface}_<slug>_d<d>.csv`) |
| [`twfe_and_goodman_bacon/`](twfe_and_goodman_bacon/) | TWFE summary/event-study CSVs and Goodman–Bacon decompositions for staggered adoption (`staggered_baseline_dynamics` and `staggered_amplified_dynamics`) |
| [`figures/`](figures/) | All 16 publication simulation vector PDFs (`fig_*.pdf`, matching Main Figs. 1–4 and Supp. Figs. S1–S12) |
| [`tables/`](tables/) | All 17 simulation LaTeX table fragments (`tab_*.tex`, matching Main Table 1 and Supp. Tables S1–S15, S19) |

> **Provenance note**: `aggregated/` intentionally retains five Goodman–Bacon/TWFE files using their original filenames (`*_D_contamination.csv`) because their SHA-256 checksums are sealed in [`aggregated/provenance.json`](aggregated/provenance.json). The canonical manuscript-named copies (`*_staggered_amplified_dynamics.csv`) live in `twfe_and_goodman_bacon/`. Similarly, [`aggregated/RESULTS_REPORT.md`](aggregated/RESULTS_REPORT.md) documents the completed 9,227-fit non-main overlay; intermediate overlays (`repaired_main_20261014/` and `historical_aggregated/`) are archived in [`../../Old_Simulation_Studies/Intermediate_Aggregates/`](../../Old_Simulation_Studies/Intermediate_Aggregates/).

## Regenerate figures and LaTeX tables without rerunning MCMC

Run from the repository root (`DiD-BCF/`):

```sh
python simulation_studies/analysis/make_main_figures.py
python simulation_studies/analysis/make_supplement_figures.py
python simulation_studies/analysis/make_pretrend_and_sensitivity_assets.py
python simulation_studies/analysis/make_simulation_tables.py
```

By default, all four scripts read from `simulation_studies/results/aggregated/` (and `twfe_and_goodman_bacon/`), validate `provenance.json`, and write outputs directly into `figures/` and `tables/`. Pass `--out-dir` (or `--out-tables` / `--out-figures` for `make_pretrend_and_sensitivity_assets.py`) to preview elsewhere without overwriting tracked assets. Pass `--include-historical` on `make_supplement_figures.py` / `make_simulation_tables.py` only when reproducing legacy reference-fold or dropped-ramp comparisons from `Old_Simulation_Studies/`. Maintainers working beside `../JBES_Submission/` can pass `--mirror-jbes` to mirror assets into the manuscript directory.

## Overlay builders (`../analysis/overlay_builders/`)

To rebuild the consolidated CSV overlays (`aggregated/`) from the sealed campaign archives and benchmark cell summaries:

```sh
python simulation_studies/analysis/overlay_builders/build_main_overlay.py
python simulation_studies/analysis/overlay_builders/build_combined_overlay.py
```

The DoubleML pre-trend subgroup completion report and verification tools reside in [`../benchmarks/doubleml/pretrend_subgroup_completion/`](../benchmarks/doubleml/pretrend_subgroup_completion/README.md), with raw runtime logs/checkpoints retained locally in `.local_experiment_archive/intermediate/20261110_runtime/` so the public repository stays compact.
