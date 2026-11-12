# Intermediate Result Overlays (`Intermediate_Aggregates/`)

This directory preserves superseded simulation metric overlays that were replaced by the final consolidated overlay in [`../../simulation_studies/results/aggregated/`](../../simulation_studies/results/aggregated/):

- [`historical_aggregated/`](historical_aggregated/): Consolidated CSVs from the pre-repair revision generation (`all_summaries.csv.gz`, `metrics_all.csv`, `surface_all.csv`, `coverage_grid.csv`, `sqrtn_all.csv`, `pretrend_all.csv`, `pretrend_all_d3.csv`) built before the proper `IG(2,1)` noise prior repair, native `stochtree` patch, and 16,000-fit DoubleML subgroup completion.
- [`repaired_main_20261014/`](repaired_main_20261014/): The intermediate main-only repaired overlay (5,100 fits) produced upon completion of the main campaign on 2026-10-14. It served as the input dependency when building the final combined 2026-10-26 main + non-main overlay (`build_combined_overlay.py`).
