# DoubleML pre-trend subgroup completion, final report

Validation: PASS. All 16,000 planned subgroup fits are present. Every X1 lead, slope, and decision comparison uses 200 replications at each of degrees 1 and 3. Existing aggregate PRE estimates and all pre-existing metrics are preserved exactly (see `publication_checks.json`).

Collection used 3,200 originally assigned local fits and 12,372 fit checkpoints from 29 returned notebook ZIPs. The missing shard 04 (427 fits) and one failed fit in shard 19 were recovered locally, adding 428 local fits. The recovery preserved at least 11.27 GiB of available RAM. No browser sessions were changed during collection.

## X1 subgroup contrast, slope rule

| Design | Degree | Rejections / 200 | Rejection percentage | Monte Carlo SE, percentage points |
|---|---:|---:|---:|---:|
| PT_hold | 1 | 6 | 3.0 | 1.21 |
| PT_violation_het10 | 1 | 23 | 11.5 | 2.26 |
| PT_violation_het20 | 1 | 71 | 35.5 | 3.38 |
| PT_violation_het40 | 1 | 187 | 93.5 | 1.74 |
| PT_hold | 3 | 4 | 2.0 | 0.99 |
| PT_violation_het10 | 3 | 22 | 11.0 | 2.21 |
| PT_violation_het20 | 3 | 66 | 33.0 | 3.32 |
| PT_violation_het40 | 3 | 175 | 87.5 | 2.34 |

At degree 1, DiD-BCF rejects in 0.5% under the subgroup null versus 3.0% for DoubleML. Power at cancelling slopes ±0.10 is 3.0% versus 11.5%; at ±0.20 it is 52.5% versus 35.5%; at ±0.40 it is 100.0% versus 93.5%. These are comparisons at nominal thresholds, without size adjustment.

## Available-lead exception

For `PT_violation_g40`, degree 1, replication 93, X2hi, DoubleML returns an undefined k=-4 coefficient. The unchanged original `fit_pre` rule permits two or more valid leads, and `contrast_rows` uses the intersection of the two subgroup lead sets. The recovered fit therefore retains k=-3 and k=-2 with their full covariance. All X2 slope/decision comparisons still use 200 replications; the X2 k=-4 profile in this single design uses 199. This is recorded explicitly, not imputed. The fit diagnostic, raw checkpoint, and independent R/Python check for the two-lead contrast are retained. No RNG seed was changed. There are 47,999 subgroup-summary rows and 240 metric rows.

## Reproduction and publication

`collect_results.py --publish` validates task identity, fixed RNG seeds, package versions, finite estimates, covariance symmetry and positive semidefiniteness, truth targets, unique keys, and the declared replication counts. `verify_publication.py` confirms the original aggregate estimates and metrics remain unchanged and checks full-lead and two-lead contrast calculations against the original R helper. Source snapshots, task manifests, checkpoints, ZIPs, and pre-update backups are retained.

Updated manuscript files: `JBES_Submission/main.tex`, `sim_tables/tab_pretrend_main.tex`, `sim_tables/tab_pretrend.tex`, `sim_tables/tab_pretrend_d3.tex`, and `supplementary_material.tex`. The three tables are mirrored under `Results/tables/`. Both PDFs compile, and main pages 28–30 plus supplementary pages 47–50 were rendered and visually verified.
