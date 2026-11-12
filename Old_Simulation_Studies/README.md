# Research-Process Archive (`Old_Simulation_Studies/`)

This directory preserves every earlier DiD-BCF specification, pilot study, dropped simulation design, intermediate overlay, and superseded notebook across the development of *Forests for Differences: Beyond Parametric Difference-in-Differences*. Keeping these materials intact ensures complete transparency of how identification, variance priors, pre-trend diagnostics, and MCMC sampling evolved to the final published estimator.

> **Important distinction**: Presence in `Old_Simulation_Studies/` does not imply acceptance into the final manuscript's main results. Historical estimators (`plain_historical`, `pretrend_historical`, `corrected`, `reference_fold_convolution`, improper `IG(0,0)` runs, and unrestricted `mu(D,t,X)` specifications) remain explicitly separated from the final repaired structured DiD-BCF (`didbcf_structured/` + repaired native `stochtree` engine + `IG(2,1)` prior).

For the final model, code, and publication assets, start with [`../README.md`](../README.md), [`../MODEL_USAGE.md`](../MODEL_USAGE.md), and [`../RESULTS_GUIDE.md`](../RESULTS_GUIDE.md).

## Chronological & thematic directory guide

| Folder | Research stage | Summary & why superseded/separated |
|---|---|---|
| [`Original/`](Original/) | Stage 1 (initial non-null study) | Original unrestricted-prognostic formulation `mu(D, t, X)` across DGPs 1–5 (`data_creation_*.py`), notebooks, R benchmarks, and TWFE. Revealed weak identification along `(mu + c*tau*D, (1-c)*tau)` where prior shrinkage broke likelihood flatness. |
| [`Tau=0/`](Tau=0/) | Stage 1 (initial sharp-null size check) | Companion zero-effect ($\tau \equiv 0$) study under the Stage 1 setup before moving to the structured additive baseline `a(g,x) + b(t,x)`. |
| [`Empirical_Study/`](Empirical_Study/) | Stage 1–2 empirical `mpdta` audits | Original unrestricted empirical notebook (`-14.33%` sensitivity to random seeds documented in `pre_repaired_202609/ATT_SEED_INSTABILITY.md`) and September 2026 structured refits prior to the native engine repair and `IG(2,1)` prior. |
| [`Posterior_Correction_and_Reference_Fold/`](Posterior_Correction_and_Reference_Fold/) | Stage 2 calibration & theory ablations | Tested same-sample hybrid posterior correction (`current_hybrid`), off-fold `reference_fold_convolution`, propensity clipping, oracle baselines, and two-cell information ablations (`theory_calibration/`, `correction_completion_*`, `did_bcf_theory_calibration/`). Clarified why structural baseline separation is preferable and supplied historical reference-fold comparators. |
| [`Revision_Proper_Prior_and_Pretrend/`](Revision_Proper_Prior_and_Pretrend/) | Stage 2–3 prior & diagnostic prototypes | Formalized additive baseline identification (`identification_note.tex`), replaced improper `IG(0,0)` with `IG(2,1)` (`proper_prior_rerun/` drafts), fixed metric NaNs (`METRICS_NAN_FIX.md`), and developed early pre-trend diagnostic notebooks (`pretrend/`) prior to `PRE_SUBC` & TWFE full-covariance repairs. |
| [`Revision_DiD_BCF/`](Revision_DiD_BCF/) | Stage 3 development scripts & migration log | Intermediate revision scripts (`scripts/`), development notes (`Results_development/`), initial proper-prior checks (`Proper_Prior_Rerun/`), and the [`MIGRATION_RECORD_20261014.json`](Revision_DiD_BCF/MIGRATION_RECORD_20261014.json) manifest. |
| [`Dropped_Scenarios/`](Dropped_Scenarios/) | Exploratory scenarios omitted from final paper | `B1_selection_both` (dual selection on observables + unobservables) and `D_ramp_nt{05,10,20,25,30,40}` (never-treated pool sweep from 7.7% to 25% Goodman–Bacon weight, `fig_ramp.pdf`), removed to focus the submitted paper on the clean canonical & staggered designs. |
| [`Intermediate_Aggregates/`](Intermediate_Aggregates/) | Superseded summary CSV overlays | Pre-repair `historical_aggregated/` overlays (`all_summaries.csv.gz`, pre-repair `pretrend_all*.csv`) and the October 14 main-only repaired overlay (`repaired_main_20261014/`), superseded by the final combined 2026-10-26 overlay in `simulation_studies/results/aggregated/`. |
| [`_moved_from_repo/`](_moved_from_repo/) | Stage 3 pre-cleanup snapshots | Intact notebooks/outputs from `DiD_BCF_old_generation/` and earlier `Simulation_Studies_Revision/` directories prior to the 2026-10-27 cleanup. |
| [`Documentation_before_20261027/`](Documentation_before_20261027/) | Documentation snapshots | Archived READMEs and guides captured prior to the 2026-10-27 and final academic repository reorganizations. |

## Provenance records

- [`REORGANIZATION_20261027.json`](REORGANIZATION_20261027.json): Per-file source/destination paths, sizes, and SHA-256 checksums for the October 27 consolidation.
- [`Revision_DiD_BCF/MIGRATION_RECORD_20261014.json`](Revision_DiD_BCF/MIGRATION_RECORD_20261014.json): Preceding migration inventory for the repaired main campaign.
- [`../EXPERIMENT_ARCHIVE_MAP.md`](../EXPERIMENT_ARCHIVE_MAP.md): Top-level map covering both `Old_Simulation_Studies/` and the gitignored `.local_experiment_archive/` scratch storage.
