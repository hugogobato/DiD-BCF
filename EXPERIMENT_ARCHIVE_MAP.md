# Experiment archive map

The public research-process archive is [`Old_Simulation_Studies/`](Old_Simulation_Studies/README.md). It preserves original studies, sharp-null pilots, revision development scripts, proper-prior/pre-trend prototypes, posterior-correction/reference-fold ablations, dropped scenarios, early empirical application runs, and superseded intermediate overlays so every step of the project's evolution remains auditable. Active manuscript entry points are documented in the [repository README](README.md).

## Archive chronology and provenance records

1. **2026-10-14 migration** ([`MIGRATION_RECORD_20261014.json`](Old_Simulation_Studies/Revision_DiD_BCF/MIGRATION_RECORD_20261014.json)): Relocated the repaired main campaign and earlier correction/completion development notebooks out of experimental scratch directories.
2. **2026-10-27 reorganization** ([`REORGANIZATION_20261027.json`](Old_Simulation_Studies/REORGANIZATION_20261027.json)): Moved superseded active-folder revision workflows intact into `Old_Simulation_Studies/`, preserving pre-cleanup markdown documentation in [`Old_Simulation_Studies/Documentation_before_20261027/`](Old_Simulation_Studies/Documentation_before_20261027/).
3. **Final academic repository cleanup**: Consolidated remaining intermediate/dropped artifacts from `simulation_studies/` into dedicated, documented `Old_Simulation_Studies/` subdirectories:
   - [`Dropped_Scenarios/`](Old_Simulation_Studies/Dropped_Scenarios/): `B1_selection_both` (dual selection) and `D_ramp_nt{05..40}` (Goodman–Bacon never-treated share sweep and `fig_ramp.pdf`), omitted from the final JBES manuscript.
   - [`Posterior_Correction_and_Reference_Fold/`](Old_Simulation_Studies/Posterior_Correction_and_Reference_Fold/): `theory_calibration/`, `correction_completion_notebooks/`, `correction_completion_results/`, and `did_bcf_theory_calibration/` exploring off-fold reference convolution and hybrid DR corrections.
   - [`Revision_Proper_Prior_and_Pretrend/`](Old_Simulation_Studies/Revision_Proper_Prior_and_Pretrend/): Development notebooks, identification derivation (`identification_note.tex`), metric NaN fix notes, early pretrend prototypes, and unpatched `proper_prior_rerun/` drafts.
   - [`Intermediate_Aggregates/`](Old_Simulation_Studies/Intermediate_Aggregates/): `historical_aggregated/` (pre-repair improper-prior overlays) and `repaired_main_20261014/` (intermediate main-only repaired overlay superseded by the final combined 2026-10-26 overlay).
   - [`Empirical_Study/pre_repaired_202609/`](Old_Simulation_Studies/Empirical_Study/pre_repaired_202609/): Early structured `mpdta` refit and seed-instability investigation prior to the `IG(2,1)` and native engine repair.

## Local-only runtime scratch (`.local_experiment_archive/`)

Large raw runtime artifacts, raw 30-replication pilot ZIPs, pre-repair native build caches, and the 16,000-fit DoubleML raw shard checkpoints/logs (`doubleml_pretrend_20261110/`, plus `Results_aggregated_backup_before_20261108/`) are stored locally in the gitignored `.local_experiment_archive/intermediate/{20261011,20261110_runtime}/` directories so the public Git repository remains fast and focused on final summarized evidence and reproducible scripts. All final manuscript metrics, sealed campaign manifests, compact returned ZIPs, and final result overlays remain tracked and published in the repository.
