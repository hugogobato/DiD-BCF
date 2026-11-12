# Posterior Correction and Reference-Fold Calibration Archive (`Posterior_Correction_and_Reference_Fold/`)

This directory preserves the calibration, correction-audit, and two-cell information-ablation experiments conducted during revision to investigate posterior uncertainty calibration and orthogonalization strategies:

- [`theory_calibration/`](theory_calibration/README.md): Self-contained comparison of `raw_structured` (full-panel structured posterior), `current_hybrid` (same-sample orthogonal correction), `reference_fold_convolution` (cross-fitted off-fold Bayesian bootstrap / posterior convolution across propensity learners `logit`, `rf`, `intercept`), propensity clipping, oracle baselines, and two-cell information ablations (`results/`, `reconciliation/`, `configs/`, `src/`).
- `did_bcf_theory_calibration/`: Notebook shards (`correction_audit_shard_*.ipynb`, `information_ablation_shard_*.ipynb`, `information_bcf_pilot.ipynb`, `oracle_bcf_pilot.ipynb`, `controlled_mechanics.ipynb`, `validation.ipynb`).
- `correction_completion_notebooks/`, `correction_completion_results/`: 20 completion shards (`extra_theory_correction_completion_shard_*.zip`) extending the reference-fold comparison grids.

**Relationship to the final paper**: These estimators (`corrected`, `reference_fold_convolution`, `reference_fold_pretrend`) are historically distinct comparators rather than the final native-engine repair. Selected reference-fold comparators appear only when running legacy comparison builders with `--include-historical`; the final paper's proposed model is the direct structured sampler in [`../../didbcf_structured/`](../../didbcf_structured/).
