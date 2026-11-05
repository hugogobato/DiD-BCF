# Returned proper-prior simulations: provisional assessment

Verified 5100 main jobs across 48 archives. All checks in integrity_report.json passed. No corrected-estimator draws or old-prior outputs were merged into these results.

## Missing evidence

{
  "diagnostic": 4000,
  "pt_impact": 4000,
  "sensitivity": 1200,
  "application": 9,
  "application_sensitivity": 18
}

The application, pretrend diagnostic, pretrend impact and prior-sensitivity phases are absent. Historical outputs cannot replace them as evidence for the repaired prior.

## MCMC gate

| parameter | sequences | median_rhat | pct_above_101 | pct_above_105 | maximum | second_half_pct_above_101 |
| --- | --- | --- | --- | --- | --- | --- |
| ATT | 5100 | 1.023 | 77.843 | 21.275 | 1.347 | 84.314 |
| sigma2 | 5100 | 1.074 | 96.961 | 65.373 | 1.800 | 88.412 |
| GATT | 21900 | 1.017 | 68.740 | 13.228 | 1.294 | 77.680 |

Diagnostics use the maximum of rank-normalized and folded split R-hat (Vehtari et al., 2021, https://doi.org/10.1214/20-BA1221). Each scalar sequence consists of three chains with 500 retained draws per chain. The second-half check discards the first 250 retained draws of each chain only for this diagnostic; reported performance continues to use all original draws. Shorter chains make the second-half statistic noisier, so its change alone does not isolate burn-in from autocorrelation. No replications have been screened out. These checks do not measure all mixing problems or establish convergence when a threshold is passed. Effective sample sizes and quantile Monte Carlo errors are still needed for a final inference assessment.

### Evidence of remaining initialization drift

The noise-variance mean is lower in the second half in 99.82% of jobs. The systematic direction and the saved traces indicate that the absence of an ordinary MCMC burn-in period deserves investigation; GFR initialization did not by itself remove the visible transient. This is a computational concern, separate from posterior propriety and working-likelihood misspecification.

| N | median_rhat | median_second_half_rhat | median_half_shift_in_sd |
| --- | --- | --- | --- |
| 50 | 1.036 | 1.028 | -0.365 |
| 100 | 1.049 | 1.037 | -0.418 |
| 200 | 1.061 | 1.033 | -0.512 |
| 400 | 1.202 | 1.076 | -0.829 |
| 800 | 1.490 | 1.185 | -1.068 |

The half-shift is (second-half mean minus first-half mean) divided by the full-run posterior SD. [Flagged trace plots](flagged_chain_traces.png) show the worst ATT and noise-variance diagnostics, not typical runs. These plots do not establish the required burn-in length.

## Provisional finite-run performance

These are summaries of the saved computation, not an endorsement of converged-posterior inference. Coverage MCSE measures simulation-replication uncertainty, not MCMC error.

### Pooled ATT, degree 1

| setting | N | n_reps | bias | mcse_bias | rmse | cover95 | mcse_cover95 | len95 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| B1_baseline | 200 | 100 | 0.002 | 0.010 | 0.099 | 0.960 | 0.020 | 0.425 |
| B1_null | 200 | 200 | 0.002 | 0.007 | 0.103 | 0.960 | 0.014 | 0.424 |
| B1_selection_obs | 200 | 100 | 0.058 | 0.011 | 0.125 | 0.940 | 0.024 | 0.468 |
| B1_serial_corr | 200 | 100 | 0.006 | 0.013 | 0.126 | 0.850 | 0.036 | 0.361 |
| B1_strong_confounder | 200 | 100 | -0.002 | 0.010 | 0.098 | 0.980 | 0.014 | 0.428 |
| D_staggered | 200 | 100 | -0.031 | 0.011 | 0.112 | 0.960 | 0.020 | 0.444 |

### GATT(4,4) sweeps, degree 1

| setting | N | n_reps | bias | mcse_bias | rmse | cover95 | mcse_cover95 | len95 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| B2_sweep | 50 | 100 | -0.019 | 0.025 | 0.251 | 0.960 | 0.020 | 1.093 |
| B2_sweep | 100 | 100 | 0.012 | 0.017 | 0.166 | 0.980 | 0.014 | 0.782 |
| B2_sweep | 200 | 100 | -0.021 | 0.011 | 0.112 | 0.990 | 0.010 | 0.561 |
| B2_sweep | 400 | 100 | 0.005 | 0.009 | 0.087 | 0.960 | 0.020 | 0.401 |
| B2_sweep | 800 | 100 | 0.003 | 0.007 | 0.068 | 0.970 | 0.017 | 0.289 |
| B2_sweep_serial | 50 | 100 | -0.039 | 0.028 | 0.283 | 0.870 | 0.034 | 0.931 |
| B2_sweep_serial | 100 | 100 | 0.009 | 0.018 | 0.177 | 0.920 | 0.027 | 0.656 |
| B2_sweep_serial | 200 | 100 | -0.012 | 0.011 | 0.112 | 0.950 | 0.022 | 0.466 |
| B2_sweep_serial | 400 | 100 | 0.008 | 0.010 | 0.096 | 0.920 | 0.027 | 0.330 |
| B2_sweep_serial | 800 | 100 | 0.002 | 0.007 | 0.068 | 0.900 | 0.030 | 0.235 |

## Calibration convention

The legacy sd_ratio divides average posterior SD by SD of the estimates, although the finite-sample truth changes across replications. scalar_metrics_error_calibrated.csv additionally reports SD(est-truth), its corresponding posterior-SD ratio, and the bias MCSE based on error SD. The original aggregator output is retained separately.

## Measured runtime

The sum of completed-fit times per shard ranged from 4.45 to 7.56 hours (median 6.60); these totals exclude setup and download overhead.

## Decision

Do not yet replace manuscript claims with publication-final numbers. Preserve the verified main results, investigate initialization/burn-in and mixing using a small prespecified longer-chain pilot, and establish an adequate uniform sampling budget before any replacement campaign. Do not silently drop difficult replications, use selected chain halves as final results, or claim the proper prior resolves interval calibration. Missing phases and independent theory review remain separate submission gates. No additional model fits were launched during this assessment.
