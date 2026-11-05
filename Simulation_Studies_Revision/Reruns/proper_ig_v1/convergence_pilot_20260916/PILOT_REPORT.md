# Bounded convergence pilot

Completed 2 of three planned fits. The prior and model architecture are unchanged. Each fit uses 2,500 ordinary MCMC burn-in sweeps, 1,000 retained draws per chain, thinning five and three chains. Cases were selected for diagnosis, not representative performance estimation.

```text
        setting   N  degree  rep parameter  old_rhat  pilot_rhat  old_mean  pilot_mean  mean_change_in_old_sd
B2_sweep_serial 100       3    9       ATT    1.3466      1.0991    3.7206      3.6642                -0.3135
B2_sweep_serial 100       3    9    sigma2    1.1138      1.1198    0.6478      0.6292                -0.3786
    B1_baseline 200       1    0       ATT    1.0034      1.0054    3.6571      3.6479                -0.0784
    B1_baseline 200       1    0    sigma2    1.0352      1.0142    1.0857      1.0672                -0.3698
```

The detailed CSV includes all stored scalar targets and a non-overlapping batch-means MCSE estimate (maximum across batch sizes 25, 50 and 100). This approximation can underestimate uncertainty when dependence persists beyond the batch length. Additional approximate bulk/tail ESS and mean MCSE use a separate FFT paired-monotone diagnostic, capped at the actual draw count (see mcmc_ess.py for conventions and numerical checks). These are not tail-precision certifications, especially when R-hat still flags nonstationarity. Rank/folded split R-hat uses the same implementation as the full audit. Pilot outputs must not be substituted selectively into the Monte Carlo grid. A successful three-case pilot would not establish convergence in all 5,100 main fits.
