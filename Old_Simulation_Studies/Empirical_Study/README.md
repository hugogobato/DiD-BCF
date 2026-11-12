# Historical Empirical Application Audits (`Empirical_Study/`)

This folder preserves earlier stages of the U.S. minimum-wage (`mpdta`) empirical application prior to the final repaired structured estimation reported in [`../../empirical_application/`](../../empirical_application/):

- **Unrestricted `mu(D, t, X)` notebook & outputs**: [`DiD_BCF_GATE_CATE_Empirical_Study.ipynb`](DiD_BCF_GATE_CATE_Empirical_Study.ipynb) (alongside early CSVs/figures) implemented the original unrestricted prognostic formulation, yielding an unstable headline point estimate (`-14.33%`) that flipped signs across MCMC seeds (`+10.5%` to `-7.5%`).
- **Seed instability & structured refit ([`pre_repaired_202609/`](pre_repaired_202609/))**:
  - [`ATT_SEED_INSTABILITY.md`](pre_repaired_202609/ATT_SEED_INSTABILITY.md) diagnosed the flat likelihood direction `(mu + c*tau*D, (1-c)*tau)` in the unrestricted model and showed why unit-level posterior-mean KDEs understated posterior ATT uncertainty.
  - [`APPLICATION_RESULTS.md`](pre_repaired_202609/APPLICATION_RESULTS.md) and [`DiD_BCF_GATE_CATE_Empirical_Study_structured.ipynb`](DiD_BCF_GATE_CATE_Empirical_Study_structured.ipynb) documented the first pre-repair `structured_rfx_unit` refits (`-4.67%`, 95% CI `[-7.26%, -2.06%]`) and demonstrated that unit random intercepts halved interval width while pairwise tercile contrasts covered zero.
- **Final manuscript application**: The final repaired fits (`IG(2,1)` noise prior, repaired native engine, 3 seed bundles, 3 prior rates, and unconstrained lead pre-trend diagnostics) reside in [`../../empirical_application/`](../../empirical_application/).
