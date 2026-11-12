# Initial Sharp-Null Simulation Study (`Tau=0/`)

Companion to [`../Original/`](../Original/) evaluating empirical 5% rejection size when true treatment effects satisfy the sharp null $\tau_{it} \equiv 0$, prior to adopting the additive two-way baseline decomposition $a(G_i, X_i) + b(t, X_i)$ and repaired `IG(2,1)` native sampler.

- **`DGPs/`**, **`DiD_BCF/`**, **`R_code/`**, **`TWFE/`**, **`Results/`**: Original sharp-null DGP generators, notebooks, p-value analyses (`P_values_analysis_DGP_*.ipynb`), and plots (`P_Values_DGP*_TE=0.png`).

For the final sharp-null evaluation reported in **Supplementary Section S6.2 (Table S3)**, see the `sharp_null` scenario (`B1_null`) in [`../../simulation_studies/`](../../simulation_studies/README.md).
