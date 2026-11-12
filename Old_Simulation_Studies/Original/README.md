# Original Simulation Study (`Original/`)

This directory preserves the earliest simulation generation of *DiD-BCF* prior to the structured level/trend reparameterization:

- **`DGPs/`**: Python generators (`data_creation_{ATE,CATE,GATE,GATE_PS,CATE_GATE_PS}.py`).
- **`DiD_BCF/`**: Unrestricted `mu(D, t, X)` DiD-BCF notebooks across linearity degrees 1–3 (`DiD_BCF_*_lin_*.ipynb`).
- **`R_code/`, `TWFE/`, `Results/`**: Early benchmark notebooks/scripts and Excel/CSV/image summaries (`P_Values_DGP*.png`, etc.).

**Why superseded**: Passing post-treatment status $D_{it}$ (a deterministic function of cohort $G_i$ and time $t$) directly into an unconstrained prognostic forest created an exact likelihood ridge `(mu + c*tau*D, (1-c)*tau)`, causing finite-sample bias and prior dependence that worsened with sample size. Replacing unconstrained `mu(D, t, X)` with the additive two-way decomposition $a(G_i, X_i) + b(t, X_i)$ in [`../../didbcf_structured/`](../../didbcf_structured/) resolved this identification failure.
