"""Chib and Shimizu (2025/2026) Bayesian Difference-in-Differences (BDID) Gibbs sampler.

Implements the likelihood-based cohort-time-stratum potential outcome model and
Gibbs sampler from Chib and Shimizu (2025, arXiv:2505.18391, Sections 2-3 and
Online Appendix A-B), supporting both:
  * ``pre_pt=True``: pre-treatment parallel trends imposed (delta_{st,g} = 0 for t < s),
    which matches the data-generating processes where conditional parallel trends holds
    in all periods and uses the reduced-parameter update in Appendix B.1.
  * ``pre_pt=False``: unrestricted pre-treatment increments (Appendix A.1).

Model summary (for unit i in cohort s in {1} U S and stratum g in {1,...,G}):
    y_i = 1_T alpha_i + L_T R_0 eta_{1g} + 1(s != 1) L_T R_s gamma_{sg} + eps_i
    eps_i | S_i = s ~ N_T(0, Sigma_s),  Sigma_s = diag(sigma^2_{s1}, ..., sigma^2_{sT})
    alpha_i | w_i, S_i = s ~ N(w_i' phi_s, D_s)
where R_s = R_0 = [0; I_{T-1}] when pre_pt=False, and R_s = [e_s, ..., e_T]
when pre_pt=True. Integrating out alpha_i yields covariance Lambda_s = Sigma_s + D_s 1_T 1_T'.
The cohort-time-stratum ATT vector is tau^{(sg)}_{ATT} = L_s^{post} delta_{sg}.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def _lower_tri_ones(T: int) -> np.ndarray:
    return np.tril(np.ones((T, T), dtype=float))


def _inv_lambda(sigma2_s: np.ndarray, D_s: float) -> np.ndarray:
    """Sherman-Morrison exact inverse of Lambda_s = diag(sigma2_s) + D_s 1 1'."""
    inv_sig = 1.0 / np.maximum(sigma2_s, 1e-10)
    denom = 1.0 + D_s * float(np.sum(inv_sig))
    return np.diag(inv_sig) - (D_s / denom) * np.outer(inv_sig, inv_sig)


def _sample_mvn_precision(prec: np.ndarray, rhs: np.ndarray,
                          rng: np.random.Generator) -> np.ndarray:
    """Sample x ~ N(prec^{-1} rhs, prec^{-1}) via Cholesky of precision."""
    # Add tiny jitter for numerical safety in sparse cells
    k = prec.shape[0]
    prec_sym = 0.5 * (prec + prec.T)
    try:
        L = np.linalg.cholesky(prec_sym)
    except np.linalg.LinAlgError:
        L = np.linalg.cholesky(prec_sym + 1e-8 * np.eye(k))
    # Solve L y = rhs -> mean = L^{-T} y; draw z ~ N(0, I) -> x = L^{-T}(y + z)
    y = np.linalg.solve(L, rhs)
    z = rng.standard_normal(k)
    return np.linalg.solve(L.T, y + z)


def build_strata_from_df(df_units: pd.DataFrame,
                         strata_mode: str = "x1_x2_median") -> np.ndarray:
    """Construct discrete baseline strata g in {0, ..., G-1} for unit-level frame.

    Supported modes:
      * ``x1_x2_median``: G=4 strata crossing binary X1 with median-split X2
        (uses the exact effect-modifier covariates of the simulation DGPs).
      * ``x1_x4_median``: G=4 strata crossing binary X1 with median-split X4.
      * ``lpop_chib_shimizu``: G=2 strata split at lpop < 3.2578 (Chib & Shimizu Table 3).
      * ``lpop_tercile``: G=3 equal-count strata on lpop.
      * ``none``: G=1 single pooled stratum.
    """
    n = len(df_units)
    if strata_mode == "none":
        return np.zeros(n, dtype=int)
    if strata_mode in ("x1", "x1_binary"):
        return (df_units["X1"].to_numpy(dtype=float) > 0.5).astype(int)
    if strata_mode == "x1_x2_median":
        x1 = (df_units["X1"].to_numpy(dtype=float) > 0.5).astype(int)
        x2 = df_units["X2"].to_numpy(dtype=float)
        x2_hi = (x2 >= np.median(x2)).astype(int)
        return (2 * x1 + x2_hi).astype(int)
    if strata_mode == "x1_x4_median":
        x1 = (df_units["X1"].to_numpy(dtype=float) > 0.5).astype(int)
        x4 = df_units["X4"].to_numpy(dtype=float)
        x4_hi = (x4 >= np.median(x4)).astype(int)
        return (2 * x1 + x4_hi).astype(int)
    if strata_mode == "lpop_chib_shimizu":
        lpop = df_units["lpop"].to_numpy(dtype=float)
        return (lpop >= 3.2578).astype(int)
    if strata_mode == "lpop_tercile":
        lpop = df_units["lpop"].to_numpy(dtype=float)
        q1, q2 = np.quantile(lpop, [1.0 / 3.0, 2.0 / 3.0])
        return np.where(lpop < q1, 0, np.where(lpop < q2, 1, 2)).astype(int)
    raise ValueError(f"Unknown strata_mode: {strata_mode!r}")


def fit_bdid(
    df: pd.DataFrame,
    covariates: list[str],
    strata_mode: str = "x1_x2_median",
    unit_col: str = "unit_id",
    time_col: str = "time",
    outcome_col: str = "Y",
    cohort_col: str = "cohort",
    pre_pt: bool = True,
    n_draws: int = 1500,
    n_burnin: int = 500,
    thin: int = 2,
    prior_var_beta: float = 100.0,
    prior_var_phi: float = 100.0,
    ig_shape_sig: float = 4.0,
    ig_rate_sig: float | None = None,
    ig_shape_D: float = 4.0,
    ig_rate_D: float | None = None,
    seed: int = 0,
    strata_override: np.ndarray | None = None,
) -> dict:
    """Fit Chib and Shimizu (2025/2026) BDID via blocked conjugate Gibbs sampling.

    Returns a dictionary containing:
      * ``tau_draws``: array of shape ``(n_rows, n_draws)`` matching ``df`` sorted
        by ``[unit_col, time_col]``, where each treated post-treatment row holds the
        posterior draw of its cohort-time-stratum ATT ``tau_{ATT}(s, t; g)``.
      * ``cell_draws``: dict mapping ``(cohort_val, time_val, stratum_id)`` -> ``(n_draws,)``.
      * ``df``: the sorted long DataFrame with ``_stratum`` column attached.
      * ``strata_unit``: unit-level stratum vector.
      * ``cohorts``: sorted finite cohort values.
    """
    rng = np.random.default_rng(seed)
    df_sorted = df.sort_values([unit_col, time_col]).reset_index(drop=True)

    times = np.sort(df_sorted[time_col].unique())
    T = len(times)
    time_to_idx = {t: idx for idx, t in enumerate(times)}

    units = np.sort(df_sorted[unit_col].unique())
    N = len(units)
    assert len(df_sorted) == N * T, "BDID requires a balanced panel."

    # Reshape outcomes to (N, T)
    Y = df_sorted[outcome_col].to_numpy(dtype=float).reshape(N, T)

    # Extract unit-level baseline table (first period per unit)
    df_u = df_sorted.iloc[0::T].reset_index(drop=True)

    # Cohort labels: map np.inf / 0 / NaN (never-treated) -> 0; treated cohorts -> 1..S
    raw_cohort = df_u[cohort_col].to_numpy(dtype=float)
    is_never = (~np.isfinite(raw_cohort)) | (raw_cohort <= times[0])
    treated_cohort_vals = np.sort(np.unique(raw_cohort[~is_never]))

    # Map cohort index: 0 = never-treated, 1..S = treated cohorts
    S_num = len(treated_cohort_vals)
    cohort_idx = np.zeros(N, dtype=int)
    cohort_start_tidx = {}  # s_idx (1..S) -> 0-based period index where treatment starts
    for j, cval in enumerate(treated_cohort_vals, start=1):
        cohort_idx[(~is_never) & (raw_cohort == cval)] = j
        cohort_start_tidx[j] = time_to_idx[cval]

    # Baseline covariates W (N, K), centered without constant per Chib & Shimizu Sec. 2
    if len(covariates) > 0:
        W_raw = df_u[covariates].to_numpy(dtype=float)
        W_mean = W_raw.mean(axis=0, keepdims=True)
        W_std = W_raw.std(axis=0, keepdims=True)
        W_std = np.where(W_std > 1e-12, W_std, 1.0)
        W = (W_raw - W_mean) / W_std
    else:
        W = np.zeros((N, 0), dtype=float)
    K = W.shape[1]

    # Strata g in {0, ..., G-1}
    if strata_override is not None:
        strata = np.asarray(strata_override, dtype=int)
    else:
        strata = build_strata_from_df(df_u, strata_mode=strata_mode)
    G = int(strata.max()) + 1

    # Selection matrices L_T, R_0, and R_s
    L_T = _lower_tri_ones(T)
    R0 = np.vstack([np.zeros((1, T - 1)), np.eye(T - 1)])  # (T, T-1)
    L_R0 = L_T @ R0  # (T, T-1)

    R_s = {}
    L_Rs = {}
    L_post_Rs = {}
    for s in range(1, S_num + 1):
        t_start = cohort_start_tidx[s]  # 0-based (e.g., t_start=1 for 2nd period)
        if pre_pt:
            dim_s = T - t_start
            Rs_mat = np.zeros((T, dim_s), dtype=float)
            Rs_mat[t_start:, :] = np.eye(dim_s)
        else:
            Rs_mat = R0
        R_s[s] = Rs_mat
        L_Rs[s] = L_T @ Rs_mat
        L_post = L_T.copy()
        L_post[:, :t_start] = 0.0
        L_post_Rs[s] = L_post @ Rs_mat

    # Pre-index unit subsets for fast Gibbs loops
    idx_by_s = {s: np.flatnonzero(cohort_idx == s) for s in range(S_num + 1)}
    idx_by_g = {g: np.flatnonzero(strata == g) for g in range(G)}
    idx_by_sg = {
        (s, g): np.flatnonzero((cohort_idx == s) & (strata == g))
        for s in range(S_num + 1) for g in range(G)
    }

    # Initialize parameters
    eta1 = np.zeros((G, T - 1), dtype=float)
    gamma = {
        (s, g): np.zeros(R_s[s].shape[1], dtype=float)
        for s in range(1, S_num + 1) for g in range(G)
    }
    phi = np.zeros((S_num + 1, K), dtype=float)
    # Include an intercept inside alpha_i mean? Wait: Chib & Shimizu (Sec 3.1) set
    # beta_{s1,g} = 0 and alpha_i ~ N(w_i' phi_s, D_s). To ensure invariance to outcome
    # level (location shift) when w_i is centered, we allow an intercept mu_s per cohort
    # (equivalent to including a constant in w_i' phi_s while beta_{s1,g}=0).
    # Note: In Chib & Shimizu's data, lpop > 0 is uncentered so w_i' phi_s carries the level;
    # adding a cohort intercept phi_{s0} makes the correlated RE exact under any centering!
    W_aug = np.hstack([np.ones((N, 1), dtype=float), W])
    K_aug = W_aug.shape[1]
    phi = np.zeros((S_num + 1, K_aug), dtype=float)
    for s in range(S_num + 1):
        if idx_by_s[s].size > 0:
            phi[s, 0] = float(np.mean(Y[idx_by_s[s], 0]))

    alpha = Y[:, 0].copy()
    dy_var = float(np.var(np.diff(Y, axis=1))) / 2.0 if T > 1 else float(np.var(Y))
    dy_var = max(dy_var, 1e-4)
    y_var = max(float(np.var(Y)), 1e-4)
    if ig_rate_sig is None:
        ig_rate_sig = ig_shape_sig * dy_var
    if ig_rate_D is None:
        ig_rate_D = ig_shape_D * max(y_var - dy_var, dy_var)
    sigma2 = np.full((S_num + 1, T), dy_var, dtype=float)
    D = np.full(S_num + 1, max(y_var - dy_var, dy_var), dtype=float)

    # Prior precisions
    V_eta_inv = (1.0 / prior_var_beta) * np.eye(T - 1)
    V_gamma_inv = {s: (1.0 / prior_var_beta) * np.eye(R_s[s].shape[1]) for s in range(1, S_num + 1)}
    V_phi_inv = (1.0 / prior_var_phi) * np.eye(K_aug)

    # Output storage: cohort-time-stratum ATT draws and full cumulative diff draws
    total_iters = n_burnin + n_draws * thin
    att_store = {
        (s, g): np.empty((n_draws, T), dtype=float)
        for s in range(1, S_num + 1) for g in range(G)
    }
    delta_store = {
        (s, g): np.empty((n_draws, T), dtype=float)
        for s in range(1, S_num + 1) for g in range(G)
    }
    ones_T = np.ones(T, dtype=float)

    save_idx = 0
    for it in range(total_iters):
        # Compute Lambda_s^{-1} for all cohorts
        Lam_inv = {s: _inv_lambda(sigma2[s], D[s]) for s in range(S_num + 1)}

        # Precompute marginalized mean component W_aug @ phi_s
        w_phi = np.empty(N, dtype=float)
        for s in range(S_num + 1):
            ids = idx_by_s[s]
            if ids.size > 0:
                w_phi[ids] = W_aug[ids] @ phi[s]

        # 1. Update eta_{1g} from marginalized model (Appendix A.1.1)
        for g in range(G):
            B1g = V_eta_inv.copy()
            rhs = np.zeros(T - 1, dtype=float)
            for s in range(S_num + 1):
                ids = idx_by_sg[(s, g)]
                nsg = ids.size
                if nsg == 0:
                    continue
                L_inv_s = Lam_inv[s]
                Lt_L = L_R0.T @ L_inv_s
                B1g += nsg * (Lt_L @ L_R0)
                resid = Y[ids] - w_phi[ids, None]
                if s >= 1:
                    resid = resid - (L_Rs[s] @ gamma[(s, g)])[None, :]
                rhs += Lt_L @ resid.sum(axis=0)
            eta1[g] = _sample_mvn_precision(B1g, rhs, rng)

        # 2. Update gamma_{sg} from marginalized model (Appendix A.1.1 / B.1)
        for s in range(1, S_num + 1):
            L_inv_s = Lam_inv[s]
            LRs = L_Rs[s]
            Lt_L = LRs.T @ L_inv_s
            quad = Lt_L @ LRs
            for g in range(G):
                ids = idx_by_sg[(s, g)]
                nsg = ids.size
                Bsg = V_gamma_inv[s] + nsg * quad
                if nsg > 0:
                    resid = Y[ids] - w_phi[ids, None] - (L_R0 @ eta1[g])[None, :]
                    rhs = Lt_L @ resid.sum(axis=0)
                else:
                    rhs = np.zeros(R_s[s].shape[1], dtype=float)
                gamma[(s, g)] = _sample_mvn_precision(Bsg, rhs, rng)

        # 3. Update alpha_i from conditional model (Appendix A.1.2)
        # Compute cell-level trajectory mean traj[i, :] = L_R0 eta_{1,g_i} + 1(s_i>=1) L_Rs gamma_{s_i,g_i}
        traj = np.empty((N, T), dtype=float)
        for g in range(G):
            base_g = L_R0 @ eta1[g]
            ids0 = idx_by_sg[(0, g)]
            if ids0.size > 0:
                traj[ids0] = base_g
            for s in range(1, S_num + 1):
                ids = idx_by_sg[(s, g)]
                if ids.size > 0:
                    traj[ids] = base_g + (L_Rs[s] @ gamma[(s, g)])

        e_no_alpha = Y - traj
        for s in range(S_num + 1):
            ids = idx_by_s[s]
            if ids.size == 0:
                continue
            inv_sig = 1.0 / np.maximum(sigma2[s], 1e-10)
            inv_D = 1.0 / max(D[s], 1e-10)
            B_i = inv_D + float(np.sum(inv_sig))
            v_i = 1.0 / B_i
            m_i = v_i * (inv_D * w_phi[ids] + e_no_alpha[ids] @ inv_sig)
            alpha[ids] = m_i + np.sqrt(v_i) * rng.standard_normal(ids.size)

        # 4. Update sigma^2_{st} (Appendix A.1.2)
        e_cond = e_no_alpha - alpha[:, None]
        for s in range(S_num + 1):
            ids = idx_by_s[s]
            ns = ids.size
            if ns == 0:
                continue
            ss_t = np.sum(e_cond[ids] ** 2, axis=0)
            a_post = 0.5 * (ig_shape_sig + ns)
            b_post = 0.5 * (ig_rate_sig + ss_t)
            sigma2[s] = b_post / rng.gamma(shape=a_post, scale=1.0, size=T)

        # 5. Update phi_s and D_s (Appendix A.1.3)
        for s in range(S_num + 1):
            ids = idx_by_s[s]
            ns = ids.size
            if ns == 0:
                continue
            Ws = W_aug[ids]
            inv_D = 1.0 / max(D[s], 1e-10)
            B_phi = V_phi_inv + inv_D * (Ws.T @ Ws)
            rhs_phi = inv_D * (Ws.T @ alpha[ids])
            phi[s] = _sample_mvn_precision(B_phi, rhs_phi, rng)

            diff_a = alpha[ids] - Ws @ phi[s]
            a_D = 0.5 * (ig_shape_D + ns)
            b_D = 0.5 * (ig_rate_D + float(np.sum(diff_a ** 2)))
            D[s] = b_D / rng.gamma(shape=a_D, scale=1.0)

        # Store thinned post-burnin draws of ATT vector tau^{(sg)}_{ATT} = L_s^{post} R_s gamma_{sg}
        # and full cumulative difference vector Delta^{(sg)} = L_T R_s gamma_{sg}
        if it >= n_burnin and ((it - n_burnin) % thin == 0):
            for s in range(1, S_num + 1):
                for g in range(G):
                    att_store[(s, g)][save_idx] = L_post_Rs[s] @ gamma[(s, g)]
                    delta_store[(s, g)][save_idx] = L_Rs[s] @ gamma[(s, g)]
            save_idx += 1

    # Map draws back to (N*T, n_draws) array matching df_sorted
    tau_draws = np.zeros((N * T, n_draws), dtype=float)
    delta_draws = np.zeros((N * T, n_draws), dtype=float)
    for i in range(N):
        s = cohort_idx[i]
        if s >= 1:
            g = strata[i]
            tau_draws[i * T:(i + 1) * T, :] = att_store[(s, g)].T  # (T, n_draws)
            delta_draws[i * T:(i + 1) * T, :] = delta_store[(s, g)].T  # (T, n_draws)

    cell_draws = {}
    for s_idx, cval in enumerate(treated_cohort_vals, start=1):
        t_start = cohort_start_tidx[s_idx]
        for g in range(G):
            for t_idx in range(t_start, T):
                cell_draws[(float(cval), float(times[t_idx]), int(g))] = att_store[(s_idx, g)][:, t_idx]

    df_out = df_sorted.copy()
    df_out["_stratum"] = np.repeat(strata, T)
    return {
        "tau_draws": tau_draws,
        "delta_draws": delta_draws,
        "cell_draws": cell_draws,
        "df": df_out,
        "strata_unit": strata,
        "cohorts": treated_cohort_vals,
        "times": times,
    }
