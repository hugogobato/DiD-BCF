#!/usr/bin/env python3
"""Empirical application sensitivity & cross-method reconciliation on MPDTA.

Addresses two key methodological checks on the U.S. county minimum-wage panel:
1. Effect-forest shrinkage prior sensitivity for DiD-BCF (testing whether the
   absence of a significant aggregate population-tercile gradient persists when
   relaxing the strong default BCF treatment-effect shrinkage).
2. Direct cohort-by-time-by-population reconciliation with Chib & Shimizu
   (2025/2026) BDID (using their exact median log-population cutoff lpop=3.2578)
   and LongBet (Wang, Martinez & Hahn, 2024).

Writes results into ``empirical_application/results/`` and ready-to-compile
LaTeX tables into ``empirical_application/tables/``.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parent
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "simulation_studies"))

from didbcf_structured import StructuredDiDBCF
from didbcf_structured.design import PanelColumns
from didbcf_structured.priors import EFFECT_PRIOR, ForestPrior, GlobalPrior
from benchmarks.chib_shimizu_bdid.bdid import fit_bdid

CHIB_SHIMIZU_CUTOFF = 3.2578


def _pct(x: np.ndarray | float) -> np.ndarray | float:
    return 100.0 * (np.exp(x) - 1.0)


def _summ_draws(draws: np.ndarray) -> dict:
    p_tail = min(float(np.mean(draws > 0.0)), float(np.mean(draws < 0.0)))
    lo, hi = np.quantile(draws, [0.025, 0.975])
    return {
        "mean_log": float(np.mean(draws)),
        "sd_log": float(np.std(draws, ddof=1)),
        "lo95_log": float(lo),
        "hi95_log": float(hi),
        "mean_pct": float(_pct(np.mean(draws))),
        "lo95_pct": float(_pct(lo)),
        "hi95_pct": float(_pct(hi)),
        "p_tail": p_tail,
        "p_bayes": min(1.0, 2.0 * p_tail),
    }


def load_mpdta() -> pd.DataFrame:
    df = pd.read_csv(HERE / "mpdta.csv")
    df = df.rename(columns={"countyreal": "unit_id", "year": "time", "lemp": "Y"})
    df["cohort"] = np.where(df["first.treat"] == 0, np.inf, df["first.treat"].astype(float))
    df["D"] = ((df["cohort"] < np.inf) & (df["time"] >= df["cohort"])).astype(int)
    df = df.sort_values(["unit_id", "time"]).reset_index(drop=True)

    # All-county population terciles matching the primary application
    u = df.drop_duplicates("unit_id")
    q1, q2 = u["lpop"].quantile([1.0 / 3.0, 2.0 / 3.0]).to_numpy()
    df["lpop_tercile"] = np.where(df["lpop"] <= q1, 1, np.where(df["lpop"] <= q2, 2, 3))
    # Chib & Shimizu (2025/2026) binary population strata (Table 3: lpop < 3.2578)
    df["cs_stratum"] = np.where(df["lpop"] < CHIB_SHIMIZU_CUTOFF, 1, 2)
    return df


def extract_summaries(df: pd.DataFrame, tau_draws: np.ndarray, label: str) -> tuple[list[dict], list[dict], list[dict]]:
    """Extract (tercile GATEs, pairwise contrasts, cohort-time-stratum cells)."""
    tr = df["D"].to_numpy() == 1
    gate_rows = []
    contrast_rows = []
    cell_rows = []

    # Overall & Tercile GATEs
    subsets = [
        ("All treated", tr),
        ("Small population", tr & (df["lpop_tercile"].to_numpy() == 1)),
        ("Medium population", tr & (df["lpop_tercile"].to_numpy() == 2)),
        ("High population", tr & (df["lpop_tercile"].to_numpy() == 3)),
        ("CS Small (lpop < 3.2578)", tr & (df["cs_stratum"].to_numpy() == 1)),
        ("CS Large (lpop >= 3.2578)", tr & (df["cs_stratum"].to_numpy() == 2)),
    ]
    draws_by_name = {}
    for name, mask in subsets:
        d = tau_draws[mask].mean(axis=0)
        draws_by_name[name] = d
        row = {"model": label, "group": name, "n_obs": int(mask.sum())}
        row.update(_summ_draws(d))
        gate_rows.append(row)

    # Pairwise contrasts (terciles + Chib-Shimizu median split)
    pairs = [
        ("High - Medium", "High population", "Medium population"),
        ("High - Small", "High population", "Small population"),
        ("Medium - Small", "Medium population", "Small population"),
        ("CS Large - CS Small (All)", "CS Large (lpop >= 3.2578)", "CS Small (lpop < 3.2578)"),
    ]
    for cname, a, b in pairs:
        diff = draws_by_name[a] - draws_by_name[b]
        row = {"model": label, "contrast": cname}
        row.update(_summ_draws(diff))
        contrast_rows.append(row)

    # Cohort-by-time-by-CS-stratum cells (exact 14 cells of Chib & Shimizu Table 4)
    for g_val in (2004, 2006, 2007):
        g_mask = tr & (df["cohort"].to_numpy() == float(g_val))
        # Cohort-level CS Large - Small contrast
        s1_coh = g_mask & (df["cs_stratum"].to_numpy() == 1)
        s2_coh = g_mask & (df["cs_stratum"].to_numpy() == 2)
        if s1_coh.any() and s2_coh.any():
            diff_c = tau_draws[s2_coh].mean(axis=0) - tau_draws[s1_coh].mean(axis=0)
            row = {"model": label, "contrast": f"Cohort {g_val}: Large - Small"}
            row.update(_summ_draws(diff_c))
            contrast_rows.append(row)

        for t_val in range(g_val, 2008):
            for st in (1, 2):
                m = g_mask & (df["time"].to_numpy() == t_val) & (df["cs_stratum"].to_numpy() == st)
                if not m.any():
                    continue
                d = tau_draws[m].mean(axis=0)
                row = {
                    "model": label,
                    "cohort": g_val,
                    "time": t_val,
                    "cs_stratum": st,
                    "stratum_label": "Small" if st == 1 else "Large",
                    "n_counties": int(m.sum()),
                }
                row.update(_summ_draws(d))
                cell_rows.append(row)

    return gate_rows, contrast_rows, cell_rows


def run_longbet_mpdta(df: pd.DataFrame) -> np.ndarray:
    """Run official google/longbet on mpdta and return (N*T, S) tau_draws."""
    with tempfile.TemporaryDirectory(prefix="longbet_mpdta_") as td:
        in_csv = Path(td) / "mpdta_in.csv"
        out_csv = Path(td) / "longbet_tau_draws.csv"
        df[["unit_id", "time", "cohort", "D", "lpop", "Y", "first.treat"]].to_csv(in_csv, index=False)

        r_code = f"""
.libPaths(c(path.expand("~/R/library"), .libPaths()))
suppressPackageStartupMessages(library(longbet))
df <- read.csv("{in_csv}", stringsAsFactors = FALSE)
df <- df[order(df$unit_id, df$time), ]
units <- sort(unique(df$unit_id))
times <- sort(unique(df$time))
N <- length(units); Tt <- length(times)
Y <- matrix(df$Y, nrow = N, ncol = Tt, byrow = TRUE)
Z <- matrix(df$D, nrow = N, ncol = Tt, byrow = TRUE)
df_u <- df[seq(1L, nrow(df), by = Tt), ]
# LongBet requires a categorical feature to avoid memory bug when pcat=0; include dummy or cohort in x_trt.
# Add a harmless binary median indicator as categorical in x_con (pcat=1), matching LongBet README note.
lpop_num <- as.numeric(df_u$lpop)
lpop_bin <- as.numeric(lpop_num >= 3.2578)
X_con <- cbind(lpop_num, lpop_bin)
coh_cat <- as.numeric(factor(df_u$first.treat))
X_trt <- cbind(lpop_num, lpop_bin, coh_cat)
set.seed(42)
fit <- suppressMessages(suppressWarnings(
  longbet(y = Y, x = X_con, x_trt = X_trt, z = Z, t = seq_len(Tt),
          pcat = 1L, pcat_trt = 2L,
          num_sweeps = 200L, num_burnin = 50L,
          num_trees_pr = 50L, num_trees_trt = 50L,
          split_time_ps = TRUE, split_time_trt = TRUE)
))
pred <- suppressMessages(suppressWarnings(
  predict.longbet(fit, X_con, X_trt, Z, t = seq_len(Tt))
))
tau_arr <- pred$tauhats
S <- dim(tau_arr)[3]
tau_mat <- matrix(aperm(tau_arr, c(2, 1, 3)), nrow = N * Tt, ncol = S)
write.table(tau_mat, "{out_csv}", sep = ",", row.names = FALSE, col.names = FALSE)
"""
        r_file = Path(td) / "run_lb.R"
        r_file.write_text(r_code)
        res = subprocess.run(["Rscript", str(r_file)], capture_output=True, text=True)
        if res.returncode != 0:
            raise RuntimeError(f"LongBet mpdta failed:\n{res.stdout}\n{res.stderr}")
        return np.loadtxt(out_csv, delimiter=",")


def _run_didbcf_worker(args: tuple) -> tuple[str, list[dict], list[dict], list[dict], float]:
    label, eprior_kwargs = args
    t1 = time.time()
    df = load_mpdta()
    cols = PanelColumns(unit="unit_id", time="time", outcome="Y", cohort="cohort", treated="D")
    eprior = EFFECT_PRIOR if eprior_kwargs is None else ForestPrior(**eprior_kwargs)
    model = StructuredDiDBCF(
        effect_prior=eprior,
        global_prior=GlobalPrior(sigma2_shape=2.0, sigma2_rate=1.0),
        rfx="unit",
    )
    model.sample(
        df,
        covariates=["lpop"],
        effect_modifiers=["lpop"],
        cols=cols,
        effect_by_cohort=True,
        num_gfr=50,
        num_burnin=0,
        num_mcmc=500,
        keep_every=5,
        num_chains=3,
        seed=0,
    )
    g, c, cells = extract_summaries(model.df, model.tau_draws, label)
    return label, g, c, cells, time.time() - t1


def _run_bdid_worker(args: tuple) -> tuple[str, list[dict], list[dict], list[dict], float]:
    pre_pt, label = args
    t1 = time.time()
    df = load_mpdta()
    res_bdid = fit_bdid(
        df, covariates=["lpop"], strata_mode="lpop_chib_shimizu",
        unit_col="unit_id", time_col="time", outcome_col="Y", cohort_col="cohort",
        pre_pt=pre_pt, n_draws=1500, n_burnin=500, thin=2, seed=42,
    )
    g, c, cells = extract_summaries(res_bdid["df"], res_bdid["tau_draws"], label)
    return label, g, c, cells, time.time() - t1


def _run_longbet_worker(_: None) -> tuple[str, list[dict], list[dict], list[dict], float]:
    t1 = time.time()
    df = load_mpdta()
    lb_draws = run_longbet_mpdta(df)
    g, c, cells = extract_summaries(df, lb_draws, "LongBet")
    return "LongBet", g, c, cells, time.time() - t1


def main():
    from concurrent.futures import ProcessPoolExecutor, as_completed

    t0 = time.time()
    all_gates, all_contrasts, all_cells = [], [], []

    didbcf_specs = [
        ("DiD-BCF (Default: a=0.25, b=3, fixed)", None),
        ("DiD-BCF (Moderate: a=0.50, b=2, fixed)", dict(
            num_trees=100, alpha=0.50, beta=2.0, max_depth=5,
            sample_leaf_scale=False, leaf_scale_init=1.0 / 100.0, calibration="effect",
        )),
        ("DiD-BCF (Adaptive: a=0.50, b=2, IG leaf)", dict(
            num_trees=100, alpha=0.50, beta=2.0, max_depth=5,
            sample_leaf_scale=True, leaf_scale_init=1.0 / 100.0,
            leaf_scale_shape=3.0, leaf_scale_rate=1.0 / 100.0, calibration="effect",
        )),
        ("DiD-BCF (Weak: a=0.95, b=2, IG leaf)", dict(
            num_trees=100, alpha=0.95, beta=2.0, max_depth=8,
            sample_leaf_scale=True, leaf_scale_init=2.0 / 100.0,
            leaf_scale_shape=3.0, leaf_scale_rate=2.0 / 100.0, calibration="effect",
        )),
    ]
    bdid_specs = [
        (True, "BDID (G=2, prePT=1)"),
        (False, "BDID (G=2, prePT=0)"),
    ]

    print("[mpdta] Launching all 7 models (4 DiD-BCF priors + 2 BDID + LongBet) in parallel across 6 workers...", flush=True)
    with ProcessPoolExecutor(max_workers=6) as ex:
        futs = []
        for sp in didbcf_specs:
            futs.append(ex.submit(_run_didbcf_worker, sp))
        for sp in bdid_specs:
            futs.append(ex.submit(_run_bdid_worker, sp))
        futs.append(ex.submit(_run_longbet_worker, None))

        results_map = {}
        for fut in as_completed(futs):
            label, g, c, cells, dt = fut.result()
            results_map[label] = (g, c, cells)
            print(f"  [DONE] {label} in {dt:.1f}s | Overall ATT={g[0]['mean_pct']:+.2f}% [{g[0]['lo95_pct']:+.2f}%, {g[0]['hi95_pct']:+.2f}%]", flush=True)

    # Preserve deterministic model order
    ordered_labels = [sp[0] for sp in didbcf_specs] + [sp[1] for sp in bdid_specs] + ["LongBet"]
    for label in ordered_labels:
        g, c, cells = results_map[label]
        all_gates.extend(g)
        all_contrasts.extend(c)
        all_cells.extend(cells)

    res_dir = HERE / "results"
    res_dir.mkdir(parents=True, exist_ok=True)
    gates_df = pd.DataFrame(all_gates)
    contrasts_df = pd.DataFrame(all_contrasts)
    cells_df = pd.DataFrame(all_cells)

    gates_df.to_csv(res_dir / "application_effect_prior_and_comparators_gates.csv", index=False)
    contrasts_df.to_csv(res_dir / "application_effect_prior_and_comparators_contrasts.csv", index=False)
    cells_df.to_csv(res_dir / "application_cohort_stratum_reconciliation.csv", index=False)

    print(f"\n[mpdta] All completed in {time.time()-t0:.1f}s.")
    print("\n=== Overall & Tercile GATEs ===")
    print(gates_df[gates_df["group"].isin(["All treated", "Small population", "Medium population", "High population"])][
        ["model", "group", "mean_pct", "lo95_pct", "hi95_pct", "p_bayes"]
    ].to_string(index=False))

    print("\n=== Contrasts (Terciles & Cohort-Level Small vs Large) ===")
    print(contrasts_df[["model", "contrast", "mean_log", "lo95_log", "hi95_log", "p_bayes"]].to_string(index=False))

    print("\n=== Cohort 2004 Cells (Small vs Large) ===")
    c04 = cells_df[cells_df["cohort"] == 2004]
    print(c04[["model", "time", "stratum_label", "mean_log", "lo95_log", "hi95_log"]].to_string(index=False))


if __name__ == "__main__":
    main()
