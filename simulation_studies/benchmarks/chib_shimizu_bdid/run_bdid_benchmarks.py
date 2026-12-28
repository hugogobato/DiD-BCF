#!/usr/bin/env python3
"""Run Chib and Shimizu (2025/2026) BDID benchmarks across canonical and staggered designs.

Uses the exact same seeds (rep = 0..R-1) and DGP parameters from
``did_bcf_revision.config`` and ``did_bcf_revision.dgps`` as the main DiD-BCF
campaign and existing benchmarks.
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
SIM_ROOT = HERE.parent.parent
sys.path.insert(0, str(SIM_ROOT))

from did_bcf_revision.config import BASE_N, get_experiment
from did_bcf_revision.dgps import generate_canonical_did, generate_staggered_did, true_estimands
from did_bcf_revision.did_bcf import _summarise, _surface_record
from did_bcf_revision.metrics import compute_metrics, surface_metrics
from benchmarks.chib_shimizu_bdid.bdid import fit_bdid

SCENARIOS = [
    "B1_baseline",
    "B1_strong_confounder",
    "B1_serial_corr",
    "B1_selection_obs",
    "D_staggered",
]
DEGREES = (1, 2, 3)
COVARIATES = ["X1", "X2", "X3", "X4", "X5"]


def _run_one(task: tuple[str, int, int, int, int, int, int, bool, str]) -> list[dict]:
    scenario, deg, N, rep, n_draws, n_burnin, thin, pre_pt, strata_mode = task
    exp = get_experiment(scenario)
    gen = generate_canonical_did if exp.dgp == "canonical" else generate_staggered_did
    params = {**exp.dgp_params, "n_units": int(N), "linearity_degree": int(deg)}
    df = gen(seed=int(rep), **params)

    fit = fit_bdid(
        df,
        covariates=COVARIATES,
        strata_mode=strata_mode,
        unit_col="unit_id",
        time_col="time",
        outcome_col="Y",
        cohort_col="cohort",
        pre_pt=pre_pt,
        n_draws=n_draws,
        n_burnin=n_burnin,
        thin=thin,
        seed=int(rep) * 100 + int(deg),
    )

    df_fit = fit["df"]
    tau_draws = fit["tau_draws"]
    catt = np.full_like(tau_draws, np.nan)
    treated_mask = (df_fit["D"].to_numpy() == 1)
    catt[treated_mask] = tau_draws[treated_mask]

    treated_post = df_fit[df_fit["D"] == 1].copy()
    truth = true_estimands(df_fit)[["estimand_type", "estimand_id", "true"]]
    truth_map = {
        (r.estimand_type, r.estimand_id): float(r.true)
        for r in truth.itertuples(index=False)
    }

    records = []

    def add(etype, eid, g, t, k, rows):
        rows = np.asarray(rows)
        if rows.size == 0:
            return
        draws = np.nanmean(catt[rows, :], axis=0)
        rec = {
            "dgp": exp.dgp,
            "setting": scenario,
            "linearity_degree": int(deg),
            "N": int(N),
            "rep": int(rep),
            "spec": f"bdid_{strata_mode}_prept{int(pre_pt)}",
            "estimand_type": etype,
            "estimand_id": eid,
            "g": g,
            "t": t,
            "k": k,
            "true": truth_map.get((etype, eid), np.nan),
            "method": "bdid",
        }
        rec.update(_summarise(draws))
        records.append(rec)

    for (g, t), grp in treated_post.groupby(["cohort", "time"]):
        add("GATT", f"g={g:g}_t={int(t)}", float(g), int(t), int(t - g), grp.index.to_numpy())
    for k, grp in treated_post.groupby("event_time"):
        add("ES", f"k={int(k)}", np.nan, np.nan, int(k), grp.index.to_numpy())
    add("ATT", "ATT", np.nan, np.nan, np.nan, treated_post.index.to_numpy())

    surf = _surface_record(df_fit, catt, "bdid")
    if surf is not None:
        surf.update({
            "dgp": exp.dgp,
            "setting": scenario,
            "linearity_degree": int(deg),
            "N": int(N),
            "rep": int(rep),
            "spec": f"bdid_{strata_mode}_prept{int(pre_pt)}",
            "true": np.nan,
        })
        records.append(surf)

    return records


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--reps", type=int, default=100)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--n-draws", type=int, default=1000)
    parser.add_argument("--n-burnin", type=int, default=300)
    parser.add_argument("--thin", type=int, default=1)
    parser.add_argument("--strata-mode", type=str, default="x1_x2_median")
    parser.add_argument("--pre-pt", action="store_true", default=True)
    parser.add_argument("--scenarios", nargs="+", default=SCENARIOS)
    parser.add_argument("--degrees", nargs="+", type=int, default=list(DEGREES))
    args = parser.parse_args()

    out_dir = HERE / "results"
    out_dir.mkdir(parents=True, exist_ok=True)

    tasks = [
        (scen, deg, BASE_N, rep, args.n_draws, args.n_burnin, args.thin, args.pre_pt, args.strata_mode)
        for scen in args.scenarios
        for deg in args.degrees
        for rep in range(args.reps)
    ]
    print(f"[BDID] Launching {len(tasks)} fits across {args.workers} workers...", flush=True)
    t0 = time.time()
    all_records: list[dict] = []
    done = 0
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(_run_one, t) for t in tasks]
        for fut in as_completed(futs):
            all_records.extend(fut.result())
            done += 1
            if done % 150 == 0 or done == len(tasks):
                elapsed = time.time() - t0
                print(f"[BDID] {done}/{len(tasks)} done in {elapsed:.1f}s", flush=True)

    per_rep = pd.DataFrame.from_records(all_records)
    per_rep = per_rep.sort_values(
        ["setting", "linearity_degree", "N", "rep", "estimand_type", "estimand_id"]
    ).reset_index(drop=True)
    per_rep.to_csv(out_dir / "bdid_per_replication.csv", index=False)

    scalar = compute_metrics(per_rep)
    scalar["result_origin"] = "revision_bdid_2026"
    scalar.to_csv(out_dir / "bdid_scalar_metrics.csv", index=False)

    surf = surface_metrics(per_rep)
    surf["result_origin"] = "revision_bdid_2026"
    surf.to_csv(out_dir / "bdid_surface_metrics.csv", index=False)

    print(f"[BDID] Completed in {time.time() - t0:.1f}s. Saved to {out_dir}", flush=True)
    print("\n--- BDID Pooled ATT Summary ---")
    att = scalar[(scalar["estimand_type"] == "ATT") & (scalar["estimand_id"] == "ATT")]
    print(att[["setting", "linearity_degree", "bias", "rmse", "cover95", "len95"]].to_string(index=False))
    print("\n--- BDID CATT Surface Summary ---")
    print(surf[["setting", "linearity_degree", "surf_rmse_mean", "surf_cover95_mean", "surf_len95_mean"]].to_string(index=False))


if __name__ == "__main__":
    main()
