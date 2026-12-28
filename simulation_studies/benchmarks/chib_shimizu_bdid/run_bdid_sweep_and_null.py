#!/usr/bin/env python3
"""Run Chib and Shimizu (2025/2026) BDID on B1_null, B2_sweep, and B2_sweep_serial.

Runs BDID (pre_pt=True, strata_mode="x1_x2_median", n_draws=1000, n_burnin=300, thin=1) on:
  * B1_null: N=200, d in {1, 2, 3}, R=200 (seeds 0..199)
  * B2_sweep: N in {50, 100, 400, 800}, d in {1, 2, 3}, R=100 (seeds 0..99)
    + copies/relabels already-completed N=200 B1_baseline rows (verified identical DGP)
  * B2_sweep_serial: N in {50, 100, 400, 800}, d in {1, 2, 3}, R=100 (seeds 0..99)
    + copies/relabels already-completed N=200 B1_serial_corr rows (verified identical DGP)

Merges all new scalar and surface metrics with the existing ``bdid_scalar_metrics.csv``
and ``bdid_surface_metrics.csv`` into ``bdid_all_scalar_metrics.csv`` and
``bdid_all_surface_metrics.csv`` while keeping the original files untouched.
"""

from __future__ import annotations

import argparse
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

DEGREES = (1, 2, 3)
SWEEP_FRESH_NS = (50, 100, 400, 800)
COVARIATES = ["X1", "X2", "X3", "X4", "X5"]
RESULT_ORIGIN = "revision_bdid_2026"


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

    spec = f"bdid_{strata_mode}_prept{int(pre_pt)}"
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
            "spec": spec,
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
            "spec": spec,
            "true": np.nan,
        })
        records.append(surf)

    return records


def _verify_relabel_equivalence():
    b1_base = get_experiment("B1_baseline").dgp_params
    b2_sweep = get_experiment("B2_sweep").dgp_params
    assert b1_base == b2_sweep, f"DGP mismatch B1_baseline vs B2_sweep: {b1_base} != {b2_sweep}"

    b1_ser = get_experiment("B1_serial_corr").dgp_params
    b2_ser = get_experiment("B2_sweep_serial").dgp_params
    assert b1_ser == b2_ser, f"DGP mismatch B1_serial_corr vs B2_sweep_serial: {b1_ser} != {b2_ser}"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--null-reps", type=int, default=200)
    parser.add_argument("--sweep-reps", type=int, default=100)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--n-draws", type=int, default=1000)
    parser.add_argument("--n-burnin", type=int, default=300)
    parser.add_argument("--thin", type=int, default=1)
    parser.add_argument("--strata-mode", type=str, default="x1_x2_median")
    parser.add_argument("--pre-pt", action="store_true", default=True)
    args = parser.parse_args()

    _verify_relabel_equivalence()

    out_dir = HERE / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    spec = f"bdid_{args.strata_mode}_prept{int(args.pre_pt)}"

    # Load existing completed BDID results
    orig_per_path = out_dir / "bdid_per_replication.csv"
    orig_scalar_path = out_dir / "bdid_scalar_metrics.csv"
    orig_surface_path = out_dir / "bdid_surface_metrics.csv"
    orig_per = pd.read_csv(orig_per_path)
    orig_scalar = pd.read_csv(orig_scalar_path)
    orig_surface = pd.read_csv(orig_surface_path)

    # Build fresh task list
    tasks: list[tuple[str, int, int, int, int, int, int, bool, str]] = []
    # 1. B1_null (N=200, d in {1,2,3}, R=200)
    for deg in DEGREES:
        for rep in range(args.null_reps):
            tasks.append(("B1_null", deg, BASE_N, rep,
                          args.n_draws, args.n_burnin, args.thin, args.pre_pt, args.strata_mode))
    # 2. B2_sweep & B2_sweep_serial (N in {50, 100, 400, 800}, d in {1,2,3}, R=100)
    for scen in ("B2_sweep", "B2_sweep_serial"):
        for N in SWEEP_FRESH_NS:
            for deg in DEGREES:
                for rep in range(args.sweep_reps):
                    tasks.append((scen, deg, N, rep,
                                  args.n_draws, args.n_burnin, args.thin, args.pre_pt, args.strata_mode))

    print(f"[BDID-SWEEP/NULL] Launching {len(tasks)} fits across {args.workers} workers...", flush=True)
    t0 = time.time()
    all_records: list[dict] = []
    done = 0
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(_run_one, t) for t in tasks]
        for fut in as_completed(futs):
            all_records.extend(fut.result())
            done += 1
            if done % 300 == 0 or done == len(tasks):
                elapsed = time.time() - t0
                print(f"[BDID-SWEEP/NULL] {done}/{len(tasks)} done in {elapsed:.1f}s", flush=True)

    fresh_per = pd.DataFrame.from_records(all_records)

    # Relabel N=200 B1_baseline -> B2_sweep and B1_serial_corr -> B2_sweep_serial
    relabel_frames = []
    for src_scen, dst_scen in (("B1_baseline", "B2_sweep"), ("B1_serial_corr", "B2_sweep_serial")):
        sub = orig_per[
            (orig_per["setting"] == src_scen)
            & (orig_per["N"] == BASE_N)
            & (orig_per["spec"] == spec)
            & (orig_per["rep"] < args.sweep_reps)
        ].copy()
        assert sub["rep"].nunique() == args.sweep_reps, f"Expected {args.sweep_reps} reps for {src_scen}"
        assert set(sub["linearity_degree"].unique()) == set(DEGREES), f"Missing degrees for {src_scen}"
        sub["setting"] = dst_scen
        relabel_frames.append(sub)

    new_per = pd.concat([fresh_per] + relabel_frames, ignore_index=True)
    new_per = new_per.sort_values(
        ["setting", "linearity_degree", "N", "rep", "estimand_type", "estimand_id"]
    ).reset_index(drop=True)
    new_per.to_csv(out_dir / "bdid_sweep_and_null_per_replication.csv", index=False)

    new_scalar = compute_metrics(new_per)
    new_scalar["result_origin"] = RESULT_ORIGIN
    new_scalar = new_scalar.sort_values(
        ["setting", "linearity_degree", "N", "estimand_type", "estimand_id"]
    ).reset_index(drop=True)
    new_scalar.to_csv(out_dir / "bdid_sweep_and_null_scalar_metrics.csv", index=False)

    new_surface = surface_metrics(new_per)
    new_surface["result_origin"] = RESULT_ORIGIN
    new_surface = new_surface.sort_values(
        ["setting", "linearity_degree", "N"]
    ).reset_index(drop=True)
    new_surface.to_csv(out_dir / "bdid_sweep_and_null_surface_metrics.csv", index=False)

    # Merge with existing bdid_scalar_metrics.csv and bdid_surface_metrics.csv
    all_scalar = pd.concat([orig_scalar, new_scalar], ignore_index=True)
    scalar_key = ["dgp", "setting", "linearity_degree", "N", "spec",
                  "estimand_type", "estimand_id", "method"]
    assert not all_scalar.duplicated(scalar_key).any(), "Duplicate rows in merged bdid_all_scalar_metrics!"
    all_scalar = all_scalar.sort_values(scalar_key).reset_index(drop=True)
    all_scalar.to_csv(out_dir / "bdid_all_scalar_metrics.csv", index=False)

    all_surface = pd.concat([orig_surface, new_surface], ignore_index=True)
    surface_key = ["dgp", "setting", "linearity_degree", "N", "spec", "method"]
    assert not all_surface.duplicated(surface_key).any(), "Duplicate rows in merged bdid_all_surface_metrics!"
    all_surface = all_surface.sort_values(surface_key).reset_index(drop=True)
    all_surface.to_csv(out_dir / "bdid_all_surface_metrics.csv", index=False)

    elapsed = time.time() - t0
    print(f"[BDID-SWEEP/NULL] Completed in {elapsed:.1f}s. Saved to {out_dir}", flush=True)

    print("\n--- BDID Sharp Null (B1_null) ATT Summary ---")
    null_att = new_scalar[
        (new_scalar["setting"] == "B1_null")
        & (new_scalar["estimand_type"] == "ATT")
        & (new_scalar["estimand_id"] == "ATT")
    ]
    print(null_att[[
        "setting", "linearity_degree", "N", "n_reps", "bias", "rmse",
        "cover95", "reject05", "reject10", "sd_ratio", "len95"
    ]].to_string(index=False))

    print("\n--- BDID Sweep ATT Summary (d=1, 3) ---")
    sw_att = new_scalar[
        (new_scalar["setting"].isin(["B2_sweep", "B2_sweep_serial"]))
        & (new_scalar["estimand_type"] == "ATT")
        & (new_scalar["estimand_id"] == "ATT")
        & (new_scalar["linearity_degree"].isin([1, 3]))
    ]
    print(sw_att[[
        "setting", "linearity_degree", "N", "n_reps", "bias", "rmse",
        "cover95", "sd_ratio", "len95"
    ]].to_string(index=False))

    print("\n--- BDID Sweep CATT Surface Summary (d=1, 3) ---")
    sw_surf = new_surface[
        (new_surface["setting"].isin(["B2_sweep", "B2_sweep_serial"]))
        & (new_surface["linearity_degree"].isin([1, 3]))
    ]
    print(sw_surf[[
        "setting", "linearity_degree", "N", "n_reps",
        "surf_rmse_mean", "surf_cover95_mean", "surf_len95_mean"
    ]].to_string(index=False))


if __name__ == "__main__":
    main()
