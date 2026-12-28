#!/usr/bin/env python3
"""Run Chib and Shimizu (2025/2026) BDID pre-trend diagnostics (pre_pt=False).

Evaluates BDID with unrestricted pre-treatment increments (pre_pt=False) and
G=2 strata defined by X1 in {0, 1} across all 10 PT_* scenarios at linearity
degrees d in {1, 3}, N=200, R=200 replications (exact seeds 0..199).

Algebraic identity:
    In BDID with pre_pt=False, Delta_{sg}(t) = (L_T R_0 gamma_{sg})_t is the
    cumulative treated-minus-control increment difference from period 1 to t.
    Subtracting Delta_{sg}(g - 1) (event time k = -1) yields the exact BDID
    pseudo-lead lambda_{sg}(t - g) normalized at k = -1, which feeds directly
    into ``did_bcf_revision.pretrend.pretrend_estimands``.
"""

from __future__ import annotations

import argparse
import math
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
from did_bcf_revision.dgps import generate_canonical_did
from did_bcf_revision.metrics import compute_metrics
from did_bcf_revision.pretrend import PretrendFit, pretrend_estimands, true_pretrend
from benchmarks.chib_shimizu_bdid.bdid import fit_bdid

PT_SETTINGS = (
    "PT_conditional",
    "PT_hold",
    "PT_violation_a20",
    "PT_violation_g05",
    "PT_violation_g10",
    "PT_violation_g20",
    "PT_violation_g40",
    "PT_violation_het10",
    "PT_violation_het20",
    "PT_violation_het40",
)
PT_DEGREES = (1, 3)
COVARIATES = ["X1", "X2", "X3", "X4", "X5"]
X1_SUBGROUPS = {
    "X1=0": lambda d: d["X1"] <= 0.5,
    "X1=1": lambda d: d["X1"] > 0.5,
}
SPEC_NAME = "bdid_x1_binary_prept0"
RESULT_ORIGIN = "revision_bdid_2026"


def _wilson95(successes: int, n: int) -> tuple[float, float]:
    if n <= 0:
        return np.nan, np.nan
    z = 1.959963984540054
    p = successes / n
    z2 = z * z
    denom = 1.0 + z2 / n
    centre = (p + z2 / (2.0 * n)) / denom
    half = z * math.sqrt(p * (1.0 - p) / n + z2 / (4.0 * n * n)) / denom
    return max(0.0, centre - half), min(1.0, centre + half)


def _rate_record(p_values: pd.Series | np.ndarray) -> tuple[float, int, int, float, float]:
    values = pd.to_numeric(pd.Series(p_values), errors="coerce").to_numpy(float)
    values = values[np.isfinite(values)]
    n = int(values.size)
    if n == 0:
        return np.nan, 0, 0, np.nan, np.nan
    count = int(np.sum(values < 0.025))
    lo, hi = _wilson95(count, n)
    return count / n, count, n, lo, hi


def _run_one(task: tuple[str, int, int, int, int, int, int]) -> list[dict]:
    scenario, deg, N, rep, n_draws, n_burnin, thin = task
    exp = get_experiment(scenario)
    params = {**exp.dgp_params, "n_units": int(N), "linearity_degree": int(deg)}
    df = generate_canonical_did(seed=int(rep), **params)

    fit = fit_bdid(
        df,
        covariates=COVARIATES,
        strata_mode="x1_binary",
        unit_col="unit_id",
        time_col="time",
        outcome_col="Y",
        cohort_col="cohort",
        pre_pt=False,
        n_draws=n_draws,
        n_burnin=n_burnin,
        thin=thin,
        seed=int(rep) * 100 + int(deg),
    )

    df_fit = fit["df"]
    row_of = {
        (int(u), int(t)): idx
        for idx, (u, t) in enumerate(zip(df_fit["unit_id"], df_fit["time"]))
    }
    pfit = PretrendFit(
        df=df_fit,
        tau_draws=fit["delta_draws"],
        row_of=row_of,
        ref_k=-1,
        spec=SPEC_NAME,
    )
    est = pretrend_estimands(pfit, subgroups=X1_SUBGROUPS)
    truth = true_pretrend(df_fit, ref_k=-1)
    merged = est.merge(truth, on=["estimand_type", "estimand_id"], how="left")
    merged["method"] = "bdid"
    merged["dgp"] = exp.dgp
    merged["setting"] = scenario
    merged["linearity_degree"] = int(deg)
    merged["N"] = int(N)
    merged["rep"] = int(rep)
    merged["spec"] = SPEC_NAME

    col_order = [
        "dgp", "setting", "linearity_degree", "N", "rep", "spec",
        "estimand_type", "estimand_id", "g", "t", "k", "true", "method",
        "post_mean", "sd", "q025", "q05", "q95", "q975", "p_bayes",
    ]
    return merged[col_order].to_dict(orient="records")


def _build_pretrend_summary(per_rep: pd.DataFrame, scalar: pd.DataFrame,
                            settings: tuple[str, ...], degrees: tuple[int, ...],
                            expected_reps: int) -> pd.DataFrame:
    rows = []
    for setting in settings:
        for degree in degrees:
            group = per_rep[
                (per_rep["setting"] == setting)
                & (per_rep["linearity_degree"] == degree)
                & (per_rep["method"] == "bdid")
            ]
            slope_m = scalar[
                (scalar["setting"] == setting)
                & (scalar["linearity_degree"] == degree)
                & (scalar["method"] == "bdid")
                & (scalar["estimand_type"] == "PRE")
                & (scalar["estimand_id"] == "slope")
            ]
            if len(slope_m) != 1:
                raise ValueError(f"Expected 1 PRE/slope metric row for {setting}/d{degree}, got {len(slope_m)}")
            metric = slope_m.iloc[0]

            decisions = {}
            for tag, etype, eid in (
                ("slope", "PRE", "slope"),
                ("subgroup", "PRE_SUBC", "X1_slope"),
                ("anyk", "PRE", "any_bonf"),
            ):
                p = group[
                    (group["estimand_type"] == etype)
                    & (group["estimand_id"] == eid)
                ]["p_bayes"]
                rate, count, n, lo, hi = _rate_record(p)
                if n != expected_reps:
                    raise ValueError(
                        f"Expected n={expected_reps} for {setting}/d{degree}/{etype}/{eid}, got {n}"
                    )
                decisions[tag] = (rate, count, n, lo, hi)

                # Cross-check against compute_metrics reject05
                m_row = scalar[
                    (scalar["setting"] == setting)
                    & (scalar["linearity_degree"] == degree)
                    & (scalar["method"] == "bdid")
                    & (scalar["estimand_type"] == etype)
                    & (scalar["estimand_id"] == eid)
                ].iloc[0]
                if not math.isclose(rate, float(m_row["reject05"]), rel_tol=0.0, abs_tol=1e-12):
                    raise ValueError(f"reject05 mismatch for {setting}/d{degree}/{etype}/{eid}")

            slope = decisions["slope"]
            rows.append({
                "setting": setting,
                "linearity_degree": int(degree),
                "method": "bdid",
                "slope_detect": slope[0],
                "slope_count": slope[1],
                "slope_n": slope[2],
                "slope_wilson95_lower": slope[3],
                "slope_wilson95_upper": slope[4],
                "subgroup_detect": decisions["subgroup"][0],
                "subgroup_count": decisions["subgroup"][1],
                "subgroup_n": decisions["subgroup"][2],
                "anyk_detect": decisions["anyk"][0],
                "anyk_n": decisions["anyk"][2],
                "mean_true": float(metric["mean_true"]),
                "slope_bias": float(metric["bias"]),
                "slope_cover95": float(metric["cover95"]),
                "result_origin": RESULT_ORIGIN,
            })

    summary = pd.DataFrame(rows)
    return summary.sort_values(["linearity_degree", "setting", "method"]).reset_index(drop=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--reps", type=int, default=200)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--n-draws", type=int, default=600)
    parser.add_argument("--n-burnin", type=int, default=200)
    parser.add_argument("--thin", type=int, default=1)
    parser.add_argument("--scenarios", nargs="+", default=list(PT_SETTINGS))
    parser.add_argument("--degrees", nargs="+", type=int, default=list(PT_DEGREES))
    args = parser.parse_args()

    out_dir = HERE / "results"
    out_dir.mkdir(parents=True, exist_ok=True)

    tasks = [
        (scen, int(deg), BASE_N, int(rep), args.n_draws, args.n_burnin, args.thin)
        for scen in args.scenarios
        for deg in args.degrees
        for rep in range(args.reps)
    ]
    print(f"[BDID-PT] Launching {len(tasks)} fits across {args.workers} workers...", flush=True)
    t0 = time.time()
    all_records: list[dict] = []
    done = 0
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(_run_one, t) for t in tasks]
        for fut in as_completed(futs):
            all_records.extend(fut.result())
            done += 1
            if done % 400 == 0 or done == len(tasks):
                elapsed = time.time() - t0
                print(f"[BDID-PT] {done}/{len(tasks)} done in {elapsed:.1f}s", flush=True)

    per_rep = pd.DataFrame.from_records(all_records)
    per_rep = per_rep.sort_values(
        ["setting", "linearity_degree", "N", "rep", "estimand_type", "estimand_id"]
    ).reset_index(drop=True)
    per_rep.to_csv(out_dir / "bdid_pretrend_per_replication.csv", index=False)

    scalar = compute_metrics(per_rep)
    scalar["result_origin"] = RESULT_ORIGIN
    scalar.to_csv(out_dir / "bdid_pretrend_scalar_metrics.csv", index=False)

    summary = _build_pretrend_summary(
        per_rep, scalar, tuple(args.scenarios), tuple(args.degrees), args.reps
    )
    summary.to_csv(out_dir / "bdid_pretrend_summary.csv", index=False)

    elapsed = time.time() - t0
    print(f"[BDID-PT] Completed in {elapsed:.1f}s. Saved to {out_dir}", flush=True)
    print("\n--- BDID Pre-Trend Summary ---")
    print(summary[[
        "setting", "linearity_degree", "slope_detect", "subgroup_detect",
        "anyk_detect", "mean_true", "slope_bias", "slope_cover95"
    ]].to_string(index=False))


if __name__ == "__main__":
    main()
