#!/usr/bin/env python3
"""Parallel driver for official google/longbet benchmarks across canonical and staggered designs."""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
SIM_ROOT = HERE.parent.parent
sys.path.insert(0, str(SIM_ROOT))

from did_bcf_revision.config import BASE_N, get_experiment
from did_bcf_revision.dgps import generate_canonical_did, generate_staggered_did
from did_bcf_revision.metrics import compute_metrics, surface_metrics

SCENARIOS = [
    "B1_baseline",
    "B1_strong_confounder",
    "B1_serial_corr",
    "B1_selection_obs",
    "D_staggered",
]
DEGREES = (1, 2, 3)


def _run_chunk(chunk_id: int, scenario: str, deg: int, n_units: int, reps: list[int], tmp_root: Path) -> Path:
    exp = get_experiment(scenario)
    gen = generate_canonical_did if exp.dgp == "canonical" else generate_staggered_did
    cdir = tmp_root / f"chunk_{chunk_id}_{scenario}_N{n_units}_d{deg}"
    cdir.mkdir(parents=True, exist_ok=True)

    manifest_rows = []
    for rep in reps:
        params = {**exp.dgp_params, "n_units": int(n_units), "linearity_degree": int(deg)}
        df = gen(seed=int(rep), **params)
        p = cdir / f"rep_{rep}.csv"
        df[["unit_id", "time", "cohort", "D", "treatment_group", "event_time",
            "X1", "X2", "X3", "X4", "X5", "CATT", "Y"]].to_csv(p, index=False)
        manifest_rows.append({
            "dgp": exp.dgp,
            "setting": scenario,
            "linearity_degree": int(deg),
            "N": int(n_units),
            "rep": int(rep),
            "csv_path": str(p),
        })

    manifest_csv = cdir / "manifest.csv"
    pd.DataFrame(manifest_rows).to_csv(manifest_csv, index=False)
    out_csv = cdir / "out.csv"

    is_staggered = "1" if exp.dgp == "staggered" else "0"
    env = os.environ.copy()
    env["OMP_NUM_THREADS"] = "1"
    env["OPENBLAS_NUM_THREADS"] = "1"
    res = subprocess.run(
        ["Rscript", str(HERE / "run_longbet_worker.R"), str(manifest_csv), str(out_csv), is_staggered],
        capture_output=True, text=True, env=env,
    )
    if res.returncode != 0:
        raise RuntimeError(
            f"LongBet worker failed for {scenario} d={deg} chunk {chunk_id}:\n"
            f"STDOUT:\n{res.stdout[-800:]}\nSTDERR:\n{res.stderr[-800:]}"
        )
    # Clean up generated panel CSVs immediately to keep disk usage tiny
    for r in manifest_rows:
        try:
            os.remove(r["csv_path"])
        except OSError:
            pass
    return out_csv


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--reps", type=int, default=100)
    parser.add_argument("--rep-start", type=int, default=0)
    parser.add_argument("--rep-end", type=int, default=None)
    parser.add_argument("--n-units", type=int, default=BASE_N)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--chunk-size", type=int, default=25)
    parser.add_argument("--scenarios", nargs="+", default=SCENARIOS)
    parser.add_argument("--degrees", nargs="+", type=int, default=list(DEGREES))
    args = parser.parse_args()

    rep_end = args.reps if args.rep_end is None else args.rep_end
    out_dir = HERE / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    tmp_root = Path(tempfile.mkdtemp(prefix="longbet_bench_"))

    chunks = []
    cid = 0
    for scen in args.scenarios:
        for deg in args.degrees:
            for start in range(args.rep_start, rep_end, args.chunk_size):
                reps = list(range(start, min(start + args.chunk_size, rep_end)))
                chunks.append((cid, scen, deg, int(args.n_units), reps))
                cid += 1

    total_fits = len(args.scenarios) * len(args.degrees) * (rep_end - args.rep_start)
    print(f"[LongBet] Launching {len(chunks)} chunks ({total_fits} fits, N={args.n_units}) across {args.workers} workers...", flush=True)
    t0 = time.time()
    out_files: list[Path] = []
    try:
        with ThreadPoolExecutor(max_workers=args.workers) as ex:
            futs = {ex.submit(_run_chunk, c[0], c[1], c[2], c[3], c[4], tmp_root): c for c in chunks}
            done = 0
            for fut in as_completed(futs):
                out_files.append(fut.result())
                done += 1
                if done % 6 == 0 or done == len(chunks):
                    print(f"[LongBet] {done}/{len(chunks)} chunks done in {time.time()-t0:.1f}s", flush=True)

        dfs = [pd.read_csv(f) for f in out_files if f.exists() and f.stat().st_size > 10]
        per_rep = pd.concat(dfs, ignore_index=True)
        per_rep = per_rep.sort_values(
            ["setting", "linearity_degree", "N", "rep", "estimand_type", "estimand_id"]
        ).reset_index(drop=True)
        per_rep.to_csv(out_dir / "longbet_per_replication.csv", index=False)

        scalar = compute_metrics(per_rep)
        scalar["result_origin"] = "revision_longbet_2026"
        scalar.to_csv(out_dir / "longbet_scalar_metrics.csv", index=False)

        surf = surface_metrics(per_rep)
        surf["result_origin"] = "revision_longbet_2026"
        surf.to_csv(out_dir / "longbet_surface_metrics.csv", index=False)

        print(f"[LongBet] Completed in {time.time() - t0:.1f}s. Saved to {out_dir}", flush=True)
        print("\n--- LongBet Pooled ATT Summary ---")
        att = scalar[(scalar["estimand_type"] == "ATT") & (scalar["estimand_id"] == "ATT")]
        print(att[["setting", "linearity_degree", "bias", "rmse", "cover95", "len95"]].to_string(index=False))
        print("\n--- LongBet CATT Surface Summary ---")
        print(surf[["setting", "linearity_degree", "surf_rmse_mean", "surf_cover95_mean", "surf_len95_mean"]].to_string(index=False))
    finally:
        shutil.rmtree(tmp_root, ignore_errors=True)


if __name__ == "__main__":
    main()
