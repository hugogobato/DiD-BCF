#!/usr/bin/env python3
"""Merge all canonical/staggered + extended sweep/null LongBet results into complete tables.

Reads:
  * Existing ``longbet_per_replication.csv`` (15 canonical + staggered shards at N=200)
  * Any downloaded ``/home/hugo/Downloads/longbet_ext_*.zip`` shards (sweeps & B1_null)

Writes:
  * ``longbet_all_per_replication.csv``
  * ``longbet_all_scalar_metrics.csv``
  * ``longbet_all_surface_metrics.csv``
(Also mirrors N=200 B1_baseline -> B2_sweep and B1_serial_corr -> B2_sweep_serial,
since their DGP parameters and seeds 0..99 are identical in ``did_bcf_revision/config.py``.)
"""

from __future__ import annotations

import sys
import zipfile
from pathlib import Path
import pandas as pd

REPO_ROOT = Path("/home/hugo/Stuff/Submitted_Research/DiD-BCF/DiD-BCF")
SIM_ROOT = REPO_ROOT / "simulation_studies"
sys.path.insert(0, str(SIM_ROOT))

from did_bcf_revision.metrics import compute_metrics, surface_metrics

DOWNLOADS = Path("/home/hugo/Downloads")
OUT_DIR = SIM_ROOT / "benchmarks" / "longbet" / "results"

EXT_TAGS = [
    "sweep_iid_N50_d1",
    "sweep_iid_N100_d1",
    "sweep_iid_N400_d1",
    "sweep_iid_N800_d1_p1",
    "sweep_iid_N800_d1_p2",
    "sweep_ar1_N50_d1",
    "sweep_ar1_N100_d1",
    "sweep_ar1_N400_d1",
    "sweep_ar1_N800_d1_p1",
    "sweep_ar1_N800_d1_p2",
    "null_N200_d1",
    "null_N200_d2",
    "null_N200_d3",
]


def main():
    base_pr = OUT_DIR / "longbet_per_replication.csv"
    if not base_pr.exists():
        raise SystemExit(f"Missing base file {base_pr}")
    dfs = [pd.read_csv(base_pr)]
    print(f"[BASE] Loaded {len(dfs[0])} rows from {base_pr.name}")

    # Mirror N=200 B1_baseline -> B2_sweep and B1_serial_corr -> B2_sweep_serial
    df0 = dfs[0]
    for src, dst in [("B1_baseline", "B2_sweep"), ("B1_serial_corr", "B2_sweep_serial")]:
        sub = df0[(df0["setting"] == src) & (df0["N"] == 200)].copy()
        if not sub.empty:
            sub["setting"] = dst
            dfs.append(sub)
            print(f"[MIRROR] Copied {len(sub)} rows {src} (N=200) -> {dst}")

    found, missing = 0, []
    for tag in EXT_TAGS:
        matches = sorted(
            DOWNLOADS.glob(f"longbet_ext_{tag}*.zip"),
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )
        if not matches:
            missing.append(tag)
            continue
        zp = matches[0]
        with zipfile.ZipFile(zp, "r") as zf:
            pr_names = [n for n in zf.namelist() if n.endswith("longbet_per_replication.csv")]
            if not pr_names:
                missing.append(tag)
                continue
            with zf.open(pr_names[0]) as f:
                part = pd.read_csv(f)
                dfs.append(part)
                found += 1
                print(f"[EXT OK] {tag}: {len(part)} rows from {zp.name}")

    print(f"\nExtended shards found: {found}/{len(EXT_TAGS)}; missing: {missing}")

    per_rep = pd.concat(dfs, ignore_index=True)
    per_rep = per_rep.drop_duplicates(
        subset=["setting", "linearity_degree", "N", "rep", "estimand_type", "estimand_id", "method"]
    ).sort_values(
        ["setting", "linearity_degree", "N", "rep", "estimand_type", "estimand_id"]
    ).reset_index(drop=True)
    per_rep.to_csv(OUT_DIR / "longbet_all_per_replication.csv", index=False)

    scalar = compute_metrics(per_rep)
    scalar["result_origin"] = "revision_longbet_2026"
    scalar.to_csv(OUT_DIR / "longbet_all_scalar_metrics.csv", index=False)

    surf = surface_metrics(per_rep)
    surf["result_origin"] = "revision_longbet_2026"
    surf.to_csv(OUT_DIR / "longbet_all_surface_metrics.csv", index=False)

    print(f"Saved {len(scalar)} scalar rows and {len(surf)} surface rows to {OUT_DIR}")
    att = scalar[(scalar["estimand_type"] == "ATT") & (scalar["estimand_id"] == "ATT")]
    print("\n=== LongBet All Pooled ATT Summary ===")
    print(att[["setting", "linearity_degree", "N", "n_reps", "bias", "rmse", "cover95", "reject05"]].to_string(index=False))


if __name__ == "__main__":
    main()
