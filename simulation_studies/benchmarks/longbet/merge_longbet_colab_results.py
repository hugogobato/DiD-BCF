#!/usr/bin/env python3
"""Merge downloaded Colab LongBet shard ZIPs into canonical benchmark result CSVs."""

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
EXPECTED = [
    (s, d)
    for s in ["B1_baseline", "B1_strong_confounder", "B1_serial_corr", "B1_selection_obs", "D_staggered"]
    for d in (1, 2, 3)
]


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    dfs = []
    missing = []
    for s, d in EXPECTED:
        # Handle potential duplicate download suffixes like " (1).zip" by picking newest matching file
        matches = sorted(
            DOWNLOADS.glob(f"longbet_results_{s}_d{d}*.zip"),
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )
        if not matches:
            missing.append((s, d))
            continue
        zp = matches[0]
        with zipfile.ZipFile(zp, "r") as zf:
            pr_names = [n for n in zf.namelist() if n.endswith("longbet_per_replication.csv")]
            if not pr_names:
                missing.append((s, d))
                continue
            with zf.open(pr_names[0]) as f:
                df_part = pd.read_csv(f)
                dfs.append(df_part)
                print(f"[OK] {s} d={d}: {len(df_part)} rows from {zp.name}")

    if missing:
        print(f"[WARN] Missing {len(missing)}/{len(EXPECTED)} shards: {missing}")
    if not dfs:
        raise SystemExit("No LongBet shard CSVs found.")

    per_rep = pd.concat(dfs, ignore_index=True)
    per_rep = per_rep.drop_duplicates(
        subset=["setting", "linearity_degree", "N", "rep", "estimand_type", "estimand_id", "method"]
    ).sort_values(
        ["setting", "linearity_degree", "N", "rep", "estimand_type", "estimand_id"]
    ).reset_index(drop=True)
    per_rep.to_csv(OUT_DIR / "longbet_per_replication.csv", index=False)

    scalar = compute_metrics(per_rep)
    scalar["result_origin"] = "revision_longbet_2026"
    scalar.to_csv(OUT_DIR / "longbet_scalar_metrics.csv", index=False)

    surf = surface_metrics(per_rep)
    surf["result_origin"] = "revision_longbet_2026"
    surf.to_csv(OUT_DIR / "longbet_surface_metrics.csv", index=False)

    print(f"\nMerged {len(EXPECTED) - len(missing)}/{len(EXPECTED)} shards into {OUT_DIR}")
    print("\n=== LongBet Pooled ATT Summary ===")
    att = scalar[(scalar["estimand_type"] == "ATT") & (scalar["estimand_id"] == "ATT")]
    print(att[["setting", "linearity_degree", "n_reps", "bias", "rmse", "cover95", "len95"]].to_string(index=False))
    print("\n=== LongBet CATT Surface Summary ===")
    print(surf[["setting", "linearity_degree", "n_reps", "surf_rmse_mean", "surf_cover95_mean", "surf_len95_mean"]].to_string(index=False))


if __name__ == "__main__":
    main()
