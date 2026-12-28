"""Shared figure design system for the revision report.

One fixed categorical slot per method (never cycled), with a marker/linestyle as
secondary encoding so identity survives grayscale print.  Palette validated with
the dataviz skill's checker (all checks pass).

Imported by ``make_analysis.py`` (Workstreams B/C/D) and by the Workstream-D
ramp and Workstream-F4 pre-trend analyses, so every figure in the report shares
one legend.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

METHOD_ORDER = ["plain", "twfe", "did_dr", "did2s",
                "doubleml", "synthdid", "wang", "bdid", "longbet"]
COLOR = {"plain": "#2a78d6", "twfe": "#e34948",
         "did_dr": "#1baf7a", "did2s": "#eda100", "doubleml": "#e87ba4",
         "synthdid": "#008300", "wang": "#4a3aa7",
         "bdid": "#d95f02", "longbet": "#222222"}
MARKER = {"plain": "o", "twfe": "X", "did_dr": "^",
          "did2s": "v", "doubleml": "D", "synthdid": "P", "wang": "*",
          "bdid": "s", "longbet": "d"}
DASH = {"plain": "-", "twfe": "--", "did_dr": "-.",
        "did2s": ":", "doubleml": "--", "synthdid": "-.", "wang": "-",
        "bdid": ":", "longbet": "--"}
LABEL = {"plain": "DiD-BCF",
         "twfe": "TWFE", "did_dr": "Callaway--Sant'Anna",
         "did2s": "Gardner (did2s)", "doubleml": "DoubleML DR-DiD",
         "synthdid": "Synthetic DiD", "wang": "grf-DiD (Wang)",
         "bdid": "Chib--Shimizu BDID", "longbet": "LongBet"}

# The pre-trend diagnostic and its standard-practice comparator get their own
# two slots, reusing the DiD-BCF and TWFE hues so the reader carries the
# association across sections.
COLOR.update({"pretrend": COLOR["plain"], "twfe_es": COLOR["twfe"]})
MARKER.update({"pretrend": "o", "twfe_es": "X"})
DASH.update({"pretrend": "-", "twfe_es": "--"})
LABEL.update({"pretrend": "DiD-BCF pre-trend diagnostic",
              "twfe_es": "TWFE event-study placebo"})

TEXLABEL = dict(LABEL)
PLAINLABEL = {k: v.replace("--", "-") for k, v in LABEL.items()}

SCEN_ORDER = ["B1_baseline", "B1_strong_confounder", "B1_serial_corr",
              "B1_selection_obs", "B1_null", "B2_sweep", "B2_sweep_serial",
              "D_staggered", "D_contamination"]
SCEN_TEX = {
    "B1_baseline": "Canonical: baseline",
    "B1_strong_confounder": "Canonical: strong confounder",
    "B1_serial_corr": "Canonical: serial correlation",
    "B1_selection_obs": "Canonical: selection on observables",
    "B1_null": "Sharp null",
    "B2_sweep": "Sample-size sweep: independent errors",
    "B2_sweep_serial": "Sample-size sweep: AR(1) serial correlation",
    "D_staggered": "Staggered adoption (baseline dynamics)",
    "D_contamination": "Staggered adoption (amplified dynamics)",
}

RC = {
    "figure.dpi": 140, "savefig.dpi": 140, "font.size": 9,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.alpha": 0.25, "grid.linewidth": 0.5,
    "axes.axisbelow": True, "legend.frameon": False,
    "axes.labelcolor": "#3c3c3c", "text.color": "#1a1a1a",
    "xtick.color": "#52514e", "ytick.color": "#52514e",
    "axes.edgecolor": "#9a9a95", "figure.facecolor": "white",
}
plt.rcParams.update(RC)


def order_methods(df: pd.DataFrame, col: str = "method", order=None) -> pd.DataFrame:
    """Sort ``df`` into the canonical method order (stable across figures)."""
    order = order or METHOD_ORDER
    out = df.copy()
    out[col] = pd.Categorical(out[col], categories=order, ordered=True)
    return out.sort_values(col)


def style_of(method: str) -> dict:
    """Keyword arguments pinning one method to its fixed visual slot."""
    return {"color": COLOR.get(method, "#666666"),
            "marker": MARKER.get(method, "o"),
            "linestyle": DASH.get(method, "-"),
            "label": PLAINLABEL.get(method, method)}


def _first_existing(*candidates: Path) -> Path | None:
    for p in candidates:
        if p.is_file():
            return p
    return None


def _bayesian_scalar_frames(sim_root: Path) -> list[pd.DataFrame]:
    sim_root = Path(sim_root)
    bdid_p = _first_existing(
        sim_root / "benchmarks" / "chib_shimizu_bdid" / "results" / "bdid_all_scalar_metrics.csv",
        sim_root / "benchmarks" / "chib_shimizu_bdid" / "results" / "bdid_scalar_metrics.csv",
    )
    lb_p = _first_existing(
        sim_root / "benchmarks" / "longbet" / "results" / "longbet_all_scalar_metrics.csv",
        sim_root / "benchmarks" / "longbet" / "results" / "longbet_scalar_metrics.csv",
    )
    frames: list[pd.DataFrame] = []
    for p in (bdid_p, lb_p):
        if p is not None:
            frames.append(pd.read_csv(p))
    return frames


def load_metrics_with_bayesian(agg_dir: str | Path, sim_root: str | Path) -> pd.DataFrame:
    """Load sealed ``metrics_all.csv`` and append BDID & LongBet scalar metrics in memory."""
    base = pd.read_csv(Path(agg_dir) / "metrics_all.csv")
    extras = _bayesian_scalar_frames(Path(sim_root))
    if not extras:
        return base
    extra_methods = set().union(*(set(df["method"].dropna().unique()) for df in extras))
    base = base[~base["method"].isin(extra_methods)].copy()
    return pd.concat([base, *extras], ignore_index=True, sort=False)


def load_surface_with_bayesian(agg_dir: str | Path, sim_root: str | Path) -> pd.DataFrame:
    """Load sealed ``surface_all.csv`` and append BDID & LongBet surface metrics in memory."""
    base = pd.read_csv(Path(agg_dir) / "surface_all.csv")
    sim_root = Path(sim_root)
    bdid_p = _first_existing(
        sim_root / "benchmarks" / "chib_shimizu_bdid" / "results" / "bdid_all_surface_metrics.csv",
        sim_root / "benchmarks" / "chib_shimizu_bdid" / "results" / "bdid_surface_metrics.csv",
    )
    lb_p = _first_existing(
        sim_root / "benchmarks" / "longbet" / "results" / "longbet_all_surface_metrics.csv",
        sim_root / "benchmarks" / "longbet" / "results" / "longbet_surface_metrics.csv",
    )
    extras = [pd.read_csv(p) for p in (bdid_p, lb_p) if p is not None]
    if not extras:
        return base
    extra_methods = set().union(*(set(df["method"].dropna().unique()) for df in extras))
    base = base[~base["method"].isin(extra_methods)].copy()
    return pd.concat([base, *extras], ignore_index=True, sort=False)


def load_sqrtn_with_bayesian(agg_dir: str | Path, sim_root: str | Path) -> pd.DataFrame:
    """Load sealed ``sqrtn_all.csv`` and append BDID & LongBet sqrt(N) diagnostics in memory."""
    base = pd.read_csv(Path(agg_dir) / "sqrtn_all.csv")
    extras = _bayesian_scalar_frames(Path(sim_root))
    if not extras:
        return base
    sqn_parts: list[pd.DataFrame] = []
    for df in extras:
        n_val = pd.to_numeric(df["N"], errors="coerce")
        n_reps = pd.to_numeric(df["n_reps"], errors="coerce")
        bias = pd.to_numeric(df["bias"], errors="coerce")
        rmse = pd.to_numeric(df["rmse"], errors="coerce")
        err_sd_pop = np.sqrt(np.clip(rmse ** 2 - bias ** 2, 0.0, None))
        bessel = np.where(n_reps > 1, np.sqrt(n_reps / np.maximum(n_reps - 1.0, 1.0)), 1.0)
        sqn_parts.append(pd.DataFrame({
            "dgp": df["dgp"],
            "setting": df["setting"],
            "linearity_degree": df["linearity_degree"],
            "N": df["N"],
            "method": df["method"],
            "mean": np.sqrt(n_val) * bias,
            "sd": np.sqrt(n_val) * err_sd_pop * bessel,
            "rmse": np.sqrt(n_val) * rmse,
            "estimand_type": df["estimand_type"],
            "estimand_id": df["estimand_id"],
            "spec": df["spec"] if "spec" in df.columns else np.nan,
        }))
    extra_methods = set().union(*(set(df["method"].dropna().unique()) for df in sqn_parts))
    base = base[~base["method"].isin(extra_methods)].copy()
    return pd.concat([base, *sqn_parts], ignore_index=True, sort=False)


def load_pretrend_with_bayesian(agg_dir: str | Path, sim_root: str | Path) -> pd.DataFrame:
    """Load sealed ``pretrend_summary.csv`` and append BDID pre-trend summary in memory.

    LongBet relies on sequential ignorability rather than parallel trends and
    structurally zeroes pre-treatment effects (S_it = 0 => tau_it = 0), so it
    has no pre-trend placebo estimand and is rendered as NA in the tables.
    """
    base = pd.read_csv(Path(agg_dir) / "pretrend_summary.csv")
    bdid_p = Path(sim_root) / "benchmarks" / "chib_shimizu_bdid" / "results" / "bdid_pretrend_summary.csv"
    if not bdid_p.is_file():
        return base
    bdid = pd.read_csv(bdid_p)
    base = base[~base["method"].isin(set(bdid["method"].dropna().unique()))].copy()
    return pd.concat([base, bdid], ignore_index=True, sort=False)
