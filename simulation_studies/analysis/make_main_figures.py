#!/usr/bin/env python3
"""Generate the main-text simulation figures for Section 5 (Results and Discussion)
of the manuscript.

By default writes to ``simulation_studies/results/figures/``.
Pass ``--mirror-jbes`` only when intentionally updating ``../JBES_Submission/sim_figures/``.

Writes:
  fig_canonical_benchmarks.pdf
  fig_sweep_main.pdf
  fig_staggered_main.pdf
  fig_smalln_main.pdf
"""
from __future__ import annotations

import argparse
import os
import shutil
import sys
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/didbcf-paper-mpl")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
ROOT = HERE.parent
RES = ROOT / "results"
sys.path.insert(0, str(ROOT))

from style import (  # noqa: E402
    COLOR,
    MARKER,
    DASH,
    PLAINLABEL,
    load_metrics_with_bayesian,
    load_surface_with_bayesian,
)
from did_bcf_revision.config import N_SWEEP  # noqa: E402

AGG = RES / "aggregated"
JBES = ROOT.parent.parent / "JBES_Submission"
REVISED = ROOT.parent.parent / "Revised_Submission"
SIMFIG = RES / "figures"

PUB_MET = load_metrics_with_bayesian(AGG, ROOT)
PUB_SURF = load_surface_with_bayesian(AGG, ROOT)

PLAINLABEL["plain"] = "DiD-BCF"
METHOD_ORDER = ["plain", "twfe", "synthdid", "did_dr", "did2s",
                "doubleml", "wang", "bdid", "longbet"]
LINE_METHOD_ORDER = ["plain", "twfe", "did_dr", "did2s",
                     "doubleml", "synthdid", "wang", "bdid", "longbet"]


def _wilson_band(p: float = 0.95, n: int = 100, z: float = 1.95996) -> tuple[float, float]:
    denom = 1.0 + z**2 / n
    center = (p + z**2 / (2.0 * n)) / denom
    half = z * np.sqrt((p * (1.0 - p) + z**2 / (4.0 * n)) / n) / denom
    return center - half, center + half


def _lollipop_panel(ax, scenarios, methods, val_fn, ylab, title, ylim=None,
                    is_coverage=False, cap_annotations=None,
                    width: float = 0.80, markersize: float = 5.4):
    n_scen = len(scenarios)
    n_meth = len(methods)
    offsets = np.linspace(-width / 2, width / 2, n_meth)
    xs = np.arange(n_scen)

    if is_coverage:
        lo, hi = _wilson_band(0.95, 100)
        ax.axhspan(lo, hi, color="#e6e6e6", alpha=0.8, zorder=0)
        ax.axhline(0.95, color="#333333", linestyle="--", linewidth=1.1,
                   label="Nominal 95%", zorder=1)

    baseline_y = 0.0 if not is_coverage else (ylim[0] if ylim else 0.0)
    capped_per_scen = {i: 0 for i in range(n_scen)}
    for j, m in enumerate(methods):
        x_pos = xs + offsets[j]
        vals = [val_fn(s, m) for s in scenarios]
        labeled = False
        for i, v in enumerate(vals):
            if pd.isna(v):
                continue
            v_plot = v
            if ylim is not None and v > ylim[1]:
                v_plot = ylim[1] * 0.96
                tier = capped_per_scen[i]
                capped_per_scen[i] += 1
                y_off = -9 - 9 * (tier % 2)
                ax.annotate(f"{v:.2f}", (x_pos[i], v_plot),
                            textcoords="offset points", xytext=(0, y_off),
                            ha="center", va="top", fontsize=6.2,
                            fontweight="bold", color=COLOR[m],
                            bbox=dict(boxstyle="round,pad=0.12", fc="white",
                                      ec="none", alpha=0.75))
            ax.vlines(x_pos[i], baseline_y, v_plot, color=COLOR[m],
                      alpha=0.35, linewidth=1.2, zorder=2)
            ms = markersize + 1.4 if MARKER[m] == "*" else markersize
            mew = 0.0 if MARKER[m] in ("*", "X", "P") else 0.35
            ax.plot(x_pos[i], v_plot, marker=MARKER[m], color=COLOR[m],
                    markersize=ms, linestyle="none",
                    markeredgecolor="white", markeredgewidth=mew,
                    label=PLAINLABEL[m] if not labeled else "_nolegend_",
                    zorder=3)
            labeled = True

    ax.set_xticks(xs)
    ax.set_xticklabels([lbl for _, lbl in scenarios], fontsize=8.0)
    ax.set_ylabel(ylab, fontsize=8.8)
    ax.set_title(title, fontsize=9.2, fontweight="bold", pad=6)
    if ylim is not None:
        ax.set_ylim(*ylim)
    ax.grid(True, linestyle=":", alpha=0.45)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)


def make_fig_canonical_benchmarks():
    scenarios = [
        ("B1_baseline", "Baseline"),
        ("B1_strong_confounder", "Strong\nConfounder"),
        ("B1_serial_corr", "AR(1)\nSerial"),
        ("B1_selection_obs", "Selection\non Obs."),
    ]
    sub = PUB_MET[(PUB_MET["N"] == 200)
                  & (PUB_MET["estimand_type"] == "ATT")
                  & (PUB_MET["estimand_id"] == "ATT")
                  & (PUB_MET["setting"].isin([s for s, _ in scenarios]))]

    def get_val(deg, col):
        def _fn(scen_Tuple, meth):
            s = scen_Tuple[0]
            r = sub[(sub["setting"] == s) & (sub["method"] == meth)
                    & (sub["linearity_degree"] == deg)]
            return float(r[col].iloc[0]) if len(r) else np.nan
        return _fn

    fig, axes = plt.subplots(1, 3, figsize=(12.2, 3.55))
    _lollipop_panel(axes[0], scenarios, METHOD_ORDER, get_val(1, "rmse"),
                    "Pooled ATT RMSE", "(a) Pooled ATT Accuracy (RMSE, d=1)",
                    ylim=(0.0, 0.68))
    _lollipop_panel(axes[1], scenarios, METHOD_ORDER, get_val(3, "rmse"),
                    "Pooled ATT RMSE", "(b) Pooled ATT Accuracy (RMSE, d=3)",
                    ylim=(0.0, 0.68))
    _lollipop_panel(axes[2], scenarios, METHOD_ORDER, get_val(1, "cover95"),
                    "Empirical 95% Coverage", "(c) Pooled ATT Calibration (95% Cov., d=1)",
                    ylim=(-0.03, 1.05), is_coverage=True)

    handles, labels = axes[2].get_legend_handles_labels()
    # Reorder so Nominal 95% is at the end
    nom_idx = [i for i, l in enumerate(labels) if "Nominal" in l]
    other_idx = [i for i, l in enumerate(labels) if "Nominal" not in l]
    order = other_idx + nom_idx
    fig.legend([handles[i] for i in order], [labels[i] for i in order],
               loc="lower center", ncol=5, fontsize=8.0, frameon=True,
               facecolor="#fafafa", edgecolor="#dcdcdc",
               bbox_to_anchor=(0.5, -0.17))
    fig.tight_layout()
    out = SIMFIG / "fig_canonical_benchmarks.pdf"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print("  ->", out)


def make_fig_sweep_main():
    NS = list(N_SWEEP)
    sub = PUB_MET[(PUB_MET["setting"] == "B2_sweep")
                  & (PUB_MET["estimand_type"] == "GATT")
                  & (PUB_MET["estimand_id"] == "g=4_t=4")
                  & (PUB_MET["linearity_degree"] == 1)
                  & (PUB_MET["N"].isin(NS))].copy()
    sub["sd_err"] = np.sqrt(np.clip(sub["rmse"] ** 2 - sub["bias"] ** 2, 0, None))

    fig, axes = plt.subplots(1, 3, figsize=(12.0, 3.45))
    panels = [
        ("abs_bias", "GATT(4,4) |bias|", "(a) GATT(4,4) Absolute Bias (d=1)", True),
        ("sd_err", "GATT(4,4) Error SD", "(b) GATT(4,4) Error SD (d=1)", True),
        ("cover95", "GATT(4,4) 95% Coverage", "(c) GATT(4,4) 95% Coverage (d=1)", False),
    ]
    for ax, (col, ylab, title, logy) in zip(axes, panels):
        for m in LINE_METHOD_ORDER:
            blk = sub[sub["method"] == m].sort_values("N")
            if blk.empty:
                continue
            ax.plot(blk["N"], blk[col], DASH[m], color=COLOR[m], marker=MARKER[m],
                    markersize=5.4, linewidth=1.55, label=PLAINLABEL[m],
                    markeredgecolor="white", markeredgewidth=0.45)
        ax.set_xscale("log", base=2)
        ax.set_xticks(NS)
        ax.set_xticklabels([str(n) for n in NS])
        ax.set_xlabel("Panel size $N$ (units)", fontsize=8.8)
        ax.set_ylabel(ylab, fontsize=8.8)
        ax.set_title(title, fontsize=9.2, fontweight="bold", pad=6)
        if logy:
            ax.set_yscale("log")
        if col == "sd_err":
            anchor = NS[0]
            base = sub[(sub["method"] == "did_dr") & (sub["N"] == anchor)]["sd_err"]
            if len(base):
                ns = np.array(NS, dtype=float)
                ax.plot(ns, float(base.iloc[0]) * np.sqrt(anchor / ns),
                        color="#8a8a85", linewidth=1.0, linestyle=(0, (1, 2)), zorder=0)
                ax.annotate(r"$\propto N^{-1/2}$",
                            (NS[-1], float(base.iloc[0]) * np.sqrt(anchor / NS[-1])),
                            textcoords="offset points", xytext=(-4, -12),
                            fontsize=7.5, color="#52514e", ha="right")
        if col == "cover95":
            lo, hi = _wilson_band(0.95, 100)
            ax.axhspan(lo, hi, color="#e6e6e6", alpha=0.8, zorder=0)
            ax.axhline(0.95, color="#333333", linewidth=1.1, linestyle="--",
                       label="Nominal 95%", zorder=1)
            ax.set_ylim(-0.03, 1.05)

    handles, labels = axes[2].get_legend_handles_labels()
    nom_idx = [i for i, l in enumerate(labels) if "Nominal" in l]
    other_idx = [i for i, l in enumerate(labels) if "Nominal" not in l]
    order = other_idx + nom_idx
    fig.legend([handles[i] for i in order], [labels[i] for i in order],
               loc="lower center", ncol=5, fontsize=8.0, frameon=True,
               facecolor="#fafafa", edgecolor="#dcdcdc",
               bbox_to_anchor=(0.5, -0.17))
    fig.tight_layout()
    out = SIMFIG / "fig_sweep_main.pdf"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print("  ->", out)


def make_fig_staggered_main():
    sub_es = PUB_MET[(PUB_MET["setting"] == "D_staggered")
                     & (PUB_MET["estimand_type"] == "ES")
                     & (PUB_MET["linearity_degree"] == 1)
                     & (PUB_MET["N"] == 200)].copy()
    sub_es["kk"] = sub_es["estimand_id"].str.replace("k=", "").astype(int)
    sub_att = PUB_MET[(PUB_MET["setting"] == "D_staggered")
                      & (PUB_MET["estimand_type"] == "ATT")
                      & (PUB_MET["estimand_id"] == "ATT")
                      & (PUB_MET["linearity_degree"] == 1)
                      & (PUB_MET["N"] == 200)].copy()

    fig, axes = plt.subplots(1, 3, figsize=(12.4, 3.55))

    # Panel (a): Event-study bias of ATT(k)
    ax = axes[0]
    ax.axhline(0.0, color="#1a1a1a", alpha=0.18, linewidth=6.5,
               solid_capstyle="round", zorder=0)
    ax.axhline(0.0, color="#1a1a1a", linestyle="-", linewidth=1.1,
               label="Zero Bias", zorder=1)
    for m in LINE_METHOD_ORDER:
        blk = sub_es[sub_es["method"] == m].sort_values("kk")
        if blk.empty:
            continue
        ax.plot(blk["kk"], blk["bias"], DASH[m], color=COLOR[m],
                marker=MARKER[m], markersize=5.4, linewidth=1.5,
                label=PLAINLABEL[m], markeredgecolor="white", markeredgewidth=0.45)
    ax.set_xticks([0, 1, 2, 3])
    ax.set_xticklabels(["$k=0$", "$k=1$", "$k=2$", "$k=3$"])
    ax.set_xlabel("Event Time $k$ (periods)", fontsize=8.8)
    ax.set_ylabel("Bias of ATT($k$)", fontsize=8.8)
    ax.set_title("(a) Event-Study Bias of ATT($k$) (d=1)", fontsize=9.2,
                 fontweight="bold", pad=6)
    ax.set_ylim(-0.72, 0.26)
    ax.grid(True, linestyle=":", alpha=0.45)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)

    # Panels (b) and (c): RMSE and 95% Coverage across ATT(k=0..3) and Pooled ATT
    targets = [
        ("ES", "k=0", "ATT\n($k=0$)"),
        ("ES", "k=1", "ATT\n($k=1$)"),
        ("ES", "k=2", "ATT\n($k=2$)"),
        ("ES", "k=3", "ATT\n($k=3$)"),
        ("ATT", "ATT", "Pooled\nATT"),
    ]

    def get_stag_val(col):
        def _fn(t_tuple, meth):
            et, eid, _ = t_tuple
            df = sub_es if et == "ES" else sub_att
            r = df[(df["estimand_id"] == eid) & (df["method"] == meth)]
            return float(r[col].iloc[0]) if len(r) else np.nan
        return _fn

    scen_tuples = [(t, t[2]) for t in targets]

    def _wrap(col):
        base = get_stag_val(col)
        return lambda s_tup, m: base(s_tup[0], m)

    _lollipop_panel(axes[1], scen_tuples, METHOD_ORDER, _wrap("rmse"),
                    "RMSE", "(b) Staggered Accuracy (RMSE, d=1)",
                    ylim=(0.0, 0.82), width=0.80, markersize=4.8)
    _lollipop_panel(axes[2], scen_tuples, METHOD_ORDER, _wrap("cover95"),
                    "Empirical 95% Coverage", "(c) Staggered Calibration (95% Cov., d=1)",
                    ylim=(-0.03, 1.05), is_coverage=True, width=0.80, markersize=4.8)

    # Build combined legend including Zero Bias, all 9 methods, and Nominal 95%
    h0, l0 = axes[0].get_legend_handles_labels()
    h2, l2 = axes[2].get_legend_handles_labels()
    handles = [h0[0]]  # Zero Bias
    labels = [l0[0]]
    nom_h, nom_l = [], []
    for h, l in zip(h2, l2):
        if "Nominal" in l:
            nom_h.append(h)
            nom_l.append(l)
        elif l not in labels:
            handles.append(h)
            labels.append(l)
    handles.extend(nom_h)
    labels.extend(nom_l)
    fig.legend(handles, labels, loc="lower center", ncol=6, fontsize=7.8,
               frameon=True, facecolor="#fafafa", edgecolor="#dcdcdc",
               bbox_to_anchor=(0.5, -0.17))
    fig.tight_layout()
    out = SIMFIG / "fig_staggered_main.pdf"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print("  ->", out)


def make_fig_smalln_main():
    NS = list(N_SWEEP)
    sub_att = PUB_MET[(PUB_MET["setting"] == "B2_sweep")
                      & (PUB_MET["estimand_type"] == "ATT")
                      & (PUB_MET["estimand_id"] == "ATT")
                      & (PUB_MET["linearity_degree"] == 1)
                      & (PUB_MET["N"].isin(NS))]
    sub_surf_n = PUB_SURF[(PUB_SURF["setting"] == "B2_sweep")
                          & (PUB_SURF["linearity_degree"] == 1)
                          & (PUB_SURF["N"].isin(NS))]

    fig, axes = plt.subplots(1, 3, figsize=(12.4, 3.55))

    # Panel (a): Pooled ATT RMSE across N (d=1)
    ax = axes[0]
    for m in LINE_METHOD_ORDER:
        blk = sub_att[sub_att["method"] == m].sort_values("N")
        if blk.empty:
            continue
        ax.plot(blk["N"], blk["rmse"], DASH[m], color=COLOR[m], marker=MARKER[m],
                markersize=5.4, linewidth=1.55, label=PLAINLABEL[m],
                markeredgecolor="white", markeredgewidth=0.45)
    ax.set_xscale("log", base=2)
    ax.set_xticks(NS)
    ax.set_xticklabels([str(n) for n in NS])
    ax.set_yscale("log")
    ax.set_xlabel("Panel size $N$ (units)", fontsize=8.8)
    ax.set_ylabel("Pooled ATT RMSE", fontsize=8.8)
    ax.set_title("(a) Pooled ATT RMSE vs. N (d=1)", fontsize=9.2,
                 fontweight="bold", pad=6)

    # Panel (b): Individual CATT-Surface RMSE across N (d=1)
    ax = axes[1]
    for m in LINE_METHOD_ORDER:
        blk = sub_surf_n[sub_surf_n["method"] == m].sort_values("N")
        if blk.empty:
            continue
        ax.plot(blk["N"], blk["surf_rmse_mean"], DASH[m], color=COLOR[m],
                marker=MARKER[m], markersize=5.4, linewidth=1.55,
                label=PLAINLABEL[m], markeredgecolor="white", markeredgewidth=0.45)
    ax.set_xscale("log", base=2)
    ax.set_xticks(NS)
    ax.set_xticklabels([str(n) for n in NS])
    ax.set_yscale("log")
    ax.set_xlabel("Panel size $N$ (units)", fontsize=8.8)
    ax.set_ylabel("CATT-Surface RMSE", fontsize=8.8)
    ax.set_title("(b) CATT-Surface RMSE vs. N (d=1)", fontsize=9.2,
                 fontweight="bold", pad=6)

    # Panel (c): Individual CATT-Surface RMSE across Complexity Degrees d=1,2,3 (N=200)
    surf200 = PUB_SURF[PUB_SURF["N"] == 200]
    c_cols = [
        (("B1_baseline", 1), "Baseline\n(d=1)"),
        (("B1_baseline", 2), "Baseline\n(d=2)"),
        (("B1_baseline", 3), "Baseline\n(d=3)"),
        (("B1_selection_obs", 3), "Sel. Obs.\n(d=3)"),
        (("D_staggered", 3), "Staggered\n(d=3)"),
    ]

    def get_surf_val(scen_deg_tuple, meth):
        setting, deg = scen_deg_tuple[0]
        r = surf200[(surf200["setting"] == setting)
                    & (surf200["linearity_degree"] == deg)
                    & (surf200["method"] == meth)]
        return float(r["surf_rmse_mean"].iloc[0]) if len(r) else np.nan

    _lollipop_panel(axes[2], c_cols, METHOD_ORDER, get_surf_val,
                    "CATT-Surface RMSE", "(c) CATT-Surface RMSE (d=1, 2, 3; N=200)",
                    ylim=(0.0, 3.1), width=0.80, markersize=4.8)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=5, fontsize=8.0,
               frameon=True, facecolor="#fafafa", edgecolor="#dcdcdc",
               bbox_to_anchor=(0.5, -0.17))
    fig.tight_layout()
    out = SIMFIG / "fig_smalln_main.pdf"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print("  ->", out)


def main() -> None:
    global SIMFIG
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out-dir", type=Path, default=RES / "figures",
        help="Output directory for generated PDFs (default: results/figures).",
    )
    parser.add_argument(
        "--mirror-jbes", action="store_true",
        help="Also copy generated PDFs into ../JBES_Submission/sim_figures/.",
    )
    parser.add_argument(
        "--mirror-revised", action="store_true",
        help="Also copy generated PDFs into ../Revised_Submission/sim_figures/.",
    )
    args = parser.parse_args()
    SIMFIG = args.out_dir.expanduser().resolve()
    SIMFIG.mkdir(parents=True, exist_ok=True)
    make_fig_canonical_benchmarks()
    make_fig_sweep_main()
    make_fig_staggered_main()
    make_fig_smalln_main()
    fig_names = (
        "fig_canonical_benchmarks.pdf",
        "fig_sweep_main.pdf",
        "fig_staggered_main.pdf",
        "fig_smalln_main.pdf",
    )
    if args.mirror_jbes:
        jbes_fig = JBES / "sim_figures"
        jbes_fig.mkdir(parents=True, exist_ok=True)
        for name in fig_names:
            shutil.copy2(SIMFIG / name, jbes_fig / name)
            print("  -> mirrored", jbes_fig / name)
    if args.mirror_revised:
        rev_fig = REVISED / "sim_figures"
        rev_fig.mkdir(parents=True, exist_ok=True)
        for name in fig_names:
            shutil.copy2(SIMFIG / name, rev_fig / name)
            print("  -> mirrored", rev_fig / name)


if __name__ == "__main__":
    main()
