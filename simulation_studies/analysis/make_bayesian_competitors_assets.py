#!/usr/bin/env python3
"""Build head-to-head comparison figure and LaTeX tables adding Chib-Shimizu BDID and LongBet.

Reads:
  * ``simulation_studies/results/aggregated/metrics_all.csv``
  * ``simulation_studies/results/aggregated/surface_all.csv``
  * ``simulation_studies/benchmarks/chib_shimizu_bdid/results/bdid_{scalar,surface}_metrics.csv``
  * ``simulation_studies/benchmarks/longbet/results/longbet_{scalar,surface}_metrics.csv``

Writes into ``simulation_studies/results/{figures,tables}/`` and mirrors into
``../Revised_Submission/{sim_figures,sim_tables}/``.
"""

from __future__ import annotations

import os
import shutil
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/didbcf-paper-mpl")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
SIM_ROOT = HERE.parent
RES = SIM_ROOT / "results"
AGG = RES / "aggregated"
FIG_DIR = RES / "figures"
TAB_DIR = RES / "tables"
REV = SIM_ROOT.parent.parent / "Revised_Submission"

SCENARIOS = [
    ("B1_baseline", "Baseline"),
    ("B1_strong_confounder", "Strong\nConfounder"),
    ("B1_serial_corr", "AR(1)\nSerial"),
    ("B1_selection_obs", "Selection\non Obs."),
    ("D_staggered", "Staggered"),
]
SCEN_TEX = {
    "B1_baseline": "Canonical: baseline",
    "B1_strong_confounder": "Canonical: strong confounder",
    "B1_serial_corr": "Canonical: AR(1) serial corr.",
    "B1_selection_obs": "Canonical: selection on obs.",
    "D_staggered": "Staggered adoption",
}

METHODS = ["plain", "bdid", "longbet", "did_dr", "wang"]
METHOD_LABEL = {
    "plain": "DiD-BCF",
    "bdid": "Chib--Shimizu BDID",
    "longbet": "LongBet",
    "did_dr": "Callaway--Sant'Anna",
    "wang": "grf-DiD",
}
METHOD_PLAIN = {k: v.replace("--", "-") for k, v in METHOD_LABEL.items()}
METHOD_COLOR = {
    "plain": "#2a78d6",
    "bdid": "#d95f02",
    "longbet": "#e34948",
    "did_dr": "#1baf7a",
    "wang": "#4a3aa7",
}
METHOD_MARKER = {
    "plain": "o",
    "bdid": "s",
    "longbet": "X",
    "did_dr": "^",
    "wang": "*",
}


def load_combined() -> tuple[pd.DataFrame, pd.DataFrame]:
    m_base = pd.read_csv(AGG / "metrics_all.csv")
    s_base = pd.read_csv(AGG / "surface_all.csv")

    m_bdid = pd.read_csv(SIM_ROOT / "benchmarks/chib_shimizu_bdid/results/bdid_scalar_metrics.csv")
    s_bdid = pd.read_csv(SIM_ROOT / "benchmarks/chib_shimizu_bdid/results/bdid_surface_metrics.csv")

    m_lb = pd.read_csv(SIM_ROOT / "benchmarks/longbet/results/longbet_scalar_metrics.csv")
    s_lb = pd.read_csv(SIM_ROOT / "benchmarks/longbet/results/longbet_surface_metrics.csv")

    met = pd.concat([m_base, m_bdid, m_lb], ignore_index=True)
    surf = pd.concat([s_base, s_bdid, s_lb], ignore_index=True)
    return met, surf


def _wilson_band(p: float = 0.95, n: int = 100, z: float = 1.95996) -> tuple[float, float]:
    denom = 1.0 + z**2 / n
    center = (p + z**2 / (2.0 * n)) / denom
    half = z * np.sqrt((p * (1.0 - p) + z**2 / (4.0 * n)) / n) / denom
    return center - half, center + half


def _get_scalar(met: pd.DataFrame, scen: str, deg: int, method: str,
                etype: str = "ATT", eid: str = "ATT") -> pd.Series | None:
    sub = met[(met["setting"] == scen) & (met["linearity_degree"] == deg) &
              (met["N"] == 200) & (met["method"] == method) &
              (met["estimand_type"] == etype) & (met["estimand_id"] == eid)]
    if method == "plain" and "result_origin" in sub.columns:
        rep_sub = sub[sub["result_origin"] == "repaired_main_20261014"]
        if len(rep_sub) > 0:
            sub = rep_sub
    if len(sub) == 0:
        return None
    return sub.iloc[0]


def _get_surface(surf: pd.DataFrame, scen: str, deg: int, method: str) -> pd.Series | None:
    sub = surf[(surf["setting"] == scen) & (surf["linearity_degree"] == deg) &
               (surf["N"] == 200) & (surf["method"] == method)]
    if method == "plain" and "result_origin" in sub.columns:
        rep_sub = sub[sub["result_origin"] == "repaired_main_20261014"]
        if len(rep_sub) > 0:
            sub = rep_sub
    if len(sub) == 0:
        return None
    return sub.iloc[0]


def make_figure(met: pd.DataFrame, surf: pd.DataFrame):
    plt.rcParams.update({
        "figure.dpi": 150, "savefig.dpi": 150, "font.size": 8.5,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.alpha": 0.25, "legend.frameon": False,
    })
    fig, axes = plt.subplots(1, 3, figsize=(12.2, 3.8))
    xs = np.arange(len(SCENARIOS))
    offsets = np.linspace(-0.32, 0.32, len(METHODS))

    def draw_panel(ax, val_fn, ylab, title, ylim, is_cov=False):
        if is_cov:
            lo, hi = _wilson_band(0.95, 100)
            ax.axhspan(lo, hi, color="#e6e6e6", alpha=0.85, zorder=0)
            ax.axhline(0.95, color="#333333", linestyle="--", linewidth=1.0, zorder=1)
        for j, m in enumerate(METHODS):
            x_pos = xs + offsets[j]
            labeled = False
            for i, (scen, _) in enumerate(SCENARIOS):
                v = val_fn(scen, m)
                if v is None or pd.isna(v):
                    continue
                v_plot = v
                if ylim is not None and v > ylim[1]:
                    v_plot = ylim[1] * 0.96
                    ax.annotate(f"{v:.2f}", (x_pos[i], v_plot), textcoords="offset points",
                                xytext=(0, -10), ha="center", va="top", fontsize=6.5,
                                fontweight="bold", color=METHOD_COLOR[m])
                ax.vlines(x_pos[i], 0.0, v_plot, color=METHOD_COLOR[m], alpha=0.35, linewidth=1.3, zorder=2)
                ax.plot(x_pos[i], v_plot, marker=METHOD_MARKER[m], color=METHOD_COLOR[m],
                        markersize=6.2, linestyle="none",
                        label=METHOD_PLAIN[m] if not labeled else "_nolegend_", zorder=3)
                labeled = True
        ax.set_xticks(xs)
        ax.set_xticklabels([lbl for _, lbl in SCENARIOS], fontsize=7.8)
        ax.set_ylabel(ylab, fontsize=8.5)
        ax.set_title(title, fontsize=9.0, fontweight="bold", pad=6)
        if ylim is not None:
            ax.set_ylim(*ylim)

    # Panel (a): Pooled ATT RMSE at d=1
    draw_panel(
        axes[0],
        lambda s, m: (r["rmse"] if (r := _get_scalar(met, s, 1, m)) is not None else np.nan),
        "Pooled ATT RMSE", "(a) Pooled ATT Accuracy (d = 1)", (0.0, 1.05),
    )
    # Panel (b): Pooled ATT 95% Coverage at d=1
    draw_panel(
        axes[1],
        lambda s, m: (r["cover95"] if (r := _get_scalar(met, s, 1, m)) is not None else np.nan),
        "Empirical 95% Coverage", "(b) Pooled ATT Coverage (d = 1)", (0.0, 1.05),
        is_cov=True,
    )
    # Panel (c): Individual CATT Surface RMSE at d=3 (nonlinear/interactive heterogeneity)
    draw_panel(
        axes[2],
        lambda s, m: (r["surf_rmse_mean"] if (r := _get_surface(surf, s, 3, m)) is not None else np.nan),
        "CATT Surface RMSE", "(c) Individual CATT Surface (d = 3)", (0.0, 2.05),
    )

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=len(METHODS),
               bbox_to_anchor=(0.5, -0.05), fontsize=8.3)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    out_pdf = FIG_DIR / "fig_bayesian_competitors.pdf"
    fig.savefig(out_pdf, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out_pdf}")
    if REV.exists():
        shutil.copy2(out_pdf, REV / "sim_figures" / out_pdf.name)


def make_main_table(met: pd.DataFrame, surf: pd.DataFrame) -> str:
    comp_methods = ["plain", "bdid", "longbet", "wang"]
    lines = [
        r"\begin{table}[htbp]",
        r"\centering\spacingset{1}\scriptsize",
        r"\caption{Head-to-head comparison of Bayesian and forest panel estimators across canonical and staggered designs ($n=200$, $R=100$ identical seeds per cell) at linear ($d=1$) and nonlinear/interactive ($d=3$) regimes. Each cell reports Pooled ATT RMSE (95\% coverage) and individual CATT-surface RMSE (pointwise 95\% coverage).}",
        r"\label{tab:bayesian_competitors}",
        r"\resizebox{\linewidth}{!}{%",
        r"\begin{tabular}{lc|cccc|cccc}",
        r"\toprule",
        r" & & \multicolumn{4}{c|}{Pooled ATT: RMSE (95\% Cov.)} & \multicolumn{4}{c}{CATT Surface: RMSE (95\% Cov.)} \\",
        r"Scenario & $d$ & DiD-BCF & BDID & LongBet & grf-DiD & DiD-BCF & BDID & LongBet & grf-DiD \\",
        r"\midrule",
    ]
    for idx, (scen, _) in enumerate(SCENARIOS):
        if idx > 0:
            lines.append(r"\addlinespace")
        for deg in (1, 3):
            att_cells, surf_cells = [], []
            for m in comp_methods:
                ra = _get_scalar(met, scen, deg, m)
                rs = _get_surface(surf, scen, deg, m)
                att_cells.append(f"{ra['rmse']:.3f} ({ra['cover95']:.2f})" if ra is not None else "--")
                surf_cells.append(
                    f"{rs['surf_rmse_mean']:.3f} ({rs['surf_cover95_mean']:.2f})" if rs is not None else "--"
                )
            lbl = SCEN_TEX[scen] if deg == 1 else ""
            lines.append(f"{lbl} & {deg} & " + " & ".join(att_cells) + " & " + " & ".join(surf_cells) + r" \\")
    lines += [
        r"\bottomrule",
        r"\end{tabular}}",
        r"\end{table}",
    ]
    return "\n".join(lines) + "\n"


def make_full_supplement_table(met: pd.DataFrame, surf: pd.DataFrame) -> str:
    lines = [
        r"\begin{table}[htbp]",
        r"\centering\spacingset{1}\scriptsize",
        r"\caption{Complete Bayesian competitor benchmark (Chib--Shimizu BDID and LongBet vs.\ DiD-BCF) across all covariate complexity degrees $d\in\{1,2,3\}$ ($n=200$, $R=100$). Reports Pooled ATT Bias, RMSE, and 95\% coverage alongside CATT-surface RMSE and pointwise 95\% coverage.}",
        r"\label{tab:bayesian_competitors_full}",
        r"\resizebox{\linewidth}{!}{%",
        r"\begin{tabular}{lc|rrr|rrr|rrr|rrr}",
        r"\toprule",
        r" & & \multicolumn{3}{c|}{DiD-BCF} & \multicolumn{3}{c|}{Chib--Shimizu BDID} & \multicolumn{3}{c|}{LongBet} & \multicolumn{3}{c}{CATT Surface RMSE} \\",
        r"Scenario & $d$ & Bias & RMSE & Cov95 & Bias & RMSE & Cov95 & Bias & RMSE & Cov95 & DiD-BCF & BDID & LongBet \\",
        r"\midrule",
    ]
    for idx, (scen, _) in enumerate(SCENARIOS):
        if idx > 0:
            lines.append(r"\addlinespace")
        for deg in (1, 2, 3):
            r_p = _get_scalar(met, scen, deg, "plain")
            r_b = _get_scalar(met, scen, deg, "bdid")
            r_l = _get_scalar(met, scen, deg, "longbet")
            s_p = _get_surface(surf, scen, deg, "plain")
            s_b = _get_surface(surf, scen, deg, "bdid")
            s_l = _get_surface(surf, scen, deg, "longbet")
            lbl = SCEN_TEX[scen] if deg == 1 else ""
            lines.append(
                f"{lbl} & {deg} & "
                f"{r_p['bias']:+.3f} & {r_p['rmse']:.3f} & {r_p['cover95']:.2f} & "
                f"{r_b['bias']:+.3f} & {r_b['rmse']:.3f} & {r_b['cover95']:.2f} & "
                f"{r_l['bias']:+.3f} & {r_l['rmse']:.3f} & {r_l['cover95']:.2f} & "
                f"{s_p['surf_rmse_mean']:.3f} & {s_b['surf_rmse_mean']:.3f} & {s_l['surf_rmse_mean']:.3f} \\\\"
            )
    lines += [
        r"\bottomrule",
        r"\end{tabular}}",
        r"\end{table}",
    ]
    return "\n".join(lines) + "\n"


def make_staggered_cells_table(met: pd.DataFrame) -> str:
    """Compare DiD-BCF, BDID, and LongBet across all 9 staggered GATT cells and 4 ES(k) horizons at d=1."""
    targets = [
        ("ATT", "ATT", "Pooled ATT"),
        ("ES", "k=0", "ES($k=0$)"),
        ("ES", "k=1", "ES($k=1$)"),
        ("ES", "k=2", "ES($k=2$)"),
        ("ES", "k=3", "ES($k=3$)"),
        ("GATT", "g=4_t=4", "GATT(4,4)"),
        ("GATT", "g=4_t=5", "GATT(4,5)"),
        ("GATT", "g=4_t=6", "GATT(4,6)"),
        ("GATT", "g=4_t=7", "GATT(4,7)"),
        ("GATT", "g=5_t=5", "GATT(5,5)"),
        ("GATT", "g=5_t=6", "GATT(5,6)"),
        ("GATT", "g=5_t=7", "GATT(5,7)"),
        ("GATT", "g=6_t=6", "GATT(6,6)"),
        ("GATT", "g=6_t=7", "GATT(6,7)"),
    ]
    lines = [
        r"\begin{table}[htbp]",
        r"\centering\spacingset{1}\scriptsize",
        r"\caption{Disaggregated staggered-adoption comparison ($d=1$, $n=200$, $R=100$) contrasting DiD-BCF against Chib--Shimizu BDID and LongBet across event-study horizons and all nine cohort-time cells.}",
        r"\label{tab:bayesian_staggered_cells}",
        r"\resizebox{\linewidth}{!}{%",
        r"\begin{tabular}{l|rrr|rrr|rrr}",
        r"\toprule",
        r" & \multicolumn{3}{c|}{DiD-BCF} & \multicolumn{3}{c|}{Chib--Shimizu BDID} & \multicolumn{3}{c}{LongBet} \\",
        r"Estimand & Bias & RMSE & Cov95 & Bias & RMSE & Cov95 & Bias & RMSE & Cov95 \\",
        r"\midrule",
    ]
    for idx, (et, eid, lbl) in enumerate(targets):
        if idx in (1, 5):
            lines.append(r"\addlinespace")
        rp = _get_scalar(met, "D_staggered", 1, "plain", et, eid)
        rb = _get_scalar(met, "D_staggered", 1, "bdid", et, eid)
        rl = _get_scalar(met, "D_staggered", 1, "longbet", et, eid)
        lines.append(
            f"{lbl} & "
            f"{rp['bias']:+.3f} & {rp['rmse']:.3f} & {rp['cover95']:.2f} & "
            f"{rb['bias']:+.3f} & {rb['rmse']:.3f} & {rb['cover95']:.2f} & "
            f"{rl['bias']:+.3f} & {rl['rmse']:.3f} & {rl['cover95']:.2f} \\\\"
        )
    lines += [
        r"\bottomrule",
        r"\end{tabular}}",
        r"\end{table}",
    ]
    return "\n".join(lines) + "\n"


def main():
    met, surf = load_combined()
    make_figure(met, surf)

    t_main = make_main_table(met, surf)
    p_main = TAB_DIR / "tab_bayesian_competitors.tex"
    p_main.write_text(t_main)
    print(f"Wrote {p_main}")

    t_full = make_full_supplement_table(met, surf)
    p_full = TAB_DIR / "tab_bayesian_competitors_full.tex"
    p_full.write_text(t_full)
    print(f"Wrote {p_full}")

    t_stag = make_staggered_cells_table(met)
    p_stag = TAB_DIR / "tab_bayesian_staggered_cells.tex"
    p_stag.write_text(t_stag)
    print(f"Wrote {p_stag}")

    if REV.exists():
        shutil.copy2(p_main, REV / "sim_tables" / p_main.name)
        shutil.copy2(p_full, REV / "sim_tables" / p_full.name)
        shutil.copy2(p_stag, REV / "sim_tables" / p_stag.name)


if __name__ == "__main__":
    main()
