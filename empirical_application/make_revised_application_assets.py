#!/usr/bin/env python3
"""Generate LaTeX tables and figure for the revised MPDTA empirical application.

Reads outputs from ``empirical_application/results/`` and writes:
  * ``empirical_application/tables/tab_application_effect_prior_and_comparators.tex``
  * ``empirical_application/tables/tab_application_cohort_stratum_reconciliation.tex``
  * ``empirical_application/results/fig_mpdta_reconciliation.pdf``
and mirrors copies into ``../Revised_Submission/sim_tables/`` and ``../Revised_Submission/images/``.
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
RES = HERE / "results"
TAB = HERE / "tables"
REV = HERE.parent.parent / "Revised_Submission"

TAB.mkdir(parents=True, exist_ok=True)

gates = pd.read_csv(RES / "application_effect_prior_and_comparators_gates.csv")
contrasts = pd.read_csv(RES / "application_effect_prior_and_comparators_contrasts.csv")
cells = pd.read_csv(RES / "application_cohort_stratum_reconciliation.csv")

SHORT_LABELS = {
    "DiD-BCF (Default: a=0.25, b=3, fixed)": "DiD-BCF (default)",
    "DiD-BCF (Moderate: a=0.50, b=2, fixed)": "DiD-BCF (moderate)",
    "DiD-BCF (Adaptive: a=0.50, b=2, IG leaf)": "DiD-BCF (adaptive IG)",
    "DiD-BCF (Weak: a=0.95, b=2, IG leaf)": "DiD-BCF (weak prior)",
    "BDID (G=2, prePT=1)": "Chib--Shimizu BDID ($\\mathrm{prePT}=1$)",
    "BDID (G=2, prePT=0)": "Chib--Shimizu BDID ($\\mathrm{prePT}=0$)",
    "LongBet": "LongBet (unconfoundedness)",
}


def _fmt_pct(mean_pct: float, lo: float, hi: float) -> str:
    return f"${mean_pct:+.2f}\\%$ ($[{lo:+.2f}, {hi:+.2f}]$)"


def _fmt_log(mean_log: float, lo: float, hi: float) -> str:
    return f"${mean_log:+.3f}$ ($[{lo:+.3f}, {hi:+.3f}]$)"


def build_main_table() -> str:
    lines = [
        r"\begin{table}[htbp]",
        r"\centering\spacingset{1}\scriptsize",
        r"\caption{MPDTA minimum-wage effect estimates across DiD-BCF effect-forest shrinkage priors, Chib--Shimizu BDID ($G=2$ split at $\texttt{lpop}=3.2578$), and LongBet. Overall and population-tercile estimates are reported on the percentage scale ($100[\exp(\tau)-1]$) with 95\% equal-tailed credible intervals; pairwise contrasts are reported on the log-employment scale.}",
        r"\label{tab:mpdta_prior_comparators}",
        r"\resizebox{\linewidth}{!}{%",
        r"\begin{tabular}{lccccc}",
        r"\toprule",
        r"Specification & Overall ATT (\%) & Small Tercile (\%) & High Tercile (\%) & High $-$ Medium (log) & Cohort 2004: L $-$ S (log) \\",
        r"\midrule",
    ]
    model_order = list(SHORT_LABELS.keys())
    for idx, m in enumerate(model_order):
        if idx == 4:
            lines.append(r"\addlinespace")
        g_all = gates[(gates["model"] == m) & (gates["group"] == "All treated")].iloc[0]
        g_sm = gates[(gates["model"] == m) & (gates["group"] == "Small population")].iloc[0]
        g_hi = gates[(gates["model"] == m) & (gates["group"] == "High population")].iloc[0]
        c_hm = contrasts[(contrasts["model"] == m) & (contrasts["contrast"] == "High - Medium")].iloc[0]
        c_04 = contrasts[(contrasts["model"] == m) & (contrasts["contrast"] == "Cohort 2004: Large - Small")].iloc[0]

        row = (
            f"{SHORT_LABELS[m]} & "
            f"{_fmt_pct(g_all['mean_pct'], g_all['lo95_pct'], g_all['hi95_pct'])} & "
            f"{_fmt_pct(g_sm['mean_pct'], g_sm['lo95_pct'], g_sm['hi95_pct'])} & "
            f"{_fmt_pct(g_hi['mean_pct'], g_hi['lo95_pct'], g_hi['hi95_pct'])} & "
            f"{_fmt_log(c_hm['mean_log'], c_hm['lo95_log'], c_hm['hi95_log'])} & "
            f"{_fmt_log(c_04['mean_log'], c_04['lo95_log'], c_04['hi95_log'])} \\\\"
        )
        lines.append(row)

    lines += [
        r"\bottomrule",
        r"\end{tabular}}",
        r"\end{table}",
    ]
    return "\n".join(lines) + "\n"


def build_reconciliation_table() -> str:
    models = [
        ("DiD-BCF (Default: a=0.25, b=3, fixed)", "DiD-BCF (Default)"),
        ("DiD-BCF (Weak: a=0.95, b=2, IG leaf)", "DiD-BCF (Weak Prior)"),
        ("BDID (G=2, prePT=1)", "BDID ($\\mathrm{prePT}=1$)"),
    ]
    lines = [
        r"\begin{table}[htbp]",
        r"\centering\spacingset{1}\scriptsize",
        r"\caption{Cohort-time-stratum log-employment effects on MPDTA using the exact Chib--Shimizu binary log-population split ($\texttt{lpop}<3.2578$ vs.\ $\texttt{lpop}\ge 3.2578$). Each cell reports posterior mean and 95\% equal-tailed credible interval on the log scale.}",
        r"\label{tab:mpdta_cohort_reconciliation}",
        r"\resizebox{\linewidth}{!}{%",
        r"\begin{tabular}{cccrccc}",
        r"\toprule",
        r"Cohort $g$ & Year $t$ & Stratum & Counties & DiD-BCF (Default) & DiD-BCF (Weak Prior) & BDID ($\mathrm{prePT}=1$) \\",
        r"\midrule",
    ]
    sub = cells[cells["model"] == models[0][0]].sort_values(["cohort", "time", "cs_stratum"])
    prev_coh = None
    for _, r0 in sub.iterrows():
        coh = int(r0["cohort"])
        yr = int(r0["time"])
        st = int(r0["cs_stratum"])
        st_lbl = r0["stratum_label"]
        nc = int(r0["n_counties"])
        if prev_coh is not None and coh != prev_coh:
            lines.append(r"\addlinespace")
        prev_coh = coh
        vals = []
        for m_key, _ in models:
            rm = cells[(cells["model"] == m_key) & (cells["cohort"] == coh) & (cells["time"] == yr) & (cells["cs_stratum"] == st)].iloc[0]
            vals.append(_fmt_log(rm["mean_log"], rm["lo95_log"], rm["hi95_log"]))
        lines.append(f"{coh} & {yr} & {st_lbl} & {nc} & " + " & ".join(vals) + r" \\")
    lines += [
        r"\bottomrule",
        r"\end{tabular}}",
        r"\end{table}",
    ]
    return "\n".join(lines) + "\n"


def build_figure():
    plt.rcParams.update({
        "figure.dpi": 150, "savefig.dpi": 150, "font.size": 8.5,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.alpha": 0.25, "legend.frameon": False,
    })
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.0))

    # Left panel: Overall ATT across effect-forest priors, BDID, and LongBet
    models_left = [
        ("DiD-BCF (Default: a=0.25, b=3, fixed)", "DiD-BCF\n(default)", "#2a78d6", "o"),
        ("DiD-BCF (Moderate: a=0.50, b=2, fixed)", "DiD-BCF\n(moderate)", "#4a90e2", "s"),
        ("DiD-BCF (Adaptive: a=0.50, b=2, IG leaf)", "DiD-BCF\n(adaptive IG)", "#1e5aa8", "D"),
        ("DiD-BCF (Weak: a=0.95, b=2, IG leaf)", "DiD-BCF\n(weak prior)", "#0d3b75", "^"),
        ("BDID (G=2, prePT=1)", "BDID\n(prePT=1)", "#1baf7a", "P"),
        ("BDID (G=2, prePT=0)", "BDID\n(prePT=0)", "#66c2a5", "X"),
        ("LongBet", "LongBet\n(unconf.)", "#e34948", "*"),
    ]
    ys = np.arange(len(models_left))[::-1]
    ax1.axvline(0.0, color="#444444", linestyle="--", linewidth=1.0, zorder=1)
    for y_pos, (m_key, lbl, col, mk) in zip(ys, models_left):
        row = gates[(gates["model"] == m_key) & (gates["group"] == "All treated")].iloc[0]
        m_val, lo, hi = row["mean_pct"], row["lo95_pct"], row["hi95_pct"]
        ax1.hlines(y_pos, lo, hi, color=col, linewidth=2.0, zorder=2)
        ax1.plot(m_val, y_pos, marker=mk, color=col, markersize=7.0, zorder=3)
    ax1.set_yticks(ys)
    ax1.set_yticklabels([x[1] for x in models_left], fontsize=8.0)
    ax1.set_xlabel("Overall ATT on Teen Employment (%)", fontsize=8.8)
    ax1.set_title("(a) Overall ATT: Shrinkage Sensitivity & Comparators", fontsize=9.2, fontweight="bold")

    # Right panel: Cohort 2004 event-time dynamics by Small vs Large counties (lpop < 3.2578)
    years = np.array([2004, 2005, 2006, 2007])
    series = [
        ("DiD-BCF (Default: a=0.25, b=3, fixed)", 1, "DiD-BCF default (Small)", "#2a78d6", "-", "o", -0.09),
        ("DiD-BCF (Default: a=0.25, b=3, fixed)", 2, "DiD-BCF default (Large)", "#2a78d6", "--", "o", -0.03),
        ("DiD-BCF (Weak: a=0.95, b=2, IG leaf)", 1, "DiD-BCF weak (Small)", "#0d3b75", "-", "^", +0.03),
        ("BDID (G=2, prePT=1)", 1, "BDID prePT=1 (Small)", "#1baf7a", "-", "P", +0.09),
        ("BDID (G=2, prePT=1)", 2, "BDID prePT=1 (Large)", "#1baf7a", "--", "P", +0.15),
    ]
    ax2.axhline(0.0, color="#444444", linestyle="--", linewidth=1.0, zorder=1)
    for m_key, st, lbl, col, ls, mk, dx in series:
        sub = cells[(cells["model"] == m_key) & (cells["cohort"] == 2004) & (cells["cs_stratum"] == st)].sort_values("time")
        means = sub["mean_log"].to_numpy()
        los = sub["lo95_log"].to_numpy()
        his = sub["hi95_log"].to_numpy()
        xs = years + dx
        mfc = col if st == 1 else "white"
        ax2.plot(xs, means, linestyle=ls, color=col, linewidth=1.4, alpha=0.85, zorder=2)
        ax2.errorbar(xs, means, yerr=[means - los, his - means], fmt=mk, color=col,
                     markerfacecolor=mfc, markersize=5.8, elinewidth=1.0, capsize=2.0,
                     label=lbl, zorder=3)
    ax2.set_xticks(years)
    ax2.set_xticklabels([str(y) for y in years], fontsize=8.2)
    ax2.set_xlabel("Calendar Year (2004 Adoption Cohort; 10 Small, 10 Large Counties)", fontsize=8.5)
    ax2.set_ylabel("Cohort-Time-Stratum Effect (Log Employment)", fontsize=8.5)
    ax2.set_title("(b) Cohort 2004 Reconciliation (lpop < 3.2578 vs. >= 3.2578)", fontsize=9.2, fontweight="bold")
    ax2.legend(fontsize=7.0, loc="lower left", ncol=1)

    fig.tight_layout()
    out_pdf = RES / "fig_mpdta_reconciliation.pdf"
    fig.savefig(out_pdf, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved figure to {out_pdf}")
    if REV.exists():
        (REV / "images").mkdir(parents=True, exist_ok=True)
        shutil.copy2(out_pdf, REV / "images" / out_pdf.name)


def main():
    t1 = build_main_table()
    p1 = TAB / "tab_application_effect_prior_and_comparators.tex"
    p1.write_text(t1)
    print(f"Wrote {p1}")

    t2 = build_reconciliation_table()
    p2 = TAB / "tab_application_cohort_stratum_reconciliation.tex"
    p2.write_text(t2)
    print(f"Wrote {p2}")

    if REV.exists():
        (REV / "sim_tables").mkdir(parents=True, exist_ok=True)
        shutil.copy2(p1, REV / "sim_tables" / p1.name)
        shutil.copy2(p2, REV / "sim_tables" / p2.name)

    build_figure()


if __name__ == "__main__":
    main()
