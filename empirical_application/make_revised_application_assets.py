#!/usr/bin/env python3
"""Generate DiD-BCF-only sensitivity LaTeX tables and figure for the MPDTA application.

Reads outputs from ``empirical_application/results/`` and writes:
  * ``empirical_application/tables/tab_application_effect_prior_sensitivity.tex``
  * ``empirical_application/tables/tab_application_cohort_stratum_didbcf.tex``
  * ``empirical_application/results/fig_mpdta_prior_sensitivity.pdf``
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

PRIOR_SPECS = [
    (
        "DiD-BCF (Default: a=0.25, b=3, fixed)",
        r"Default ($\alpha_\tau=0.25, \beta_\tau=3$, fixed)",
        r"Default ($\alpha_\tau=0.25, \beta_\tau=3$, fixed)",
    ),
    (
        "DiD-BCF (Moderate: a=0.50, b=2, fixed)",
        r"Moderate ($\alpha_\tau=0.50, \beta_\tau=2$, fixed)",
        r"Moderate ($\alpha_\tau=0.50, \beta_\tau=2$, fixed)",
    ),
    (
        "DiD-BCF (Adaptive: a=0.50, b=2, IG leaf)",
        r"Adaptive ($\alpha_\tau=0.50, \beta_\tau=2$, IG leaf)",
        r"Adaptive ($\alpha_\tau=0.50, \beta_\tau=2$, IG leaf)",
    ),
    (
        "DiD-BCF (Weak: a=0.95, b=2, IG leaf)",
        r"Weak ($\alpha_\tau=0.95, \beta_\tau=2$, IG leaf)",
        r"Weak ($\alpha_\tau=0.95, \beta_\tau=2$, IG leaf)",
    ),
]


def _fmt_pct(mean_pct: float, lo: float, hi: float) -> str:
    return f"${mean_pct:+.2f}\\%$ ($[{lo:+.2f}, {hi:+.2f}]$)"


def _fmt_log(mean_log: float, lo: float, hi: float) -> str:
    return f"${mean_log:+.3f}$ ($[{lo:+.3f}, {hi:+.3f}]$)"


def build_effect_prior_sensitivity_table() -> str:
    lines = [
        r"\begin{table}[htbp]",
        r"\centering\spacingset{1}\scriptsize",
        (
            r"\caption{MPDTA minimum-wage effect sensitivity across DiD-BCF effect-forest shrinkage priors "
            r"(all specifications include county random intercepts and 100 effect trees). "
            r"Overall ATT and county-population tercile GATEs are reported on the percentage scale "
            r"($100[\exp(\tau)-1]$) with 95\% equal-tailed credible intervals; pairwise contrasts "
            r"(High minus Medium tercile, and Cohort 2004 Large minus Small split at $\texttt{lpop}=3.2578$) "
            r"are reported on the log-employment scale.}"
        ),
        r"\label{tab:mpdta_effect_prior_sensitivity}",
        r"\resizebox{\linewidth}{!}{%",
        r"\begin{tabular}{lcccccc}",
        r"\toprule",
        (
            r"Prior specification & Overall ATT (\%) & Small tercile (\%) & Medium tercile (\%) & "
            r"High tercile (\%) & High $-$ Medium (log) & Cohort 2004: L $-$ S (log) \\"
        ),
        r"\midrule",
    ]
    for model_key, tex_label, _ in PRIOR_SPECS:
        g_all = gates[(gates["model"] == model_key) & (gates["group"] == "All treated")].iloc[0]
        g_sm = gates[(gates["model"] == model_key) & (gates["group"] == "Small population")].iloc[0]
        g_md = gates[(gates["model"] == model_key) & (gates["group"] == "Medium population")].iloc[0]
        g_hi = gates[(gates["model"] == model_key) & (gates["group"] == "High population")].iloc[0]
        c_hm = contrasts[(contrasts["model"] == model_key) & (contrasts["contrast"] == "High - Medium")].iloc[0]
        c_04 = contrasts[(contrasts["model"] == model_key) & (contrasts["contrast"] == "Cohort 2004: Large - Small")].iloc[0]

        row = (
            f"{tex_label} & "
            f"{_fmt_pct(g_all['mean_pct'], g_all['lo95_pct'], g_all['hi95_pct'])} & "
            f"{_fmt_pct(g_sm['mean_pct'], g_sm['lo95_pct'], g_sm['hi95_pct'])} & "
            f"{_fmt_pct(g_md['mean_pct'], g_md['lo95_pct'], g_md['hi95_pct'])} & "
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


def build_cohort_stratum_didbcf_table() -> str:
    models = [
        ("DiD-BCF (Default: a=0.25, b=3, fixed)", "DiD-BCF (Default)"),
        ("DiD-BCF (Adaptive: a=0.50, b=2, IG leaf)", "DiD-BCF (Adaptive IG)"),
        ("DiD-BCF (Weak: a=0.95, b=2, IG leaf)", "DiD-BCF (Weak)"),
    ]
    lines = [
        r"\begin{table}[htbp]",
        r"\centering\spacingset{1}\scriptsize",
        (
            r"\caption{DiD-BCF cohort-time-stratum log-employment effects on MPDTA across effect-forest "
            r"shrinkage priors, stratified by the binary log-population cutoff "
            r"($\texttt{lpop}<3.2578$ vs.\ $\texttt{lpop}\ge 3.2578$) used by Chib and Shimizu (2025). "
            r"Each cell reports the posterior mean and 95\% equal-tailed credible interval on the log-employment "
            r"scale under the Default ($\alpha_\tau=0.25, \beta_\tau=3$, fixed leaf variance), "
            r"Adaptive IG ($\alpha_\tau=0.50, \beta_\tau=2$, inverse-gamma leaf variance), and "
            r"Weak ($\alpha_\tau=0.95, \beta_\tau=2$, inverse-gamma leaf variance) effect-forest priors.}"
        ),
        r"\label{tab:mpdta_cohort_stratum_didbcf}",
        r"\resizebox{\linewidth}{!}{%",
        r"\begin{tabular}{cccrccc}",
        r"\toprule",
        (
            r"Cohort $g$ & Year $t$ & Stratum & Counties & "
            r"DiD-BCF (Default) & DiD-BCF (Adaptive IG) & DiD-BCF (Weak) \\"
        ),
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
            rm = cells[
                (cells["model"] == m_key)
                & (cells["cohort"] == coh)
                & (cells["time"] == yr)
                & (cells["cs_stratum"] == st)
            ].iloc[0]
            vals.append(_fmt_log(rm["mean_log"], rm["lo95_log"], rm["hi95_log"]))
        lines.append(f"{coh} & {yr} & {st_lbl} & {nc} & " + " & ".join(vals) + r" \\")
    lines += [
        r"\bottomrule",
        r"\end{tabular}}",
        r"\end{table}",
    ]
    return "\n".join(lines) + "\n"


def build_figure() -> Path:
    plt.rcParams.update({
        "figure.dpi": 200,
        "savefig.dpi": 200,
        "font.size": 9.0,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "legend.frameon": False,
    })
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.4, 4.4))

    # ------------------------------------------------------------------
    # Panel (a): Overall ATT and population-tercile GATEs across all 4
    #            DiD-BCF effect-forest shrinkage priors
    # ------------------------------------------------------------------
    groups_a = [
        ("All treated", "Overall ATT\n(n=291)"),
        ("Small population", "Small tercile\n(n=72)"),
        ("Medium population", "Medium tercile\n(n=119)"),
        ("High population", "High tercile\n(n=100)"),
    ]
    prior_styles = [
        ("DiD-BCF (Default: a=0.25, b=3, fixed)", r"Default ($\alpha_\tau=0.25, \beta_\tau=3$, fixed)", "#1f77b4", "o", +0.24),
        ("DiD-BCF (Moderate: a=0.50, b=2, fixed)", r"Moderate ($\alpha_\tau=0.50, \beta_\tau=2$, fixed)", "#1b9e77", "s", +0.08),
        ("DiD-BCF (Adaptive: a=0.50, b=2, IG leaf)", r"Adaptive ($\alpha_\tau=0.50, \beta_\tau=2$, IG)", "#d95f02", "D", -0.08),
        ("DiD-BCF (Weak: a=0.95, b=2, IG leaf)", r"Weak ($\alpha_\tau=0.95, \beta_\tau=2$, IG)", "#b2182b", "^", -0.24),
    ]

    group_centers = np.arange(len(groups_a))[::-1].astype(float)
    ax1.grid(axis="x", alpha=0.28, linestyle="-", linewidth=0.7, zorder=0)
    ax1.axvline(0.0, color="#444444", linestyle="--", linewidth=1.0, zorder=1)
    for sep in [0.5, 1.5, 2.5]:
        ax1.axhline(sep, color="#e2e2e2", linewidth=0.8, zorder=0)

    for m_key, lbl, col, mk, dy in prior_styles:
        xs, xlo, xhi, ys = [], [], [], []
        for y_center, (grp_key, _) in zip(group_centers, groups_a):
            row = gates[(gates["model"] == m_key) & (gates["group"] == grp_key)].iloc[0]
            xs.append(row["mean_pct"])
            xlo.append(row["mean_pct"] - row["lo95_pct"])
            xhi.append(row["hi95_pct"] - row["mean_pct"])
            ys.append(y_center + dy)
        ax1.errorbar(
            xs,
            ys,
            xerr=[xlo, xhi],
            fmt=mk,
            color=col,
            markersize=5.6,
            elinewidth=1.55,
            capsize=2.6,
            capthick=1.1,
            label=lbl,
            zorder=3,
        )

    ax1.set_yticks(group_centers)
    ax1.set_yticklabels([lbl for _, lbl in groups_a], fontsize=8.5)
    ax1.set_ylim(-0.55, 3.55)
    ax1.set_xlim(-10.5, 2.2)
    ax1.set_xlabel(r"Teen Employment Effect, $100[\exp(\tau)-1]$ (%)", fontsize=8.8)
    ax1.set_title("(a) ATT and Population-Tercile GATEs across Effect Priors", fontsize=9.4, fontweight="bold", pad=8)
    ax1.legend(
        loc="upper center",
        bbox_to_anchor=(0.48, -0.17),
        ncol=2,
        fontsize=7.6,
        columnspacing=1.0,
        handletextpad=0.45,
    )

    # ------------------------------------------------------------------
    # Panel (b): DiD-BCF Cohort 2004 dynamic log-employment effects
    #            (Small vs. Large counties, Default vs. Weak prior)
    # ------------------------------------------------------------------
    years = np.array([2004, 2005, 2006, 2007], dtype=float)
    series_b = [
        ("DiD-BCF (Default: a=0.25, b=3, fixed)", 1, r"Default: Small ($\mathrm{lpop}<3.2578$)", "#1f77b4", "-", "o", -0.105),
        ("DiD-BCF (Default: a=0.25, b=3, fixed)", 2, r"Default: Large ($\mathrm{lpop}\geq 3.2578$)", "#1f77b4", "--", "o", -0.035),
        ("DiD-BCF (Weak: a=0.95, b=2, IG leaf)", 1, r"Weak: Small ($\mathrm{lpop}<3.2578$)", "#b2182b", "-", "^", +0.035),
        ("DiD-BCF (Weak: a=0.95, b=2, IG leaf)", 2, r"Weak: Large ($\mathrm{lpop}\geq 3.2578$)", "#b2182b", "--", "^", +0.105),
    ]

    ax2.grid(axis="y", alpha=0.28, linestyle="-", linewidth=0.7, zorder=0)
    ax2.axhline(0.0, color="#444444", linestyle="--", linewidth=1.0, zorder=1)

    for m_key, st, lbl, col, ls, mk, dx in series_b:
        sub = cells[
            (cells["model"] == m_key)
            & (cells["cohort"] == 2004)
            & (cells["cs_stratum"] == st)
        ].sort_values("time")
        means = sub["mean_log"].to_numpy()
        los = sub["lo95_log"].to_numpy()
        his = sub["hi95_log"].to_numpy()
        xs = years + dx
        mfc = col if st == 1 else "white"
        ax2.plot(xs, means, linestyle=ls, color=col, linewidth=1.4, alpha=0.88, zorder=2)
        ax2.errorbar(
            xs,
            means,
            yerr=[means - los, his - means],
            fmt=mk,
            color=col,
            markerfacecolor=mfc,
            markeredgewidth=1.25,
            markersize=6.0,
            elinewidth=1.3,
            capsize=2.6,
            capthick=1.05,
            label=lbl,
            zorder=3,
        )

    ax2.set_xticks(years)
    ax2.set_xticklabels([str(int(y)) for y in years], fontsize=8.5)
    ax2.set_xlim(2003.65, 2007.35)
    ax2.set_ylim(-0.285, 0.115)
    ax2.set_xlabel("Calendar Year (2004 Cohort: 10 Small, 10 Large Counties)", fontsize=8.8)
    ax2.set_ylabel("Cohort-Time Effect (Log Employment)", fontsize=8.8)
    ax2.set_title("(b) Cohort 2004 Dynamics by County Size (Default vs. Weak)", fontsize=9.4, fontweight="bold", pad=8)
    ax2.legend(
        loc="upper center",
        bbox_to_anchor=(0.50, -0.17),
        ncol=2,
        fontsize=7.6,
        columnspacing=1.0,
        handletextpad=0.45,
    )

    fig.subplots_adjust(left=0.11, right=0.985, top=0.90, bottom=0.25, wspace=0.26)
    out_pdf = RES / "fig_mpdta_prior_sensitivity.pdf"
    fig.savefig(out_pdf, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved figure to {out_pdf}")
    if REV.exists():
        (REV / "images").mkdir(parents=True, exist_ok=True)
        shutil.copy2(out_pdf, REV / "images" / out_pdf.name)
    return out_pdf


def main() -> None:
    t1 = build_effect_prior_sensitivity_table()
    p1 = TAB / "tab_application_effect_prior_sensitivity.tex"
    p1.write_text(t1)
    print(f"Wrote {p1}")

    t2 = build_cohort_stratum_didbcf_table()
    p2 = TAB / "tab_application_cohort_stratum_didbcf.tex"
    p2.write_text(t2)
    print(f"Wrote {p2}")

    if REV.exists():
        (REV / "sim_tables").mkdir(parents=True, exist_ok=True)
        shutil.copy2(p1, REV / "sim_tables" / p1.name)
        shutil.copy2(p2, REV / "sim_tables" / p2.name)

    build_figure()


if __name__ == "__main__":
    main()
