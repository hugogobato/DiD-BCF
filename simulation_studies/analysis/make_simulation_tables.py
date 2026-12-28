#!/usr/bin/env python3
"""Regenerate the manuscript simulation LaTeX tables from the aggregated runs.

Reads (read-only):
  results/aggregated/                       consolidated simulation metrics
  results/twfe_and_goodman_bacon/           TWFE Goodman-Bacon decomposition
Writes (default): simulation_studies/results/tables/*.tex (13 tables; the 4
pre-trend / prior-sensitivity tables come from make_pretrend_and_sensitivity_assets.py).
Pass ``--mirror-jbes`` only when intentionally updating ``../JBES_Submission/sim_tables/``.
Pass ``--include-historical`` to also emit archived tables from ``Old_Simulation_Studies/``.
"""
from __future__ import annotations

import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd

SIM_DIR = Path(__file__).resolve().parents[1]
HERE = Path(__file__).resolve().parent
REPO_ROOT = SIM_DIR.parent
RES = SIM_DIR / "results"
sys.path.insert(0, str(SIM_DIR))
sys.path.insert(0, str(HERE))
from did_bcf_revision.config import slug_of  # noqa: E402
from style import load_metrics_with_bayesian, load_surface_with_bayesian  # noqa: E402

ETE = (
    REPO_ROOT / "Old_Simulation_Studies"
    / "Posterior_Correction_and_Reference_Fold" / "theory_calibration"
)
JBES = REPO_ROOT.parent / "JBES_Submission"
REVISED = REPO_ROOT.parent / "Revised_Submission"
TAB = RES / "tables"

AGG = RES / "aggregated"
BACON_DIR = RES / "twfe_and_goodman_bacon"
PUB_MET = load_metrics_with_bayesian(AGG, SIM_DIR)
PUB_SURF = load_surface_with_bayesian(AGG, SIM_DIR)
CORR_MET = COMP_MET = CORR_REP = COMP_REP = None

# Bayesian competitor benchmarks whose availability may vary on unrun designs
# (e.g., D_contamination or pending LongBet extended shards).
OPTIONAL_BENCHMARKS = {"bdid", "longbet"}


def _read_ete(directory: str, name: str) -> pd.DataFrame:
    return pd.read_csv(ETE / "results" / directory / name,
                       keep_default_na=False, na_values=[])


def _load_ete() -> None:
    global CORR_MET, COMP_MET, CORR_REP, COMP_REP
    if CORR_MET is not None:
        return
    CORR_MET = _read_ete("aggregated_correction", "metrics_mean_median.csv")
    COMP_MET = _read_ete("aggregated_completion", "metrics_mean_median.csv")
    CORR_REP = pd.read_csv(ETE / "results" / "aggregated_correction"
                           / "combined_per_replication.csv",
                           engine="python", keep_default_na=False, na_values=[],
                           on_bad_lines="skip")
    COMP_REP = pd.read_csv(ETE / "results" / "aggregated_completion"
                           / "combined_per_replication.csv",
                           engine="python", keep_default_na=False, na_values=[],
                           on_bad_lines="skip")

REF_EST = "reference_fold_convolution_rf"
REF_METHOD = "reference_fold_convolution"

# Published setting -> ETE design names holding the same DGP (sweep designs
# share the baseline/serial DGP at the listed sizes).
SETTING_DESIGNS = {
    "B1_baseline": ["baseline"],
    "B1_serial_corr": ["serial"],
    "B1_null": ["null"],
    "B1_strong_confounder": ["strong_confounder"],
    "B1_selection_obs": ["selection_obs"],
    "B2_sweep": ["baseline", "baseline_sweep", "baseline_sweep_d3"],
    "B2_sweep_serial": ["serial", "serial_sweep", "serial_sweep_d3"],
    "D_staggered": ["staggered"],
}


def f3(x) -> str:
    try:
        x = float(x)
    except (TypeError, ValueError):
        return "--"
    return "--" if not np.isfinite(x) else f"{x:0.3f}"


def sd_err_of(bias, rmse) -> float:
    try:
        return float(np.sqrt(max(float(rmse) ** 2 - float(bias) ** 2, 0.0)))
    except (TypeError, ValueError):
        return float("nan")


def raw_ratio(avg_post_sd, raw_sd) -> float:
    try:
        a, r = float(avg_post_sd), float(raw_sd)
    except (TypeError, ValueError):
        return float("nan")
    return a / r if np.isfinite(r) and r > 0 else float("nan")


def pub_row(setting, method, degree, N, etype, eid):
    sub = PUB_MET[(PUB_MET["setting"] == setting)
                  & (PUB_MET["method"] == method)
                  & (PUB_MET["linearity_degree"] == int(degree))
                  & (PUB_MET["N"] == int(N))
                  & (PUB_MET["estimand_type"] == etype)
                  & (PUB_MET["estimand_id"] == eid)]
    if sub.empty:
        return None
    assert len(sub) == 1, (setting, method, degree, N, etype, eid)
    return sub.iloc[0].to_dict()


def ref_row(setting, degree, N, etype, eid, task_est=REF_EST,
            method=REF_METHOD, summary="mean"):
    """Reference-fold metrics row, completion first, then correction_audit."""
    for frame in (COMP_MET, CORR_MET):
        sub = frame[(frame["design"].isin(SETTING_DESIGNS[setting]))
                    & (frame["degree"] == int(degree)) & (frame["N"] == int(N))
                    & (frame["task_estimator"] == task_est)
                    & (frame["method"] == method)
                    & (frame["point_summary"] == summary)
                    & (frame["estimand_type"] == etype)
                    & (frame["estimand_id"] == eid)]
        if len(sub) == 1:
            return sub.iloc[0].to_dict()
        assert len(sub) == 0, (setting, degree, N, etype, eid)
    return None


def ref_size(designs, degree, N, method, etype, eid,
             task_est=REF_EST):
    """Two-sided 5% rejection rate from per-replication rows.

    Completion first, then the correction_audit archive (whose null design only
    covers d=1,2); both store the one-tail minimum in ``p_bayes_tail_min``.
    The estimator filter matters: several audit variants share one method.
    """
    for perrep in (COMP_REP, CORR_REP):
        sub = perrep[(perrep["design"].isin(designs))
                     & (perrep["degree"] == int(degree))
                     & (perrep["N"] == int(N))
                     & (perrep["task_estimator"] == task_est)
                     & (perrep["method"] == method)
                     & (perrep["estimand_type"] == etype)
                     & (perrep["estimand_id"] == eid)]
        p = pd.to_numeric(sub["p_bayes_tail_min"], errors="coerce")
        p = p[p.notna()]
        if len(p):
            r = float((p < 0.025).mean())
            return r, len(p)
    return float("nan"), 0


def mcse_rate(r, n) -> float:
    try:
        return float(np.sqrt(float(r) * (1.0 - float(r)) / int(n)))
    except (TypeError, ValueError, ZeroDivisionError):
        return float("nan")


# --------------------------------------------------------------------------- #
# Scaffolding: longtable wrapper shared by the regenerated fragments.
# --------------------------------------------------------------------------- #
def longtable(path, colspec, caption, label, header, body, notes):
    ncols = len(colspec.replace("|", ""))
    lines = [r"{\footnotesize",
             rf"\begin{{longtable}}{{{colspec}}}",
             rf"\caption{{{caption}}}\label{{{label}}}\\",
             r"\toprule", header, r"\midrule", r"\endfirsthead",
             (r"\multicolumn{" + str(ncols) + r"}{l}{\emph{\footnotesize Table \ref{"
              + label + r"} continued from the previous page.}}\\"),
             r"\toprule", header, r"\midrule", r"\endhead",
             r"\midrule",
             (r"\multicolumn{" + str(ncols) + r"}{r}{\emph{\footnotesize continued on the next page}}\\"),
             r"\endfoot", r"\bottomrule", r"\endlastfoot"]
    lines += body
    lines += [r"\end{longtable}"]
    if notes:
        lines += [r"\noindent " + notes + r"\par\vspace{6pt}"]
    lines += ["}"]
    Path(path).write_text("\n".join(lines) + "\n")
    print("  ->", Path(path).name)


B1_HEAD = (r"Estimator & $d$ & Bias & SD(err) & RMSE & Cov.90 & Cov.95 & Len.95 & "
           r"$\overline{\mathrm{sd}}/\mathrm{SD}$ \\")
B1_NOTE = (r"\emph{Note.} $n=200$, 100 replications in each non-null cell, "
           r"$d$ is the linearity degree. Bias and RMSE are Monte-Carlo moments of "
           r"the estimation error and SD(err) is its standard deviation, "
           r"$\sqrt{\text{RMSE}^2-\text{Bias}^2}$ (the target itself varies by "
           r"replication, so the raw dispersion of the estimate is not the error "
           r"SD); Cov.90/95 are credible/confidence-interval coverage rates; Len.95 "
           r"the average 95\% interval length; $\overline{\mathrm{sd}}/\mathrm{SD}$ "
           r"the calibration ratio of the average reported posterior/standard "
           r"error to the raw Monte-Carlo SD of the estimates. Since realized "
           r"targets vary across replications, this descriptive ratio alone "
           r"does not diagnose calibration.")
B1_BLOCKS = ["B1_baseline", "B1_strong_confounder", "B1_serial_corr",
             "B1_selection_obs"]
B1_SCEN = {"B1_baseline": "Canonical: baseline",
           "B1_strong_confounder": "Canonical: strong confounder",
           "B1_serial_corr": "Canonical: serial correlation",
           "B1_selection_obs": "Canonical: selection on observables"}


def tab_b1(etype, eid, fname, label, caption, methods):
    body = []
    for s in B1_BLOCKS:
        body.append(r"\multicolumn{9}{l}{\textit{" + B1_SCEN[s] + r"}} \\")
        for d in (1, 2, 3):
            rows = []
            for meth, pub_method in methods:
                m = pub_row(s, pub_method, d, 200, etype, eid)
                assert m is not None, (s, pub_method, d)
                lab, cells = meth, [m["bias"], sd_err_of(m["bias"], m["rmse"]),
                                    m["rmse"], m["cover90"], m["cover95"],
                                    m["len95"], m["sd_ratio"]]
                rows.append((lab, d, cells))
            for lab, dd, cells in rows:
                body.append(f"\\quad {lab} & {dd} & " +
                            " & ".join(f3(c) for c in cells[:7]) + r" \\")
        body.append(r"\addlinespace")
    longtable(TAB / fname, "lr" + "r" * 7, caption, label, B1_HEAD, body,
              B1_NOTE)


ALL_METHODS = [("DiD-BCF", "plain"),
               ("TWFE", "twfe"),
               ("Callaway--Sant'Anna", "did_dr"),
               ("Gardner (did2s)", "did2s"),
               ("DoubleML DR-DiD", "doubleml"),
               ("Synthetic DiD", "synthdid"),
               ("grf-DiD (Wang)", "wang"),
               ("Chib--Shimizu BDID", "bdid"),
               ("LongBet", "longbet")]
ES_METHODS = [("DiD-BCF", "plain"),
              ("TWFE", "twfe"),
              ("Callaway--Sant'Anna", "did_dr"),
              ("Gardner (did2s)", "did2s"),
              ("DoubleML DR-DiD", "doubleml"),
              ("grf-DiD (Wang)", "wang"),
              ("Chib--Shimizu BDID", "bdid"),
              ("LongBet", "longbet")]
ATT_METHODS = ALL_METHODS
GATT_METHODS = ALL_METHODS


def tab_null():
    etypes = [("ATT", "ATT"), ("ES", "k=0"), ("GATT", "g=4_t=4")]
    method_sets = {"ATT": ALL_METHODS,
                   "ES": ES_METHODS,
                   "GATT": ALL_METHODS}
    body = []
    for et, eid in etypes:
        if et == "GATT" and eid == "g=4_t=4":
            hdr = r"$\mathrm{GATT}(4,4)$"
        else:
            eid_tex = eid.replace("_", r"\_").replace("=", "$=$")
            hdr = f"{et}, {eid_tex}"
        body.append(r"\multicolumn{8}{l}{\textit{" + hdr + r"}} \\")
        for d in (1, 2, 3):
            for lab, pub_method in method_sets[et]:
                m = pub_row("B1_null", pub_method, d, 200, et, eid)
                if m is None and pub_method in OPTIONAL_BENCHMARKS:
                    continue
                assert m is not None, ("null", pub_method, d, et)
                cells = [d, m["bias"], sd_err_of(m["bias"], m["rmse"]),
                         m["cover90"], m["cover95"], m["reject05"],
                         m["mcse_reject05"]]
                body.append("\\quad " + lab + " & " + str(int(cells[0])) +
                            " & " + " & ".join(f3(c) for c in cells[1:]) + r" \\")
        body.append(r"\addlinespace")
    head = (r"Estimator & $d$ & Bias & SD(err) & Cov.90 & Cov.95 & "
            r"Size (5\%) & MCSE \\")
    notes = (r"\emph{Note.} $n=200$. DiD-BCF, TWFE, Chib--Shimizu BDID, and LongBet use 200 replications "
             r"at each degree; the remaining frequentist benchmark estimators use 100 replications. "
             r"MCSE is the Monte-Carlo standard error of the rejection "
             r"rate. A nominal 5\% test has rejection probability 0.05.")
    longtable(TAB / "tab_null.tex", "lr" + "r" * 6,
              r"Behaviour under the sharp null $\tau\equiv 0$ (canonical "
              r"zero-effect design): bias, dispersion, coverage and the empirical size "
              r"of the two-sided 5\% test.", "tab:null", head, body, notes)


SWEEP_NS = [50, 100, 200, 400, 800]
SWEEP_NS_BENCH = [50, 100, 200, 400, 800, 1600]
SWEEP_METHODS = ALL_METHODS


def tab_sweep():
    body = []
    for s, it in (("B2_sweep", r"\textit{Sample-size sweep: independent errors}"),
                  ("B2_sweep_serial", r"\textit{Sample-size sweep: AR(1) serial correlation}")):
        body.append(r"\multicolumn{8}{l}{" + it + r"} \\")
        for lab, pub_method in SWEEP_METHODS:
            ns = [N for N in SWEEP_NS_BENCH
                  if pub_row(s, pub_method, 1, N, "GATT", "g=4_t=4") is not None]
            if not ns:
                continue
            for N in ns:
                m = pub_row(s, pub_method, 1, N, "GATT", "g=4_t=4")
                assert m is not None, (s, pub_method, N)
                cells = [N, m["bias"], sd_err_of(m["bias"], m["rmse"]),
                         m["rmse"], m["cover95"], m["len95"], m["sd_ratio"]]
                body.append("\\quad " + lab + " & " + str(int(cells[0])) +
                            " & " + " & ".join(f3(c) for c in cells[1:]) + r" \\")
            body.append(r"\addlinespace[2pt]")
        body.append(r"\addlinespace")
    head = (r"Estimator & $n$ & Bias & SD(err) & RMSE & Cov.95 & Len.95 & "
            r"$\overline{\mathrm{sd}}/\mathrm{SD}$ \\")
    notes = (r"\emph{Note.} 100 replications per cell. A consistent estimator "
             r"has $|\text{Bias}|\to 0$ and $\text{SD}\propto n^{-1/2}$; the "
             r"$\sqrt{n}$-scaled diagnostics are plotted in Figure~\ref{fig:sqrtn}.")
    longtable(TAB / "tab_sweep.tex", "lr" + "r" * 6,
              r"Sample-size sweep for $\mathrm{GATT}(g{=}4,t{=}4)$ at linearity degree "
              r"$d=1$: the estimand every method reports, so all estimators are "
              r"directly comparable across $n$.", "tab:sweep", head, body, notes)


def tab_sweep_deg():
    body = []
    for s, it in (("B2_sweep", r"\textit{Sample-size sweep: independent errors}"),
                  ("B2_sweep_serial", r"\textit{Sample-size sweep: AR(1) serial correlation}")):
        body.append(r"\multicolumn{9}{l}{" + it + r"} \\")
        for lab, pub_method in SWEEP_METHODS:
            ns = [N for N in SWEEP_NS_BENCH
                  if (pub_row(s, pub_method, 2, N, "GATT", "g=4_t=4") is not None
                      or pub_row(s, pub_method, 3, N, "GATT", "g=4_t=4") is not None)]
            if not ns:
                continue
            for N in ns:
                for d in (2, 3):
                    m = pub_row(s, pub_method, d, N, "GATT", "g=4_t=4")
                    if m is None and pub_method in OPTIONAL_BENCHMARKS:
                        continue
                    assert m is not None, (s, pub_method, d, N)
                    cells = [N, d, m["bias"],
                             sd_err_of(m["bias"], m["rmse"]), m["rmse"],
                             m["cover95"], m["len95"], m["sd_ratio"]]
                    body.append("\\quad " + lab + " & " +
                                str(int(cells[0])) + " & " + str(int(cells[1])) +
                                " & " + " & ".join(f3(c) for c in cells[2:])
                                + r" \\")
            body.append(r"\addlinespace[2pt]")
        body.append(r"\addlinespace")
    head = (r"Estimator & $n$ & $d$ & Bias & SD(err) & RMSE & Cov.95 & Len.95 & "
            r"$\overline{\mathrm{sd}}/\mathrm{SD}$ \\")
    notes = (r"\emph{Note.} 100 replications per cell; the $d=1$ counterpart is "
             r"Table \ref{tab:sweep}. TWFE and Synthetic DiD use no covariates, "
             r"so their entries are invariant to $d$ by construction. DoubleML "
             r"DR-DiD is available at all panel sizes in both sweeps.")
    longtable(TAB / "tab_sweep_deg.tex", "lrr" + "r" * 6,
              r"Sample-size sweep for $\mathrm{GATT}(g{=}4,t{=}4)$ at the nonlinear "
              r"degrees $d=2$ and $d=3$.", "tab:sweepdeg", head, body, notes)


def tab_smalln():
    NS = [50, 100, 200]
    body = []
    method_map = dict(ALL_METHODS)
    for s, it in (("B2_sweep", r"\textit{Independent errors}"),
                  ("B2_sweep_serial", r"\textit{AR(1) serial correlation}")):
        body.append(r"\multicolumn{14}{l}{" + it + r"} \\")
        for target, et, eid in ((r"$\gatt(4,4)$", "GATT", "g=4_t=4"),
                                (r"$\att$", "ATT", "ATT")):
            rows = []
            order = [lab for lab, _ in ALL_METHODS]
            for lab in order:
                cells = []
                pub_method = method_map[lab]
                for N in NS:
                    m = pub_row(s, pub_method, 1, N, et, eid)
                    if m is None:
                        cells += [(np.nan, 3, "")] * 4
                    else:
                        star = (r"$^{\dagger}$"
                                if float(m["retention"]) < 0.999 else "")
                        cells += [(m["bias"], 3, ""), (m["rmse"], 3, ""),
                                  (m["cover95"], 2, star),
                                  (m["sd_ratio"], 2, "")]
                out = [("--" if pd.isna(v) else f"{float(v):.{n}f}{sfx}")
                       for v, n, sfx in cells]
                rows.append((lab, out))
            for i, (lab, out) in enumerate(rows):
                first = target if i == 0 else " "
                body.append(" & ".join([first, lab] + out) + r" \\")
            body.append(r"\addlinespace[2pt]")
        body.append(r"\addlinespace")
    _write_smalln_table(body)


def _write_smalln_table(body):
    lines = [r"\begin{table}[htbp]", r"\centering", r"\scriptsize",
             r"\setlength{\tabcolsep}{2.6pt}",
             r"\caption{The small-panel end of the sample-size sweeps at linearity degree "
             r"$d=1$. Bias, RMSE, 95\% coverage and the calibration ratio "
             r"$\overline{\mathrm{sd}}/\mathrm{SD}$ for the cohort-time target "
             r"$\mathrm{GATT}(4,4)$ and the pooled $\mathrm{ATT}$.}",
             r"\label{tab:smalln}",
             r"\begin{tabular}{llrrrrrrrrrrrr}", r"\toprule",
             ("  &   & " + r"\multicolumn{4}{c}{$n=50$}" + " & "
              + r"\multicolumn{4}{c}{$n=100$}" + " & "
              + r"\multicolumn{4}{c}{$n=200$}" + r" \\"),
             (r"\cmidrule(lr){3-6} \cmidrule(lr){7-10} "
              r"\cmidrule(lr){11-14}"),
             ("Target & Estimator & Bias & RMSE & Cov. & "
              r"$\overline{\mathrm{sd}}/\mathrm{SD}$ & Bias & RMSE & Cov. & "
              r"$\overline{\mathrm{sd}}/\mathrm{SD}$ & Bias & RMSE & Cov. & "
              r"$\overline{\mathrm{sd}}/\mathrm{SD}$ \\"),
             r"\midrule"]
    lines += body
    lines += [r"\bottomrule", r"\end{tabular}",
              r"\par\smallskip\footnotesize \emph{Note.} 100 replications per "
              r"cell. $^{\dagger}$computed on the replications in which the "
              r"estimator returned an estimate. In these single-cohort designs "
              r"($G_i \in \{4,\infty\}$), the impact event-study coefficient "
              r"($k=0$) coincides with $\mathrm{GATT}(4,4)$ for TWFE and Gardner "
              r"(did2s), while Synthetic DiD is evaluated on the subpanel "
              r"$t \le 4$ for $\mathrm{GATT}(4,4)$. Pooled ATT for "
              r"Callaway--Sant'Anna and DoubleML DR-DiD uses simple aggregation "
              r"across post-treatment cells, Gardner (did2s) uses a static "
              r"second stage, and grf-DiD aggregates doubly-robust cell scores "
              r"with unit-clustered standard errors.",
              r"\end{table}"]
    (TAB / "tab_smalln.tex").write_text("\n".join(lines) + "\n")
    print("  -> tab_smalln.tex")


def tab_surface():
    blocks = ["B1_baseline", "B1_strong_confounder", "B1_serial_corr",
              "B1_selection_obs", "D_staggered", "D_contamination"]
    scen = {
        "B1_baseline": "Canonical: baseline",
        "B1_strong_confounder": "Canonical: strong confounder",
        "B1_serial_corr": "Canonical: serial correlation",
        "B1_selection_obs": "Canonical: selection on observables",
        "D_staggered": "Staggered adoption (baseline dynamics)",
        "D_contamination": "Staggered adoption (amplified dynamics)",
    }
    order = ALL_METHODS
    body = []
    for s in blocks:
        body.append(r"\multicolumn{7}{l}{\textit{" + scen[s] + r"}} \\")
        for d in (1, 2, 3):
            for lab, meth in order:
                m = pub_row_surface(s, meth, d)
                if m is None and meth in OPTIONAL_BENCHMARKS:
                    continue
                assert m is not None, (s, meth, d)
                body.append(
                    f"\\quad {lab} & {d} & "
                    f"{f3(m['surf_rmse_mean'])} ({f3(m['surf_rmse_sd'])}) & "
                    f"{f3(m['surf_mae_mean'])} & {f3(m['surf_mape_mean'])} & "
                    f"{f3(m['surf_cover95_mean'])} & {f3(m['surf_len95_mean'])} \\\\")
        body.append(r"\addlinespace")
    body.append(r"\addlinespace")
    head = r"Estimator & $d$ & RMSE (SD) & MAE & MAPE & Cov.95 & Len.95 \\"
    longtable(TAB / "tab_surface.tex", "lr" + "r" * 5,
              r"CATT-surface accuracy: error of the estimated individual treatment "
              r"effect over the treated observations, averaged across replications "
              r"(Monte-Carlo SD of the within-replication RMSE in parentheses).",
              "tab:surface", head, body,
              r"\emph{Note.} $n=200$, 100 replications. Frequentist estimators that produce "
              r"only cell-level effects have their $\mathrm{GATT}(g,t)$ (or "
              r"event-study, or overall ATT) estimate broadcast to every treated "
              r"observation in the cell, whereas DiD-BCF, Chib--Shimizu BDID, and LongBet "
              r"produce individual-level post-treatment effect draws. Cov.95 is "
              r"\emph{pointwise} coverage of the individual effect.")


def pub_row_surface(setting, method, degree):
    sub = PUB_SURF[(PUB_SURF["setting"] == setting)
                   & (PUB_SURF["method"] == method)
                   & (PUB_SURF["linearity_degree"] == int(degree))
                   & (PUB_SURF["N"] == 200)]
    if sub.empty:
        return None
    assert len(sub) == 1, (setting, method, degree)
    return sub.iloc[0].to_dict()


def tab_smalln_surface():
    NS = [50, 100, 200]
    order = ALL_METHODS
    lines = [r"\begin{table}[htbp]", r"\centering", r"\scriptsize",
             r"\setlength{\tabcolsep}{4pt}",
             r"\caption{Individual-level CATT surface at the small-panel end of the "
             r"sample-size sweeps, $d=1$. Within-replication RMSE and MAPE over the "
             r"treated observations, and pointwise 95\% coverage, averaged "
             r"across replications.}",
             r"\label{tab:smallnsurface}",
             r"\begin{tabular}{ll" + "rrr" * len(NS) + "}", r"\toprule",
             " & ".join([" ", " "] + [r"\multicolumn{3}{c}{$n=%d$}" % n
                                      for n in NS]) + r" \\",
             " ".join(r"\cmidrule(lr){%d-%d}" % (3 + 3 * i, 5 + 3 * i)
                      for i in range(len(NS))),
             " & ".join(["Design", "Estimator"] +
                        ["RMSE", "MAPE", "Cov."] * len(NS)) + r" \\",
             r"\midrule"]
    for setting, it in (("B2_sweep", "Independent"),
                        ("B2_sweep_serial", "AR(1) serial")):
        blk = PUB_SURF[(PUB_SURF["linearity_degree"] == 1)
                       & PUB_SURF["N"].isin(NS)
                       & (PUB_SURF["setting"] == setting)]
        first = True
        for lab, meth in order:
            g = blk[blk["method"] == meth]
            if g.empty:
                continue
            cells = []
            for N in NS:
                r = g[g["N"] == N]
                if r.empty:
                    cells += ["--"] * 3
                    continue
                r = r.iloc[0]
                cells += [f3(r["surf_rmse_mean"]), f3(r["surf_mape_mean"]),
                          ("--" if pd.isna(r["surf_cover95_mean"])
                           else f"{r['surf_cover95_mean']:.2f}")]
            lines.append(" & ".join([it if first else " ", lab] + cells)
                         + r" \\")
            first = False
        lines.append(r"\addlinespace")
    lines += [r"\bottomrule", r"\end{tabular}",
              r"\par\smallskip\footnotesize \emph{Note.} Frequentist benchmark "
              r"estimators report a single number per cohort-time cell (broadcast "
              r"to the individuals in the cell), whereas DiD-BCF, Chib--Shimizu "
              r"BDID, and LongBet produce individual-level post-treatment effect "
              r"draws.",
              r"\end{table}"]
    (TAB / "tab_smalln_surface.tex").write_text("\n".join(lines) + "\n")
    print("  -> tab_smalln_surface.tex")


def tab_bacon():
    lines = [r"\begin{table}[htbp]", r"\centering", r"\footnotesize",
             r"\caption{Goodman-Bacon (2021) decomposition of the TWFE estimate "
             r"under staggered adoption with cohort- and event-time-varying "
             r"effects, averaged over 500 replications.}",
             r"\label{tab:bacon}",
             r"\begin{tabular}{lrrr}", r"\toprule",
             r"Comparison type & Weight & $\widehat{DD}$ & Contribution \\",
             r"\midrule"]
    for s, slabel in (("D_staggered", "Staggered adoption (baseline dynamics)"),
                      ("D_contamination", "Staggered adoption (amplified dynamics)")):
        slug = slug_of(s)
        comp_p = BACON_DIR / f"goodman_bacon_components_{slug}.csv"
        summ_p = BACON_DIR / f"goodman_bacon_summary_{slug}.csv"
        if not comp_p.exists():
            comp_p = AGG / f"goodman_bacon_components_{s}.csv"
        if not summ_p.exists():
            summ_p = AGG / f"goodman_bacon_summary_{s}.csv"
        if not comp_p.exists() or not summ_p.exists():
            continue
        comp = pd.read_csv(comp_p)
        summ = pd.read_csv(summ_p)
        lines.append(r"\multicolumn{4}{l}{\textit{" + slabel + r"}} \\")
        for _, r in comp.iterrows():
            lines.append(f"\\quad {r['type'].replace('_', ' ')} & {f3(r['weight'])} & "
                         f"{f3(r['dd'])} & {f3(r['contribution'])} \\\\")
        srow = summ.iloc[0]
        lines.append(r"\quad \textit{TWFE estimate} & \multicolumn{3}{r}{"
                     f"{f3(srow['twfe'])}" r"} \\")
        lines.append(r"\quad \textit{true ATT} & \multicolumn{3}{r}{"
                     f"{f3(srow['att_true'])}" r"} \\")
        lines.append(r"\quad \textit{TWFE bias} & \multicolumn{3}{r}{"
                     f"{f3(srow['twfe_bias'])}" r"} \\")
        lines.append(r"\quad \textit{weight on already-treated comparisons} & "
                     r"\multicolumn{3}{r}{" f"{f3(srow['weight_already_treated'])}" r"} \\")
        lines.append(r"\addlinespace")
    lines += [r"\addlinespace", r"\bottomrule", r"\end{tabular}",
              r"\begin{minipage}{\linewidth}\vspace{2pt}\footnotesize",
              r"\emph{Note.} ``Earlier vs.\ later'' and ``later vs.\ earlier'' are "
              r"the two-by-two comparisons that use already-treated units as "
              r"controls; their combined weight is reported in the last line of "
              r"each block. Weights are normalised over all two-by-two "
              r"comparisons including those against the never-treated group.",
              r"\end{minipage}", r"\end{table}"]
    (TAB / "tab_bacon.tex").write_text("\n".join(lines) + "\n")
    print("  -> tab_bacon.tex")


def tab_staggered_main():
    lines = [
        r"\begin{table}[htbp]",
        r"\centering",
        r"\footnotesize",
        r"\caption{Treatment effect estimands under staggered adoption with cohort- and event-time-varying effects ($d=1$, $N=200$, 100 replications).}",
        r"\label{tab:staggered_main}",
        r"\spacingset{0.94}",
        r"\setlength{\tabcolsep}{6pt}",
        r"\begin{tabular}{llrrrrr}",
        r"\toprule",
        r"Estimator & Target & True & Bias & SD(err) & RMSE & Cov.\ 95\% \\",
        r"\midrule",
    ]
    for idx, (meth, pub_method) in enumerate(ES_METHODS):
        if idx > 0:
            lines.append(r"\midrule")
        for k in (0, 1, 2, 3):
            m = pub_row("D_staggered", pub_method, 1, 200, "ES", f"k={k}")
            assert m is not None, ("staggered_main", pub_method, f"k={k}")
            first = meth if k == 0 else ""
            lines.append(
                f"{first} & ATT($k={k}$) & {f3(m['mean_true'])} & {f3(m['bias'])} & "
                f"{f3(sd_err_of(m['bias'], m['rmse']))} & {f3(m['rmse'])} & {f3(m['cover95'])} \\\\"
            )
        m_att = pub_row("D_staggered", pub_method, 1, 200, "ATT", "ATT")
        if m_att is not None:
            lines.append(r"\addlinespace[1.5pt]")
            lines.append(
                f" & Pooled ATT & {f3(m_att['mean_true'])} & {f3(m_att['bias'])} & "
                f"{f3(sd_err_of(m_att['bias'], m_att['rmse']))} & {f3(m_att['rmse'])} & {f3(m_att['cover95'])} \\\\"
            )
    m_sd = pub_row("D_staggered", "synthdid", 1, 200, "ATT", "ATT")
    if m_sd is not None:
        lines.append(r"\midrule")
        lines.append(
            f"Synthetic DiD & Pooled ATT & {f3(m_sd['mean_true'])} & {f3(m_sd['bias'])} & "
            f"{f3(sd_err_of(m_sd['bias'], m_sd['rmse']))} & {f3(m_sd['rmse'])} & {f3(m_sd['cover95'])} \\\\"
        )
    lines += [
        r"\bottomrule",
        r"\end{tabular}",
        r"\par\smallskip\footnotesize \emph{Note.} Event-study ATT($k$) and pooled ATT for Callaway--Sant'Anna and DoubleML DR-DiD use dynamic and simple cell aggregation, Gardner (did2s) uses dynamic and static second-stage regressions, and grf-DiD (Wang) aggregates doubly-robust cell scores with unit-clustered standard errors. Synthetic DiD reports the pooled ATT only.",
        r"\end{table}",
    ]
    (TAB / "tab_staggered_main.tex").write_text("\n".join(lines) + "\n")
    print("  -> tab_staggered_main.tex")


def tab_staggered_es():
    body = []
    for s, slabel in (("D_staggered", "Staggered adoption (baseline dynamics)"),
                      ("D_contamination", "Staggered adoption (amplified dynamics)")):
        body.append(r"\multicolumn{7}{l}{\textit{" + slabel + r"}} \\")
        for meth, pub_method in ES_METHODS:
            emitted = False
            for k in (0, 1, 2, 3):
                m = pub_row(s, pub_method, 1, 200, "ES", f"k={k}")
                if m is None and pub_method in OPTIONAL_BENCHMARKS:
                    continue
                assert m is not None, (s, pub_method, k)
                cells = [k, m["mean_true"], m["bias"],
                         sd_err_of(m["bias"], m["rmse"]), m["rmse"], m["cover95"]]
                body.append("\\quad " + meth + " & " +
                            " & ".join([str(cells[0])] + [f3(c) for c in cells[1:]])
                            + r" \\")
                emitted = True
            if emitted:
                body.append(r"\addlinespace[2pt]")
        body.append(r"\addlinespace")
    body.append(r"\addlinespace")
    head = (r"Estimator & $k$ & True ATT($k$) & Bias & SD(err) & RMSE & Cov.95 \\")
    notes = (r"\emph{Note.} The true effect grows with exposure $k$ and differs "
             r"across cohorts, so ATT($k$) is not constant. For Callaway--Sant'Anna "
             r"and DoubleML DR-DiD, event-study targets are obtained via dynamic "
             r"aggregation across $(g,t)$ cells; for grf-DiD (Wang), doubly-robust "
             r"cell scores are aggregated by event time $k=t-g$ with unit-clustered "
             r"standard errors. Disaggregated $(g,t)$ summaries are reported in "
             r"Tables \ref{tab:staggered_gatt} and \ref{tab:staggeredcells}, and "
             r"nonlinear degrees in Table \ref{tab:staggereddeg}.")
    longtable(TAB / "tab_staggered.tex", "lr" + "r" * 5,
              r"Event-study estimands under staggered adoption with cohort- and "
              r"event-time-varying effects ($d=1$, $n=200$, 100 replications).",
              "tab:staggered", head, body, notes)


def tab_staggered_gatt():
    order = [("DiD-BCF", "plain"),
             ("Callaway--Sant'Anna", "did_dr"),
             ("DoubleML DR-DiD", "doubleml"),
             ("grf-DiD (Wang)", "wang"),
             ("Chib--Shimizu BDID", "bdid"),
             ("LongBet", "longbet")]
    body = []
    for s, slabel in (("D_staggered", "Staggered adoption (baseline dynamics)"),
                      ("D_contamination", "Staggered adoption (amplified dynamics)")):
        body.append(r"\multicolumn{8}{l}{\textit{" + slabel + r"}} \\")
        for d in (1, 2, 3):
            for lab, pub_method in order:
                sub = PUB_MET[(PUB_MET["setting"] == s)
                              & (PUB_MET["method"] == pub_method)
                              & (PUB_MET["linearity_degree"] == d)
                              & (PUB_MET["estimand_type"] == "GATT")]
                vals = [r.to_dict() for _, r in sub.iterrows()]
                if len(vals) == 0 and pub_method in OPTIONAL_BENCHMARKS:
                    continue
                assert len(vals) == 9, (s, pub_method, d, len(vals))
                n = len(vals)
                mean_true = float(np.mean([v["mean_true"] for v in vals]))
                bias = float(np.mean([v["bias"] for v in vals]))
                emp = float(np.mean([sd_err_of(v["bias"], v["rmse"])
                                     for v in vals]))
                rmse = float(np.mean([v["rmse"] for v in vals]))
                cov = float(np.mean([v["cover95"] for v in vals]))
                body.append(f"\\quad {lab} & {d} & {n} & {f3(mean_true)} & "
                            f"{f3(bias)} & {f3(emp)} & {f3(rmse)} & {f3(cov)} \\\\")
            body.append(r"\addlinespace[2pt]")
        body.append(r"\addlinespace")
    body.append(r"\addlinespace")
    head = [r"Estimator & $d$ & Cells & True & Bias & SD(err) & RMSE & Cov.95 \\"]
    longtable(TAB / "tab_staggered_gatt.tex", "lrr" + "r" * 5,
              r"Cohort-by-time estimands $\mathrm{GATT}(g,t)$ under staggered "
              r"adoption, averaged over the estimated cells ($n=200$, all three "
              r"linearity degrees).", "tab:staggered_gatt", head[0], body,
              r"\emph{Note.} ``Cells'' is the number of $(g,t)$ cells each "
              r"estimator reports; all quantities are unweighted averages across "
              r"those cells, which mixes cohorts and event times. The cell-by-cell "
              r"version at $d=1$ is Table \ref{tab:staggeredcells}.")


def tab_staggered_cells():
    order = [("DiD-BCF", "plain"),
             ("Callaway--Sant'Anna", "did_dr"),
             ("DoubleML DR-DiD", "doubleml"),
             ("grf-DiD (Wang)", "wang"),
             ("Chib--Shimizu BDID", "bdid"),
             ("LongBet", "longbet")]
    body = []
    cells = [((4, 4), 0), ((5, 5), 0), ((6, 6), 0),
             ((4, 5), 1), ((5, 6), 1), ((6, 7), 1),
             ((4, 6), 2), ((5, 7), 2), ((4, 7), 3)]
    for s, slabel in (("D_staggered", "Staggered adoption (baseline dynamics)"),
                      ("D_contamination", "Staggered adoption (amplified dynamics)")):
        body.append(r"\multicolumn{8}{l}{\textit{" + slabel + r"}} \\")
        for (g, t), k in cells:
            body.append(r"\multicolumn{8}{l}{\quad $k=" + str(k) + r"$, cohort $g="
                        + str(g) + r"$} \\")
            for lab, pub_method in order:
                m = pub_row(s, pub_method, 1, 200, "GATT",
                            f"g={g}_t={t}")
                if m is None and pub_method in OPTIONAL_BENCHMARKS:
                    continue
                assert m is not None, (s, pub_method, g, t)
                cells_out = [g, t, k, m["mean_true"], m["bias"], m["rmse"],
                             m["cover95"]]
                body.append("\\quad\\quad " + lab + " & " +
                            " & ".join([str(cells_out[0]), str(cells_out[1]),
                                        str(cells_out[2])]
                                       + [f3(c) for c in cells_out[3:]]) + r" \\")
            body.append(r"\addlinespace[2pt]")
        body.append(r"\addlinespace")
    body.append(r"\addlinespace")
    head = [r"Estimator & $g$ & $t$ & $k$ & True & Bias & RMSE & Cov.95 \\"]
    longtable(TAB / "tab_staggered_cells.tex", "lrrr" + "r" * 4,
              r"Cell-by-cell cohort-time estimands $\mathrm{GATT}(g,t)$ under staggered "
              r"adoption, grouped by event time $k=t-g$ ($d=1$, $n=200$, 100 "
              r"replications).", "tab:staggeredcells", head[0], body,
              r"\emph{Note.} Every estimator here reports the same $(g,t)$ cell, "
              r"so the comparison is exact and requires no aggregation. TWFE and "
              r"Gardner are absent because they report only pooled or event-time "
              r"coefficients; see Table \ref{tab:staggered}. Reading down a fixed "
              r"$k$ block shows how each estimator degrades as the cohort adopts "
              r"later and its control group shrinks.")


def tab_staggered_deg():
    body = []
    for s, slabel in (("D_staggered", "Staggered adoption (baseline dynamics)"),
                      ("D_contamination", "Staggered adoption (amplified dynamics)")):
        body.append(r"\multicolumn{8}{l}{\textit{" + slabel + r"}} \\")
        for meth, pub_method in ES_METHODS:
            emitted = False
            for d in (2, 3):
                for k in (0, 1, 2, 3):
                    m = pub_row(s, pub_method, d, 200, "ES",
                                f"k={k}")
                    if m is None and pub_method in OPTIONAL_BENCHMARKS:
                        continue
                    assert m is not None, (s, pub_method, d, k)
                    cells = [d, k, m["mean_true"], m["bias"],
                             sd_err_of(m["bias"], m["rmse"]), m["rmse"],
                             m["cover95"]]
                    body.append("\\quad " + meth + " & " +
                                " & ".join([str(cells[0]), str(cells[1])]
                                           + [f3(c) for c in cells[2:]]) + r" \\")
                    emitted = True
            if emitted:
                body.append(r"\addlinespace[2pt]")
        body.append(r"\addlinespace")
    head = (r"Estimator & $d$ & $k$ & True ATT($k$) & Bias & SD(err) & RMSE & "
            r"Cov.95 \\")
    longtable(TAB / "tab_staggered_deg.tex", "lrr" + "r" * 5,
              r"Event-study estimands under staggered adoption at the nonlinear degrees "
              r"$d=2$ and $d=3$ ($n=200$, 100 replications).",
              "tab:staggereddeg", head, body,
              r"\emph{Note.} The $d=1$ counterpart is Table \ref{tab:staggered}. "
              r"TWFE uses no covariates, so its entries are invariant to $d$ by "
              r"construction; at $d=3$ the treatment-effect surface itself becomes "
              r"quadratic, so the true ATT($k$) path changes as well.")


PT_ORDER = ["PT_hold", "PT_conditional", "PT_violation_g05", "PT_violation_g10",
            "PT_violation_g20", "PT_violation_g40", "PT_violation_a20",
            "PT_violation_het10", "PT_violation_het20", "PT_violation_het40"]
PT_VIOLATION = {"PT_hold": "none (PTA holds)",
                "PT_conditional": "unconditional only",
                "PT_violation_g05": "group slope 0.05",
                "PT_violation_g10": "group slope 0.10",
                "PT_violation_g20": "group slope 0.20",
                "PT_violation_g40": "group slope 0.40",
                "PT_violation_a20": r"via $\alpha_i$",
                "PT_violation_het10": "heterogeneous, cancels",
                "PT_violation_het20": "heterogeneous, cancels",
                "PT_violation_het40": "heterogeneous, cancels"}


def pt_detect(design, degree, method, etype, eid):
    sub = COMP_REP[(COMP_REP["design"] == design)
                   & (COMP_REP["degree"] == int(degree))
                   & (COMP_REP["method"] == method)
                   & (COMP_REP["estimand_type"] == etype)
                   & (COMP_REP["estimand_id"] == eid)]
    p = pd.to_numeric(sub["p_bayes_tail_min"], errors="coerce")
    p = p[p.notna()]
    if len(p) == 0:
        return float("nan"), 0
    return float((p < 0.025).mean()), len(p)


def pt_anyk(design, degree, method):
    sub = COMP_REP[(COMP_REP["design"] == design)
                   & (COMP_REP["degree"] == int(degree))
                   & (COMP_REP["method"] == method)
                   & (COMP_REP["estimand_type"] == "PRE")
                   & (COMP_REP["estimand_id"].str.startswith("k="))]
    if sub.empty:
        return float("nan"), 0
    vals = pd.to_numeric(sub["p_bayes_tail_min"], errors="coerce")
    sub = sub.assign(_p=vals.values).dropna(subset=["_p"])
    if sub.empty:
        return float("nan"), 0
    per_rep = sub.groupby("rep")["_p"].min() * 3.0
    per_rep = per_rep.clip(upper=1.0)
    return float((per_rep < 0.025).mean()), int(len(per_rep))


def pt_metric(design, degree, method):
    sub = COMP_MET[(COMP_MET["design"] == design)
                   & (COMP_MET["degree"] == int(degree))
                   & (COMP_MET["method"] == method)
                   & (COMP_MET["point_summary"] == "mean")
                   & (COMP_MET["estimand_type"] == "PRE")
                   & (COMP_MET["estimand_id"] == "slope")]
    assert len(sub) == 1, (design, degree, method)
    return sub.iloc[0].to_dict()


def pt_twfe(design, degree):
    m = pub_row(design, "twfe_es", degree, 200, "PRE", "slope")
    assert m is not None, (design, degree)
    return m["reject05"]


def tab_pretrend(degree, fname):
    body = []
    for design in PT_ORDER:
        for ver, meth in (("raw", "pretrend"),
                          ("ref. fold", "reference_fold_pretrend")):
            sdet, _ = pt_detect(design, degree, meth, "PRE", "slope")
            cdet, _ = pt_detect(design, degree, meth, "PRE_SUBC", "X1_slope")
            adet, _ = pt_anyk(design, degree, meth)
            sm = pt_metric(design, degree, meth)
            body.append(" & ".join([
                design.replace("_", r"\_") if ver == "raw" else " ",
                ver, PT_VIOLATION[design], f3(sm["mean_true"]),
                f3(sdet), f3(cdet), f3(adet),
                f3(sm["bias"]), f3(sm["cover95"]),
                f3(pt_twfe(design, degree)) if ver == "raw" else " "])
                + r" \\")
        body.append(r"\addlinespace[2pt]")
    lines = [r"% Auto-generated by Results/analysis/make_jbes_sim_tables.py.",
             r"\begin{tabular}{lllrrrrrrrr}",
             r"\toprule",
             (r"Scenario & Diagnostic & Violation & True & "
              r"\multicolumn{3}{c}{Detection} & "
              r"\multicolumn{2}{c}{Slope recovery} & TWFE \\"),
             r"\cmidrule(lr){5-7}\cmidrule(lr){8-9}",
             (r" & & & slope & Slope & Contrast & Any-$k$ & bias & "
              r"cover.\ 95\% & ES \\"),
             r"\midrule"]
    lines += body
    lines += [r"\bottomrule", r"\end{tabular}"]
    (TAB / fname).write_text("\n".join(lines) + "\n")
    print("  ->", fname)


def main(include_historical=False, out_dir=None, mirror_jbes=False, mirror_revised=False):
    global TAB
    if out_dir is not None:
        TAB = Path(out_dir).expanduser().resolve()
    TAB.mkdir(parents=True, exist_ok=True)
    generated = [
        "tab_b1_att.tex", "tab_b1_gatt.tex", "tab_null.tex",
        "tab_sweep.tex", "tab_sweep_deg.tex", "tab_smalln.tex",
        "tab_smalln_surface.tex", "tab_surface.tex", "tab_bacon.tex",
        "tab_staggered.tex", "tab_staggered_gatt.tex",
        "tab_staggered_cells.tex", "tab_staggered_deg.tex",
        "tab_staggered_main.tex",
    ]
    tab_b1("ATT", "ATT", "tab_b1_att.tex", "tab:b1att",
           "Decomposed Monte-Carlo metrics for the overall ATT on the "
           "canonical-DiD scenarios.", ATT_METHODS)
    tab_b1("GATT", "g=4_t=4", "tab_b1_gatt.tex", "tab:b1gatt",
           "Decomposed Monte-Carlo metrics for $\\mathrm{GATT}(g{=}4,t{=}4)$ on "
           "the canonical-DiD scenarios, the cell every estimator reports.",
           GATT_METHODS)
    tab_null()
    tab_sweep()
    tab_sweep_deg()
    tab_smalln()
    tab_smalln_surface()
    tab_surface()
    tab_bacon()
    tab_staggered_main()
    tab_staggered_es()
    tab_staggered_gatt()
    tab_staggered_cells()
    tab_staggered_deg()
    if include_historical:
        _load_ete()
        tab_pretrend(1, "tab_pretrend.tex")
        tab_pretrend(3, "tab_pretrend_d3.tex")
        generated += ["tab_pretrend.tex", "tab_pretrend_d3.tex"]
    if mirror_jbes:
        jbes_tab = JBES / "sim_tables"
        jbes_tab.mkdir(parents=True, exist_ok=True)
        for fname in generated:
            shutil.copy2(TAB / fname, jbes_tab / fname)
            print("  -> mirrored", jbes_tab / fname)
    if mirror_revised:
        rev_tab = REVISED / "sim_tables"
        rev_tab.mkdir(parents=True, exist_ok=True)
        for fname in generated:
            shutil.copy2(TAB / fname, rev_tab / fname)
            print("  -> mirrored", rev_tab / fname)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=RES / "tables",
                        help="Output directory for generated .tex tables (default: results/tables)")
    parser.add_argument("--include-historical", action="store_true")
    parser.add_argument("--mirror-jbes", action="store_true",
                        help="Also copy generated tables into ../JBES_Submission/sim_tables/")
    parser.add_argument("--mirror-revised", action="store_true",
                        help="Also copy generated tables into ../Revised_Submission/sim_tables/")
    args = parser.parse_args()
    main(args.include_historical, out_dir=args.out_dir,
         mirror_jbes=args.mirror_jbes, mirror_revised=args.mirror_revised)
