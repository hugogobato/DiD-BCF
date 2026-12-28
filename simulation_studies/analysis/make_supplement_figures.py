#!/usr/bin/env python3
"""Regenerate the supplement simulation figures from the archived runs.

By default writes the 9 supplement figures to ``simulation_studies/results/figures/``.
Pass ``--mirror-jbes`` only when intentionally updating ``../JBES_Submission/sim_figures/``.
Pass ``--include-historical`` to also emit archived historical plots (``fig_ramp.pdf``,
and the early ``fig_pretrend*.pdf`` before the Oct 26 consolidated overlay).
"""
from __future__ import annotations

import os
import shutil
import sys

os.environ.setdefault("MPLCONFIGDIR", "/tmp/didbcf-paper-mpl")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
ROOT = os.path.dirname(HERE)
RES = os.path.join(ROOT, "results")
AGG = os.path.join(RES, "aggregated")
FIG = os.path.join(RES, "figures")
JBES = os.path.join(ROOT, "..", "..", "JBES_Submission")
SIMFIG = os.path.join(JBES, "sim_figures")
IMAGES = os.path.join(JBES, "images")
REVISED = os.path.join(ROOT, "..", "..", "Revised_Submission")
REV_SIMFIG = os.path.join(REVISED, "sim_figures")
REV_IMAGES = os.path.join(REVISED, "images")

import make_analysis as ma  # noqa: E402
import make_smalln_analysis as ms  # noqa: E402
from style import (  # noqa: E402
    COLOR,
    MARKER,
    PLAINLABEL,
    load_metrics_with_bayesian,
    load_surface_with_bayesian,
    load_sqrtn_with_bayesian,
)

PUB_MET = load_metrics_with_bayesian(AGG, ROOT)
PUB_SURF = load_surface_with_bayesian(AGG, ROOT)
PUB_SQN = load_sqrtn_with_bayesian(AGG, ROOT)

ETE_RES = os.path.join(
    ROOT, "..", "Old_Simulation_Studies",
    "Posterior_Correction_and_Reference_Fold", "theory_calibration", "results"
)
CORR_MET = COMP_MET = CORR_REP = COMP_REP = None


def _read_ete(directory, name):
    return pd.read_csv(os.path.join(ETE_RES, directory, name),
                       keep_default_na=False, na_values=[])


def _load_ete():
    global CORR_MET, COMP_MET, CORR_REP, COMP_REP
    if CORR_MET is not None:
        return
    CORR_MET = _read_ete("aggregated_correction", "metrics_mean_median.csv")
    COMP_MET = _read_ete("aggregated_completion", "metrics_mean_median.csv")
    CORR_REP = pd.read_csv(os.path.join(ETE_RES, "aggregated_correction",
                                        "combined_per_replication.csv"),
                           engine="python", keep_default_na=False, na_values=[],
                           on_bad_lines="skip")
    COMP_REP = pd.read_csv(os.path.join(ETE_RES, "aggregated_completion",
                                        "combined_per_replication.csv"),
                           engine="python", keep_default_na=False, na_values=[],
                           on_bad_lines="skip")

REF_EST = "reference_fold_convolution_rf"
REF_METHOD = "reference_fold_convolution"

SETTING_DESIGNS = {
    "B1_baseline": ["baseline"],
    "B1_serial_corr": ["serial"],
    "B1_null": ["null"],
    "B1_strong_confounder": ["strong_confounder"],
    "B1_selection_obs": ["selection_obs"],
    "B2_sweep": ["baseline", "baseline_sweep", "baseline_sweep_d3"],
    "B2_sweep_serial": ["serial", "serial_sweep", "serial_sweep_d3"],
    "D_staggered": ["staggered"],
    "D_contamination": [],
}


def _ref_frame():
    """Reference-fold metrics rows in the published-table schema."""
    use = [c for c in
           ("design", "degree", "N", "task_estimator", "method",
            "point_summary", "estimand_type", "estimand_id", "n_reps",
            "mean_true", "bias", "abs_bias", "rmse", "mae", "cover90",
            "cover95", "len90", "len95", "avg_post_sd", "raw_sd_est")
           if c in CORR_MET.columns and c in COMP_MET.columns]
    ref = pd.concat([CORR_MET[use], COMP_MET[use]], ignore_index=True)
    ref = ref[(ref["task_estimator"] == REF_EST)
              & (ref["method"] == REF_METHOD)
              & (ref["point_summary"] == "mean")].copy()
    rows = []
    for setting, designs in SETTING_DESIGNS.items():
        if not designs:
            continue
        sub = ref[ref["design"].isin(designs)]
        for _, r in sub.iterrows():
            rows.append({
                "setting": setting,
                "linearity_degree": int(r["degree"]),
                "N": int(r["N"]),
                "estimand_type": r["estimand_type"],
                "estimand_id": r["estimand_id"],
                "method": "corrected",
                "n_reps": r["n_reps"],
                "mean_true": r["mean_true"],
                "bias": r["bias"],
                "abs_bias": r["abs_bias"],
                "rmse": r["rmse"],
                "cover90": r["cover90"],
                "cover95": r["cover95"],
                "len95": r["len95"],
                "avg_post_sd": r["avg_post_sd"],
                "emp_sd": r["raw_sd_est"],
                "sd_ratio": (r["avg_post_sd"] / r["raw_sd_est"]
                             if r["raw_sd_est"] else np.nan),
            })
    return pd.DataFrame.from_records(rows)


def _combined_met():
    pub = PUB_MET.copy()
    pub = pub[~pub["method"].isin(["corrected", "plain_historical"])].copy()
    pub["sd_err"] = np.sqrt(np.clip(pub["rmse"] ** 2 - pub["bias"] ** 2,
                                    0, None))
    return pub


def _combined_sqn():
    sqn = PUB_SQN.copy()
    sqn = sqn[~sqn["method"].isin(["corrected", "plain_historical"])].copy()
    return sqn


def _combined_surf():
    surf = PUB_SURF.copy()
    surf = surf[~surf["method"].isin(["corrected", "plain_historical"])].copy()
    return surf


def _register_styles():
    for labels in (ma.LABEL, ma.PLAINLABEL, ma.TEXLABEL):
        labels["plain"] = "DiD-BCF"
    ma.METHOD_ORDER = ["plain", "twfe", "did_dr", "did2s", "doubleml",
                       "synthdid", "wang", "bdid", "longbet"]


PT_ORDER = ["PT_hold", "PT_conditional", "PT_violation_g05", "PT_violation_g10",
            "PT_violation_g20", "PT_violation_g40", "PT_violation_a20"]
PT_SHOW = ["PT_hold", "PT_conditional", "PT_violation_g10", "PT_violation_g40"]
DIAG, TWFE_ES = "pretrend", "twfe_es"
NOMINAL = 0.05


def _pt_detect(design, degree, method, etype="PRE", eid="slope"):
    sub = COMP_REP[(COMP_REP["design"] == design)
                   & (COMP_REP["degree"] == int(degree))
                   & (COMP_REP["method"] == method)
                   & (COMP_REP["estimand_type"] == etype)
                   & (COMP_REP["estimand_id"] == eid)]
    p = pd.to_numeric(sub["p_bayes_tail_min"], errors="coerce")
    p = p[p.notna()]
    return float((p < 0.025).mean()) if len(p) else float("nan")


def _pt_metric(design, degree, method):
    sub = COMP_MET[(COMP_MET["design"] == design)
                   & (COMP_MET["degree"] == int(degree))
                   & (COMP_MET["method"] == method)
                   & (COMP_MET["point_summary"] == "mean")
                   & (COMP_MET["estimand_type"] == "PRE")
                   & (COMP_MET["estimand_id"] == "slope")]
    return sub.iloc[0].to_dict()


def _pt_twfe(design, degree):
    sub = PUB_MET[(PUB_MET["setting"] == design) & (PUB_MET["method"] == TWFE_ES)
                  & (PUB_MET["linearity_degree"] == int(degree))
                  & (PUB_MET["estimand_type"] == "PRE")
                  & (PUB_MET["estimand_id"] == "slope")]
    return float(sub.iloc[0]["reject05"])


def _pt_kprofile(design, degree, method):
    sub = COMP_MET[(COMP_MET["design"] == design)
                   & (COMP_MET["degree"] == int(degree))
                   & (COMP_MET["method"] == method)
                   & (COMP_MET["point_summary"] == "mean")
                   & (COMP_MET["estimand_type"] == "PRE")
                   & (COMP_MET["estimand_id"].str.startswith("k="))].copy()
    sub["kk"] = sub["estimand_id"].str.slice(2).astype(int)
    return sub.sort_values("kk")


def fig_pretrend(degree, path):
    """Detection curves and Delta(k) profiles for raw vs fold diagnostics."""
    fig, axes = plt.subplots(1, 2, figsize=(11.6, 3.5))
    ax = axes[0]
    hold = {"true_slope": 0.0,
            "raw": _pt_detect("PT_hold", degree, "pretrend"),
            "ref": _pt_detect("PT_hold", degree, "reference_fold_pretrend"),
            "twfe": _pt_twfe("PT_hold", degree)}
    for fam, ls in (("group", "-"), ("alpha", "-.")):
        designs = ([f"PT_violation_g{v:02d}" for v in (5, 10, 20, 40)]
                   if fam == "group" else ["PT_violation_a20"])
        xs = [0.0] + [{"PT_violation_g05": 0.05, "PT_violation_g10": 0.10,
                        "PT_violation_g20": 0.20, "PT_violation_g40": 0.40,
                        "PT_violation_a20": 0.207}[d] for d in designs]
        raw = [hold["raw"]] + [_pt_detect(d, degree, "pretrend") for d in designs]
        ref = [hold["ref"]] + [_pt_detect(d, degree, "reference_fold_pretrend")
                               for d in designs]
        tw = [hold["twfe"]] + [_pt_twfe(d, degree) for d in designs]
        for ys, meth, tag in ((raw, "pretrend", "raw diagnostic"),
                              (ref, "reference_fold_pretrend",
                               "ref. fold diagnostic"),
                              (tw, "twfe_es", "TWFE placebo")):
            ax.plot(xs, ys, color=COLOR[meth], linestyle=ls, lw=1.5, ms=4.5,
                    marker=MARKER[meth],
                    label=tag + ("" if fam == "group" else ", via $\\alpha_i$"))
    ax.axhline(NOMINAL, color="#9a9a95", lw=0.8, ls=":", zorder=1)
    ax.annotate("nominal 5%", (0.0, NOMINAL), fontsize=7,
                va="bottom", ha="left", color="#52514e")
    ax.set_xlabel("true differential pre-trend slope")
    ax.set_ylabel("detection rate")
    ax.set_ylim(-0.03, 1.03)
    ax.set_title("(a) Size at 0, power beyond", fontsize=9.5, loc="left")
    ax.legend(fontsize=7)

    ax = axes[1]
    ax.axhline(0, color="#9a9a95", lw=0.8, zorder=1)
    cmap = plt.get_cmap("viridis")
    for i, design in enumerate([d for d in PT_SHOW]):
        c = cmap(i / max(len(PT_SHOW) - 1, 1) * 0.85)
        for meth, ls, tag in (("pretrend", "-", "raw"),
                              ("reference_fold_pretrend", "--", "ref. fold")):
            g = _pt_kprofile(design, degree, meth)
            if g.empty:
                continue
            ax.plot(g["kk"], g["mean_true"], color=c, lw=2.6, alpha=0.28,
                    zorder=2)
            ax.errorbar(g["kk"], g["mean_true"] + g["bias"],
                        yerr=g["empirical_sd_error"], color=c, marker="o",
                        ms=4, lw=1.4, capsize=2.5, linestyle=ls,
                        label=f"{design.replace('PT_', '')} ({tag})", zorder=3)
    ax.set_xlabel("event time $k$ (reference $k=-1$)")
    ax.set_ylabel(r"$\Delta(k)$")
    ax.set_title(r"(b) Estimated vs true $\Delta(k)$", fontsize=9.5, loc="left")
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    print("  ->", os.path.relpath(path, ROOT))


REGENERATED = ["fig_sweep.pdf", "fig_sqrtn.pdf", "fig_calibration.pdf",
               "fig_surface.pdf", "fig_surface_sweep.pdf",
               "fig_event_study.pdf",
               "fig_es_methods.pdf", "fig_es_bias.pdf", "fig_smalln.pdf"]


def main(include_historical=False, out_dir=None, mirror_jbes=False, mirror_revised=False):
    out_dir = out_dir or FIG
    os.makedirs(out_dir, exist_ok=True)
    ma.FIG = out_dir
    _register_styles()
    met = _combined_met()
    ma.met = met
    ma.surf = _combined_surf()
    ma.sqn = _combined_sqn()
    ma.fig_sweep()
    ma.fig_sqrtn()
    ma.fig_calibration()
    ma.fig_surface()
    ma.fig_surface_sweep()
    ma.fig_event_study()
    ma.fig_es_methods()
    ma.fig_es_bias()
    ms.make_figure(met, _combined_surf(), os.path.join(out_dir, "fig_smalln.pdf"))
    names = list(REGENERATED)
    if include_historical:
        _load_ete()
        ma.fig_ramp()
        fig_pretrend(1, os.path.join(out_dir, "fig_pretrend.pdf"))
        fig_pretrend(3, os.path.join(out_dir, "fig_pretrend_d3.pdf"))
        names += ["fig_ramp.pdf", "fig_pretrend.pdf", "fig_pretrend_d3.pdf"]
    if mirror_jbes:
        os.makedirs(SIMFIG, exist_ok=True)
        os.makedirs(IMAGES, exist_ok=True)
        for name in names:
            shutil.copy(os.path.join(out_dir, name), os.path.join(SIMFIG, name))
            print("  -> mirrored sim_figures/" + name)
        shutil.copy(os.path.join(out_dir, "fig_smalln.pdf"),
                    os.path.join(IMAGES, "fig_smalln.pdf"))
        print("  -> mirrored images/fig_smalln.pdf")
    if mirror_revised:
        os.makedirs(REV_SIMFIG, exist_ok=True)
        os.makedirs(REV_IMAGES, exist_ok=True)
        for name in names:
            shutil.copy(os.path.join(out_dir, name), os.path.join(REV_SIMFIG, name))
            print("  -> mirrored Revised_Submission/sim_figures/" + name)
        for img_name in ("fig_smalln.pdf", "fig_es_bias.pdf", "fig_sqrtn.pdf"):
            if os.path.exists(os.path.join(out_dir, img_name)):
                shutil.copy(os.path.join(out_dir, img_name),
                            os.path.join(REV_IMAGES, img_name))
                print("  -> mirrored Revised_Submission/images/" + img_name)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", default=FIG,
                        help="Output directory (default: results/figures)")
    parser.add_argument("--include-historical", action="store_true")
    parser.add_argument("--mirror-jbes", action="store_true",
                        help="Also copy generated PDFs to ../JBES_Submission/")
    parser.add_argument("--mirror-revised", action="store_true",
                        help="Also copy generated PDFs to ../Revised_Submission/")
    args = parser.parse_args()
    main(args.include_historical, out_dir=args.out_dir,
         mirror_jbes=args.mirror_jbes, mirror_revised=args.mirror_revised)
