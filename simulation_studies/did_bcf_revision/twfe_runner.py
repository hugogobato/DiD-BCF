"""Monte-Carlo driver for the **TWFE / OLS benchmark** (the foil in every
scenario, and the contaminated estimator in Workstream D).

Mirrors :mod:`did_bcf_revision.runner` but for plain two-way fixed-effects OLS.
It emits per-replication summaries in the *same* tidy schema as DiD-BCF
(``method='twfe'``) so :mod:`did_bcf_revision.metrics` aggregates DiD-BCF, the
posterior correction and TWFE side by side.

For each replication it reports

* the **event-study** path ``ATT(k)`` for ``k >= 0`` (relative-time dummies,
  never-treated as clean controls), and
* the overall static **ATT** (coefficient on the current-treatment indicator),

both with cluster-robust (by unit) standard errors.  Plain TWFE does not deliver
clean cohort-specific ``GATT(g,t)`` -- pooling cohorts is precisely the
Goodman-Bacon contamination -- so GATT is intentionally left to DiD-BCF and the
Callaway-Sant'Anna R benchmark.

This module is **pure numpy/pandas** (no stochtree), so the OLS notebooks and
``scripts/run_twfe.py`` run anywhere.
"""

from __future__ import annotations

import math
import os

import numpy as np
import pandas as pd

from .dgps import generate_canonical_did, generate_staggered_did, true_estimands
from .twfe import twfe_att_se, twfe_event_study_se
from . import config as cfg

RESULTS_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "results",
    "twfe_and_goodman_bacon",
)
_GENERATORS = {"canonical": generate_canonical_did, "staggered": generate_staggered_did}

# Two-sided normal critical values for the 90% / 95% intervals.
_Z90, _Z95 = 1.6448536269514722, 1.959963984540054


def _normal_summary(coef: float, se: float) -> dict:
    """Map an OLS (coef, se) to the DiD-BCF summary schema via a normal pivot."""
    if not np.isfinite(se) or se <= 0:
        z = np.inf if coef != 0 else 0.0
        p = 0.0 if coef != 0 else 0.5
        return {"post_mean": coef, "sd": se, "q025": coef, "q05": coef,
                "q95": coef, "q975": coef, "p_bayes": p}
    z = abs(coef / se)
    p_bayes = 0.5 * math.erfc(z / math.sqrt(2.0))   # one-tail prob (matches BCF)
    return {
        "post_mean": float(coef), "sd": float(se),
        "q025": float(coef - _Z95 * se), "q05": float(coef - _Z90 * se),
        "q95": float(coef + _Z90 * se), "q975": float(coef + _Z95 * se),
        "p_bayes": float(p_bayes),
    }


def _twfe_surface_record(df: pd.DataFrame, es: pd.DataFrame) -> dict | None:
    """One ``estimand_type='CATT'`` row: TWFE event-study coef broadcast to obs."""
    from .metrics import surface_summary

    kmap = {int(r["k"]): (float(r["coef"]), float(r["se"]))
            for _, r in es.iterrows() if int(r["k"]) >= 0}
    tp = df[df["D"] == 1]
    est, lo90, hi90, lo95, hi95, true = [], [], [], [], [], []
    for k_val, c_se in kmap.items():
        members = tp[tp["event_time"] == k_val]
        n = len(members)
        if n == 0:
            continue
        coef, se = c_se
        se = se if np.isfinite(se) and se > 0 else 0.0
        est += [coef] * n
        lo90 += [coef - _Z90 * se] * n; hi90 += [coef + _Z90 * se] * n
        lo95 += [coef - _Z95 * se] * n; hi95 += [coef + _Z95 * se] * n
        true += members["CATT"].astype(float).tolist()
    if not est:
        return None
    rec = {"estimand_type": "CATT", "estimand_id": "surface",
           "g": np.nan, "t": np.nan, "k": np.nan, "method": "twfe"}
    rec.update(surface_summary(true, est, lo90, hi90, lo95, hi95))
    return rec


def process_rep(dgp: str, dgp_params: dict, N: int, rep: int, setting: str) -> pd.DataFrame:
    """Run one replication of the TWFE benchmark; return tidy summary rows."""
    gen = _GENERATORS[dgp]
    df = gen(seed=int(rep), **{**dgp_params, "n_units": int(N)})

    records = []
    # Event-study ATT(k), k >= 0.
    es = twfe_event_study_se(df, k_min=0)
    for _, r in es.iterrows():
        k = int(r["k"])
        if k < 0:
            continue
        rec = {"estimand_type": "ES", "estimand_id": f"k={k}",
               "g": np.nan, "t": np.nan, "k": k, "method": "twfe"}
        rec.update(_normal_summary(float(r["coef"]), float(r["se"])))
        records.append(rec)

    # Overall static ATT.
    coef, se = twfe_att_se(df)
    rec = {"estimand_type": "ATT", "estimand_id": "ATT",
           "g": np.nan, "t": np.nan, "k": np.nan, "method": "twfe"}
    rec.update(_normal_summary(coef, se))
    records.append(rec)

    # CATT surface: TWFE has no individual effect, so -- as in the original
    # study's RMSE/MAE/MAPE comparison -- its event-study coefficient ATT(k) is
    # broadcast to every treated observation of event-time k and compared to the
    # true individual CATT (this is where heterogeneity-blind TWFE pays its
    # price).  Reported in the same surface table as DiD-BCF.
    surf = _twfe_surface_record(df, es)
    if surf is not None:
        records.append(surf)

    out = pd.DataFrame.from_records(records)
    truth = true_estimands(df)[["estimand_type", "estimand_id", "true"]]
    out = out.merge(truth, on=["estimand_type", "estimand_id"], how="left")
    out.insert(0, "dgp", dgp)
    out.insert(1, "setting", setting)
    out.insert(2, "linearity_degree", int(dgp_params.get("linearity_degree", 1)))
    out.insert(3, "N", int(N))
    out.insert(4, "rep", int(rep))
    return out


def run_twfe_experiment(exp: "cfg.Experiment", linearity_degree: int | None = None,
                        jobs: int = 1, out_dir: str | None = None,
                        save: bool = True) -> pd.DataFrame:
    """Run the TWFE benchmark over every (N, rep) of ``exp``.

    When ``linearity_degree`` is given it overrides the scenario default and is
    appended to the output filename (``twfe_summary_<slug>_d<d>.csv``).
    """
    out_dir = out_dir or RESULTS_DIR
    params = dict(exp.dgp_params)
    suffix = ""
    if linearity_degree is not None:
        params["linearity_degree"] = int(linearity_degree)
        suffix = f"_d{int(linearity_degree)}"

    tasks = [(N, rep) for N in exp.n_values for rep in range(exp.reps)]
    slug = cfg.slug_of(exp.name)
    print(f"[twfe:{slug}{suffix}] {exp.dgp} DGP | N={exp.n_values} "
          f"| reps={exp.reps} | {len(tasks)} fits | jobs={jobs}")

    def _one(N, rep):
        return process_rep(exp.dgp, params, N, rep, exp.name)

    if jobs and jobs > 1:
        from joblib import Parallel, delayed
        rows = Parallel(n_jobs=jobs, backend="loky", verbose=5)(
            delayed(_one)(N, rep) for N, rep in tasks)
    else:
        try:
            from tqdm import tqdm
            iterator = tqdm(tasks, desc=f"twfe:{slug}{suffix}", unit="fit")
        except Exception:
            iterator = tasks
        rows = [_one(N, rep) for N, rep in iterator]

    result = pd.concat(rows, ignore_index=True)
    if save:
        os.makedirs(out_dir, exist_ok=True)
        path = os.path.join(out_dir, f"twfe_summary_{slug}{suffix}.csv")
        result.to_csv(path, index=False)
        print(f"[twfe:{slug}{suffix}] wrote {len(result)} rows -> {path}")
    return result


def run_twfe_named(name: str, linearity_degree: int | None = None,
                   reps: int | None = None, **kwargs) -> pd.DataFrame:
    """Convenience for the OLS notebooks: run the TWFE benchmark by scenario name.

    ``run_twfe_named("D_staggered", linearity_degree=1, reps=100)``.
    """
    exp = cfg.get_experiment(name)
    if reps is not None:
        exp.reps = int(reps)
    return run_twfe_experiment(exp, linearity_degree=linearity_degree, **kwargs)
