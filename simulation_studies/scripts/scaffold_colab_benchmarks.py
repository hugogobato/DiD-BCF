#!/usr/bin/env python3
"""Generate the Colab benchmark notebooks (DoubleML, grf-DiD) for new scenarios.

``benchmarks/doubleml/colab_notebooks/`` and ``benchmarks/grf_did/`` hold one
self-contained notebook per scenario (named using the manuscript-aligned slugs
from :data:`did_bcf_revision.config.SCENARIO_SLUGS`). Comparing any two shows they
differ in the scenario name, filename slug, replication count, and scenario
``note`` string from ``config.py``. Rather than hand-editing a notebook per
scenario, this retargets a checked-in **reference notebook** for the matching DGP.

The reference notebook is never rewritten, so running this cannot damage the
source it copies from.

Why these two estimators live on Colab: DoubleML fits random-forest nuisances and
takes roughly an hour per scenario locally, and grf-DiD needs an R toolchain
the notebooks install themselves. The three fast R estimators
(Callaway--Sant'Anna, Gardner, synthdid) stay local via
``scripts/run_r_benchmarks.py --scripts did_dr_new did2s synthdid``.

Examples
--------
    python scripts/scaffold_colab_benchmarks.py --scenarios D_staggered D_contamination
    python scripts/scaffold_colab_benchmarks.py --workstream D      # every D scenario
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)

from did_bcf_revision import config as cfg

# One reference notebook per (folder, dgp).  These are checked in and are the
# source of truth for their folder's layout.
FAMILIES = {
    "benchmarks/doubleml/colab_notebooks": {
        "prefix": "doubleml_",
        "reference": {"canonical": "B1_baseline", "staggered": "D_staggered"},
    },
    "benchmarks/grf_did": {
        "prefix": "grf_did_",
        "reference": {"canonical": "B1_baseline", "staggered": "D_staggered"},
    },
}

# Workstream PT estimates the pre-trend placebo rather than the ATT, so its
# notebooks are a separate family with their own reference.  Every PT scenario is
# canonical, so one reference covers all ten.
PT_REFERENCE = {"canonical": "PT_hold"}


def _reps_line(src: str, reps: int) -> str:
    """Rewrite the ``REPS = <n>`` assignment, preserving the column alignment."""
    out = []
    for line in src.split("\n"):
        stripped = line.lstrip()
        if stripped.startswith("REPS") and "=" in line:
            head, _, tail = line.partition("=")
            comment = tail.split("#", 1)
            value = f" {reps}"
            if len(comment) == 2:
                # Keep the trailing comment roughly where it was.
                pad = max(1, len(comment[0]) - len(value))
                line = f"{head}={value}{' ' * pad}#{comment[1]}"
            else:
                line = f"{head}={value}"
        out.append(line)
    return "\n".join(out)


def retarget(nb: dict, ref_name: str, ref_note: str,
             scen: str, note: str, reps: int) -> dict:
    nb = copy.deepcopy(nb)
    ref_slug = cfg.slug_of(ref_name)
    scen_slug = cfg.slug_of(scen)
    for cell in nb["cells"]:
        src = "".join(cell["source"])
        if ref_note and ref_note in src:
            src = src.replace(ref_note, note)
        if ref_slug != ref_name:
            src = src.replace(ref_slug, scen_slug)
        src = src.replace(ref_name, scen)
        if cell["cell_type"] == "code" and "REPS" in src:
            src = _reps_line(src, reps)
        cell["source"] = src
    return nb


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scenarios", nargs="+", default=None,
                    help="scenario names (default: every scenario that has no "
                         "notebook yet, workstream PT included)")
    ap.add_argument("--workstream", default=None,
                    help="generate for a whole workstream, e.g. D")
    ap.add_argument("--families", nargs="+", default=list(FAMILIES),
                    choices=list(FAMILIES))
    ap.add_argument("--force", action="store_true",
                    help="overwrite notebooks that already exist")
    args = ap.parse_args()

    exps = {e.name: e for e in cfg.all_experiments()}
    if args.scenarios:
        unknown = set(args.scenarios) - set(exps)
        if unknown:
            ap.error(f"unknown scenario(s): {sorted(unknown)}")
        names = list(args.scenarios)
    elif args.workstream:
        names = [n for n, e in exps.items() if e.workstream == args.workstream]
    else:
        names = list(exps)

    written = skipped = 0
    for family in args.families:
        spec = FAMILIES[family]
        folder = os.path.join(ROOT, family)
        os.makedirs(folder, exist_ok=True)
        cache: dict = {}
        for name in names:
            e = exps[name]
            refs = PT_REFERENCE if e.workstream == "PT" else spec["reference"]
            ref_name = refs[e.dgp]
            if name == ref_name:
                continue
            out_path = os.path.join(folder, f"{spec['prefix']}{cfg.slug_of(name)}.ipynb")
            if os.path.exists(out_path) and not args.force:
                skipped += 1
                continue
            if ref_name not in cache:
                ref_path = os.path.join(folder, f"{spec['prefix']}{cfg.slug_of(ref_name)}.ipynb")
                if not os.path.exists(ref_path):
                    sys.exit(f"Missing reference notebook {ref_path}")
                with open(ref_path) as fh:
                    cache[ref_name] = json.load(fh)
            nb = retarget(cache[ref_name], ref_name, exps[ref_name].note,
                          name, e.note, e.reps)
            with open(out_path, "w") as fh:
                json.dump(nb, fh, indent=1)
            print(f"  -> {os.path.relpath(out_path, ROOT)}  (reps={e.reps})")
            written += 1

    print(f"written: {written}, skipped (already exist): {skipped}")
    if skipped and not args.force:
        print("pass --force to regenerate existing notebooks")


if __name__ == "__main__":
    main()
