# Proper-Prior & Pre-Trend Diagnostic Development Archive (`Revision_Proper_Prior_and_Pretrend/`)

Development artifacts created while transitioning from improper variance priors and early diagnostic experiments to the final sealed campaigns:

- `identification/`, [`identification_note.tex`](identification_note.tex): Algebraic proof and experimental notes showing how the structured `a(g,x) + b(t,x)` baseline eliminates the flat likelihood ridge present in `Original/`.
- [`METRICS_NAN_FIX.md`](METRICS_NAN_FIX.md): Documentation of coverage/MAPE NaN handling fixes under sharp-null and zero-effect targets.
- [`proper_prior_rerun/`](proper_prior_rerun/README.md) & `reruns/`: Early unpatched `IG(2,1)` campaign runner drafts, pilot convergence reports (`reruns/proper_ig_v1/convergence_pilot_20260916/PILOT_REPORT.md`), and returned preliminary logs before the native C++ engine patch (`recovery_repaired_20261008`).
- [`pretrend/`](pretrend/README.md), [`RUN_PLAN_pretrend_and_ramp.md`](RUN_PLAN_pretrend_and_ramp.md), and `superseded_scripts/`: Initial 50-replication pre-trend notebooks (`Pretrend_PT_*.ipynb`, including retired `alpha_trend` / `d=2` cells) superseded when `PRE_SUBC` subgroup contrasts and full TWFE reference-period covariance were implemented for the final 200-replication non-main campaign.
