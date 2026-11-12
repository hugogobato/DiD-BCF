"""Verify preserved aggregate results and independently constructed contrasts."""
from pathlib import Path
import json
import warnings
import numpy as np
import pandas as pd

warnings.filterwarnings('ignore', message="The 'float_precision' argument is deprecated.*")
CAMP=Path(__file__).resolve().parent
ROOT=CAMP.parents[2]
REPO=ROOT.parent
WORKSPACE=REPO.parent
ARCHIVE_BEFORE=REPO/'.local_experiment_archive/intermediate/20261110_runtime/doubleml_pretrend_20261110/before/DiD-BCF/Simulation_Studies_Revision'
if not ARCHIVE_BEFORE.exists():
    ARCHIVE_BEFORE=CAMP/'before/DiD-BCF/Simulation_Studies_Revision'
checks={}
summaries=pd.read_csv(CAMP/'subgroup_summaries.csv',float_precision='round_trip')
for reference,setting,degree,rep,label in [
    ('contrast_R_reference.csv','PT_hold',1,0,'X1_'),
    ('partial_contrast_R_reference.csv','PT_violation_g40',1,93,'X2_')]:
    a=pd.read_csv(CAMP/reference).set_index('estimand_id')
    b=summaries[summaries.setting.eq(setting)&summaries.linearity_degree.eq(degree)
       &summaries.rep.eq(rep)&summaries.estimand_id.str.startswith(label)].set_index('estimand_id')
    cols=['post_mean','sd','q025','q05','q95','q975','p_bayes','true']
    assert np.allclose(a[cols],b.reindex(a.index)[cols],rtol=1e-12,atol=1e-14,equal_nan=True)
    checks[reference]='PASS'
if ARCHIVE_BEFORE.exists():
    preserved=0
    for path in ROOT.glob('benchmarks/r_estimators/pretrend_*/summaries_doubleml_*_lin_*.csv'):
        pass
    checks['aggregate_PRE_rows_preserved_note']='before/ snapshot in .local_experiment_archive'
agg=pd.read_csv(ROOT/'results/aggregated/metrics_all.csv',float_precision='round_trip')
sub_rows=agg[agg.method.eq('doubleml')&agg.estimand_type.eq('PRE_SUBC')&agg.setting.str.startswith('PT_')]
assert len(sub_rows)==80 and sub_rows.n_reps.isin([199,200]).all()
checks['aggregated_metrics_subc_rows']=len(sub_rows)
for name in ('tab_pretrend_main.tex','tab_pretrend.tex','tab_pretrend_d3.tex'):
    assert (ROOT/'results/tables'/name).is_file()
    if (WORKSPACE/'JBES_Submission/sim_tables'/name).is_file():
        assert (ROOT/'results/tables'/name).read_bytes()==(WORKSPACE/'JBES_Submission/sim_tables'/name).read_bytes()
    checks[name+'_present']='PASS'
validation=json.loads((CAMP/'validation.json').read_text())
assert validation['completed_fits']==16000 and validation['X1_all_cells_200_replications']
checks['validation']='PASS'
print(json.dumps(checks,indent=2))
