"""Validate fit checkpoints, form subgroup contrasts, and publish complete results."""
from pathlib import Path
import argparse
import hashlib
import importlib.util
import json
import shutil
import sys
import zipfile
import warnings

import numpy as np
import pandas as pd
from scipy.special import ndtr

warnings.filterwarnings('ignore', message="The 'float_precision' argument is deprecated.*")

CAMP = Path(__file__).resolve().parent
ROOT = CAMP.parents[2]
RESULTS = ROOT / 'results'
REPO = ROOT.parent
WORKSPACE = REPO.parent
RAW = CAMP / 'raw'
if not RAW.exists():
    RAW = REPO / '.local_experiment_archive/intermediate/20261110_runtime/doubleml_pretrend_20261110/raw'
KEY = ['dgp', 'setting', 'linearity_degree', 'N', 'rep', 'estimand_type', 'estimand_id', 'method']


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def backup(path):
    relative = path.relative_to(WORKSPACE)
    dest = CAMP / 'before' / relative
    if path.exists() and not dest.exists():
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, dest)


def write(frame, path):
    backup(path)
    tmp = path.with_suffix(path.suffix + '.tmp')
    frame.to_csv(tmp, index=False, float_format='%.17g', na_rep='NaN')
    tmp.replace(path)


def import_downloads():
    archive_dir = CAMP / 'returned_zips'
    archive_dir.mkdir(exist_ok=True)
    for archive in Path('/home/hugo/Downloads').glob('DoubleML_pretrend_subgroups_*_results*.zip'):
        stored = archive_dir / archive.name
        if not stored.exists():
            shutil.copy2(archive, stored)
        with zipfile.ZipFile(stored) as z:
            for name in z.namelist():
                if not name.startswith('raw/') or not name.endswith('.csv'):
                    continue
                dest = RAW / Path(name).name
                content = z.read(name)
                if dest.exists():
                    if dest.read_bytes() != content:
                        raise ValueError(f'Conflicting checkpoint: {dest.name}')
                else:
                    dest.write_bytes(content)


def collect(require_complete=False):
    RAW.mkdir(exist_ok=True)
    import_downloads()
    tasks = pd.read_csv(CAMP / 'tasks.csv').set_index('id')
    paths = sorted(RAW.glob('*.csv'))
    frames = []
    for path in paths:
        if path.stem not in tasks.index:
            raise ValueError(f'Unexpected checkpoint: {path}')
        task = tasks.loc[path.stem]
        fit = pd.read_csv(path, float_precision='round_trip')
        assert len(fit) in (2, 3) and set(fit.k) <= {-4, -3, -2}, path
        for col, value in [('id', path.stem), ('setting', task.setting), ('degree', task.degree),
                           ('rep', task.rep), ('arm', task.arm), ('seed', task.seed), ('N', 200)]:
            assert fit[col].eq(value).all(), (path, col)
        for package, version in [('did', '2.5.1'), ('DoubleML', '1.0.2'), ('ranger', '0.18.0')]:
            assert fit[package + '_version'].eq(version).all(), (path, package)
        V = fit[[f'v{int(k)+5}' for k in fit.k]].to_numpy()
        assert np.isfinite(fit[['estimate', 'se', 'truth']]).all().all(), path
        assert (fit.se > 0).all() and np.allclose(V, V.T, atol=1e-10), path
        assert np.linalg.eigvalsh(V).min() >= -1e-10, path
        frames.append(fit)
    missing = tasks.loc[~tasks.index.isin([p.stem for p in paths])].reset_index()
    missing.to_csv(CAMP / 'missing_tasks.csv', index=False)
    status = dict(expected_fits=len(tasks), completed_fits=len(paths), missing_fits=len(missing))
    (CAMP / 'collection_status.json').write_text(json.dumps(status, indent=2))
    print(status, flush=True)
    if require_complete and len(missing):
        raise RuntimeError('Publication requires every planned fit; missing_tasks.csv written')
    if not frames:
        return None
    raw = pd.concat(frames, ignore_index=True)
    rows = []
    for (setting, degree, rep), group in raw.groupby(['setting', 'degree', 'rep']):
        for label in ('X1', 'X2'):
            hi = group[group.arm.eq(label + 'hi')].sort_values('k')
            lo = group[group.arm.eq(label + 'lo')].sort_values('k')
            ks = sorted(set(hi.k).intersection(lo.k))
            if len(ks) < 2:
                continue
            hi = hi.set_index('k').loc[ks].reset_index()
            lo = lo.set_index('k').loc[ks].reset_index()
            assert np.allclose(hi.truth, lo.truth, atol=1e-12)
            est = hi.estimate.to_numpy() - lo.estimate.to_numpy()
            se = np.sqrt(hi.se.to_numpy()**2 + lo.se.to_numpy()**2)
            vcols = [f'v{k+5}' for k in ks]
            V = hi[vcols].to_numpy() + lo[vcols].to_numpy()
            k = hi.k.to_numpy(); w = k + 1
            slope = w @ est / (w @ w)
            slope_se = np.sqrt(max(w @ V @ w, 0)) / (w @ w)
            truth = hi.truth.iloc[0]
            tails = ndtr(-np.abs(est / se))
            base = dict(dgp='canonical', setting=setting, linearity_degree=degree, N=200,
                        rep=rep, estimand_type='PRE_SUBC', method='doubleml')
            for eid, kk, mean, sd, target in [
                *((f'{label}_k={kk}', kk, e, s, truth*(kk+1)) for kk,e,s in zip(k,est,se)),
                (label+'_slope', np.nan, slope, slope_se, truth)]:
                rows.append({**base, 'estimand_id':eid, 'k':kk, 'post_mean':mean, 'sd':sd,
                    'q025':mean-1.959964*sd,'q05':mean-1.644854*sd,
                    'q95':mean+1.644854*sd,'q975':mean+1.959964*sd,
                    'p_bayes':ndtr(-abs(mean/sd)), 'true':target})
            for eid,p in [(label+'_any', tails.min()), (label+'_any_bonf', min(1,len(ks)*tails.min()))]:
                rows.append({**base, 'estimand_id':eid, 'p_bayes':p, 'true':truth})
    summaries = pd.DataFrame(rows)
    assert not summaries.duplicated(KEY).any()
    # Cross-check the DGP target against the existing CS experiment, independently
    # of the source copied into this campaign and its own truth_of function.
    from did_bcf_revision.config import slug_of
    for (setting, degree), part in summaries.groupby(['setting','linearity_degree']):
        previous = pd.read_csv(ROOT / 'benchmarks' / 'r_estimators' / slug_of(setting) / f'summaries_did_dr_{setting}_lin_{degree}.csv')
        check = part.merge(previous[KEY + ['true']], on=KEY[:-1], suffixes=('_new','_old'))
        assert len(check) > 0
        assert np.allclose(check.true_new, check.true_old, atol=1e-12)
    summaries.to_csv(CAMP/'subgroup_summaries.csv', index=False, float_format='%.17g')
    metrics = load_module('pretrend_metrics',ROOT/'did_bcf_revision/metrics.py').compute_metrics(summaries)
    metrics.to_csv(CAMP/'subgroup_metrics.csv',index=False,float_format='%.17g')
    return summaries, metrics


def publish(summaries, metrics):
    assert len(summaries) == 47999 and len(metrics) == 240
    sparse = (metrics.setting.eq('PT_violation_g40') & metrics.linearity_degree.eq(1)
              & metrics.estimand_id.eq('X2_k=-4'))
    assert sparse.sum() == 1 and metrics.loc[sparse, 'n_reps'].eq(199).all()
    assert metrics.loc[~sparse, 'n_reps'].eq(200).all()
    for (setting,degree), part in summaries.groupby(['setting','linearity_degree']):
        path=ROOT/f'benchmarks/r_estimators/{slug_of(setting)}/summaries_doubleml_{setting}_lin_{degree}.csv'
        old=pd.read_csv(path,float_precision='round_trip')
        new=pd.concat([old[old.estimand_type.ne('PRE_SUBC')],part],ignore_index=True).reindex(columns=old.columns)
        assert not new.duplicated(KEY).any()
        write(new,path)
    path=RESULTS/'aggregated/metrics_all.csv'
    old=pd.read_csv(path,float_precision='round_trip')
    keep=~(old.method.eq('doubleml') & old.estimand_type.eq('PRE_SUBC') & old.setting.str.startswith('PT_'))
    new=pd.concat([old[keep],metrics],ignore_index=True)
    write(new,path)
    overlay=RESULTS/'aggregated/pretrend_summary.csv'
    table=pd.read_csv(overlay,float_precision='round_trip')
    for index,row in table[table.method.eq('doubleml')].iterrows():
        group=summaries[summaries.setting.eq(row.setting) & summaries.linearity_degree.eq(row.linearity_degree)
            & summaries.estimand_id.eq('X1_slope')]
        assert len(group)==200
        count=int(group.p_bayes.lt(.025).sum())
        table.loc[index,['subgroup_detect','subgroup_count','subgroup_n']]=[count/200,count,200]
    write(table,overlay)
    path=RESULTS/'aggregated/provenance.json';backup(path)
    provenance=json.loads(path.read_text())
    provenance['doubleml_pretrend_subgroups_20261110']={
        'fits':16000,'replications_per_cell':200,'degrees':[1,3],
        'source_manifest_sha256':sha(CAMP/'source_hashes.json'),
        'optimized_source_manifest_sha256':sha(CAMP/'source_hashes_preperiod_optimization.json'),
        'available_lead_worker_sha256':sha(CAMP/'source/fit_tasks.R'),
        'summaries_sha256':sha(CAMP/'subgroup_summaries.csv'),
        'aggregate_PRE_results_preserved':True}
    for name in ('metrics_all.csv','pretrend_summary.csv'):
        if (path.parent/name).exists():provenance['outputs'][name]=sha(path.parent/name)
    path.write_text(json.dumps(provenance,indent=2)+'\n')
    profile_counts = {}
    for path in RAW.glob('*.csv'):
        fit=pd.read_csv(path,nrows=1)
        profile=str(fit.fit_profile.iloc[0]) if 'fit_profile' in fit else 'full_panel_original'
        profile_counts[profile]=profile_counts.get(profile,0)+1
    status=dict(status='PASS',expected_fits=16000,completed_fits=16000,
                subgroup_rows=len(summaries),metric_rows=len(metrics))
    status['fit_profiles']=profile_counts
    status['unavailable_lead'] = dict(task_id='PT_violation_g40_d1_r093_X2hi', k=-4,
        reason='DoubleML returned an undefined coefficient; two remaining valid leads used under the original benchmark rule')
    status['X1_all_cells_200_replications'] = True
    (CAMP/'validation.json').write_text(json.dumps(status,indent=2)+'\n')


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--publish',action='store_true');args=parser.parse_args()
    result=collect(require_complete=args.publish)
    if args.publish:publish(*result)
