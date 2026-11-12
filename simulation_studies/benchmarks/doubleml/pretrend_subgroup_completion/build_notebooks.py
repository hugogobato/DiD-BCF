from pathlib import Path
import csv,json,base64,io,zipfile,hashlib
import nbformat as nbf
p=Path(__file__).resolve().parent
rows=list(csv.DictReader(open(p/'tasks.csv')))
# Disjoint assignment; every fifth replication stays local, including all four fits.
local=[r for r in rows if int(r['rep'])%5==0]
remote=[r for r in rows if int(r['rep'])%5!=0]
def write_csv(path,rs):
 with path.open('w') as f:
  w=csv.DictWriter(f,fieldnames=rows[0].keys());w.writeheader();w.writerows(rs)
write_csv(p/'local_tasks.csv',local)
nbdir=p/'notebooks';nbdir.mkdir(exist_ok=True)
setup=r'''
import os, subprocess, pathlib, base64, zipfile, io, sys, time, concurrent.futures
os.environ.update(OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1')
BASE = pathlib.Path('/content/doubleml_pretrend')
BASE.mkdir(exist_ok=True)
zipfile.ZipFile(io.BytesIO(base64.b64decode(PAYLOAD))).extractall(BASE)
if not __import__('shutil').which('Rscript'):
    subprocess.run(['sudo', 'apt-get', '-qq', 'update'], check=True)
    subprocess.run(['sudo', 'apt-get', '-qq', 'install', '-y', 'r-base'], check=True)
code = pathlib.Path('/etc/os-release').read_text()
codename = next((s.split('=')[1].strip('"') for s in code.splitlines() if s.startswith('VERSION_CODENAME=')), 'jammy')
r_install = r"""
options(repos=c(CRAN=sprintf('https://packagemanager.posit.co/cran/__linux__/%s/latest', Sys.getenv('PPM_CODENAME'))),
 HTTPUserAgent=sprintf('R/%s R (%s)',getRversion(),paste(getRversion(),R.version$platform,R.version$arch,R.version$os)))
pkgs <- c('did','DoubleML','mlr3','mlr3learners','ranger','lgr','progress','remotes')
need <- pkgs[!pkgs %in% rownames(installed.packages())]
if(length(need)) install.packages(need)
wanted <- c(did='2.5.1',DoubleML='1.0.2',mlr3='1.8.0',mlr3learners='0.16.0',ranger='0.18.0')
for(p in names(wanted)) {
 if(as.character(packageVersion(p)) != wanted[[p]])
   remotes::install_version(p,version=wanted[[p]],repos='https://cloud.r-project.org',upgrade='never',dependencies=FALSE)
 if(as.character(packageVersion(p)) != wanted[[p]]) stop(paste('Version mismatch:',p))
}
print(sessionInfo())
"""
with (BASE/'install.log').open('w') as log:
    result=subprocess.run(['Rscript','-e',r_install],env={**os.environ,'PPM_CODENAME':codename},stdout=log,stderr=subprocess.STDOUT)
print((BASE/'install.log').read_text()[-5000:],flush=True)
if result.returncode: raise RuntimeError('R package installation failed; see install.log')
subprocess.run([sys.executable,'-m','pip','install','-q','numpy','pandas'],check=True)
print('SETUP READY',flush=True)
'''
run=r'''
import pandas as pd, json
source=BASE/'source'; raw=BASE/'raw'; raw.mkdir(exist_ok=True)
tasks=pd.read_csv(BASE/'tasks.csv')
subprocess.run([sys.executable,str(source/'generate_panels.py'),str(BASE/'tasks.csv'),str(BASE/'panels')],check=True)
def worker(i):
    manifest=BASE/f'worker_{i}.csv'
    tasks.iloc[i::2].to_csv(manifest,index=False)
    with (BASE/f'worker_{i}.log').open('w') as log:
        return subprocess.run(['Rscript',str(source/'fit_tasks.R'),str(source/'DoubleML_pretrend.R'),str(manifest),str(BASE/'panels'),str(raw)],stdout=log,stderr=subprocess.STDOUT).returncode
with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
    futures=[pool.submit(worker,i) for i in range(2)]
    while not all(f.done() for f in futures):
        print('PROGRESS',len(list(raw.glob('*.csv'))),'/',len(tasks),'fit checkpoints',flush=True)
        time.sleep(30)
    codes=[f.result() for f in futures]
completed={f.stem for f in raw.glob('*.csv')}
missing=sorted(set(tasks.id)-completed)
(BASE/'status.json').write_text(json.dumps(dict(expected=len(tasks),completed=len(completed),missing=missing,codes=codes),indent=2))
print('FIT STATUS',len(completed),'/',len(tasks),'missing',len(missing),flush=True)
'''
finish=r'''
output_file=str(BASE.parent/(SHARD+'_results.zip'))
with zipfile.ZipFile(output_file,'w',zipfile.ZIP_DEFLATED) as z:
    for pat in ('raw/*.csv','raw/*.error.txt','*.log','status.json','tasks.csv'):
        for f in BASE.glob(pat): z.write(f,str(f.relative_to(BASE)))
try:
    from google.colab import files
    files.download(output_file)
    print('Downloaded:',output_file,flush=True)
except Exception as e:
    print('(Not on Colab / download skipped):',e,flush=True)
if missing: raise RuntimeError(f'{len(missing)} missing fits; partial results were downloaded for recovery')
'''
for i in range(30):
 shard=f'DoubleML_pretrend_subgroups_{i+1:02}'
 assigned=remote[i::30]
 buf=io.StringIO();w=csv.DictWriter(buf,fieldnames=rows[0].keys());w.writeheader();w.writerows(assigned)
 payload=io.BytesIO()
 with zipfile.ZipFile(payload,'w',zipfile.ZIP_DEFLATED) as z:
  for f in (p/'source').rglob('*'):
   if f.is_file() and '__pycache__' not in str(f):z.write(f,str(f.relative_to(p)))
  z.writestr('tasks.csv',buf.getvalue())
 nb=nbf.v4.new_notebook(cells=[nbf.v4.new_markdown_cell(f'# DoubleML subgroup pre-trends, shard {i+1}/30\n500 trees, 5 folds, 2 independent R workers; {len(assigned)} fits. Pinned source, deterministic task seeds, one ZIP download.'), nbf.v4.new_code_cell('SHARD='+repr(shard)+'\nPAYLOAD='+repr(base64.b64encode(payload.getvalue()).decode())+'\n'+setup), nbf.v4.new_code_cell(run),nbf.v4.new_code_cell(finish)])
 nbf.write(nb,nbdir/(shard+'.ipynb'))
write_csv(p/'remote_tasks.csv',remote)
hashes={str(f.relative_to(p)):hashlib.sha256(f.read_bytes()).hexdigest() for f in (p/'source').rglob('*') if f.is_file() and '__pycache__' not in str(f)}
(p/'source_hashes_current.json').write_text(json.dumps(hashes,indent=2))
print('Local',len(local),'Remote',len(remote),'Notebooks',30)
