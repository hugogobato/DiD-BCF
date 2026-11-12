"""Resume fit-level jobs while preserving at least 6 GiB MemAvailable."""
import csv
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

import psutil

CAMP = Path(__file__).resolve().parents[1]
SOURCE = CAMP / 'source'
ENV = {**os.environ, 'OPENBLAS_NUM_THREADS': '1', 'OMP_NUM_THREADS': '1',
       'MKL_NUM_THREADS': '1', 'RCPP_PARALLEL_NUM_THREADS': '1'}
GIB = 1024 ** 3
raw = CAMP / 'raw'
raw.mkdir(exist_ok=True)
work = CAMP / 'local_work' / f'run_{int(time.time())}'
work.mkdir(parents=True, exist_ok=True)
tasks = list(csv.DictReader(open(CAMP / sys.argv[1])))
active = []
batch = 0
completed = set()
minimum_available = psutil.virtual_memory().available / GIB
try:
    while True:
        for item in active[:]:
            if item['process'].poll() is not None:
                item['log'].close()
                completed.update(t['id'] for t in item['tasks'] if (raw / (t['id'] + '.csv')).exists())
                active.remove(item)
        # Kill only this campaign's newest worker before entering the reserve.
        # A terminated fit has no final CSV and will be retried with its own seed.
        avail = psutil.virtual_memory().available
        if avail < 7.25 * GIB and active:
            item = active.pop()
            os.killpg(item['process'].pid, signal.SIGTERM)
            item['process'].wait()
            item['log'].close()
            tasks = item['tasks'] + tasks
            print('MEMORY: reclaimed worker; available GiB', round(avail / GIB, 2), flush=True)
        assigned = {t['id'] for item in active for t in item['tasks']}
        tasks = [t for t in tasks if t['id'] not in completed and not (raw / (t['id'] + '.csv')).exists()]
        if not tasks and not active:
            break
        # Hold an additional 1.25 GiB cushion before launching a ~0.5 GiB R worker.
        if tasks and len(active) < 12 and avail > 8.25 * GIB and psutil.cpu_percent() < 90:
            chunk, tasks = tasks[:20], tasks[20:]
            folder = work / f'batch_{batch:05d}'
            folder.mkdir(exist_ok=True)
            batch += 1
            manifest = folder / 'tasks.csv'
            with manifest.open('w') as f:
                w = csv.DictWriter(f, fieldnames=list(chunk[0])); w.writeheader(); w.writerows(chunk)
            log = (folder / 'run.log').open('w')
            # The short generation step is sequential and uses the same bounded worker slot.
            command = [sys.executable, str(SOURCE / 'generate_panels.py'), str(manifest), str(folder)]
            result = subprocess.run(command, env=ENV, stdout=log, stderr=subprocess.STDOUT)
            if result.returncode:
                raise RuntimeError(f'Panel generation failed: {folder}')
            process = subprocess.Popen(['Rscript', str(SOURCE / 'fit_tasks.R'),
                str(SOURCE / 'DoubleML_pretrend.R'), str(manifest), str(folder), str(raw)],
                env=ENV, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
            active.append(dict(process=process, log=log, tasks=chunk))
        minimum_available = min(minimum_available, avail/GIB)
        status = dict(time=time.time(), completed=len(list(raw.glob('*.csv'))),
                      active_workers=len(active), pending=len(tasks), available_GiB=avail/GIB)
        status['minimum_available_GiB'] = minimum_available
        (CAMP / 'local_status.json').write_text(json.dumps(status, indent=2))
        time.sleep(0.5)
finally:
    for item in active:
        os.killpg(item['process'].pid, signal.SIGTERM)
