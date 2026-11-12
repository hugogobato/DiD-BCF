# Resume checkpointed pre-trend fits after removing unused later outcomes.
import psutil, os, base64, pathlib, time, shutil
old=[]
for proc in psutil.process_iter(['pid','cmdline']):
    if proc.info['pid'] != os.getpid() and any('/source/fit_tasks.R' in arg for arg in (proc.info['cmdline'] or [])):
        try: proc.terminate(); old.append(proc)
        except psutil.NoSuchProcess: pass
psutil.wait_procs(old, timeout=5)
for proc in old:
    if proc.is_running(): proc.kill()
BASE=pathlib.Path('/content/doubleml_pretrend')
for i in range(2):
    log=BASE/f'worker_{i}.log'
    if log.exists(): shutil.copy2(log, BASE/f'worker_{i}.before_optimization.log')
(BASE/'source/fit_tasks.R').write_bytes(base64.b64decode('YXJncyA8LSBjb21tYW5kQXJncyh0cmFpbGluZ09ubHkgPSBUUlVFKQpvcHRpb25zKGRvdWJsZW1sLnByZXRyZW5kLnNvdXJjZV9vbmx5ID0gVFJVRSwgZG91YmxlbWwucHJldHJlbmQuc3RyaWN0ID0gVFJVRSkKc291cmNlKGFyZ3NbMV0pCnRhc2tzIDwtIHJlYWQuY3N2KGFyZ3NbMl0sIHN0cmluZ3NBc0ZhY3RvcnMgPSBGQUxTRSkKZGlyLmNyZWF0ZShhcmdzWzRdLCByZWN1cnNpdmUgPSBUUlVFLCBzaG93V2FybmluZ3MgPSBGQUxTRSkKZm9yIChpIGluIHNlcV9sZW4obnJvdyh0YXNrcykpKSB7CiAgdGFzayA8LSB0YXNrc1tpLCBdCiAgZGVzdCA8LSBmaWxlLnBhdGgoYXJnc1s0XSwgcGFzdGUwKHRhc2skaWQsICIuY3N2IikpCiAgaWYgKGZpbGUuZXhpc3RzKGRlc3QpKSBuZXh0CiAgdGljIDwtIHByb2MudGltZSgpWzNdCiAgdHJ5Q2F0Y2goewogICAgZCA8LSByZWFkLmNzdihmaWxlLnBhdGgoYXJnc1szXSwgc3ByaW50ZigiJXNfZCVkX3IlZC5jc3YiLCB0YXNrJHNldHRpbmcsIHRhc2skZGVncmVlLCB0YXNrJHJlcCkpKQogICAgZCRmaXJzdF90cmVhdF9wZXJpb2RbIWlzLmZpbml0ZShkJGZpcnN0X3RyZWF0X3BlcmlvZCldIDwtIDAKICAgIHRyIDwtIHRydXRoX29mKGQpCiAgICBrZWVwIDwtIHN3aXRjaCh0YXNrJGFybSwgWDFoaSA9IGQkWF8xID4gMC41LCBYMWxvID0gZCRYXzEgPD0gMC41LAogICAgICAgICAgICAgICAgICAgWDJoaSA9IGQkWF8yID49IHRyJGN1dFsyXSwgWDJsbyA9IGQkWF8yIDw9IHRyJGN1dFsxXSkKICAgIHNldC5zZWVkKHRhc2skc2VlZCkKICAgICMgS2VlcCB0aGUgZmlyc3QgdHJlYXRtZW50IHBlcmlvZCBzbyBkaWQgcmV0YWlucyB0aGUgdHJlYXRtZW50IGNvaG9ydCwKICAgICMgYW5kIG9taXQgbGF0ZXIgb3V0Y29tZXMsIHdoaWNoIGNhbm5vdCBlbnRlciBhIHByZS10cmVhdG1lbnQgZXN0aW1hbmQuCiAgICBob3Jpem9uIDwtIG1pbihkJGZpcnN0X3RyZWF0X3BlcmlvZFtkJGZpcnN0X3RyZWF0X3BlcmlvZCA+IDBdKQogICAgZF9maXQgPC0gZFtrZWVwICYgZCR0aW1lIDw9IGhvcml6b24sIF0KICAgIGZpdCA8LSBmaXRfcHJlKGRfZml0LCBpZiAoc3RhcnRzV2l0aCh0YXNrJGFybSwgIlgxIikpIFhGX05PMSBlbHNlIFhGX0FMTCkKICAgIGlmIChpcy5udWxsKGZpdCkgfHwgbGVuZ3RoKGZpdCRraykgIT0gM0wgfHwgIWFsbChpcy5maW5pdGUoZml0JFYpKSkKICAgICAgc3RvcCgiTWlzc2luZyBvciBpbnZhbGlkIHByZS1wZXJpb2QgZml0IikKICAgIHJlc3VsdCA8LSBkYXRhLmZyYW1lKGlkID0gdGFzayRpZCwgc2V0dGluZyA9IHRhc2skc2V0dGluZywgZGVncmVlID0gdGFzayRkZWdyZWUsCiAgICAgIHJlcCA9IHRhc2skcmVwLCBhcm0gPSB0YXNrJGFybSwgc2VlZCA9IHRhc2skc2VlZCwgayA9IGZpdCRraywKICAgICAgZXN0aW1hdGUgPSBmaXQkYXR0LCBzZSA9IGZpdCRzZSwgdjEgPSBmaXQkVlssIDFdLCB2MiA9IGZpdCRWWywgMl0sIHYzID0gZml0JFZbLCAzXSwKICAgICAgdHJ1dGggPSB0ciRjb250cmFzdFtbc3Vic3RyKHRhc2skYXJtLCAxLCAyKV1dLCBOID0gbGVuZ3RoKHVuaXF1ZShkJHVuaXRfaWQpKSwKICAgICAgbl9zdWIgPSBsZW5ndGgodW5pcXVlKGQkdW5pdF9pZFtrZWVwXSkpLCBzZWNvbmRzID0gcHJvYy50aW1lKClbM10gLSB0aWMsCiAgICAgIGZpdF9wcm9maWxlID0gInByZV9wbHVzX2ZpcnN0X3RyZWF0bWVudCIsIFJfdmVyc2lvbiA9IGFzLmNoYXJhY3RlcihnZXRSdmVyc2lvbigpKSwgZGlkX3ZlcnNpb24gPSBhcy5jaGFyYWN0ZXIocGFja2FnZVZlcnNpb24oImRpZCIpKSwKICAgICAgRG91YmxlTUxfdmVyc2lvbiA9IGFzLmNoYXJhY3RlcihwYWNrYWdlVmVyc2lvbigiRG91YmxlTUwiKSksCiAgICAgIHJhbmdlcl92ZXJzaW9uID0gYXMuY2hhcmFjdGVyKHBhY2thZ2VWZXJzaW9uKCJyYW5nZXIiKSkpCiAgICB3cml0ZS5jc3YocmVzdWx0LCBwYXN0ZTAoZGVzdCwgIi50bXAiKSwgcm93Lm5hbWVzID0gRkFMU0UsIG5hID0gIiIpCiAgICBmaWxlLnJlbmFtZShwYXN0ZTAoZGVzdCwgIi50bXAiKSwgZGVzdCkKICAgIGNhdCgiRE9ORSIsIHRhc2skaWQsIHJvdW5kKHByb2MudGltZSgpWzNdIC0gdGljLCAyKSwgInNcbiIpOyBmbHVzaC5jb25zb2xlKCkKICB9LCBlcnJvciA9IGZ1bmN0aW9uKGUpIHsKICAgIGNhdCgiRkFJTEVEIiwgdGFzayRpZCwgY29uZGl0aW9uTWVzc2FnZShlKSwgIlxuIik7IGZsdXNoLmNvbnNvbGUoKQogICAgd3JpdGVMaW5lcyhjb25kaXRpb25NZXNzYWdlKGUpLCBmaWxlLnBhdGgoYXJnc1s0XSwgcGFzdGUwKHRhc2skaWQsICIuZXJyb3IudHh0IikpKQogIH0pCn0K'))
print('OPTIMIZED RESUME',len(list((BASE/'raw').glob('*.csv'))),'existing checkpoints',flush=True)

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
