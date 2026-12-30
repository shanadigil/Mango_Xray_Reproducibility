"""Rebuild in an empty output directory. Preserve the supplied reference files."""
from pathlib import Path
import os,sys,subprocess,shutil,time,platform,hashlib,json,datetime,importlib.metadata
import argparse
ROOT=Path(__file__).resolve().parent

def now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat(timespec='milliseconds')
def digest(f):
    return hashlib.sha256(f.read_bytes()).hexdigest()
def machine():
    from threadpoolctl import threadpool_info
    import numpy, scipy, sklearn
    model=platform.processor()
    mem_kib=None
    if Path('/proc/cpuinfo').exists():
        model=next((s.split(':',1)[1].strip() for s in Path('/proc/cpuinfo').read_text().splitlines() if s.startswith('model name')),model)
    if Path('/proc/meminfo').exists():
        mem_kib=int(Path('/proc/meminfo').read_text().splitlines()[0].split()[1])
    try: os_release=platform.freedesktop_os_release()['PRETTY_NAME']
    except (OSError,AttributeError): os_release=platform.system()
    packages=['numpy','scipy','scikit-learn','pandas','matplotlib','threadpoolctl','joblib']
    return dict(platform=os_release,kernel=platform.release(),machine=platform.machine(),cpu_model=model,
        visible_cpus=os.cpu_count(),affinity_cpu_count=len(os.sched_getaffinity(0)) if hasattr(os,'sched_getaffinity') else None,
        MemTotal_KiB=mem_kib,device_used='CPU',python=platform.python_version(),
        libraries={q:importlib.metadata.version(q) for q in packages},
        threadpools=[{k:x.get(k) for k in ('internal_api','version','num_threads','architecture')} for x in threadpool_info()],
        generator_workers=4,training_workers_max=6,
        thread_variables={k:os.environ[k] for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS')})

def build(dest):
    for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
    dest=dest.resolve()
    if dest.exists():raise SystemExit('Choose a new output folder. Existing files are preserved.')
    dest.mkdir(parents=True)
    log=dest/'logs';log.mkdir()
    (dest/'code').mkdir()
    for p in sorted((ROOT/'code').glob('*.py')):shutil.copyfile(p,dest/'code'/p.name)
    inputs={'code/'+p.name:digest(p) for p in sorted((dest/'code').glob('*.py'))}
    inputs['reproduce.py']=digest(Path(__file__))
    with (log/'environment.json').open('w') as f:
        json.dump(dict(start_utc=now(),environment=machine(),source_sha256=inputs),f,indent=2)
    stages=[('generate','phantoms.py'),('train_primary','train.py'),('evaluate','evaluate.py'),
            ('check','check.py'),('audit','audit.py'),('train_extra','train.py','--extra'),
            ('seed_analysis','seed_analysis.py'),('plots','figures.py')]
    for label,script,*args in stages:
        t=time.perf_counter()
        rec=dict(stage=label,command=['python','code/'+script,*args],start_utc=now())
        print(rec['start_utc'],label,flush=True)
        with (log/(label+'.log')).open('w') as stream:
            proc=subprocess.run([sys.executable,'code/'+script,*args],cwd=dest,stdout=stream,stderr=subprocess.STDOUT)
        rec.update(end_utc=now(),elapsed_s=round(time.perf_counter()-t,6),exit_code=proc.returncode)
        with (log/'stages.jsonl').open('a') as f:f.write(json.dumps(rec)+'\n')
        if proc.returncode:raise RuntimeError('Inspect '+label+'.log')
    files={p.name:digest(p) for p in (dest/'data').glob('*') if p.is_file()}
    (log/'outputs.json').write_text(json.dumps(files,indent=2,sort_keys=True))
    if (ROOT/'data').exists():
        b={p.name:digest(p) for p in (ROOT/'data').glob('*') if p.is_file()}
        diff=[n for n in sorted(set(files)|set(b)) if files.get(n)!=b.get(n)]
        print('Files differing from archived copies:',diff)
        (log/'comparison.json').write_text(json.dumps({'differences':diff},indent=2))
    print('Completed',now(),flush=True)
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('out',type=Path,help='New output folder for your run')
    build(parser.parse_args().out)
