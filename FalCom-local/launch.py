"""Run on the invoking computer and save a separate, timestamped record."""
import argparse,datetime as dt,hashlib,json,os,platform,shutil,subprocess,sys,time
from importlib import metadata
from pathlib import Path
root=Path(__file__).resolve().parent
os.chdir(root)
def stamp():
    return dt.datetime.now(dt.timezone.utc).isoformat()
def query(cmd):
    p=subprocess.run(cmd,capture_output=True,text=True)
    return p.stdout.strip() if p.returncode==0 else None
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def machine():
    cpu=platform.processor()
    mem=None
    if platform.system()=='Darwin':
        cpu=query(['sysctl','-n','machdep.cpu.brand_string']) or cpu
        mem=query(['sysctl','-n','hw.memsize'])
    elif Path('/proc/cpuinfo').exists():
        cpu=next((s.partition(':')[2].strip() for s in Path('/proc/cpuinfo').read_text().splitlines() if s.startswith('model name')),cpu)
        if Path('/proc/meminfo').exists():mem=int(Path('/proc/meminfo').read_text().split()[1])*1024
    git={}
    for name in ['London','Chain']:
        git[name]={'commit':query(['git','-C',name,'rev-parse','HEAD']),
                   'tracked_changes':bool(query(['git','-C',name,'status','--porcelain','-uno']))}
    packages={d.metadata['Name']:d.version for d in metadata.distributions() if d.metadata['Name']}
    return dict(os=platform.system(),release=platform.mac_ver()[0] or platform.release(),architecture=platform.machine(),
        cpu=cpu,logical_cpus=os.cpu_count(),memory_bytes=int(mem) if mem else None,python=platform.python_version(),
        packages=packages,repositories=git,settings={k:os.environ.get(k) for k in ('PYTHONHASHSEED','OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS')},
        script_sha256={p.name:sha(p) for p in [*root.glob('*.py'),root/'run.sh',root/'requirements.txt']})
ap=argparse.ArgumentParser()
families=['pilot','small','scale','multistart','benchmark','london','sensitivity','components','anneal']
ap.add_argument('mode',choices=['test','all','plan','solver','full','exact']+families)
a=ap.parse_args()
if a.mode=='plan':
    sys.exit(subprocess.call([sys.executable,'suite.py','EXAMPLE']))
if not __debug__:sys.exit('Run with assertions enabled')
if a.mode in ['solver','full'] and not __import__('importlib.util').util.find_spec('gurobipy'):
    sys.exit('Solver runs require gurobipy installed in .venv and a suitable license. Use all for the noncommercial stages.')
out=Path('runs')/(dt.datetime.now().strftime('%Y%m%d-%H%M%S-%f')+'-'+a.mode)
out.mkdir(parents=True,exist_ok=False)
print('Results directory',out,flush=True)
env=machine()
env.update(started_utc=stamp(),mode=a.mode)
(out/'environment.json').write_text(json.dumps(env,indent=2))
failed=[]
def task(label,cmd):
    start=time.monotonic()
    log=out/(label+'.log')
    print('Starting',label,'/',log,flush=True)
    entry=dict(started_utc=stamp(),stage=label,arguments=list(map(str,cmd)))
    with log.open('x') as f:
        rc=subprocess.call([sys.executable,'-u',*cmd],stdout=f,stderr=subprocess.STDOUT)
    entry.update(returncode=rc,elapsed_s=time.monotonic()-start,finished_utc=stamp(),log_sha256=sha(log))
    with (out/'stages.jsonl').open('a') as f:print(json.dumps(entry),file=f)
    if rc:
        failed.append(label)
        print('Failed',label,log.read_text()[-700:],flush=True)
    else:print('Completed',label,flush=True)
    return rc==0
if a.mode=='test':
    task('test',['run_strict.py','las',out/'test.npz','--steps','20','--seed','1','--save-every','1'])
if a.mode in ['exact','all','full']:
    shutil.copyfile('exact_stationary_3x4.py',out/'exact_stationary_3x4.py')
    task('transition',[out/'exact_stationary_3x4.py'])
    task('enumeration',['enumerate_small.py'])
    task('formulations',['strict_mip.py','London'])
for family in (families if a.mode in ['all','full'] else [a.mode] if a.mode in families else []):
    folder=out/family
    if task(family,['suite.py',folder,'--family',family,'--execute']):
        if family=='pilot':task('verify_pilot',['verify_london_pilots.py','London',folder])
        if family=='small':task('verify_mixed',['check_mixed_runs.py',folder])
        if family=='london':task('verify_baseline',['verify_london_pilots.py','London',folder])
if a.mode in ['solver','full']:
    for n in ['4x4','100','400']:
        task('solver_'+n,['strict_mip.py','London','--solve',n])
(out/'status.json').write_text(json.dumps(dict(mode=a.mode,finished_utc=stamp(),failed=failed),indent=2))
with (out/'SHA256SUMS').open('x') as f:
    for p in sorted(out.rglob('*')):
        if p.is_file() and p.name!='SHA256SUMS':print(sha(p),p.relative_to(out),sep='  ',file=f)
if failed:sys.exit('Incomplete stages: '+', '.join(failed))
print('Finished',a.mode,'in',out)
