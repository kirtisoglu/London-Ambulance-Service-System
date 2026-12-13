"""Print the all-constraint run schedule. Explicit --execute runs selected families.
A new directory is required. No overwriting and no fallback to looser settings.
"""
from pathlib import Path
from subprocess import run
import sys,argparse,json,shlex
from time import perf_counter
ap=argparse.ArgumentParser()
ap.add_argument('out',type=Path)
ap.add_argument('--execute',action='store_true')
ap.add_argument('--family',choices=['all','small','scale','multistart','benchmark','london','sensitivity','components','anneal','pilot'],default='all')
ap.add_argument('--test-steps',type=int)
a=ap.parse_args()
if a.test_steps is not None and a.test_steps<=0:ap.error('steps must be positive')
if a.execute:a.out.mkdir(exist_ok=False,parents=True)
fail=[]
def add(fam,case,T,seeds,step=40,extra=''):
    if a.family not in ('all',fam):return
    for seed in seeds:
        tag=f'{fam}_{case}_s{seed}_T{T}'+extra.replace(' ','_')
        name=a.out/(tag+'.npz')
        args=[sys.executable,str(Path(__file__).resolve().with_name('run_strict.py')),str(case),str(name),
              '--steps',str(a.test_steps or T),'--save-every',str(step),'--seed',str(seed)]+extra.split()
        print(shlex.join(args),flush=True)
        if a.execute:
            start=perf_counter()
            with name.with_suffix('.log').open('x') as stream:
                rc=run(args,stdout=stream,stderr=stream).returncode
            with (a.out/'manifest.jsonl').open('a') as f:
                print(json.dumps(dict(args=[Path(args[1]).name,*args[2:]],status=rc,wall_s=perf_counter()-start)),file=f)
            if rc:fail.append(tag)
add('pilot','las',2500,range(1,5),10)
for case,T in [('3x4',200000),('4x4',200000),('4x6',3000000),('4x4mixed',100000)]:
    add('small',case,T,range(1,4),1)
for n in (100,400,1000,10000,50000):
    add('scale',n,10000,[42],60)
    if n>=10000:add('multistart',n,30000,range(42,46),60)
    if n<=400:
        add('benchmark',n,20000,range(1,5),1)
        for T in [10000,200000]:add('anneal',n,T,range(100,801,100),40,'--anneal')
for w in [20000,10000,5000,2500]:
    add('sensitivity',10000,3000,[42,43],60,f'--workload {w}')
for n in (1000,10000,'las'):
    for variant in ('default','global','scaled','nocount','noresid'):
        add('components',n,10000 if n==1000 else 5000,[1 if n=='las' else 42],40,f'--variant {variant}')
    for budget in (200,1000,5000):
        add('sensitivity',n,10000 if n==1000 else 5000,[1,2] if n=='las' else [42,43],40,f'--budget {budget}')
    if n!='las':
        for density in (1.5,1.0,0.7):add('sensitivity',n,10000,[42,43],40,f'--density {density}')
add('london','las',80000,range(1,5))
add('london','las',80000,[5],40,'--init groups')
add('london','las',80000,range(1,5),40,'--uniform')
add('london','las',40000,range(1,5),40,'--pct 25')
add('anneal','las',50000,range(11,19),40,'--anneal')
if fail:sys.exit('Failed runs: '+', '.join(fail))
