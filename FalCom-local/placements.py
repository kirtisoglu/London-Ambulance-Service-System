"""Audit optimizer outputs and saved starts. Exact arithmetic after raw checks."""
from collections import defaultdict,Counter
import json,sys,re
from pathlib import Path
base=Path(sys.argv[1]).resolve()/'falcomchain_experiments/gurobi'
sys.path.insert(0,str(base))
import feasible_sets as fs
summary=json.loads((base/'results_sparse/feasible_sets_summary.json').read_text())
for n in ['100','400']:
    inst,_=fs.load_grid_instance(n)
    agg=defaultdict(Counter)
    def inspect(f,key):
        b=json.loads(f.read_text())
        for i in '12':
            for name in ['x'+i,'c'+i,'y'+i]:
                if name not in b:continue
                assert all(float(v).is_integer() and float(v)>=0 for v in b[name].values()),(f,name)
            if 'y'+i in b:
                op=set(map(int,b['x'+i].values()))
                assert {int(j) for j,v in b['y'+i].items() if int(v)==1}==op
                assert set(b['y'+i].values())<={0,1}
        p=fs.Plan.from_solution(b)
        cost=sum(fs.objective(inst,p))
        assert abs(float(cost)-b['obj_value'])<1e-5,(f.name,cost,b['obj_value'])
        bad={kind:fs.check(inst,p,kind) for kind in ('model','state-space')}
        a=agg[key]
        a['n']+=1
        a['both']+=int(not any(bad.values()))
        a['outer']+=int(not bad['state-space'])
        a['median']+=int(sum(fs.best_objective(inst,p))==cost)
        if not any(bad.values()):a['best_both']=min(a.get('best_both',float('inf')),int(cost))
        if any(bad.values()):print('detail',f.name,[err[:60] for errors in bad.values() for err in errors])
        return int(cost)
    for kind,v in summary[n]['sets'].items():
        for result in v['exact']:
            if result['relaxation']:continue
            f=base/result['file']
            assert inspect(f,'exact '+kind)==result['objective']
        pref='model_' if kind=='model' else ''
        for tag in ['final','initial']:
            for run in ('','T200000_?_'):
                files=sorted(base.glob(f'solution_{n}_falcom_{pref}{run}seed*_{tag}.json'))
                if not files and run and kind=='state-space':continue
                assert len(files)==8,(n,kind,run,tag,len(files))
                for f in files:
                    score=inspect(f,kind+' '+(run or '10000')+' '+tag)
                    if not run and tag=='final':
                        assert score==v['annealed']['values'][re.search('seed([0-9]+)',f.name).group(1)]
    for k,row in agg.items():print('SUMMARY',n,k,dict(row))
