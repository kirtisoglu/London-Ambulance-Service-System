"""Audit grid reference flags and available placements. No Gurobi required."""
import json,sys
from pathlib import Path
base=Path(sys.argv[1]).resolve()/'falcomchain_experiments/gurobi'
sys.path.insert(0,str(base))
import feasible_sets as fs
for n in [100,400]:
    inst,_=fs.load_grid_instance(str(n))
    for ext in ['', '_model']:
        doc=json.loads((base/f'results_sparse/sample_energy_{n}{ext}.json').read_text())
        flags=[(int(x),int(y)) for c in doc['chains'] for x,y in zip(c['in_model'][4000:],c['in_state_space'][4000:],strict=True)]
        b=doc['best_post_burn_in']
        for k in ['x1','x2','c1','c2']:
            assert all(type(v) is int for v in b[k].values())
        p=fs.Plan.from_solution(b)
        info={k:fs.check(inst,p,k) for k in ['model','state-space']}
        assert not info[doc['feasible_set']]
        cost=sum(fs.objective(inst,p))
        assert cost==b['obj_value']
        print(n,doc['feasible_set'],'records',len(flags),'both',sum(bool(x and y) for x,y in flags),'outer',sum(bool(y) for x,y in flags),'saved best',cost,'errors',info)
