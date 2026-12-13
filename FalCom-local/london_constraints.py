"""Run as for london_audit.py. Report separate nominal MIP and chain violations.
The saved arrays give station identity, Group label and capacity for each LSOA.
They do not record the selected Group headquarters. We check existence of an
eligible site and distinguish it from verification of an unrecorded decision.
"""
import london_audit as las
import numpy as np
import pandas as pd
from collections import Counter
from london_audit import data,base,idx,travel,n,m,w,z,connectivity,node

def classify(s,u,c,wt,e):
    failures=set()
    op=s[idx]==np.arange(m)
    if not (s.min()>=0 and s.max()<m and op[s].all()):
        return {'invalid station or anchor'}
    if not (u[idx][s]==u).all(): failures.add('nesting')
    if not (c[idx][s]==c).all(): failures.add('inconsistent capacity')
    caps=c[idx][op].astype(float)
    if not (caps.min()>=1 and caps.max()<=3 and caps.sum()==97): failures.add('capacity')
    if not (np.issubdtype(c.dtype,np.integer) and np.issubdtype(s.dtype,np.integer) and np.issubdtype(u.dtype,np.integer)): failures.add('integrality')
    load=np.bincount(s,weights=wt,minlength=m)[op]
    d=wt.sum()/97
    if ((load < (1-e)*(caps-e*(caps+1)/2)*d-1e-8)|(load>(1+e)*(caps+e*(caps+1)/2)*d+1e-8)).any(): failures.add('effective L1')
    if (abs(load-10887*caps)>e*10887*caps+1e-8).any(): failures.add('nominal L1')
    _,k=np.unique(u[idx][op],return_inverse=True)
    cc=np.bincount(k,weights=caps)
    if min(np.bincount(k))<2: failures.add('min members')
    if min(cc)<2 or max(cc)>6: failures.add('group capacity')
    aggregate=np.bincount(k,weights=load)
    if (abs(aggregate-d*cc)>e*d*cc+1e-8).any(): failures.add('effective L2')
    if (abs(aggregate-10887*cc)>e*10887*cc+1e-8).any(): failures.add('nominal L2')
    if not connectivity(s): failures.add('L1 connectivity')
    if not connectivity(u): failures.add('L2 connectivity')
    # Compare every alternative candidate inside every district.
    for j in np.flatnonzero(~op):
        h=s[idx[j]]
        subset=s==h
        if (travel[j,subset]-travel[h,subset])@wt[subset] < -1e-6:
            failures.add('L1 median')
            break
    return failures

if __name__=='__main__':
    for folder in [data/(base+t) for t in ('','_groupstart','_uniform','_eps25','_opt')]+sorted((data/'ablation_london').glob('*')):
        wt=w if 'uniform' not in folder.name else pd.read_csv(data/'demand_lsoa_uniform.csv').set_index('LSOA21CD').loc[node].demand.to_numpy(float)
        e=.25 if 'eps25' in folder.name else .15
        ctr=Counter()
        initial=Counter()
        files=sorted(folder.glob('best*.npz' if folder.name.endswith('_opt') else 'snap*.npz'))
        assert files
        for f in files:
            snap=np.load(f)
            for key in ['node_lsoa','station_node_ids','edges']:
                assert np.array_equal(snap[key],z[key])
            for t,s,u,c in zip(*(snap[key] for key in ('step','station','super','capacity'))):
                if t!=0 and t<(.2*int(f.stem.split('_T')[-1])) and 'best' not in f.name and 'ablation' not in str(folder):continue
                counts=initial if t==0 else ctr
                fail=classify(s,u,c,wt,e)
                counts['N']+=1
                counts['pass_chain']+=int(not (fail-{'nominal L1','nominal L2'}))
                counts['pass_both']+=int(not fail)
                counts.update(fail)
        print(folder.name,dict(ctr),'start',dict(initial),flush=True)
