"""Report the intersection of nominal (6) and the audited FalCom constraints.
Run after london_constraints.py. This is a conditional sample, not a new chain.
"""
from london_audit import *
for dataset in [base,base+'_groupstart',base+'_uniform',base+'_eps25',base+'_opt']:
    wt=w if 'uniform' not in dataset else pd.read_csv(data/'demand_lsoa_uniform.csv').set_index('LSOA21CD').loc[node].demand.to_numpy(float)
    e=.25 if 'eps25' in dataset else .15
    opt=dataset.endswith('opt')
    rows=[]
    for f in sorted((data/dataset).glob('best*.npz' if opt else 'snap*.npz')):
        snap=np.load(f)
        r=[]
        for t,s,u,c in zip(*(snap[key] for key in ('step','station','super','capacity'))):
            if not opt and t<.2*int(f.stem.split('_T')[-1]):continue
            o=s[idx]==np.arange(m)
            caps=c[idx][o].astype(float)
            load=np.bincount(s,weights=wt,minlength=m)[o]
            _,k=np.unique(u[idx][o],return_inverse=True)
            cc=np.bincount(k,weights=caps)
            if np.any(abs(load-10887*caps)>e*10887*caps+1e-8):continue
            if np.any(abs(np.bincount(k,weights=load)-10887*cc)>e*10887*cc+1e-8):continue
            tavg,p90,cov=stats(s,wt)
            r.append([tavg,p90,cov,o.sum(),len(cc),t])
        print(f.name,len(r),np.mean(r,axis=0) if r else '-',flush=True)
        rows+=r
    print(dataset,'n, mean, min',len(rows),np.mean(rows,axis=0),min(rows),flush=True)
