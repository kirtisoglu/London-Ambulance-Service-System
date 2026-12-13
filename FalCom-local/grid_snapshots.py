"""Independent check of the two large grid multistart snapshot series.
Usage: python grid_snapshots.py path/to/London-Ambulance-Service-System
Requires NumPy, SciPy. Candidate and demand draws follow build_instances.py.
No facility IDs were stored. Verify the existence of anchored medians.
"""
import json,math,random,sys
from collections import Counter
from pathlib import Path
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
base=Path(sys.argv[1])/'falcomchain_experiments/scalability/results/multistart'
for n,seed,w,cols in [(10000,45,20000,100),(50000,46,45000,250)]:
    rng=random.Random(seed)
    early=sorted(rng.sample(range(n),n//20))
    rng.sample(early,n//100)
    demand=np.array([rng.randint(80,120) for _ in range(n)])
    k=math.ceil(demand.sum()/w)
    sites=np.array(random.Random(seed*1000+7).sample(range(n),math.ceil(1.5*k)))
    for b in range(42,46):
        key=f'grid_{n}_seed{b}'
        m=json.loads((base/(key+'.json')).read_text())
        assert k==m['k_teams_coverage'] and demand.sum()==round(k*m['seed_demand_target'])
        snap=np.load(base/('snap_'+key+'.npz'))
        assert np.array_equal(snap['node_ids'],np.arange(n))
        a,z=snap['edges'].T
        assert np.all((abs(a-z)==cols)|((a//cols==z//cols)&(abs(a-z)==1)))
        def connected(lab,num):
            keep=lab[a]==lab[z]
            A=csr_matrix((np.ones(keep.sum()),(a[keep],z[keep])),shape=(n,n))
            return connected_components(A,directed=False,return_labels=False)==num
        audit=Counter()
        for t,x,y,cap in zip(*(snap[j] for j in ('step','district','super','capacity'))):
            if t<6000:continue
            for v in (x,y,cap):assert np.issubdtype(v.dtype,np.integer)
            _,ids,j=np.unique(x,return_inverse=True,return_index=True)
            _,g=np.unique(y,return_inverse=True)
            h=g[ids]
            c=cap[ids].astype(int)
            assert np.all(h[j]==g) and np.all(c[j]==cap)
            assert len(np.unique(j[sites]))==len(ids) and len(np.unique(g[sites]))==max(g)+1
            assert c.min()>=1 and c.max()<=2 and c.sum()==k
            assert np.bincount(h).min()>=2
            cc=np.bincount(h,weights=c)
            assert cc.min()>=2 and cc.max()<=5 and cc.sum()==k
            load=np.bincount(j,weights=demand)
            sup=np.bincount(g,weights=demand)
            assert np.all(abs(sup-cc*w)*20<=3*cc*w)
            assert np.all(800*load>=17*(40*c-3*(c+1))*w)
            assert np.all(800*load<=23*(40*c+3*(c+1))*w)
            assert connected(j,len(ids)) and connected(g,len(cc))
            audit['outer']+=1
            audit['both']+=int(np.all(abs(load-c*w)*20<=3*c*w))
        print(key,dict(audit),flush=True)
