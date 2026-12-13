"""Reconstruct geometric partitions, independent of facility IDs. Check all distinct recorded assignments."""
from enumerate_small import audit
import numpy as np,sys
from pathlib import Path
D=[114,101,104,112,99,107,110,85,80,88,87,112,114,80,97,110]
F=[0,3,6,12,15]
(cl,jc),(op,jo)=audit(4,4,F,400,D)
print('endpoint-only plans',[[([k for k in range(16) if x>>k&1],c,sum(D[k] for k in range(16) if x>>k&1)) for x,c in sorted(plan)] for plan in cl-op])
seen=set()
folder=Path(sys.argv[1])
runs=sorted(folder.glob('small_4x4mixed_s*_T*.npz')) or sorted(folder.glob('s[0-9]*.npz'))
assert len(runs)==3, "Expected three mixed runs"
for f in runs:
    arr=np.load(f)
    h=arr['history']
    s=arr['assignments']
    assert len(h)==len(s) and np.array_equal(arr['ids'],np.arange(16))
    uniq,rev=np.unique(s,axis=0,return_inverse=True)
    plans=set()
    scores=[]
    for row in uniq:
        a,b,c=row.T
        assert all(x in F and a[x]==x and b[x]==b[i] and c[x]==c[i] for i,x in enumerate(a))
        assert all(x in F and b[x]==x for x in b)
        def mask(labels,j):return sum(1<<i for i,t in enumerate(labels) if t==j)
        P=frozenset((mask(a,j),int(c[j])) for j in set(a))
        B=tuple(sorted(mask(b,j) for j in set(b)))
        assert (P,B) in jc
        plans.add((P,B))
        def energy(labels):
            total=0
            for j in set(labels):
                def cost(t):
                    return sum(D[i]*(abs(i//4-int(t)//4)+abs(i%4-int(t)%4)) for i in range(16) if labels[i]==j)
                assert cost(j)==min(cost(t) for t in F if labels[t]==j)
                total+=cost(j)
            return total
        scores.append([len(P),len(B),energy(a),energy(b)])
    assert np.array_equal(np.array(scores)[rev.reshape(-1)],h)
    seen|=plans
    print(f.name,len(h),'level 1',len({P for P,B in plans}),'joint',len(plans),'ties visited',len(plans-jo))
print('pooled',len({P for P,B in seen}),len(seen),'missed',len(jc-seen))
import networkx as nx
from itertools import combinations
from math import prod
def law(data):
    U,idx=np.unique(data,axis=0,return_inverse=True)
    idx=idx.reshape((len(runs),-1))
    return U,np.array([np.bincount(row,minlength=len(U))/len(row) for row in idx]),idx

allrows=np.concatenate([np.load(f)['assignments'] for f in runs])
def tv(a,b):return np.abs(a-b).sum()/2
def mx(X):return max(tv(a,b) for a,b in combinations(X,2))
rng=np.random.default_rng(0)
def reference(p,n):
    return np.mean([tv(*rng.multinomial(n,p,2))/n for _ in range(1000)])
# Coordinates of both selected medians are deterministic functions of geometry.
u,L,ind=law(allrows[:,0:16,::2])
v,J,_=law(allrows)
assert len(u)==len(cl) and len(v)==len(jc)
p=L.mean(0)
T=ind.shape[1]
print('max between, iid reference',mx(L),reference(p,T))
print('max between halves, iid reference',max(tv(*[np.bincount(r,minlength=len(p))/(T//2) for r in np.split(row,2)]) for row in ind),reference(p,T//2))
print('max joint, iid reference',mx(J),reference(J.mean(0),T))
G=nx.grid_2d_graph(4,4)
def number(S):
    L=nx.laplacian_matrix(G.subgraph([divmod(int(v),4) for v in S])).toarray()
    return round(np.linalg.det(L[1:,1:]))
trees=np.array([prod(number(np.where(a==t)[0]) for t in set(a)) for a in u[:,:,0]])
print('TV uniform, tree, ratio',tv(p,1/len(p)),tv(p,trees/trees.sum()),p.max()/p.min())
