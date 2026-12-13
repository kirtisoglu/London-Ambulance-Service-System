"""Run with Python 3.12, NumPy, SciPy, pandas, pyarrow.
Usage: python london_audit.py path/to/London-Ambulance-Service-System
Input revision 15e76ea2781cc32f20016d91d9d14b055e88c829. Reads stored plans only.
"""
import json,sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components

root=Path(sys.argv[1])/'data'
data=root/'derived'
base='real_stations_u97'
z=np.load(data/base/'snap_real_s1_T80000.npz')
node=z['node_lsoa']
idx=pd.Index(z['node_ids']).get_indexer(z['station_node_ids'])
assert min(idx)>=0
n=len(node)
sites=node[idx]
m=len(sites)
a,b=z['edges'].T
g=pd.DataFrame(json.loads((root/'raw/london_graph.json').read_text())['nodes']).set_index('LSOA21CD').loc[node]
w=g.demand.to_numpy(dtype=float)
assert w.sum()==1055992 and n==4994 and m==66
xy=g[['BNG_E','BNG_N']].to_numpy()
travel=pd.read_parquet(data/'real_station_travel_times.parquet').pivot(index='origin',columns='dest',values='seconds').reindex(index=sites,columns=node).to_numpy()/60
missing=~np.isfinite(travel)
assert missing.sum()==264
travel[missing]=(np.linalg.norm(xy[idx,None]-xy[None],axis=2)*60/25000)[missing]
st=pd.read_csv(root/'raw/LAS_stations.csv').set_index('LSOA21CD').loc[sites]
bench=pd.read_csv(data/'lsoa_to_station.csv').set_index('LSOA21CD').loc[node]
groups=bench.group.to_numpy()[idx]
ref=pd.Index(st.station_code).get_indexer(bench.station_code)
assert (ref>=0).all() and (ref[idx]==np.arange(m)).all()
i,j=np.triu_indices(m,1)
same=groups[i]==groups[j]
# Great-circle distances of station coordinates, Earth radius 6371 km.
lat,lon=np.radians(st[['latitude','longitude']].to_numpy()).T
dist=12742*np.arcsin(np.sqrt(np.sin((lat[i]-lat[j])/2)**2+np.cos(lat[i])*np.cos(lat[j])*np.sin((lon[i]-lon[j])/2)**2))
def connectivity(lab):
    keep=lab[a]==lab[b]
    mat=csr_matrix((np.ones(keep.sum()),(a[keep],b[keep])),shape=(n,n))
    return connected_components(mat,directed=False,return_labels=False)==len(np.unique(lab))

def stats(labels,wt):
    t=travel[labels,np.arange(n)]
    order=t.argsort()
    return [t@wt/wt.sum(),t[order][np.searchsorted(wt[order].cumsum(),0.9*wt.sum())],(t<=8)@wt/wt.sum()]

def check(station,sup,cap,wt,eps,connect):
    op=station[idx]==np.arange(m)
    assert station.min()>=0 and op[station].all()
    assert (sup[idx][station]==sup).all() and (cap[idx][station]==cap).all()
    c=cap[idx][op].astype(float)
    assert c.sum()==97 and c.min()>=1 and c.max()<=3
    load=np.bincount(station,weights=wt,minlength=m)[op]/(wt.sum()/97)
    assert np.all(load>=(1-eps)*(c-eps*(c+1)/2)-1e-9)
    assert np.all(load<=(1+eps)*(c+eps*(c+1)/2)+1e-9)
    _,k=np.unique(sup[idx][op],return_inverse=True)
    cc=np.bincount(k,weights=c)
    assert np.bincount(k).min()>=2 and cc.min()>=2 and cc.max()<=6
    assert np.all(abs(np.bincount(k,weights=load)-cc)<=eps*cc+1e-9)
    if connect:
        assert connectivity(station) and connectivity(sup)
    return op

def summarize(dataset,eps,wt):
    print(dataset,wt.sum(),flush=True)
    op,grp,obs,near=[],[],[],[]
    freq=np.zeros((n,m),int)
    for f in sorted((data/dataset).glob('snap_real_s*.npz')):
        snap=np.load(f)
        assert np.array_equal(snap['node_lsoa'],node) and np.array_equal(snap['station_node_ids'],z['station_node_ids'])
        for s,u,c in zip(*(snap[key][len(snap['step'])//5:] for key in ('station','super','capacity'))):
            o=check(s,u,c,wt,eps,True)
            op.append(o)
            grp.append(u[idx])
            obs.append(travel[s,np.arange(n)]@wt/wt.sum())
            near.append(travel[o].min(axis=0)@wt/wt.sum())
            freq[np.arange(n),s]+=1
    op,grp=np.array(op),np.array(grp)
    both=op[:,i]&op[:,j]
    together=both & (grp[:,i]==grp[:,j])
    score=together.sum(axis=0)/both.sum(axis=0)
    p=op.mean(axis=0)
    print('plans, open, >90%, groups, unweighted modal share, <50%',len(op),op.sum(1).mean(),sum(p>.90),np.mean([len(np.unique(u[o])) for o,u in zip(op,grp)]),freq.max(1).mean()/len(op),np.mean(freq.max(1)<len(op)/2))
    print('assigned, nearest open, residual, nearest all, benchmark',np.mean(obs),np.mean(near),np.mean(np.subtract(obs,near)),travel.min(0)@wt/wt.sum(),stats(ref,wt))
    print('near across chains',np.mean(np.reshape(near,(4,-1)),1))
    print('share same vs different',score[same].mean(),score[~same].mean())
    # Direct standardization by distance, equal weight for each same-Group pair.
    for width in [0.5,1.,2.]:
        band=np.floor(dist/width)
        x=[];y=[]
        for k in np.unique(band[same]):
            sm=(band==k)&same
            df=(band==k)&~same
            if df.sum()==0:continue
            x.extend(score[sm])
            y.extend([score[df].mean()]*sm.sum())
        print('km width, covered pairs, all same pairs, same share, standardized other, difference',width,len(x),same.sum(),np.mean(x),np.mean(y),np.mean(x)-np.mean(y))
    return p

if __name__=="__main__":
    assert connectivity(ref) and connectivity(bench.group.to_numpy())
    p=summarize(base,.15,w)
    u=summarize(base+'_uniform',.15,pd.read_csv(data/'demand_lsoa_uniform.csv').set_index('LSOA21CD').loc[node].demand.to_numpy(float))
    v=summarize(base+'_eps25',.25,w)
    print('all three above 90%',np.sum(np.minimum.reduce([p,u,v])>.9))
    print('max changes',max(abs(p-u)),max(abs(p-v)))
    for f in sorted((data/(base+'_opt')).glob('best_opt*.npz')):
        snap=np.load(f)
        s=snap['station'][0]
        o=check(s,snap['super'][0],snap['capacity'][0],w,.15,True)
        print(f.name,'open, assigned metrics, nearest open',o.sum(),stats(s,w),travel[o].min(0)@w/w.sum())
