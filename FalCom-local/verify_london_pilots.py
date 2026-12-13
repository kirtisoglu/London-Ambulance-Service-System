"""Independent array checks of the new London pilot files, including both medians."""
from london_audit import *
from london_constraints import classify
op,grp,post=[],[],[]
folder=Path(sys.argv[2])
files=sorted(folder.glob('pilot_las_s*_T2500.npz')) or sorted(folder.glob('london_las_s[1-4]_T80000.npz')) or sorted(folder.glob('las*.npz'))
assert len(files)==4, "Expected four population-weighted baseline runs"
for f in files:
    y=np.load(f)
    cfg=json.loads(str(y['metadata']))['config']
    assert cfg['case']=='las' and cfg['pct']==15 and not cfg['uniform']
    assert np.array_equal(y['ids'],z['node_ids'])
    maps=pd.Index(z['station_node_ids'])
    batches=y['assignments']
    hist=y['history']
    assert len(batches)==len(hist[::cfg['save_every']])
    post.append(hist[len(hist)//5:])
    for k,row in enumerate(list(batches)+[y['best']]):
        s=maps.get_indexer(row[:,0]); u=maps.get_indexer(row[:,1])
        c=row[:,2]
        assert min(s)>=0 and min(u)>=0 and not classify(s,u,c,w,.15)
        o=s[idx]==np.arange(m)
        assert np.all(o[u]) and np.all(u[idx][u]==u)
        for h in np.unique(u):
            sel=u==h
            cand=np.where(o&sel[idx])[0]
            access=travel[cand][:,sel]@w[sel]
            assert abs(travel[h,sel]@w[sel]-access.min())<1e-6
        e1=travel[s,np.arange(n)]@w
        e2=travel[u,np.arange(n)]@w
        if k==len(batches):
            assert abs(e1+e2-(hist[:,2]+hist[:,3]).min())<1e-5
            continue
        step=k*cfg['save_every']
        assert np.allclose([sum(o),len(np.unique(u)),e1,e2],hist[step],atol=1e-5,rtol=0)
        if step>=len(hist)//5:
            op.append(o);grp.append(u[idx])
    print(f.name,len(batches),'snapshots plus best passed, mean drive minutes',post[-1][:,2].mean()/w.sum())
op,grp=np.array(op),np.array(grp)
print('post-burn step means',np.vstack(post).mean(0),'minutes',np.vstack(post)[:,2].mean()/w.sum())
both=op[:,i]&op[:,j]
assert both.any(axis=0).all()
score=(both&(grp[:,i]==grp[:,j])).sum(0)/both.sum(0)
bins=np.floor(dist)
other=[score[(bins==k)&~same].mean() for k in bins[same]]
print('retained snapshots',len(op),'same, different, distance-standardized',score[same].mean(),score[~same].mean(),np.mean(other))
