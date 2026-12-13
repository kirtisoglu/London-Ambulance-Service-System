"""All-constraint FalCom pilot. Read README before running.
Use separate processes for different experiments. No writes to the repo.
"""
from collections import Counter,defaultdict
from functools import lru_cache
from pathlib import Path
import time,random,math,sys,json,argparse
import numpy as np
import pandas as pd
import networkx as nx
from falcomchain.partition import Partition
from falcomchain.partition.assignment import Assignment
from falcomchain.markovchain.state import ChainState
from falcomchain.markovchain.proposals import hierarchical_recom
from falcomchain.tree.errors import ProposalRejected
from falcomchain.random import set_seed
from falcomchain_experiments.las import run_real_stations as las
from falcomchain_experiments.scalability import run_scalability as rs
from falcomchain_experiments.grids import make_grid

def run(args):
    birth=time.perf_counter()
    london=args.case=='las'
    small='x' in args.case
    seed=args.seed
    e=args.pct
    if london:
        g=las.load_las_graph()
        if args.uniform:
            uni=pd.read_csv(las.REPO/'data/derived/demand_lsoa_uniform.csv').set_index('LSOA21CD').demand
            for v in g: g.nodes[v]['demand']=float(uni[g.nodes[v]['LSOA21CD']])
        t=las.load_station_travel_times(g)
        w,cmax,upper=10887,3,6
    elif small:
        from falcomchain.tree.tree import SpanningTree
        from falcomchain_experiments.validation import enumeration as uniform
        from falcomchain_experiments.validation import enumeration_nonuniform as mixed
        if args.case=='4x4mixed':
            spec=mixed.INSTANCES['4x4']
            g,_,_=mixed.build_graph(spec)
            w,upper=400,4
        else:
            uniform.configure(args.case)
            g,_=uniform.build_graph()
            w,upper=int(uniform.W),uniform.C_MAX_SUPER
        for v in g:g.nodes[v]['super_candidate']=g.nodes[v]['candidate']
        cmax=2
        t=rs.GridManhattanDist(g)
        # All local calls on these inputs have integer total and at most
        # 4 teams. The midpoint is a multiple of 1/24 and the half-width
        # a multiple of 1/240. Recover closed endpoints on that lattice.
        def rational_window(tree,c,demand):
            a=tree.ideal_demand
            b=a*tree.epsilon
            am,bm=round(240*a),round(240*b)
            if abs(240*a-am)>1e-5 or abs(240*b-bm)>1e-5 or demand!=int(demand):
                raise ArithmeticError("window off the exact small-grid lattice")
            return abs(240*int(demand)-c*am)<=bm
        SpanningTree._in_window=rational_window
    else:
        n=int(args.case)
        seed0,w={100:(42,2000),400:(43,4000),1000:(44,6000),10000:(45,20000),50000:(46,45000)}[n]
        w=args.workload or w
        g=make_grid(n,seed=seed0,candidate_density=.05)
        K=math.ceil(sum(g.nodes[v]['demand'] for v in g)/w)
        sites=set(random.Random(1000*seed0+7).sample(sorted(g),math.ceil(args.density*K)))
        for v in g:g.nodes[v]['candidate']=g.nodes[v]['super_candidate']=int(v in sites)
        t=rs.GridManhattanDist(g)
        cmax,upper=2,5
    Assignment.travel_times=t
    V=frozenset(g)
    F=frozenset(v for v in g if g.nodes[v]['candidate'])
    D={v:int(g.nodes[v]['demand']) for v in V}
    if any(D[v]!=g.nodes[v]['demand'] or D[v]<=0 for v in V):raise ValueError('Expected positive integer demands')
    total=sum(D.values())
    K=math.ceil(total/w)
    # Effective window centers are represented as ratios to avoid endpoint noise.
    num,den=(total,K) if london else (w,1)
    adj={v:set(g[v]) for v in V}
    @lru_cache(maxsize=2048)
    def connected(S):
        todo=[next(iter(S))]
        reached=set(todo)
        while todo:
            v=todo.pop()
            new=(adj[v]&S)-reached
            reached.update(new)
            todo.extend(new)
        return len(reached)==len(S)
    @lru_cache(maxsize=2048)
    def median(S,sites):
        return min((sum(D[v]*t[j,v] for v in S),j) for j in sites)
    def validate(state):
        p=state.partition
        parts=p.parts
        if not parts or set(parts)!=set(p.teams) or set(parts)!=set(p.super_assignment):return 'assignment',None
        if sum(map(len,parts.values()))!=len(V) or frozenset().union(*parts.values())!=V:return 'coverage of vertices',None
        if sum(p.teams.values())!=K:return 'team budget',None
        blocks=defaultdict(list)
        fac={};hub={};energy=[0.,0.]
        for key,S in parts.items():
            S=frozenset(S)
            c=p.teams[key]
            if not isinstance(c,(int,np.integer)) or not 1<=c<=cmax:return 'capacity/integrality',None
            if not S or not S&F or not connected(S):return 'L1 candidate/connectivity',None
            d=sum(map(D.__getitem__,S))
            if 100*abs(d-w*c)>e*w*c:return 'nominal L1',None
            lo=(100-e)*(200*c-e*(c+1))*num
            hi=(100+e)*(200*c+e*(c+1))*num
            if not lo<=20000*d*den<=hi:return 'effective L1',None
            cost,j=median(S,S&F)
            fac[key]=j
            energy[0]+=cost
            blocks[p.super_assignment[key]].append(key)
        for k,ids in blocks.items():
            if len(ids)<2:return 'member count',None
            R=frozenset().union(*(parts[i] for i in ids))
            if not connected(R):return 'L2 connectivity',None
            cc=sum(p.teams[i] for i in ids)
            if not 2<=cc<=upper:return 'group capacity',None
            d=sum(map(D.__getitem__,R))
            if 100*abs(d-w*cc)>e*w*cc:return 'nominal L2',None
            if 100*abs(d*den-num*cc)>e*num*cc:return 'effective L2',None
            eligible=frozenset(fac[i] for i in ids) if london else R&F
            if not eligible or not eligible<=R:return 'L2 candidate/anchor',None
            cost,j=median(R,eligible)
            hub[k]=j
            energy[1]+=cost
        # Labels induce one anchored site for each vertex at each level.
        # z, u and level-2 capacities are determined by membership and sum.
        return None,(fac,hub,energy)
    def draw(state):
        return hierarchical_recom(state,epsilon_base=e/100,epsilon_super=e/100,demand_target=num/den,
            c_min_base=1,c_min_super=2,c_max_super=upper,min_districts_super=2,
            max_attempts_base=args.budget or (200 if small else 1000 if london else 5000),max_attempts_super=args.budget or (200 if small else 1000),
            gamma_base=0,gamma_super=0,count_candidates_base=True,check_super_residual=True,rule='per_team')
    # A provisional set of zones never enters the sample. Find a valid state
    # before counting any iteration, evaluating any objective, or annealing.
    start=Counter()
    for attempt in range(args.starts):
        set_seed(1000*seed+attempt)
        random.seed(1000*seed+attempt)
        try:
            if london:
                las.EPS_BASE=e/100
                source,_,_=las.build_initial_state(g,1000*seed+attempt,1000,retries=1,log=lambda *a:None,init=args.init,total_teams=K)
            elif small:
                from falcomchain.graph import Graph
                from falcomchain.tree.tree import Flip
                # Construct provisional rows or columns. The first accepted
                # hierarchy is checked before step zero, including kappa.
                if args.case=='3x4':blocks=[[r*4+j for r in range(3)] for j in range(4)]
                elif args.case=='4x6':
                    blocks=[[0,1,6,7],[2,3,8,9],[4,5,10,11],[12,13,18,19],[14,15,20,21],[16,17,22,23]]
                else:
                    blocks=[[0,1,4,5],[2,3,6,7],[8,9,12,13],[10,11,14,15]]
                mapping={v:i for i,S in enumerate(blocks,1) for v in S}
                teams={i:1 for i in set(mapping.values())}
                f=Flip(flips=mapping,team_flips=teams,new_ids=frozenset(teams),merged_ids=frozenset())
                part=Partition(capacity_level=2,assignment=mapping,graph=Graph.from_networkx(g),flip=f)
                source=ChainState.initial(partition=part,energy=0.,beta=0.)
            else:
                zones=rs.make_zones(g,g.graph,n,w,cmax)
                p=Partition.from_random_assignment(graph=g,epsilon=e/100,demand_target=total/K,assignment_class=None,
                    capacity_level=cmax,c_min=1,super_assignment=zones,total_teams=K if zones is not None else None)
                source=ChainState.initial(partition=p,energy=0.,beta=0.)
        except (ProposalRejected,RuntimeError) as exc:
            if isinstance(exc,ProposalRejected) or 'no feasible initial state' in str(exc):start['construction']+=1;continue
            raise
        for it in range(500 if london and args.init=="groups" else 12):
            try:state=draw(source)
            except ProposalRejected as exc:start[type(exc).__name__]+=1;continue
            why,info=validate(state)
            if not why:break
            start[why]+=1
            if london and args.init=="groups":
                source=state  # provisional construction only
                source.partition.parent=None
        else:continue
        break
    else:raise RuntimeError(f'No fully admissible start: {start}')
    if args.variant!='default':
        from falcomchain_experiments.ablation import variants
        variants.BUDGET_S=float('inf')  # run the explicit step count
        variants.patch(sys.modules[__name__],args.variant)
    set_seed(10000019+seed)
    random.seed(10000019+seed)
    rejects=Counter()
    rng=random.Random(7919*seed+1)
    scale=max(1,sum(info[2])/len(V))
    history=[]; snaps=[]; best=float('inf')
    order=sorted(V)
    def snapshot():
        p=state.partition
        f,h,_=info
        key=p.assignment.mapping
        return np.array([[f[key[v]],h[p.super_assignment[key[v]]],p.teams[key[v]]] for v in order],np.int32)
    initial=snapshot()
    initialized=time.perf_counter()-birth
    timings=[]
    for step in range(args.steps):
        entry=time.perf_counter()
        before=sum(rejects.values())
        state.partition.parent=None
        try:
            proposal=draw(state)
            why,proposed=validate(proposal)
            if why is None and args.anneal:
                delta=sum(proposed[2])-sum(info[2])
                if delta>0 and rng.random()>=math.exp(-step/args.steps*delta/scale):why='annealing'
            if why is None:state,info=proposal,proposed
            else:rejects[why]+=1
        except ProposalRejected as exc:rejects[type(exc).__name__]+=1
        f,h,(e1,e2)=info
        timings.append((time.perf_counter()-entry,int(sum(rejects.values())==before)))
        history.append((len(f),len(h),e1,e2))
        if step%args.save_every==0:snaps.append(snapshot())
        if e1+e2<best:best=e1+e2;winner=snapshot()
    hist=np.array(history)
    post=hist[args.steps//5:]
    report=dict(config=vars(args),initial_rejections=dict(start),rejections=dict(rejects),
                accepted=args.steps-sum(rejects.values()),postburn_mean=post.mean(axis=0).tolist(),
                mean_time=post[:,2].mean()/total,best_total=best,units=K,demand=total)
    print(json.dumps(report),flush=True)
    with open(args.output,'xb') as out:
        np.savez_compressed(out,metadata=json.dumps(report),ids=order,initial=initial,initialization_s=initialized,timings=timings,history=hist,assignments=snaps,best=winner)
if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('case',choices=['las','3x4','4x4','4x4mixed','4x6','100','400','1000','10000','50000'])
    ap.add_argument('output')
    ap.add_argument('--seed',type=int,default=1)
    ap.add_argument('--pct',type=int,choices=[15,25],default=15)
    ap.add_argument('--init',choices=['sectors','groups'],default='sectors')
    ap.add_argument('--uniform',action='store_true')
    ap.add_argument('--anneal',action='store_true')
    ap.add_argument('--steps',type=int,default=100)
    ap.add_argument('--save-every',type=int,default=40)
    ap.add_argument('--budget',type=int)
    ap.add_argument('--starts',type=int,default=12)
    ap.add_argument('--density',type=float,default=1.5)
    ap.add_argument('--workload',type=int)
    ap.add_argument('--variant',choices=['default','scaled','global','nocount','noresid'],default='default')
    a=ap.parse_args()
    if a.steps<1 or a.save_every<1 or a.starts<1:ap.error('positive counts required')
    if Path(a.output).exists():ap.error('output exists')
    if a.case=='las' and (a.workload or a.density!=1.5):ap.error('grid-only option')
    if a.case!='las' and (a.uniform or a.init=='groups'):ap.error('LAS-only option')
    if 'x' in a.case and (a.variant!='default' or a.pct!=15 or a.workload or a.density!=1.5):
        ap.error("use the documented small-grid inputs")
    if a.workload is not None and a.workload<=0 or a.density<=0 or a.budget is not None and a.budget<1:
        ap.error("positive parameters required")
    run(a)
