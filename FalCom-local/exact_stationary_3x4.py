from __future__ import annotations
import itertools, math, json, time
from pathlib import Path
from collections import defaultdict, Counter
from functools import lru_cache
import numpy as np
import networkx as nx
from scipy.linalg import eig

ROWS,COLS=3,4
UNIT=3
C_MAX=2
C_MIN_SUPER,C_MAX_SUPER=2,4
KAPPA=2
M=200
CANDS=frozenset({0,3,6,9})
ALL=frozenset(range(ROWS*COLS))
G=nx.grid_2d_graph(ROWS,COLS)
G=nx.relabel_nodes(G,{(r,c):r*COLS+c for r in range(ROWS) for c in range(COLS)})

# ---------- exact feasible level-1 enumeration ----------
def connected_sets(size):
    out=[]
    for combo in itertools.combinations(sorted(G.nodes),size):
        s=frozenset(combo)
        if nx.is_connected(G.subgraph(s)):
            out.append(s)
    return out
PIECES=[s for c in range(1,C_MAX+1) for s in connected_sets(UNIT*c) if s & CANDS]
BY_NODE={n:[s for s in PIECES if n in s] for n in G.nodes}

def enum_l1():
    states=set()
    def rec(uncovered,chosen):
        if not uncovered:
            states.add(frozenset(chosen)); return
        n=min(uncovered)
        for s in BY_NODE[n]:
            if s <= uncovered:
                rec(uncovered-s, chosen+(s,))
    rec(ALL,tuple())
    return sorted(states,key=lambda st:tuple(sorted(tuple(sorted(d)) for d in st)))

# exact level2 feasibility just for filtering, as experiment does
def enum_l2(state):
    districts=sorted(state,key=lambda d:tuple(sorted(d)))
    units={d:len(d)//UNIT for d in districts}
    adj={d:{e for e in districts if e!=d and any(G.has_edge(u,v) for u in d for v in e)} for d in districts}
    def ok(block):
        u=sum(units[d] for d in block)
        if len(block)<KAPPA or not(C_MIN_SUPER<=u<=C_MAX_SUPER): return False
        H=nx.Graph(); H.add_nodes_from(block)
        for d in block:
            for e in adj[d]:
                if e in block: H.add_edge(d,e)
        return nx.is_connected(H)
    res=set()
    def rec(rem,blocks):
        if not rem:
            res.add(frozenset(frozenset(b) for b in blocks)); return
        first=rem[0]; rest=rem[1:]
        for k in range(len(rest)+1):
            for others in itertools.combinations(rest,k):
                b=(first,)+others
                if ok(b): rec([d for d in rest if d not in others],blocks+(b,))
    rec(districts,tuple())
    return res

# ---------- spanning trees / rooted subtree helpers ----------
def edgekey(H):
    return (tuple(sorted(H.nodes)),tuple(sorted(tuple(sorted(e)) for e in H.edges)))

TREE_CACHE={}
def spanning_trees(H):
    k=edgekey(H)
    if k in TREE_CACHE:return TREE_CACHE[k]
    if H.number_of_nodes()==1:
        trees=[nx.Graph(H)]
    else:
        trees=[]
        for T in nx.SpanningTreeIterator(nx.Graph(H)):
            # keep only bare structure; attrs irrelevant
            trees.append(T)
    TREE_CACHE[k]=trees
    return trees

def rooted_subtrees(T,root):
    succ={a:list(b) for a,b in nx.bfs_successors(T,root)}
    sub={}
    def dfs(u):
        s={u}
        for v in succ.get(u,[]): s.update(dfs(v))
        sub[u]=frozenset(s); return s
    dfs(root)
    return sub

# ---------- one-attempt base cut distribution ----------
@lru_cache(maxsize=None)
def base_attempt(nodes: frozenset, nteams:int, two_sided:bool):
    H=G.subgraph(nodes).copy()
    trees=spanning_trees(H)
    out=defaultdict(float); fail=0.0
    pt=1.0/len(trees)
    for T in trees:
        intern=[n for n in T.nodes if T.degree(n)>1]
        roots=intern if intern else list(T.nodes)
        pr=pt/len(roots)
        for root in roots:
            sub=rooted_subtrees(T,root)
            totcand=len(nodes & CANDS)
            cuts=[]
            if two_sided:
                remarkable={u for u,S in sub.items() if 0 < len(S&CANDS) < totcand}
                remarkable.add(root)
                for u in remarkable:
                    S=sub[u]; popn=len(S); sc=len(S&CANDS)
                    for c in range(1,min(C_MAX,nteams)+1):
                        if popn != UNIT*c: continue
                        if u==root:
                            if c!=nteams: continue
                            if sc>0: cuts.append((S,c))
                        else:
                            C=nodes-S
                            if len(C)==UNIT*(nteams-c) and (nteams-c)>0 and sc>0 and len(C&CANDS)>0:
                                cuts.append((S,c))
            else:
                for u in T.nodes:
                    S=sub[u]; sc=len(S&CANDS); C=nodes-S; cc=len(C&CANDS)
                    for c in range(1,min(C_MAX,nteams)+1):
                        need=math.ceil((nteams-c)/C_MAX) if nteams-c>0 else 0
                        if u!=root and len(S)==UNIT*c and sc>0 and cc>0 and cc>=need:
                            cuts.append((S,c))
                        elif len(C)==UNIT*c and cc>0 and sc>=need:
                            cuts.append((C,c))
            if cuts:
                pc=pr/len(cuts)
                for o in cuts: out[o]+=pc
            else:
                fail+=pr
    # floating cleanup
    return dict(out),fail

def retry_dist(out,fail,M=M):
    if fail>=1-1e-15:
        return {},1.0
    succ=1-fail
    sf=1-fail**M
    return {o:p/succ*sf for o,p in out.items()}, fail**M

@lru_cache(maxsize=None)
def base_recursive(nodes:frozenset,nteams:int):
    # Returns (successful partition distribution, failure prob)
    if nteams==0:
        return ({frozenset():1.0} if not nodes else {}), (0.0 if not nodes else 1.0)
    two=nteams<=C_MAX
    a,f=base_attempt(nodes,nteams,two)
    cuts,fr=retry_dist(a,f)
    dist=defaultdict(float); fail=fr
    for (S,c),p in cuts.items():
        rest=nodes-S
        subd,subf=base_recursive(rest,nteams-c)
        fail += p*subf
        for parts,q in subd.items():
            dist[frozenset(set(parts)|{S})]+=p*q
    # normalize tiny errors
    return dict(dist),fail

# ---------- supergraph one-attempt and recursive distribution ----------
def super_graph(state):
    ds=tuple(sorted(state,key=lambda d:tuple(sorted(d))))
    H=nx.Graph(); H.add_nodes_from(range(len(ds)))
    for i,d in enumerate(ds):
        H.nodes[i]['teams']=len(d)//UNIT
        H.nodes[i]['district']=d
    for i in range(len(ds)):
        for j in range(i+1,len(ds)):
            if any(G.has_edge(u,v) for u in ds[i] for v in ds[j]): H.add_edge(i,j)
    return ds,H

SUPER_ATTEMPT_CACHE={}
def super_attempt(state_key, nodes:frozenset, nteams:int):
    # state_key is canonical tuple of district tuples; nodes are indices into state_key
    key=(state_key,nodes,nteams)
    if key in SUPER_ATTEMPT_CACHE:return SUPER_ATTEMPT_CACHE[key]
    ds=[frozenset(x) for x in state_key]
    H=nx.Graph(); H.add_nodes_from(nodes)
    for i in nodes:H.nodes[i]['teams']=len(ds[i])//UNIT
    for i in nodes:
        for j in nodes:
            if i<j and any(G.has_edge(u,v) for u in ds[i] for v in ds[j]): H.add_edge(i,j)
    if len(nodes)>1 and not nx.is_connected(H):
        raise RuntimeError('super residual disconnected')
    trees=spanning_trees(H); out=defaultdict(float); fail=0.0; pt=1/len(trees)
    for T in trees:
        intern=[n for n in T.nodes if T.degree(n)>1]
        roots=intern if intern else list(T.nodes)
        pr=pt/len(roots)
        for root in roots:
            sub=rooted_subtrees(T,root)
            cuts=[]
            # always two-sided in 3x4 because total <= cmaxsuper=4
            for u in T.nodes:
                S=sub[u]; teams=sum(H.nodes[x]['teams'] for x in S)
                leaf=len(S); comp=len(nodes)-leaf
                if teams<C_MIN_SUPER: continue
                if leaf<KAPPA: continue
                if u!=root and comp<KAPPA: continue
                # exact workload means balance both sides automatic if capacities match; root allowed.
                if u==root or (nteams-teams)>=0:
                    cuts.append((S,teams))
            if cuts:
                pc=pr/len(cuts)
                for o in cuts:out[o]+=pc
            else:fail+=pr
    SUPER_ATTEMPT_CACHE[key]=(dict(out),fail)
    return dict(out),fail

SUPER_REC_CACHE={}
def super_recursive(state):
    state_key=tuple(sorted((tuple(sorted(d)) for d in state)))
    ds=[frozenset(x) for x in state_key]
    nodes=frozenset(range(len(ds))); nteams=sum(len(d)//UNIT for d in ds)
    def rec(nodes,nteams):
        k=(state_key,nodes,nteams)
        if k in SUPER_REC_CACHE:return SUPER_REC_CACHE[k]
        if nteams==0:
            ans=({frozenset():1.0} if not nodes else {}),(0.0 if not nodes else 1.0)
            SUPER_REC_CACHE[k]=ans; return ans
        a,f=super_attempt(state_key,nodes,nteams)
        cuts,fr=retry_dist(a,f)
        dist=defaultdict(float); fail=fr
        for (S,c),p in cuts.items():
            subd,subf=rec(nodes-S,nteams-c)
            fail+=p*subf
            block=frozenset(ds[i] for i in S)
            for blocks,q in subd.items(): dist[frozenset(set(blocks)|{block})]+=p*q
        ans=(dict(dist),fail); SUPER_REC_CACHE[k]=ans; return ans
    return rec(nodes,nteams)

# ---------- full proposal transition ----------
def statekey(st): return frozenset(frozenset(d) for d in st)

def proposal_dist(state):
    sd,sfail=super_recursive(state)
    out=defaultdict(float); out[state]+=sfail
    for blocks,pb in sd.items():
        blocks=list(blocks)
        for block in blocks:
            p=pb/len(blocks)
            merged=frozenset().union(*block)
            teams=sum(len(d)//UNIT for d in block)
            bd,bfail=base_recursive(merged,teams)
            out[state]+=p*bfail
            outside=set(state)-set(block)
            for newparts,q in bd.items():
                if len(newparts)<KAPPA:
                    out[state]+=p*q
                else:
                    ns=frozenset(outside|set(newparts))
                    out[ns]+=p*q
    return dict(out)

def st_weight(state):
    w=1
    for d in state:
        L=nx.laplacian_matrix(G.subgraph(d)).toarray().astype(float)
        w*=round(abs(np.linalg.det(L[1:,1:]))) if len(d)>1 else 1
    return w

def main():
    t=time.time(); allstates=enum_l1(); l2={s:enum_l2(s) for s in allstates}; states=[s for s in allstates if l2[s]]
    print('states',len(states),'joint',sum(len(l2[s]) for s in states),'time',time.time()-t,flush=True)
    idx={s:i for i,s in enumerate(states)}; n=len(states)
    P=np.zeros((n,n))
    for i,s in enumerate(states):
        d=proposal_dist(s)
        missing=[x for x in d if x not in idx]
        if missing:
            print('MISSING',i,len(missing),missing[:1]); raise SystemExit(2)
        for x,p in d.items():P[i,idx[x]]+=p
        if abs(P[i].sum()-1)>1e-9: print('bad rowsum',i,P[i].sum())
        if i%10==0: print('row',i,'diag',P[i,i],'nz',(P[i]>1e-14).sum(),'trees cached',len(TREE_CACHE),flush=True)
    print('kernel time',time.time()-t)
    print('rowsum err',np.max(np.abs(P.sum(1)-1)))
    A=(P.T-np.eye(n)); A[-1,:]=1
    b=np.zeros(n); b[-1]=1
    pi=np.linalg.solve(A,b)
    print('pi min max',pi.min(),pi.max(),'sum',pi.sum(),'resid',np.max(np.abs(pi@P-pi)))
    H=nx.DiGraph(); H.add_nodes_from(range(n))
    for i in range(n):
        for j in np.where(P[i]>1e-14)[0]:H.add_edge(i,j)
    scc=list(nx.strongly_connected_components(H)); closed=[]
    for C in scc:
        if all((v in C) for u in C for v in H.successors(u)):
            closed.append(C)
    print('SCC sizes',sorted([len(c) for c in scc],reverse=True)[:10],'closed',[(len(c)) for c in closed])
    unif=np.ones(n)/n
    wt=np.array([st_weight(s) for s in states],float); tree=wt/wt.sum()
    tvu=.5*np.abs(pi-unif).sum(); tvt=.5*np.abs(pi-tree).sum()
    print('TV exact uniform',tvu,'tree',tvt,'max/min',pi.max()/pi.min())
    patterns=defaultdict(float)
    for s,p in zip(states,pi):patterns[tuple(sorted(len(d) for d in s))]+=p
    print('patterns',dict(patterns))
    acc=1-np.dot(pi,np.diag(P)) # not equal acceptance if accepted identity possible? proposal identity may be accepted; empirical rejection only exceptions, so diagonal includes accepted identity. compute explicit rejection below impossible from P.
    print('1-stationary diagonal movement',acc)

    # Direct numerical check: simulate the enumerated transition matrix itself.
    starts={'first':0,'middle':n//2,'last':n-1}
    seeds={'first':1337,'middle':4242,'last':7331}
    direct_tv={}
    pooled_counts=np.zeros(n,dtype=np.int64)
    nsteps=200_000
    for name,x0 in starts.items():
        rng=np.random.default_rng(seeds[name]); x=x0
        counts=np.zeros(n,dtype=np.int64)
        for _ in range(nsteps):
            x=int(rng.choice(n,p=P[x])); counts[x]+=1
        emp=counts/counts.sum(); pooled_counts+=counts
        direct_tv[name]=float(0.5*np.abs(emp-pi).sum())
    pooled_emp=pooled_counts/pooled_counts.sum()
    direct_pooled=float(0.5*np.abs(pooled_emp-pi).sum())
    print('direct kernel TV to pi',direct_tv,'pooled',direct_pooled)

    data={
      'states':n,'joint':sum(len(l2[s]) for s in states),
      'row_sum_error':float(np.max(np.abs(P.sum(1)-1))),
      'stationary_residual':float(np.max(np.abs(pi@P-pi))),
      'scc_sizes':sorted([len(c) for c in scc],reverse=True),'closed_scc_sizes':[len(c) for c in closed],
      'tv_exact_uniform':float(tvu),'tv_exact_tree':float(tvt),'max_over_min_exact':float(pi.max()/pi.min()),
      'pattern_mass_exact':{str(k):float(v) for k,v in patterns.items()},
      'direct_kernel_simulation':{'steps_per_chain':nsteps,'seeds':seeds,'tv_to_pi':direct_tv,'pooled_tv_to_pi':direct_pooled},
      'pi':pi.tolist(),'P':P.tolist(),
      'state_keys':[[sorted(list(d)) for d in sorted(s,key=lambda x:tuple(sorted(x)))] for s in states]
    }
    out=Path(__file__).resolve().parent
    with open(out/'exact_stationary_3x4_results.json','w') as f: json.dump(data,f,indent=2)
    np.save(out/'P_3x4.npy',P); np.save(out/'pi_3x4.npy',pi)

if __name__=='__main__':main()
