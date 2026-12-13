"""Independent exact integer audit of the small examples. No solver or package.
The 3x4 inputs come from the uploaded exact script. Other cases follow the
public validation_v2 and validation_nonuniform inputs. Nodes are row-major.
Counts are partitions with capacity assignments, before site placement.
"""
from functools import cache
from itertools import combinations
from math import prod
def audit(r,s,F,w,demand,max2=4):
    n=r*s
    U=(1<<n)-1
    C=sum(1<<i for i in F)
    K=sum(demand)//w
    assert sum(demand)==K*w
    adj=[sum(1<<j for j in range(n) if abs(i//s-j//s)+abs(i%s-j%s)==1) for i in range(n)]
    @cache
    def weight(x):
        return 0 if not x else demand[(x&-x).bit_length()-1]+weight(x&(x-1))
    @cache
    def con(x):
        todo=seen=x&-x
        while todo:
            low=todo&-todo
            todo^=low
            new=adj[low.bit_length()-1]&x&~seen
            todo|=new
            seen|=new
        return x!=0 and seen==x
    @cache
    def cost(x):
        return min(sum(demand[j]*(abs(i//s-j//s)+abs(i%s-j%s)) for j in range(n) if x>>j&1) for i in F if x>>i&1)
    def nominal(x,c):return 20*abs(weight(x)-w*c)<=3*c*w
    def outer(x,c):return 17*(40*c-3*(c+1))*w<=800*weight(x)<=23*(40*c+3*(c+1))*w
    def pairs(P):
        # K=4 permits one group of 4 or 2+2. K=6 requires 3+3 or 2+2+2.
        def rec(unused,left):
            if not unused:
                yield ()
                return
            for k in range(2,min(len(unused),max2)+1):
                for tail in combinations(unused[1:],k-1):
                    block=(unused[0],)+tail
                    c=sum(t[1] for t in block)
                    if c>max2 or left-c==1:continue
                    x=sum(t[0] for t in block)
                    if nominal(x,c) and con(x):
                        for rest in rec(tuple(t for t in unused if t not in block),left-c):
                            yield tuple(sorted((x,)+rest))
        yield from rec(tuple(sorted(P)),K)
    # Build connected sets rooted at each vertex by expanding their frontier.
    byroot=[[] for _ in range(n)]
    cells={1<<i for i in range(n)}
    for size in range(1,1+(2*w//100 if n==24 else min(n,11))):
        nxt=set()
        for x in cells:
            if x&C:
                for c in (1,2):
                    if (weight(x)==w*c if n==24 else outer(x,c)):
                        byroot[(x&-x).bit_length()-1].append((x,c))
            fringe=0
            for j in range(n):
                if x>>j&1:fringe|=adj[j]
            fringe&=~x
            while fringe:
                v=fringe&-fringe
                fringe-=v
                nxt.add(x|v)
        cells=nxt
    def plans(left,k):
        if left==0:
            if not k:yield frozenset()
            return
        if k<=0 or (left&C).bit_count()*2<k:return
        if n==24 and weight(left)!=k*w:return
        if k<=2 and (left&C) and con(left) and (weight(left)==k*w if n==24 else outer(left,k)):
            yield frozenset([(left,k)])
        if k>1:
            for x,c in byroot[(left&-left).bit_length()-1]:
                if c<k and x&left==x:
                    for rest in plans(left^x,k-c):
                        yield rest|{(x,c)}
    S={P:set(pairs(P)) for P in plans(U,K)}
    S={p:b for p,b in S.items() if b}
    print('Grid',r,s,'candidate indices',F,flush=True)
    for name,rule in [('nominal',nominal),('outer',outer),('exact',lambda x,c:weight(x)==w*c)]:
        if n==24 and name!='exact':continue
        filt=[P for P in S if all(rule(x,c) for x,c in P)]
        print(name,len(filt),sum(len(S[P]) for P in filt),flush=True)
    if len(set(demand))==1:return
    @cache
    def energy(P,B):return sum(cost(x) for x,c in P)+sum(cost(x) for x in B)
    allplans={(P,B) for P in S for B in S[P]}
    model={(P,B) for P,B in allplans if all(nominal(x,c) for x,c in P)}
    for name,pool in [('all',allplans),('model',model)]:
        print(name,'placements',sum(prod((x&C).bit_count() for x in list(B)+[u for u,c in P]) for P,B in pool),'optimum',min(energy(*t) for t in pool))
    # A re-cut can be supported by a spanning tree iff the two sides are connected.
    # Test the debt window with integer arithmetic multiplied by 20*k.
    result=[]
    for closed in [True,False]:
        @cache
        def outcomes(region,k):
            total=weight(region)
            def split(rem,l):
                debt=l*total-k*weight(rem)
                def allowed(x,c):
                    a=10*abs(2*k*weight(x)-c*(2*total-debt))
                    b=3*total-10*abs(debt)
                    return a<=b if closed else a<b
                if l<=2 and rem&C and allowed(rem,l):yield frozenset([(rem,l)])
                if l==1:return
                x=(rem-1)&rem
                while x:
                    y=rem^x
                    if x&C and y&C and con(x) and con(y):
                        for c in range(1,min(l,3)):
                            if 2*(y&C).bit_count()<l-c or not allowed(x,c):continue
                            if l<=2 and not allowed(y,l-c):continue
                            for rest in split(y,l-c):
                                yield rest|{(x,c)}
                    x=(x-1)&rem
            return {P for P in split(region,k) if len(P)>=2}
        # The whole graph is an eligible superdistrict from every outer state.
        reach=set(outcomes(U,K))
        joint={(P,(U,)) for P in reach}
        todo=list(reach)
        while todo:
            P=todo.pop()
            for B in S[P]:
                if len(B)==1:continue
                for block in B:
                    old=frozenset((x,c) for x,c in P if x&block)
                    for new in outcomes(block,sum(c for _,c in old)):
                        Q=(P-old)|new
                        assert B in S[Q]
                        joint.add((Q,B))
                        if Q not in reach:reach.add(Q);todo.append(Q)
        result.append((reach,joint))
        best=min(energy(*p) for p in joint)
        print('closed endpoints' if closed else 'strict endpoints',len(reach),len(joint),'also nominal',len(joint&model),'best',best,'outer better',sum(energy(*p)<best for p in allplans))
    return result
if __name__=='__main__':
    audit(3,4,[0,3,6,9],300,[100]*12)
    audit(4,4,[0,3,6,12,15],400,[100]*16)
    audit(4,4,[0,3,6,12,15],400,[114,101,104,112,99,107,110,85,80,88,87,112,114,80,97,110])
    audit(4,6,[0,3,5,8,15,18,20,23],400,[100]*24,3)
