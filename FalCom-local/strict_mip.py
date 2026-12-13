"""Intersection for all seven small formulation checks and the two grid MIPs.
Usage: python strict_mip.py REPO [--solve 100|400|4x4|...] .
Enumeration mode requires no commercial solver.
"""
import argparse,sys
from pathlib import Path
arg=argparse.ArgumentParser()
arg.add_argument('repo',type=Path)
arg.add_argument('--solve')
args=arg.parse_args()
sys.path.insert(0,str(args.repo.resolve()/'falcomchain_experiments/gurobi'))
import feasible_sets as fs
import validate_formulation as vf

def solve(inst):
    import gurobipy as gp
    p=inst.params
    # Starts from the full effective program with equality coverage, aggregation,
    # kappa, both sets of connectivity flows, anchors and both effective windows.
    m=vf.program(inst,'state-space','median')
    if m._aggregation!='on' or m._contiguity_l2!='shir' or m._coverage!='==':
        raise ValueError("Incomplete program")
    for level,F,x,c in [(1,m._F1,m._x1,m._c1),(2,m._F2,m._x2,m._c2)]:
        lo,hi=fs.window(p,level,1,'model')
        for j in F:
            load=gp.quicksum(float(inst.demand[i])*x[i,j] for i in inst.graph)
            m.addConstr(load*lo.denominator >= lo.numerator*c[j],f'nominalLow{level}[{j}]')
            m.addConstr(load*hi.denominator <= hi.numerator*c[j],f'nominalHigh{level}[{j}]')
    m.Params.MIPGap=1e-6
    m.optimize()
    if m.Status!=gp.GRB.OPTIMAL:raise RuntimeError(f'Solver status {m.Status}')
    def integer(v):
        if abs(v.X-round(v.X))>1e-5:raise ArithmeticError(v.X)
        return round(v.X)
    def assignments(x,F):
        ans={}
        for i in inst.graph:
            j,=[j for j in F if integer(x[i,j])]
            ans[i]=j
        return ans
    def caps(c):
        return {j:integer(v) for j,v in c.items() if integer(v)}
    plan=fs.Plan(assignments(m._x1,m._F1),caps(m._c1),assignments(m._x2,m._F2),caps(m._c2))
    for kind in ['model','state-space']:
        issues=fs.check(inst,plan,kind)
        if issues:raise ValueError(issues)
    if abs(float(sum(fs.objective(inst,plan)))-m.ObjVal)>1e-4:raise ArithmeticError('score')
    print(inst.name,'both passed',m.ObjVal,'bound',m.ObjBound,'relative gap',m.MIPGap)
if args.solve:
    solve(fs.load_grid_instance(args.solve)[0] if args.solve in ('100','400') else vf.make_instance(args.solve))
else:
    for name in vf.INSTANCES:
        inst=vf.make_instance(name)
        A,_=vf.enumerate_plans(inst,'model')
        B,_=vf.enumerate_plans(inst,'state-space')
        pool=A&B
        best=float('inf')
        for key in A|B:
            plan=vf.plan_of_key(inst,key)
            assert (not fs.check(inst,plan,'model'))==(key in A)
            assert (not fs.check(inst,plan,'state-space'))==(key in B)
            if key in pool:best=min(best,sum(fs.objective(inst,plan)))
        print(name,'nominal',len(A),'outer',len(B),'both',len(pool),'best',best,flush=True)
