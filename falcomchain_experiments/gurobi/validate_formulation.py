"""
Does the program have the feasible set it is meant to have?

On an instance small enough to list, this script compares three independent
descriptions of each feasible set of ``feasible_sets.py``:

1. **enumeration**: every two-level plan is built from connected sets by exact
   cover and kept if it satisfies the rules (windows, coverage, candidate
   sites, capacities, kappa, contiguity at both levels);
2. **program**: every integer solution of the program of ``solve_milp.py`` is
   listed with Gurobi's solution pool (``PoolSearchMode = 2``) and projected
   onto its plan (districts with capacities, and their grouping);
3. **checker**: ``feasible_sets.check`` is applied to every plan of (1) and (2).

The feasible sets coincide when (1) and (2) are the same set of plans and (3)
accepts all of them. The script also solves the program with the median
objective and compares the optimum with the minimum of the objective over the
enumerated plans, and it counts the facility placements of every plan to
check that the pool lists all of them (one integer solution for each choice
of a site in every district and every superdistrict).

The default instance is the 4 x 4 grid with mixed demand of the enumeration
experiment (``validation/enumeration_nonuniform.py``, instance ``4x4``), whose
state space the paper lists independently: 3,087 level-1 states.

    python validate_formulation.py                 # both feasible sets
    python validate_formulation.py --instance 3x4  # three units: the capacity mix (1, 2) is forced
    python validate_formulation.py --instance 3x6  # six units: plans with three superdistricts

The model has about 700 variables and 1,300 constraints, so the size-limited
licence that ships with ``pip install gurobipy`` is enough.
"""
from __future__ import annotations

import argparse
import itertools
import json
import sys
import time
from pathlib import Path

import networkx as nx
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import feasible_sets as fs  # noqa: E402

INSTANCES = {
    # the mixed-demand instance of the enumeration experiment of the paper
    "4x4": dict(rows=4, cols=4, w=400, units=4, c_max=2, c_super=(2, 4), kappa=2, demand_seed=7,
                candidates=[(0, 0), (0, 3), (3, 0), (3, 3), (1, 2)]),
    # a second instance with three capacity units, so that the capacity mix (1, 2) is forced
    "3x4": dict(rows=3, cols=4, w=400, units=3, c_max=2, c_super=(2, 3), kappa=2, demand_seed=11,
                candidates=[(0, 0), (0, 3), (2, 0), (2, 3), (1, 1)]),
    # six capacity units and c2 in [2, 3]: plans with two superdistricts (3 + 3) and with three (2 + 2 + 2)
    "3x6": dict(rows=3, cols=6, w=300, units=6, c_max=2, c_super=(2, 3), kappa=2, demand_seed=5,
                candidates=[(0, 0), (0, 3), (0, 5), (2, 1), (2, 3), (2, 5)]),
}
EPS = "0.15"


def build_graph(spec) -> nx.Graph:
    """Grid with integer demands in 80..120 adjusted to sum to units * w (as in the enumeration experiment)."""
    rows, cols = spec["rows"], spec["cols"]
    rng = np.random.default_rng(spec["demand_seed"])
    n = rows * cols
    demand = rng.integers(80, 121, size=n).astype(int)
    target = int(spec["units"] * spec["w"])
    i = 0
    while demand.sum() != target:
        step = 1 if demand.sum() < target else -1
        if 80 <= demand[i % n] + step <= 120:
            demand[i % n] += step
        i += 1
    g = nx.grid_2d_graph(rows, cols)
    g = nx.relabel_nodes(g, {(r, c): r * cols + c for (r, c) in list(g.nodes)})
    cand = {r * cols + c for (r, c) in spec["candidates"]}
    for v in g.nodes:
        r, c = divmod(v, cols)
        g.nodes[v].update(demand=int(demand[v]), area=1.0, C_X=c, C_Y=r,
                          candidate=1 if v in cand else 0, super_candidate=1 if v in cand else 0)
    return g


def make_instance(name: str) -> fs.Instance:
    spec = INSTANCES[name]
    g = build_graph(spec)
    params = fs.Params(centre=fs.frac(spec["w"]), k=spec["units"], eps1=fs.frac(EPS), eps2=fs.frac(EPS),
                       c1_min=1, c1_max=spec["c_max"], c2_min=spec["c_super"][0], c2_max=spec["c_super"][1],
                       kappa=spec["kappa"])
    return fs.make_instance(g, params, name)


# --------------------------------------------------------------------------
# 1. Enumeration from the rules
# --------------------------------------------------------------------------

def connected_sets_upto(g, demand, max_demand):
    seen = set()
    frontier = [frozenset([v]) for v in g.nodes]
    seen.update(frontier)
    while frontier:
        nxt = []
        for s in frontier:
            d = sum(demand[v] for v in s)
            for v in s:
                for u in g.neighbors(v):
                    if u in s or d + demand[u] > max_demand:
                        continue
                    t = s | {u}
                    if t not in seen:
                        seen.add(t)
                        nxt.append(t)
        frontier = nxt
    return seen


def enumerate_plans(inst: fs.Instance, feasible_set: str):
    """All plans of the feasible set as keys ``(level-1 districts with capacities, grouping)``."""
    p, g = inst.params, inst.graph
    caps1 = range(p.c1_min, p.c1_max + 1)
    win1 = {c: fs.window(p, 1, c, feasible_set) for c in caps1}
    pieces = []                                   # (node set, capacity): one entry per admissible capacity
    for s in connected_sets_upto(g, inst.demand, max(hi for _, hi in win1.values())):
        if not (s & inst.F1):
            continue
        d = sum(inst.demand[v] for v in s)
        for c in caps1:
            if win1[c][0] <= d <= win1[c][1]:
                pieces.append((s, c))
    by_node = {v: [pc for pc in pieces if v in pc[0]] for v in g.nodes}
    level1 = []

    def rec(uncovered, chosen, cap):
        if cap > p.k:
            return
        if not uncovered:
            if fs.coverage_ok(p, cap, feasible_set):
                level1.append(tuple(chosen))
            return
        v = min(uncovered)
        for s, c in by_node[v]:
            if s <= uncovered:
                rec(uncovered - s, chosen + [(s, c)], cap + c)

    rec(frozenset(g.nodes), [], 0)

    def groupings(state):
        districts = list(state)
        adj = {i: {j for j in range(len(districts)) if j != i and any(
            g.has_edge(u, v) for u in districts[i][0] for v in districts[j][0])} for i in range(len(districts))}

        def ok(block):
            cap = sum(districts[i][1] for i in block)
            if len(block) < p.kappa or not (p.c2_min <= cap <= p.c2_max):
                return False
            nodes = frozenset().union(*(districts[i][0] for i in block))
            if not (nodes & inst.F2):
                return False
            dem = sum(inst.demand[v] for v in nodes)
            lo, hi = fs.window(p, 2, cap, feasible_set)
            if not (lo <= dem <= hi):
                return False
            seen, stack = {block[0]}, [block[0]]
            while stack:
                i = stack.pop()
                for j in adj[i]:
                    if j in block and j not in seen:
                        seen.add(j)
                        stack.append(j)
            return len(seen) == len(block)

        out = []

        def rec2(remaining, blocks):
            if not remaining:
                out.append(frozenset(frozenset().union(*(districts[i][0] for i in b)) for b in blocks))
                return
            first, rest = remaining[0], remaining[1:]
            for n in range(len(rest) + 1):
                for others in itertools.combinations(rest, n):
                    block = [first, *others]
                    if ok(block):
                        rec2([i for i in rest if i not in others], blocks + [block])

        rec2(list(range(len(districts))), [])
        return out

    plans = set()
    n_level1 = 0
    for state in level1:
        gs = groupings(state)
        if gs:
            n_level1 += 1
        for grouping in gs:
            plans.add((frozenset(state), grouping))
    return plans, n_level1


def plan_of_key(inst: fs.Instance, key) -> fs.Plan:
    level1, supers = key
    parts = {n: s for n, (s, _c) in enumerate(sorted(level1, key=lambda sc: min(sc[0])))}
    caps = {n: c for n, (_s, c) in enumerate(sorted(level1, key=lambda sc: min(sc[0])))}
    grouping = {n: next(k for k, block in enumerate(sorted(supers, key=min)) if s <= block) for n, s in parts.items()}
    return fs.plan_from_parts(inst, parts, caps, grouping)


def placements(inst: fs.Instance, key) -> int:
    """Number of facility placements of a plan: one site per district and per superdistrict."""
    level1, supers = key
    n = 1
    for s, _c in level1:
        n *= len(s & inst.F1)
    for block in supers:
        n *= len(block & inst.F2)
    return n


# --------------------------------------------------------------------------
# 2. The program
# --------------------------------------------------------------------------

def program(inst: fs.Instance, feasible_set: str, objective: str):
    import solve_milp
    p = inst.params
    return solve_milp.build_model(
        inst.graph, w=int(p.centre), demand_target=int(p.centre), eps_l1=float(p.eps1), eps_l2=float(p.eps2),
        c_max_l1=p.c1_max, c_max_l2=p.c2_max, c_min_l1=p.c1_min, c_min_l2=p.c2_min, min_l1_per_l2=p.kappa,
        objective=objective, contiguity="shir", threads=1, feasible_set=feasible_set,
        aggregation="on", contiguity_l2="shir", quiet=True)


def pool_plans(inst: fs.Instance, feasible_set: str):
    """Every integer solution of the program, projected onto its plan."""
    from gurobipy import GRB
    m = program(inst, feasible_set, "feasibility")
    m.Params.PoolSearchMode = 2
    m.Params.PoolSolutions = 2_000_000_000
    m.Params.PoolGap = 0.0
    m.Params.MIPGap = 0.0
    m.Params.TimeLimit = 3600
    m.optimize()
    if m.Status != GRB.OPTIMAL:
        raise RuntimeError(f"pool search ended with status {m.Status}")
    plans, n_solutions, bad = {}, m.SolCount, 0
    nodes, F1, F2 = m._nodes, m._F1, m._F2
    for n in range(m.SolCount):
        m.Params.SolutionNumber = n
        x1 = {i: next(j for j in F1 if m._x1[i, j].Xn > 0.5) for i in nodes}
        x2 = {i: next(j for j in F2 if m._x2[i, j].Xn > 0.5) for i in nodes}
        c1 = {j: int(round(m._c1[j].Xn)) for j in F1 if m._y1[j].Xn > 0.5}
        c2 = {j: int(round(m._c2[j].Xn)) for j in F2 if m._y2[j].Xn > 0.5}
        plan = fs.Plan(x1=x1, c1=c1, x2=x2, c2=c2)
        if fs.check(inst, plan, feasible_set):
            bad += 1
        plans[plan.key()] = plans.get(plan.key(), 0) + 1
    return plans, n_solutions, bad, m.NumVars, m.NumConstrs


def optimum(inst: fs.Instance, feasible_set: str):
    from gurobipy import GRB
    m = program(inst, feasible_set, "median")
    m.Params.MIPGap = 0.0
    m.optimize()
    if m.Status != GRB.OPTIMAL:
        raise RuntimeError(f"solve ended with status {m.Status}")
    return float(m.ObjVal), m


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--instance", choices=sorted(INSTANCES), default="4x4")
    ap.add_argument("--sets", nargs="+", choices=list(fs.FEASIBLE_SETS), default=list(fs.FEASIBLE_SETS))
    ap.add_argument("--export-mps", action="store_true",
                    help="also write the median program of each set to validation_<instance>_<set>.mps")
    ap.add_argument("--out", default=str(HERE / "results_sparse"))
    a = ap.parse_args()
    inst = make_instance(a.instance)
    report = {"instance": a.instance, "spec": {k: v for k, v in INSTANCES[a.instance].items()},
              "demand": [int(inst.demand[v]) for v in sorted(inst.graph.nodes)], "sets": {}}
    ok_all = True
    for feasible_set in a.sets:
        t0 = time.perf_counter()
        enum, n_level1 = enumerate_plans(inst, feasible_set)
        t_enum = time.perf_counter() - t0
        rejected = sum(1 for key in enum if fs.check(inst, plan_of_key(inst, key), feasible_set))
        t0 = time.perf_counter()
        pool, n_solutions, pool_rejected, n_vars, n_cons = pool_plans(inst, feasible_set)
        t_pool = time.perf_counter() - t0
        expected_solutions = sum(placements(inst, key) for key in enum)
        wrong_multiplicity = sum(1 for key, n in pool.items() if key in enum and n != placements(inst, key))
        values = {key: float(sum(fs.best_objective(inst, plan_of_key(inst, key)))) for key in enum}
        enum_min = min(values.values()) if values else None
        opt, m = optimum(inst, feasible_set)
        if a.export_mps:
            m.write(str(Path(a.out) / f"validation_{a.instance}_{feasible_set}.mps"))
        row = {
            "plans_enumerated": len(enum), "level1_states_enumerated": n_level1,
            "plans_of_program": len(pool), "integer_solutions_of_program": n_solutions,
            "integer_solutions_expected": expected_solutions,
            "in_enumeration_not_in_program": len(set(enum) - set(pool)),
            "in_program_not_in_enumeration": len(set(pool) - set(enum)),
            "enumerated_plans_rejected_by_checker": rejected,
            "program_solutions_rejected_by_checker": pool_rejected,
            "plans_with_wrong_number_of_placements": wrong_multiplicity,
            "optimum_of_program": opt, "minimum_over_enumeration": enum_min,
            "variables": n_vars, "constraints": n_cons,
            "seconds_enumeration": round(t_enum, 1), "seconds_pool": round(t_pool, 1),
        }
        row["coincide"] = bool(
            row["in_enumeration_not_in_program"] == 0 and row["in_program_not_in_enumeration"] == 0
            and rejected == 0 and pool_rejected == 0 and wrong_multiplicity == 0
            and n_solutions == expected_solutions and enum_min is not None and abs(opt - enum_min) < 1e-6)
        ok_all &= row["coincide"]
        report["sets"][feasible_set] = row
        print(f"{a.instance} / {feasible_set}: {json.dumps(row)}", flush=True)
    # the model with full coverage is contained in the state space when both use the same centre
    if set(a.sets) == set(fs.FEASIBLE_SETS):
        model, _ = enumerate_plans(inst, "model")
        space, _ = enumerate_plans(inst, "state-space")
        full = {key for key in model if sum(c for _s, c in key[0]) == inst.params.k}
        report["model_plans_with_full_coverage"] = len(full)
        report["of_which_in_state_space"] = len(full & space)
        print(f"model plans with full coverage: {len(full)}, of which in the state space: {len(full & space)}")
        ok_all &= full <= space
    report["all_checks_pass"] = bool(ok_all)
    out = Path(a.out) / f"validate_formulation_{a.instance}.json"
    out.write_text(json.dumps(report, indent=2))
    print(f"{'PASS' if ok_all else 'FAIL'}: wrote {out}")
    return 0 if ok_all else 1


if __name__ == "__main__":
    raise SystemExit(main())
