"""
Does the program have the feasible set it is meant to have?

On an instance small enough to list, this script compares three independent
descriptions of each feasible set of ``feasible_sets.py``:

1. **enumeration**: every two-level plan is built from connected sets by exact
   cover and kept if it satisfies the rules (windows, coverage, candidate
   sites, capacities, kappa, contiguity at both levels). The windows and the
   coverage relation are written out in this file from the formulas of the
   paper (``paper_window``, ``paper_coverage``); the enumeration does not call
   the window code of ``feasible_sets.py``, which the program and the checker
   use, so an error there cannot cancel out;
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
state space the paper lists independently: 3,087 level-1 states. The other
instances exercise what that grid cannot:

    python validate_formulation.py                        # 4x4, both feasible sets
    python validate_formulation.py --instance 3x4         # three units: the capacity mix (1, 2) is forced
    python validate_formulation.py --instance 3x6         # six units: plans with three superdistricts
    python validate_formulation.py --instance 3x4-slack   # d < k w: the model admits plans with fewer units
    python validate_formulation.py --instance 3x4-centre  # state-space windows centred at d/k, not at w
    python validate_formulation.py --instance 3x4-eps     # eps^1 != eps^2
    python validate_formulation.py --instance 3x4-f2      # F^2 a strict subset of F^1
    python validate_formulation.py --all                  # every instance (about half an hour)

The model has about 700 variables and 1,300 constraints, so the size-limited
licence that ships with ``pip install gurobipy`` is enough.
"""
from __future__ import annotations

import argparse
import itertools
import json
import math
import sys
import time
from fractions import Fraction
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
    # total demand 1,200 with w = 350: k = ceil(d / w) = 4 and d < k w, so coverage can be slack in the model
    "3x4-slack": dict(rows=3, cols=4, w=350, total=1200, c_max=2, c_super=(2, 4), kappa=2, demand_seed=11,
                      candidates=[(0, 0), (0, 3), (2, 0), (2, 3), (1, 1)]),
    # the same with the state-space windows centred at d / k = 300 (as on London) while the model keeps w = 350
    "3x4-centre": dict(rows=3, cols=4, w=350, total=1200, centre=300, c_max=2, c_super=(2, 4), kappa=2,
                       demand_seed=11, candidates=[(0, 0), (0, 3), (2, 0), (2, 3), (1, 1)]),
    # unequal tolerances
    "3x4-eps": dict(rows=3, cols=4, w=400, units=3, c_max=2, c_super=(2, 3), kappa=2, demand_seed=11,
                    eps1="0.10", eps2="0.20", candidates=[(0, 0), (0, 3), (2, 0), (2, 3), (1, 1)]),
    # level-2 sites a strict subset of the level-1 sites
    "3x4-f2": dict(rows=3, cols=4, w=400, units=3, c_max=2, c_super=(2, 3), kappa=2, demand_seed=11,
                   candidates=[(0, 0), (0, 3), (2, 0), (2, 3), (1, 1)], super_candidates=[(0, 0), (2, 3)]),
}
EPS = "0.15"


def paper_window(p: fs.Params, level: int, c: int, feasible_set: str):
    """Demand window of a (super)district of capacity ``c``, as the paper states it.

    Written out here on purpose and not taken from ``feasible_sets.window``:
    the model has ``(1 -+ eps^l) w c`` at both levels (constraint (6)); the
    state space has ``(1 -+ eps^2) omega c`` at level 2 and
    ``(1 -+ eps^2) (1 -+ eps^1 (c+1)/(2c)) c omega`` at level 1 (the balance
    rule of the section "Constraint Rules and Feasibility").
    """
    c = Fraction(c)
    if feasible_set == "model":
        eps = p.eps1 if level == 1 else p.eps2
        return (1 - eps) * p.w * c, (1 + eps) * p.w * c
    if level == 2:
        return (1 - p.eps2) * p.centre * c, (1 + p.eps2) * p.centre * c
    g = p.eps1 * (c + 1) / (2 * c)
    return (1 - p.eps2) * (1 - g) * c * p.centre, (1 + p.eps2) * (1 + g) * c * p.centre


def paper_coverage(p: fs.Params, total_capacity: int, feasible_set: str) -> bool:
    """Constraint (5), ``sum c <= ceil(d/w)``, for the model; equality for the state space."""
    return total_capacity <= p.k if feasible_set == "model" else total_capacity == p.k


def window_code_agrees(p: fs.Params) -> bool:
    """``feasible_sets.window`` (linear form, used by the program and the checker) against the paper's formulas."""
    return all(fs.window(p, level, c, name) == paper_window(p, level, c, name)
               for name in fs.FEASIBLE_SETS for level in (1, 2) for c in range(1, 9))


def build_graph(spec) -> nx.Graph:
    """Grid with integer demands in 80..120 adjusted to sum to units * w (as in the enumeration experiment)."""
    rows, cols = spec["rows"], spec["cols"]
    rng = np.random.default_rng(spec["demand_seed"])
    n = rows * cols
    demand = rng.integers(80, 121, size=n).astype(int)
    target = int(spec.get("total", spec.get("units", 0) * spec["w"]))
    i = 0
    while demand.sum() != target:
        step = 1 if demand.sum() < target else -1
        if 80 <= demand[i % n] + step <= 120:
            demand[i % n] += step
        i += 1
    g = nx.grid_2d_graph(rows, cols)
    g = nx.relabel_nodes(g, {(r, c): r * cols + c for (r, c) in list(g.nodes)})
    cand = {r * cols + c for (r, c) in spec["candidates"]}
    cand2 = {r * cols + c for (r, c) in spec.get("super_candidates", spec["candidates"])}
    for v in g.nodes:
        r, c = divmod(v, cols)
        g.nodes[v].update(demand=int(demand[v]), area=1.0, C_X=c, C_Y=r,
                          candidate=1 if v in cand else 0, super_candidate=1 if v in cand2 else 0)
    return g


def make_instance(name: str) -> fs.Instance:
    spec = INSTANCES[name]
    g = build_graph(spec)
    total = sum(g.nodes[v]["demand"] for v in g.nodes)
    w = fs.frac(spec["w"])
    params = fs.Params(w=w, centre=fs.frac(spec.get("centre", spec["w"])), k=math.ceil(Fraction(total) / w),
                       eps1=fs.frac(spec.get("eps1", EPS)), eps2=fs.frac(spec.get("eps2", EPS)),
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
    win1 = {c: paper_window(p, 1, c, feasible_set) for c in caps1}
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
            if paper_coverage(p, cap, feasible_set):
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
            lo, hi = paper_window(p, 2, cap, feasible_set)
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
        inst.graph, w=int(p.w), demand_target=int(p.w), eps_l1=float(p.eps1), eps_l2=float(p.eps2),
        c_max_l1=p.c1_max, c_max_l2=p.c2_max, c_min_l1=p.c1_min, c_min_l2=p.c2_min, min_l1_per_l2=p.kappa,
        objective=objective, contiguity="shir", threads=1, feasible_set=feasible_set,
        centre=(None if p.centre == p.w else float(p.centre)),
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
    if m.Status in (GRB.INFEASIBLE, GRB.INF_OR_UNBD):
        return {}, 0, 0, m.NumVars, m.NumConstrs          # an empty feasible set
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
    if m.Status in (GRB.INFEASIBLE, GRB.INF_OR_UNBD):
        return None, m
    if m.Status != GRB.OPTIMAL:
        raise RuntimeError(f"solve ended with status {m.Status}")
    return float(m.ObjVal), m


def validate(name: str, sets, out_dir: Path, export_mps: bool = False) -> bool:
    inst = make_instance(name)
    p = inst.params
    report = {"instance": name, "spec": {k: v for k, v in INSTANCES[name].items()},
              "demand": [int(inst.demand[v]) for v in sorted(inst.graph.nodes)],
              "k": p.k, "w": float(p.w), "centre": float(p.centre), "eps1": float(p.eps1), "eps2": float(p.eps2),
              "level2_sites_are_level1_sites": inst.F2 == inst.F1,
              "window_code_agrees_with_paper_formulas": window_code_agrees(p), "sets": {}}
    ok_all = report["window_code_agrees_with_paper_formulas"]
    for feasible_set in sets:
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
        if export_mps:
            m.write(str(out_dir / f"validation_{name}_{feasible_set}.mps"))
        units = sorted({sum(c for _s, c in key[0]) for key in enum})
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
            "total_capacities_present": units,
            "superdistricts_per_plan": sorted({len(key[1]) for key in enum}),
            "variables": n_vars, "constraints": n_cons,
            "seconds_enumeration": round(t_enum, 1), "seconds_pool": round(t_pool, 1),
        }
        same_optimum = (opt is None and enum_min is None) or (
            opt is not None and enum_min is not None and abs(opt - enum_min) < 1e-6)
        row["coincide"] = bool(
            row["in_enumeration_not_in_program"] == 0 and row["in_program_not_in_enumeration"] == 0
            and rejected == 0 and pool_rejected == 0 and wrong_multiplicity == 0
            and n_solutions == expected_solutions and same_optimum)
        ok_all &= row["coincide"]
        report["sets"][feasible_set] = row
        print(f"{name} / {feasible_set}: {json.dumps(row)}", flush=True)
    # A solution of the model that uses the full coverage bound is a state when the two sets share the centre
    # and the tolerances are equal (the claim of the paper); otherwise the counts are reported, not required.
    if set(sets) == set(fs.FEASIBLE_SETS):
        model, _ = enumerate_plans(inst, "model")
        space, _ = enumerate_plans(inst, "state-space")
        full = {key for key in model if sum(c for _s, c in key[0]) == p.k}
        report["model_plans"] = len(model)
        report["model_plans_with_full_coverage"] = len(full)
        report["of_which_in_state_space"] = len(full & space)
        report["claim_applies"] = bool(p.centre == p.w and p.eps1 == p.eps2)
        print(f"model plans: {len(model)}, with full coverage: {len(full)}, of which in the state space: "
              f"{len(full & space)} (claim applies: {report['claim_applies']})")
        if report["claim_applies"]:
            ok_all &= full <= space
    report["all_checks_pass"] = bool(ok_all)
    out = out_dir / f"validate_formulation_{name}.json"
    out.write_text(json.dumps(report, indent=2))
    print(f"{'PASS' if ok_all else 'FAIL'}: wrote {out}", flush=True)
    return bool(ok_all)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--instance", choices=sorted(INSTANCES), default="4x4")
    ap.add_argument("--all", action="store_true", help="every instance, smallest first")
    ap.add_argument("--sets", nargs="+", choices=list(fs.FEASIBLE_SETS), default=list(fs.FEASIBLE_SETS))
    ap.add_argument("--export-mps", action="store_true",
                    help="also write the median program of each set to validation_<instance>_<set>.mps")
    ap.add_argument("--out", default=str(HERE / "results_sparse"))
    a = ap.parse_args()
    names = (["3x4", "3x4-slack", "3x4-centre", "3x4-eps", "3x4-f2", "4x4", "3x6"] if a.all else [a.instance])
    ok = True
    for name in names:
        ok &= validate(name, a.sets, Path(a.out), a.export_mps)
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
