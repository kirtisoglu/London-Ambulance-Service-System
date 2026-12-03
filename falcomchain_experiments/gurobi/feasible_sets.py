"""
The two feasible sets of the exact comparison, and a checker for them.

``model``
    The mixed-integer model of the paper (Section "Mathematical Model"):
    constraints (1)-(10) with the balance windows of constraint (6),
    ``(1 -+ eps^l) w c`` at both levels, and coverage ``sum c <= ceil(d/w)``.

``state-space``
    The feasible state space Omega_C of the sampler (Section "Constraint
    Rules and Feasibility"). It differs from the model in two constraints:

    * coverage holds with equality, ``sum c^1 = ceil(d/w)``, because the chain
      fixes the total capacity in its initial state and every proposal
      conserves it;
    * the level-1 balance window is the hierarchical window of the
      proposition "Effective balance",
      ``(1 -+ eps^2) (1 -+ eps^1 (c+1)/(2c)) c omega``, in place of
      ``(1 -+ eps^1) w c``.

    Everything else is the same: contiguity at both levels, a candidate site
    in every district and every superdistrict, capacities within their
    ranges, the capacity of a superdistrict equal to the sum of its members'
    capacities, at least kappa districts per superdistrict, and the level-2
    window ``(1 -+ eps^2) omega c^2``.

``omega`` is the centre of the windows of the state space: the demand target
handed to the proposal. It is ``w`` on the synthetic grids and
``d / ceil(d/w)`` on London. The windows of the model are centred at ``w``
whatever ``omega`` is.

Both level-1 windows are linear in the capacity for ``c >= 1``,

    lo(c) = a_lo c - b_lo,        hi(c) = a_hi c + b_hi,

because ``c (1 + eps (c+1)/(2c)) = (1 + eps/2) c + eps/2``. The exact program
(``solve_milp.py``) therefore states them as two linear rows in ``(c_j, y_j)``
and this module evaluates the same expressions in exact rational arithmetic,
so the checker and the program cannot disagree on a boundary case.

Nothing here imports the sampler or a solver: the checker is independent of
both, which is what lets it arbitrate between them.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import networkx as nx

FEASIBLE_SETS = ("model", "state-space")
HERE = Path(__file__).resolve().parent


def frac(x) -> Fraction:
    """Exact rational from an int, or from a decimal such as 0.15 (-> 3/20)."""
    if isinstance(x, Fraction):
        return x
    if isinstance(x, int):
        return Fraction(x)
    return Fraction(str(x))


@dataclass(frozen=True)
class Params:
    """Parameters of an instance.

    ``w`` is the nominal workload of a unit, the centre of the model's
    windows; ``centre`` is omega, the centre of the state-space windows;
    ``k = ceil(d / w)`` is the total capacity.
    """
    w: Fraction
    centre: Fraction
    k: int
    eps1: Fraction
    eps2: Fraction
    c1_min: int
    c1_max: int
    c2_min: int
    c2_max: int
    kappa: int

    @classmethod
    def from_meta(cls, meta: dict, total_demand, centre=None) -> "Params":
        w = frac(meta["demand_target_w"])
        return cls(
            w=w, centre=w if centre is None else frac(centre),
            k=math.ceil(Fraction(total_demand) / w),
            eps1=frac(meta["epsilon_l1"]), eps2=frac(meta["epsilon_l2"]),
            c1_min=int(meta.get("c_min_l1", 1)), c1_max=int(meta["c_max_l1"]),
            c2_min=int(meta.get("c_min_l2", 1)), c2_max=int(meta["c_max_l2"]),
            kappa=int(meta.get("min_l1_per_l2", 1)),
        )


def window_coefficients(p: Params, level: int, feasible_set: str) -> Tuple[Fraction, Fraction, Fraction, Fraction]:
    """``(a_lo, b_lo, a_hi, b_hi)`` with ``lo(c) = a_lo c - b_lo`` and ``hi(c) = a_hi c + b_hi`` for ``c >= 1``."""
    if feasible_set not in FEASIBLE_SETS:
        raise ValueError(f"unknown feasible set {feasible_set!r}")
    om = p.w if feasible_set == "model" else p.centre
    if level == 2:
        return (1 - p.eps2) * om, Fraction(0), (1 + p.eps2) * om, Fraction(0)
    if level != 1:
        raise ValueError("level must be 1 or 2")
    if feasible_set == "model":
        return (1 - p.eps1) * om, Fraction(0), (1 + p.eps1) * om, Fraction(0)
    half = p.eps1 / 2
    return ((1 - p.eps2) * (1 - half) * om, (1 - p.eps2) * half * om,
            (1 + p.eps2) * (1 + half) * om, (1 + p.eps2) * half * om)


def window(p: Params, level: int, c: int, feasible_set: str) -> Tuple[Fraction, Fraction]:
    """Demand window ``[lo, hi]`` of a (super)district of capacity ``c >= 1``."""
    a_lo, b_lo, a_hi, b_hi = window_coefficients(p, level, feasible_set)
    return a_lo * c - b_lo, a_hi * c + b_hi


def coverage_ok(p: Params, total_capacity: int, feasible_set: str) -> bool:
    return total_capacity == p.k if feasible_set == "state-space" else total_capacity <= p.k


# --------------------------------------------------------------------------
# Instances
# --------------------------------------------------------------------------

@dataclass
class Instance:
    graph: nx.Graph
    params: Params
    demand: Dict[int, Fraction]
    F1: frozenset
    F2: frozenset
    name: str = ""

    def dist(self, u, v) -> Fraction:
        """Manhattan distance on the grid coordinates (the metric of the objective)."""
        a, b = self.graph.nodes[u], self.graph.nodes[v]
        return abs(frac(a["C_X"]) - frac(b["C_X"])) + abs(frac(a["C_Y"]) - frac(b["C_Y"]))


def make_instance(graph: nx.Graph, params: Params, name: str = "") -> Instance:
    demand = {v: frac(graph.nodes[v]["demand"]) for v in graph.nodes}
    f1 = frozenset(v for v in graph.nodes if graph.nodes[v].get("candidate"))
    f2 = frozenset(v for v in graph.nodes if graph.nodes[v].get("super_candidate"))
    return Instance(graph=graph, params=params, demand=demand, F1=f1, F2=f2 or f1, name=name)


def load_grid_instance(name: str, centre=None) -> Tuple[Instance, dict]:
    """``grid_<name>`` of ``gurobi/data`` with the parameters of its meta file."""
    meta = json.loads((HERE / "data" / f"grid_{name}.meta.json").read_text())
    with open(HERE / "data" / meta["grid_path"]) as f:
        graph = nx.node_link_graph(json.load(f), edges="adjacency")
    total = sum(frac(graph.nodes[v]["demand"]) for v in graph.nodes)
    return make_instance(graph, Params.from_meta(meta, total, centre), f"grid_{name}"), meta


# --------------------------------------------------------------------------
# Plans
# --------------------------------------------------------------------------

@dataclass
class Plan:
    """A two-level plan in the variables of the model.

    ``x1[i]`` / ``x2[i]``: the level-1 / level-2 facility site of unit ``i``;
    ``c1[j]`` / ``c2[j]``: the capacity of the facility at site ``j``.
    """
    x1: Dict[int, int]
    c1: Dict[int, int]
    x2: Dict[int, int]
    c2: Dict[int, int]

    @classmethod
    def from_solution(cls, sol: dict) -> "Plan":
        """From a solution JSON of ``solve_milp.py`` or ``run_falcom.py``."""
        open1 = {int(j) for j in sol["x1"].values()}
        open2 = {int(j) for j in sol["x2"].values()}
        return cls(
            x1={int(i): int(j) for i, j in sol["x1"].items()},
            c1={int(j): int(c) for j, c in sol["c1"].items() if int(j) in open1 or int(c) > 0},
            x2={int(i): int(j) for i, j in sol["x2"].items()},
            c2={int(j): int(c) for j, c in sol["c2"].items() if int(j) in open2 or int(c) > 0},
        )

    def districts(self) -> Dict[int, frozenset]:
        out: Dict[int, set] = {}
        for i, j in self.x1.items():
            out.setdefault(j, set()).add(i)
        return {j: frozenset(s) for j, s in out.items()}

    def superdistricts(self) -> Dict[int, frozenset]:
        out: Dict[int, set] = {}
        for i, j in self.x2.items():
            out.setdefault(j, set()).add(i)
        return {j: frozenset(s) for j, s in out.items()}

    def key(self):
        """The plan without its facility choices: districts with capacities, and their grouping."""
        d = self.districts()
        s = self.superdistricts()
        level1 = frozenset((nodes, self.c1.get(j, 0)) for j, nodes in d.items())
        return level1, frozenset(s.values())


def one_median(inst: Instance, nodes: Iterable[int], sites: Iterable[int]) -> Tuple[Optional[int], Fraction]:
    """Site of ``sites`` minimising the demand-weighted distance to ``nodes`` (ties: smallest id)."""
    nodes = list(nodes)
    best, best_cost = None, None
    for s in sorted(sites):
        cost = sum(inst.demand[v] * inst.dist(s, v) for v in nodes)
        if best_cost is None or cost < best_cost:
            best, best_cost = s, cost
    return best, best_cost


def plan_from_parts(inst: Instance, parts: Dict[object, Iterable[int]], caps: Dict[object, int],
                    grouping: Dict[object, object]) -> Plan:
    """A plan from a partition: district id -> nodes, district id -> capacity, district id -> superdistrict id.

    Facilities are placed where the objective places them: every district and
    every superdistrict gets the demand-weighted 1-median among the candidate
    sites it contains. A district or superdistrict without a site keeps the
    placeholder ``-1 - index``, which the checker reports.
    """
    x1, c1, x2, c2 = {}, {}, {}, {}
    site_of = {}
    for n, (did, nodes) in enumerate(sorted(parts.items(), key=lambda kv: min(kv[1]))):
        nodes = frozenset(nodes)
        site, _ = one_median(inst, nodes, inst.F1 & nodes)
        site = -1 - n if site is None else site
        site_of[did] = site
        c1[site] = int(caps[did])
        for v in nodes:
            x1[v] = site
    blocks: Dict[object, set] = {}
    block_cap: Dict[object, int] = {}
    for did, sid in grouping.items():
        blocks.setdefault(sid, set()).update(parts[did])
        block_cap[sid] = block_cap.get(sid, 0) + int(caps[did])
    for n, (sid, nodes) in enumerate(sorted(blocks.items(), key=lambda kv: min(kv[1]))):
        site, _ = one_median(inst, nodes, inst.F2 & nodes)
        site = -1001 - n if site is None else site
        c2[site] = block_cap[sid]
        for v in nodes:
            x2[v] = site
    return Plan(x1=x1, c1=c1, x2=x2, c2=c2)


def objective(inst: Instance, plan: Plan) -> Tuple[Fraction, Fraction]:
    """(level-1 term, level-2 term) of the disaggregated hierarchical median at the plan's facilities."""
    e1 = sum(inst.demand[i] * inst.dist(i, j) for i, j in plan.x1.items())
    e2 = sum(inst.demand[i] * inst.dist(i, j) for i, j in plan.x2.items())
    return e1, e2


def best_objective(inst: Instance, plan: Plan) -> Tuple[Fraction, Fraction]:
    """The same with every facility moved to the 1-median of its (super)district."""
    e1 = sum(one_median(inst, nodes, inst.F1 & nodes)[1] for nodes in plan.districts().values())
    e2 = sum(one_median(inst, nodes, inst.F2 & nodes)[1] for nodes in plan.superdistricts().values())
    return e1, e2


# --------------------------------------------------------------------------
# Checker
# --------------------------------------------------------------------------

def _connected(graph: nx.Graph, nodes: frozenset) -> bool:
    start = next(iter(nodes))
    seen, stack = {start}, [start]
    while stack:
        u = stack.pop()
        for v in graph.neighbors(u):
            if v in nodes and v not in seen:
                seen.add(v)
                stack.append(v)
    return len(seen) == len(nodes)


def check(inst: Instance, plan: Plan, feasible_set: str) -> List[str]:
    """Violations of ``feasible_set`` by ``plan``; an empty list means the plan is feasible.

    Each message starts with the constraint of the model it refers to.
    """
    p, g = inst.params, inst.graph
    bad: List[str] = []
    nodes = set(g.nodes)

    # (1) assignment
    for level, x in ((1, plan.x1), (2, plan.x2)):
        if set(x) != nodes:
            bad.append(f"(1) assignment: level {level} assigns {len(set(x) & nodes)} of {len(nodes)} units")
    if bad:
        return bad

    d1, d2 = plan.districts(), plan.superdistricts()

    # (7) anchoring and candidate sites, (3) contiguity, (4) capacity range, (6) balance: level 1
    for j, members in sorted(d1.items()):
        if j not in inst.F1:
            bad.append(f"(7) candidate: district of {len(members)} units has no level-1 site")
        elif j not in members:
            bad.append(f"(7) anchoring: level-1 facility {j} is outside its district")
        if not _connected(g, members):
            bad.append(f"(3) contiguity: district {j} is not connected")
        c = plan.c1.get(j, 0)
        if not (p.c1_min <= c <= p.c1_max):
            bad.append(f"(4) capacity: district {j} has capacity {c} outside [{p.c1_min}, {p.c1_max}]")
            continue
        dem = sum(inst.demand[v] for v in members)
        lo, hi = window(p, 1, c, feasible_set)
        if not (lo <= dem <= hi):
            bad.append(f"(6) balance: district {j} (capacity {c}) has demand {float(dem):.1f} "
                       f"outside [{float(lo):.1f}, {float(hi):.1f}] = {float(dem / (c * p.centre)):.4f} units")
    for level, caps, parts in ((1, plan.c1, d1), (2, plan.c2, d2)):
        for j, c in caps.items():
            if c > 0 and j not in parts:
                bad.append(f"(4) capacity: level-{level} site {j} has capacity {c} and no units")

    # (2) hierarchy
    home: Dict[int, set] = {}
    for j, members in d1.items():
        supers = {plan.x2[v] for v in members}
        if len(supers) > 1:
            bad.append(f"(2) hierarchy: district {j} is split between superdistricts {sorted(supers)}")
        for s in supers:
            home.setdefault(s, set()).add(j)

    # level 2
    for j, members in sorted(d2.items()):
        if j not in inst.F2:
            bad.append(f"(7) candidate: superdistrict of {len(members)} units has no level-2 site")
        elif j not in members:
            bad.append(f"(7) anchoring: level-2 facility {j} is outside its superdistrict")
        if not _connected(g, members):
            bad.append(f"(3) contiguity: superdistrict {j} is not connected")
        inside = home.get(j, set())
        if len(inside) < p.kappa:
            bad.append(f"(8) districts per superdistrict: superdistrict {j} has {len(inside)} < {p.kappa}")
        agg = sum(plan.c1.get(i, 0) for i in inside)
        c = plan.c2.get(j, 0)
        if c != agg:
            bad.append(f"(9) aggregation: superdistrict {j} has c2 = {c}, its members' capacities sum to {agg}")
        if not (p.c2_min <= agg <= p.c2_max):
            bad.append(f"(4) capacity: superdistrict {j} has capacity {agg} outside [{p.c2_min}, {p.c2_max}]")
            continue
        dem = sum(inst.demand[v] for v in members)
        lo, hi = window(p, 2, agg, feasible_set)
        if not (lo <= dem <= hi):
            bad.append(f"(6) balance: superdistrict {j} (capacity {agg}) has demand {float(dem):.1f} "
                       f"outside [{float(lo):.1f}, {float(hi):.1f}]")

    # (5) coverage
    total = sum(plan.c1.get(j, 0) for j in d1)
    if not coverage_ok(p, total, feasible_set):
        rel = "=" if feasible_set == "state-space" else "<="
        bad.append(f"(5) coverage: total capacity {total}, required {rel} {p.k}")
    return bad


def loads(inst: Instance, plan: Plan) -> List[float]:
    """Demand of every district in units of ``c * w``."""
    return [float(sum(inst.demand[v] for v in members) / (plan.c1.get(j, 0) * inst.params.w))
            for j, members in plan.districts().items() if plan.c1.get(j, 0) > 0]
