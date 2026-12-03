"""
Where the sampled ensemble sits relative to the exact optimum.

Runs the *sampler* (the configuration of ``scalability/run_scalability.py``:
uniform cuts, no objective) on ``grid_100`` and ``grid_400`` and evaluates the
disaggregated hierarchical median, the objective of the mixed-integer model,
on every state of the chain. Every state is also handed to the independent
checker of ``feasible_sets.py``, which records whether it is feasible for the
two programs the optimum is computed on:

* the **state space** Omega_C of the sampler (hierarchical level-1 window), and
* the **model** of the paper (windows of constraint (6), ``(1 -+ eps) w c``).

``--feasible-set state-space`` (default) is the chain as it is, every closed
proposal accepted. ``--feasible-set model`` adds constraint (6) at level 1 as
an acceptance rule: a proposal that leaves a district outside
``(1 -+ eps^1) w c`` is rejected and the chain holds its state, so every state
of that chain is a feasible solution of the model. (At level 2 the proposal
already enforces the window of constraint (6).)

    PYTHONHASHSEED=0 python -m falcomchain_experiments.gurobi.sample_energy \
        --sizes 100 400 --steps 20000 --seeds 1 2 3 4
    PYTHONHASHSEED=0 python -m falcomchain_experiments.gurobi.sample_energy \
        --sizes 100 400 --steps 20000 --seeds 1 2 3 4 --feasible-set model

Output: ``gurobi/results_sparse/sample_energy_<N>.json`` (state space) and
``sample_energy_<N>_model.json`` (model): per chain, the series of the level-1
and level-2 terms, the two feasibility flags of every step (strings of 0/1),
the acceptance and the rejection causes; and the best post-burn-in plan of the
pooled chains in the format of the solver's solution files.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from functools import partial
from multiprocessing import Pool
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "scalability"))
sys.path.insert(0, str(HERE))
sys.setrecursionlimit(50000)

import run_scalability as rs  # noqa: E402
import feasible_sets as fs  # noqa: E402

from falcomchain import MarkovChain, Partition, always_accept, hierarchical_recom, set_seed  # noqa: E402
from falcomchain.markovchain.state import ChainState  # noqa: E402
from falcomchain.partition.assignment import Assignment  # noqa: E402

BURN_IN = 5          # the first 1/BURN_IN of the steps is discarded


def median_objective(partition, cand1, cand2, dist, demand):
    """(level-1 term, level-2 term) of the disaggregated hierarchical median."""
    parts = partition.parts
    sup = partition.super_assignment
    base = 0.0
    for nodes in parts.values():
        base += min(sum(demand[v] * dist[(c, v)] for v in nodes) for c in cand1 if c in nodes)
    blocks = {}
    for did, nodes in parts.items():
        blocks.setdefault(sup.get(did, did), set()).update(nodes)
    coord = 0.0
    for nodes in blocks.values():
        cands = [c for c in cand2 if c in nodes] or [c for c in cand1 if c in nodes]
        coord += min(sum(demand[v] * dist[(c, v)] for v in nodes) for c in cands)
    return base, coord


def plan_of(inst, partition) -> fs.Plan:
    """The state in the variables of the model, with every facility at its 1-median."""
    parts = {did: frozenset(nodes) for did, nodes in partition.parts.items()}
    caps = {did: int(partition.teams[did]) for did in parts}
    sup = partition.super_assignment
    return fs.plan_from_parts(inst, parts, caps, {did: sup.get(did, did) for did in parts})


def level1_in_model(inst, partition) -> bool:
    """Constraint (6) at level 1: every district within (1 -+ eps^1) w c. The acceptance rule."""
    for did, nodes in partition.parts.items():
        lo, hi = fs.window(inst.params, 1, int(partition.teams[did]), "model")
        if not (lo <= sum(inst.demand[v] for v in nodes) <= hi):
            return False
    return True


def run(n: int, seed: int, steps: int, feasible_set: str = "state-space"):
    meta = json.loads((rs.GUROBI_DATA / f"grid_{n}.meta.json").read_text())
    g = rs.load_grid(rs.GUROBI_DATA / f"grid_{n}.json")
    inst, _ = fs.load_grid_instance(str(n))
    set_seed(seed)
    dist = rs.GridManhattanDist(g)
    Assignment.travel_times = dist
    demand = {v: g.nodes[v]["demand"] for v in g.nodes}
    cand1 = {v for v in g.nodes if g.nodes[v].get("candidate")}
    cand2 = {v for v in g.nodes if g.nodes[v].get("super_candidate")}
    w = meta["demand_target_w"]
    total = sum(demand.values())
    k = max(1, math.ceil(total / w))
    restrict = feasible_set == "model"
    partition = None
    for r in range(rs.N_INIT_RETRIES if not restrict else 200):
        try:
            partition = Partition.from_random_assignment(
                graph=g, epsilon=meta["epsilon_l1"], demand_target=total / k, assignment_class=None,
                capacity_level=meta["c_max_l1"], c_min=meta["c_min_l1"])
            if restrict and not level1_in_model(inst, partition):
                partition = None                    # the start must satisfy the acceptance rule
                raise RuntimeError("initial plan outside the windows of the model")
            break
        except Exception:  # noqa: BLE001
            set_seed(seed * 1000 + r + 1)
    if partition is None:
        raise RuntimeError(f"no initial plan for grid_{n}, seed {seed}")
    state = ChainState.initial(partition=partition, energy=0.0, beta=1.0)
    proposal = partial(hierarchical_recom, epsilon_base=meta["epsilon_l1"], epsilon_super=meta["epsilon_l2"],
                       demand_target=w, c_min_base=meta["c_min_l1"], c_min_super=meta["c_min_l2"],
                       c_max_super=meta["c_max_l2"], min_districts_super=int(meta.get("min_l1_per_l2", 1)))
    constraints = (lambda p: level1_in_model(inst, p)) if restrict else (lambda p: True)
    chain = MarkovChain(proposal=proposal, constraints=constraints, accept=always_accept,
                        initial_state=state, total_steps=steps)
    e1, e2, in_space, in_model = [], [], [], []
    last = flags = None
    first_accept = None
    max_dev = 0.0                        # float objective against the exact objective of the checker
    load_lo, load_hi = float("inf"), 0.0
    best = None                          # (value, solution dict) over the post-burn-in states
    t0 = time.perf_counter()
    for i, st in enumerate(chain):
        if i == 0:
            continue                       # the start carries the identity level-2 grouping
        if chain.last_rejection is None or last is None:
            last = median_objective(st.partition, cand1, cand2, dist, demand)
            plan = plan_of(inst, st.partition)
            flags = (not fs.check(inst, plan, "state-space"), not fs.check(inst, plan, "model"))
            exact = fs.objective(inst, plan)
            max_dev = max(max_dev, abs(float(exact[0]) - last[0]), abs(float(exact[1]) - last[1]))
            if chain.last_rejection is None and first_accept is None:
                first_accept = i
            if i >= steps // BURN_IN:
                ld = fs.loads(inst, plan)
                load_lo, load_hi = min(load_lo, min(ld)), max(load_hi, max(ld))
                if best is None or last[0] + last[1] < best[0]:
                    best = (last[0] + last[1], {
                        "x1": {str(v): int(j) for v, j in plan.x1.items()},
                        "c1": {str(j): int(c) for j, c in plan.c1.items()},
                        "x2": {str(v): int(j) for v, j in plan.x2.items()},
                        "c2": {str(j): int(c) for j, c in plan.c2.items()},
                        "obj_value": last[0] + last[1], "step": i, "seed": seed,
                        "in_state_space": bool(flags[0]), "in_model": bool(flags[1])})
        e1.append(last[0])
        e2.append(last[1])
        in_space.append("1" if flags[0] else "0")
        in_model.append("1" if flags[1] else "0")
    rep = chain.rejection_report()
    return {"seed": seed, "steps": steps, "feasible_set": feasible_set, "acceptance": rep["acceptance_rate"],
            "rejections": rep["causes"], "first_accepted_step": first_accept,
            "seconds": round(time.perf_counter() - t0, 1),
            "max_abs_difference_to_exact_objective": max_dev,
            "load_range_post_burn_in": [load_lo, load_hi],
            "E1": e1, "E2": e2, "in_state_space": "".join(in_space), "in_model": "".join(in_model),
            "best": best[1] if best else None}


def _run(args):
    return run(*args)


def quantiles(values, qs=(0.05, 0.5, 0.95)):
    s = sorted(values)
    return [s[min(len(s) - 1, int(q * len(s)))] for q in qs]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sizes", type=int, nargs="+", default=[100, 400])
    ap.add_argument("--steps", type=int, default=20_000)
    ap.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3, 4])
    ap.add_argument("--feasible-set", choices=["state-space", "model"], default="state-space",
                    help="state-space: the chain as it is. model: constraint (6) at level 1 as an acceptance rule.")
    ap.add_argument("--procs", type=int, default=1, help="chains run in parallel (results do not depend on it)")
    a = ap.parse_args()
    milp = {r["instance"]: r for r in json.loads((HERE / "results_sparse/milp_summary.json").read_text())["rows"]}
    suffix = "" if a.feasible_set == "state-space" else "_model"
    for n in a.sizes:
        jobs = [(n, s, a.steps, a.feasible_set) for s in a.seeds]
        if a.procs > 1:
            with Pool(min(a.procs, len(jobs))) as pool:
                chains = pool.map(_run, jobs)
        else:
            chains = [_run(j) for j in jobs]
        opt = milp[str(n)]["milp"]["shir"]
        best = min((c.pop("best") for c in chains), key=lambda b: b["obj_value"])
        out = {"instance": f"grid_{n}", "feasible_set": a.feasible_set,
               # the optimum of the model (September solve), kept for reference; the optimum each ensemble is
               # compared with is assembled by summarize_feasible_sets.py
               "optimum_of_model": opt["obj"], "optimum_of_model_l1": opt["l1_cost"],
               "optimum_of_model_l2": opt["l2_cost"], "optimum_of_model_seconds": opt["wall_time_s"],
               "chains": chains, "best_post_burn_in": best}
        path = HERE / f"results_sparse/sample_energy_{n}{suffix}.json"
        path.write_text(json.dumps(out))
        b = a.steps // BURN_IN
        tot = [x + y for c in chains for x, y in zip(c["E1"][b:], c["E2"][b:])]
        fm = [f == "1" for c in chains for f in c["in_model"][b:]]
        fsp = [f == "1" for c in chains for f in c["in_state_space"][b:]]
        tot_m = [t for t, f in zip(tot, fm) if f]
        q = quantiles(tot)
        print(f"grid_{n} [{a.feasible_set}]: sampled min {min(tot):.0f} 5/50/95% {q[0]:.0f}/{q[1]:.0f}/{q[2]:.0f} "
              f"max {max(tot):.0f}; in state space {sum(fsp)}/{len(fsp)}; in model {sum(fm)}/{len(fm)} "
              f"({100 * sum(fm) / len(fm):.1f}%)"
              + (f", these: min {min(tot_m):.0f} median {quantiles(tot_m)[1]:.0f}" if tot_m else "")
              + f"; acceptance {[round(c['acceptance'], 3) for c in chains]}; "
              f"loads {min(c['load_range_post_burn_in'][0] for c in chains):.3f}-"
              f"{max(c['load_range_post_burn_in'][1] for c in chains):.3f}; "
              f"seconds {[c['seconds'] for c in chains]}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
