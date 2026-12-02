"""
Where the chain's reachable set sits between the two feasible sets.

On the 4 x 4 grid with mixed demand all three sets can be listed:

* the **reachable set** of the proposal, computed without drawing a tree by
  ``validation/enumeration_closure.py`` (the chains of the enumeration
  experiment visit exactly this set);
* the feasible set of the **model**, and
* the **state space** Omega_C,

the last two by ``validate_formulation.enumerate_plans``. The script reports
the inclusions between them and, for the median objective, the minimum over
each set and whether the optimal plans of the two programs are reachable.

    PYTHONHASHSEED=0 python -m falcomchain_experiments.gurobi.reachable_vs_feasible_sets

Output: ``gurobi/results_sparse/reachable_vs_feasible_sets_4x4.json``.
"""
from __future__ import annotations

import json
import statistics
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import feasible_sets as fs  # noqa: E402
import validate_formulation as vf  # noqa: E402

from falcomchain_experiments.validation import enumeration_closure as ec  # noqa: E402


def main() -> int:
    inst = vf.make_instance("4x4")
    assert [int(inst.demand[v]) for v in sorted(inst.graph.nodes)] == [int(x) for x in ec.demand], "instances differ"
    n_nodes = ec.N

    def nodes_of(mask):
        return frozenset(v for v in range(n_nodes) if mask >> v & 1)

    reach, irreducible, _ = ec.reachable(-1e-9)          # open windows: the set the chains visit
    reachable = set()
    for state in reach:
        level1 = frozenset((nodes_of(m), c) for m, c in state)
        for grouping in ec.groupings(state):
            reachable.add((level1, frozenset(frozenset().union(*(nodes_of(m) for m, _c in block))
                                             for block in grouping)))
    model, _ = vf.enumerate_plans(inst, "model")
    space, _ = vf.enumerate_plans(inst, "state-space")

    def value(key):
        return float(sum(fs.best_objective(inst, vf.plan_of_key(inst, key))))

    val = {key: value(key) for key in space}
    v_reach = sorted(val[k] for k in reachable)
    v_model = sorted(val[k] for k in model)
    v_space = sorted(val[k] for k in space)
    best_model = [k for k in model if val[k] == v_model[0]]
    best_space = [k for k in space if val[k] == v_space[0]]
    better = [k for k in space if val[k] < v_reach[0]]

    def load_range(keys):
        lds = [float(sum(inst.demand[v] for v in s) / (c * inst.params.centre)) for k in keys for s, c in k[0]]
        return [min(lds), max(lds)]

    out = {
        "instance": "4x4",
        "reachable_plans": len(reachable), "reachable_level1": len({k[0] for k in reachable}),
        "reachable_single_communicating_class": bool(irreducible),
        "model_plans": len(model), "model_level1": len({k[0] for k in model}),
        "state_space_plans": len(space), "state_space_level1": len({k[0] for k in space}),
        "reachable_in_state_space": len(reachable & space), "reachable_in_model": len(reachable & model),
        "model_in_state_space": len(model & space),
        "model_plans_not_reachable": len(model - reachable),
        "minimum": {"reachable": v_reach[0], "model": v_model[0], "state_space": v_space[0]},
        "median": {"reachable": statistics.median(v_reach), "model": statistics.median(v_model),
                   "state_space": statistics.median(v_space)},
        "optimal_plans_of_model": len(best_model),
        "optimal_plans_of_model_reachable": sum(k in reachable for k in best_model),
        "optimal_plans_of_state_space": len(best_space),
        "optimal_plans_of_state_space_reachable": sum(k in reachable for k in best_space),
        "state_space_plans_better_than_best_reachable": len(better),
        "of_which_in_model": sum(k in model for k in better),
        "loads": {"reachable": load_range(reachable), "model": load_range(model), "state_space": load_range(space)},
    }
    path = HERE / "results_sparse" / "reachable_vs_feasible_sets_4x4.json"
    path.write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
