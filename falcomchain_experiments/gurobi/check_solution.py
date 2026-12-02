"""
Check a solution file against the two feasible sets.

    python check_solution.py 100 solution_100_median_statespace.json
    python check_solution.py 400 solution_400_median_*.json solution_400_falcom_seed*_final.json

For every file: the objective recomputed in exact arithmetic (and the value
with every facility moved to the 1-median of its district or superdistrict),
the load range of the districts in units of ``c w``, and, for each feasible
set of ``feasible_sets.py``, either ``feasible`` or the list of violated
constraints. The files may come from ``solve_milp.py``, ``solve_highs.py`` or
``run_falcom.py``. Exit status 1 if ``--require`` names a set that some file
violates.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import feasible_sets as fs  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("instance", help="100, 400, ... (grid_<instance> of data/)")
    ap.add_argument("files", nargs="+")
    ap.add_argument("--require", choices=list(fs.FEASIBLE_SETS), default=None,
                    help="fail if a file is infeasible for this set")
    a = ap.parse_args()
    inst, _ = fs.load_grid_instance(a.instance)
    p = inst.params
    print(f"grid_{a.instance}: k = {p.k}, centre = {float(p.centre):g}")
    for name in fs.FEASIBLE_SETS:
        w1 = {c: tuple(float(x) for x in fs.window(p, 1, c, name)) for c in range(p.c1_min, p.c1_max + 1)}
        print(f"  {name:12s} level-1 windows {w1}, coverage {'=' if name == 'state-space' else '<='} {p.k}")
    failed = False
    for f in a.files:
        sol = json.loads(Path(f).read_text())
        plan = fs.Plan.from_solution(sol)
        e1, e2 = fs.objective(inst, plan)
        b1, b2 = fs.best_objective(inst, plan)
        ld = fs.loads(inst, plan)
        print(f"\n{Path(f).name}")
        print(f"  objective {float(e1 + e2):,.0f} (level 1 {float(e1):,.0f}, level 2 {float(e2):,.0f}); "
              f"stored {sol.get('obj_value')}; at 1-medians {float(b1 + b2):,.0f}")
        print(f"  {len(plan.districts())} districts, capacities {sorted(plan.c1.values())}; "
              f"{len(plan.superdistricts())} superdistricts, capacities {sorted(plan.c2.values())}; "
              f"loads {min(ld):.3f} to {max(ld):.3f}")
        for name in fs.FEASIBLE_SETS:
            bad = fs.check(inst, plan, name)
            print(f"  {name:12s} " + ("feasible" if not bad else f"INFEASIBLE ({len(bad)})"))
            for b in bad:
                print(f"      {b}")
            failed |= bool(bad) and name == a.require
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
