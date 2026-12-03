"""
Cross-check of an exact solve with a second solver.

``solve_milp.py --export model.mps`` writes the program without solving it
(the size-limited Gurobi licence of ``pip install gurobipy`` is enough for
that). This script solves the file with HiGHS, writes the solution in the
format of ``solve_milp.py`` and hands it to the checker of
``feasible_sets.py``.

    python solve_milp.py 100 --obj median --c-min-l2 2 --min-l1-per-l2 2 \
        --feasible-set state-space --export /tmp/grid_100_statespace.mps
    python solve_highs.py 100 /tmp/grid_100_statespace.mps --feasible-set state-space \
        --tag statespace_highs

HiGHS is slower than Gurobi on these programs: grid_100 takes seconds to
minutes, grid_400 hours. The solves of the paper are Gurobi's; this script
is an independent confirmation of their optima.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import time
from pathlib import Path

import highspy

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import feasible_sets as fs  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("instance")
    ap.add_argument("mps")
    ap.add_argument("--feasible-set", choices=list(fs.FEASIBLE_SETS), required=True)
    ap.add_argument("--tag", required=True, help="output: solution_<instance>_median_<tag>.json")
    ap.add_argument("--time-limit", type=float, default=3600.0)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--mip-gap", type=float, default=1e-6)
    ap.add_argument("--heuristic-effort", type=float, default=None,
                    help="HiGHS mip_heuristic_effort (default 0.05); 0 turns the primal heuristics off, "
                         "which helps when --start already supplies a good incumbent")
    ap.add_argument("--start", type=str, default=None,
                    help="solution JSON used as a starting point (x1, x2, c1, c2)")
    a = ap.parse_args()

    inst, meta = fs.load_grid_instance(a.instance)
    h = highspy.Highs()
    h.setOptionValue("output_flag", True)
    h.setOptionValue("threads", a.threads)
    h.setOptionValue("time_limit", a.time_limit)
    h.setOptionValue("mip_rel_gap", a.mip_gap)
    h.setOptionValue("mip_abs_gap", 0.5)          # the objective is integer-valued on the grids
    h.setOptionValue("random_seed", 0)
    if a.heuristic_effort is not None:
        h.setOptionValue("mip_heuristic_effort", a.heuristic_effort)
    status = h.readModel(a.mps)
    if status != highspy.HighsStatus.kOk and status != highspy.HighsStatus.kWarning:
        raise RuntimeError(f"cannot read {a.mps}")
    lp = h.getLp()
    names = list(lp.col_names_)
    index = {n: i for i, n in enumerate(names)}

    if a.start:
        ws = json.loads(Path(a.start).read_text())
        plan = fs.Plan.from_solution(ws)
        vals = {}
        for i, j in plan.x1.items():
            vals[f"x1[{i},{j}]"] = 1.0
        for i, j in plan.x2.items():
            vals[f"x2[{i},{j}]"] = 1.0
        for j, c in plan.c1.items():
            vals[f"c1[{j}]"] = float(c)
            vals[f"y1[{j}]"] = 1.0
        for j, c in plan.c2.items():
            vals[f"c2[{j}]"] = float(c)
            vals[f"y2[{j}]"] = 1.0
        idx, val = [], []
        for n, i in index.items():            # a partial start: the integer variables only
            if re.match(r"(x1|x2|y1|y2|c1|c2)\[", n):
                idx.append(i)
                val.append(vals.get(n, 0.0))
        import numpy as np
        h.setSolution(len(idx), np.array(idx, dtype=np.int32), np.array(val, dtype=np.float64))

    t0 = time.perf_counter()
    h.run()
    dt = time.perf_counter() - t0
    info = h.getInfo()
    model_status = h.modelStatusToString(h.getModelStatus())
    sol = list(h.getSolution().col_value)
    if not sol or info.primal_solution_status != 2:
        print(f"no feasible solution ({model_status}) after {dt:.1f}s")
        return 1
    x1, x2, c1, c2 = {}, {}, {}, {}
    for n, i in index.items():
        m = re.match(r"(x1|x2)\[(\d+),(\d+)\]$", n)
        if m and sol[i] > 0.5:
            (x1 if m.group(1) == "x1" else x2)[int(m.group(2))] = int(m.group(3))
            continue
        m = re.match(r"(c1|c2)\[(\d+)\]$", n)
        if m and sol[i] > 0.5:
            (c1 if m.group(1) == "c1" else c2)[int(m.group(2))] = int(round(sol[i]))
    plan = fs.Plan(x1=x1, c1=c1, x2=x2, c2=c2)
    violations = fs.check(inst, plan, a.feasible_set)
    e1, e2 = fs.objective(inst, plan)
    proven = model_status == "Optimal"
    out = {
        "instance": meta["grid_path"], "objective": "median",
        "obj_value": float(info.objective_function_value),
        "obj_value_recomputed": float(e1 + e2),
        "median_l1_cost": float(e1), "median_l2_cost": float(e2),
        "best_bound": float(info.mip_dual_bound), "mip_gap": float(info.mip_gap),
        "status": model_status, "proven_optimal": bool(proven),
        "solver": f"highs {highspy.Highs().version()}", "threads": a.threads,
        "feasible_set": a.feasible_set, "wall_time_s": dt,
        # what was solved: the file written by ``solve_milp.py --export`` (deterministic, so the hash can be
        # reproduced from the committed code and instance) and the options of this run
        "mps": Path(a.mps).name, "mps_sha256": hashlib.sha256(Path(a.mps).read_bytes()).hexdigest(),
        "rows": int(lp.num_row_), "columns": int(lp.num_col_),
        "start": Path(a.start).name if a.start else None,
        "time_limit_s": a.time_limit, "mip_rel_gap": a.mip_gap, "heuristic_effort": a.heuristic_effort,
        "checker_violations": violations,
        "y1": {str(j): 1 for j in c1}, "c1": {str(j): c for j, c in c1.items()},
        "x1": {str(i): j for i, j in sorted(x1.items())},
        "y2": {str(j): 1 for j in c2}, "c2": {str(j): c for j, c in c2.items()},
        "x2": {str(i): j for i, j in sorted(x2.items())},
    }
    path = HERE / f"solution_{a.instance}_median_{a.tag}.json"
    path.write_text(json.dumps(out, indent=2))
    print(f"\n{model_status}: objective {out['obj_value']:.1f} (recomputed {out['obj_value_recomputed']:.1f}), "
          f"bound {out['best_bound']:.1f}, {dt:.1f}s; checker [{a.feasible_set}]: "
          f"{'feasible' if not violations else violations}")
    print(f"Wrote {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
