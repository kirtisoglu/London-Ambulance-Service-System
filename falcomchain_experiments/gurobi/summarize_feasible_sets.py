"""
One table for the exact comparison: optimum, ensemble and annealer on each feasible set.

For ``grid_100`` and ``grid_400`` and for each feasible set of
``feasible_sets.py`` this script collects whatever exists in this directory:

exact optimum
    ``solution_<N>_median_shir.json``              September run: the model without (9) and
                                                   without level-2 contiguity (Gurobi)
    ``solution_<N>_median_model.json``             the complete model (Gurobi, RUNBOOK_FEASIBLE_SETS.md)
    ``solution_<N>_median_statespace.json``        the state-space program (Gurobi)
    ``solution_<N>_median_highs_*.json``           cross-checks with HiGHS (solve_highs.py)

ensemble
    ``results_sparse/sample_energy_<N>.json``        the chain as it is (state space)
    ``results_sparse/sample_energy_<N>_model.json``  constraint (6) as an acceptance rule (model)

annealer
    ``solution_<N>_falcom_seed*_final.json``         the proposal alone (state space)
    ``solution_<N>_falcom_model_seed*_final.json``   constraint (6) as an acceptance rule (model)
    ``solution_<N>_falcom_model_T200000_*_seed*_final.json``  the same, 200,000 steps

Every exact solution and every annealed state is re-checked here with
``feasible_sets.check`` against both sets, and its objective is recomputed in
exact arithmetic. The optimum of a set is taken from a *proven* solve whose
solution the checker accepts for that set; a solve of a relaxation counts when
its solution is feasible for the set (the September runs are of this kind).

Output: ``results_sparse/feasible_sets_summary.json`` and a table on stdout.

    python summarize_feasible_sets.py
"""
from __future__ import annotations

import glob
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import feasible_sets as fs  # noqa: E402

OUT = HERE / "results_sparse"
BURN_IN = 5
SETS = {"model": "model", "state-space": "statespace"}
# which exact solves bound which set: a program is listed under a set when its feasible set contains the set
# (so its optimum is a lower bound), and its optimum is the optimum of the set when the checker accepts it.
EXACT = {
    "model": [("shir", "gurobi, without (9) and level-2 contiguity"), ("model", "gurobi, complete model"),
              ("highs_model_legacy", "highs, without (9) and level-2 contiguity"),
              ("highs_model_complete", "highs, complete model")],
    "state-space": [("statespace", "gurobi, state-space program"),
                    ("highs_statespace", "highs, state-space program")],
}


def load(path):
    path = Path(path)
    return json.loads(path.read_text()) if path.exists() else None


def quantile(sorted_values, q):
    return sorted_values[min(len(sorted_values) - 1, int(q * len(sorted_values)))]


def exact_rows(inst, n, feasible_set):
    rows = []
    for tag, label in EXACT[feasible_set]:
        sol = load(HERE / f"solution_{n}_median_{tag}.json")
        if sol is None:
            continue
        plan = fs.Plan.from_solution(sol)
        value = float(sum(fs.objective(inst, plan)))
        proven = bool(sol.get("proven_optimal", sol.get("mip_gap", 1.0) <= 1e-6))
        rows.append({
            "file": f"solution_{n}_median_{tag}.json", "program": label,
            "objective": value, "objective_reported": float(sol["obj_value"]),
            "best_bound": float(sol.get("best_bound", sol["obj_value"] if proven else float("nan"))),
            "proven_optimal": proven, "seconds": float(sol.get("wall_time_s", float("nan"))),
            "solver": sol.get("solver", "gurobi"),
            "feasible_for_model": not fs.check(inst, plan, "model"),
            "feasible_for_state_space": not fs.check(inst, plan, "state-space"),
            "loads": [round(min(fs.loads(inst, plan)), 4), round(max(fs.loads(inst, plan)), 4)],
        })
    return rows


def ensemble(n, feasible_set):
    d = load(OUT / f"sample_energy_{n}{'' if feasible_set == 'state-space' else '_model'}.json")
    if d is None or "in_model" not in d["chains"][0]:
        return None
    key = "in_model" if feasible_set == "model" else "in_state_space"
    b = d["chains"][0]["steps"] // BURN_IN
    tot, ok, other = [], [], []
    for c in d["chains"]:
        tot += [x + y for x, y in zip(c["E1"][b:], c["E2"][b:])]
        ok += [f == "1" for f in c[key][b:]]
        other += [f == "1" for f in c["in_model" if key == "in_state_space" else "in_state_space"][b:]]
    means = [sum(x + y for x, y in zip(c["E1"][b:], c["E2"][b:])) / len(c["E1"][b:]) for c in d["chains"]]
    s = sorted(tot)
    sub = sorted(t for t, f in zip(tot, other) if f)
    return {
        "chains": len(d["chains"]), "steps": d["chains"][0]["steps"], "states": len(tot),
        "states_feasible_for_this_set": sum(ok),
        "share_feasible_for_other_set": sum(other) / len(other),
        "min": s[0], "q05": quantile(s, 0.05), "median": quantile(s, 0.5), "q95": quantile(s, 0.95), "max": s[-1],
        "min_among_feasible_for_other_set": sub[0] if sub else None,
        "median_among_feasible_for_other_set": quantile(sub, 0.5) if sub else None,
        "chain_means": means,
        "acceptance": [c["acceptance"] for c in d["chains"]],
        "rejected_by_acceptance_rule": [c["rejections"].get("constraint_failed", 0) / (c["steps"] - 1)
                                        for c in d["chains"]],
        "load_range": [min(c["load_range_post_burn_in"][0] for c in d["chains"]),
                       max(c["load_range_post_burn_in"][1] for c in d["chains"])],
        "max_abs_difference_to_exact_objective": max(c["max_abs_difference_to_exact_objective"] for c in d["chains"]),
        "best_state": d.get("best_post_burn_in"),
    }


def annealed(inst, n, feasible_set, pattern, steps):
    runs = []
    for path in sorted(glob.glob(str(HERE / pattern))):
        sol = json.loads(Path(path).read_text())
        if sol.get("params", {}).get("chain_steps") != steps:
            continue
        plan = fs.Plan.from_solution(sol)
        value = float(sum(fs.objective(inst, plan)))
        runs.append({"file": Path(path).name, "seed": sol["params"]["seed"], "objective": value,
                     "seconds": sol.get("wall_time_s"),
                     "feasible_for_model": not fs.check(inst, plan, "model"),
                     "feasible_for_state_space": not fs.check(inst, plan, "state-space")})
    if not runs:
        return None
    key = "feasible_for_model" if feasible_set == "model" else "feasible_for_state_space"
    best = min(runs, key=lambda r: r["objective"])
    return {"steps": steps, "runs": len(runs), "best": best["objective"], "best_seed": best["seed"],
            "median": quantile(sorted(r["objective"] for r in runs), 0.5),
            "all_feasible_for_this_set": all(r[key] for r in runs),
            "runs_feasible_for_model": sum(r["feasible_for_model"] for r in runs),
            "runs_feasible_for_state_space": sum(r["feasible_for_state_space"] for r in runs),
            "seconds_per_run": sorted(r["seconds"] for r in runs if r["seconds"])[len(runs) // 2],
            "values": {r["seed"]: r["objective"] for r in runs}}


def main() -> int:
    summary = {}
    for n in ("100", "400"):
        inst, meta = fs.load_grid_instance(n)
        entry = {"sites": len(inst.F1), "units": inst.params.k, "sets": {}}
        for feasible_set in SETS:
            rows = exact_rows(inst, n, feasible_set)
            key = "feasible_for_model" if feasible_set == "model" else "feasible_for_state_space"
            proven = [r for r in rows if r["proven_optimal"] and r[key]]
            row = {"exact": rows}
            if proven:
                best = min(proven, key=lambda r: (r["solver"].startswith("highs"), r["objective"]))
                values = {r["objective"] for r in proven}
                row["optimum"] = best["objective"]
                row["optimum_source"] = best["file"]
                row["optimum_seconds"] = best["seconds"]
                row["optimum_solver"] = best["solver"]
                row["solves_agree"] = len(values) == 1
                row["proven_solves"] = len(proven)
            else:
                bounds = [r["best_bound"] for r in rows if r["best_bound"] == r["best_bound"]]
                row["optimum"] = None
                row["lower_bound"] = max(bounds) if bounds else None
                every = [r for fs2 in SETS for r in exact_rows(inst, n, fs2)]
                row["upper_bound"] = min((r["objective"] for r in every if r[key]), default=None)
            row["ensemble"] = ensemble(n, feasible_set)
            tag = "falcom_model" if feasible_set == "model" else "falcom"
            row["annealed"] = annealed(inst, n, feasible_set, f"solution_{n}_{tag}_seed*_final.json", 10000)
            row["annealed_long"] = annealed(
                inst, n, feasible_set,
                f"solution_{n}_{tag}_T200000_*_seed*_final.json" if feasible_set == "model"
                else f"solution_{n}_{tag}_T200000_seed*_final.json", 200000)
            entry["sets"][feasible_set] = row
        # the published long annealing runs of the proposal alone stored their values but not their states
        old = load(OUT / f"solution_{n}_falcom_multistart_summary_T200000.json")
        if old and entry["sets"]["state-space"]["annealed_long"] is None:
            vals = [r["obj_value"] for r in old["results"] if r.get("ok")]
            entry["sets"]["state-space"]["annealed_long"] = {
                "steps": old["steps"], "runs": len(vals), "best": min(vals), "states_stored": False,
                "median": quantile(sorted(vals), 0.5)}
        summary[n] = entry
    val = {name: load(OUT / f"validate_formulation_{name}.json") for name in ("4x4", "3x4")}
    summary["formulation"] = {k: v for k, v in val.items() if v}
    (OUT / "feasible_sets_summary.json").write_text(json.dumps(summary, indent=1))

    print(f"{'instance':9s} {'set':12s} {'optimum':>10s} {'ensemble 5/50/95% of optimum':>30s} {'min':>6s} "
          f"{'feasible':>9s} {'annealed':>9s} {'long':>7s}")
    for n in ("100", "400"):
        for feasible_set, row in summary[n]["sets"].items():
            opt = row["optimum"]
            e, a, al = row["ensemble"], row["annealed"], row["annealed_long"]
            ref = opt or row.get("upper_bound")
            q = (f"{e['q05'] / ref:.3f}/{e['median'] / ref:.3f}/{e['q95'] / ref:.3f}" if e and ref else "-")
            print(f"grid_{n:4s} {feasible_set:12s} "
                  f"{(f'{opt:,.0f}' if opt else '[' + format(row.get('lower_bound') or 0, ',.0f') + ', ' + format(row.get('upper_bound') or 0, ',.0f') + ']'):>10s} "
                  f"{q:>30s} {(f'{e['min'] / ref:.3f}' if e and ref else '-'):>6s} "
                  f"{(str(e['states_feasible_for_this_set']) + '/' + str(e['states']) if e else '-'):>9s} "
                  f"{(f'{a['best'] / ref:.4f}' if a and ref else '-'):>9s} {(f'{al['best'] / ref:.4f}' if al and ref else '-'):>7s}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
