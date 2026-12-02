# Runbook: the exact comparison on one feasible set (paper Section 5.5, "The Ensemble Relative to an Exact Optimum")

This runbook is for a machine with a full Gurobi licence. It solves two
programs on `grid_100` and `grid_400` and hands the results back. Everything
else in that section (the chains, the annealing runs, the checks) has already
been run and is committed; the only number the paper is waiting for is the
optimum of the state-space program on `grid_400`.

Run everything from `falcomchain_experiments/gurobi/`. Budget: step 2 is the
long one, an estimated 15 minutes to 2 hours of Gurobi time on `grid_400`.

## Why there are two programs

An optimum is a bound for a plan only if the plan is feasible for the program
that was solved. The sampler's state space is wider than the model's feasible
set at level 1, so the section now makes the comparison twice, each time on
one set (`feasible_sets.py` defines both):

| feasible set | level-1 balance window | coverage | chain it is compared with |
|---|---|---|---|
| `model` | `(1 ± ε) w c`, constraint (6) | `Σc ≤ ⌈d/w⌉` | chain with (6) as an acceptance rule |
| `state-space` | `(1 ± ε)(1 ± ε (c+1)/(2c)) w c`, constraint (6′) | `Σc = ⌈d/w⌉` | chain as it is |

Both programs carry aggregation (9) and contiguity at both levels.

What is already established, without a full licence:

- `validate_formulation.py`: on the 4×4 mixed-demand grid each program has
  exactly the feasible set it is meant to have (726 plans / 13,505 integer
  solutions for the model, 4,775 / 70,496 for the state space).
- The September optima, 61,884 and 352,810, are feasible for the complete
  model, so they are its optima.
- HiGHS proves 61,884 (complete model) and **61,693** (state space) on
  `grid_100`.
- On `grid_400` the state-space optimum lies between HiGHS's root bound
  (about 343,550) and 352,810.

## 0. Environment

As in `RUNBOOK.md`, then pull the branch with the new code:

```bash
cd London-Ambulance-Service-System
git fetch origin claude/vibrant-mayer-fu71l2 && git checkout claude/vibrant-mayer-fu71l2
source ../venv/bin/activate
pip install -e ../FalcomChain            # only if the library is not installed yet
python -c "import gurobipy; print('gurobi', gurobipy.gurobi.version())"
cd falcomchain_experiments/gurobi
export PYTHONHASHSEED=0
```

Check the instances (do not rebuild them):

```bash
python - <<'PY'
import json
for name in ("100", "400"):
    m = json.load(open(f"data/grid_{name}.meta.json"))
    print(name, m["regime"], "k =", m["k_teams"], "sites =", m["n_l1_candidates"], "sha =", m["grid_sha256"][:12])
PY
```

Expected: `100 sparse k = 5 sites = 8 sha = 24fb4059e56a` and
`400 sparse k = 10 sites = 15 sha = 2589fc95a629`.

## 1. Check the formulation (optional, about one minute)

```bash
python validate_formulation.py | tee log_validate_4x4.txt
```

Expected last line: `PASS: wrote .../results_sparse/validate_formulation_4x4.json`,
with `"coincide": true` for both sets. If it prints `FAIL`, stop and report.

## 2. The state-space program (required)

```bash
# grid_100: seconds
python solve_milp.py 100 --obj median --contiguity shir --c-min-l2 2 --min-l1-per-l2 2 \
    --feasible-set state-space --tag statespace --time-limit 3600 --threads 4 | tee log_100_statespace.txt

# grid_400: the long one. Four-hour cap, no warm start, so that the time is comparable with the 830 s of the model.
python solve_milp.py 400 --obj median --contiguity shir --c-min-l2 2 --min-l1-per-l2 2 \
    --feasible-set state-space --tag statespace --time-limit 14400 --threads 4 | tee log_400_statespace.txt
```

Outputs: `solution_100_median_statespace.json`, `solution_400_median_statespace.json`.

Expected: `grid_100` → **61,693** (HiGHS proved this value; a different
value means the two solvers disagree, stop and report). `grid_400` → a value
between 343,550 and 352,810, status optimal, gap 0.

If `grid_400` hits the time limit, keep the file (it stores the bound and the
gap) and run it once more with the model's optimum as a starting solution:

```bash
python solve_milp.py 400 --obj median --contiguity shir --c-min-l2 2 --min-l1-per-l2 2 \
    --feasible-set state-space --tag statespace_warm --time-limit 14400 --threads 4 \
    --warm-start solution_400_median_shir.json | tee log_400_statespace_warm.txt
```

If that also stops at the limit, report the best bound and the gap of both
logs; do not change the tolerance.

## 3. The complete model (confirmation)

The September solves omitted constraint (9) and the level-2 flow system. Their
optima satisfy both, which already makes them optima of the complete model;
this step re-solves the complete model so that the paper can report it
directly.

```bash
python solve_milp.py 100 --obj median --contiguity shir --c-min-l2 2 --min-l1-per-l2 2 \
    --aggregation on --contiguity-l2 shir --tag model --time-limit 3600 --threads 4 | tee log_100_model.txt
python solve_milp.py 400 --obj median --contiguity shir --c-min-l2 2 --min-l1-per-l2 2 \
    --aggregation on --contiguity-l2 shir --tag model --time-limit 14400 --threads 4 | tee log_400_model.txt
```

Expected: **61,884** and **352,810**, the September values. A lower value is
impossible (the complete model is a restriction of the September program); a
higher value would mean the September optimum is infeasible for the complete
model, which the checker has already ruled out. Either would be a bug:
report it.

## 4. Check and summarize

```bash
python check_solution.py 100 solution_100_median_statespace.json --require state-space
python check_solution.py 400 solution_400_median_statespace.json --require state-space
python check_solution.py 100 solution_100_median_model.json --require model
python check_solution.py 400 solution_400_median_model.json --require model
python summarize_feasible_sets.py | tee log_summary_feasible_sets.txt
```

Each `check_solution.py` call must print `feasible` for the required set and
exit with status 0. `summarize_feasible_sets.py` prints one row per grid and
set; with the solves above the rows are

```
instance  set             optimum   ensemble 5/50/95% of optimum    min  feasible  annealed    long
grid_100  model            61,884              1.181/1.434/1.548  1.025 63996/63996    1.0055       -
grid_100  state-space      61,693              1.178/1.437/1.554  1.017 63996/63996    1.0119       -
grid_400  model           352,810              1.330/1.474/1.662  1.168 63996/63996    1.0744    ...
grid_400  state-space       <new>                    <new ratios>  <new> 63996/63996     <new>   <new>
```

The first three rows must match to the digits shown (they do not depend on
this runbook). Only the last row is new.

## 5. Hand back

```bash
git add solution_100_median_statespace.json solution_400_median_statespace.json \
        solution_100_median_model.json solution_400_median_model.json \
        log_100_statespace.txt log_400_statespace.txt log_100_model.txt log_400_model.txt \
        log_summary_feasible_sets.txt results_sparse/feasible_sets_summary.json
git add -f log_validate_4x4.txt log_400_statespace_warm.txt solution_400_median_statespace_warm.json 2>/dev/null || true
git commit -m "Exact solves on one feasible set (Section 5.5): state-space program and complete model"
git push -u origin HEAD:milp-feasible-sets-results
```

Then report the branch name, the table of step 4 and anything that deviated
(time limits hit, a value that differs from the expected one). The table,
the figure and the text of the section are regenerated from the pushed files
with

```bash
python paper/text_generators/make_sec7_grids.py placement
python paper/text_generators/apply_feasible_sets.py --part milp
```

(run from the repository root; needs matplotlib), which also removes the
bold placeholder for `grid_400` from the text.

## What was run without this runbook, and how to repeat it

None of this needs a Gurobi licence.

```bash
cd ../..                                  # repository root
export PYTHONHASHSEED=0
# chains: as they are (state space) and with constraint (6) as an acceptance rule (model)
python -m falcomchain_experiments.gurobi.sample_energy --sizes 100 400 --steps 20000 --seeds 1 2 3 4 --procs 4
python -m falcomchain_experiments.gurobi.sample_energy --sizes 100 400 --steps 20000 --seeds 1 2 3 4 --procs 4 --feasible-set model
# annealer inside the model's feasible set (the runs without the rule are those of RUNBOOK.md, step 4)
python -m falcomchain_experiments.gurobi.run_falcom_multistart 100 --steps 10000 --feasible-set model --tag model --no-plots
python -m falcomchain_experiments.gurobi.run_falcom_multistart 400 --steps 10000 --feasible-set model --tag model --no-plots
# reachable set of the chain against the two feasible sets on the 4x4 grid
python -m falcomchain_experiments.gurobi.reachable_vs_feasible_sets
# cross-check of an exact solve with HiGHS
cd falcomchain_experiments/gurobi
python solve_milp.py 100 --obj median --contiguity shir --c-min-l2 2 --min-l1-per-l2 2 \
    --feasible-set state-space --export /tmp/grid_100_statespace.mps
python solve_highs.py 100 /tmp/grid_100_statespace.mps --feasible-set state-space --tag highs_statespace
```

The first `sample_energy` call reproduces the published series of
`results_sparse/sample_energy_<N>.json` exactly and adds, for every step, the
verdict of the checker for both sets.

## Sanity checks on the numbers

- state-space optimum ≤ model optimum on each grid (the model with full
  coverage is a subset of the state space when the windows are centred at
  `w`, as on the grids).
- every sampled value of a row ≥ the optimum of that row; `min` in the table
  is therefore ≥ 1. A value below 1 means a plan and an optimum from
  different feasible sets were compared: report it.
- the optimal plan of the state space may have districts outside the model's
  window (on `grid_100`: loads 0.823 to 1.220); `check_solution.py` then
  prints `INFEASIBLE` for `model` and `feasible` for `state-space`, which is
  expected.

## Agent prompt (paste to the local agent)

> In the London-Ambulance-Service-System repository, check out the branch
> `claude/vibrant-mayer-fu71l2` and follow
> `falcomchain_experiments/gurobi/RUNBOOK_FEASIBLE_SETS.md` end to end with
> the Gurobi licence on this machine. Do not rebuild the instances and do not
> re-run the chains. Steps 2 to 4 are required, step 1 is optional. When
> done, push the branch `milp-feasible-sets-results` and paste the table
> printed by `summarize_feasible_sets.py` together with any deviation from
> the expected values.
