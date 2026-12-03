# Runbook: the exact comparison on one feasible set (paper Section 5.5, "The Ensemble Relative to an Exact Optimum")

> **Status: done.** Run on 3 December 2026 with Gurobi 13.0.2 (Apple M3 Pro,
> four threads, gap 1e-6). All four solves are proven optimal and pass
> `check_solution.py`:
>
> | program | `grid_100` | `grid_400` |
> |---|---|---|
> | state space | 61,693 (2 s) | **349,813** (376 s) |
> | complete model | 61,884 (2 s) | 352,810 (2,322 s) |
>
> The files are in this folder (`solution_<N>_median_{statespace,model}.json`,
> `log_<N>_{statespace,model}.txt`, `log_summary_feasible_sets.txt`), and the
> table, the figure and the text of the section have been regenerated from
> them. The rest of this file is the record of how the solves were produced.
> Its "expected" values and the table of step 4 were written before the run,
> when the optimum of the state-space program on `grid_400` was bracketed
> between 343,555 and 352,810 and not yet proven.

This runbook is for a machine with a full Gurobi licence. It solves two
programs on `grid_100` and `grid_400` and hands the results back. Everything
else in that section (the chains, the annealing runs, the checks) had already
been run and committed. The one number the paper was waiting for was the
optimum of the state-space program on `grid_400`.

Run everything from `falcomchain_experiments/gurobi/`. Budget: step 2 is the
long one, an estimated 15 minutes to 2 hours of Gurobi time on `grid_400`.

## Why there are two programs

An optimum is a bound for a plan only if the plan is feasible for the program
that was solved. The model and the sampler's state space are different
feasible sets, so the section makes the comparison twice, each time on one
set (`feasible_sets.py` defines both):

| feasible set | level-1 balance window | coverage | plans compared with its optimum |
|---|---|---|---|
| `model` | `(1 ± ε) w c`, constraint (6) | `Σc ≤ ⌈d/w⌉` | the states of the chain that are feasible for the model (91% on `grid_100`, 56% on `grid_400`); the annealer with (6) as an acceptance rule |
| `state-space` | `(1 ± ε)(1 ± ε (c+1)/(2c)) w c`, constraint (6′) | `Σc = ⌈d/w⌉` | all states of the chain; the annealer as it is |

Both programs carry aggregation (9) and contiguity at both levels. Neither
set contains the other: the state space is wider at level 1, and the model
admits plans with fewer units.

What is already established, without a full licence:

- `validate_formulation.py --all`: on seven small grids each program has
  exactly the feasible set it is meant to have. The enumeration uses the
  windows written out from the paper, not the code the program uses. On the
  4×4 mixed-demand grid: 726 plans / 13,505 integer solutions for the model,
  4,775 / 70,496 for the state space.
- The September optima, 61,884 and 352,810, are feasible for the complete
  model (the checker confirms aggregation and level-2 contiguity), so they
  are its optima.
- HiGHS proves 61,884 (complete model) and **61,693** (state space) on
  `grid_100`.
- On `grid_400` the state-space optimum lies between **343,555** (HiGHS's
  bound at its time limit) and **352,810** (the model's optimal plan, which
  is feasible for the program).

## 0. Environment

As in `RUNBOOK.md`, then update `main` of both repositories, which carries
the new code:

```bash
git -C FalcomChain checkout main && git -C FalcomChain pull origin main
cd London-Ambulance-Service-System
git checkout main && git pull origin main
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

## 1. Check the formulation (optional, a few minutes)

```bash
python validate_formulation.py --all | tee log_validate.txt
```

Expected: seven lines starting with `PASS`, one per instance, and
`"coincide": true` for both sets of each. If any line starts with `FAIL`,
stop and report.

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
value means the two solvers disagree: stop and report). `grid_400` → a value
between 343,555 and 352,810, status optimal, gap 0. A value outside that
interval is a bug: report it.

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
exit with status 0. `summarize_feasible_sets.py` stops with an error if two
proven solves of one set disagree. It prints one row per grid and set, and
under each `model` row the control chain (`+rule`); before this runbook the
rows are

```
instance  set                      optimum  compared  5/50/95% of optimum    min  annealed    long runs
grid_100  model                     61,884     91.1%  1.186/1.437/1.551  1.014    1.0055  1.0065    8
grid_100    +rule                             100.0%  1.181/1.434/1.548  1.025
grid_100  state-space               61,693    100.0%  1.178/1.437/1.554  1.017    1.0119
grid_400  model                    352,810     56.2%  1.333/1.474/1.660  1.166    1.0744  1.0681    8
grid_400    +rule                             100.0%  1.330/1.474/1.662  1.168
grid_400  state-space     343,555..352,810    100.0%  1.328/1.469/1.653  1.159    1.0751  1.0408    8
```

After it, every row except the last must be unchanged to the digits shown
(they do not depend on this runbook), and the last row shows the proven
optimum in place of the bracket, with ratios between those of the bracket's
two ends (median between 1.469 and 1.508).

## 5. Hand back

```bash
git add solution_100_median_statespace.json solution_400_median_statespace.json \
        solution_100_median_model.json solution_400_median_model.json \
        log_100_statespace.txt log_400_statespace.txt log_100_model.txt log_400_model.txt \
        log_summary_feasible_sets.txt results_sparse/feasible_sets_summary.json
git add -f log_validate.txt log_400_statespace_warm.txt solution_400_median_statespace_warm.json 2>/dev/null || true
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

(run from the repository root; needs matplotlib). The generator then writes
the proven optimum of `grid_400` in place of the bracket and of the interval
entries of that table row, and reports the Gurobi times.

## What was run without this runbook, and how to repeat it

None of this needs a Gurobi licence (the size-limited one of
`pip install gurobipy` is enough for `validate_formulation.py` and for
`solve_milp.py --export`).

```bash
cd ../..                                  # repository root
export PYTHONHASHSEED=0
# chains: as they are, and the control with constraint (6) as an acceptance rule
python -m falcomchain_experiments.gurobi.sample_energy --sizes 100 400 --steps 20000 --seeds 1 2 3 4 --procs 4
python -m falcomchain_experiments.gurobi.sample_energy --sizes 100 400 --steps 20000 --seeds 1 2 3 4 --procs 4 --feasible-set model
# annealer inside the model's feasible set (the runs without the rule are those of RUNBOOK.md, step 4)
python -m falcomchain_experiments.gurobi.run_falcom_multistart 100 --steps 10000 --feasible-set model --tag model --no-plots
python -m falcomchain_experiments.gurobi.run_falcom_multistart 400 --steps 10000 --feasible-set model --tag model --no-plots
# the same with 200,000 steps (10 to 23 minutes a run); any split of the eight seeds over tags works
for grid in 100 400; do
  python -m falcomchain_experiments.gurobi.run_falcom_multistart $grid --steps 200000 --feasible-set model \
      --tag model_T200000_a --no-plots --seeds 100 200 300 400
  python -m falcomchain_experiments.gurobi.run_falcom_multistart $grid --steps 200000 --feasible-set model \
      --tag model_T200000_b --no-plots --seeds 500 600 700 800
done
# reachable set of the chain against the two feasible sets on the 4x4 grid
python -m falcomchain_experiments.gurobi.reachable_vs_feasible_sets
# formulation against exhaustive enumeration, seven small grids
cd falcomchain_experiments/gurobi
python validate_formulation.py --all
# exact solves with HiGHS: export the program, then solve the file
python solve_milp.py 100 --obj median --contiguity shir --c-min-l2 2 --min-l1-per-l2 2 \
    --export /tmp/grid_100_model_legacy.mps
python solve_milp.py 100 --obj median --contiguity shir --c-min-l2 2 --min-l1-per-l2 2 \
    --aggregation on --contiguity-l2 shir --export /tmp/grid_100_model_complete.mps
python solve_milp.py 100 --obj median --contiguity shir --c-min-l2 2 --min-l1-per-l2 2 \
    --feasible-set state-space --export /tmp/grid_100_statespace.mps
python solve_milp.py 400 --obj median --contiguity shir --c-min-l2 2 --min-l1-per-l2 2 \
    --feasible-set state-space --export /tmp/grid_400_statespace.mps
python solve_highs.py 100 /tmp/grid_100_model_legacy.mps   --feasible-set model       --tag highs_model_legacy
python solve_highs.py 100 /tmp/grid_100_model_complete.mps --feasible-set model       --tag highs_model_complete
python solve_highs.py 100 /tmp/grid_100_statespace.mps     --feasible-set state-space --tag highs_statespace
python solve_highs.py 400 /tmp/grid_400_statespace.mps     --feasible-set state-space --tag highs_statespace \
    --threads 1 --time-limit 3300 --heuristic-effort 0 --start solution_400_median_shir.json
```

The first `sample_energy` call reproduces the published series of
`results_sparse/sample_energy_<N>.json` exactly and adds, for every step, the
verdict of the checker for both sets. The export is deterministic: every
HiGHS solution file stores the SHA-256 of the file it solved (`mps_sha256`),
which the commands above reproduce. The `grid_400` solve with HiGHS does not
finish; it is there for its lower bound.

## Sanity checks on the numbers

- state-space optimum ≤ model optimum on each grid (on the grids the windows
  share the centre `w` and the model's optimum uses the full coverage bound,
  so its optimal plan is a state).
- every compared value of a row ≥ the optimum of that row; `min` in the
  table is therefore ≥ 1. A value below 1 means a plan and an optimum from
  different feasible sets were compared: report it.
- the optimal plan of the state space may have districts outside the model's
  window (on `grid_100`: loads 0.823 to 1.220 in the plan HiGHS returns and
  0.823 to 1.278 in Gurobi's, two optimal plans of equal value; on
  `grid_400`: 0.728 to 1.308); `check_solution.py` then prints `INFEASIBLE`
  for `model` and `feasible` for `state-space`, which is expected.

## Agent prompt (paste to the local agent)

> In the London-Ambulance-Service-System repository, check out `main`, pull
> it, and follow
> `falcomchain_experiments/gurobi/RUNBOOK_FEASIBLE_SETS.md` end to end with
> the Gurobi licence on this machine. Do not rebuild the instances and do not
> re-run the chains. Steps 2 to 4 are required, step 1 is optional. When
> done, push the branch `milp-feasible-sets-results` and paste the table
> printed by `summarize_feasible_sets.py` together with any deviation from
> the expected values.
