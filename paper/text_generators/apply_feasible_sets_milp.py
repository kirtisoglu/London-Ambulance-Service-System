"""
Part 2 of ``apply_feasible_sets.py``: Section "The Ensemble Relative to an
Exact Optimum", written from stored numbers.

Inputs (all produced by scripts of ``falcomchain_experiments/gurobi``):

* ``paper/sources/tex/placement_numbers.json``  (``make_sec7_grids.py placement``,
  from ``summarize_feasible_sets.py``)
* ``results_sparse/reachable_vs_feasible_sets_4x4.json``
* ``results_sparse/milp_summary.json``  (the solves without contiguity)

The section is regenerated as a whole between its heading and the heading of
the London section, so the script can be re-run whenever a number changes
(for instance when a Gurobi solve of ``RUNBOOK_FEASIBLE_SETS.md`` arrives).
A quantity that is not available yet is written as a bold bracket in the
text, never guessed.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
TEX = REPO / "paper/sources/tex"
RES = REPO / "falcomchain_experiments/gurobi/results_sparse"

START = "\\subsection{The Ensemble Relative to an Exact Optimum}\\label{sec:exp-milp}\n"
END = "% =========================================================================\n\\section{Case Study: London Ambulance Service}"


def num(x, d=0):
    return f"{x:,.{d}f}".replace(",", "{,}")


def above(x, d=0):
    """1.4335 -> 43 (percent above the optimum)."""
    return f"{100 * (x - 1):.{d}f}"


def share(x, d=0):
    return f"{100 * x:.{d}f}"


def up(x, d=1):
    """Round a percentage up at d decimals, for 'at most' statements."""
    f = 10 ** d
    return f"{math.ceil(100 * x * f - 1e-9) / f:.{d}f}"


def mean(v):
    return sum(v) / len(v)


def exact(o, label):
    return next((e for e in o["exact"] if e["program"] == label and e["proven_optimal"]), None)


def section() -> str:
    P = json.loads((TEX / "placement_numbers.json").read_text())
    R = json.loads((RES / "reachable_vs_feasible_sets_4x4.json").read_text())
    milp = {r["instance"]: r for r in json.loads((RES / "milp_summary.json").read_text())["rows"]}
    m = {n: P[n]["model"] for n in ("100", "400")}
    s = {n: P[n]["state-space"] for n in ("100", "400")}
    F = P["formulation"]["4x4"]
    assert F["all_checks_pass"] and all(F[k]["coincide"] for k in ("model", "state-space"))
    for n in ("100", "400"):
        for o in (m[n], s[n]):
            assert o["states_feasible"] == o["states"], "a sampled state is infeasible for its program"
        assert m[n]["annealed"]["all_feasible"] and s[n]["annealed"]["all_feasible"]
    states = m["100"]["states"]

    # ---------------------------------------------------------------- finding
    lo = min(m[n]["q05"] for n in m)
    hi = max(m[n]["q95"] for n in m)
    spread = max(m[n]["chain_mean_spread"] for n in m)
    finding = (
        "\\emph{Finding.} Every comparison in this section is between plans and the exact optimum of a program for "
        "which each of those plans is feasible. On the two grids that the exact solver can handle, the sampled plans "
        f"lie ${above(lo)}$ to ${above(hi)}\\%$ above the optimum of a median objective, with a typical plan at "
        f"${above(m['100']['median'])}$ to ${above(m['400']['median'])}\\%$; chains agree on this distribution to "
        f"${up(spread)}\\%$. The same proposal run as an annealer comes within "
        f"${above(m['100']['annealed']['best_over_optimum'], 1)}\\%$ and "
        f"${above(m['400']['annealed']['best_over_optimum'], 1)}\\%$ of the optimum, so the distance is a property of "
        "sampling without an objective and not of the moves.")

    intro = (
        "The sampler has no objective. To place its ensemble on an absolute scale we solve exact programs on "
        "grid\\_100 and grid\\_400 with the \\emph{disaggregated hierarchical median}, the sum of the demand-weighted "
        "distances of every unit to its level-1 and to its level-2 facility, in the spirit of the $p$--$q$ median of "
        "\\citet{serra1993pq}:\n"
        "\\begin{equation}\\label{eq:milp-median}\n"
        "  \\min \\quad \\sum_{\\ell \\in L} \\sum_{i \\in V^1} \\sum_{j \\in F^\\ell} d_i \\, \\mathrm{d}(i, j) \\, x^\\ell_{ij},\n"
        "\\end{equation}\n"
        "where $\\mathrm{d}(i,j)$ is the Manhattan distance on grid coordinates. The level-1 term involves only $x^1$ "
        "and the level-2 term only $x^2$, so each facility sits at the demand-weighted $1$-median of the units it "
        "serves, which is the facility rule of Section~\\ref{sec:facility}. We then evaluate~\\eqref{eq:milp-median} "
        "on every state of four sampling chains of $20{,}000$ steps on each grid.")

    # ---------------------------------------------------------- one feasible set
    out = {n: 1 - s[n]["share_feasible_for_other_set"] for n in s}
    rej = {n: mean(m[n]["rejected_by_rule"]) for n in m}
    acc_m = {n: mean(m[n]["acceptance"]) for n in m}
    acc_s = {n: mean(s[n]["acceptance"]) for n in s}
    one_set = (
        "\\paragraph{One feasible set.}\n"
        "An optimum bounds the objective of a plan only if the plan is feasible for the program that was solved, and "
        "the feasible set of the model of Section~\\ref{sec:model} is smaller than the state space "
        "$\\Omega_{\\mathcal C}$ at level~$1$ (Section~\\ref{sec:rules}). The difference matters here: "
        f"${share(out['100'])}\\%$ of the states of the chain on grid\\_100 and ${share(out['400'])}\\%$ on grid\\_400 "
        "have a district outside the window $(1 \\pm \\varepsilon^1)\\,w\\,c$ of constraint~\\eqref{cons:balance}. "
        "We therefore make the comparison twice, each time on a single feasible set.\n"
        "\\begin{itemize}[nosep]\n"
        "  \\item \\emph{In the model.} The program is the model, constraints~\\eqref{cons:assignment}--"
        "\\eqref{cons:integrality}. The chain is run with constraint~\\eqref{cons:balance} at level~$1$ as an "
        "acceptance rule: a proposal that leaves a district outside $(1 \\pm \\varepsilon^1)\\,w\\,c$ is rejected and "
        "the chain holds its state. At level~$2$ the proposal already enforces the window of the model, because the "
        f"grids centre it at $w$. The rule rejects ${share(rej['100'])}\\%$ of the proposals on grid\\_100 and "
        f"${share(rej['400'])}\\%$ on grid\\_400, which lowers the acceptance from ${acc_s['100']:.2f}$ to "
        f"${acc_m['100']:.2f}$ and from ${acc_s['400']:.2f}$ to ${acc_m['400']:.2f}$, and every state of this chain is "
        "a feasible solution of the model.\n"
        "  \\item \\emph{In the state space.} The chain is run as it is. The program is the one whose feasible set is "
        "$\\Omega_{\\mathcal C}$: coverage~\\eqref{cons:coverage} at equality and, at level~$1$, "
        "constraint~\\eqref{cons:balance} replaced by~\\eqref{cons:balance-rule}.\n"
        "\\end{itemize}\n"
        "Two checks stand behind the phrase ``one feasible set''. First, a checker that shares no code with the "
        "sampler or the solver evaluates the constraints of a program on a given plan in exact arithmetic. It accepts "
        f"all ${num(states)}$ post-burn-in states of each of the four ensembles, and every annealed state reported "
        "below, for the program they are compared with. Second, on the $4\\times4$ grid with mixed demand of "
        "Section~\\ref{sec:exp-enumeration} we list the plans of each feasible set by exact cover and, independently, "
        "every integer solution of each program with the solution pool of the solver. The "
        f"${num(F['model']['integer_solutions_of_program'])}$ integer solutions of the model are the placements of "
        f"facilities in exactly the ${num(F['model']['plans_enumerated'])}$ plans of its feasible set, and the "
        f"${num(F['state-space']['integer_solutions_of_program'])}$ solutions of the state-space program those in "
        f"exactly the ${num(F['state-space']['plans_enumerated'])}$ plans of $\\Omega_{{\\mathcal C}}$, which are the "
        f"${num(F['state-space']['level1_states_enumerated'])}$ level-1 states of Section~\\ref{{sec:exp-enumeration}} "
        "with their groupings; in both cases the optimum of the program equals the minimum over the list.")

    # ------------------------------------------------------------ exact solutions
    legacy = {n: exact(m[n], "gurobi, without (9) and level-2 contiguity") for n in m}
    complete = {n: exact(m[n], "gurobi, complete model") for n in m}
    highs_complete = {n: exact(m[n], "highs, complete model") for n in m}
    noshir = {n: milp[n]["milp"]["noshir"]["obj"] for n in m}
    drop = 1 - noshir["400"] / m["400"]["optimum"]
    if all(complete.values()):
        for n in m:
            assert complete[n]["objective"] == m[n]["optimum"]
        model_text = (
            "Both programs are solved with Gurobi~13.0 on four threads to a proven optimum (gap $10^{-6}$), with the "
            "flow-based contiguity constraints of Appendix~\\ref{app:shir} at both levels. The model takes "
            f"${num(complete['100']['seconds'])}$ seconds on grid\\_100 and ${num(complete['400']['seconds'])}$ on "
            "grid\\_400, with $15$ candidate sites for $10$ units")
        if all(legacy.values()):
            model_text += (
                f" (${num(legacy['100']['seconds'])}$ and ${num(legacy['400']['seconds'])}$ seconds without the "
                "level-2 flow system and the aggregation constraint~\\eqref{cons:aggregate}, a relaxation with the "
                "same optimum)")
        model_text += "."
    else:
        second = [n for n in m if highs_complete[n] and highs_complete[n]["objective"] == m[n]["optimum"]]
        confirm = ""
        if second:
            where = " and ".join(f"grid\\_{n}" for n in second)
            confirm = f"; on {where} a solve of the complete model with a second solver, HiGHS, returns the same value"
        model_text = (
            "The model is solved with Gurobi~13.0 on four threads to a proven optimum (gap $10^{-6}$), with the "
            "flow-based contiguity constraints of Appendix~\\ref{app:shir} at level~$1$ and without the aggregation "
            "constraint~\\eqref{cons:aggregate}. The optimum of this relaxation has connected superdistricts and "
            f"satisfies~\\eqref{{cons:aggregate}}, so it is an optimum of the model{confirm}. The solve takes "
            f"${'one second' if round(legacy['100']['seconds']) == 1 else num(legacy['100']['seconds']) + ' seconds'}$ "
            f"on grid\\_100 and ${num(legacy['400']['seconds'])}$ seconds on grid\\_400, with $15$ candidate sites for "
            "$10$ units.").replace("$one second$", "one second")
    model_text += (
        " Without any contiguity constraint the optimum is the same on grid\\_100 and "
        f"${100 * drop:.3f}\\%$ lower on grid\\_400, where it splits one district in two: a median objective favours "
        "contiguous districts but does not guarantee them.")

    def solver_name(o):
        return "HiGHS" if (o["solver"] or "").startswith("highs") else "Gurobi"

    proven = [n for n in s if s[n]["proven"]]
    space_text = (" The state-space program carries the flow system at both levels and "
                  "constraint~\\eqref{cons:aggregate}.")
    if proven:
        parts = [f"${num(s[n]['optimum'])}$ on grid\\_{n}, ${100 * (1 - s[n]['optimum'] / m[n]['optimum']):.1f}\\%$ "
                 f"below that of the model" for n in proven]
        space_text += " Its optimum is " + " and ".join(parts)
        by = {solver_name(s[n]) for n in proven}
        if by == {"HiGHS"}:
            space_text += (" (solved with HiGHS, in "
                           + " and ".join(f"${num(s[n]['seconds'])}$" for n in proven) + " seconds)")
        elif by == {"Gurobi"}:
            space_text += (" (" + " and ".join(f"${num(s[n]['seconds'])}$" for n in proven) + " seconds)")
        space_text += (": the wider level-1 window lowers the optimum by little." if len(proven) == 2 else ".")
    for n in s:
        if not s[n]["proven"]:
            lb, ub = s[n].get("lower_bound"), s[n].get("upper_bound")
            bracket = (f"; it lies between ${num(lb)}$ and ${num(ub)}$" if lb and ub else "")
            space_text += (f" \\textbf{{[grid\\_{n}, state space: the optimum is not proven yet{bracket}. "
                           "The solve is the first step of \\texttt{gurobi/RUNBOOK\\_FEASIBLE\\_SETS.md}.]}")
    exact_par = "\\paragraph{Exact solutions.}\n" + model_text + space_text

    star = any(solver_name(s[n]) == "HiGHS" for n in proven)
    table = (
        "\\begin{table}[!htbp]\n\\centering\n\\small\n\\input{tex/tab_milp}\n"
        "\\caption{The sampled ensemble against the exact optimum of objective~\\eqref{eq:milp-median}, on one "
        "feasible set at a time. In the rows ``model'' the program is the model of Section~\\ref{sec:model} and the "
        "chain and the annealer carry constraint~\\eqref{cons:balance} as an acceptance rule; in the rows ``state "
        "space'' the program has the feasible set $\\Omega_{\\mathcal C}$ and the chain and the annealer are run as "
        "they are. The ensemble columns are the median, the $5$--$95\\%$ range and the minimum of the objective over "
        "the post-burn-in states of four chains of $20{,}000$ steps, relative to the optimum of the row. ``Annealed'' "
        "is the best state of eight annealing runs of $10{,}000$ steps."
        + (" An asterisk marks a solve with HiGHS on the container in place of Gurobi." if star else "")
        + "}\n\\label{tab:milp}\n\\end{table}")
    figure = (
        "\\begin{figure}[!htbp]\n\\centering\n\\includegraphics[width=0.9\\linewidth]{figures/sec7/fig_placement.pdf}\n"
        "\\caption{Objective~\\eqref{eq:milp-median} of the sampled plans relative to the exact optimum of the feasible "
        "set they are drawn in, four chains pooled. Filled: the chain inside the feasible set of the model. Outline: "
        "the chain on the state space, where the optimum is available. The solid line is the optimum and the dashed "
        "line the best annealed state in the model.}\n\\label{fig:placement}\n\\end{figure}")

    # ------------------------------------------------------------------ placement
    both = [n for n in s if s[n]["proven"]]
    agree = ""
    if both:
        diff = max(abs(m[n][k] - s[n][k]) for n in both for k in ("q05", "median", "q95"))
        where = "on both grids" if len(both) == 2 else f"on grid\\_{both[0]}"
        agree = (f" The two comparisons give the same picture: {where} the median and the $5$--$95\\%$ range of the "
                 f"ensemble, relative to the optimum of its own feasible set, differ by at most ${math.ceil(100 * diff - 1e-9) / 100:.2f}$ "
                 "between the model and the state space.")
    w10 = m["100"]["share_within_10pct"]
    placement = (
        "\\paragraph{Placement.}\n"
        "Table~\\ref{tab:milp} and Figure~\\ref{fig:placement} place the ensemble. In the model, no sampled plan on "
        f"grid\\_400 is within ${math.floor(100 * (m['400']['min'] - 1) / 5) * 5}\\%$ of the optimum, and "
        + ("fewer than one in a hundred" if w10 < 0.01 else f"${share(w10, 1)}\\%$")
        + " on grid\\_100 "
        + ("is" if w10 < 0.01 else "are")
        + " within $10\\%$. This is what a sample of the feasible set should look like when it is drawn without regard "
        "to the objective: the optimum is an extreme point of a distribution whose bulk is far from it. The mean of "
        f"the objective differs between chains by at most ${up(spread)}\\%$, so the placement is a stable property of "
        f"the sampled law.{agree} For a planner the ensemble therefore answers a different question from the solver. "
        "It shows how much access cost a balanced, contiguous plan gives up when it is not chosen for access cost, "
        "which Section~\\ref{sec:exp-emergency} uses on London, and it takes seconds per thousand plans where a proven "
        "optimum on $400$ units takes a quarter of an hour.")

    # ------------------------------------------------------------------- annealer
    am = {n: m[n]["annealed"] for n in m}
    long_m = m["400"].get("annealed_long")
    long_txt = (f" (${above(long_m['best_over_optimum'], 1)}\\%$ at $T = 200{{,}}000$)"
                if long_m and long_m.get("best_over_optimum") and long_m["runs"] == 8 else "")
    same = json.loads((RES / "feasible_sets_summary.json").read_text())
    mix = annealed_matches_optimum()
    mix_txt = (", with the same capacity mix and the same open level-2 facilities as the optimum" if mix else "")
    infeasible = sum(s[n]["annealed"]["runs"] - s[n]["annealed"]["runs_feasible_for_model"] for n in s)
    total = sum(s[n]["annealed"]["runs"] for n in s)
    free = [n for n in s if s[n]["proven"]]
    free_txt = ""
    if free:
        vals = " and ".join(f"${above(s[n]['annealed']['best_over_optimum'], 1)}\\%$" for n in free)
        on = "" if len(free) == 2 else f" on grid\\_{free[0]}"
        free_txt = (f" Without the rule, the best of the eight runs is {vals} above the optimum over the state "
                    f"space{on}. Of the ${total}$ final states of these runs on the two grids, ${infeasible}$ have a "
                    "district outside the window of the model, so the optimum of the model is not a bound for them.")
    annealer = (
        "\\paragraph{The proposal as an annealer.}\n"
        "To check that the distance is not a limitation of the moves, we run the chain with "
        "objective~\\eqref{eq:milp-median} as an energy: at step $t$ of $T$ an improving proposal is accepted and a "
        "worsening one with probability $\\exp(-\\beta_t\\,\\Delta E/\\sigma)$, with $\\beta_t = t/T$ and $\\sigma$ the "
        "initial energy per unit. Inside the feasible set of the model, that is, with the acceptance rule above, the "
        f"best of eight runs of $T = 10{{,}}000$ steps is ${above(am['100']['best_over_optimum'], 1)}\\%$ above the "
        f"optimum on grid\\_100 and ${above(am['400']['best_over_optimum'], 1)}\\%$ on grid\\_400{long_txt}{mix_txt}, "
        f"and one run takes less than a minute.{free_txt} We use this mode only as a tool: it shows that the moves "
        "reach the neighbourhood of the optimum, and Section~\\ref{sec:exp-emergency} uses it to tighten a bound. It "
        "is a crude annealer and the paper makes no claim for it as an optimizer.")

    # ---------------------------------------------------------------------- scope
    assert R["reachable_in_model"] == R["reachable_plans"] and R["optimal_plans_of_state_space_reachable"] == 0
    assert R["optimal_plans_of_model_reachable"] == R["optimal_plans_of_model"]
    gap = R["minimum"]["model"] / R["minimum"]["state_space"] - 1
    scope = (
        "\\paragraph{Scope.}\n"
        "The optimum over the state space is a bound that the chain need not attain, because the chain does not reach "
        "every state of $\\Omega_{\\mathcal C}$. On the $4\\times4$ grid of Section~\\ref{sec:exp-enumeration}, where "
        f"the reachable set is known, all ${R['reachable_plans']}$ reachable plans lie in the feasible set of the "
        f"model, they are ${share(R['reachable_plans'] / R['model_plans'])}\\%$ of its ${R['model_plans']}$ plans, and "
        "they include "
        + ("both optimal plans" if R["optimal_plans_of_model"] == 2 else "every optimal plan")
        + " of the model. The optimum over the state space is "
        f"${100 * (1 - R['minimum']['state_space'] / R['minimum']['model']):.1f}\\%$ lower and is not reachable, and "
        f"neither is any of the ${R['state_space_plans_better_than_best_reachable']}$ plans of "
        "$\\Omega_{\\mathcal C}$ that improve on the best reachable one. The comparison in the model is therefore the "
        "sharper of the two, and the one in the state space a bound from below. The grids have near-uniform demand, "
        "on which the optimum uses single-unit districts only. On a variant of grid\\_400 with two demand peaks of "
        "$1.4\\,w$ the optimum uses two-unit districts around the peaks ($1{,}455$ seconds), but the peaks exceed the "
        "granularity floor of Section~\\ref{sec:capacitated} by an order of magnitude and the sampler cannot build an "
        "initial plan at this tolerance; such an instance needs a larger capacity unit, as in the London calibration.")

    return ("% =========================================================================\n\n"
            + "\n\n".join([finding, intro, one_set, exact_par, table, figure, placement, annealer, scope]) + "\n\n")


def annealed_matches_optimum() -> bool:
    """Do the best annealed plans in the model have the capacity mix and the level-2 facilities of the optimum?"""
    g = REPO / "falcomchain_experiments/gurobi"
    for n in ("100", "400"):
        opt = json.loads((g / f"solution_{n}_median_shir.json").read_text())
        ann = json.loads((g / f"solution_{n}_falcom_model_multistart_best_final.json").read_text())

        def caps(sol, key):
            return sorted((int(j), int(c)) for j, c in sol[key].items() if int(c) > 0)

        if sorted(c for _, c in caps(opt, "c1")) != sorted(c for _, c in caps(ann, "c1")):
            return False
        if caps(opt, "c2") != caps(ann, "c2"):
            return False
    return True


def milp(p) -> None:
    """Replace the section between its heading and the London section, and the sentences that refer to it."""
    text = p.text
    a = text.index(START) + len(START)
    b = text.index(END)
    new = section()
    if text[a:b] != new:
        p.text = text[:a] + new + text[b:]
        p.changed += 1

    # the enumeration experiment no longer answers a question the rules section leaves open
    p.rep(
        "Proposition~\\ref{prop:effective} is a guarantee that every sampled state satisfies, not a description of the support, and this instance answers in the negative the question, left open in Section~\\ref{sec:rules}, of whether every state that satisfies the rule is reachable.",
        "Proposition~\\ref{prop:effective} is a guarantee that every sampled state satisfies, not a description of the support: not every state that satisfies the rule is reachable. On this instance the support lies inside the smaller feasible set of the model of Section~\\ref{sec:model}, a point that Section~\\ref{sec:exp-milp} takes up.")

    # hardware: only the Gurobi solves ran on the laptop
    p.rep(
        "The exact solver and the annealing runs of Section~\\ref{sec:exp-milp} ran on a laptop with an Apple M3 processor, which is about twice as fast per core. Timings are therefore compared only within one machine.",
        "The Gurobi solves of Section~\\ref{sec:exp-milp} ran on a laptop with an Apple M3 processor, which is about twice as fast per core; the other runs of that section ran on the container. Timings are therefore compared only within one machine.")

    # appendix: which flow systems the solves carry
    P = json.loads((TEX / "placement_numbers.json").read_text())
    complete = all(exact(P[n]["model"], "gurobi, complete model") for n in ("100", "400"))
    old = ("The runs of Section~\\ref{sec:exp-milp} impose the system at level~$1$ only, which keeps the model at $O(|F^{1}|\\cdot|E^{1}|)$ flow variables and capacity constraints plus $O(|F^{1}|\\cdot|V^{1}|)$ conservation constraints, and check level-2 contiguity on the returned solution. The level-1 model is a relaxation of the two-level model, so an optimum of it whose superdistricts are connected is also an optimum of the two-level model.")
    partial = ("The solves of the model in Section~\\ref{sec:exp-milp} impose the system at level~$1$ only, which keeps the program at $O(|F^{1}|\\cdot|E^{1}|)$ flow variables and capacity constraints plus $O(|F^{1}|\\cdot|V^{1}|)$ conservation constraints, and check level-2 contiguity on the returned solution: the level-1 program is a relaxation of the two-level one, so an optimum of it whose superdistricts are connected is also an optimum of the two-level program. The state-space program of that section imposes the system at both levels.")
    full = ("The solves of Section~\\ref{sec:exp-milp} impose the system at both levels, with $O\\bigl((|F^{1}|+|F^{2}|)\\cdot|E^{1}|\\bigr)$ flow variables and capacity constraints plus $O\\bigl((|F^{1}|+|F^{2}|)\\cdot|V^{1}|\\bigr)$ conservation constraints. Imposing it at level~$1$ only gives a relaxation, and an optimum of the relaxation whose superdistricts are connected is also an optimum of the two-level program.")
    want = full if complete else partial
    for cur in (old, partial, full):
        if cur in p.text and cur != want:
            p.text = p.text.replace(cur, want)
            p.changed += 1
