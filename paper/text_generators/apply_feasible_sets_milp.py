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


def opened(sol, key):
    """The open facilities of a stored solution at one level (``c1`` or ``c2``), with their capacities."""
    return sorted((int(j), int(c)) for j, c in sol[key].items() if int(c) > 0)


def section() -> str:
    P = json.loads((TEX / "placement_numbers.json").read_text())
    R = json.loads((RES / "reachable_vs_feasible_sets_4x4.json").read_text())
    milp = {r["instance"]: r for r in json.loads((RES / "milp_summary.json").read_text())["rows"]}
    m = {n: P[n]["model"] for n in ("100", "400")}
    s = {n: P[n]["state-space"] for n in ("100", "400")}
    F = P["formulation"]["4x4"]
    assert F["all_checks_pass"] and all(F[k]["coincide"] for k in ("model", "state-space"))
    assert F["window_code_agrees_with_paper_formulas"]
    for n in ("100", "400"):
        assert s[n]["states_compared"] == s[n]["states"], "a state of the chain is outside the state space"
        assert m[n]["with_rule"]["states_compared"] == m[n]["with_rule"]["states"]
        assert m[n]["annealed"]["all_feasible"] and s[n]["annealed"]["all_feasible"]
        assert m[n]["proven"], "the optimum of the model must be proven"
    states = s["100"]["states"]

    def r1(o, key):                  # ratio to a proven optimum
        lo, hi = o["ratio"][key]
        assert abs(lo - hi) < 1e-12
        return lo

    # ---------------------------------------------------------------- finding
    finding = (
        "\\emph{Finding.} Every comparison in this section is between plans and the exact optimum of a program for "
        "which each of those plans is feasible. On the two grids that the exact solver can handle, nine sampled "
        f"plans in ten lie between ${above(r1(m['100'], 'q05'))}$ and ${above(r1(m['100'], 'q95'))}\\%$ above the "
        f"optimum of a median objective on grid\\_100 and between ${above(r1(m['400'], 'q05'))}$ and "
        f"${above(r1(m['400'], 'q95'))}\\%$ on grid\\_400, with the median plan at "
        f"${above(r1(m['100'], 'median'))}$ and ${above(r1(m['400'], 'median'))}\\%$. Run as an annealer inside the "
        f"same feasible set, the proposal comes within ${above(m['100']['annealed']['ratio'][0], 1)}\\%$ of the "
        f"optimum on grid\\_100 and ${above(m['400']['annealed']['ratio'][0], 1)}\\%$ on grid\\_400: most of the "
        "distance is a property of sampling without an objective.")

    first = sorted({x for n in s for x in s[n]["first_accepted_step"]})
    first_txt = (f"step ${first[0]}$" if len(first) == 1 else
                 "step " + " or ".join(f"${x}$" for x in first)) + " of every chain"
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
        "on every state of four sampling chains of $20{,}000$ steps on each grid. A chain starts from a level-1 "
        "plan drawn by one recursion on the whole grid; its level-2 grouping is drawn at the first accepted step, "
        f"which is {first_txt}, and the first fifth of every chain is discarded as burn-in.")

    # ---------------------------------------------------------- one feasible set
    out = {n: 1 - m[n]["share_compared"] for n in m}
    rule = {n: m[n]["with_rule"] for n in m}
    rej = {n: mean(rule[n]["rejected_by_rule"]) for n in m}
    acc_rule = {n: mean(rule[n]["acceptance"]) for n in m}
    acc_free = {n: mean(s[n]["acceptance"]) for n in s}
    others = [k for k in P["formulation"] if k != "4x4"]
    assert all(P["formulation"][k]["all_checks_pass"] for k in others)
    assert all(P["formulation"][k]["window_code_agrees_with_paper_formulas"] for k in others)
    adds = [(name, what) for name, what in (
        ("3x6", "plans with three superdistricts"),
        ("3x4-slack", "a model whose coverage constraint is slack"),
        ("3x4-eps", "unequal tolerances"),
        ("3x4-f2", "fewer level-2 than level-1 sites"),
        ("3x4-centre", "windows centred away from $w$")) if name in others]
    further = ""
    if adds:
        words = {1: "one", 2: "two", 3: "three", 4: "four", 5: "five", 6: "six", 7: "seven"}
        count = words.get(len(others), str(len(others)))
        listed = [what for _name, what in adds]
        listing = listed[0] if len(listed) == 1 else ", ".join(listed[:-1]) + " and " + listed[-1]
        further = (f" The same comparison gives the same result on {count} further small "
                   f"grid{'s' if len(others) > 1 else ''}, which add what this one lacks: {listing}.")
    one_set = (
        "\\paragraph{One feasible set.}\n"
        "An optimum bounds the objective of a plan only if the plan is feasible for the program that was solved, and "
        "the model of Section~\\ref{sec:model} and the state space $\\Omega_{\\mathcal C}$ are different feasible "
        "sets (Section~\\ref{sec:rules}). At level~$1$ the window $(1 \\pm \\varepsilon^1)\\,w\\,c$ of "
        "constraint~\\eqref{cons:balance} is narrower than that of the state space, and "
        f"${share(out['100'])}\\%$ of the states of the chain on grid\\_100 and ${share(out['400'])}\\%$ on grid\\_400 "
        "have a district outside it. We therefore make the comparison twice, each time on a single feasible set.\n"
        "\\begin{itemize}[nosep]\n"
        "  \\item \\emph{In the model.} The program is the model, constraints~\\eqref{cons:assignment}--"
        "\\eqref{cons:integrality}. The plans are the states of the chain that are feasible for it, "
        f"${share(m['100']['share_compared'])}\\%$ of the post-burn-in states on grid\\_100 and "
        f"${share(m['400']['share_compared'])}\\%$ on grid\\_400.\n"
        "  \\item \\emph{In the state space.} The program is the one whose feasible set is "
        "$\\Omega_{\\mathcal C}$: coverage~\\eqref{cons:coverage} at equality and, at level~$1$, "
        "constraint~\\eqref{cons:balance} replaced by~\\eqref{cons:balance-rule}. The plans are all states of the "
        "chain.\n"
        "\\end{itemize}\n"
        "Two checks stand behind the phrase ``one feasible set''. First, a checker that shares no code with the "
        "sampler or the solver evaluates the constraints of either program on a given plan in exact arithmetic. It "
        "is run on every state of every chain and decides which states enter the first comparison; it accepts all "
        f"${num(states)}$ post-burn-in states of the four chains of each grid for the state-space program, and every "
        "annealed state reported below for the program it is compared with. Second, on the $4\\times4$ grid with "
        "mixed demand of Section~\\ref{sec:exp-enumeration} we list the plans of each feasible set by exact cover, "
        "with the windows written out as Section~\\ref{sec:graph} states them, and separately every integer solution "
        "of each program with the solution pool of the solver. The "
        f"${num(F['model']['integer_solutions_of_program'])}$ integer solutions of the model are the placements of "
        f"facilities in exactly the ${num(F['model']['plans_enumerated'])}$ plans of its feasible set, and the "
        f"${num(F['state-space']['integer_solutions_of_program'])}$ solutions of the state-space program those in "
        f"exactly the ${num(F['state-space']['plans_enumerated'])}$ plans of $\\Omega_{{\\mathcal C}}$, which are the "
        f"${num(F['state-space']['level1_states_enumerated'])}$ level-1 states of Section~\\ref{{sec:exp-enumeration}} "
        f"with their groupings; in both cases the optimum of the program equals the minimum over the list.{further}"
        "\n\n"
        "As a control of the first comparison we also run the chain with constraint~\\eqref{cons:balance} at "
        "level~$1$ as an acceptance rule: a proposal that leaves a district outside $(1 \\pm \\varepsilon^1)\\,w\\,c$ "
        "is rejected and the chain holds its state, so that after its first accepted step the chain stays inside "
        "the feasible set of the model. At level~$2$ the proposal already enforces the window of the model, because "
        f"the grids centre it at $w$. The rule rejects ${share(rej['100'])}\\%$ of the proposals on grid\\_100 and "
        f"${share(rej['400'])}\\%$ on grid\\_400, which lowers the acceptance from ${acc_free['100']:.2f}$ to "
        f"${acc_rule['100']:.2f}$ and from ${acc_free['400']:.2f}$ to ${acc_rule['400']:.2f}$, and the checker "
        "accepts every post-burn-in state of these chains for the model. Their ensemble is placed as in the first "
        f"comparison: the median is ${rule['100']['ratio']['median']:.2f}$ and ${rule['400']['ratio']['median']:.2f}$ "
        f"times the optimum and the $5$--$95\\%$ range ${rule['100']['ratio']['q05']:.2f}$--"
        f"${rule['100']['ratio']['q95']:.2f}$ and ${rule['400']['ratio']['q05']:.2f}$--"
        f"${rule['400']['ratio']['q95']:.2f}$.")

    # ------------------------------------------------------------ exact solutions
    def solver_name(o):
        return "HiGHS" if (o["solver"] or "").startswith("highs") else "Gurobi"

    legacy = {n: exact(m[n], "gurobi, without (9) and level-2 contiguity") for n in m}
    complete = {n: exact(m[n], "gurobi, complete model") for n in m}
    highs_complete = {n: exact(m[n], "highs, complete model") for n in m}
    noshir = {n: milp[n]["milp"]["noshir"]["obj"] for n in m}
    drop = 1 - noshir["400"] / m["400"]["optimum"]
    if all(complete.values()):
        both = all(s[n]["proven"] and solver_name(s[n]) == "Gurobi" for n in s)
        model_text = (
            ("Both programs are" if both else "The model is")
            + " solved with Gurobi~13.0 on four threads to a proven optimum (gap $10^{-6}$), with the "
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
        assert all(legacy.values())
        second = [n for n in m if highs_complete[n]]          # agreement is enforced by summarize_feasible_sets.py
        confirm = ""
        if second:
            where = " and ".join(f"grid\\_{n}" for n in second)
            confirm = f"; on {where} a solve of the complete model with a second solver, HiGHS, returns the same value"
        one = round(legacy["100"]["seconds"]) == 1
        model_text = (
            "The model is solved with Gurobi~13.0 on four threads to a proven optimum (gap $10^{-6}$), with the "
            "flow-based contiguity constraints of Appendix~\\ref{app:shir} at level~$1$ and without the aggregation "
            "constraint~\\eqref{cons:aggregate}. The optimum of this relaxation has connected superdistricts and "
            f"satisfies~\\eqref{{cons:aggregate}}, so it is an optimum of the model{confirm}. The solve takes "
            + ("one second" if one else f"${num(legacy['100']['seconds'])}$ seconds")
            + f" on grid\\_100 and ${num(legacy['400']['seconds'])}$ seconds on grid\\_400, with $15$ candidate sites "
            "for $10$ units.")
    model_text += (
        " Without any contiguity constraint the optimum is the same on grid\\_100 and "
        f"${100 * drop:.3f}\\%$ lower on grid\\_400, where it splits one district in two: a median objective favours "
        "contiguous districts but does not guarantee them.")

    proven = [n for n in s if s[n]["proven"]]
    below = {n: f"${100 * (1 - s[n]['optimum'] / m[n]['optimum']):.1f}\\%$" for n in proven}
    if all(complete.values()) and all(s[n]["proven"] and solver_name(s[n]) == "Gurobi" for n in s):
        # the first sentence of the paragraph already says what both programs carry
        space_text = (
            f" The optimum of the state-space program is ${num(s['100']['optimum'])}$ on grid\\_100 "
            f"(${num(s['100']['seconds'])}$ seconds), {below['100']} below that of the model, and "
            f"${num(s['400']['optimum'])}$ on grid\\_400 (${num(s['400']['seconds'])}$ seconds), "
            f"{below['400']} below it.")
    else:
        space_text = (" The state-space program carries the flow system at both levels and "
                      "constraint~\\eqref{cons:aggregate}.")
        for n in proven:
            by = solver_name(s[n])
            how = "proven with HiGHS" if by == "HiGHS" else f"${num(s[n]['seconds'])}$ seconds"
            space_text += (f" Its optimum on grid\\_{n} is ${num(s[n]['optimum'])}$ ({how}), "
                           f"{below[n]} below that of the model.")
    for n in s:
        if not s[n]["proven"]:
            lb, ub = s[n]["lower_bound"], s[n]["upper_bound"]
            assert lb and ub and ub == m[n]["optimum"]
            space_text += (
                f" On grid\\_{n} its optimum is bracketed and not yet proven: HiGHS stops at its time limit with the "
                f"lower bound ${num(lb)}$, and the optimal plan of the model, of value ${num(ub)}$, is feasible for "
                f"the program. The optimum is therefore at most ${100 * (1 - lb / ub):.1f}\\%$ below that of the "
                "model, and the entries of that row of Table~\\ref{tab:milp} are the intervals that the bracket "
                "implies.")
    # what the optimal plans of the two programs have in common
    g = REPO / "falcomchain_experiments/gurobi"
    alike = ""
    if len(proven) == 2:
        quoted = {n: {k: next(e for e in o[n]["exact"] if e["file"] == o[n]["source"])
                      for k, o in (("model", m), ("space", s))} for n in m}
        plans = {n: {k: json.loads((g / quoted[n][k]["file"]).read_text()) for k in quoted[n]} for n in m}
        same = all(opened(plans[n]["model"], key) == opened(plans[n]["space"], key)
                   for n in m for key in ("c1", "c2"))
        outside = all(not quoted[n]["space"]["feasible_for_model"] for n in m)
        if same and outside:
            lo_s, hi_s = quoted["400"]["space"]["loads"]
            lo_m, hi_m = quoted["400"]["model"]["loads"]
            alike = (
                " On both grids the optimal plans returned for the two programs open the same facilities with the "
                "same capacities at both levels and differ in the district boundaries: the plan of the state-space "
                f"program is infeasible for the model, with district loads between ${lo_s:.2f}$ and ${hi_s:.2f}$ of "
                f"their capacity on grid\\_400, where those of the model's plan lie between ${lo_m:.2f}$ and "
                f"${hi_m:.2f}$.")
    # a second solver (summarize_feasible_sets.py stops when two proven solves of one set disagree)
    second_solver = ""
    if all(complete.values()):
        highs_space = {n: exact(s[n], "highs, state-space program") for n in s}
        agreed = [n for n in m if highs_complete[n] and highs_space[n]]
        for n in agreed:
            assert highs_complete[n]["objective"] == m[n]["optimum"]
            assert highs_space[n]["objective"] == s[n]["optimum"]
        if agreed:
            where = " and ".join(f"grid\\_{n}" for n in agreed)
            second_solver = f" On {where} a second solver, HiGHS, proves the same optimum for both programs."
    exact_par = "\\paragraph{Exact solutions.}\n" + model_text + space_text + alike + second_solver

    star = any(solver_name(s[n]) == "HiGHS" for n in proven)
    dagger = any(not s[n]["proven"] for n in s)
    table = (
        "\\begin{table}[!htbp]\n\\centering\n\\small\n\\input{tex/tab_milp}\n"
        "\\caption{The sampled plans against the exact optimum of objective~\\eqref{eq:milp-median}, on one feasible "
        "set at a time. In the rows ``model'' the program is the model of Section~\\ref{sec:model} and the plans are "
        "the states of the chain that are feasible for it, whose share is given; in the rows ``state space'' the "
        "program has the feasible set $\\Omega_{\\mathcal C}$ and the plans are all states of the chain. The columns "
        "give the median, the $5$--$95\\%$ range and the minimum of the objective over the post-burn-in states of "
        "four chains of $20{,}000$ steps, relative to the optimum of the row. ``Annealed'' is the best state of "
        "eight annealing runs of $10{,}000$ steps, which carry constraint~\\eqref{cons:balance} as an acceptance "
        "rule in the rows ``model''."
        + (" $^{\\ast}$Proven with HiGHS in place of Gurobi." if star else "")
        + (" $^{\\dagger}$Bracket of an optimum that is not yet proven; the ratios of that row are the intervals it "
           "implies." if dagger else "")
        + "}\n\\label{tab:milp}\n\\end{table}")
    outline = ("" if len(proven) == 2 else f", on grid\\_{proven[0]}, where that optimum is proven"
               ) if proven else None
    figure = (
        "\\begin{figure}[!htbp]\n\\centering\n\\includegraphics[width=0.9\\linewidth]{figures/sec7/fig_placement.pdf}\n"
        "\\caption{Objective~\\eqref{eq:milp-median} of the sampled plans relative to the exact optimum of the feasible "
        "set they are compared in, four chains pooled. Filled: the states that are feasible for the model, relative "
        "to the optimum of the model."
        + (f" Outline: all states, relative to the optimum over the state space{outline}." if outline is not None
           else "")
        + " The solid line is the optimum and the dashed line the best annealed state in the model.}\n"
        "\\label{fig:placement}\n\\end{figure}")

    # ------------------------------------------------------------------ placement
    agree = ""
    if proven:
        diff = max(abs(r1(m[n], k) - r1(s[n], k)) for n in proven for k in ("q05", "median", "q95"))
        where = "on both grids" if len(proven) == 2 else f"on grid\\_{proven[0]}"
        agree = (f" The two comparisons give the same picture: {where} the median and the ends of the $5$--$95\\%$ "
                 "range, each relative to the optimum of its own feasible set, differ by at most "
                 f"${math.ceil(100 * diff - 1e-9) / 100:.2f}$ between the model and the state space.")
    t400 = [(complete["400"] or legacy["400"])["seconds"]]
    if s["400"]["proven"] and solver_name(s["400"]) == "Gurobi":
        t400.append(s["400"]["seconds"])
    minutes = sorted({round(t / 60) for t in t400})
    solve_time = (f"${minutes[0]}$ minutes" if len(minutes) == 1 else
                  f"between ${minutes[0]}$ and ${minutes[-1]}$ minutes, depending on the program")
    w10 = m["100"]["share_within_10pct"]
    spread = max(max(m[n]["chain_mean_spread"], s[n]["chain_mean_spread"]) for n in m)
    placement = (
        "\\paragraph{Placement.}\n"
        "Table~\\ref{tab:milp} and Figure~\\ref{fig:placement} place the ensemble. In the model, no sampled plan on "
        f"grid\\_400 is within ${math.floor(100 * (r1(m['400'], 'min') - 1) / 5) * 5}\\%$ of the optimum, and "
        + ("fewer than one in a hundred" if w10 < 0.01 else f"${share(w10, 1)}\\%$")
        + " on grid\\_100 "
        + ("is" if w10 < 0.01 else "are")
        + " within $10\\%$. This is what a sample of the feasible set should look like when it is drawn without regard "
        "to the objective: the optimum is an extreme point of a distribution whose bulk is far from it. The means of "
        f"the objective over the four chains differ by at most ${up(spread)}\\%$ in either comparison, so the "
        f"placement does not depend on the chain.{agree} For a planner the ensemble therefore answers a different "
        "question from the solver. It shows how much access cost a balanced, contiguous plan gives up when it is not "
        "chosen for access cost, which Section~\\ref{sec:exp-emergency} uses on London, and it takes seconds per "
        f"thousand plans where a proven optimum on $400$ units takes {solve_time}.")

    # ------------------------------------------------------------------- annealer
    am = {n: m[n]["annealed"] for n in m}
    fallback = max(o[n][k]["max_fallback_share"] for o in (m, s) for n in ("100", "400")
                   for k in ("annealed", "annealed_long")
                   if o[n].get(k) and o[n][k].get("max_fallback_share") is not None)
    never_100 = all((o["100"][k]["max_fallback_share"] or 0) == 0 for o in (m, s) for k in ("annealed", "annealed_long")
                    if o["100"].get(k) and o["100"][k].get("max_fallback_share") is not None)
    fallback_txt = (f"which happens on fewer than ${math.ceil(100 * fallback)}\\%$ of the steps on grid\\_400"
                    + (" and never on grid\\_100" if never_100 else ""))
    infeasible = sum(s[n]["annealed"]["runs"] - s[n]["annealed"]["runs_feasible_for_model"] for n in s)
    total = sum(s[n]["annealed"]["runs"] for n in s)
    mix_txt = (", with the same capacity mix and the same open level-2 facilities as the optimum"
               if annealed_matches_optimum() else "")
    slow = max(am[n]["seconds_range"][1] for n in am)
    time_txt = "about a minute" if slow <= 90 else f"up to ${num(slow)}$ seconds"
    longs = {n: m[n].get("annealed_long") for n in m}
    longs = {n: v for n, v in longs.items() if v and v["runs"] == 8 and v.get("all_feasible")}
    long_txt = ""
    if longs:
        minutes = max(v["seconds_range"][1] for v in longs.values()) / 60
        parts = []
        for n in ("100", "400"):
            if n in longs:
                x = longs[n]["ratio"][0]
                tail = "" if parts and "above the optimum" in parts[0] else " above the optimum"
                parts.append(("the optimum itself" if abs(x - 1) < 1e-12 else f"${above(x, 1)}\\%${tail}")
                             + f" on grid\\_{n}")
        long_txt = (f" With $T = 200{{,}}000$, up to ${math.ceil(minutes)}$ minutes a run, the best of eight runs is "
                    + " and ".join(parts) + ".")
    free = []
    for n, target in (("100", "the optimum over the state space"), ("400", "it")):
        lo, hi = s[n]["annealed"]["ratio"]
        free.append((f"${above(lo, 1)}\\%$" if abs(lo - hi) < 1e-12 else
                     f"between ${above(lo, 1)}$ and ${above(hi, 1)}\\%$") + f" above {target} on grid\\_{n}")
    verdict = ""
    if set(longs) == {"100", "400"}:
        a100, a400 = am["100"]["ratio"][0], am["400"]["ratio"][0]
        l100, l400 = longs["100"]["ratio"][0], longs["400"]["ratio"][0]
        verdict = (
            f" The annealer thus closes the distance to the optimum almost entirely on grid\\_100 and most of it on "
            f"grid\\_400, from ${above(r1(m['400'], 'median'))}\\%$ for the median sampled plan to "
            f"${above(min(a400, l400))}\\%$. A budget twenty times larger "
            + ("does not improve its best state on grid\\_100" if l100 >= a100 else
               f"improves its best state by ${100 * (a100 - l100):.1f}$ points on grid\\_100")
            + " and "
            + ("does not improve it on grid\\_400" if l400 >= a400 else
               f"improves it by ${100 * (a400 - l400):.1f}$ points on grid\\_400")
            + ", so the remaining distance is not a matter of run length; whether it is a limit of this annealing "
            "schedule or of the moves, the experiment does not decide.")
    annealer = (
        "\\paragraph{The proposal as an annealer.}\n"
        "To see how much of the distance the moves can close, we run the chain with "
        "objective~\\eqref{eq:milp-median} as an energy: at step $t$ of $T$ an improving proposal is accepted and a "
        "worsening one with probability $\\exp(-\\beta_t\\,\\Delta E/\\sigma)$, with $\\beta_t = t/T$ and $\\sigma$ the "
        "initial energy per unit. The annealer uses the proposal of the sampler, except that when the supergraph "
        "recursion fails it keeps the current level-2 grouping and re-cuts one of its superdistricts, "
        f"{fallback_txt}. For the comparison in the model it carries constraint~\\eqref{{cons:balance}} at level~$1$ "
        "as an acceptance rule, because its best state has to be feasible for the program: without the rule, "
        f"${infeasible}$ of the ${total}$ final states of the runs on the two grids have a district outside the "
        "window of the model. With the rule, the best of eight runs of $T = 10{,}000$ steps is "
        f"${above(am['100']['ratio'][0], 1)}\\%$ above the optimum of the model on grid\\_100 and "
        f"${above(am['400']['ratio'][0], 1)}\\%$ on grid\\_400{mix_txt}; a run takes {time_txt}.{long_txt} Without "
        f"the rule, the best of eight runs of $T = 10{{,}}000$ steps is {free[0]} and {free[1]}.{verdict} We use this "
        "mode only as a tool, and Section~\\ref{sec:exp-emergency} uses it to tighten a bound. It is a crude annealer "
        "and the paper makes no claim for it as an optimizer.")

    # ---------------------------------------------------------------------- scope
    assert R["reachable_in_model"] == R["reachable_plans"] and R["optimal_plans_of_state_space_reachable"] == 0
    assert R["optimal_plans_of_model_reachable"] == R["optimal_plans_of_model"]
    scope = (
        "\\paragraph{Scope.}\n"
        "Each optimum is a lower bound for the plans it is compared with, and neither is known to be attained by the "
        "chain on the grids, where the reachable set cannot be listed. On the $4\\times4$ grid of "
        "Section~\\ref{sec:exp-enumeration} it can. There all "
        f"${R['reachable_plans']}$ reachable plans are feasible for the model, they are "
        f"${share(R['reachable_plans'] / R['model_plans'])}\\%$ of its ${R['model_plans']}$ plans, and they include "
        + ("both optimal plans" if R["optimal_plans_of_model"] == 2 else "every optimal plan")
        + " of the model, whereas the optimum over the state space is "
        f"${100 * (1 - R['minimum']['state_space'] / R['minimum']['model']):.1f}\\%$ below the best reachable plan, and "
        f"${R['state_space_plans_better_than_best_reachable']}$ plans of $\\Omega_{{\\mathcal C}}$ are better than "
        "that plan. An "
        "optimum over the state space can thus be out of the chain's reach, which is a reason to report the "
        "comparison in the model beside it. The grids have near-uniform demand, "
        "on which the optimum uses single-unit districts only. On a variant of grid\\_400 with two demand peaks of "
        "$1.4\\,w$ the optimum uses two-unit districts around the peaks ($1{,}455$ seconds), but the peaks exceed the "
        "granularity floor of Section~\\ref{sec:capacitated} by an order of magnitude and the sampler cannot build an "
        "initial plan at this tolerance; such an instance needs a larger capacity unit, as in the London calibration.")

    return ("% =========================================================================\n\n"
            + "\n\n".join([finding, intro, one_set, exact_par, table, figure, placement, annealer, scope]) + "\n\n")


def annealed_matches_optimum() -> bool:
    """Do the best annealed plans in the model have the capacity mix and the level-2 facilities of the optimum?"""
    g = REPO / "falcomchain_experiments/gurobi"
    P = json.loads((TEX / "placement_numbers.json").read_text())
    for n in ("100", "400"):
        opt = json.loads((g / P[n]["model"]["source"]).read_text())
        ann = json.loads((g / f"solution_{n}_falcom_model_multistart_best_final.json").read_text())
        if sorted(c for _, c in opened(opt, "c1")) != sorted(c for _, c in opened(ann, "c1")):
            return False
        if opened(opt, "c2") != opened(ann, "c2"):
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
        "Proposition~\\ref{prop:effective} is a guarantee that every sampled state satisfies, not a description of the support: not every state that satisfies the rule is reachable. On this instance every reachable plan is also feasible for the model of Section~\\ref{sec:model}, whose level-1 window is narrower, a point that Section~\\ref{sec:exp-milp} takes up.")

    # hardware: only the Gurobi solves ran on the laptop
    p.rep(
        "The exact solver and the annealing runs of Section~\\ref{sec:exp-milp} ran on a laptop with an Apple M3 processor, which is about twice as fast per core. Timings are therefore compared only within one machine.",
        "The Gurobi solves of Section~\\ref{sec:exp-milp} and its annealing runs without the acceptance rule ran on a laptop with an Apple M3 processor, which is about twice as fast per core; the other runs of that section ran on the container. Timings are therefore compared only within one machine.")

    # the instance table: the run length of this section
    p.rep(
        "the grids are also run for $10{,}000$ steps in the scaling sweep of Section~\\ref{sec:exp-scalability}.}",
        "the grids are also run for $10{,}000$ steps in the scaling sweep of Section~\\ref{sec:exp-scalability}, and grid\\_100 and grid\\_400 as four chains of $20{,}000$ steps in Section~\\ref{sec:exp-milp}.}")

    # the abstract: the annealer is compared inside the feasible set of the program
    P0 = json.loads((TEX / "placement_numbers.json").read_text())
    a100 = math.ceil(100 * (P0["100"]["model"]["annealed"]["ratio"][0] - 1))
    a400 = math.ceil(100 * (P0["400"]["model"]["annealed"]["ratio"][0] - 1))
    import re
    pattern = re.compile(r"on grids of \$100\$ and \$400\$ basic units, where.*?(?:mixed-integer program|proven optima)\.\s*\n",
                         re.S)
    found = pattern.findall(p.text)
    assert len(found) == 1, found
    want = ("on grids of $100$ and $400$ basic units, where, confined to the feasible set of the \n"
            f"    mixed-integer program, it comes within ${a100}\\%$ and ${a400}\\%$ of the proven optima. \n")
    if found[0] != want:
        p.text = p.text.replace(found[0], want)
        p.changed += 1

    # the introduction: what a proven optimum of the model costs on the larger grid
    solve = (exact(P0["400"]["model"], "gurobi, complete model")
             or exact(P0["400"]["model"], "gurobi, without (9) and level-2 contiguity"))
    pattern = re.compile(r"a proven optimum takes (.*?) on a grid of \$400\$ units with \$15\$ candidate")
    found = pattern.findall(p.text)
    assert len(found) == 1, found
    want = f"${round(solve['seconds'] / 60)}$ minutes"
    if found[0] != want:
        p.text = p.text.replace(f"a proven optimum takes {found[0]} on a grid of", f"a proven optimum takes {want} on a grid of")
        p.changed += 1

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
