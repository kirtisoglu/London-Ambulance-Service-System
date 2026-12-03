"""
One feasible set for the exact comparison: the edits to the manuscript.

Part 1 (this file, ``--part rules``): the definition of the feasible state
space in Section "Constraint Rules and Feasibility".

* coverage is an equality (the chain conserves the total capacity);
* the centre of the balance windows is named (``w`` on the synthetic grids);
  the same is said where Section 3 passes the target to the level-2 call;
* every superdistrict contains a level-2 candidate site;
* anchoring (7) is listed among the constraints the encoding satisfies;
* the level-1 window is written as the linear constraint (6') in the
  variables of the model, and the state space is stated as the feasible set
  of constraints (1)-(10) with (5) at equality and (6) replaced by (6');
* the statement that reachability is open is replaced by the result of the
  enumeration experiment.
* Section 3 calls the nominal window of a recursion call by its own name and
  says that the rule of the state space follows from it.

Part 2 (``--part milp``) rewrites Section "The Ensemble Relative to an Exact
Optimum" from the numbers of ``make_sec7_grids.py``.

Every replacement is exact and asserted, and the script is idempotent: a
second run finds the new text and changes nothing.

    python paper/text_generators/apply_feasible_sets.py --part rules
"""
from __future__ import annotations

import argparse
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TEX = ROOT / "sources" / "main_arxiv.tex"


class Patch:
    def __init__(self, text: str):
        self.text = text
        self.changed = 0

    def rep(self, old: str, new: str) -> None:
        if new in self.text:
            return                                   # already applied
        assert self.text.count(old) == 1, (self.text.count(old), old[:100])
        self.text = self.text.replace(old, new)
        self.changed += 1


def rules(p: Patch) -> None:
    # the table of contents before the abstract, as in the authors' current file
    p.rep("\\maketitle\n\n\\begin{abstract}", "\\maketitle\n\\setcounter{tocdepth}{2}\n\\tableofcontents\n\n\\begin{abstract}")
    p.rep("\\end{abstract}\n\n\\setcounter{tocdepth}{2}\n\\tableofcontents\n\n", "\\end{abstract}\n\n\n\n")

    # anchoring among the constraints the encoding satisfies
    p.rep(
        "  \\item \\textbf{Facility-capacity link}~\\eqref{cons4}: the opening decision of a facility is tied to its capacity level by the definition of the assignment function $f^{\\ell}$.\n",
        "  \\item \\textbf{Facility-capacity link}~\\eqref{cons4}: the opening decision of a facility is tied to its capacity level by the definition of the assignment function $f^{\\ell}$.\n"
        "  \\item \\textbf{Anchoring}~\\eqref{cons:anchor}: $f^\\ell$ maps a district to a candidate site inside it, so an open facility serves the unit it stands in.\n")

    # the centre of the windows
    p.rep(
        "Let $\\bar d = d/\\lceil d/w\\rceil$ be the demand per unit of capacity. Every superdistrict",
        "Let $\\bar d$ be the demand per unit of capacity on which the windows are centred, the target handed to the proposal: $\\bar d = d/\\lceil d/w\\rceil$, except on the synthetic grids of Section~\\ref{sec:experiments}, which use $\\bar d = w$ (Table~\\ref{tab:grids}). Every superdistrict")

    # reachability, and the rule as a linear constraint
    p.rep(
        "The recursion produces only states that satisfy the rule; whether every state that satisfies it is reachable is open (Section~\\ref{sec:convergence-status}). The rule corresponds to constraint~\\eqref{cons:balance} with tolerance $\\varepsilon^2$ at level $2$ and $(1{+}\\varepsilon^1)(1{+}\\varepsilon^2)-1$ at level $1$, with the windows centred at $\\bar d$ in place of $w$; Section~\\ref{sec:exp-milp} states how the two feasible sets differ on the instances it compares. ",
        "The recursion produces only states that satisfy the rule. The converse fails: on the instance of Section~\\ref{sec:exp-enumeration} where both sets can be listed, the chain reaches $15\\%$ of the level-1 states that satisfy it. The rule implies constraint~\\eqref{cons:balance} with tolerance $\\varepsilon^2$ at level $2$ and $(1{+}\\varepsilon^1)(1{+}\\varepsilon^2)-1$ at level $1$, with the windows centred at $\\bar d$ in place of $w$, and it is tighter than that at the lower edge and for $c \\geq 2$. Because $c\\,\\bigl(1 \\pm \\varepsilon^1\\tfrac{c+1}{2c}\\bigr) = \\bigl(1 \\pm \\tfrac{\\varepsilon^1}{2}\\bigr)c \\pm \\tfrac{\\varepsilon^1}{2}$, the level-1 window is linear in the variables of the model,\n"
        "\\begin{equation}\\tag{\\ref{cons:balance}$'$}\\label{cons:balance-rule}\n"
        "  (1-\\varepsilon^2)\\Bigl[\\bigl(1-\\tfrac{\\varepsilon^1}{2}\\bigr)c^1_j - \\tfrac{\\varepsilon^1}{2}\\,y^1_j\\Bigr]\\bar d\n"
        "  \\;\\leq\\; \\sum_{i \\in V^1} d_i x^1_{ij} \\;\\leq\\;\n"
        "  (1+\\varepsilon^2)\\Bigl[\\bigl(1+\\tfrac{\\varepsilon^1}{2}\\bigr)c^1_j + \\tfrac{\\varepsilon^1}{2}\\,y^1_j\\Bigr]\\bar d,\n"
        "  \\qquad \\forall j \\in F^1,\n"
        "\\end{equation}\n"
        "where the terms in $y^1_j$ vanish for a closed facility. ")

    # coverage as an equality; the level-2 candidate
    p.rep(
        "\\emph{Coverage} bounds the aggregate capacity, corresponding to constraint~\\eqref{cons:coverage}; the sampler fixes the total capacity at the bound $\\lceil d/w\\rceil$ in its initial state and every proposal conserves it (Section~\\ref{sec:outline}), so sampled states use full coverage. Three further rules are part of $\\mathcal{C}$: every level-1 district contains a candidate site, which is the domain of $f^1$; every superdistrict",
        "\\emph{Coverage} fixes the aggregate capacity, $\\sum_{D \\in \\mathcal{P}^1} c^1(D) = \\lceil d/w\\rceil$. Constraint~\\eqref{cons:coverage} is the inequality; the sampler sets the total capacity to the bound in its initial state and every proposal conserves it (Section~\\ref{sec:outline}), so a plan with fewer units is not a state even when it satisfies every other rule. Three further rules are part of $\\mathcal{C}$: every level-1 district contains a level-1 candidate site and every superdistrict a level-2 candidate site, which are the domains of $f^1$ and $f^2$ (the second follows from the first when $F^1 \\subseteq F^2$, as on every instance of this paper); every superdistrict")

    # Section 3: the centre of the level-2 windows is an input of the proposal
    p.rep(
        "Here $\\bar{d} = d/c_{G^2}$ is the global demand per unit of capacity, since the supergraph represents the entire region.",
        "Here $\\bar{d} = d/c_{G^2}$ is the global demand per unit of capacity, since the supergraph represents the entire region. This target is an input of the proposal: the synthetic grids of Section~\\ref{sec:experiments} pass $w$ in its place (Section~\\ref{sec:rules}), which moves the centre of the level-2 windows and changes nothing else.")

    # the instance table names the two centres without re-using the symbol of the rule
    p.rep(
        "which differs from $\\bar d = d/k$ by $0.9$ to $2.3\\%$, and at $\\bar d$ on London.",
        "which differs from $d/k$ by $0.9$ to $2.3\\%$, and at $d/k$ on London.")

    # Section 3: the window of a call is not the balance rule of the state space, it implies it
    p.rep(
        "Each extracted district $D_r$ must satisfy the \\emph{global balance rule} $\\mathrm{balance}(\\mathcal{P}^\\ell, c^\\ell) \\in \\mathcal{C}^\\ell$ given by",
        "Each extracted district $D_r$ must satisfy the \\emph{global balance rule} of the call, the nominal window around its target,")
    p.rep(
        "defined in Section \\ref{sec:rules}, where $\\tau^\\ell = \\varepsilon^{\\ell}\\,\\bar{d}$ is the \\emph{per-team tolerance}.",
        "where $\\bar d$ stands for the target of the call and $\\tau^\\ell = \\varepsilon^{\\ell}\\,\\bar{d}$ is the \\emph{per-team tolerance}; the balance rule of the state space (Section~\\ref{sec:rules}) is what these windows imply across calls (Proposition~\\ref{prop:effective}).")

    # the correspondence with the model
    p.rep(
        "A state $s \\in \\Omega_\\mathcal{C}$ yields a feasible solution $(x_{ij}^\\ell, y_j^\\ell, c^{\\ell}_j)$ of constraints~\\eqref{cons:assignment}--\\eqref{cons:integrality} once the balance windows of constraint~\\eqref{cons:balance} are centred at $\\bar d$ and widened to tolerance $(1{+}\\varepsilon^1)(1{+}\\varepsilon^2)-1$ at level $1$, provided that every superdistrict contains a level-2 candidate. Conversely, a feasible solution that uses the full coverage bound, keeps at least $\\kappa^2_{\\min}$ districts per superdistrict, places a candidate in every district and satisfies the balance rule of $\\mathcal{C}$ corresponds to a state of $\\Omega_\\mathcal{C}$. Neither direction asserts that the chain reaches every such state.",
        "Under this encoding $\\Omega_\\mathcal{C}$ is the feasible set of a program of the same form as the model: constraints~\\eqref{cons:assignment}--\\eqref{cons:integrality} with coverage~\\eqref{cons:coverage} at equality and, at level $1$, the balance constraint~\\eqref{cons:balance} replaced by~\\eqref{cons:balance-rule}, with both levels centred at $\\bar d$. Every rule of $\\mathcal{C}$ is one of these constraints and conversely, so a state is a feasible solution of this program and a feasible solution is a state; Section~\\ref{sec:exp-milp} confirms the identity on an instance small enough to list both sets. The feasible set of the model itself is a different set, and neither contains the other. Its level-1 window is narrower, so a state need not be a solution of the model, and its coverage constraint is an inequality, so it admits plans with fewer than $\\lceil d/w\\rceil$ units, which are not states. A solution of the model that uses the full coverage bound is a state of $\\Omega_\\mathcal{C}$ when $\\bar d = w$ and $\\varepsilon^1 = \\varepsilon^2$, as on the grids of Section~\\ref{sec:exp-milp}, because the window $(1 \\pm \\varepsilon^1)\\,w\\,c$ of constraint~\\eqref{cons:balance} then lies inside the window of the rule. None of these statements asserts that the chain reaches every state of $\\Omega_\\mathcal{C}$.")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", choices=["rules", "milp", "all"], default="all")
    a = ap.parse_args()
    p = Patch(TEX.read_text())
    if a.part in ("rules", "all"):
        rules(p)
    if a.part in ("milp", "all"):
        from apply_feasible_sets_milp import milp       # noqa: WPS433  (Part 2 lives next to this file)
        milp(p)
    TEX.write_text(p.text)
    print(f"{TEX.name}: {p.changed} replacement(s) applied")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
