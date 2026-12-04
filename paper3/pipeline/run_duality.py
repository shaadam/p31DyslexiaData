"""
P6's "never optimal" is two different facts, and only one of them is about the
orthography.

P1 states that C(g, sigma) = H_g + lambda*N_g + sigma*A(g) is the Lagrangian of

    minimise H_g   subject to   N_g <= M,  A(g) <= B.

Minimising a Lagrangian over a DISCRETE set does not solve that programme. It
solves the relaxation, and the relaxation can only ever return points on the
lower convex hull of {(N_g, A(g), H_g)}. A grain that is Pareto-nondominated but
sits strictly ABOVE the hull is the unique primal optimum at the budget
(M, B) = (N_g, A(g)) -- it is exactly the best a reader with that much memory
and that much tolerance for assembly can do -- and yet NO pair of multipliers
recovers it. That is the textbook Lagrangian duality gap for integer programmes,
and P6 walks straight into it: `check_p6_dominated_grains` reports the grains
that are never argmin C, and calls them never chosen.

So a grain can fail to be argmin for two reasons that mean opposite things:

  DOMINATED   -- some other grain is at least as good on H, N and A at once.
                 No reader would use it under any budget. A fact about the
                 orthography.
  SHADOWED    -- nondominated, but off the hull. A reader with the matching
                 budget WOULD use it; the linear scalarisation cannot express
                 that budget. A fact about C, not about the orthography.

This script separates them, on the four-rung ladder (the default competitor set,
which every tracked artefact uses) and on the dense BPE frontier (where the
referee reported the gap). Exact 2-D LP feasibility, no grid: a grain is
"reachable" iff the polyhedron

    lambda*(N_g - N_j) + sigma*(A_g - A_j) <= H_j - H_g    for every j

meets the region. Enumerating the vertices of the line arrangement decides that
exactly, which a lattice sweep cannot -- the sweep can only fail to find a point.

Two regions are reported because they answer different questions. The MODEL BOX
is what P6 sweeps and so what its claim means. The QUADRANT (all lambda > 0,
sigma >= 0) is the mathematical question of whether the grain is on the hull at
all; a grain reachable only outside the box is a box artefact, not a duality gap.
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from model.languages import all_languages  # noqa: E402

DATA = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")

# The box check_p6_dominated_grains sweeps: lambda in [1e-6, 1e2], sigma in
# [0, 2.4]. Quoted from theory.py's own defaults, not chosen here.
from model.cost import lambda_sweep_box

# One accessor, read here rather than re-typed. Since 2026-08-06 this is
# lambda's ADMISSIBLE band by default, not the wide sweep -- see
# cost.LAMBDA_BOX_MODE and the project notes for why, and for what it moved.
BOX_LAM = lambda_sweep_box()
BOX_SIG = (0.0, 2.4)

# The stand-in for the open quadrant. Verified below by re-running at a wider
# one and requiring the verdicts to agree; a verdict that moves is reported
# rather than silently taken from the wider box.
QUAD_LAM = (1e-12, 1e6)
QUAD_SIG = (0.0, 1e6)
QUAD_WIDE_LAM = (1e-16, 1e10)
QUAD_WIDE_SIG = (0.0, 1e10)

TOL = 1e-9


def grains_of(lang):
    """
    [(label, H, N, A)] for one language.

    The label carries the grain's SIZE for frontier points, because
    include_frontier=True returns six to eight grains all named "bpe" and a
    dict keyed on the bare name silently collapses them to one. That collapse
    was in the first version of this script and it undercounted English's
    competitor set 12 -> 5; it is the same species as every other bug in this
    project's history -- an aggregation that looks total and is not.
    """
    out = []
    for g in lang.grains:
        label = g.name if g.name != "bpe" else f"bpe@{g.size:.2f}"
        out.append((label, g.H, g.N, max(0.0, lang.L / g.size - 1.0)))
    return out


def dominated_by(gr, i):
    """
    Names of grains that weakly dominate grain i in (H, N, A) with at least one
    strict inequality. Weak dominance with no strict component is a tie, not
    dominance, and is not counted.
    """
    _n, h, N, A = gr[i]
    out = []
    for j, (nj, hj, Nj, Aj) in enumerate(gr):
        if j == i:
            continue
        if hj <= h + TOL and Nj <= N + TOL and Aj <= A + TOL:
            if hj < h - TOL or Nj < N - TOL or Aj < A - TOL:
                out.append(nj)
    return out


def _feasible(constraints, lam_rng, sig_rng):
    """
    Is there (lam, sig) in the box with a*lam + b*sig <= c for every (a, b, c)?

    Exact. The box makes the polyhedron bounded, so it is nonempty iff some
    vertex of the arrangement of constraint lines and box edges is feasible.
    """
    lines = list(constraints)
    lo_l, hi_l = lam_rng
    lo_s, hi_s = sig_rng
    lines += [(-1.0, 0.0, -lo_l), (1.0, 0.0, hi_l),
              (0.0, -1.0, -lo_s), (0.0, 1.0, hi_s)]

    pts = [(lo_l, lo_s), (lo_l, hi_s), (hi_l, lo_s), (hi_l, hi_s)]
    for i in range(len(lines)):
        a1, b1, c1 = lines[i]
        for j in range(i + 1, len(lines)):
            a2, b2, c2 = lines[j]
            det = a1 * b2 - a2 * b1
            if abs(det) < 1e-15:
                continue
            pts.append(((c1 * b2 - c2 * b1) / det, (a1 * c2 - a2 * c1) / det))

    # The lambda tolerance is relative to each edge. An absolute 1e-7 is 0.2%
    # of the admissible band's lower edge (5e-5) and let one English byte-pair
    # grain, selectable only on [4.981e-5, 4.994e-5], count as inside the band.
    for lam, sig in pts:
        if lam < lo_l - 1e-9 * abs(lo_l) or lam > hi_l + 1e-9 * abs(hi_l):
            continue
        if sig < lo_s - 1e-7 or sig > hi_s + 1e-7:
            continue
        scale = max(1.0, abs(lam), abs(sig))
        if all(a * lam + b * sig <= c + 1e-7 * scale for a, b, c in constraints):
            return True
    return False


def reachable(gr, i, lam_rng, sig_rng):
    """Is grain i an argmin of C somewhere in the region? (Ties count.)"""
    _n, h, N, A = gr[i]
    cons = [(N - Nj, A - Aj, hj - h)
            for j, (_nj, hj, Nj, Aj) in enumerate(gr) if j != i]
    return _feasible(cons, lam_rng, sig_rng)


def classify(lang):
    """
    {grain name: verdict} for one language.

      'used'      argmin somewhere in the model box
      'shadowed'  nondominated, and not argmin anywhere in the box
      'dominated' some grain beats it on H, N and A at once

    plus, for every non-'used' grain, whether it is reachable in the open
    quadrant -- which separates a duality gap from a box that is too small.
    """
    gr = grains_of(lang)
    out = {}
    for i, (name, _h, _N, _A) in enumerate(gr):
        dom = dominated_by(gr, i)
        in_box = reachable(gr, i, BOX_LAM, BOX_SIG)
        rec = {"dominators": dom, "in_box": in_box}
        if in_box:
            rec["verdict"] = "used"
        else:
            rec["in_quadrant"] = reachable(gr, i, QUAD_LAM, QUAD_SIG)
            rec["in_wide"] = reachable(gr, i, QUAD_WIDE_LAM, QUAD_WIDE_SIG)
            if rec["in_quadrant"]:
                # Selectable by SOME multipliers, just not ones the box admits.
                # A fact about the box, and so about lambda's admissible range,
                # not about the linear form of C.
                rec["verdict"] = "box-excluded"
            elif dom:
                rec["verdict"] = "dominated"
            else:
                rec["verdict"] = "shadowed"
        out[name] = rec
    assert len(out) == len(gr), f"{lang.name}: labels collide"
    return out


def run(include_frontier):
    langs = all_languages(include_japanese=False, include_frontier=include_frontier)
    return {lg.name: classify(lg) for lg in langs}


KINDS = ("used", "box-excluded", "shadowed", "dominated")


def _report(tag, res, fh):
    tot = {k: 0 for k in KINDS}
    unstable = []
    lines = []
    for name in sorted(res):
        rec = res[name]
        got = {k: sorted(g for g, r in rec.items() if r["verdict"] == k)
               for k in KINDS}
        for k in KINDS:
            tot[k] += len(got[k])
        for g, r in rec.items():
            if r["verdict"] != "used" and r["in_quadrant"] != r["in_wide"]:
                unstable.append(f"{name}/{g}")
        lines.append(f"  {name:12s} used {len(got['used']):2d}   "
                     f"shadowed {len(got['shadowed']):2d}   "
                     f"box-excluded {len(got['box-excluded']):2d}   "
                     f"dominated {len(got['dominated']):2d}")
        for k in ("shadowed", "box-excluded", "dominated"):
            if got[k]:
                lines.append(f"               {k}: {', '.join(got[k])}")

    fh.write(f"\n{tag}\n")
    fh.write("-" * len(tag) + "\n")
    fh.write("\n".join(lines) + "\n")
    n = sum(tot.values())
    never = n - tot["used"]
    fh.write(f"\n  totals over {n} grain-language pairs: {tot['used']} used, "
             f"{tot['shadowed']} shadowed, {tot['box-excluded']} box-excluded, "
             f"{tot['dominated']} dominated\n")
    if never:
        fh.write(f"  of the {never} grains P6 would call 'never optimal': "
                 f"{tot['dominated']} are dominated (a fact about the "
                 f"orthography), {tot['box-excluded']} are selectable outside "
                 f"the swept box (a fact about lambda's range), and "
                 f"{tot['shadowed']} are off the lower convex hull and "
                 f"selectable by no multipliers at all (the duality gap)\n")
    if unstable:
        fh.write(f"  VERDICT UNSTABLE between the two quadrant proxies: "
                 f"{', '.join(sorted(unstable))}\n")
    else:
        fh.write("  every quadrant verdict is stable between the 1e6 and 1e10 "
                 "proxies\n")
    tot["unstable"] = unstable
    return tot


def main():
    path = os.path.join(DATA, "duality_gap.txt")
    with open(path, "w") as fh:
        fh.write(__doc__.strip() + "\n")
        ladder = run(include_frontier=False)
        a = _report("LADDER (phoneme, syllable, morpheme, word) -- the default",
                    ladder, fh)
        frontier = run(include_frontier=True)
        b = _report("DENSE BPE FRONTIER -- include_frontier=True", frontier, fh)

        fh.write("\nVERDICT\n-------\n")
        if a["shadowed"] == 0:
            fh.write(f"On the LADDER the duality gap is EMPTY. All "
                     f"{a['dominated']} grains that are never argmin C are "
                     f"strictly dominated, so P6 as published -- and every "
                     f"tracked artefact, all of which use the ladder -- means "
                     f"what it says.\n")
        else:
            fh.write(f"On the LADDER {a['shadowed']} grain-language pairs are "
                     f"shadowed rather than dominated. P6's lose-set is not "
                     f"purely a fact about the orthographies.\n")
        if b["shadowed"] == 0:
            fh.write("The dense frontier opens no gap either.\n")
        else:
            fh.write(f"On the DENSE FRONTIER the gap is real but small: "
                     f"{b['shadowed']} of {sum(b[k] for k in KINDS) - b['used']} "
                     f"never-optimal pairs are nondominated and selectable by no "
                     f"multipliers at all. Sampling the sub-word range more finely "
                     f"adds competitors the linear scalarisation cannot express, so "
                     f"'never optimal' counted against a dense set is partly a "
                     f"statement about C. It is not what P6 is counted against.\n")
    with open(path) as fh:
        sys.stdout.write(fh.read())
    return ladder, frontier


if __name__ == "__main__":
    main()
