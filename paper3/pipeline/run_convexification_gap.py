#!/usr/bin/env python3
"""
The SIZE of the duality gap at each shadowed grain, not just its existence.

data/duality_gap.txt decides WHICH grains are off the lower convex hull. It does
not say by how much, and paper 3 §5 said so in as many words: "We have not
computed that size for the five shadowed grains the count below reports, and we
quote no magnitude rather than one nobody has produced." This driver computes it.

THE QUANTITY. For a grain g, the convexified problem at g's OWN resource budget is

    phi_g = min  sum_h p_h * H_h
            s.t. sum_h p_h = 1,  p >= 0,
                 sum_h p_h * N_h <= N_g,
                 sum_h p_h * A_h <= A_g,

and the convexification gap is delta_g = H_g - phi_g >= 0, since p_g = 1 is always
feasible. In words: how many bits of pronunciation uncertainty a blend of grains
could save at exactly the inventory and assembly this grain already costs.

WHY delta_g = 0 IS EXACTLY SUPPORTEDNESS. The linear program's dual is

    phi_g = max over lambda, sigma >= 0 of [ V(lambda, sigma)
                                             - lambda*N_g - sigma*A_g ],
    V(lambda, sigma) = min_h ( H_h + lambda*N_h + sigma*A_h ).

Because V(lambda, sigma) <= H_g + lambda*N_g + sigma*A_g always, the dual
objective never exceeds H_g, with equality exactly when some non-negative price
pair makes grain g the argmin. Strong duality for a feasible bounded linear
program then gives delta_g = 0 if and only if g is selectable by some price pair.
So the gap is not a diagnostic label imposed from outside; it is the exact amount
by which the linear price model fails at that grain.

AT MOST THREE GRAINS IN ANY CERTIFICATE. One simplex equality plus two resource
inequalities means an extreme optimal solution has at most three positive weights.
A shadowed grain therefore never needs a diffuse mixture to explain why no price
pair reaches it, which is what makes the certificate drawable.

THE CONTROL IS TWO-SIDED AND IT IS THE POINT. The same program runs on every
grain the tracked artefact does NOT call shadowed and that is not dominated.
Those sit on the hull, so each must return exactly zero. A computation returning
positive gaps everywhere would be measuring its own solver tolerance, not the
geometry -- so the run reports both sides and a one-sided result is a failure.

    python3 pipeline/run_convexification_gap.py
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
from scipy.optimize import linprog

from model.languages import all_languages

DATA = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                    "data")
OUTFILE = os.path.join(DATA, "convexification_gap.txt")
TOL = 1e-7

# Read off data/duality_gap.txt's DENSE BPE FRONTIER section. Kept explicit
# rather than re-derived so that this driver and that artefact must AGREE; a
# disagreement is a real signal and is raised, not smoothed over.
SHADOWED = {"English": ["bpe@3.55", "bpe@3.92", "morpheme"],
            "Finnish": ["syllable"],
            "Hungarian": ["bpe@3.44"],
            "Spanish": ["syllable"]}

# Registry-safe short keys: run_numbers.SPAN keys allow [A-Za-z0-9_.]+ only, so
# "bpe@3.55" cannot appear in one.
KEYS = {("English", "morpheme"): "en.morpheme",
        ("English", "bpe@3.55"): "en.bpe355",
        ("English", "bpe@3.92"): "en.bpe392",
        ("Finnish", "syllable"): "fi.syllable",
        ("Hungarian", "bpe@3.44"): "hu.bpe344",
        ("Spanish", "syllable"): "es.syllable"}


def grains_of(lang):
    """[(label, H, N, A)] for one language, labels matching run_duality.py."""
    out = []
    for g in lang.grains:
        label = g.name if g.name != "bpe" else f"bpe@{g.size:.2f}"
        out.append((label, g.H, g.N, max(0.0, lang.L / g.size - 1.0)))
    return out


def dominated_by(gr, i):
    """Labels weakly dominating grain i on all three axes, one strictly."""
    _n, h, N, A = gr[i]
    out = []
    for j, (nj, hj, Nj, Aj) in enumerate(gr):
        if j == i:
            continue
        if hj <= h + 1e-12 and Nj <= N + 1e-9 and Aj <= A + 1e-9 and (
                hj < h - 1e-12 or Nj < N - 1e-9 or Aj < A - 1e-9):
            out.append(nj)
    return out


def gap(gr, idx):
    """(delta_g, {label: weight}) for grain idx."""
    H = np.array([r[1] for r in gr], float)
    N = np.array([r[2] for r in gr], float)
    A = np.array([r[3] for r in gr], float)
    kw = dict(c=H, A_ub=np.vstack([N, A]), b_ub=np.array([N[idx], A[idx]]),
              A_eq=np.ones((1, len(gr))), b_eq=np.array([1.0]),
              bounds=[(0, None)] * len(gr))
    res = linprog(method="highs", **kw)
    if not res.success:
        res = linprog(method="interior-point", **kw)
    if not res.success:
        raise RuntimeError(f"LP failed on grain {gr[idx][0]}: {res.message}")
    weights = {gr[k][0]: float(w) for k, w in enumerate(res.x) if w > 1e-7}
    return float(H[idx] - res.fun), weights


def main():
    langs = {l.name: l
             for l in all_languages(include_japanese=False,
                                    include_frontier=True)}
    rows, hull_bad, shad_bad, n_hull = [], [], [], 0

    for name in sorted(langs):
        gr = grains_of(langs[name])
        for i, (label, Hg, _N, _A) in enumerate(gr):
            d, w = gap(gr, i)
            if label in SHADOWED.get(name, []):
                rows.append((name, label, Hg, d, w))
                if d <= TOL:
                    shad_bad.append((name, label, d))
            elif not dominated_by(gr, i):
                n_hull += 1
                if d > TOL:
                    hull_bad.append((name, label, d))

    found = {(n, l) for n, l, *_ in rows}
    expected = {(n, l) for n, ls in SHADOWED.items() for l in ls}
    if found != expected:
        raise RuntimeError(
            "shadowed set disagrees with data/duality_gap.txt: "
            f"missing {expected - found}, unexpected {found - expected}")

    ds = [r[3] for r in rows]
    shares = [100.0 * r[3] / r[2] for r in rows]
    lines = []

    def A(s=""):
        lines.append(s)

    A("CONVEXIFICATION GAP AT EACH SHADOWED GRAIN")
    A("=" * 72)
    A()
    A("delta_g = H_g - phi_g, in bits: the pronunciation uncertainty a mixture of")
    A("grains could save at grain g's own inventory and assembly budget. delta_g")
    A("is zero exactly when some non-negative (lambda, sigma) selects g, by linear")
    A("programming duality -- see this driver's docstring for the dual.")
    A()
    A(f"{'language':<12}{'grain':<11}{'H_g':>9}{'delta_g':>10}{'share':>8}   "
      f"certificate")
    A("-" * 72)
    for name, label, Hg, d, w in sorted(rows, key=lambda r: -r[3]):
        mix = ", ".join(f"{k} {v:.3f}"
                        for k, v in sorted(w.items(), key=lambda kv: -kv[1]))
        A(f"{name:<12}{label:<11}{Hg:9.4f}{d:10.4f}"
          f"{100.0*d/Hg:7.1f}%   {mix}")
    A()
    A(f"GAP_MIN: {min(ds):.4f}")
    A(f"GAP_MAX: {max(ds):.4f}")
    A(f"GAP_MIN_SHARE: {min(shares):.1f}")
    A(f"GAP_MAX_SHARE: {max(shares):.0f}")
    A(f"GAP_SPREAD: {max(ds)/min(ds):.0f}")
    A(f"GAP_CERT_MAX_GRAINS: {max(len(r[4]) for r in rows)}")
    for name, label, Hg, d, w in rows:
        A(f"GAP {KEYS[(name, label)]}: {d:.4f}")
    A()
    A("Read the spread, not the median. The largest gap removes "
      f"{max(shares):.0f}% of its")
    A(f"grain's own ambiguity and the smallest {min(shares):.1f}%, a factor of "
      f"{max(ds)/min(ds):.0f} inside one")
    A("binary label -- so 'shadowed' names a condition whose severity varies by")
    A("more than two orders of magnitude, and a count of shadowed grains is not a")
    A("measure of how much the linear price model is costing.")
    A()
    A("Every certificate uses at most three grains, which is forced: one simplex")
    A("equality and two resource inequalities, so an extreme optimum has at most")
    A("three positive weights.")
    A()
    A("TWO-SIDED CONTROL")
    A("-" * 72)
    A(f"on-hull grains tested (not shadowed, not dominated): {n_hull}")
    A(f"  of those, wrongly positive: {len(hull_bad)}  {hull_bad}")
    A(f"shadowed grains tested: {len(rows)}")
    A(f"  of those, wrongly zero:    {len(shad_bad)}  {shad_bad}")
    ok = not hull_bad and not shad_bad
    A(f"CONTROL SEPARATES THE TWO CLASSES: {ok}")
    if ok:
        A("The same program returns exactly zero on one class and strictly")
        A("positive on the other, so it discriminates rather than returning")
        A("positive numbers by construction.")
    else:
        A("NON-DISCRIMINATING -- do not quote these magnitudes.")

    with open(OUTFILE, "w") as fh:
        fh.write("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"\nwritten to {OUTFILE}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
