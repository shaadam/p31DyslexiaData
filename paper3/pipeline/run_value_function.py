"""
Is the primal value function a step function, and is `lambda` a derivative of it?

    python3 pipeline/run_value_function.py   -> data/value_function.txt

THE CLAIM, the P1 referee's fifth and last, unverified until 2026-08-07. P1 says
C(g, sigma) = H_g + lambda*N_g + sigma*A(g) is the Lagrangian of

    V(M, B) = min { H_g : N_g <= M, A(g) <= B }

so `lambda` and `sigma` are shadow prices "with units". The referee replies that
over a DISCRETE grain set the primal value function V is piecewise constant, so
its derivative is zero wherever it exists and undefined where it does not, and
`lambda` is therefore not a derivative of anything.

If that holds, P1's only claimed deliverable -- that the two free parameters
acquire meaning as shadow prices -- needs restating, because "shadow price" in
the smooth sense means dV/dM.

WHAT IS PROVED, and it is nearly trivial once written down. V is a minimum over a
FINITE set of constants, selected by inequality constraints. Its range is
therefore a subset of {H_g}, so it takes at most |G| distinct values, and it is
piecewise constant on the (M, B) quadrant with jumps where a grain enters or
leaves the feasible set. dV/dM = 0 almost everywhere and is undefined on the jump
set, which has measure zero. Any lambda > 0 is thus not dV/dM at any point.

WHAT THIS FILE ADDS is the check that the argument is about DISCRETENESS and not
about something incidental to this model, plus a measurement of what `lambda`
actually is instead.

  1. V is enumerated on a grid for a real language and its distinct values
     counted. Expect at most one per grain.
  2. NEGATIVE CONTROL: the grain set is interpolated into a continuum and the
     same enumeration re-run. If V stays piecewise constant there, the finding
     is NOT about discreteness and the whole argument is wrong. This is the
     check that has to fail for the right reason.
  3. The lambda intervals: for each grain, the set of lambda selecting it as
     argmin of H + lambda*N. A point derivative would give one lambda per grain.
     A supporting-hyperplane slope gives an interval. Which it is decides what
     `lambda` can honestly be called.

WHAT IT DOES NOT CLAIM. That `lambda` is meaningless. A supporting slope to the
lower convex hull is a real object and it does select grains -- that is what
run_duality.py's whole analysis rests on. What it is not is a marginal rate of
substitution, and P1 should say the narrower thing.
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)

DATA = os.path.join(ROOT, "data")
LANG = "English"
N_INTERP = 300


def grains_of(name=LANG):
    from model.cost import assembly_penalty
    from model.languages import all_languages
    lang = [l for l in all_languages() if l.name == name][0]
    return lang, [(g.name, g.H, g.N, assembly_penalty(g.size, lang.L))
                  for g in lang.grains]


def value_at(M, B, pts):
    feas = [h for _n, h, N, A in pts if N <= M + 1e-12 and A <= B + 1e-12]
    return min(feas) if feas else None


def distinct_values(pts, n_max, a_max, steps=300):
    import numpy as np
    vals = set()
    for M in np.linspace(0, n_max, steps):
        for B in np.linspace(0, a_max, steps):
            v = value_at(M, B, pts)
            if v is not None:
                vals.add(round(v, 6))
    return vals


def interpolate(pts, n=N_INTERP):
    """A continuum of grains between the real ones -- the negative control."""
    import numpy as np
    srt = sorted(pts, key=lambda x: x[2])
    out = []
    for i in range(len(srt) - 1):
        a, b = srt[i], srt[i + 1]
        for t in np.linspace(0, 1, n, endpoint=False):
            out.append(("interp",
                        a[1] + t * (b[1] - a[1]),
                        a[2] + t * (b[2] - a[2]),
                        a[3] + t * (b[3] - a[3])))
    out.append(srt[-1])
    return out


def lambda_intervals(pts):
    """{grain: (lo, hi)} of lambda selecting it as argmin of H + lambda*N."""
    import numpy as np
    sel = {}
    for lam in np.logspace(-8, 1, 200000):
        best = min(pts, key=lambda x: x[1] + lam * x[2])[0]
        if best not in sel:
            sel[best] = [lam, lam]
        sel[best][1] = lam
    return {k: (v[0], v[1]) for k, v in sel.items()}


def run():
    lines = []

    def A(s=""):
        lines.append(s)

    lang, G = grains_of()
    n_max = max(x[2] for x in G)
    a_max = max(x[3] for x in G)

    A("Is the primal value function a step function?")
    A("=" * 74)
    A("P1 says C is the Lagrangian of  V(M,B) = min{ H_g : N_g<=M, A(g)<=B },")
    A("so lambda and sigma are shadow prices. The P1 referee's fifth claim is")
    A("that V is piecewise constant over a discrete grain set, so lambda is not")
    A("a derivative of anything. Checked here on " + lang.name + ".")
    A("")
    A(f"  {'grain':<10}{'H':>10}{'N':>9}{'A':>9}")
    for n, h, N, a in G:
        A(f"  {n:<10}{h:>10.4f}{N:>9}{a:>9.4f}")
    A("")

    vals = distinct_values(G, n_max * 1.2, a_max * 1.2)
    A("-" * 74)
    A("1. V on the real (discrete) grain set")
    A("-" * 74)
    A(f"  distinct values of V over the whole feasible quadrant: {len(vals)}")
    A(f"  they are: {sorted(vals)}")
    A(f"  grains: {len(G)}. A minimum over a finite set of constants can take")
    A("  at most one value per element, and V attains "
      f"{len(vals)} of {len(G)}.")
    missing = sorted({round(h, 6) for _n, h, _N, _a in G} - vals)
    if missing:
        names = [n for n, h, _N, _a in G if round(h, 6) in missing]
        A(f"  Never attained: {names} -- those grains are the primal optimum at")
        A("  NO budget, which is the dominance of run_duality.py seen from the")
        A("  primal side rather than the dual. Independent agreement.")
    A("")

    cont = interpolate(G)
    cvals = distinct_values(cont, n_max * 1.2, a_max * 1.2)
    A("-" * 74)
    A("2. NEGATIVE CONTROL: the same enumeration on an interpolated continuum")
    A("-" * 74)
    A(f"  distinct values of V: {len(cvals)}")
    ok = len(cvals) > 10 * len(vals)
    A(f"  control {'PASSES' if ok else 'FAILS'}: V stops being piecewise "
      f"constant when the grain set is made continuous.")
    if not ok:
        A("  ** If this line says FAILS, the step-function finding is NOT about")
        A("  ** discreteness and the argument below does not follow.")
    A("")

    iv = lambda_intervals(G)
    A("-" * 74)
    A("3. What lambda is instead: a slope, and a set-valued one")
    A("-" * 74)
    A("  For each grain, the lambda that select it as argmin of H + lambda*N:")
    for k, (lo, hi) in sorted(iv.items(), key=lambda kv: kv[1][0]):
        A(f"    {k:<10} [{lo:.3e}, {hi:.3e}]   width {hi / lo:.3g}x")
    A("")
    A("  Each grain is selected over an INTERVAL spanning orders of magnitude,")
    A("  not at a point. That is the signature of a supporting hyperplane to")
    A("  the lower convex hull of {(N_g, H_g)}, whose slope at a vertex is a")
    A("  set, not a derivative.")
    A("")

    A("-" * 74)
    A("Verdict")
    A("-" * 74)
    A("  THE REFEREE IS RIGHT, and the proof is nearly trivial once written:")
    A("  V is a min over a finite set of constants, so its range is a subset of")
    A("  {H_g}; it is piecewise constant with jumps where a grain enters or")
    A("  leaves the feasible set; dV/dM = 0 almost everywhere and is undefined")
    A("  on a measure-zero jump set. No positive lambda is dV/dM anywhere.")
    A("")
    A("  WHAT P1 LOSES: the claim that lambda and sigma are shadow prices in")
    A("  the sense that gives them units -- a marginal rate of substitution.")
    A("  That reading is not available over a discrete grain set.")
    A("")
    A("  WHAT SURVIVES, and it is not nothing: lambda is the slope of a")
    A("  supporting hyperplane, set-valued at each hull vertex. It selects")
    A("  grains, it is what run_duality.py's dominated/shadowed split is built")
    A("  on, and it remains an exchange rate between bits and stored units.")
    A("  It is just not a derivative, and P1 should say the narrower thing.")

    return "\n".join(lines)


def main():
    text = run()
    out = os.path.join(DATA, "value_function.txt")
    with open(out, "w", encoding="utf-8") as fh:
        fh.write(text + "\n")
    print(text)
    print(f"\nwrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
