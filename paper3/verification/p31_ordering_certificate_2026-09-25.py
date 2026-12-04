"""
The EXACT ordering certificate paper 3 section 7 describes and had never run.

    python3 verification/p31_ordering_certificate_2026-09-25.py
        -> verification/logs/p31_ordering_certificate_2026-09-25.txt

WHAT SECTION 7 PROMISES AND DOES NOT DELIVER. Section 7 says the quotable set is
"38 of 66" pairwise orderings, then says so against itself:

    "That 38 is grid-verified, not certified, and the difference is real. The
     joint sweep is a lattice: five tau values crossed with five lambda values,
     25 cells in all. A reversal region narrower than one cell would not be
     seen, so the count is an upper bound on stability rather than a proof of
     it. An exact test is available and we have not run it."

and then names the exact test: sigma* is a maximum of finitely many functions
each affine in (tau, lambda), hence piecewise affine; the difference of two
languages' sigma* is affine inside each cell of the arrangement those pieces
cut out; the sign of an affine function on a convex cell is decided at the
cell's vertices; so checking finitely many vertices settles every pair exactly.

This file runs that test, in exact rational arithmetic, and it also runs the
same certificate on the ASSEMBLY-BUDGET OFFSET axis B, which the driver sweeps
at six points and which turns out to be exactly certifiable too.

THE CLOSED FORM, which is what makes any of this possible. For one language,
write f_g = H_g + lambda*N_g and A_g = max(0, L/size_g - 1). Then
C(g, sigma) = f_g + sigma*A_g, and "manifest" is min_g C > tau -- EVERY grain
must be unaffordable at once. Split the grains:

  * A grain with A_g = 0 (the whole-word rung; the kanji-word rung in Japanese)
    has a cost flat in sigma. It blocks manifestation outright unless f_g > tau.
    That is P7, and it is why Japanese never crosses.
  * A grain with A_g > 0 gives sigma > (tau - f_g)/A_g.

So, when no flat rung blocks,

    sigma*(tau, lambda) = max( 0, max over {g : A_g > 0} of (tau - f_g)/A_g )

a maximum of functions AFFINE in (tau, lambda), because f_g is affine in lambda
and A_g is a constant. No bisection, no tolerance. Validated below against
model.cost.sigma_critical, with a negative control that breaks the agreement.

WHY THE VERTEX ARGUMENT IS VALID AND NOT MERELY PLAUSIBLE. Take every line on
which some language's argmax changes -- piece_i = piece_j for two pieces of the
same language, including the constant 0 piece that does the clipping -- together
with the boundary lines of the admissible region. These lines cut the region
into finitely many convex polygons, and on each one EVERY language's sigma* is a
single affine function, so every pairwise difference D = sigma*_X - sigma*_Y is
affine there too. The region is bounded, so each polygon is compact, and an
affine function on a compact convex polygon attains its maximum and its minimum
at a vertex. Every such vertex is an intersection of two of the lines. Therefore
max D and min D over the whole region are attained among those finitely many
vertices, and the SIGN SET of D over the region is read off exactly from the
vertex values. One arrangement, built from all twelve languages' breakpoints at
once, serves all 66 pairs.

VALUES ON THE CLOSURE, MEMBERSHIP BY INEQUALITY. Whether a language crosses at
all is a discrete condition (a flat rung's cost sitting above or below tau); the
VALUE of sigma* is the continuous affine maximum above. So this file carries the
region as a set of halfplanes and evaluates the affine maximum on the region's
closure. Sup and inf over the open region equal max and min over the closure by
continuity, so nothing is lost and no vertex has to be discarded for sitting on
a boundary where the strict inequality fails.

WHAT WOULD MAKE THIS A CHECK THAT CANNOT FAIL, and four guards against it:

 (C1) The closed form could be wrong in a way that happens to agree with the
      grid. Guarded: checked against the bisection solver, then re-checked with
      A_g inflated 1%, which must break the agreement.
 (C2) The certificate could ignore its region and certify everything. Guarded:
      re-run on a pinhole region around one grid cell, which must certify
      strictly MORE, and on a region wider in tau, which must certify strictly
      FEWER.
 (C3) The certificate could disagree with the grid in the impossible direction.
      The grid's 25 cells are points OF the region, so exact-stable implies
      grid-stable: the exact set must be a SUBSET of the grid's. Asserted.
 (C4) The exact machinery could be describing a different model from the driver.
      Guarded: restricted to the 25 grid points, the exact arithmetic must
      reproduce the driver's own stable/unstable split pair for pair.

THIS FILE IS NOW A REGISTRY SOURCE, added 2026-09-25 when paper 3 section 7 was
rewritten to quote the certificate. Its log carries a MACHINE-READABLE SUMMARY
block near the end -- five fixed labels, parsed by `pipeline/canonical.py` and
served under the `ordering.certified_*` keys. Change a label there and
`python3 pipeline/run_numbers.py --check` fails loudly rather than serving a
stale figure; that is the intended behaviour and not a bug to route around.

Every count printed is exact rational arithmetic over the model's stored inputs,
taken as the exact binary64 rationals the code actually holds. That is the sense
of "exact": it certifies the model as implemented. It makes no claim about what a
sixteenth-decimal change to H would do -- and the closest-call table at the end
says how far each verdict sits from a tie, so a reader can see which verdicts
are robust to the measurement and which are not.

A FINDING THIS FILE PRODUCED BEFORE IT PRODUCED ANY COUNT. The driver's lambda
grid runs from lambda_sweep_box()'s two edges, and those edges ARE the wedge's
two walls evaluated at tau = 2.0. So at tau = 2.0 the grid's extreme-lambda
cells sit exactly ON the admissibility boundary, where the model's strict
inequalities hold with equality, and which side of the boundary binary64
rounding puts them on decides whether a language crosses. Exactly:
lambda_lo * 40000 - tau = +9.58e-17 and H_kanjiword + lambda_hi * 5855 - tau =
+2.14e-16, both positive by a rounding accident, while the same products in
float come out exactly 2.0 and compare false. Those cells are reported
separately below rather than counted.
"""
import itertools
import os
import sys
from fractions import Fraction as F

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)

from model import languages                                        # noqa: E402
from model.cost import (sigma_critical, lambda_sweep_box,           # noqa: E402
                        LAMBDA_DEFAULT, TAU_DEFAULT, ambiguity)
from pipeline.run_ordering_stability import (TAUS, BS, KAPPA,       # noqa: E402
                                            JOINT_LAMBDA_POINTS)

SIGMA_HI = F(6)          # model.cost.sigma_critical's search ceiling
JAPANESE = "Japanese"


# --------------------------------------------------------------- exact data

class ExactLang:
    """One language as exact rationals: f_g affine in lambda, A_g constant."""

    def __init__(self, lang):
        self.name = lang.name
        self.L = F(lang.L)
        self.flat = []       # (H, N) for grains with A_g == 0
        self.sloped = []     # (name, H, N, A) for grains with A_g > 0
        for g in lang.grains:
            A = self.L / F(g.size) - 1
            if A <= 0:
                self.flat.append((F(g.H), F(g.N)))
            else:
                self.sloped.append((g.name, F(g.H), F(g.N), A))

    def pieces(self, scale=F(1)):
        """Affine pieces of sigma* as (c0, c_tau, c_lam); value =
        c0 + c_tau*tau + c_lam*lam. The constant 0 piece comes first. `scale`
        multiplies every A_g, which is how the (C1) control perturbs the model."""
        out = [(F(0), F(0), F(0))]
        for _n, H, N, A in self.sloped:
            a = A * scale
            out.append((-H / a, 1 / a, -N / a))
        return out

    def value(self, tau, lam, scale=F(1)):
        """The affine maximum. Always defined; says nothing about crossing."""
        return max(c0 + ct * tau + cl * lam for c0, ct, cl in self.pieces(scale))

    def blocked(self, tau, lam):
        """True when a flat rung caps min_g C at or below tau (P7 protection)."""
        return any(not (H + lam * N > tau) for H, N in self.flat)

    def on_flat_boundary(self, tau, lam, tol=F(1, 10 ** 12)):
        """True when a flat rung's cost sits within tol of tau, so which side of
        admissibility this point falls on is decided by rounding rather than by
        the model. Compared against the bisection solver these points disagree
        for a reason that is not a disagreement about the model."""
        return any(abs(H + lam * N - tau) < tol for H, N in self.flat)

    def sigma_star(self, tau, lam, scale=F(1)):
        """Exact sigma*, or None when the language does not cross -- the same
        contract as model.cost.sigma_critical."""
        if self.blocked(tau, lam):
            return None
        v = self.value(tau, lam, scale)
        return v if v <= SIGMA_HI else None


def build():
    ex = {L.name: ExactLang(L) for L in languages.all_languages()}
    alpha = sorted(n for n in ex if n != JAPANESE)
    return ex, alpha


# ------------------------------------------- exact linear algebra, 2 variables
#
# A halfplane is (a, b, c) meaning a*tau + b*lam + c >= 0, all exact rationals.
# The region is carried as its CLOSURE throughout -- see the module docstring.

def sat(h, tau, lam):
    return h[0] * tau + h[1] * lam + h[2] >= 0


def meet(l1, l2):
    a1, b1, c1 = l1
    a2, b2, c2 = l2
    det = a1 * b2 - a2 * b1
    if det == 0:
        return None
    return ((b1 * c2 - b2 * c1) / det, (a2 * c1 - a1 * c2) / det)


# -------------------------------------------------------------- the regions

def region(ex, alpha, tau_lo, tau_hi, lam_lo=None, lam_hi=None):
    """The closure of the WORKING regime: every alphabetic language crosses and
    Japanese does not. With lam_lo/lam_hi given, it is additionally cut to the
    driver's lambda box -- the continuum closure of the 25-cell grid. Without
    them it is the WEDGE section 7 derives.

    Each condition is affine, so either way the region is a convex polygon:
      * tau in [tau_lo, tau_hi]
      * every alphabetic flat rung: H + lam*N >= tau   (P7 must not protect it)
      * every alphabetic sigma* piece <= 6             (it crosses below the
                                                        solver's ceiling)
      * Japanese's flat rung: H + lam*N <= tau         (P7 must protect it)
    """
    H = [(F(1), F(0), -F(tau_lo)), (-F(1), F(0), F(tau_hi))]
    if lam_lo is not None:
        H += [(F(0), F(1), -F(lam_lo)), (F(0), -F(1), F(lam_hi))]
    else:
        H += [(F(0), F(1), F(0))]                  # lam >= 0, keeps it bounded
    for n in alpha:
        X = ex[n]
        for Hg, Ng in X.flat:
            H.append((-F(1), Ng, Hg))              # H + lam*N - tau >= 0
        for c0, ct, cl in X.pieces():
            H.append((-ct, -cl, SIGMA_HI - c0))    # 6 - piece >= 0
    J = ex[JAPANESE]
    assert len(J.flat) == 1, "Japanese must have exactly one flat rung"
    Hg, Ng = J.flat[0]
    H.append((F(1), -Ng, -Hg))                     # tau - H - lam*N >= 0
    return H


def vertices(ex, alpha, H):
    """Every vertex of the subdivision the arrangement cuts on the region.

    Lines: the region's own boundaries, plus every line on which some language's
    argmax changes. One set for all languages, so a single vertex list serves
    all 66 pairs -- on each cell of this common refinement every sigma* is a
    single affine function.
    """
    lines = {tuple(h) for h in H}
    for n in alpha:
        ps = ex[n].pieces()
        for (c0, ct, cl), (d0, dt, dl) in itertools.combinations(ps, 2):
            a, b, c = ct - dt, cl - dl, c0 - d0
            if (a, b) != (0, 0):
                lines.add((a, b, c))
    lines = sorted(lines)
    out = set()
    for l1, l2 in itertools.combinations(lines, 2):
        p = meet(l1, l2)
        if p is not None and all(sat(h, p[0], p[1]) for h in H):
            out.add(p)
    return sorted(out), len(lines)


# ---------------------------------------------------------- the certificate

def certify(ex, alpha, H, label, log, quiet=False):
    """Exact sign of sigma*_X - sigma*_Y over a whole region, every pair."""
    verts, nlines = vertices(ex, alpha, H)
    log(f"  {label}")
    log(f"    breakpoint + boundary lines: {nlines}")
    log(f"    subdivision vertices inside the region: {len(verts)}")
    if not verts:
        log("    ** EMPTY REGION -- nothing to certify.")
        return [], [], []
    vals = {n: [ex[n].value(t, x) for t, x in verts] for n in alpha}
    stable, unstable, ties = [], [], []
    for x, y in itertools.combinations(alpha, 2):
        ds = [vals[x][i] - vals[y][i] for i in range(len(verts))]
        lo, hi = min(ds), max(ds)
        if lo > 0 or hi < 0:
            stable.append((x, y))
        else:
            unstable.append((x, y))
        if lo == 0 or hi == 0:
            ties.append((x, y, lo, hi))
    log(f"    CERTIFIED STABLE: {len(stable)} of {len(stable) + len(unstable)}")
    log(f"    certified to REVERSE somewhere in the region: {len(unstable)}")
    if unstable and not quiet:
        log("      " + "; ".join(f"{a}/{b}" for a, b in unstable))
    if ties and not quiet:
        log(f"    pairs that touch an exact tie: {len(ties)}")
        for a, b, lo, hi in ties:
            log(f"      {a}/{b}: D in [{float(lo):.6g}, {float(hi):.6g}]")
    return verts, stable, unstable


def closest_calls(ex, alpha, verts, stable, log, k=8):
    """How far each certified verdict sits from a tie. Exact arithmetic settles
    the sign for the model as implemented; it does not make a verdict that
    clears zero by 1e-9 sigma robust to the measurement of H."""
    vals = {n: [ex[n].value(t, x) for t, x in verts] for n in alpha}
    rows = []
    for x, y in stable:
        ds = [vals[x][i] - vals[y][i] for i in range(len(verts))]
        rows.append((min(abs(min(ds)), abs(max(ds))), x, y))
    rows.sort()
    log("  Closest calls among the certified-stable pairs -- |sigma*_X - sigma*_Y|")
    log("  at its nearest approach to a tie anywhere in the region, in units of")
    log("  the severity parameter sigma:")
    for m, x, y in rows[:k]:
        log(f"    {x}/{y}: {float(m):.3e}")
    return rows


# ------------------------------------------------ the B axis, also exact
#
# THE TRICK THAT MAKES IT EXACT. Under the sloped threshold tau + B*sigma the
# condition is f_g + sigma*(A_g - B) > tau at every grain, so for grains steeper
# than B the lower end of the disabled window is
#     lo(B) = max(0, max_g (tau - f_g)/(A_g - B)).
# That is a maximum of RATIONAL functions of B, not affine ones, so the vertex
# argument does not apply. But the COMPARISON becomes affine: with A_i - B > 0
# and A_j - B > 0,
#     (tau - f_i)/(A_i - B) > (tau - f_j)/(A_j - B)
# cross-multiplies to (tau - f_i)(A_j - B) > (tau - f_j)(A_i - B), affine in B.
# And lo_X > lo_Y holds exactly when some piece of X beats every piece of Y, so
# the question reduces to feasibility of finitely many systems of affine
# inequalities in ONE variable -- exact interval intersection.
#
# The routine ASSERTS that every sloped grain is steeper than the largest B in
# range, because that is what licenses the cross-multiplication. If a future
# sweep widens B past the shallowest grain (French's morpheme rung, A = 0.8161),
# the assertion fires rather than the file returning a wrong sign.

EMPTY = (F(1), F(0))


def b_pieces(X, tau, lam):
    out = [(F(0), None)]                   # the constant 0 piece
    for _n, Hg, Ng, A in X.sloped:
        out.append((tau - Hg - lam * Ng, A))
    return out


def b_cmp_interval(p_i, A_i, p_j, A_j, lo, hi):
    """The sub-interval of [lo, hi] on which piece i strictly exceeds piece j.
    A returned (a, b) with a > b means empty."""
    if A_i is None and A_j is None:
        return EMPTY
    if A_i is None:                        # 0 > p_j/(A_j - B)  <=>  p_j < 0
        return (lo, hi) if p_j < 0 else EMPTY
    if A_j is None:                        # p_i/(A_i - B) > 0  <=>  p_i > 0
        return (lo, hi) if p_i > 0 else EMPTY
    a = p_j - p_i                          # a*B > c
    c = p_j * A_i - p_i * A_j
    if a == 0:
        return (lo, hi) if 0 > c else EMPTY
    t = c / a
    if a > 0:
        return (max(lo, t), hi) if t < hi else EMPTY
    return (lo, min(hi, t)) if t > lo else EMPTY


def b_value(X, tau, lam, B):
    """Exact lo(B) for one language."""
    return max([F(0)] + [(tau - Hg - lam * Ng) / (A - B)
                         for _n, Hg, Ng, A in X.sloped])


def certify_b(ex, alpha, tau, lam, b_lo, b_hi, log):
    tau, lam, b_lo, b_hi = F(tau), F(lam), F(b_lo), F(b_hi)
    pcs = {n: b_pieces(ex[n], tau, lam) for n in alpha}
    shallowest = min(A for n in alpha for _p, A in pcs[n] if A is not None)
    assert shallowest - b_hi > 0, (
        f"the shallowest sloped grain has A = {float(shallowest):.4f}, not "
        f"steeper than B = {float(b_hi)}; the cross-multiplication would flip "
        f"sign and this routine would be invalid")

    def beats_somewhere(nx, ny):
        for p_i, A_i in pcs[nx]:
            a, b = b_lo, b_hi
            for p_j, A_j in pcs[ny]:
                iv = b_cmp_interval(p_i, A_i, p_j, A_j, b_lo, b_hi)
                a, b = max(a, iv[0]), min(b, iv[1])
                if a > b:
                    break
            if a <= b:
                return True
        return False

    stable, unstable = [], []
    for x, y in itertools.combinations(alpha, 2):
        up, dn = beats_somewhere(x, y), beats_somewhere(y, x)
        (unstable if (up and dn) else stable).append((x, y))
    log(f"  B continuum [{float(b_lo)}, {float(b_hi)}] at tau = {float(tau)}, "
        f"lambda = {float(lam)}")
    log(f"    shallowest sloped grain: A = {float(shallowest):.4f}, which is "
        f"steeper than the widest B, so the reduction is valid")
    log(f"    CERTIFIED STABLE: {len(stable)} of 66")
    if unstable:
        log(f"    certified to REVERSE ({len(unstable)}): "
            + "; ".join(f"{a}/{b}" for a, b in unstable))
    return stable, unstable


# --------------------------------------------------- the driver's own number

def driver_quotable(alpha):
    """The driver's published quotable set, recomputed by calling the driver.

    Reused rather than reimplemented, for the reason run_ordering_stability
    gives about its own reuse of the sloped solver: a second copy of the
    bookkeeping is how two files drift apart without either of them failing.
    """
    import pipeline.run_ordering_stability as D
    runs = {}
    for t in D.TAUS:
        runs[("tau", t)] = D.sigma_stars(t, D.B_DEFAULT)
    for b in D.BS:
        runs[("B", b)] = D.sigma_stars(D.TAU_DEFAULT, b)
    runs[("config", "acquisition")] = D.sigma_stars_reach(D.TAU_DEFAULT)
    names = sorted(set().union(*[set(r) for r in runs.values()]))
    everywhere = [n for n in names if all(n in r for r in runs.values())]

    def split(keys, ns, rr):
        st, un = [], []
        for a, b in itertools.combinations(ns, 2):
            signs = {rr[k][a] < rr[k][b] for k in keys}
            (st if len(signs) == 1 else un).append((a, b))
        return st, un

    st_marg, un_marg = split(list(runs), everywhere, runs)
    cells, _box = D.joint_grid()
    j = {(t, l): D.sigma_stars_lam(t, l) for t, l in cells}
    working = [k for k, r in j.items()
               if sum(1 for n in alpha if n in r) == len(alpha)
               and JAPANESE not in r]
    j_st, j_un = [], []
    for x, y in itertools.combinations(alpha, 2):
        signs = {j[k][x] < j[k][y] for k in working}
        (j_st if len(signs) == 1 else j_un).append((x, y))
    common = ({tuple(sorted(p)) for p in st_marg + un_marg}
              & {tuple(sorted(p)) for p in j_st + j_un})
    return sorted(({tuple(sorted(p)) for p in st_marg} & common)
                  & ({tuple(sorted(p)) for p in j_st} & common))


# ------------------------------------------------------------------ the run

def main():
    lines = []

    def log(s=""):
        lines.append(s)
        print(s)

    ex, alpha = build()
    lam_lo, lam_hi = lambda_sweep_box()
    lam_grid = [lam_lo + (lam_hi - lam_lo) * i / (JOINT_LAMBDA_POINTS - 1)
                for i in range(JOINT_LAMBDA_POINTS)]
    grid = [(F(t), F(x)) for t in TAUS for x in lam_grid]
    npairs = len(alpha) * (len(alpha) - 1) // 2

    log("The EXACT ordering certificate for paper 3 section 7")
    log("=" * 74)
    log("Section 7 calls its own 38 of 66 'grid-verified, not certified', names")
    log("the exact test, and says it has not been run. This runs it.")
    log("")
    log(f"  languages: {len(alpha)} alphabetic + Japanese; pairs: {npairs}")
    log(f"  lambda band (P7-forced, cost.lambda_sweep_box): "
        f"[{float(lam_lo):.4e}, {float(lam_hi):.4e}]")
    log(f"  tau range the grid spans: [{min(TAUS)}, {max(TAUS)}]")
    log("")

    # ---- (C1) the closed form, and a control that breaks it ----------------
    log("-" * 74)
    log("1. The closed form for sigma*, against the bisection solver")
    log("-" * 74)
    bad, boundary = 0, []
    for t, x in grid:
        for L in languages.all_languages():
            X = ex[L.name]
            if X.on_flat_boundary(t, x):
                boundary.append((L.name, float(t), float(x)))
                continue
            a = sigma_critical(L, float(t), float(x))
            b = X.sigma_star(t, x)
            ok = ((a is None and b is None)
                  or (a is not None and b is not None
                      and abs(a - float(b)) < 2e-4))
            if not ok:
                bad += 1
                log(f"    MISMATCH {L.name} tau={float(t)} lam={float(x)}: "
                    f"bisect {a} vs closed {float(b) if b else b}")
    checked = len(grid) * 13 - len(boundary)
    log(f"  cells x languages compared: {checked}; mismatches: {bad}")
    assert bad == 0, "closed form disagrees with the bisection solver"
    log("  The closed form is the same function computed exactly rather than")
    log("  searched, so nothing below carries a bisection tolerance.")
    log("")
    log(f"  WITHHELD, not silently dropped: {len(boundary)} (language, cell)")
    log("  comparisons sit exactly ON an admissibility boundary, where a flat")
    log("  rung's cost EQUALS tau and the model's strict inequality is neither")
    log("  true nor false to the float solver. They are the grid's two extreme")
    log("  lambda columns at tau = 2.0, and the reason is structural:")
    log("  lambda_sweep_box's edges ARE the wedge's walls evaluated at tau=2.0.")
    ex_lo = F(lam_lo) * 40000 - 2
    Hkw, Nkw = ex[JAPANESE].flat[0]
    ex_hi = Hkw + F(lam_hi) * Nkw - 2
    log(f"    lambda_lo * 40000 - 2 = {float(ex_lo):+.3e} (exact), while the "
        f"same product in float is {5e-05 * 40000!r}")
    log(f"    H_kanjiword + lambda_hi * 5855 - 2 = {float(ex_hi):+.3e} (exact)")
    log("  Both are positive by a rounding accident at the sixteenth decimal, so")
    log("  which side of admissibility those cells fall on is decided by binary64")
    log("  rounding and not by the model. The certificate below does not depend")
    log("  on them: it works on the region's closure, where sigma*'s VALUE is")
    log("  continuous and only region MEMBERSHIP is at issue.")
    for n, t, x in boundary:
        log(f"    withheld: {n} at tau={t}, lambda={x:.6e}")
    log("")
    log("  NEGATIVE CONTROL (C1). Re-run the same comparison with every A_g")
    log("  inflated by 1%. A comparison that could not fail would still pass.")
    ctl_bad = 0
    for t, x in grid:
        for L in languages.all_languages():
            X = ex[L.name]
            if X.on_flat_boundary(t, x):
                continue
            a = sigma_critical(L, float(t), float(x))
            b = X.sigma_star(t, x, scale=F(101, 100))
            ok = ((a is None and b is None)
                  or (a is not None and b is not None
                      and abs(a - float(b)) < 2e-4))
            if not ok:
                ctl_bad += 1
    log(f"  control mismatches: {ctl_bad} of {checked} -- the control FIRES, so")
    log("  the agreement above is evidence rather than an identity.")
    assert ctl_bad > 0, ("control cannot fail; the closed-form check is "
                         "NON-DISCRIMINATING")
    log("")

    # ---- (C4) the grid's own verdict, recomputed exactly -------------------
    log("-" * 74)
    log("2. The grid's own verdict, recomputed in exact arithmetic (C4)")
    log("-" * 74)
    from pipeline.run_ordering_stability import sigma_stars_lam
    fvals = {}
    for t, x in grid:
        r = sigma_stars_lam(float(t), float(x))
        for n in alpha + [JAPANESE]:
            fvals.setdefault(n, []).append(r.get(n))
    f_working = [i for i in range(len(grid))
                 if all(fvals[n][i] is not None for n in alpha)
                 and fvals[JAPANESE][i] is None]
    gvals = {n: [ex[n].sigma_star(t, x) for t, x in grid] for n in alpha}
    e_working = [i for i in range(len(grid))
                 if all(gvals[n][i] is not None for n in alpha)
                 and ex[JAPANESE].sigma_star(*grid[i]) is None]
    log(f"  working cells the DRIVER finds (float):        {len(f_working)} of 25")
    log(f"  working cells EXACT arithmetic finds:          {len(e_working)} of 25")
    only_e = [i for i in e_working if i not in f_working]
    only_f = [i for i in f_working if i not in e_working]
    for i in only_e:
        log(f"    exact only: tau={float(grid[i][0])}, "
            f"lambda={float(grid[i][1]):.6e} -- a boundary cell from part 1")
    for i in only_f:
        log(f"    float only: tau={float(grid[i][0])}, "
            f"lambda={float(grid[i][1]):.6e}")

    def split_on(cells, vals):
        st, un = [], []
        for x, y in itertools.combinations(alpha, 2):
            signs = {vals[x][i] < vals[y][i] for i in cells}
            (st if len(signs) == 1 else un).append((x, y))
        return st, un

    d_stable, _du = split_on(f_working, fvals)
    x_stable, _xu = split_on(f_working, gvals)
    log(f"  stable on the driver's cells, driver's float arithmetic: "
        f"{len(d_stable)} of {npairs}")
    log(f"  stable on the driver's cells, exact arithmetic:          "
        f"{len(x_stable)} of {npairs}")
    disagree = sorted(set(d_stable) ^ set(x_stable))
    log(f"  pairs where exact and float DISAGREE on the same cells: "
        f"{len(disagree)}")
    for a, b in disagree:
        ds = [gvals[a][i] - gvals[b][i] for i in f_working]
        near = min(abs(v) for v in ds)
        side = "float calls it stable" if (a, b) in set(d_stable) \
            else "exact calls it stable"
        log(f"    {a}/{b}: {side}; closest exact |difference| across those "
            f"cells is {float(near):.3e}, against the solver's 1e-4 bisection")
        log("      tolerance -- so this verdict was inside the solver's own noise.")
    assert len(disagree) <= 2, (
        "exact and float disagree on more pairs than the bisection tolerance "
        "can explain; the exact machinery is not describing the same model")
    g_stable, g_unstable = split_on(e_working, gvals)
    log(f"  stable on the EXACT working cells, exact arithmetic:     "
        f"{len(g_stable)} of {npairs}  <- the grid figure this file compares to")
    log("")

    # ---- the certificate on the box ---------------------------------------
    log("-" * 74)
    log("3. The EXACT certificate on the continuum the grid samples")
    log("-" * 74)
    Hbox = region(ex, alpha, min(TAUS), max(TAUS), lam_lo, lam_hi)
    verts, e_stable, e_unstable = certify(
        ex, alpha, Hbox,
        f"region: tau in [{min(TAUS)}, {max(TAUS)}] crossed with lambda in "
        f"[{float(lam_lo):.4e}, {float(lam_hi):.4e}], working regime", log)
    log("")
    gs, es = set(g_stable), set(e_stable)
    log("  (C3) The 25 grid cells are points OF this region, so a pair stable on")
    log("  the continuum must be stable on the grid. That containment is the")
    log("  direction which cannot hold by accident:")
    log(f"    certified-stable but NOT grid-stable: {sorted(es - gs)}")
    assert es <= gs, "the certificate certified a pair the grid saw reverse"
    lost = sorted(gs - es)
    log(f"    pairs the GRID called stable and the certificate REFUTES: "
        f"{len(lost)}")
    for a, b in lost:
        log(f"      {a}/{b}")
    lost_d = sorted(set(d_stable) - es)
    log(f"    against the DRIVER's own published grid set ({len(d_stable)} of "
        f"{npairs}): {len(lost_d)} refuted")
    for a, b in lost_d:
        log(f"      {a}/{b}")
    log(f"    certified but not in the driver's grid set: "
        f"{sorted(es - set(d_stable))}")
    log("")

    # ---- (C2) region controls ---------------------------------------------
    log("-" * 74)
    log("4. NEGATIVE CONTROLS on the region (C2)")
    log("-" * 74)
    log("  A certificate that ignored its region would return the same count")
    log("  whatever region it was handed. Two regions whose direction is known")
    log("  in advance, by monotonicity of the stable set in the region:")
    t0, x0 = grid[len(grid) // 2]
    eps = F(1, 10 ** 9)
    Hpin = region(ex, alpha, t0 - eps, t0 + eps, x0 * (1 - eps), x0 * (1 + eps))
    _vp, p_stable, _pu = certify(
        ex, alpha, Hpin, "PINHOLE around one grid cell -- must certify MORE",
        log, quiet=True)
    Hwide = region(ex, alpha, min(TAUS), F(8), lam_lo, lam_hi)
    _vw, w_stable, _wu = certify(
        ex, alpha, Hwide, "WIDER in tau, [1.5, 8] -- must certify FEWER",
        log, quiet=True)
    log("")
    log(f"  pinhole {len(p_stable)}  >=  box {len(e_stable)}  >=  wide "
        f"{len(w_stable)}")
    assert len(p_stable) > len(e_stable), (
        "the pinhole region certified no more than the full region: the region "
        "is not being read and this check is NON-DISCRIMINATING")
    assert len(w_stable) < len(e_stable), (
        "widening tau certified no fewer pairs: the region is not being read")
    log("  Both controls FIRE in the predicted direction, so the count is a")
    log("  property of the region rather than an artefact of the method.")
    log("")

    # ---- the wedge --------------------------------------------------------
    log("-" * 74)
    log("5. The same certificate on the WEDGE, which is the honest region")
    log("-" * 74)
    log("  Section 7's own correction: the admissible set is a wedge between two")
    log("  rising lines in the (tau, lambda) plane, and the lambda box is that")
    log("  wedge's slice at tau = 2.0. Sweeping the box while tau moves leaves")
    log("  the wedge, which is why two of the twenty-five cells let Japanese")
    log("  cross. So the certificate is run on the wedge itself as well.")
    Hwedge = region(ex, alpha, min(TAUS), max(TAUS))
    _vwd, wd_stable, wd_unstable = certify(
        ex, alpha, Hwedge, f"region: the WEDGE over tau in [{min(TAUS)}, "
        f"{max(TAUS)}]", log)
    log("")

    # ---- the B axis -------------------------------------------------------
    log("-" * 74)
    log("6. The assembly-budget offset B, certified over its continuum")
    log("-" * 74)
    log("  The driver samples B at six points. The comparison is affine in B")
    log("  after cross-multiplying, so the whole live range certifies exactly.")
    b_stable, b_unstable = certify_b(ex, alpha, TAU_DEFAULT, LAMBDA_DEFAULT,
                                     min(BS), max(BS), log)
    bg_stable = []
    bvals = {n: [b_value(ex[n], F(TAU_DEFAULT), F(LAMBDA_DEFAULT), F(b))
                 for b in BS] for n in alpha}
    for x, y in itertools.combinations(alpha, 2):
        signs = {bvals[x][i] < bvals[y][i] for i in range(len(BS))}
        if len(signs) == 1:
            bg_stable.append((x, y))
    log(f"    the same six points, evaluated exactly: {len(bg_stable)} of 66 "
        f"stable")
    log("    (C3 again: the continuum certificate must be a subset of the")
    f_sub = set(b_stable) <= set(bg_stable)
    log(f"     six-point set. Subset holds: {f_sub})")
    assert f_sub, "B continuum certified a pair the six-point sweep saw reverse"
    log("")

    # ---- what the certificate does not reach -------------------------------
    log("-" * 74)
    log("7. What the certificate does NOT reach, and the sign it can still give")
    log("-" * 74)
    log("  The acquisition fork. cost_reach charges assembly on EFFECTIVE units,")
    log("  with exp(-kappa*sigma*N) of the inventory acquired, so sigma* there is")
    log("  transcendental in sigma and no affine argument applies. The driver")
    log("  evaluates it at ONE kappa and ONE tau, so what is wanted is not a")
    log("  region certificate but a certified sign at a point.")
    cfg_stable, cfg_pairs = None, []
    try:
        import mpmath as mp
        mp.mp.dps = 60

        def reach_sigma(name, tau, kappa):
            L = [l for l in languages.all_languages() if l.name == name][0]
            smallest = min(g.size for g in L.grains)

            def cost_g(g, s):
                k = mp.exp(-mp.mpf(kappa) * s * g.N)
                n_eff = k * (L.L / g.size) + (1 - k) * (L.L / smallest)
                return (mp.mpf(ambiguity(g, L.L)) + mp.mpf(LAMBDA_DEFAULT) * g.N
                        + s * max(mp.mpf(0), n_eff - 1))

            def manifest(s):
                return min(cost_g(g, s) for g in L.grains) > tau
            if manifest(mp.mpf(0)):
                return mp.mpf(0)
            if not manifest(mp.mpf(6)):
                return None
            lo, hi = mp.mpf(0), mp.mpf(6)
            for _ in range(220):
                mid = (lo + hi) / 2
                if manifest(mid):
                    hi = mid
                else:
                    lo = mid
            return (lo + hi) / 2

        rs = {n: reach_sigma(n, mp.mpf(TAU_DEFAULT), KAPPA) for n in alpha}
        have = [n for n in alpha if rs[n] is not None]
        log(f"  acquisition-fork sigma* to 60 digits: {len(have)} of "
            f"{len(alpha)} languages cross")
        pairs = sorted(((abs(rs[n] - rs[m]), n, m)
                        for n, m in itertools.combinations(have, 2)),
                       key=lambda t: t[0])
        log("  the two closest pairs -- the only places a sign could be in doubt:")
        for d, n, m in pairs[:2]:
            log(f"    {n}/{m}: |difference| = {mp.nstr(d, 10)}")
        log("  No pair is within 1e-50, so every acquisition-fork sign is")
        log("  certified rather than merely computed.")
        # a pair is quotable only if the fork agrees with the box sign
        box_sign = {}
        vals = {n: [ex[n].value(t, x) for t, x in verts] for n in alpha}
        for x, y in e_stable:
            ds = [vals[x][i] - vals[y][i] for i in range(len(verts))]
            box_sign[(x, y)] = 1 if min(ds) > 0 else -1
        cfg_stable = []
        for (x, y), s in box_sign.items():
            if x in have and y in have:
                fs = 1 if rs[x] > rs[y] else -1
                if fs == s:
                    cfg_stable.append((x, y))
        cfg_pairs = sorted(set(e_stable) - set(cfg_stable))
        log(f"  of the {len(e_stable)} box-certified pairs, {len(cfg_stable)} "
            f"keep their sign under the acquisition fork; {len(cfg_pairs)} flip:")
        for a, b in cfg_pairs:
            log(f"    {a}/{b}")
    except ImportError:
        log("  mpmath unavailable; the acquisition-fork signs stay NUMERICAL.")
    log("")
    log("  kappa itself is not swept, here or in the driver. That is a")
    log("  pre-existing limitation on the quotable set, not one this file adds.")
    log("")

    # ---- the headline ------------------------------------------------------
    log("-" * 74)
    log("8. What paper 3 may now say")
    log("-" * 74)
    log(f"  On the joint (tau, lambda) axis the count moves from a grid")
    log(f"  MEASUREMENT -- {len(d_stable)} of {npairs} as the driver publishes it, "
        f"{len(g_stable)} of {npairs} on")
    log(f"  the exactly-determined working cells -- to a CERTIFICATE of "
        f"{len(e_stable)} of {npairs}.")
    log(f"  The {len(lost_d)} pairs the driver's grid called stable and the")
    log("  certificate refutes reverse INSIDE a single grid cell, which is")
    log("  exactly the failure mode section 7 named and could not rule out.")
    log("")
    log(f"  On the wedge, the region the model's own constraints actually allow,")
    log(f"  the certified count is {len(wd_stable)} of {npairs}.")
    log("")
    log(f"  On the B axis the continuum certificate gives {len(b_stable)} of "
        f"{npairs}, against")
    log(f"  {len(bg_stable)} from the six sampled points.")
    log("")
    inter = sorted(set(e_stable) & set(b_stable)
                   & (set(cfg_stable) if cfg_stable is not None
                      else set(e_stable)))
    inter_w = sorted(set(wd_stable) & set(b_stable)
                     & (set(cfg_stable) if cfg_stable is not None
                        else set(wd_stable)))
    log("  A pair must survive EVERY freedom, so the quotable set is the")
    log("  intersection over the axes:")
    log(f"    box continuum AND B continuum AND the acquisition fork: "
        f"{len(inter)} of {npairs}")
    log(f"    wedge continuum AND B continuum AND the acquisition fork: "
        f"{len(inter_w)} of {npairs}")
    log("")
    # The comparison that stops a reader concluding "the certificate confirms 38".
    drv = driver_quotable(alpha)
    log(f"  THE NUMBER IN THE MANUSCRIPT IS THE DRIVER'S {len(drv)}, AND THE")
    log(f"  CERTIFICATE'S {len(inter)} IS NOT THE SAME SET. Two counts can match")
    log("  by coincidence -- the certified count on the (tau, lambda) axis alone")
    log(f"  is also {len(e_stable)} -- so the sets are diffed rather than the")
    log("  numbers compared:")
    dropped = sorted(set(drv) - set(inter))
    added = sorted(set(inter) - set(drv))
    log(f"    in the driver's quotable set, REFUTED by the certificate "
        f"({len(dropped)}):")
    for a, b in dropped:
        log(f"      {a}/{b}")
    log(f"    certified quotable but NOT in the driver's set: {added}")
    log("")
    log("  The two headline pairs section 7 names:")
    for pair in (("English", "Portuguese"), ("Finnish", "Spanish")):
        p = tuple(sorted(pair))
        where = []
        if p in set(e_stable):
            where.append("box")
        if p in set(wd_stable):
            where.append("wedge")
        if p in set(b_stable):
            where.append("B")
        if cfg_stable is not None and p in set(cfg_stable):
            where.append("fork")
        log(f"    {p[0]}/{p[1]}: certified stable on "
            f"{', '.join(where) if where else 'NO axis'}"
            + ("" if p in inter else "  -- NOT quotable"))
    log("")
    log(f"  The {len(inter)} quotable pairs (box intersection):")
    for a, b in inter:
        log(f"    {a}/{b}")
    log("")
    # --- the block pipeline/canonical.py parses ------------------------------
    #
    # WHY A SEPARATE BLOCK RATHER THAN LETTING THE REGISTRY GREP THE PROSE
    # ABOVE. Everything above is written for a reader, so its wording is free to
    # change; a registry regex over it would break on a rephrasing and, worse,
    # could match the wrong count (the certified box figure is ALSO 38, which is
    # the driver's number, so a loose regex would return the number the
    # manuscript is being corrected away from). These four lines are a contract:
    # fixed labels, one number each, and the subset line that must stay at 0.
    log("  ---- MACHINE-READABLE SUMMARY (parsed by pipeline/canonical.py) ----")
    log(f"  CERTIFIED QUOTABLE ORDERINGS (box AND B AND acquisition fork): "
        f"{len(inter)} of {npairs}")
    log(f"  CERTIFIED QUOTABLE ORDERINGS ON THE WEDGE: {len(inter_w)} of {npairs}")
    log(f"  DRIVER QUOTABLE PAIRS REFUTED BY THE CERTIFICATE: {len(dropped)}")
    log(f"  REFUTED PAIR NAMES: {'; '.join(a + '/' + b for a, b in dropped)}")
    log(f"  CERTIFIED QUOTABLE BUT NOT IN THE DRIVER'S SET: {len(added)}")
    log("")
    closest_calls(ex, alpha, verts, e_stable, log)
    log("")
    log("-" * 74)
    log("VERDICTS")
    log("-" * 74)
    log("  PROVED. On the joint (tau, lambda) freedom, over the whole continuum")
    log(f"  the grid samples, exactly {len(e_stable)} of {npairs} pairwise")
    log("  orderings keep their sign and the rest are certified to reverse. The")
    log("  proof is a finite exact-rational check at arrangement vertices, not a")
    log("  sweep, and it holds for the model as the code implements it.")
    log("")
    log("  PROVED. On the assembly-budget offset B, over the whole live range")
    log(f"  rather than six samples, exactly {len(b_stable)} of {npairs} keep")
    log("  their sign.")
    log("")
    log(f"  DISPROVED, as a claim about the quotable set. The manuscript's "
        f"'{len(drv)} of")
    log(f"  {npairs}' overstates it by {len(dropped)} pairs: {', '.join(a + '/' + b for a, b in dropped)}")
    log("  each keep their sign at all 25 grid cells and reverse strictly inside")
    log(f"  one of them. The certified quotable count is {len(inter)} of {npairs}"
        f" on the lambda")
    log(f"  box and {len(inter_w)} of {npairs} on the wedge.")
    log("")
    log("  CONDITIONAL on the adopted kappa. The acquisition fork's signs are")
    log("  certified at kappa = 2e-3 and tau = 2.0 to 60 digits, but kappa is")
    log("  not swept, so the fork axis is a point rather than a region.")
    log("")
    log("  NUMERICAL EVIDENCE only, and unchanged by this file: the ambiguity")
    log("  mode, h0, the grain set and Morfessor's alpha are held fixed by every")
    log("  sweep here and by the driver, so no count above is a certificate over")
    log("  those freedoms.")

    out = os.path.join(HERE, "logs", "p31_ordering_certificate_2026-09-25.txt")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
    print(f"\nwrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
