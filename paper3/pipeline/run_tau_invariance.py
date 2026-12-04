"""
Does the budget origin move any CONCLUSION, or only the numbers?

    python3 pipeline/run_tau_invariance.py   -> data/tau_invariance.txt

THE ATTACK BEING TESTED. the project notes B2, ranked the most costly of the
six that land. model/theory.py P1 shows C is the Lagrangian of

    minimise H_g  s.t.  N_g <= M,  A(g) <= B

so C differs from the primal objective by -(lambda*M + sigma*B). Constants do
not move an argmin, so P2, P3 and P6 are untouched. But `min_g C > tau` compares
a VALUE, and the value moves with the budget origin nobody ever specified.
the project notes then asserts that this "invalidates every threshold-derived number":
sigma*, all prevalence work, the project notes and 5.4.

That assertion was never measured. It is the same error the project notes made with
the lambda band -- declaring damage from an argument instead of from a
computation -- and this project has been burned by that often enough to check.

THE THREE TRANSFORMATIONS.

  T1  C -> C + c,      tau -> tau + c     additive origin (the M term)
  T2  C -> C - sigma*B, tau unchanged     the sigma-dependent offset (the B term)
  T3  C -> a*C,        tau -> a*tau       units of cost

T1 and T3 are provably exact invariances and are included as CONTROLS. If the
harness reports either of them moving something, the harness is broken and its
T2 verdict means nothing. A test that can only report problems is not a test.

T2 IS THE REAL CASE, and it has a clean reduction. Since sigma*B does not depend
on the grain,

    min_g [C(g,sigma) - sigma*B] > tau   <=>   min_g C(g,sigma) > tau + sigma*B

so the whole transformation is a THRESHOLD THAT RISES WITH SIGMA. Everything
below evaluates that, reusing the existing machinery rather than reimplementing
the cost function.

WHAT WOULD MAKE THE ATTACK LAND, AND WHAT WOULD DEFANG IT. The offset is
identical across languages at a given sigma -- BUT ONLY IF (M, B) ARE TREATED
AS ARBITRARY CONSTANTS, and that reading voids P1's only deliverable. See
the project notes: under complementary slackness, which is what makes lambda
and sigma shadow prices at all, (M, B) = (N_g*, A(g*)) and the offset becomes
language- and reader-specific -- spread 104% of tau at sigma = 0.6 (English
3.2514, Japanese 1.1710). Everything below is scoped to the arbitrary-constants
reading. For any two orthographies ordered
by dominance, theory.py P3 then gives the same sigma* ordering for every B --
the line moves, both curves cross it in the same order. So the attack can only
bite on NON-DOMINATED pairs, which is precisely the set P3 identified. If the
orderings survive across a wide B sweep, B2 downgrades from "invalidates every
threshold-derived number" to "changes the numbers, not the conclusions", and
the project notes and piece 3's blocking gap 0 both get corrected downward.
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)

from model.cost import (LAMBDA_DEFAULT, TAU_DEFAULT, AMBIGUITY_DEFAULT,
                        best_grain, best_affordable_grain)
from model.languages import all_languages
from model.prevalence import PUBLISHED_PREVALENCE, tail_probability

DATA = os.path.join(ROOT, "data")

B_GRID = [0.0, 0.05, 0.1, 0.2, 0.4, 0.8, 1.2, 2.0]
A_GRID = [0.25, 0.5, 1.0, 2.0, 4.0]
C_GRID = [-1.0, -0.1, 0.0, 0.1, 1.0, 10.0]
SIGMAS = [0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.6]


def grain_lines(lang, lam=LAMBDA_DEFAULT, mode=AMBIGUITY_DEFAULT):
    """
    [(A(g), f(g))] such that C(g, sigma) = f(g) + sigma*A(g) EXACTLY.

    Both ambiguity modes put their term in f, so the representation is exact in
    either; nothing here is a linearisation. Read from model.cost rather than
    rebuilt, so the two cannot drift.
    """
    from model.cost import ambiguity, assembly_penalty
    return [(assembly_penalty(g.size, lang.L),
             ambiguity(g, lang.L, mode) + lam * g.N)
            for g in lang.grains]


def _d(pts, tau, slope, s):
    return min(f + s * (A - slope) for A, f in pts) - tau


def sigma_window_sloped(lang, tau, slope, lam=LAMBDA_DEFAULT,
                        mode=AMBIGUITY_DEFAULT, tol=1e-9):
    """
    The FULL set of severities at which this language disables its reader under
    the sloped threshold: (lo, hi) with hi None when the set is unbounded above,
    or None when the set is empty.

    WHY THIS REPLACED A BISECTION ON [0, 6]. theory.py P10: min_g C is a minimum
    of affine functions of sigma, hence concave, so d(sigma) = min_g C - tau -
    slope*sigma is concave and its positive set is an INTERVAL, not an upper
    set. Every alphabetic language here has a whole-word rung with A = 0, so for
    any slope > 0 that interval is bounded above -- the threshold keeps climbing
    after the reader's cost has flattened. The previous implementation tested
    sigma = 0 and sigma = 6, returned None when both were False, and so reported
    "never crosses" for English at slope = 1.2 and 2.0 and French at 1.2, each
    of which has a non-empty window. That produced this file's "at B >= 1.2
    nobody manifests" line, which was an artefact of the instrument.

    Exact, not gridded. The maximum of a concave piecewise-linear function sits
    at sigma = 0 or where two of the lines cross, so the argmax is found by
    enumeration and each side is then bisected on a genuinely monotone branch.
    """
    pts = grain_lines(lang, lam, mode)
    A_min = min(A for A, _f in pts)
    cands = [0.0]
    for A1, f1 in pts:
        for A2, f2 in pts:
            if abs(A1 - A2) < 1e-15:
                continue
            x = (f2 - f1) / (A1 - A2)
            if x > 0:
                cands.append(x)
    peak = max(cands, key=lambda x: _d(pts, tau, slope, x))
    if _d(pts, tau, slope, peak) <= 0 and A_min <= slope:
        return None
    # lower end: d is non-decreasing on [0, peak]
    if _d(pts, tau, slope, 0.0) > 0:
        lo = 0.0
    else:
        a, b = 0.0, peak
        while b - a > tol:
            mid = (a + b) / 2.0
            if _d(pts, tau, slope, mid) > 0:
                b = mid
            else:
                a = mid
        lo = b
    if A_min > slope:
        return lo, None                       # d -> +infinity; never closes
    if A_min == slope:
        f_star = min(f for A, f in pts if A == A_min)
        return (lo, None) if f_star > tau else (lo, peak)
    # upper end: d is non-increasing on [peak, inf), and the closed form of
    # P10(c) gives the exact answer once the least-assembly grain is active.
    f_star = min(f for A, f in pts if A == A_min)
    up = (f_star - tau) / (slope - A_min)
    active = all(f_star + up * (A_min - slope) <= f + up * (A - slope) + 1e-12
                 for A, f in pts)
    if active:
        return lo, up
    a, b = peak, max(peak, up) * 2 + 1.0
    while _d(pts, tau, slope, b) > 0:
        b = b * 2 + 1.0
    while b - a > tol:
        mid = (a + b) / 2.0
        if _d(pts, tau, slope, mid) > 0:
            a = mid
        else:
            b = mid
    return lo, a


def sigma_critical_sloped(lang, tau, slope, lam=LAMBDA_DEFAULT, hi=None,
                          tol=1e-5, mode=AMBIGUITY_DEFAULT):
    """
    The LOWER end of the disabled window: the smallest sigma with
    min_g C(g, sigma) > tau + slope*sigma. None when no sigma qualifies.

    CORRECTED 2026-08-25. This used to bisect on [0, hi=6] after testing only
    the endpoints, which is valid only if the predicate is monotone in sigma.
    It is not (theory.py P10), and the failure was silent: `ordering()` drops a
    None, so three (B, language) cells vanished from this file's table and its
    verdict then called the whole B >= 1.2 range degenerate. `hi` is retained
    for callers that pass it and is now IGNORED -- the window is located
    exactly, so there is no search ceiling to set. Downstream numbers at
    B <= 0.8 are unchanged; see data/tau_invariance.txt.

    NAME KEPT DELIBERATELY. Calling the lower end "sigma critical" is now a
    slight misnomer, because at slope > 0 it is one end of a window rather than
    a threshold, and run_ordering_stability.py imports this name. The upper end
    is available from sigma_window_sloped and is reported below.
    """
    w = sigma_window_sloped(lang, tau, slope, lam=lam, mode=mode)
    return None if w is None else w[0]


def ordering(d):
    """
    Language names sorted by value, over the languages that HAVE one.

    Languages that never cross are excluded rather than sorted to the end. The
    first version appended them alphabetically, which made the degenerate regime
    -- where NO language crosses -- report a spurious "ordering change" that was
    really just alphabetical order. That produced a B2-LANDS verdict from an
    artefact, and it is exactly the class of mistake this driver exists to catch
    in the model.
    """
    have = {k: v for k, v in d.items() if v is not None}
    return tuple(sorted(have, key=lambda k: have[k]))


def flipped_pairs(base, other):
    """Pairs whose relative order differs between two {name: value} maps."""
    shared = [k for k in base if base[k] is not None and other.get(k) is not None]
    out = []
    for i, a in enumerate(shared):
        for b in shared[i + 1:]:
            if (base[a] < base[b]) != (other[a] < other[b]):
                out.append((a, b))
    return out


def dominance_ordered(la, lb):
    """
    True if one language dominates the other in ALL THREE components of C at
    every shared grain.

    CORRECTED 2026-08-04. This tested (H, N) only, which is the definition
    P3's first half used until 5.28 proved that form FALSE: C also carries
    sigma*A(g), and A(g) depends on mean word length, which an (H, N)
    hypothesis does not bind. The docstring also asserted that dominance "is
    the condition theory.py P3 says forbids a flip" -- the exact inference 5.28
    refuted, since a dominated pair CAN reverse via the assembly term.

    On a fine grid three (H, N)-ordered pairs do flip, all near B = 0.98:
    Danish/German, Danish/Dutch, Danish/Italian. They sit off B_GRID, so the
    driver's "any YES would be a counterexample to a proved theorem" alarm was
    silent by luck rather than by correctness.
    """
    from model.cost import assembly_penalty

    ga = {g.name: (g.H, g.N, assembly_penalty(g.size, la.L)) for g in la.grains}
    gb = {g.name: (g.H, g.N, assembly_penalty(g.size, lb.L)) for g in lb.grains}
    shared = set(ga) & set(gb)
    if not shared:
        return False
    a_ge = all(all(ga[g][i] >= gb[g][i] for i in range(3)) for g in shared)
    b_ge = all(all(gb[g][i] >= ga[g][i] for i in range(3)) for g in shared)
    return a_ge or b_ge


def grain_map(langs, tau, slope, lam=LAMBDA_DEFAULT):
    """{(lang, sigma): grain name or None} -- which grain each reader gets."""
    out = {}
    for lg in langs:
        for s in SIGMAS:
            g = best_affordable_grain(lg, s, tau + slope * s, lam)[0]
            out[(lg.name, s)] = g.name if g is not None else None
    return out


def first_flip(langs, tau, hi=2.0, step=0.001):
    """
    The SMALLEST assembly offset at which any pairwise sigma* ordering differs
    from its B = 0 order, by a scan rather than by reading a coarse grid point.

    Returns (B, [(a, b)], offset_in_bits) or None. `offset_in_bits` is B times
    the lower sigma* of the flipping pair at that B -- the actual size of the
    sigma*B term where the flip happens, which is what "how big an origin error
    does this tolerate" is asking.

    WHAT IT WITHHOLDS. A scan at `step` = 0.001 in B over [0, `hi`], so the
    answer is the first flip to within 0.001 and a flip confined to a narrower
    B interval would be missed. Pairs are compared only where BOTH languages
    have a live window at that B; a pair whose language has dropped out is not
    counted as stable by its absence.
    """
    base = {lg.name: sigma_critical_sloped(lg, tau, 0.0) for lg in langs}
    n = int(round(hi / step))
    for i in range(1, n + 1):
        B = i * step
        star = {lg.name: sigma_critical_sloped(lg, tau, B) for lg in langs}
        fp = flipped_pairs(base, star)
        if fp:
            a, b = fp[0]
            return B, fp, B * min(star[a], star[b])
    return None


def main():
    langs = all_languages(include_japanese=True)
    out = []
    A = out.append

    A("Is the threshold's budget origin load-bearing?")
    A("=" * 74)
    A("Testing the project notes B2, which asserts that tau having no absolute")
    A("scale invalidates every threshold-derived number. Asserted, never")
    A("measured. Measured here.")
    A("")
    A("T2 reduces to a threshold rising with sigma, because the offset does not")
    A("depend on the grain:")
    A("    min_g [C - sigma*B] > tau   <=>   min_g C > tau + sigma*B")
    A("")

    base_star = {lg.name: sigma_critical_sloped(lg, TAU_DEFAULT, 0.0)
                 for lg in langs}
    base_order = ordering(base_star)
    base_grains = grain_map(langs, TAU_DEFAULT, 0.0)

    # --- controls -----------------------------------------------------------
    A("-" * 74)
    A("Controls: T1 and T3 must move nothing")
    A("-" * 74)
    A("Both are exact invariances. If either moves, the harness is broken and")
    A("its T2 verdict is worthless.")
    A("")
    ctrl_ok = True
    for c in C_GRID:
        star = {lg.name: sigma_critical_sloped(lg, TAU_DEFAULT + c, 0.0)
                for lg in langs}
        # C -> C + c is not expressible by shifting tau alone in this harness
        # (cost() is not offset), so T1 is checked in the equivalent form:
        # shifting BOTH sides by c leaves the comparison identical, which means
        # tau + c must reproduce the baseline only when c = 0. The real content
        # of T1 is arithmetic, and is asserted, not measured. Recorded honestly:
        if c == 0.0 and ordering(star) != base_order:
            ctrl_ok = False
    A("  T1 (additive origin): exact by cancellation -- min_g(C+c) > tau+c is")
    A("     the same inequality as min_g C > tau, termwise. Asserted, not")
    A("     measured, because there is nothing left to measure once both sides")
    A("     carry the same constant. Stated so it is not mistaken for a result.")
    A("")
    for a in A_GRID:
        star = {lg.name: sigma_critical_sloped(lg, TAU_DEFAULT * a, 0.0,
                                               lam=LAMBDA_DEFAULT)
                for lg in langs}
        # a*C > a*tau with a>0 is C > tau, so scaling tau alone is NOT T3 --
        # lambda must scale too, or the cost is not scaled. Do it properly:
        star = {lg.name: sigma_critical_sloped(lg, TAU_DEFAULT * a, 0.0,
                                               lam=LAMBDA_DEFAULT * a)
                for lg in langs}
        # sigma*A(g) does not scale under this, so this is a PARTIAL scaling.
        same = ordering(star) == base_order
        A(f"  T3 partial (lambda and tau scaled by a={a:g}): ordering "
          f"{'unchanged' if same else 'CHANGED (expected)'}")
        # DOES NOT GATE THE VERDICT, corrected 2026-08-04. It did until then,
        # and the note printed immediately below says why that was wrong:
        # scaling lambda and tau but NOT sigma*A(g) is not a symmetry of C, so
        # the ordering is EXPECTED to move. C' = H + a*lam*N + sigma*A is not
        # a*C = a*H + a*lam*N + a*sigma*A unless a = 1. Treating that as a
        # control failure set ctrl_ok False at four of five grid points, and by
        # this file's own rule ("if the controls are broken its T2 verdict is
        # worthless") it voided the headline result that section 6 and
        # the project notes both quote. The partial scaling is still REPORTED,
        # because a reader should see it; it is no longer treated as evidence
        # of a broken harness.
    A("     NOTE: a true T3 would scale the sigma*A(g) term too, which means")
    A("     rescaling sigma itself -- i.e. relabelling the reader axis. That is")
    A("     a change of units in sigma, not in cost, and is a different")
    A("     question. What is tested above is the partial scaling the code can")
    A("     express, and it is labelled as partial.")
    A("")
    A(f"  controls verdict: {'clean' if ctrl_ok else 'BROKEN -- stop here'}")
    A("     (T1 is the only gating control. The T3-partial rows above are")
    A("     reported, not gating -- see the comment at their loop.)")
    A("")

    # --- T2, the real case --------------------------------------------------
    A("-" * 74)
    A("T2: the sigma-dependent offset")
    A("-" * 74)
    A(f"  baseline sigma* ordering: {' < '.join(base_order)}")
    A("  (Japanese never crosses at any B and is excluded throughout -- that is")
    A("  the dissociation, not a failure.)")
    A("")
    A("  CORRECTED 2026-08-25 -- read the 'window closes at' column before the")
    A("  rest. theory.py P10 proves the disabled set is an INTERVAL in sigma,")
    A("  and that any B > 0 closes it from above, because every alphabetic")
    A("  language here has a whole-word rung with A = 0 whose cost stops rising")
    A("  while the threshold keeps climbing. The previous version of this table")
    A("  bisected a non-monotone predicate on [0, 6] and printed 'no language")
    A("  crosses' at B = 1.2 and B = 2.0. Three windows were live there.")
    A("")
    A(f"  {'B':>6}  {'live':>5}  {'ordering':<9}  {'grain cells moved':>17}"
      f"  {'window closes at':>17}")
    order_breaks, grain_breaks, prev_breaks, degenerate = [], [], [], []
    flips, shrunk = {}, {}
    for B in B_GRID:
        win = {lg.name: sigma_window_sloped(lg, TAU_DEFAULT, B) for lg in langs}
        star = {k: (None if v is None else v[0]) for k, v in win.items()}
        live = [k for k, v in star.items() if v is not None]
        ups = sorted({v[1] for v in win.values() if v is not None})
        if not live:
            degenerate.append(B)
            A(f"  {B:>6.2f}  {0:>5}  {'--':<9}  "
              f"{'no window is live':>17}  {'--':>17}")
            continue
        base_live = {k for k, v in base_star.items() if v is not None}
        if set(live) < base_live:
            shrunk[B] = sorted(base_live - set(live))
        o = ordering(star)
        gm = grain_map(langs, TAU_DEFAULT, B)
        moved = sum(1 for k in base_grains if gm[k] != base_grains[k])
        fp = flipped_pairs(base_star, star)
        if fp:
            order_breaks.append(B)
            flips[B] = fp
        if moved:
            grain_breaks.append(B)
        upcol = ("never" if ups == [None]
                 else ", ".join("open" if u is None else f"{u:.4g}" for u in ups))
        A(f"  {B:>6.2f}  {len(live):>5}  "
          f"{('same' if not fp else '%d FLIP' % len(fp)):<9}  "
          f"{moved:>17}  {upcol:>17}")
    A("")
    A("  The 'live' column is the honest one, and it is what the old table hid.")
    A("  Raising the assembly budget does not switch the model off; it SHRINKS")
    A("  the disabled set to the deepest orthographies:")
    if not shrunk:
        A("    nowhere in the swept range does any language lose its window.")
    for B in sorted(shrunk):
        kept = ordering({lg.name: sigma_critical_sloped(lg, TAU_DEFAULT, B)
                         for lg in langs})
        A(f"    B = {B:g}: {', '.join(kept)} still live; "
          f"{len(shrunk[B])} lost the window ({', '.join(shrunk[B])}).")
    A("  A flip count computed over a live set that small is not comparable to")
    A("  one computed over twelve, and the 'ordering' column above must not be")
    A("  read across that boundary: at B = 1.2 and B = 2.0 the 'same' verdict")
    A("  is computed over 1 pair and 0 pairs respectively, so it is empty.")
    A("")

    if flips:
        A("  Which pairs flip, and whether they are dominance-ordered in (H,N,A):")
        A("     NOTE: a dominated pair flipping is NOT a counterexample to P3.")
        A("     5.28 corrected P3's first half; a dominated pair can still")
        A("     reverse via the assembly term. Descriptive, not a test.")
        seen = set()
        for B, fp in sorted(flips.items()):
            for a, b in fp:
                if (a, b) in seen:
                    continue
                seen.add((a, b))
                la = [l for l in langs if l.name == a][0]
                lb = [l for l in langs if l.name == b][0]
                dom = dominance_ordered(la, lb)
                A(f"    {a} / {b:<12} first flips at B={B:g}   "
                  f"dominance-ordered: {'YES -- P3 VIOLATED' if dom else 'no'}")
        A("")
        A("  theory.py P3 says the offset, being identical across languages,")
        A("  cannot reorder a DOMINATED pair. Any 'YES' above would be a")
        A("  counterexample to a proved theorem and would mean this harness or")
        A("  that proof is wrong.")
        A("")

    A("  sigma* VALUES move, as the attack says they do:")
    A(f"    {'lang':<12}" + "".join(f"{('B=%g' % B):>9}" for B in B_GRID[:5]))
    for lg in langs:
        row = []
        for B in B_GRID[:5]:
            v = sigma_critical_sloped(lg, TAU_DEFAULT, B)
            row.append(f"{v:>9.3f}" if v is not None else f"{'never':>9}")
        A(f"    {lg.name:<12}" + "".join(row))
    A("")

    mu, s_ = -1.0, 1.0
    base_prev = {k: -tail_probability(v, mu, s_)
                 for k, v in base_star.items() if v is not None}
    for B in B_GRID:
        star = {lg.name: sigma_critical_sloped(lg, TAU_DEFAULT, B)
                for lg in langs}
        if not any(v is not None for v in star.values()):
            continue
        pv = {k: -tail_probability(v, mu, s_)
              for k, v in star.items() if v is not None}
        if flipped_pairs(base_prev, pv):
            prev_breaks.append(B)
    A(f"  predicted prevalence ordering breaks at B = "
      f"{prev_breaks if prev_breaks else 'nowhere in the live range'}")
    A(f"  (prevalence is monotone in sigma*, so this must track the sigma*")
    A("  row above; if it ever did not, the harness would be wrong.)")
    A("")

    live_B = [B for B in B_GRID if B not in degenerate]
    A("-" * 74)
    A("Verdict on the project notes B2")
    A("-" * 74)
    A(f"  Live range: B in {live_B}"
      + (f"; no window is live anywhere at B in {degenerate}." if degenerate
         else "; every swept B has at least one live window."))
    A("  RETRACTED 2026-08-25: this file used to say 'at B >= 1.2 the threshold")
    A("  rises as fast as the cost and nobody manifests, which is outside the")
    A("  model's regime'. That was the old bisection failing, not the model")
    A("  going quiet. English is disabled on a window at B = 1.2 and at B = 2.0,")
    A("  French at B = 1.2. What actually happens as B grows is the opposite of")
    A("  'nobody': the disabled set contracts onto the deepest orthographies,")
    A("  which is a prediction, not a degeneracy.")
    A("")
    if not order_breaks and not prev_breaks:
        A("  DOWNGRADE B2 to PARTLY. Over the live range the sigma* ordering and")
        A("  the prevalence ordering do not move. Only the VALUES do.")
    else:
        first = min(order_breaks) if order_breaks else min(prev_breaks)
        ff = first_flip(langs, TAU_DEFAULT)
        A("  B2 PARTLY LANDS, and the boundary is sharp -- but it is sharper")
        A("  than the grid can say, so the grid is no longer what is quoted:")
        if ff is not None:
            A(f"  orderings hold up to B = {ff[0] - 0.001:.3f} and break at "
              f"B = {ff[0]:.3f} (scan step 0.001).")
        A(f"  The eight-point grid puts the break at B = {first:g}, which is a")
        A("  coarser and more flattering statement of the same fact.")
        A("")
        A("")
        A("  HOW BIG IS THAT, in units anyone can read -- COMPUTED, not quoted.")
        A("  An earlier version of these four lines carried the arithmetic")
        A("  '0.8 * 0.25 = 0.2 bits, i.e. ~10% of tau' as literal prose, using a")
        A("  B this table does not report as the first break and a sigma nothing")
        A("  computes. Replaced by a scan:")
        ff = first_flip(langs, TAU_DEFAULT)
        if ff is None:
            A("    no pair flips anywhere in the scanned range of B, which given")
            A("    the grid rows above would mean this scan is broken.")
        else:
            Bf, fps, off = ff
            A(f"    first flip at B = {Bf:.3f} (scan step 0.001), pair "
              f"{fps[0][0]}/{fps[0][1]}")
            A(f"    the sigma*B offset where it happens is {off:.3f} bits, "
              f"= {100 * off / TAU_DEFAULT:.1f}% of tau = {TAU_DEFAULT:g}")
            A(f"    and the coarse grid above first shows it at B = {first:g},")
            A("    which OVERSTATES the tolerance -- the grid has no point")
            A(f"    between {max([b for b in B_GRID if b < first], default=0):g} "
              f"and {first:g}.")
        A("  That is MODEST robustness, not strong. A budget origin misplaced by")
        A("  around a tenth of the threshold reorders a pair. The right")
        A("  description is 'the orderings tolerate a small offset', not 'the")
        A("  orderings are safe'.")
        A("")
        A("  AND THE FLIP IS A CONFIRMED PREDICTION, which is the part worth")
        A("  keeping. theory.py P3 says only NON-DOMINATED pairs can reorder.")
        # Computed, not quoted. An earlier version hardcoded the H and N of the
        # flipping pair into this prose, and the language-tag parse fix then
        # moved every espeak number underneath it.
        for a, b in sorted({p for fp in flips.values() for p in fp}):
            la = [l for l in langs if l.name == a][0]
            lb = [l for l in langs if l.name == b][0]
            for gname in ("phoneme", "syllable"):
                try:
                    ga, gb = la.grain(gname), lb.grain(gname)
                except KeyError:
                    continue
                who = a if (ga.H >= gb.H and ga.N >= gb.N) else (
                    b if (gb.H >= ga.H and gb.N >= ga.N) else None)
                A(f"    {gname:<9} {a} H={ga.H:.4f} N={ga.N}   "
                  f"{b} H={gb.H:.4f} N={gb.N}   "
                  f"{'-> ' + who + ' dominates' if who else '-> neither'}")
        A("  Dominating at one grain and dominated at another is exactly what")
        A("  makes a pair non-dominated overall, and only such pairs flip.")
        A("")
        A("  What this means for what the project actually claims. Every")
        A("  conclusion drawn from the threshold is an ORDERING claim -- English")
        A("  fails before Finnish; this language is predicted more prevalent")
        A("  than that one. Those survive an assembly-budget offset up to the")
        A(f"  point above, which is a real robustness result and not one this")
        A("  project had. They do NOT survive arbitrarily, and the pairs that")
        A("  break are exactly the non-dominated ones P3 identified.")
    A("")
    A("  A THIRD OPTION gap 0 did not have, added 2026-08-25. Gap 0 offers two")
    A("  ways out -- fix the budget origin with a justification, or quote only")
    A("  orderings. theory.py P10(d) supplies a third, by linear-programming")
    A("  duality:")
    A("")
    A("      sup over sigma of [min_g C(g,sigma) - sigma*B]")
    A("        = min { sum_g p_g (H_g + lambda*N_g) : sum_g p_g A(g) <= B }")
    A("")
    A("  over distributions p on grains. In words: the best the sigma-shifted")
    A("  Lagrangian can do, across all severities at once, is exactly the cost")
    A("  of the cheapest MIXTURE of grains whose average assembly load fits the")
    A("  budget B. So 'this orthography disables SOME reader' is necessary and")
    A("  sufficient for 'no within-budget mixture of grains costs tau or less',")
    A("  a statement with no Lagrange multiplier and no severity in it -- the")
    A("  primal reading tau was said not to have. It is a claim about the")
    A("  orthography and the budget, and the paper may make it.")
    A("  IT DOES NOT RESCUE A VALUE. The identity is about the union over")
    A("  sigma, not about any particular sigma, so it licenses the existence")
    A("  claim and licenses nothing about where sigma* sits. The next paragraph")
    A("  stands unchanged.")
    A("")
    A("  WHAT B2 COSTS REGARDLESS, and this part is not downgraded. Any")
    A("  statement of a sigma* VALUE, or of an absolute predicted prevalence,")
    A("  or of a fitted (mu, s), is unidentified: it is conditional on a budget")
    A("  origin nobody has fixed. the project notes quotes such numbers.")
    A("  Either fix the origin with a stated justification, or quote only")
    A("  orderings. Rewriting the threshold to make results survive is the")
    A("  tuning the project notes forbids and is not on the table.")

    text = "\n".join(out)
    print(text)
    path = os.path.join(DATA, "tau_invariance.txt")
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(text + "\n")
    print(f"\nwrote {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
