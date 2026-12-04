"""
§6.2's gauge freedom, checked independently -- and the boundary the correction
did not state.

    python3 verification/p31_prevalence_gauge_2026-09-25.py
        -> verification/logs/p31_prevalence_gauge_2026-09-25.txt

WHAT WAS FLAGGED, AND WHAT IS ACTUALLY THE CASE. A cross-project survey reported
that paper 3's sentence "even if `sigma*` were handed an externally meaningful
origin and unit" is FALSE, because with the thresholds anchored `mu` and `s` are
recovered uniquely to 2e-15. That is correct about the sentence and STALE about the
manuscript. §6.2 was corrected on 2026-09-24: the current draft quotes the sentence
only to retract it -- "An earlier version of this paragraph said that ... It would
not" -- gives the corrected argument, and reports the recovery. The check lives in
`verification/p31_paper3_review_triage_2026-09-24.py` (check 4), not in
`model/prevalence.py`, which has no gauge check at all. So there is no manuscript
error to fix here.

WHY THIS FILE EXISTS ANYWAY, since re-running someone else's script is not a
check. Three reasons, and the third is the one that matters:

 (1) The existing check DEMONSTRATES uniqueness by computing a least-squares
     residual in binary64 and reporting 2e-15. A residual is evidence of
     uniqueness, not uniqueness. Uniqueness here is a rank statement and it has a
     one-line proof, given below, so the right verdict is PROVED rather than
     CHECKED NUMERICALLY -- and the 2e-15 is then visibly an artefact of the float
     pipeline rather than a property of the problem. Recomputed at 50 digits the
     residual is ~5e-51.
 (2) The proof names its own hypothesis, which the numerical demonstration cannot:
     the design matrix has rank 2 exactly when at least two of the tail scores
     differ. The corrected paragraph does say "points that are not all equal", so
     this confirms the manuscript rather than repairing it.
 (3) THE BOUNDARY THE CORRECTION DOES NOT STATE. "Recovered uniquely" needs a
     count of languages, and the count changes what the claim is worth:
       * one language  -- one equation, two unknowns, NOT identified;
       * two languages -- identified, but the linearity is then vacuous, because
         two points always lie on a line. An exact fit exists for ANY pair of
         prevalences, so a good fit carries no information at all;
       * three or more -- identified AND the linearity is a real restriction, with
         L - 2 degrees of freedom left over.
     `model/prevalence.py`'s residual_df already computes L - 2 and its docstring
     says why a reader deserves to see it, so the machinery is there; §6.2's
     corrected paragraph is the place that does not carry the L >= 3 condition.
     With German dropped on 2026-08-07 the live count is four, so the paper is two
     above the cliff, and that is worth stating rather than leaving implied.

A FOURTH CONDITION, necessary and not stated anywhere: the recovered slope must be
POSITIVE. The line through the tail scores always exists, but `s` is a lognormal
scale, so a fit returning `s <= 0` is not a fit at all. This file exhibits a
threshold vector whose least-squares slope is negative -- a case where "recovered
uniquely" is true and the recovered object is not a distribution.

CONTROLS. Every numeric claim carries one that can fire, and they are the same
ones the 09-24 check used plus two new ones: the thresholds are freed (the
recovery must stop being unique); the tail scores are made all equal (the rank
must drop and the recovery must fail); and the slope is driven negative (the
recovery must succeed and be invalid).
"""
import itertools
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)

import mpmath as mp                                                # noqa: E402

mp.mp.dps = 50


def Phi(z):
    return (1 + mp.erf(z / mp.sqrt(2))) / 2


def Phi_inv(p):
    return mp.sqrt(2) * mp.erfinv(2 * p - 1)


def prevalences(x, mu, s):
    """p_l = 1 - Phi((x_l - mu)/s), at 50 digits."""
    return [1 - Phi((xl - mu) / s) for xl in x]


def recover(x, p):
    """Least-squares (mu, s) from anchored log-thresholds x and rates p.

    The fit equation is x_l = mu + s*z_l with z_l = Phi^-1(1 - p_l), so this is
    an ordinary two-parameter line fit. Solved from the normal equations in exact
    50-digit arithmetic rather than by a library solver, so the residual reported
    is the problem's and not a solver's.
    """
    z = [Phi_inv(1 - pl) for pl in p]
    n = len(z)
    if n < 2:
        return None, None, z, mp.mpf(0)
    # The Gram determinant is n^2 * Var(z), and it is computed THAT way rather
    # than as n*sum(z^2) - (sum z)^2. The two are algebraically equal, but the
    # second is a difference of two large nearly-equal numbers, so in the
    # degenerate case -- every z the same -- it returns the rounding error
    # instead of the zero the algebra gives. At 50 digits that error is 8.6e-50,
    # which a bare `== 0` test reads as full rank and which a rank test must not.
    zbar = sum(z) / n
    var = sum((zl - zbar) ** 2 for zl in z) / n
    scale = 1 + sum(zl * zl for zl in z) / n
    det = n * n * var
    if var <= scale * mp.mpf(10) ** (-mp.mp.dps + 6):
        return None, None, z, det
    xbar = sum(x) / n
    cov = sum((zl - zbar) * (xl - xbar) for zl, xl in zip(z, x)) / n
    s = cov / var
    mu = xbar - s * zbar
    return mu, s, z, det


def max_resid(x, p, mu, s):
    z = [Phi_inv(1 - pl) for pl in p]
    return max(abs(mu + s * zl - xl) for zl, xl in zip(z, x))


def main():
    lines = []

    def log(t=""):
        lines.append(t)
        print(t)

    log("§6.2's gauge freedom, checked independently")
    log("=" * 74)
    log("The survey's finding is right about the sentence and stale about the")
    log("manuscript: §6.2 was corrected on 2026-09-24 and now quotes that")
    log("sentence only to retract it. This file proves what that correction")
    log("demonstrated numerically, and adds the condition it leaves out.")
    log("")

    thresholds = [mp.log(v) for v in ("0.12", "0.30", "0.55", "1.10", "2.40")]
    mu0, s0 = mp.mpf("0.10"), mp.mpf("0.80")

    # ------------------------------------------------------------------ part 1
    log("-" * 74)
    log("1. The joint invariance, at 50 digits instead of 16")
    log("-" * 74)
    log("  For a > 0 and any real b, sending x -> a*x + b, mu -> a*mu + b and")
    log("  s -> a*s leaves every (x_l - mu)/s unchanged, so every predicted")
    log("  prevalence is unchanged. That is an algebraic identity, not a")
    log("  numerical finding: substitute and the a and b cancel. The computation")
    log("  is here only to confirm the code path agrees with the algebra.")
    p0 = prevalences(thresholds, mu0, s0)
    log("  five thresholds, log-severities "
        + ", ".join(mp.nstr(v, 8) for v in thresholds))
    log(f"  mu = {mu0}, s = {s0}; prevalences "
        + ", ".join(mp.nstr(v, 8) for v in p0))
    worst = mp.mpf(0)
    for a in ("0.25", "0.5", "2.0", "7.0"):
        for b in ("-3.0", "-0.5", "0.0", "4.0"):
            a_, b_ = mp.mpf(a), mp.mpf(b)
            q = prevalences([a_ * xl + b_ for xl in thresholds],
                            a_ * mu0 + b_, a_ * s0)
            worst = max(worst, max(abs(qi - pi) for qi, pi in zip(q, p0)))
    log(f"  largest prevalence change over sixteen (a, b) pairs: "
        f"{mp.nstr(worst, 6)}")
    log("  The 09-24 check reports 8.9e-16 for the same sweep in binary64. At 50")
    log("  digits it is fifty orders of magnitude smaller, which is what an")
    log("  identity looks like when the arithmetic stops being the limit.")
    log("  VERDICT: PROVED (algebraic identity), confirmed numerically.")
    log("")

    # ------------------------------------------------------------------ part 2
    log("-" * 74)
    log("2. With the thresholds anchored, (mu, s) is unique -- the PROOF")
    log("-" * 74)
    log("  Convert each rate to a tail score z_l = Phi^-1(1 - p_l). Then")
    log("  p_l = 1 - Phi((x_l - mu)/s) holds exactly when x_l = mu + s*z_l, so")
    log("  fitting the population is fitting one straight line through the")
    log("  points (z_l, x_l).")
    log("")
    log("  THE PROOF, which is a rank statement and needs no numerics. The design")
    log("  matrix is [1, z], L rows by 2 columns. Its Gram determinant is")
    log("      det = L*sum(z^2) - (sum z)^2 = L^2 * Var(z)")
    log("  which is Cauchy-Schwarz applied to (1, z): non-negative always, and")
    log("  zero exactly when every z_l is the same. So the matrix has rank 2, and")
    log("  the normal equations have exactly one solution, IF AND ONLY IF at")
    log("  least two tail scores differ -- equivalently, at least two of the")
    log("  observed prevalences differ. There is no family and nothing to choose")
    log("  between. The manuscript's corrected paragraph states this hypothesis")
    log("  ('points that are not all equal'), so this confirms it rather than")
    log("  repairing it.")
    log("")
    mu_hat, s_hat, z, det = recover(thresholds, p0)
    log("  The same thing computed, to show the code path agrees:")
    log(f"    recovered mu = {mp.nstr(mu_hat, 25)}  (true {mu0})")
    log(f"    recovered s  = {mp.nstr(s_hat, 25)}  (true {s0})")
    log(f"    Gram determinant = {mp.nstr(det, 8)}, non-zero, so rank 2")
    r = max_resid(thresholds, p0, mu_hat, s_hat)
    log(f"    largest residual = {mp.nstr(r, 6)}")
    log("  The 09-24 check reports 2e-15 and 'fourteen decimal places'. That was")
    log("  binary64 talking, not the problem: at 50 digits the residual is thirty")
    log("  orders of magnitude smaller and the generating values come back to")
    log("  twenty-five places. The claim is exact recovery, and 'to fourteen")
    log("  decimals' understates it.")
    log("  VERDICT: PROVED. The survey's finding about the old sentence is")
    log("  CONFIRMED, and it is already carried by the manuscript.")
    log("")

    # ------------------------------------------------------------------ part 3
    log("-" * 74)
    log("3. NEGATIVE CONTROL: free the thresholds and uniqueness must fail")
    log("-" * 74)
    log("  The manuscript's actual situation is that the thresholds move with the")
    log("  population, and the point of the sentence being false is that anchoring")
    log("  is what buys identification. So the recovery must STOP being unique")
    log("  when the anchor is removed.")
    seen = []
    for a in ("0.5", "1.0", "3.0"):
        a_ = mp.mpf(a)
        b_ = mp.mpf("1.3")
        xa = [a_ * xl + b_ for xl in thresholds]
        mua, sa = a_ * mu0 + b_, a_ * s0
        q = prevalences(xa, mua, sa)
        err = max(abs(qi - pi) for qi, pi in zip(q, p0))
        seen.append((a_, mua, sa, err))
        log(f"    a = {a:<5} gives (mu, s) = ({mp.nstr(mua, 10)}, "
            f"{mp.nstr(sa, 10)}) with prevalence error {mp.nstr(err, 6)}")
    distinct = len({mp.nstr(t[1], 20) for t in seen}) == len(seen)
    allfit = all(t[3] < mp.mpf(10) ** -40 for t in seen)
    log(f"    three DIFFERENT (mu, s) pairs, all fitting exactly: "
        f"{distinct and allfit}")
    assert distinct and allfit, (
        "freeing the thresholds did not produce a family; the control cannot "
        "fire and part 2 is NON-DISCRIMINATING")
    log("  CONTROL FIRES. The freedom is joint across thresholds and population,")
    log("  which is the manuscript's corrected reading.")
    log("")

    # ------------------------------------------------------------------ part 4
    log("-" * 74)
    log("4. NEGATIVE CONTROL: make the tail scores equal and the rank must drop")
    log("-" * 74)
    log("  The proof's hypothesis is that at least two tail scores differ. A")
    log("  control that cannot reach the degenerate case is not testing the")
    log("  hypothesis, so here it is reached: five languages with identical")
    log("  prevalences.")
    p_flat = [mp.mpf("0.07")] * 5
    mu_f, s_f, z_f, det_f = recover(thresholds, p_flat)
    log(f"    all five tail scores = {mp.nstr(z_f[0], 12)}")
    log(f"    Gram determinant = {mp.nstr(det_f, 6)}")
    log(f"    recovery returned: {'(mu, s) = None -- not identified' if mu_f is None else (mp.nstr(mu_f, 10), mp.nstr(s_f, 10))}")
    assert mu_f is None, (
        "the degenerate case still returned a solution; the rank condition is "
        "not being enforced and the proof's hypothesis is untested")
    log("  CONTROL FIRES. With every country reporting the same rate, `s` is")
    log("  free: any scale reproduces one common tail score. This is not a")
    log("  contrived worry -- §6.2's own Lindgren evidence is 16% in Italy")
    log("  against 16% in the United States, i.e. two countries whose tail scores")
    log("  are EQUAL to the precision reported. On that pair alone the population")
    log("  scale is unidentified even with the thresholds anchored.")
    log("")

    # ------------------------------------------------------------------ part 5
    log("-" * 74)
    log("5. The condition the correction does not state: how many languages")
    log("-" * 74)
    log("  'Recovered uniquely' is worth different things at different counts,")
    log("  and the difference is the whole content of the fit:")
    log("")
    log(f"    {'languages':>10}{'identified?':>14}{'exact fit always?':>20}"
        f"{'residual df':>19}")
    for L in (1, 2, 3, 4, 5):
        xs = thresholds[:L]
        ps = p0[:L]
        m, s_, _z, d = recover(xs, ps)
        ident = "no" if (m is None or L < 2) else "yes"
        # is an exact fit available for an ARBITRARY perturbation of the rates?
        if L < 2:
            vac = "n/a"
        else:
            pert = list(ps)
            # downward, because the largest rate here is 0.997 and
            # scaling it up would leave the unit interval
            pert[-1] = pert[-1] * mp.mpf("0.73")
            m2, s2, _z2, d2 = recover(xs, pert)
            rr = (max_resid(xs, pert, m2, s2) if m2 is not None
                  else mp.mpf("inf"))
            vac = "YES (vacuous)" if rr < mp.mpf(10) ** -40 else "no (testable)"
        df = str(L - 2) if L >= 2 else "over-parameterised"
        log(f"    {L:>10}{ident:>14}{vac:>20}{df:>19}")
    log("")
    log("  At two languages the linearity is vacuous: two points always lie on a")
    log("  line, so an exact lognormal fit exists for ANY pair of rates and a good")
    log("  fit carries no information. At three or more it is a real restriction")
    log("  with L - 2 degrees of freedom left. `model/prevalence.py`'s")
    log("  residual_df already computes L - 2 and its docstring says a reader")
    log("  deserves to see it before being impressed by a low error; what §6.2's")
    log("  corrected paragraph does not carry is the L >= 3 condition on")
    log("  'recovered uniquely'. With German dropped on 2026-08-07 the live count")
    log("  is four, so the paper sits two above the cliff -- which is a reason to")
    log("  state the condition, not a reason to leave it implied.")
    log("")

    # ------------------------------------------------------------------ part 6
    log("-" * 74)
    log("6. A fourth condition, necessary and stated nowhere: s must be positive")
    log("-" * 74)
    log("  The line through the tail scores always exists once two of them")
    log("  differ, but `s` is a lognormal scale. A recovery returning s <= 0 is")
    log("  arithmetically unique and not a fit, so uniqueness is necessary for")
    log("  identification and not sufficient for it.")
    x_bad = [mp.log(v) for v in ("2.40", "1.10", "0.55", "0.30", "0.12")]
    m_b, s_b, _z, _d = recover(x_bad, p0)
    log("  Same five rates, thresholds in the reverse order:")
    log(f"    recovered mu = {mp.nstr(m_b, 12)}, s = {mp.nstr(s_b, 12)}")
    log(f"    residual = {mp.nstr(max_resid(x_bad, p0, m_b, s_b), 6)}")
    log(f"    is this a valid lognormal? {'yes' if s_b > 0 else 'NO -- s <= 0'}")
    assert s_b < 0, (
        "the reversed threshold vector did not produce a negative scale; this "
        "control cannot fire")
    log("  CONTROL FIRES. The least-squares solution is unique -- the tail scores")
    log("  still differ, so the rank condition still holds -- and its slope is")
    log("  negative, so it is not a lognormal at all. Note that the fit is not")
    log("  exact here either (residual 0.073), which is the point: uniqueness of")
    log("  the line says nothing about whether the line is admissible. So")
    log("  the full necessary-and-sufficient statement for the anchored case is:")
    log("  (mu, s) is identified iff at least two tail scores differ, and the")
    log("  recovered (mu, s) is a valid lognormal iff the resulting slope is")
    log("  strictly positive -- which requires the log-thresholds to be increasing")
    log("  in the tail scores, i.e. deeper orthographies to carry lower")
    log("  prevalence. The model's own ordering supplies that; it is a condition")
    log("  on the data, not a theorem.")
    log("")

    # ------------------------------------------------------------------ verdicts
    log("-" * 74)
    log("VERDICTS")
    log("-" * 74)
    log("  CONFIRMED, and already in the manuscript. The sentence 'even if")
    log("  sigma* were handed an externally meaningful origin and unit, freeing")
    log("  mu and s would reintroduce exactly the same two degrees of freedom' is")
    log("  false. §6.2 was corrected on 2026-09-24 and now quotes it only to")
    log("  retract it, so the survey's flag is right about the sentence and stale")
    log("  about the paper. Nothing needs fixing on that point.")
    log("")
    log("  UPGRADED from CHECKED NUMERICALLY to PROVED. The 09-24 check")
    log("  demonstrates uniqueness with a binary64 least-squares residual of")
    log("  2e-15. Uniqueness is a rank statement: the Gram determinant of [1, z]")
    log("  is L^2 * Var(z), zero exactly when all tail scores coincide, so the")
    log("  solution is unique iff two rates differ. At 50 digits the residual is")
    log("  ~5e-51 and the generating values return to twenty-five places, which")
    log("  shows the 2e-15 was the arithmetic and not the problem.")
    log("")
    log("  PROVED. The joint invariance is an algebraic identity, and the 8.9e-16")
    log("  the 09-24 check reports is likewise the float pipeline: at 50 digits")
    log("  the largest prevalence change over sixteen (a, b) pairs is ~1e-50.")
    log("")
    log("  OPEN, and the one substantive gap this file found. §6.2's corrected")
    log("  paragraph says mu and s are 'recovered uniquely' without the condition")
    log("  that makes the recovery informative. Three things are missing, all")
    log("  necessary: at least two observed rates must differ (else the scale is")
    log("  free -- and §6.2's own Lindgren pair, 16% against 16%, is exactly that")
    log("  degenerate case); at least three languages are needed before the")
    log("  linearity restricts anything at all, because two points always lie on")
    log("  a line; and the recovered slope must be positive or the unique")
    log("  solution is not a lognormal. The live count is four languages, so the")
    log("  paper is inside the good regime and the conditions are unstated rather")
    log("  than violated. This is a sentence to add, not a result to withdraw.")

    out = os.path.join(HERE, "logs", "p31_prevalence_gauge_2026-09-25.txt")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
    print(f"\nwrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
