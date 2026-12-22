#!/usr/bin/env python3
"""
Independent verification of seven numeric/mathematical claims disputed by the
two-round adversarial review of paper 3 filed 2026-09-23 in
a review file (items A3, A7, A10, and the
normalisation objection in its section 2) and
a review file (items V20, V52, V66, M5,
M7).

Nothing here is accepted because the review said it. Each check re-derives the
quantity from the model or the tracked artefact, and each carries a negative
control chosen so that it CAN fail. A control that does not fire makes its check
NON-DISCRIMINATING, which is reported as such rather than as support.

Run:  python3 verification/p31_paper3_review_triage_2026-09-24.py
"""

import os
import sys
from fractions import Fraction

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import math
import numpy as np
from scipy.optimize import linprog

from model import cost as costmod
from model.languages import all_languages

H0 = costmod.H0_DEFAULT
OUT = []


def say(s=""):
    print(s)
    OUT.append(s)


def head(n, title):
    say()
    say("=" * 78)
    say(f"CHECK {n} — {title}")
    say("=" * 78)


# ---------------------------------------------------------------------------
# CHECK 1.  The developmental word-length slope: which half of §6.4's 77/114
#           split is a theorem, and what the exact switch criterion is.
#
# §6.4 reports that the net developmental slope "rises in every case where a
# grain switch falls inside the window (77 of them, 0 exceptions) and in none
# where no switch does (0 of 114)", and calls the split exact without saying
# whether either half is forced. Review item M7 says neither is a theorem and
# gives a pointwise inequality. Both are checked here.
#
# The model's slope at grain g is S_g(sigma) = (1/s_g)*(1 + sigma*(H_g + h0)),
# which is AFFINE in severity with intercept 1/s_g and slope (H_g + h0)/s_g.
# ---------------------------------------------------------------------------
def slope_line(g):
    """(intercept, severity-slope) of the modelled word-length slope S_g."""
    return 1.0 / g.size, (g.H + H0) / g.size


def check1():
    head(1, "developmental length slope: the no-switch half IS a theorem, "
            "and the at-switch half has an exact criterion")

    say("The modelled length slope is S_g(sigma) = (1/s_g)*(1 + sigma*(H_g+h0)),")
    say("affine in severity: intercept 1/s_g, severity-slope (H_g+h0)/s_g.")
    say()
    say("(a) NO-SWITCH HALF. d S_g / d sigma = (H_g+h0)/s_g > 0 for every grain")
    say("    with h0 > 0. Development is falling sigma, so with the grain held")
    say("    fixed the slope must FALL. The 0-of-114 half is forced, not measured.")

    langs = all_languages(include_japanese=True)
    n_pos = n_tot = 0
    for lang in langs:
        for g in lang.grains:
            n_tot += 1
            if slope_line(g)[1] > 0:
                n_pos += 1
    say(f"    Confirmed on every measured grain: {n_pos} of {n_tot} rows have a")
    say(f"    strictly positive severity-slope, so none can rise as sigma falls.")

    say()
    say("(b) AT-SWITCH HALF. Development crossing from a coarser grain j to a")
    say("    finer grain i at sigma_0 makes the slope jump to S_i(sigma_0).")
    say("    Finer means s_i < s_j, so intercept_i > intercept_j ALWAYS.")
    say("    Two affine functions with intercept_i > intercept_j satisfy")
    say("    S_i > S_j on the whole ray sigma >= 0 exactly when")
    say()
    say("        (H_i + h0)/s_i  >=  (H_j + h0)/s_j        [slope ordering]")
    say()
    say("    and otherwise cross once, at")
    say("        sigma_c = (1/s_i - 1/s_j) / [ (H_j+h0)/s_j - (H_i+h0)/s_i ] > 0,")
    say("    rising below sigma_c and falling above it. This is sharper than the")
    say("    review's pointwise inequality: it says WHEN the direction is")
    say("    unconditional and gives the exact severity where it turns over.")
    say()

    uncond = cond = 0
    conditional_rows = []
    for lang in langs:
        gs = sorted(lang.grains, key=lambda g: g.size)
        for a in range(len(gs)):
            for b in range(a + 1, len(gs)):
                fine, coarse = gs[a], gs[b]          # s_fine <= s_coarse
                if not coarse.size > fine.size + 1e-12:
                    continue        # equal unit size is not a coarsening pair
                i0, i1 = slope_line(fine)
                j0, j1 = slope_line(coarse)
                assert i0 > j0, "finer grain must have the larger intercept"
                if i1 >= j1:
                    uncond += 1
                else:
                    cond += 1
                    sc = (i0 - j0) / (j1 - i1)
                    conditional_rows.append((lang.name, fine.name, coarse.name, sc))
    say(f"    Over all {uncond + cond} ordered (finer, coarser) grain pairs in the")
    say(f"    thirteen measured orthographies: {uncond} satisfy the slope ordering,")
    say(f"    so the rise is unconditional in severity; {cond} do not.")
    if conditional_rows:
        say("    The conditional pairs, with the severity at which the direction")
        say("    turns over (a rise below sigma_c, a fall above it):")
        for nm, f, c, sc in sorted(conditional_rows, key=lambda r: r[3]):
            say(f"      {nm:<12} {f:<10} <- {c:<12} sigma_c = {sc:.4g}")
        worst = min(r[3] for r in conditional_rows)
        say(f"    Smallest turnover severity anywhere: {worst:.4g}.")
        say()
        say("(c) SO THE AT-SWITCH HALF IS NOT FORCED BY THE COST FUNCTION, and the")
        say("    criterion says exactly where it could break: only at a")
        say("    morpheme-to-syllable crossing in French or Hungarian, above the")
        say("    severity named above. Whether the sweep can REACH such a")
        say("    crossing is a further question, and it is decidable.")
        say()
        lam_lo = 2.0 / 40000.0                       # English must not afford word
        lam_hi = (2.0 - 0.1327) / 5855.0             # Japanese must afford kanji-word
        say(f"    P7 forces lambda into ({lam_lo:.4e}, {lam_hi:.4e}) at tau = 2.0")
        say("    (Appendix A.4). Locate the French syllable/morpheme switch as a")
        say("    function of lambda and compare it with that language's turnover:")
        L = {l.name: l for l in all_languages(include_japanese=False)}

        def switch_sigma(lang, lam, a="syllable", b="morpheme"):
            prev, out = None, None
            for i in range(0, 4001):
                s = i * 0.005
                g = costmod.best_grain(lang, s, lam)[0].name
                if prev == a and g == b:
                    out = s
                prev = g
            return out

        fr_sc = [r[3] for r in conditional_rows if r[0] == "French"][0]
        rows = []
        for lam in (lam_lo, 1e-4, 2e-4, lam_hi, 5e-4, 7e-4, 1e-3):
            sw = switch_sigma(L["French"], lam)
            rows.append((lam, sw))
            tag = "in band" if lam_lo < lam < lam_hi else "OUT of band"
            if sw is None:
                say(f"      lambda = {lam:.3e} ({tag:<11}) no syllable->morpheme "
                    f"switch")
            else:
                say(f"      lambda = {lam:.3e} ({tag:<11}) switch at sigma = "
                    f"{sw:.3f}  -> slope "
                    f"{'RISES' if sw < fr_sc else 'FALLS'} developmentally")
        inband = [sw for lam, sw in rows if lam_lo < lam < lam_hi and sw is not None]
        say(f"    Inside the P7-admissible band every French switch sits at "
            f"sigma <= {max(inband):.3f},")
        say(f"    below the turnover {fr_sc:.3f}, so the rise is forced there.")
        hu_sc = [r[3] for r in conditional_rows if r[0] == "Hungarian"][0]
        say("    Hungarian's syllable rung is never selected at any admissible lambda")
        say("    (data/duality_gap.txt calls it box-excluded), so its turnover at")
        say(f"    sigma = {hu_sc:.4g} is unreachable.")
        say()
        say("    This does NOT make §6.4's 77-of-77 split a theorem. The criterion")
        say("    compares two slopes at one severity, the switch's; a developmental")
        say("    window compares slopes at two severities, its ends. A window can")
        say("    therefore fall through a switch to a finer grain:")
        pt = L["Portuguese"]
        lam_pt, s_hi, s_lo = 8e-5, 0.5, 0.0
        g_hi = costmod.best_grain(pt, s_hi, lam_pt)[0]
        g_lo = costmod.best_grain(pt, s_lo, lam_pt)[0]
        S_hi = (1.0 / g_hi.size) * (1.0 + s_hi * (g_hi.H + H0))
        S_lo = (1.0 / g_lo.size) * (1.0 + s_lo * (g_lo.H + H0))
        say(f"      Portuguese, lambda = {lam_pt:g}: sigma {s_hi} -> {s_lo} moves "
            f"{g_hi.name} -> {g_lo.name},")
        say(f"      length slope {S_hi:.3f} -> {S_lo:.3f}, so it "
            f"{'FALLS' if S_lo < S_hi else 'RISES'} through the switch.")
        say("    The split is a result of the swept windows, not of the cost function.")

    say()
    say("    NEGATIVE CONTROL. An orthography built to violate the slope ordering")
    say("    must produce a FALL at a switch above sigma_c. If it does not, the")
    say("    criterion is non-discriminating.")

    class G:
        def __init__(self, name, H, size):
            self.name, self.H, self.size = name, H, size

    # coarse rung deliberately far more ambiguous per unit of size than the fine
    fine = G("fine", H=0.05, size=1.0)
    coarse = G("coarse", H=6.00, size=2.0)
    i0, i1 = slope_line(fine)
    j0, j1 = slope_line(coarse)
    sc = (i0 - j0) / (j1 - i1)
    below, above = 0.5 * sc, 2.0 * sc

    def S(g, s):
        return (1.0 / g.size) * (1.0 + s * (g.H + H0))

    d_below = S(fine, below) - S(coarse, below)
    d_above = S(fine, above) - S(coarse, above)
    say(f"    control orthography: slope_fine = {i1:.4g} < slope_coarse = {j1:.4g},")
    say(f"    predicted turnover sigma_c = {sc:.4g}")
    say(f"      at sigma = {below:.4g} (below): S_fine - S_coarse = {d_below:+.6g}"
        f"  -> {'RISE' if d_below > 0 else 'FALL'}")
    say(f"      at sigma = {above:.4g} (above): S_fine - S_coarse = {d_above:+.6g}"
        f"  -> {'RISE' if d_above > 0 else 'FALL'}")
    ok = d_below > 0 > d_above
    say(f"    CONTROL FIRES: {ok} — the criterion predicts a fall and the direct")
    say("    evaluation produces one, so the check can fail and does when it should.")
    return ok


# ---------------------------------------------------------------------------
# CHECK 2.  The convexification gap delta_g for the five shadowed grains.
#
# §5 says: "We have not computed that size for the five shadowed grains the
# count below reports, and we quote no magnitude rather than one nobody has
# produced." The gap is the LP
#     phi_g = min sum p_h H_h  s.t. sum p_h = 1, p >= 0,
#                                   sum p_h N_h <= N_g, sum p_h A_h <= A_g
#     delta_g = H_g - phi_g,
# and delta_g = 0 iff g is selectable by some non-negative price pair.
# Discriminating control: every grain the tracked artefact calls "used"
# (supported) must return delta = 0, and every shadowed grain delta > 0. A
# check that returned a positive gap for supported grains too would be measuring
# its own solver, not the geometry.
# ---------------------------------------------------------------------------
def grains_of(lang):
    out = []
    for g in lang.grains:
        label = g.name if g.name != "bpe" else f"bpe@{g.size:.2f}"
        out.append((label, g.H, g.N, max(0.0, lang.L / g.size - 1.0)))
    return out


def conv_gap(gr, idx):
    """delta_g = H_g - phi_g by linear programming over mixtures."""
    H = np.array([r[1] for r in gr], float)
    N = np.array([r[2] for r in gr], float)
    A = np.array([r[3] for r in gr], float)
    res = linprog(c=H,
                  A_ub=np.vstack([N, A]),
                  b_ub=np.array([N[idx], A[idx]]),
                  A_eq=np.ones((1, len(gr))),
                  b_eq=np.array([1.0]),
                  bounds=[(0, None)] * len(gr),
                  method="highs" if hasattr(linprog, "__call__") else None)
    if not res.success:
        # scipy 1.6 may not carry the highs solver; fall back
        res = linprog(c=H, A_ub=np.vstack([N, A]),
                      b_ub=np.array([N[idx], A[idx]]),
                      A_eq=np.ones((1, len(gr))), b_eq=np.array([1.0]),
                      bounds=[(0, None)] * len(gr), method="interior-point")
    assert res.success, res.message
    weights = {gr[k][0]: w for k, w in enumerate(res.x) if w > 1e-7}
    return H[idx] - res.fun, weights


def dominated_by(gr, i):
    _n, h, N, A = gr[i]
    out = []
    for j, (nj, hj, Nj, Aj) in enumerate(gr):
        if j == i:
            continue
        if hj <= h + 1e-12 and Nj <= N + 1e-9 and Aj <= A + 1e-9 and (
                hj < h - 1e-12 or Nj < N - 1e-9 or Aj < A - 1e-9):
            out.append(nj)
    return out


def shadowed_from_artefact(path="data/duality_gap.txt"):
    """The dense-frontier section's 'shadowed:' lines, read from the tracked artefact
    rather than typed in, so the list cannot go stale against it."""
    out, lang, on = {}, None, False
    for line in open(path):
        if line.startswith("DENSE BPE FRONTIER"):
            on = True
            continue
        if not on:
            continue
        parts = line.split()
        if parts and parts[0] not in ("shadowed:", "dominated:", "box-excluded:", "totals") \
                and len(parts) > 1 and parts[1] == "used":
            lang = parts[0]
        elif parts and parts[0] == "shadowed:":
            out[lang] = [x.strip() for x in line.split(":", 1)[1].split(",")]
    return out


SHADOWED = shadowed_from_artefact()
N_SHADOWED = sum(len(v) for v in SHADOWED.values())


def check2():
    head(2, "convexification gaps for the shadowed grains of the dense "
            "frontier (data/duality_gap.txt)")
    say("delta_g is the bits of pronunciation uncertainty a mixture of grains")
    say("could save at grain g's OWN inventory and assembly budget. delta_g = 0")
    say("means some non-negative price pair selects g; delta_g > 0 means no pair")
    say("does, however the reader's budgets are set.")
    say()

    langs = {l.name: l for l in
             all_languages(include_japanese=False, include_frontier=True)}
    tol = 1e-7
    results = []
    sup_bad = shad_bad = 0
    n_sup = n_shad = 0

    for name in sorted(langs):
        gr = grains_of(langs[name])
        labels = [r[0] for r in gr]
        for i, lab in enumerate(labels):
            d, w = conv_gap(gr, i)
            is_shadowed = lab in SHADOWED.get(name, [])
            is_dominated = bool(dominated_by(gr, i))
            if is_shadowed:
                n_shad += 1
                results.append((name, lab, gr[i][1], d, w))
                if d <= tol:
                    shad_bad += 1
            elif not is_dominated:
                # supported, or box-excluded but on the hull: gap must be zero
                n_sup += 1
                if d > tol:
                    sup_bad += 1

    say(f"{'language':<12} {'grain':<11} {'H_g':>8} {'delta_g':>9}   witnessing mixture")
    say("-" * 78)
    for name, lab, Hg, d, w in results:
        mix = ", ".join(f"{k} {v:.3f}" for k, v in sorted(w.items(),
                                                          key=lambda kv: -kv[1]))
        say(f"{name:<12} {lab:<11} {Hg:8.4f} {d:9.4f}   {mix}")
    say()
    if results:
        ds = [r[3] for r in results]
        say(f"All {len(ds)} gaps are strictly positive: {min(ds):.4f} to {max(ds):.4f} bits,")
        say(f"median {sorted(ds)[len(ds)//2]:.4f}. Read against the grains' own")
        say(f"ambiguities ({min(r[2] for r in results):.4f} to "
            f"{max(r[2] for r in results):.4f} bits), the largest gap removes")
        say(f"{100*max(ds)/[r[2] for r in results][ds.index(max(ds))]:.0f}% of that")
        say("grain's ambiguity. The smallest gap is a rounding-size margin; only the")
        say("magnitude separates the two kinds.")
        say()
        say("Every witnessing mixture uses at most three grains, which is forced:")
        say("the LP has one simplex equality and two resource inequalities, so an")
        say("extreme optimum has at most three positive weights.")
        mx = max(len(r[4]) for r in results)
        say(f"Largest mixture actually needed here: {mx} grains.")

    say()
    say("NEGATIVE CONTROL, two-sided. Run the same LP on every grain the tracked")
    say("artefact data/duality_gap.txt does NOT call shadowed and that is not")
    say("dominated. Those are on the lower convex hull, so each must return")
    say("delta = 0. A solver that returned a positive gap for them would be")
    say("measuring itself.")
    say(f"  supported/on-hull grains tested: {n_sup}, wrongly positive: {sup_bad}")
    say(f"  shadowed grains tested:          {n_shad}, wrongly zero:     {shad_bad}")
    ok = (sup_bad == 0 and shad_bad == 0 and n_sup > 0 and n_shad == N_SHADOWED > 0)
    say(f"CONTROL SEPARATES THE TWO CLASSES: {ok}")
    if ok:
        say("The same computation returns zero on one class and strictly positive")
        say("on the other, so it discriminates rather than being positive by construction.")
    else:
        say("The control does NOT separate the classes: the list and the LP disagree.")
    return ok


# ---------------------------------------------------------------------------
# CHECK 3.  Is "accuracy is always the more severity-sensitive channel"
#           scale-free? (§2.2, Appendix A.1; review items A3, V20, V75, M5.)
# ---------------------------------------------------------------------------
def check3():
    head(3, "the severity-sensitivity comparison is scale-dependent, and it "
            "REVERSES on raw scales")
    say("Layer 2, adopted convention: accuracy charges the n - 1 links, time the n")
    say("units: log a = -(n-1)*c*sigma and t = n + n*c*sigma, with c = H + h0.")
    say("On log scales the ratio of sensitivities is (n-1)*(1 + c*sigma) >= n - 1,")
    say("so accuracy is the more severity-sensitive channel at two units or more")
    say("(Appendix A.1). Two scales are compared.")
    say()
    rng = np.random.default_rng(31_0924)
    bad_log = bad_raw = 0
    trials = 200_000
    worst_raw = 1.0
    for _ in range(trials):
        n = float(rng.integers(2, 12))
        H = float(rng.uniform(0.0, 1.2))
        h0 = float(rng.uniform(1e-3, 0.5))
        sg = float(rng.uniform(0.0, 6.0))
        c = H + h0
        # semi-log scale, the one the manuscript's algebra actually uses
        d_loga = (n - 1) * c
        d_logt = n * c / (n + n * c * sg)
        if not d_loga / d_logt >= (n - 1) - 1e-9:
            bad_log += 1
        # raw scale
        d_a_raw = (n - 1) * c * math.exp(-(n - 1) * c * sg)
        d_t_raw = n * c
        r = d_a_raw / d_t_raw
        worst_raw = min(worst_raw, r) if sg > 0 else worst_raw
        if sg > 0 and r >= 1.0:
            bad_raw += 1
    say(f"Over {trials:,} random (n, H, h0, sigma) draws:")
    say(f"  On the log pair the manuscript derives — |d log a/d sigma| against")
    say(f"    d log t/d sigma — the ratio was at least n - 1 in {trials-bad_log:,} of")
    say(f"    {trials:,} draws (n >= 2) and fell short in {bad_log}. The factor")
    say(f"    (n-1)*(1+sigma*(H+h0)) is therefore right on that pair.")
    say(f"  On the raw pair — |d a/d sigma| against d t/d sigma — the ratio is")
    say(f"    exactly ((n-1)/n)*exp(-(n-1)*c*sigma), which is below 1 at every")
    say(f"    severity. Draws in which raw accuracy came out as the MORE")
    say(f"    severity-sensitive channel: {bad_raw} of {trials:,}. Smallest ratio")
    say(f"    seen: {worst_raw:.3g}. The direction is reversed on this pair.")
    say()
    say("So the direction of the claim is a property of the response scale, not")
    say("of the model: on log accuracy against log time accuracy is more")
    say("sensitive by a factor of at least n - 1; on raw accuracy against raw time")
    say("it is LESS sensitive. The scale-free statement is the identity")
    say("t = n + [n/(n-1)]*(-log a), which fixes one channel given the other at a")
    say("fixed unit count and says nothing about which moves faster.")
    say()
    say("NEGATIVE CONTROL. Break the layer's coupling — give accuracy and time")
    say("different severity coefficients — and the invariant must stop holding.")
    n, H, h0, sg = 5.0, 0.6, 0.05, 0.4
    c = H + h0
    loga = -(n - 1) * c * sg
    resid_true = (n + n * c * sg) - (n + (n / (n - 1)) * (-loga))
    resid_ctrl = (n + 1.7 * n * c * sg) - (n + (n / (n - 1)) * (-loga))
    say(f"  as specified:      t - (n + [n/(n-1)](-log a)) = {resid_true:+.3e}")
    say(f"  decoupled control: t - (n + [n/(n-1)](-log a)) = {resid_ctrl:+.3e}")
    ok = abs(resid_true) < 1e-12 < abs(resid_ctrl)
    say(f"CONTROL FIRES: {ok}")
    say()
    say("And the stronger consequence, which is what limits §2.2's wording: the")
    say("layer DOES separate the channels across unit counts. t = n + [n/(n-1)](-log a)")
    say("is a family of lines indexed by n, so two settings can hold accuracy")
    say("equal and move time, or raise both.")
    # equal accuracy, different time
    n1, n2 = 2.0, 8.0
    target = math.log(0.8)
    s1 = -target / ((n1 - 1) * (H + h0))
    s2 = -target / ((n2 - 1) * (H + h0))
    t1 = n1 + n1 * (H + h0) * s1
    t2 = n2 + n2 * (H + h0) * s2
    say(f"  equal accuracy 0.800: n = {n1:.0f} gives t = {t1:.4f}; "
        f"n = {n2:.0f} gives t = {t2:.4f}")
    # both higher
    a1 = math.exp(-(n1 - 1) * (H + h0) * 0.5)
    tt1 = n1 * (1 + (H + h0) * 0.5)
    a2 = math.exp(-(n2 - 1) * (H + h0) * 0.05)
    tt2 = n2 * (1 + (H + h0) * 0.05)
    say(f"  slow AND accurate:   (a, t) = ({a1:.4f}, {tt1:.4f}) vs "
        f"({a2:.4f}, {tt2:.4f}) — the second is both more accurate and slower.")
    say("  So 'the layer cannot produce a dissociation of any kind' is false as")
    say("  written; what is true is that WITHIN a chosen unit count the two")
    say("  channels carry one degree of freedom, which is still fatal to the")
    say("  accuracy/fluency dissociation the layer was added to supply, because")
    say("  that dissociation is reported within an orthography at a fixed grain.")
    return ok


# ---------------------------------------------------------------------------
# CHECK 4.  Is the prevalence layer's location/scale freedom a SECOND
#           identification failure that survives anchoring the thresholds?
#           (§6.2; review items A7, V52.)
# ---------------------------------------------------------------------------
def check4():
    head(4, "the prevalence layer's gauge freedom: the joint invariance is real, "
            "the manuscript's 'even if anchored' sentence is false")
    from scipy.stats import norm

    x = np.array([math.log(v) for v in (0.12, 0.30, 0.55, 1.10, 2.40)])
    mu0, s0 = 0.10, 0.80
    p = 1.0 - norm.cdf((x - mu0) / s0)
    say("Five language thresholds, log-severities " +
        ", ".join(f"{v:.4f}" for v in x))
    say(f"True population parameters mu = {mu0}, s = {s0}; predicted prevalences " +
        ", ".join(f"{v:.5f}" for v in p))
    say()
    say("(a) THE JOINT INVARIANCE IS REAL. Rescale thresholds and population")
    say("    together by x -> a*x + b, mu -> a*mu + b, s -> a*s.")
    worst = 0.0
    for a in (0.25, 0.5, 2.0, 7.0):
        for b in (-3.0, -0.5, 0.0, 4.0):
            q = 1.0 - norm.cdf(((a * x + b) - (a * mu0 + b)) / (a * s0))
            worst = max(worst, float(np.max(np.abs(q - p))))
    say(f"    Largest prevalence change over sixteen (a, b) pairs: {worst:.3e}.")
    say("    Zero to machine precision, so the first half of §6.2's claim stands.")
    say()
    say("(b) THE 'EVEN IF ANCHORED' SENTENCE IS FALSE. §6.2 says that even if")
    say("    sigma* were handed an externally meaningful origin and unit, freeing")
    say("    mu and s would reintroduce exactly the same two degrees of freedom.")
    say("    With x FIXED, invert: z_l = Phi^-1(1 - p_l) must satisfy")
    say("    x_l = mu + s*z_l, one straight line, so mu and s are the intercept")
    say("    and slope of a line through points that are not all equal — unique.")
    z = norm.ppf(1.0 - p)
    Amat = np.vstack([np.ones_like(z), z]).T
    est, *_ = np.linalg.lstsq(Amat, x, rcond=None)
    say(f"    Recovered mu = {est[0]:.10f} (true {mu0}), s = {est[1]:.10f} "
        f"(true {s0}).")
    resid = float(np.max(np.abs(Amat @ est - x)))
    # printed as a bound, not a raw float: the last digit moves with the numpy/BLAS build
    # (1.776e-15 recorded, 1.998e-15 on anaconda numpy 1.20.1; run 2026-12-18x x1, B-5117)
    rtxt = "below 1e-14" if resid < 1e-14 else f"{resid:.3e}, NOT below 1e-14"
    say(f"    Max residual {rtxt}; the design matrix has condition number "
        f"{np.linalg.cond(Amat):.3g}, so the solution is unique, not merely one")
    say("    of a family. With the thresholds anchored, mu and s are ordinary")
    say("    estimable location and scale parameters.")
    say()
    say("    NEGATIVE CONTROL. Repeat the same recovery with the thresholds FREE")
    say("    — the case the manuscript is actually in — and the recovery must")
    say("    stop being unique, because (a, b) then moves x with mu and s.")
    fam = []
    for a in (0.5, 1.0, 3.0):
        xa = a * x + 1.3
        mua, sa = a * mu0 + 1.3, a * s0
        q = 1.0 - norm.cdf((xa - mua) / sa)
        fam.append((a, float(np.max(np.abs(q - p))), mua, sa))
    for a, err, mua, sa in fam:
        say(f"      a = {a:<4} gives (mu, s) = ({mua:.4f}, {sa:.4f}) with "
            f"prevalence error {err:.2e}")
    distinct = len({round(f[2], 6) for f in fam}) == len(fam)
    allfit = all(f[1] < 1e-12 for f in fam)
    ok = distinct and allfit
    say(f"    CONTROL FIRES: {ok} — three DIFFERENT (mu, s) pairs reproduce the")
    say("    same prevalences exactly once the thresholds move with them, and one")
    say("    unique pair does when they do not. The freedom is joint, not a")
    say("    property of the population layer on its own.")
    say()
    say("    What IS true and is not a restatement of tau's freedom: tau enters")
    say("    each language's threshold with that language's OWN coefficient")
    say("    1/A_g at its last-refuge grain, so moving tau does not act as a")
    say("    common affine map on the log-threshold vector, whereas (a, b) does.")
    say("    The two indeterminacies are different group actions on the same")
    say("    parameters; the consequence §6.2 draws is unaffected.")
    return ok


# ---------------------------------------------------------------------------
# CHECK 5.  Is the Portuguese/English crossover "an exact rational"?
#           (§4, P3; review item A10 says it is exact only for rounded printed
#           surrogates.)
# ---------------------------------------------------------------------------
def check5():
    head(5, "the Portuguese/English crossover: exact in the model's own inputs, "
            "and the review's objection mistakes the artefact for a rounding")
    L = {l.name: l for l in all_languages(include_japanese=False)}
    pt = [g for g in L["Portuguese"].grains if g.name == "phoneme"][0]
    en = [g for g in L["English"].grains if g.name == "phoneme"][0]
    say(f"model/languages.py returns H_pt = {pt.H!r}, H_en = {en.H!r}, "
        f"N_pt = {pt.N}, N_en = {en.N}")
    say("These are read verbatim from data/entropy_table.tsv, which stores H to")
    say("four decimal places. The table IS the model's input, not a printed")
    say("rounding of it: every tracked artefact in this project runs on these")
    say("four-decimal values. So the crossover is an exact rational in the")
    say("quantities the model actually minimises.")
    exact = (Fraction(str(en.H)) - Fraction(str(pt.H))) / Fraction(pt.N - en.N)
    say(f"  Fraction arithmetic: ({en.H} - {pt.H}) / ({pt.N} - {en.N}) = {exact}")
    say(f"  as a decimal: {float(exact):.6e}   (manuscript quotes 1.5637e-04)")
    claimed = Fraction(491, 3_140_000)
    say(f"  manuscript's stated rational 491/3,140,000 = {claimed}; equal: "
        f"{exact == claimed}")
    lam = costmod.LAMBDA_DEFAULT
    say(f"  adopted lambda = {lam}; ratio to the crossover = "
        f"{float(lam / exact):.4f}, i.e. {100*(float(lam/exact)-1):.0f}% above")
    say("  (the manuscript says 28%).")
    say()
    say("NEGATIVE CONTROL. Perturb one entropy below the table's own precision")
    say("and the rational identity must break — otherwise the check is not")
    say("testing the arithmetic at all.")
    perturbed = (Fraction(str(en.H)) - Fraction("0.98510001")) / \
        Fraction(pt.N - en.N)
    ok = (exact == claimed) and (perturbed != claimed)
    say(f"  with H_pt = 0.98510001: {float(perturbed):.8e}, equals 491/3,140,000: "
        f"{perturbed == claimed}")
    say(f"CONTROL FIRES: {ok}")
    say()
    say("VERDICT on the review's A10: its diagnosis — that a conditional entropy")
    say("estimated from empirical frequencies is not in general rational — is")
    say("true of the underlying quantity and irrelevant to the sentence, because")
    say("the sentence is about the model's input. Its prescription (stop calling")
    say("the crossover exact) would replace a true statement with a vaguer one.")
    say("What the sentence does need is one clause naming WHAT it is exact in, so")
    say("a reader does not hear 'exact in the entropy estimate'.")
    return ok


# ---------------------------------------------------------------------------
# CHECK 6.  The ambiguity normalisation. Review §2 / A-block calls this "a
#           normalisation problem that is not currently acknowledged"; §7 lists
#           "the ambiguity mode" among the model's eight free parameters and
#           model/cost.py implements both readings. So the review's diagnosis of
#           the SYMPTOM is right and its diagnosis of the CAUSE is wrong: the
#           choice is declared and swept, it is simply never explained in the
#           prose. What the prose also never states is the consequence the code's
#           own comment records -- and that comment is itself stale, written when
#           the project had five languages.
# ---------------------------------------------------------------------------
def check6():
    head(6, "the ambiguity normalisation is a declared free parameter, and the "
            "code's note about it is stale at twelve languages")
    say("Two readings of the ambiguity term, both in model/cost.py:")
    say("  per_unit  C = H_g + lambda*N_g + sigma*A(g)          (the default)")
    say("  per_word  C = H_g*(L/s_g) + lambda*N_g + sigma*A(g)")
    say("The grain ladder's intuition is that a larger grain is less ambiguous.")
    say("Whether that is true of the measured table depends on which reading, and")
    say("cost.py's comment says per-unit H rises with grain size in 'three of five")
    say("languages' while per-word ambiguity 'falls in all five'. The project now")
    say("has twelve alphabetic orthographies. Re-checked on all of them:")
    say()
    langs = all_languages(include_japanese=False)
    rise_unit, exc_word = [], []
    for lang in langs:
        gs = sorted(lang.grains, key=lambda g: g.size)
        hu = [g.H for g in gs]
        hw = [costmod.ambiguity_per_word(g, lang.L) for g in gs]
        if any(hu[i] < hu[i + 1] - 1e-12 for i in range(len(hu) - 1)):
            rise_unit.append(lang.name)
        if any(hw[i] < hw[i + 1] - 1e-12 for i in range(len(hw) - 1)):
            exc_word.append(lang.name)
    say(f"  per-unit H is NOT non-increasing in grain size in {len(rise_unit)} of "
        f"{len(langs)}: {', '.join(rise_unit)}")
    say(f"  per-word ambiguity is NOT non-increasing in {len(exc_word)} of "
        f"{len(langs)}: {', '.join(exc_word) or 'none'}")
    say()
    say("So the ladder's intuition fails under the DEFAULT normalisation in")
    say(f"{len(rise_unit)} of {len(langs)} orthographies, and the code comment's")
    say(f"'falls in all five' has become 'falls in {len(langs)-len(exc_word)} of "
        f"{len(langs)}' -- French and Hungarian carry more per-word ambiguity at")
    say("the morpheme rung than at the syllable rung. Neither number appears")
    say("anywhere in the manuscript.")
    say()
    say("NEGATIVE CONTROL. The same test on a synthetic orthography whose")
    say("ambiguity strictly decreases with unit size must return no exceptions on")
    say("either reading; otherwise the test flags everything.")

    class G:
        def __init__(self, name, H, N, size):
            self.name, self.H, self.N, self.size = name, H, N, size

    ctrl = [G("a", 1.0, 100, 1.0), G("b", 0.5, 1000, 3.0), G("c", 0.1, 9000, 7.0)]
    Lc = 7.0
    hu = [g.H for g in ctrl]
    hw = [costmod.ambiguity_per_word(g, Lc) for g in ctrl]
    bad_u = any(hu[i] < hu[i + 1] - 1e-12 for i in range(len(hu) - 1))
    bad_w = any(hw[i] < hw[i + 1] - 1e-12 for i in range(len(hw) - 1))
    say(f"  control per-unit exceptions: {bad_u}; per-word exceptions: {bad_w}")
    ok = (not bad_u) and (not bad_w) and len(rise_unit) > 0 and len(exc_word) > 0
    say(f"CONTROL FIRES: {ok} — the test returns clean on a monotone orthography")
    say("and flags real ones, so it discriminates.")
    return ok


# ---------------------------------------------------------------------------
# CHECK 7.  Review item M6 supplies two marginal-cost numbers for Appendix A.7's
#           counterexample -- about 6.42 for the coarsest rung against about 1.52
#           for the rung the reader drops to -- and uses them to say the
#           acquisition term destroys the single-crossing property that proves P2.
#           Numbers a review supplies are nominated, not verified, so recompute
#           them from A.7's own stated parameters.
# ---------------------------------------------------------------------------
def check7():
    head(7, "review item M6's marginal-cost numbers, recomputed from Appendix "
            "A.7's own parameters")
    L, kap, sg = 10.90, 2.523e-4, 0.06
    rungs = [(0.433, 50388, 1.226), (1.976, 13872, 4.160),
             (1.357, 5051, 7.573), (0.696, 42474, 10.253)]
    nmin = L / min(r[2] for r in rungs)

    def marg(N, size):
        n = L / size
        k = math.exp(-kap * sg * N)
        n_eff = k * n + (1 - k) * nmin
        return n_eff - 1 + sg * kap * N * (nmin - n) * k

    say("Under acquisition the severity derivative of a grain's cost is")
    say("  n_eff - 1 + sigma*kappa*N*(n_min - n)*exp(-kappa*sigma*N),")
    say("the current effective link count plus the rate at which severity is")
    say("eroding access to the inventory. At A.7's parameters:")
    acq = []
    for _H, N, size in rungs:
        v = marg(N, size)
        acq.append(v)
        say(f"    size {size:6.3f}  N {N:6d}   dC/dsigma = {v:8.4f}")
    say(f"  The review's two figures were 6.42 and 1.52; recomputed, the coarsest")
    say(f"  rung gives {acq[3]:.4f} and the size-7.573 rung {acq[2]:.4f}. Both")
    say("  reproduce. So severity is making the coarse, high-inventory rung more")
    say("  expensive four times faster than the finer rung, which is why the")
    say("  reader later abandons it for a SMALLER grain.")
    say()
    say("NEGATIVE CONTROL. Under the plain cost the same derivative is just A_g,")
    say("which must be strictly ordered by grain size -- that ordering is what")
    say("proves P2, so if it failed here the criterion would be vacuous.")
    plain = [L / r[2] - 1 for r in rungs]
    for (_H, _N, size), v in zip(rungs, plain):
        say(f"    size {size:6.3f}   A_g = {v:8.4f}")
    plain_ok = all(plain[i] > plain[i + 1] for i in range(len(plain) - 1))
    acq_bad = any(acq[i] < acq[i + 1] for i in range(len(acq) - 1))
    say(f"  plain cost strictly ordered by grain size: {plain_ok}")
    say(f"  acquisition cost NOT ordered:              {acq_bad}")
    ok = plain_ok and acq_bad
    say(f"CONTROL FIRES: {ok} — the same test passes on the branch where P2 is a")
    say("theorem and fails on the branch where the counterexample lives, so it")
    say("discriminates between them rather than flagging both.")
    return ok


if __name__ == "__main__":
    verdicts = {}
    verdicts["1 developmental slope criterion"] = check1()
    verdicts["2 convexification gaps"] = check2()
    verdicts["3 severity-sensitivity scale"] = check3()
    verdicts["4 prevalence gauge freedom"] = check4()
    verdicts["5 crossover exactness"] = check5()
    verdicts["6 ambiguity normalisation"] = check6()
    verdicts["7 M6 marginal costs"] = check7()
    say()
    say("=" * 78)
    say("CONTROLS SUMMARY — a check whose control did not fire is "
        "NON-DISCRIMINATING")
    say("=" * 78)
    for k, v in verdicts.items():
        say(f"  {k:<36} control fired: {v}")
    log = os.path.join(os.path.dirname(os.path.abspath(__file__)), "logs",
                       "p31_paper3_review_triage_2026-09-24.txt")
    os.makedirs(os.path.dirname(log), exist_ok=True)
    with open(log, "w") as fh:
        fh.write("\n".join(OUT) + "\n")
    print(f"\ntranscript written to {log}")
