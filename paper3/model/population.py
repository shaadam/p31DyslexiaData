"""
The population layer: turning the model into something this literature can test.

WHY THIS EXISTS. Layers 1 and 2 describe ONE reader. Every empirical paper the
project has engaged with reports something else:

  * regression weights -- "phonological awareness predicts accuracy, rapid
    naming predicts fluency" (Lyytinen et al. 2015; the Hebrew pointed/unpointed
    comparisons);
  * prevalence under a stated cutoff -- Lindgren et al. 1985, Barbiero et al.
    2012, Jimenez et al. 2009.

Neither is a point prediction about a single reader. Both are properties of a
POPULATION of readers pushed through the model. Without this layer the model
cannot be compared to the literature at all, which is why the prevalence work in
the project notes kept sliding off the evidence: it was comparing the wrong kind of
object.

    reader parameters  ->  layer 2 outcomes  ->  population statistics
    (sigma_p, sigma_r)     (accuracy, time)      (beta weights, prevalence)

Deliberately stdlib-only, like the rest of model/.


THE CRITERION THEOREM (short, and it settles the project notes formally).

Let readers be scored on any reading measure M, and let a country identify
dyslexia as "the bottom q% of OUR OWN population on M". Then the identified
fraction is q. In every country. For every orthography. By construction.

    prevalence = P(M < F_M^{-1}(q)) = q

The orthography cancels, because a within-population percentile criterion is
invariant to any monotone transformation of the measure -- and that is exactly
what changing orthography does to M in this model. So:

  * a relative (percentile) criterion CANNOT produce a cross-national prevalence
    difference, no matter what the orthographies are;
  * a difference can only appear if the criterion is absolute (a fixed score, or
    a norm imported from another population) or is not a function of M alone
    (an IQ-discrepancy rule is the standard case).

This is not a modelling choice. It is arithmetic, and it explains the single
most striking number the sourcing turned up: Lindgren et al. (1985) found
Italy 16% and the US 16% for "poor readers (Reading SS < 85)" -- identical --
while their three IQ-discrepancy definitions gave ratios of 1.41x, 2.03x and
1.25x. A reading-only cutoff gave no difference; layering a criterion that is
not a function of reading alone created one.

So the cross-linguistic prevalence comparison was not merely under-powered or
badly measured. For the reading-only criteria it was formally incapable of
showing anything, and for the discrepancy criteria it was measuring the
discrepancy rule. That is a stronger statement than the project notes originally made
and it is the reason the test is retired rather than repaired.
"""
import math
import random

from .cost import (AMBIGUITY_DEFAULT, H0_DEFAULT, KAPPA_DEFAULT,
                   LAMBDA_DEFAULT, TAU_DEFAULT, best_affordable_grain,
                   best_affordable_grain_reach, best_grain, decode_time,
                   decode_time_reach, word_accuracy, word_accuracy_reach)


# --- readers ----------------------------------------------------------------

def sample_readers(n=4000, mu_p=-1.0, s_p=0.6, mu_r=-1.0, s_r=0.6, rho=0.5,
                   seed=31):
    """
    A population of readers as (sigma_p, sigma_r) pairs, correlated lognormals.

    rho is the correlation of the underlying normals and matters: phonological
    awareness and rapid naming are correlated in real samples, so setting rho=0
    would make the two predictors artificially separable and flatter any claim
    that the model can tell them apart. The default is deliberately substantial.

    Both marginals are lognormal for the reason sigma always was: severity is
    positive and right-skewed.
    """
    rng = random.Random(seed)
    out = []
    for _ in range(n):
        z1 = rng.gauss(0.0, 1.0)
        z2 = rng.gauss(0.0, 1.0)
        zr = rho * z1 + math.sqrt(max(0.0, 1.0 - rho * rho)) * z2
        out.append((math.exp(mu_p + s_p * z1), math.exp(mu_r + s_r * zr)))
    return out


# --- outcomes ---------------------------------------------------------------

def reader_outcomes(lang, readers, tau=TAU_DEFAULT, lam=LAMBDA_DEFAULT,
                    h0=H0_DEFAULT, mode=AMBIGUITY_DEFAULT, two_parameter=True,
                    reach=False, kappa=KAPPA_DEFAULT, known=None):
    """
    Push a population through layers 1 and 2.

    Returns [(sigma_p, sigma_r, accuracy, time)]. Grain choice uses
    best_affordable_grain, so a reader who cannot afford any grain is a reading
    failure (accuracy 0, time large) rather than being handed the whole-word
    route -- see the note in cost.best_affordable_grain.

    two_parameter=False collapses sigma_r onto sigma_p, i.e. the original
    single-sigma model, so the two can be compared on the same population.
    """
    rows = []
    for s_p, s_r in readers:
        if not two_parameter:
            s_r = s_p
        if reach:
            g, _c = best_affordable_grain_reach(lang, s_p, tau, lam, mode, kappa)
        else:
            g, _c = best_affordable_grain(lang, s_p, tau, lam, mode)
        if g is None:                       # no affordable grain: reading fails
            rows.append((s_p, s_r, 0.0, float("inf")))
            continue
        if reach:
            kn = None if known is None else known.get(g.name)
            acc = word_accuracy_reach(lang, g, s_p, h0, kappa, s_r, kn)
            t = decode_time_reach(lang, g, s_p, h0, kappa, s_r, kn)
        else:
            acc = word_accuracy(g, s_p, lang.L, h0, s_r)
            t = decode_time(g, s_p, lang.L, h0, s_r)
        rows.append((s_p, s_r, acc, t))
    return rows


# --- population statistics --------------------------------------------------

def _pearson(xs, ys):
    pairs = [(x, y) for x, y in zip(xs, ys)
             if math.isfinite(x) and math.isfinite(y)]
    n = len(pairs)
    if n < 3:
        return float("nan")
    mx = sum(p[0] for p in pairs) / n
    my = sum(p[1] for p in pairs) / n
    sxy = sum((p[0] - mx) * (p[1] - my) for p in pairs)
    sxx = sum((p[0] - mx) ** 2 for p in pairs)
    syy = sum((p[1] - my) ** 2 for p in pairs)
    if sxx <= 0 or syy <= 0:
        return float("nan")
    return sxy / math.sqrt(sxx * syy)


def predictor_weights(lang, readers=None, **kw):
    """
    The object this literature actually reports: how strongly each reader-side
    parameter correlates with each outcome measure, in this orthography.

    Returns {"acc_p":, "acc_r":, "time_p":, "time_r":} as correlations.
      acc_p   sigma_p (PA-like) vs accuracy
      time_r  sigma_r (RAN-like) vs decode time
    Signs are reported as-is: a stronger deficit lowers accuracy and raises time,
    so acc_* are negative and time_* positive when the model is behaving.

    Compare |acc_p| against |acc_r|, and |time_p| against |time_r|, to get the
    statement the papers make.
    """
    readers = readers or sample_readers()
    rows = reader_outcomes(lang, readers, **kw)
    sp = [r[0] for r in rows]
    sr = [r[1] for r in rows]
    acc = [r[2] for r in rows]
    tim = [r[3] for r in rows]
    return {"acc_p": _pearson(sp, acc), "acc_r": _pearson(sr, acc),
            "time_p": _pearson(sp, tim), "time_r": _pearson(sr, tim)}


def dominant_predictor(weights):
    """('PA'|'RAN', 'PA'|'RAN') -- which parameter dominates accuracy, and time."""
    a = "PA" if abs(weights["acc_p"]) >= abs(weights["acc_r"]) else "RAN"
    t = "PA" if abs(weights["time_p"]) >= abs(weights["time_r"]) else "RAN"
    return a, t


# --- prevalence under an explicit criterion ---------------------------------

def prevalence_percentile(values, q=0.05, lower_is_worse=True):
    """
    Identified fraction under a within-population percentile criterion.

    Returns q, always. The function exists to make the criterion theorem in the
    module docstring executable rather than merely asserted -- a test calls it
    across orthographies and checks nothing moves.
    """
    vals = [v for v in values if math.isfinite(v)]
    if not vals:
        return 0.0
    vals.sort(reverse=not lower_is_worse)
    k = int(round(q * len(vals)))
    return k / len(vals)


def prevalence_absolute(values, cutoff, lower_is_worse=True):
    """
    Identified fraction under an ABSOLUTE cutoff on the measure.

    This is the only reading-only criterion that can differ across
    orthographies, and it requires a cutoff that means the same thing in both --
    which in practice means a norm imported from one population and applied to
    another. Worth being explicit that this is what a cross-national prevalence
    difference on a reading-only criterion actually assumes.
    """
    vals = [v for v in values if math.isfinite(v)]
    if not vals:
        return 0.0
    hit = sum(1 for v in vals if (v < cutoff if lower_is_worse else v > cutoff))
    return hit / len(vals)
