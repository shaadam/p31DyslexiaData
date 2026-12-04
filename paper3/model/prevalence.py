"""
The cross-linguistic prevalence test.

The idea (the project notes section 7 called it "the strongest available test"):
if dyslexia is one continuous trait read through different orthographies, then
ONE population distribution of sigma, combined with five different (H_g, N_g)
pairs, should reproduce five different observed prevalence rates. The reader
distribution is shared; only the orthography changes.

    prevalence(language) = P(sigma > sigma*(language))

where sigma* is the threshold crossing from cost.sigma_critical. sigma is taken
lognormal -- severity is positive and right-skewed -- with parameters (mu, s)
shared across all languages and fitted here.

READ THIS BEFORE QUOTING THE RESULT. The test is weaker than section 7 claims,
in three specific ways, and the driver reports all three:

  1. The ORDERING is free. prevalence = 1 - F(sigma*) with F monotone, so the
     predicted ordering of prevalence is the reverse ordering of sigma* for ANY
     distribution whatsoever. "The model gets English above Italian" is not
     evidence; it is arithmetic. Only the SPREAD -- how far apart the rates are
     -- can discriminate.

  2. The degrees of freedom are thin. Five observed rates against mu, s, lambda,
     tau, plus the per_unit/per_word choice. Fitting mu and s at fixed
     (lambda, tau, mode) leaves three residual degrees of freedom; letting the
     others move leaves essentially none. A good fit here is not a strong
     result, and is reported with its df attached.

  3. The observed rates may not measure what we need. National prevalence is
     read off a cutoff on a national norm, and both the cutoff and the
     instrument differ by country -- an accuracy-based criterion in English and
     a speed-based one in German or Finnish will not count the same children.
     Some of the cross-national spread this test tries to explain is diagnostic
     practice, not orthography. There is no version of this analysis that fixes
     that; it can only be stated.

So what IS the test? Whether a single (mu, s) can put all five predictions in
the right neighbourhood at the same time, and how much of the (lambda, tau)
plane allows it. If a large region works, the model is unfalsified but barely
constrained. If none does, that is real trouble for the model. The driver
reports the size of the admissible region rather than a single fit.
"""
import math

from .cost import (AMBIGUITY_DEFAULT, LAMBDA_DEFAULT, TAU_DEFAULT,
                   sigma_critical)


# --- published rates --------------------------------------------------------
#
# HAND-ENTERED, and the only hand-entered numbers in this module. Same status as
# the Japanese grains: literature values, not computed here, and flagged so
# nothing downstream mistakes them for measurements of ours.
#
# They are also approximate. Published prevalence for the same language varies
# by several points across studies depending on the cutoff, so each entry
# carries the range as well as the point estimate, and the fit is reported
# against the range -- a prediction landing inside the published spread is the
# most that can be claimed.
#
# `sourced` has three levels, because two turned out not to be enough:
#   "paper"   the PDF was read in-session and the number taken off the page
#   "search"  taken from a literature search summary; the paper itself unread
#   "recall"  entered from memory. May not leave the repo under any circumstances.
# Downgrading is always allowed; upgrading requires actually reading the thing.
#
# `criterion` is the one field that turned out to matter more than the rates.
# See CRITERION MISMATCH below.
PUBLISHED_PREVALENCE = {
    # CORRECTION. This entry previously read 8.5% and attributed it to Lindgren
    # et al. (1985) as "the US figure". 8.5% is Lindgren's ITALIAN figure. The
    # number had been transposed across the very comparison the project is
    # built on. See LINDGREN_1985 below for the actual table; under the matched
    # Dyslexia-2 definition the US rate is 7.3% against Italy's 3.6%.
    # RANGE CORRECTED 2026-08-07, on reading the paper rather than the table.
    # Both entries below carried hi = 0.16, taking the "Poor Readers" row as the
    # loosest criterion. It is not a criterion. Lindgren et al. p1410: "Since the
    # study began by examining only those children reading at least 1 SD below
    # the population mean (i.e., the sixteenth percentile), 16% of the children
    # were considered 'poor readers' in each country." The 16% is the SAMPLING
    # FRAME -- it is 16% by construction, identical in both countries by design,
    # and it cannot vary. Quoting it as the top of a prevalence range treats a
    # design constant as a measurement, and it inflated both ranges so far that
    # almost any prediction landed "inside the published spread".
    #
    # The real spread of published criteria is the three Dyslexia definitions:
    # US 12 / 7.3 / 4.5, Italy 8.5 / 3.6 / 3.6 (Table 1 p1411, all four rows
    # verified against the page today). Ranges now run over those.
    "English": {
        "rate": 0.073, "lo": 0.045, "hi": 0.12,
        "criterion": "comprehension + IQ discrepancy", "sourced": "paper",
        "source": "Lindgren, De Renzi & Richman (1985), 'Cross-National "
                  "Comparisons of Developmental Dyslexia in Italy and the "
                  "United States', Child Development 56(6):1404-1417, Table 1 "
                  "p1411. US grade-5 sample, Cedar Rapids IA, N=1278. 7.3% is "
                  "the Dyslexia-2 definition; the same table gives 12% "
                  "(Dyslexia-1) and 4.5% (Dyslexia-3), which set the range. "
                  "The table's fourth row, 16% 'poor readers', is the SAMPLING "
                  "FRAME and not a criterion -- see the note above.",
    },
    "Italian": {
        "rate": 0.036, "lo": 0.031, "hi": 0.085,
        "criterion": "comprehension + IQ discrepancy", "sourced": "paper",
        "source": "Lindgren et al. (1985) Table 1 p1411, Modena grade-5 sample, "
                  "N=448: 3.6% under Dyslexia-2, the definition matched to the "
                  "English entry above. Barbiero et al. (2012), PLoS ONE "
                  "7(10):e48082, independently give 3.1-3.2% (95% CI 2.2-4.3) "
                  "for N=1357 grade-4 children in Friuli Venezia Giulia using "
                  "speed AND accuracy cutoffs on the DDE-2 battery -- a "
                  "different criterion reaching a similar number.",
    },
    "Spanish": {
        "rate": 0.032, "lo": 0.032, "hi": 0.086,
        "criterion": "accuracy or speed percentile", "sourced": "paper",
        "source": "Jimenez, Guzman, Rodriguez & Artiles (2009), 'Prevalencia de "
                  "las dificultades especificas de aprendizaje: la dislexia en "
                  "espanol', Anales de Psicologia 25(1):78-85. N=1050, Canary "
                  "Islands. 3.2% dyslexic under the psychometric criterion "
                  "(pseudoword accuracy <25th centile OR word/pseudoword "
                  "reading time >=75th centile, with IQ>=75 exclusion). Teacher "
                  "identification alone gives 27.9%, falling to 8.6% once the "
                  "psychometric criterion is added.",
    },
    "Japanese": {
        "rate": 0.0098, "lo": 0.0, "hi": 0.0098,
        "criterion": "teacher questionnaire report", "sourced": "paper",
        "source": "Makita, K. (1968), 'The rarity of reading disability in "
                  "Japanese children', American Journal of Orthopsychiatry "
                  "38(4):599-614, Table 1 p601. N=9,195 primary-school "
                  "children, metropolitan Tokyo, sampled randomly across urban "
                  "and rural areas; 247 of 323 teachers (73%) replied. 89 "
                  "children reported with reading difficulty = 0.98%. Falls by "
                  "grade: 1.2%, 1.1%, 0.8%, 0.4% (grade 4+). Makita states the "
                  "real rate was 'somewhat less than the figure of 0.98%' "
                  "because some of the 89 were judged generally retarded, so "
                  "the range is entered as an UPPER BOUND with zero at the "
                  "bottom -- the point estimate is the ceiling, not the middle.",
    },
    # ADDED 2026-08-07, and it converts an unscored failure into a scored one.
    # Until today run_prevalence.py said, in the block for a language with
    # sigma* = None, that the model predicts Japanese prevalence EXACTLY ZERO
    # and that this is P7's sharpest consequence and false -- but that the
    # language was "absent from the comparison rather than failing it" for want
    # of a published rate. It now fails it.
    #
    # READ THE CRITERION BEFORE READING THE NUMBER. This is a teacher
    # questionnaire, not a psychometric assessment, and P4's whole point is that
    # the criterion decides the rate. The Spanish entry above is the calibration
    # that should scare anyone quoting this one: in Jimenez et al. (2009),
    # teacher identification ALONE gave 27.9%, falling to 8.6% once a
    # psychometric criterion was added. Makita's teacher-report method yields
    # 0.98%. Two teacher-report criteria an order of magnitude and a half apart.
    # So 0.98% is not comparable to the four alphabetic rates above on anything
    # like equal terms, and the driver says so.
    #
    # WHAT IT IS STILL GOOD FOR, and it is the only thing it is quoted for: the
    # model's prediction is EXACTLY ZERO, for every reader distribution and
    # every (mu, s). Any positive published rate refutes that, and the
    # criterion cannot rescue a prediction of zero -- no cutoff makes 89
    # children into none. The falsification survives everything wrong with the
    # instrument, which is why this entry is worth having and the seven
    # alphabetic ones withdrawn on the same day were not.
    #
    # GERMAN WAS HERE AND WAS DROPPED, 2026-08-07, on the author's decision.
    #
    # The entry read 5% (range 4-8%), criterion "unknown", sourced "recall" --
    # a number carried from memory with "Landerl & Moll and successors" as its
    # attribution. Reading Landerl et al. (2013) on 2026-08-06 closed that
    # candidate: the paper's only prevalence figure is "assuming a dyslexia
    # prevalence of 5%", a modelling assumption used to convert odds ratios,
    # not a measurement. No replacement source turned up.
    #
    # Rule 6 forbids a number entered from memory leaving the repo, and this one
    # was being SCORED -- it entered the fit, the residual count and the error.
    # Dropping it costs the test its only mid-range point and takes it from five
    # observed rates to four. That is the honest cost and it is not hidden: with
    # four points and two fitted parameters, residual_df is 2.
    #
    # Independent reason to spend less on this instrument, not more: Caravolas
    # (2022, p344), reporting the Snowling & Melby-Lervag (2016) meta-analysis
    # of familial-risk longitudinal studies, states that prevalence rates "were
    # not affected by orthography and were comparable for English and all other
    # language/orthography groups". If that holds, cross-national rates cannot
    # discriminate orthographies at all, which is what P4 already concluded from
    # the criterion dependence. Two routes, same verdict.
    # The one entry that has been checked, and checking it moved it a long way.
    #
    # The previous entry here read 5.5% (range 4-10%) sourced to "Finnish
    # longitudinal work, Lyytinen et al." That number is not in Lyytinen et al.
    # (2015) and nothing in that paper supports it. What the paper actually
    # contains:
    #   * "Prevalence rates vary according to diagnostic criteria, although a
    #     generally accepted figure is less than 10%" (p330) -- and that
    #     sentence is explicitly about UK/USA research, not Finland.
    #   * 9% of the JLD NON-RISK children met criteria for dyslexia by the end
    #     of second grade, against 33% of the family-risk group (p332).
    # So 9% is the only Finnish number available, and it is not a population
    # prevalence: it is the control arm of a family-risk study, screened to
    # EXCLUDE familial risk, which if anything biases it downward. The range
    # below is wide because a control-group rate is weak evidence about a
    # population, not because studies disagree.
    #
    # Correcting this made the model's Finnish problem worse, not better: the
    # rate moved up, away from the model's prediction that Finnish should be
    # the safest orthography.
    "Finnish": {
        "rate": 0.09, "lo": 0.06, "hi": 0.17,
        "criterion": "fluency", "sourced": "paper",
        "source": "Lyytinen, Erskine, Hamalainen, Torppa & Ronimus (2015), "
                  "'Dyslexia -- Early Identification and Prevention: Highlights "
                  "from the Jyvaskyla Longitudinal Study of Dyslexia', Curr Dev "
                  "Disord Rep 2(4):330-338, doi:10.1007/s40474-015-0067-1. "
                  "9% of non-risk JLD children met dyslexia criteria by end of "
                  "grade 2 (p332). NOT a population sample -- see comment. A "
                  "literature search (paper unread) puts the matched JLD figure "
                  "at 9.8% for controls / 35.8% at-risk under a combined "
                  "accuracy-or-fluency 10th-centile rule, and fluency-based "
                  "Finnish rates at ~6-17% depending on cutoff severity; the "
                  "range above reflects that, the point estimate stays at the "
                  "figure actually read off a page.",
    },
}

ESTIMATED = True   # every rate above is read off the literature, not computed


# LINDGREN 1985 TABLE 1 -- the single most damaging thing in this module.
#
# Lindgren, De Renzi & Richman (1985), Child Development 56(6):1404-1417,
# Table 1 p1411. Grade-5 children, Modena (N=448) and Cedar Rapids (N=1278),
# same instruments, same design, same year. It is the only within-study
# cross-national comparison we have, which makes it the cleanest number
# available -- and it does not report *a* prevalence. It reports four, and they
# disagree about how different the two countries are:
#
#   definition                                          Italy    US    US/Italy
#   Poor readers (Reading SS < 85)                        16%    16%      1.00
#   Dyslexia 1 (SS<85 and VIQ or PIQ >= 90)              8.5%    12%      1.41
#   Dyslexia 2 (SS<85, FSIQ>=85, reading 15pts below)    3.6%   7.3%      2.03
#   Dyslexia 3 (SS<85, FSIQ>=85, 2 SE below predicted)   3.6%   4.5%      1.25
#
# Read the first row again. Under the simplest definition -- how many children
# read badly -- Italy and the United States are IDENTICAL. The cross-national
# difference this project exists to explain appears only once an IQ-discrepancy
# criterion is layered on top, and its size depends on which one.
#
# What that does to the model: the cost function predicts a fixed ratio between
# two orthographies' prevalence rates, given (lambda, tau, mu, s). The observed
# ratio it is being asked to reproduce is not a number. It is anything between
# 1.00 and 2.03 depending on a definitional choice made by the epidemiologist,
# in one study, on one set of children. A free parameter on the DATA side.
#
# This is the same discipline the project notes imposes on lambda and tau,
# applied where it had not been applied: a conclusion that holds only under one
# definition of the outcome is not a conclusion either. The driver therefore
# sweeps the definition, and the honest summary is that the target is not
# identified well enough to score the model against.
#
# Note also the criterion: Lindgren's reading measure is COMPREHENSION (an IEA
# multiple-choice passage test) plus an IQ discrepancy. That is a third
# construct, alongside Finnish fluency and Spanish accuracy-or-speed. Four
# sourced studies, four different definitions of the outcome variable.
LINDGREN_1985 = {
    "citation": "Lindgren, De Renzi & Richman (1985), Child Development "
                "56(6):1404-1417, Table 1 p1411",
    "criterion": "reading comprehension (IEA) + IQ discrepancy",
    "definitions": [
        ("poor readers (Reading SS<85)",
         {"Italian": 0.16, "English": 0.16}),
        ("dyslexia 1 (SS<85, VIQ or PIQ>=90)",
         {"Italian": 0.085, "English": 0.12}),
        ("dyslexia 2 (SS<85, FSIQ>=85, 15pt discrepancy)",
         {"Italian": 0.036, "English": 0.073}),
        ("dyslexia 3 (SS<85, FSIQ>=85, 2SE below predicted)",
         {"Italian": 0.036, "English": 0.045}),
    ],
}


def lindgren_ratios():
    """
    Observed English/Italian prevalence ratio under each of Lindgren's four
    definitions, next to nothing else. Returns [(label, ratio, rates)].

    The spread of this list is the point: it is the uncertainty on the target,
    and it is larger than most of the effects the model is trying to explain.
    """
    out = []
    for label, rates in LINDGREN_1985["definitions"]:
        out.append((label, rates["English"] / rates["Italian"], rates))
    return out


def predicted_ratio(sigma_stars, mu, s, a="English", b="Italian"):
    """The model's predicted prevalence ratio between two languages."""
    pred = prevalence_from_sigmas(sigma_stars, mu, s)
    if not pred.get(b):
        return None
    return pred[a] / pred[b]


# CRITERION MISMATCH -- the reason this test may not be answerable at all.
#
# Lyytinen et al. (2015, p330) state it directly: "Due to the lower burden in
# learning to decode accurately, dyslexia in transparent orthographies is
# typically characterized by difficulties in fluency of decoding, rather than
# simple accuracy", and in a transparent orthography "reading accuracy soon
# hits ceiling" (p332).
#
# So Finnish identification is fluency-based BY CONSTRUCTION -- an accuracy
# criterion would identify almost nobody, because accuracy is at ceiling. The
# English rates are accuracy-based. These are not the same measurement, and no
# amount of care with the model repairs that: comparing them is comparing the
# rate of one construct against the rate of another.
#
# This cuts against the model's defence as much as against the model. Section
# 5.3 of the project notes offered "Finnish diagnosis is fluency-based" as the
# reading that would rescue the theory. It is now sourced -- and what it
# actually buys is not a rescue but a demolition of the test: if the criteria
# differ, the cross-linguistic prevalence comparison cannot discriminate
# between "the orthography protects readers" and "the country measures
# something else", in EITHER direction.
#
# The prediction that would settle it is unchanged and still untested: Finnish
# prevalence measured on an ACCURACY criterion should fall to Spanish/Italian
# levels. Nothing in the sourced paper reports that.
CRITERION_NOTE = (
    "Finnish rates are fluency-based (Lyytinen et al. 2015); English rates are "
    "accuracy-based. The remaining three criteria are unverified."
)


def criterion_mismatch(observed=None):
    """
    Group the languages by the criterion their prevalence rate was measured on.

    Returned so the driver can say plainly that the comparison spans more than
    one construct, rather than quietly averaging over it.
    """
    observed = observed or PUBLISHED_PREVALENCE
    groups = {}
    for name, e in observed.items():
        groups.setdefault(e.get("criterion", "unknown"), []).append(name)
    return groups


def unsourced(observed=None):
    """Languages whose rate has not been read off the paper itself."""
    observed = observed or PUBLISHED_PREVALENCE
    return [n for n, e in observed.items() if e.get("sourced") != "paper"]


# THE ACCURACY-CRITERION EVIDENCE -- and it lands on layer 2, not on layer 1.
#
# the project notes named one prediction that would settle the Finnish
# question: Finnish prevalence measured on an ACCURACY criterion should fall
# sharply. From a literature search (summaries only, papers unread, so this is
# sourced="search" and must be treated as a lead rather than a result):
#
#   * The JLD abandoned accuracy measures ENTIRELY by grade 8, because Finnish
#     readers -- including dyslexic ones -- hit ceiling on accuracy. From grade
#     8 identification is purely fluency-based, on word-list, text and
#     pseudoword reading speed.
#   * An accuracy-only criterion in later grades identifies close to nobody.
#   * Finland/Norway screening (2021): a fluency-linked (RAN) model correctly
#     classified 46.2% of Finnish poor readers against 27.9% of Norwegian.
#
# The prediction is confirmed, and in the strong direction -- accuracy-based
# identification in Finnish does not merely fall to Spanish/Italian levels, it
# collapses toward zero.
#
# Be careful about what this is evidence FOR. It is not evidence that the
# prevalence test works; the test is still comparing incommensurable outcome
# variables. It is evidence for LAYER 2, which says that when H is near zero
# accuracy becomes nearly immune to sigma while decode time does not. A ceiling
# effect on accuracy in the most transparent alphabetic orthography, with speed
# deficits persisting for years, is that claim observed in the wild -- and it
# was derived rather than fitted, from the additive (H + h0) split.
#
# So the strongest empirical support this project has found for its model does
# not come from the prevalence test at all. It comes from the fact that the
# prevalence test could not be run.
ACCURACY_CRITERION_EVIDENCE = {
    "sourced": "search",
    "claim": "Finnish accuracy-based identification collapses; fluency-based "
             "does not. JLD drops accuracy measures entirely from grade 8.",
    "supports": "layer 2 (accuracy/fluency dissociation), not the prevalence test",
    "note": "Summaries only -- papers not read. Treat as a lead. The JLD grade-2 "
            "vs grade-8 methods sections are what would confirm it.",
}


# --- the shared sigma distribution ------------------------------------------

def _phi(z):
    """Standard normal CDF, stdlib only."""
    return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))


def tail_probability(sigma_star, mu, s):
    """
    P(sigma > sigma_star) for sigma ~ LogNormal(mu, s).

    sigma_star None means the language never crosses tau in the searched range
    -- nobody fails, prevalence 0. sigma_star <= 0 means it is over threshold at
    sigma = 0 -- everybody fails, prevalence 1.
    """
    if sigma_star is None:
        return 0.0
    if sigma_star <= 0.0:
        return 1.0
    return 1.0 - _phi((math.log(sigma_star) - mu) / s)


def critical_sigmas(langs, tau=TAU_DEFAULT, lam=LAMBDA_DEFAULT,
                    mode=AMBIGUITY_DEFAULT):
    """
    {language name: sigma*}. Depends only on the orthography and on
    (tau, lambda, mode) -- NOT on the reader distribution, which is the whole
    architecture of the model. Compute it once and reuse it across a fit.
    """
    return {lg.name: sigma_critical(lg, tau, lam, mode=mode) for lg in langs}


def prevalence_from_sigmas(sigma_stars, mu, s):
    """{name: prevalence} given precomputed sigma* per language."""
    return {name: tail_probability(sc, mu, s) for name, sc in sigma_stars.items()}


def predicted_prevalence(langs, mu, s, tau=TAU_DEFAULT, lam=LAMBDA_DEFAULT,
                         mode=AMBIGUITY_DEFAULT):
    """{language name: predicted prevalence} under one shared (mu, s)."""
    return prevalence_from_sigmas(critical_sigmas(langs, tau, lam, mode), mu, s)


# --- fitting ----------------------------------------------------------------

FLOOR = 1e-6    # keeps log-error finite when a prediction collapses to zero


def log_error(pred, observed=None):
    """
    RMS error in log prevalence.

    Log space, not absolute: these rates span 3.5%-8.5%, and an absolute
    criterion would let a fit buy English accuracy by abandoning Italian. The
    claim under test is about ratios between languages, so the residual should
    be too.
    """
    observed = observed or PUBLISHED_PREVALENCE
    terms = []
    for name, entry in observed.items():
        if name not in pred:
            continue
        p = max(pred[name], FLOOR)
        terms.append((math.log(p) - math.log(entry["rate"])) ** 2)
    if not terms:
        return float("inf")
    return math.sqrt(sum(terms) / len(terms))


def in_published_range(pred, observed=None):
    """How many predictions land inside the published range for their language."""
    observed = observed or PUBLISHED_PREVALENCE
    hits = 0
    total = 0
    for name, entry in observed.items():
        if name not in pred:
            continue
        total += 1
        if entry["lo"] <= pred[name] <= entry["hi"]:
            hits += 1
    return hits, total


# Search box for (mu, s). Deliberately generous: a fit that wants to leave it is
# telling us something, and MU_RANGE/S_RANGE are reported with every fit so a
# boundary solution cannot be mistaken for a converged one. s = 4 already means
# sigma spanning about four orders of magnitude between the 5th and 95th
# centiles of the population, which is past any defensible reading of a severity
# score; if the fit needs that, the model is straining, not fitting.
MU_RANGE = (-10.0, 4.0)
S_RANGE = (0.02, 4.0)
BOUNDARY_TOL = 0.02      # fraction of the range counted as "at the edge"


def at_boundary(mu, s, mu_range=MU_RANGE, s_range=S_RANGE, tol=BOUNDARY_TOL):
    """Which fitted parameters are sitting on the edge of the search box."""
    if mu is None or s is None:
        return ["no fit"]
    out = []
    for val, (lo, hi), nm in ((mu, mu_range, "mu"), (s, s_range, "s")):
        span = hi - lo
        if val <= lo + tol * span:
            out.append(f"{nm}@min")
        elif val >= hi - tol * span:
            out.append(f"{nm}@max")
    return out


def fit_mu_s(langs=None, tau=TAU_DEFAULT, lam=LAMBDA_DEFAULT,
             mode=AMBIGUITY_DEFAULT, observed=None, mu_range=MU_RANGE,
             s_range=S_RANGE, steps=60, refine=3, sigma_stars=None):
    """
    Grid search plus successive refinement for the (mu, s) minimising log_error.

    Grid rather than a gradient method because the objective is piecewise
    smooth but not convex (sigma* is a bisection result), the search space is
    two-dimensional, and this keeps the module dependency-free.

    sigma* is computed ONCE and reused across the whole grid -- it is a property
    of the orthography and the free parameters, not of the reader distribution.

    Returns (mu, s, err, pred).
    """
    if sigma_stars is None:
        sigma_stars = critical_sigmas(langs, tau, lam, mode)

    lo_mu, hi_mu = mu_range
    lo_s, hi_s = s_range
    best = (None, None, float("inf"), {})

    for _round in range(refine + 1):
        for i in range(steps + 1):
            mu = lo_mu + (hi_mu - lo_mu) * i / steps
            for j in range(steps + 1):
                s = lo_s + (hi_s - lo_s) * j / steps
                if s <= 0:
                    continue
                pred = prevalence_from_sigmas(sigma_stars, mu, s)
                err = log_error(pred, observed)
                if err < best[2]:
                    best = (mu, s, err, pred)
        mu, s = best[0], best[1]
        if mu is None:
            break
        dmu = (hi_mu - lo_mu) / steps
        ds = (hi_s - lo_s) / steps
        lo_mu, hi_mu = mu - dmu, mu + dmu
        lo_s, hi_s = max(1e-3, s - ds), s + ds

    return best


def spread_ratio(values):
    """
    max/min over the languages -- how far apart the rates are.

    This is the quantity the prevalence test actually probes. The ORDERING is
    free (see module docstring), but the spread is not: the model's sigma*
    values fix how much the languages must differ, and the fitted distribution
    can only rescale that, not reshape it. Comparing predicted spread to
    observed spread is therefore the honest one-number summary.
    """
    vals = [v for v in values if v is not None and v > 0]
    if len(vals) < 2:
        return None
    return max(vals) / min(vals)


def residual_df(langs, observed=None, n_fitted=2):
    """
    Data points minus fitted parameters. Reported alongside every fit because
    with four observed rates and two shared parameters there are only two left,
    and a reader deserves to see that before being impressed by a low error.
    It was three until German was dropped on 2026-08-07; the count is computed
    from the table rather than written down, so this docstring is the only place
    that can go stale.
    """
    observed = observed or PUBLISHED_PREVALENCE
    n = sum(1 for lg in langs if lg.name in observed)
    return n - n_fitted


def sweep(langs, lambdas, taus, modes=("per_unit", "per_word"), observed=None):
    """
    Fit (mu, s) at every (lambda, tau, mode) and return one record each.

    This is the rule-3 discipline applied to the prevalence claim: the question
    is not "does it fit at lambda = 2e-4" but "how much of the free-parameter
    space fits at all". Each record carries the fitted distribution, the error,
    and how many languages landed inside their published range.
    """
    observed = observed or PUBLISHED_PREVALENCE
    obs_spread = spread_ratio([e["rate"] for e in observed.values()])
    out = []
    for mode in modes:
        for lam in lambdas:
            for tau in taus:
                stars = critical_sigmas(langs, tau, lam, mode)
                mu, s, err, pred = fit_mu_s(tau=tau, lam=lam, mode=mode,
                                            observed=observed,
                                            sigma_stars=stars)
                hits, total = in_published_range(pred, observed)
                out.append({
                    "mode": mode, "lam": lam, "tau": tau,
                    "mu": mu, "s": s, "err": err,
                    "pred": pred, "hits": hits, "total": total,
                    "sigma_star": stars,
                    "boundary": at_boundary(mu, s),
                    "pred_spread": spread_ratio(pred.values()),
                    "obs_spread": obs_spread,
                })
    return out


def leave_one_out(sigma_stars, observed=None, **fit_kw):
    """
    Refit with each language dropped in turn.

    The point is attribution. A bad joint fit tells you the model and the data
    disagree; it does not tell you where. Dropping one language at a time does:
    if the fit converges and the error collapses when language X is removed,
    the disagreement is about X, and everything else was fine.

    Returns [{dropped, mu, s, err, boundary, pred}], the full fit first.
    """
    observed = observed or PUBLISHED_PREVALENCE
    names = [None] + [n for n in observed if n in sigma_stars]
    out = []
    for drop in names:
        obs = {k: v for k, v in observed.items() if k != drop}
        stars = {k: v for k, v in sigma_stars.items() if k != drop}
        mu, s, err, pred = fit_mu_s(observed=obs, sigma_stars=stars, **fit_kw)
        out.append({"dropped": drop, "mu": mu, "s": s, "err": err,
                    "boundary": at_boundary(mu, s), "pred": pred,
                    "pred_spread": spread_ratio(pred.values()),
                    "obs_spread": spread_ratio([e["rate"] for e in obs.values()])})
    return out


def ordering_matches(pred, observed=None):
    """
    Does the predicted ranking match the observed one?

    The evidential value is ASYMMETRIC, and the asymmetry is the useful part.
    A match is worth little: any monotone sigma distribution reproduces whatever
    ordering sigma* already has, so a match only says the orthography numbers
    are ordered like the prevalence rates, and says nothing about the fitted
    distribution. A MISMATCH, by contrast, is real evidence against the model,
    because no choice of mu, s, lambda or tau can repair it -- the ordering is
    fixed by the H_g and N_g we measured. Caveat 1 in the module docstring cuts
    one way only.
    """
    observed = observed or PUBLISHED_PREVALENCE
    names = [n for n in pred if n in observed]
    by_pred = sorted(names, key=lambda n: -pred[n])
    by_obs = sorted(names, key=lambda n: -observed[n]["rate"])
    return by_pred == by_obs, by_pred, by_obs
