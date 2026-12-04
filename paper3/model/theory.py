"""
The propositions. What is a theorem, what is a conjecture, what is an ansatz.

    python3 model/theory.py        runs every check

WHY THIS FILE EXISTS. Until now every claim in this project was a Python
function plus prose. That makes it impossible to tell which results are
properties of the COST FUNCTION and which are properties of the particular
numbers fed into it. The first kind survive the entropy table being wrong. The
second kind do not, and after 5.13 the entropy table IS wrong in at least one
language, so the distinction stopped being academic.

Each proposition below carries:

  STATEMENT   what is claimed, with quantifiers
  STATUS      theorem | conjecture | ansatz
  PROOF       or an explicit statement that there is none
  CHECK       an executable search for a COUNTEREXAMPLE

The check must be able to fail. A check that evaluates the proposition on the
five languages in the repo and reports PASS is worth nothing -- it confirms an
instance. The checks here draw random cost functions from a much wider space
than any real orthography occupies, so a false proposition has room to break.

NOTATION is the project notes's, unchanged:
    C(g, sigma) = H_g + lambda*N_g + sigma*A(g),   A(g) = max(0, L/size_g - 1)
"""
import math
import random


# =============================================================================
# P1. What problem is C the solution to?
# =============================================================================
#
# STATEMENT. C is the Lagrangian of
#
#     minimise    H_g          over grains g
#     subject to  N_g <= M     (memory budget)
#                 A(g) <= B    (assembly budget)
#
# with lambda and sigma the multipliers on the two constraints.
#
# STATUS: **ansatz**, and it is important that the project says so.
#
# PROOF: there is none, and the reason is worth stating precisely rather than
# hiding. The Lagrangian of that primal is
#
#     L(g, lambda, sigma) = H_g + lambda*(N_g - M) + sigma*(A(g) - B)
#
# which differs from C by the constant -(lambda*M + sigma*B). Constants do not
# move an argmin, so ARGMIN-wise the two are identical and lambda, sigma are
# genuinely shadow prices: lambda is bits-per-stored-unit, sigma is
# bits-per-assembly-link. That much is real and gives both parameters units,
# which they did not have before.
#
# What does NOT follow, and what the project has been quietly assuming:
#
#   (a) The THRESHOLD `min_g C > tau` has no primal reading. tau is compared
#       against a Lagrangian value, which depends on the arbitrary constant
#       above. Shifting M or B shifts min_g C without changing any reader's
#       behaviour. So tau is not a property of a reader; it is a property of a
#       reader AND a choice of budget origin. Every prevalence and sigma*
#       number in this repo inherits that.
#   (b) sigma appears as a shadow price on ASSEMBLY, i.e. a worse reader is one
#       for whom links are dearer. That is a coherent reading and it is a
#       substantive claim, not a definition: it says a phonological deficit is
#       a price, not a capacity limit. A capacity model (A(g) <= B(sigma), hard
#       constraint) is a different model and would not give a linear term.
#   (c) lambda and sigma are formally symmetric -- both multipliers -- but the
#       project treats lambda as a constant of the species and sigma as varying
#       across readers. Nothing in the mathematics licenses that asymmetry.
#       the project notes reached the same conclusion from the other direction.
#
# CONSEQUENCE FOR THE PAPERS. C is an assumed functional form with an
# interpretable dual reading, not a derivation. Piece 3 must say "we posit",
# not "it follows". The honest version is stronger anyway: the interesting
# claim is that this ansatz has non-obvious consequences (P2, P3), which is
# what the rest of this file establishes.

P1_STATUS = "ansatz"


# =============================================================================
# P2. Worse readers read coarser -- and this one IS a theorem
# =============================================================================
#
# STATEMENT. Order the grains by size, g_1 < g_2 < ... < g_k. If A is
# non-increasing in grain size, then for any H_g, N_g, lambda whatsoever,
#
#     g*(sigma) = argmin_g C(g, sigma)
#
# is non-decreasing in sigma, in the strong set order. No assumption on the
# orthography is needed.
#
# STATUS: **theorem**.
#
# PROOF. Write C(g, sigma) = f(g) + sigma*A(g) with f(g) = H_g + lambda*N_g,
# which does not involve sigma. For g' > g,
#
#     C(g', sigma) - C(g, sigma) = [f(g') - f(g)] + sigma*[A(g') - A(g)].
#
# A non-increasing gives A(g') - A(g) <= 0, so the difference is non-increasing
# in sigma. That is exactly decreasing differences in (g, sigma), i.e. C is
# submodular on the product lattice. Topkis's monotonicity theorem then gives
# argmin non-decreasing in sigma. []
#
# WHY IT MATTERS. "Dyslexic readers rely on larger units" is stated throughout
# the reading literature as an empirical generalisation. Here it is forced by
# the FORM of the cost function alone -- it cannot be tuned away, it does not
# depend on any measured entropy, and it would survive the entropy table being
# entirely wrong. It is the one thing this model says that is safe from 5.13.
#
# WHAT IT DOES NOT SAY. Nothing about WHEN the switch happens, which is where
# all the parameters live. And it is vacuous if only one grain is ever
# affordable, which is why the reachability variant matters.
#
# GRAIN-SET INDEPENDENT, and after 5.22 that is worth stating rather than
# assuming. The proof quantifies over an arbitrary set of grains ordered by
# size -- it never uses how many there are or where they came from. So P2
# survives the ladder being a sample of a continuum, which P6 does not. Of the
# propositions here it and P7 are the two that do.

def check_p2_monotone_grain(trials=20000, seed=31, mode="per_unit"):
    """
    Counterexample search over random cost functions.

    Deliberately NOT restricted to plausible orthographies: H is drawn over a
    wide range, N over four orders of magnitude, lambda over five. If the
    theorem were false there is room here for it to break.
    """
    rng = random.Random(seed)
    worst = None
    for _ in range(trials):
        k = rng.randint(2, 6)
        sizes = sorted(rng.uniform(1.0, 12.0) for _ in range(k))
        H = [rng.uniform(0.0, 4.0) for _ in range(k)]
        N = [10 ** rng.uniform(1.0, 5.0) for _ in range(k)]
        L = rng.uniform(3.0, 12.0)
        lam = 10 ** rng.uniform(-6.0, -1.0)
        A = [max(0.0, L / s - 1.0) for s in sizes]
        # BOTH AMBIGUITY MODES. This hardcoded `H[i]` -- i.e. per_unit only --
        # until 2026-08-04, so it tested one of the two settings the project notes rule
        # 3 says every claim must hold under. P2 survives both, because the
        # proof needs only that f(g) carries no sigma, and per_word's
        # H_g*(L/size) carries none either; but the search was not entitled to
        # that conclusion without running it.
        per_word = mode == "per_word"
        f = [(H[i] * (L / sizes[i]) if per_word else H[i]) + lam * N[i]
             for i in range(k)]

        prev_idx = -1
        for step in range(60):
            sigma = step * 0.05
            costs = [f[i] + sigma * A[i] for i in range(k)]
            best = min(range(k), key=lambda i: (costs[i], i))
            if best < prev_idx:
                worst = dict(sizes=sizes, H=H, N=N, L=L, lam=lam,
                             sigma=sigma, went=(prev_idx, best))
                return False, worst
            prev_idx = best
    return True, None


# =============================================================================
# P3. Depth is a PARTIAL order, not a number
# =============================================================================
#
# STATEMENT, CORRECTED 2026-08-01. If orthography A dominates B in ALL THREE
# components of C -- H^A_g >= H^B_g, N^A_g >= N^B_g AND A^A(g) >= A^B(g) at
# every grain -- then C_A(g, sigma) >= C_B(g, sigma) pointwise, hence
# min_g C_A >= min_g C_B for every sigma, hence sigma*_A <= sigma*_B.
#
# Conversely, if A and B are NOT so ordered, then there exists lambda making
# either one "deeper", and the question "which orthography is deeper" has no
# lambda-free answer.
#
# THE THIRD CONDITION WAS MISSING AND THE FIRST HALF WAS FALSE WITHOUT IT.
# Stated over (H, N) alone the proposition fails, because C also contains
# sigma*A(g) = sigma*max(0, L/size_g - 1), and A(g) depends on the language's
# mean word length L and on the grain's size -- neither of which a hypothesis
# about H and N constrains. A longer-worded orthography pays a larger assembly
# penalty at every sub-word grain, and that can outweigh a deficit in both H
# and N.
#
# THE COUNTEREXAMPLE IS IN OUR OWN TABLE, not a construction. French dominates
# Spanish in (H, N) at every one of the four grains -- H .4703/.3233 and N
# 533/97 at the phoneme grain, and likewise at morpheme, syllable and word.
# But L_es = 7.1721 > L_fr = 7.0289, so at sigma = 0.3 the phoneme-grain costs
# are
#     C_fr = 1.7436 + 533*lambda        C_es = 2.1221 + 97*lambda
# which cross at lambda* = 8.68e-4. Below that Spanish costs MORE than the
# orthography that dominates it. A sigma = 0 control over all 66 language pairs
# reverses nothing, which confirms the assembly term is the whole mechanism.
#
# HOW IT SURVIVED. `check_p3_dominance` drew one L and one grain-size list and
# gave BOTH orthographies the same A(g), so 20,000 trials varied H and N freely
# while holding fixed the only quantity that could falsify the claim. The search
# could not fail. It now draws them independently and finds a counterexample
# immediately; `shared_assembly=True` reproduces the old behaviour so the
# difference can be demonstrated rather than asserted.
#
# WHAT IS UNAFFECTED. The SECOND half -- the useful one, that a scalar depth
# index cannot order non-dominated orthographies and the exchange rate is
# lambda -- is untouched: it is an existence claim about non-dominated pairs and
# does not use the first half. Every downstream use of (*) stands.
#
# STATUS: **theorem** in the corrected form; the (H, N)-only form is FALSE and
# is recorded above rather than deleted.
#
# GRAIN-SET DEPENDENT IN ITS ANTECEDENT, not its logic. "A dominates B at every
# grain" is a stronger hypothesis on a denser grain set -- more grains, more
# chances for one of them to break the domination -- so a denser set makes the
# first half harder to trigger and the second half (the useful one, that depth
# has no lambda-free answer) apply more often. The direction is the safe one:
# an earlier note's denser sampling can only INCREASE the number of Pareto-incomparable
# pairs, which is the claim this proposition actually makes.
#
# PROOF. First half is immediate from the definition of C and the fact that
# min is monotone. Second half: suppose H^A > H^B but N^A < N^B at some grain.
# Then f_A - f_B = (H^A - H^B) + lambda*(N^A - N^B) is positive at lambda = 0
# and negative as lambda -> infinity, and is continuous and strictly monotone
# in lambda, so it has exactly one zero
#
#     lambda* = (H^A - H^B) / (N^B - N^A).                              (*)
#
# On either side of lambda* the ordering of the two orthographies reverses. []
#
# WHY THIS IS THE MOST USEFUL RESULT IN THE FILE. Every published orthographic
# depth index -- onset entropy, DRC regularity counts, ours -- is a SCALAR. The
# theorem says a scalar cannot be a faithful summary unless the orthographies
# happen to be totally ordered by dominance, and real ones are not. Schmalz,
# Marinus, Coltheart & Castles (2015) argue exactly this in prose: depth is a
# conglomerate of complexity and unpredictability, and averaging them "averages
# out theoretically relevant distinctions". (*) is their argument as a formula,
# with the exchange rate between the two named: lambda.
#
# AND IT LANDS ON OUR OWN FAILURE. the project notes reports Portuguese computing
# deeper than English as a falsification-test failure. English and Portuguese
# are not dominance-ordered -- H_pt > H_en but N_pt = 218 << N_en = 532 -- so
# by (*) the failure is a statement about lambda, not about the orthographies.
# check_p3_crossover() computes where it flips.


def dominates(a_grains, b_grains):
    """True if a is pointwise at least as deep as b at every shared grain."""
    shared = set(a_grains) & set(b_grains)
    if not shared:
        return False
    return all(a_grains[g][0] >= b_grains[g][0] and
               a_grains[g][1] >= b_grains[g][1] for g in shared)


def crossover_lambda(hA, nA, hB, nB):
    """
    The lambda at which A and B swap depth order at one grain, or None if they
    are dominance-ordered there and no lambda reverses them.
    """
    dh, dn = hA - hB, nB - nA
    if dn == 0:
        return None
    lam = dh / dn
    return lam if lam > 0 else None


def check_p3_dominance(trials=20000, seed=17, shared_assembly=False):
    """
    Counterexample search for the first half: dominance implies sigma* order.

    THIS SEARCH WAS VACUOUS UNTIL 2026-08-01 AND FOUND NOTHING FOR THAT REASON.
    It drew ONE `L` and ONE `sizes` list and handed both orthographies the same
    `A[i]`, so it varied H and N freely while holding fixed the only quantity
    that can break the proposition. 20,000 trials of a search that could not
    fail. `shared_assembly=True` reproduces the old behaviour, and is kept so
    the difference is demonstrable rather than asserted.

    With independent L and grain sizes -- which is what real orthographies have
    -- the first half as originally stated is FALSE, and the counterexample is
    in our own table. See P3's restatement above and
    `tests.test_p3_assembly_counterexample`.
    """
    rng = random.Random(seed)
    for _ in range(trials):
        k = rng.randint(1, 5)
        sizes_b = sorted(rng.uniform(1.0, 12.0) for _ in range(k))
        L_b = rng.uniform(3.0, 12.0)
        if shared_assembly:
            sizes_a, L_a = sizes_b, L_b
        else:
            sizes_a = sorted(rng.uniform(1.0, 12.0) for _ in range(k))
            L_a = rng.uniform(3.0, 12.0)
        lam = 10 ** rng.uniform(-6.0, -1.0)
        Hb = [rng.uniform(0.0, 3.0) for _ in range(k)]
        Nb = [10 ** rng.uniform(1.0, 5.0) for _ in range(k)]
        # A dominates B in (H, N) by construction. NOTHING constrains A(g).
        Ha = [h + rng.uniform(0.0, 1.5) for h in Hb]
        Na = [n * rng.uniform(1.0, 3.0) for n in Nb]
        Aa = [max(0.0, L_a / s - 1.0) for s in sizes_a]
        Ab = [max(0.0, L_b / s - 1.0) for s in sizes_b]

        for step in range(60):
            sigma = step * 0.05
            ca = min(Ha[i] + lam * Na[i] + sigma * Aa[i] for i in range(k))
            cb = min(Hb[i] + lam * Nb[i] + sigma * Ab[i] for i in range(k))
            if ca < cb - 1e-12:
                return False, dict(sigma=sigma, ca=ca, cb=cb, lam=lam,
                                   L_a=L_a, L_b=L_b)
    return True, None


def check_p3_corrected(trials=20000, seed=17):
    """
    Counterexample search for the CORRECTED first half: dominance in all three
    of (H, N, A) implies the sigma* ordering.

    Same generator as check_p3_dominance with independent L and sizes, except
    that A's assembly penalty is forced to dominate B's as well. If the repair
    is the right one this finds nothing, and the contrast with the (H, N)-only
    search is the evidence that A(g) was the missing hypothesis rather than a
    guess at one.
    """
    rng = random.Random(seed)
    for _ in range(trials):
        k = rng.randint(1, 5)
        sizes = sorted(rng.uniform(1.0, 12.0) for _ in range(k))
        L_b = rng.uniform(3.0, 12.0)
        lam = 10 ** rng.uniform(-6.0, -1.0)
        Hb = [rng.uniform(0.0, 3.0) for _ in range(k)]
        Nb = [10 ** rng.uniform(1.0, 5.0) for _ in range(k)]
        Ha = [h + rng.uniform(0.0, 1.5) for h in Hb]
        Na = [n * rng.uniform(1.0, 3.0) for n in Nb]
        Ab = [max(0.0, L_b / s - 1.0) for s in sizes]
        # A(g) dominates too: a longer L at the same grain sizes does it.
        L_a = L_b + rng.uniform(0.0, 4.0)
        Aa = [max(0.0, L_a / s - 1.0) for s in sizes]
        for step in range(60):
            sigma = step * 0.05
            ca = min(Ha[i] + lam * Na[i] + sigma * Aa[i] for i in range(k))
            cb = min(Hb[i] + lam * Nb[i] + sigma * Ab[i] for i in range(k))
            if ca < cb - 1e-12:
                return False, dict(sigma=sigma, ca=ca, cb=cb)
    return True, None


def check_p3_crossover():
    """
    The Portuguese/English crossover, from the tracked table.

    Not a counterexample search -- a computation on real numbers, reported
    because it is the sharpest thing the theorem says about this project.
    """
    import os
    import sys
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from pipeline.tables import read_table
    path = os.path.join(os.path.dirname(os.path.dirname(
        os.path.abspath(__file__))), "data", "entropy_table.tsv")
    rows = {(r["lang"], r["grain"]): r for r in read_table(path)}
    out = {}
    for grain in ("phoneme", "syllable"):
        try:
            pt, en = rows[("pt", grain)], rows[("en", grain)]
        except KeyError:
            continue
        lam = crossover_lambda(pt["H"], pt["N"], en["H"], en["N"])
        out[grain] = dict(pt_H=pt["H"], pt_N=pt["N"], en_H=en["H"],
                          en_N=en["N"], lam_star=lam)
    return out


# =============================================================================
# P4. A within-population percentile criterion returns q, always
# =============================================================================
#
# STATEMENT. Let X be a reading measure with continuous distribution F in a
# population, and let the criterion be "the lowest q of this population". Then
# the identified fraction is q, for every population and every orthography.
#
# STATUS: **theorem**. Proved in model/population.py's docstring; restated here
# so the propositions live in one place. Origin: piece 1, the project notes.
#
# PROOF. Changing orthography changes X to phi(X) for some strictly increasing
# phi (a harder orthography lowers every reader's score, but does not reorder
# readers -- that is the assumption, and it is the load-bearing one). Quantiles
# commute with strictly increasing transformations, so the q-th quantile of
# phi(X) is phi of the q-th quantile of X, and the set of readers below it is
# the same set. Its measure is q. []
#
# THE ASSUMPTION IS WHERE ANY ATTACK MUST GO. phi strictly increasing means no
# reader-by-orthography interaction in RANK. If a deep orthography hurt some
# readers more than others in a way that reordered them -- which is exactly
# what this model's own sigma-dependence predicts -- then phi is not a
# transformation of X at all and the theorem does not apply to the model. It
# still applies to the EMPIRICAL practice being criticised, because that
# practice compares national percentile cutoffs, and a percentile is q by
# construction whatever generated the scores. Piece 1 needs this distinction
# stated or a reviewer will find it.

def check_p4_rank_reversal(sigmas=None, include_japanese=False):
    """
    Measure how far the model is from what P4's proof assumes.

    P4's proof needs TWO things: phi strictly increasing -- a harder orthography
    lowers every reader's score without REORDERING readers -- and a continuous
    score distribution F. Both are load-bearing and both fail here.

    Returns the original four keys unchanged --

        {"tested":, "layer2":, "layer1":, "rate":}

    -- where layer 1 is min_g C and layer 2 is word_accuracy through
    best_affordable_grain, the quantity a percentile criterion would actually be
    applied to. The split matters for the project notes, which attributes the
    reordering to P2's grain switch: P2 is a layer-1 statement and layer 1 does
    not reorder at all.

    AND the decomposition added 2026-09-08, because the bare rate understates
    what it measures and is not robust (the project notes):

        informative  comparisons strict on BOTH sides, the only ones that can
                     show a reversal at all
        collapse     tied on exactly one side. A strictly increasing phi is
                     injective, so a pair separated in one orthography and
                     identical in another violates the SAME hypothesis a swap
                     does -- and the reversal counter passes it silently
        both_tied    tied on both sides: no information either way
        violation    layer2 + collapse, the hypothesis's true violation count
        rate_informative  layer2 / informative
        violation_rate    violation / tested

    The ties are the failure floor: a reader with no affordable grain scores 0,
    and at the adopted tau that is 202 of 480 reader-by-language cells. Replace
    the floor with distinct values and collapse and both_tied go to exactly zero
    (verification/p31_verify_tie_degeneracy_2026-09-08.py, control C4).
    """
    import itertools

    from model.cost import (LAMBDA_DEFAULT, TAU_DEFAULT, best_affordable_grain,
                            best_grain, word_accuracy)
    from model.languages import all_languages

    if sigmas is None:
        sigmas = [0.02 * i for i in range(1, 41)]
    langs = {l.name: l for l in all_languages(include_japanese=include_japanese)}

    def acc(lang, s):
        g, _c = best_affordable_grain(lang, s, TAU_DEFAULT, LAMBDA_DEFAULT)
        return word_accuracy(g, s, lang.L) if g is not None else 0.0

    def flips(f):
        """(reversals, collapses, both-tied, informative) over every pair."""
        n = coll = bt = strict = 0
        for a, b in itertools.combinations(sorted(langs), 2):
            A, B = langs[a], langs[b]
            for s1, s2 in itertools.combinations(sigmas, 2):
                da, db = f(A, s1) - f(A, s2), f(B, s1) - f(B, s2)
                ta, tb = abs(da) <= 1e-12, abs(db) <= 1e-12
                if ta and tb:
                    bt += 1
                elif ta or tb:
                    coll += 1
                else:
                    strict += 1
                    if (da > 0) != (db > 0):
                        n += 1
        return n, coll, bt, strict

    n_pairs = (len(langs) * (len(langs) - 1) // 2) * (
        len(sigmas) * (len(sigmas) - 1) // 2)
    l2, coll, bt, strict = flips(acc)
    l1, _c1, _b1, _s1 = flips(lambda lg, s: best_grain(lg, s, LAMBDA_DEFAULT)[1])

    # P4's OTHER hypothesis: a continuous score distribution. The failure floor
    # puts an atom at zero, and where a percentile cutoff falls inside an atom
    # the criterion cannot say which readers it selects -- the tie rule decides.
    # Enumerated over every k rather than sampled: two opposite deterministic
    # tie rules, and a criterion counts as ambiguous when they disagree.
    def bottom(scores, k, severe_first):
        order = sorted(range(len(scores)),
                       key=lambda i: (scores[i], -i if severe_first else i))
        return set(order[:k])

    atom_max, atom_lang, ambiguous, disjoint = 0, None, 0, 0
    n_crit = len(langs) * (len(sigmas) - 1)
    k5 = max(1, round(0.05 * len(sigmas)))      # the bottom fifth percentile
    for name in sorted(langs):
        sc = [acc(langs[name], s) for s in sigmas]
        counts = {}
        for v in sc:
            counts[round(v, 15)] = counts.get(round(v, 15), 0) + 1
        if max(counts.values()) > atom_max:
            atom_max, atom_lang = max(counts.values()), name
        ambiguous += sum(1 for k in range(1, len(sigmas))
                         if bottom(sc, k, True) != bottom(sc, k, False))
        if not (bottom(sc, k5, True) & bottom(sc, k5, False)):
            disjoint += 1

    return {"tested": n_pairs, "layer2": l2, "layer1": l1,
            "rate": l2 / n_pairs if n_pairs else 0.0,
            "informative": strict, "collapse": coll, "both_tied": bt,
            "violation": l2 + coll,
            "rate_informative": l2 / strict if strict else 0.0,
            "violation_rate": (l2 + coll) / n_pairs if n_pairs else 0.0,
            "readers": len(sigmas), "atom_max": atom_max,
            "atom_lang": atom_lang, "criteria": n_crit,
            "criteria_ambiguous": ambiguous, "languages": len(langs),
            "disjoint_at_5pct": disjoint}


def check_p4_rate_is_not_robust(taus=(1.5, 2.0, 2.5, 3.0), sigmas=None,
                                include_japanese=False):
    """
    The reversal rate across the free threshold, because a number that holds at
    one tau is not a result (the project notes).

    Returns {"lo":, "hi":, "tau_lo":, "tau_hi":, "rows":}. The rate tracks how
    many readers sit on the failure floor rather than how much the model
    reorders: raising tau lets more readers afford a grain, which removes ties
    and RAISES the measured rate. Every sweep in this repository starts at
    tau = 1.5 and the adopted value is 2.0, so the range below is inside what
    the project already treats as admissible.
    """
    import itertools

    from model.cost import (LAMBDA_DEFAULT, best_affordable_grain, word_accuracy)
    from model.languages import all_languages

    if sigmas is None:
        sigmas = [0.02 * i for i in range(1, 41)]
    langs = {l.name: l for l in all_languages(include_japanese=include_japanese)}
    names = sorted(langs)
    rows = {}
    for tau in taus:
        cache = {}
        for n in names:
            row = []
            for sg in sigmas:
                g, _c = best_affordable_grain(langs[n], sg, tau, LAMBDA_DEFAULT)
                row.append(word_accuracy(g, sg, langs[n].L)
                           if g is not None else 0.0)
            cache[n] = row
        rev = tot = 0
        for a, b in itertools.combinations(names, 2):
            SA, SB = cache[a], cache[b]
            for i, j in itertools.combinations(range(len(sigmas)), 2):
                da, db = SA[i] - SA[j], SB[i] - SB[j]
                tot += 1
                if abs(da) > 1e-12 and abs(db) > 1e-12 and (da > 0) != (db > 0):
                    rev += 1
        rows[tau] = rev / tot if tot else 0.0
    lo = min(rows, key=rows.get)
    hi = max(rows, key=rows.get)
    return {"lo": rows[lo], "hi": rows[hi], "tau_lo": lo, "tau_hi": hi,
            "rows": rows}


def check_length_slope_sign(taus=(1.5, 2.0, 2.5, 3.0),
                            lams=(5e-5, 2e-4, 1e-3, 1e-2),
                            modes=("per_unit", "per_word"),
                            sigma_hi=0.35, sigma_lo=0.05):
    """
    What decides the sign of the developmental word-length slope.

    Section 6.4 reports the model predicting a RISING length slope where Hess et
    al. (2026) measure it falling, and correctly attributes the rise to German's
    grain switch. This measures how general that is, because rule 3 asks it of
    any number that lives at one parameter setting.

    The slope is d time / d L = (1 + sigma*(H + h0)) / size. As a reader improves
    the noise factor falls and, by the sign theorem, the grain gets finer, which
    raises 1/size. Two effects of opposite sign; only one is pinned by a theorem.

    Returns {"rise":, "fall":, "switch_rise":, "switch_fall":, "nosw_rise":,
    "nosw_fall":, "cases":} over the window sigma_hi -> sigma_lo, which is the
    range the project notes uses for grades 2 to 4. Verified 2026-09-08
   : the correspondence is exact -- the net slope rises in every case
    with a grain switch inside the window and in no other case.
    """
    from model.cost import H0_DEFAULT, best_affordable_grain
    from model.languages import all_languages

    rise = fall = sw_r = sw_f = no_r = no_f = 0
    for lam in lams:
        for tau in taus:
            for mode in modes:
                for lg in all_languages():
                    hi, _c = best_affordable_grain(lg, sigma_hi, tau, lam, mode)
                    lo, _c = best_affordable_grain(lg, sigma_lo, tau, lam, mode)
                    if hi is None or lo is None:
                        continue
                    s_hi = (1 + sigma_hi * (hi.H + H0_DEFAULT)) / hi.size
                    s_lo = (1 + sigma_lo * (lo.H + H0_DEFAULT)) / lo.size
                    switched = hi.name != lo.name
                    if s_lo > s_hi + 1e-12:
                        rise += 1
                        sw_r += switched
                        no_r += (not switched)
                    else:
                        fall += 1
                        sw_f += switched
                        no_f += (not switched)
    return {"rise": rise, "fall": fall, "cases": rise + fall,
            "switch_rise": sw_r, "switch_fall": sw_f,
            "nosw_rise": no_r, "nosw_fall": no_f}


P4_STATUS = "theorem"


# =============================================================================
# P5. Why the model gets Ziegler's accuracy result backwards
# =============================================================================
#
# OBSERVED. In the population layer, |corr(sigma_p, accuracy)| FALLS as the
# orthography deepens (0.681 -> 0.374 across Ziegler's five languages under the
# adopted configuration), while Ziegler et al. (2010) report the phonological
# weight RISING with depth. The registry records this as
# `pa-weight-rises-with-depth` failing under every configuration.
#
# STATEMENT (conjecture). The reversal is floor truncation, not a wrong sign.
# accuracy = (1 - eps)^n with eps = 1 - exp(-sigma*(H + h0)). As H grows,
# accuracy collapses toward 0 for most of the population; the observable's
# variance is truncated at the floor; and a correlation with a truncated
# variable falls even as the underlying dependence strengthens.
#
# STATUS: **theorem AT A FIXED GRAIN ONLY** -- downgraded 2026-08-04, see
# the project notes The proof below is correct about log(accuracy) at a
# fixed grain and the executed population layer does not hold the grain
# fixed: `reader_outcomes` uses `best_affordable_grain`, so P2's switch
# moves `size` mid-sweep. With the grain chosen rather than pinned, the
# correlation is not -1 (Finnish -0.78, Spanish -0.54) and for German it
# CHANGES SIGN, -1.0000 -> +0.1064. The claim that the exp() nonlinearity is
# the only available cause of the fall is therefore false: the grain switch
# is a second cause. `check_p5_floor_truncation` cannot see this because it
# hardcodes size = 1.0.
# The first version of this check
# reported the latent correlation staying at -1.000 as if that corroborated the
# conjecture. It does not: log(accuracy) = -(L/size)*sigma*(H + h0) is EXACTLY
# linear in sigma, so its correlation with sigma is -1 identically, at every H,
# by arithmetic. That column cannot come out any other way.
#
# But that is the proof rather than a failed test. The dependence of accuracy on
# sigma is deterministic and of constant strength at every depth. The only thing
# that changes with H is the exp() that maps latent to observable. Therefore the
# entire fall in the observed correlation is attributable to that nonlinearity,
# with nothing else available to cause it:
#
#     accuracy = exp(-(L/size)*sigma*(H + h0))
#
# is a convex decreasing function of sigma whose curvature grows with H. Pearson
# correlation measures LINEAR association, so as the map bends, |corr| falls
# even though the relation is exact. At large H almost all the population is
# compressed against 0 and the measure is nearly blind to sigma.
#
# WHAT THE SYNTHETIC SWEEP ADDS is the size of the effect, not the direction:
# -0.973 down to -0.555 over a plausible depth range, which is the same
# direction and roughly the same magnitude as the population layer's
# 0.681 -> 0.374 across Ziegler's five languages.
#
# WHY IT MATTERS EITHER WAY. If it is truncation, the model is not contradicted
# by Ziegler; it predicts that the OBSERVABLE they measured is non-monotone in
# depth at high depth, which is a testable claim about measurement and a real
# prediction. If it is not truncation, the central claim fails and piece 3 has
# no headline.

# MIN_FALL exists because the first version of check_p5_can_fail did not fail.
# Its criterion was `all(v[i] >= v[i+1])` -- non-strict -- so a FLAT series
# counted as falling. Under the linear-accuracy sabotage every |corr| is exactly
# 1.0, the series is flat, and the check happily passed a model with no floor
# truncation in it at all. "Falls" has to mean falls.
MIN_FALL = 0.05


def p5_series_falls(vals):
    """Non-increasing AND with a real drop end to end, not merely flat."""
    if len(vals) < 2:
        return False
    non_increasing = all(vals[i] >= vals[i + 1] - 1e-9
                         for i in range(len(vals) - 1))
    return non_increasing and (vals[0] - vals[-1]) > MIN_FALL


def check_p5_on_real_languages(n=4000, accuracy_fn=None):
    """
    P5's conjecture against the EXECUTED population layer, not a synthetic sweep.

    WHY THIS EXISTS. `check_p5_floor_truncation` hardcodes `size = 1.0`, which
    pins the grain. So it cannot see P2's grain switch -- the very thing 5.32
    showed falsifies P5's sole-causation clause. Sixth check in this repo that
    could not fail, and the third that never imports `model.cost`.

    WHAT IT SEPARATES. Two series over the five Ziegler languages, same sampled
    readers, ordered by H_phoneme:

      PINNED  grain forced to phoneme -- floor truncation ALONE.
      AS RUN  grain from `best_affordable_grain` -- what the model computes.

    The conjecture says |corr(sigma_p, accuracy)| falls as the orthography
    deepens because the observable is truncated at its floor. That predicts the
    PINNED series falls monotonically in H, and it does. It does NOT predict
    anything about the as-run series, which the grain switch makes non-monotone.

    accuracy_fn is the sabotage hook: pass a non-exponential accuracy and the
    pinned series should stop falling, which is how
    `check_p5_can_fail` demonstrates this check is capable of failing.
    """
    from model.cost import (LAMBDA_DEFAULT, TAU_DEFAULT,
                            best_affordable_grain, word_accuracy)
    from model.languages import all_languages
    from model.population import sample_readers

    acc_of = accuracy_fn or (lambda g, s, L: word_accuracy(g, s, L))
    langs = {l.name: l for l in all_languages()}
    readers = sample_readers(n=n)
    out = []
    for name in ("English", "French", "German", "Portuguese", "Finnish"):
        lang = langs.get(name)
        if lang is None:
            continue
        pin = [g for g in lang.grains if g.name == "phoneme"][0]
        sp, pinned, asrun = [], [], []
        for r in readers:
            sigma = r[0] if isinstance(r, (tuple, list)) else r
            g, _c = best_affordable_grain(lang, sigma, TAU_DEFAULT,
                                          LAMBDA_DEFAULT)
            sp.append(sigma)
            pinned.append(acc_of(pin, sigma, lang.L))
            asrun.append(acc_of(g, sigma, lang.L) if g is not None else 0.0)
        out.append({"lang": name, "H": pin.H,
                    "pinned": abs(_pearson(sp, pinned)),
                    "as_run": abs(_pearson(sp, asrun))})
    out.sort(key=lambda r: r["H"])
    return out


def check_p5_can_fail():
    """
    Demonstrate check_p5_on_real_languages rejects a model where the mechanism
    is absent.

    Floor truncation needs the observable to be a saturating nonlinearity of
    sigma. Replace accuracy with something LINEAR in the link count and the
    truncation disappears, so the pinned series must stop falling monotonically.
    A check that cannot be made to fail certifies nothing -- that is the lesson
    of P7's tautology and of this check's own predecessor.
    """
    from model.cost import assembly_penalty

    def linear_accuracy(grain, sigma, L):
        if grain is None:
            return 0.0
        return max(0.0, 1.0 - 0.02 * sigma * assembly_penalty(grain.size, L))

    rows = check_p5_on_real_languages(accuracy_fn=linear_accuracy)
    return not p5_series_falls([r["pinned"] for r in rows])


P5_H_SWEEP = (0.05, 0.2, 0.5, 1.0, 1.5, 2.0, 3.0)
# The grain range the un-hardcoded sweep runs over. Chosen to span the real
# ladder rather than to be round: the measured rungs sit at size ~1.05-1.34
# (phoneme), ~2.35-3.17 (syllable), ~3.32-3.87 (morpheme) and at L itself (the
# whole word), so 1.0 through 7.0 covers the ladder with the endpoints just
# outside it. See data/entropy_table.tsv for the measured sizes.
# The top of the range stops just short of L on purpose. At size = L the rung is
# the whole word, A(g) = 0, accuracy is 1 for every reader whatever their
# severity, and the correlation is 0/0 rather than small -- P7's immunity showing
# up in layer 2. That is a boundary case worth naming, not a sweep point: a
# routine that included it would report nan and a reader would take it for a
# numerical failure.
P5_SIZE_SWEEP = (1.0, 1.5, 2.5, 3.5, 5.0, 6.5)


def _p5_readers(n, seed):
    """The lognormal severity sample every P5 routine here shares."""
    rng = random.Random(seed)
    return [math.exp(-2.0 + 0.8 * rng.gauss(0, 1)) for _ in range(n)]


def check_p5_floor_truncation(n=4000, seed=7, size=1.0, L=7.0, h0=0.15,
                              links="units"):
    """
    Raw vs latent correlation across a synthetic depth sweep, at ONE grain.

    Synthetic on purpose: the question is about the FORM of the observable, so
    it must not depend on the entropy table that 5.13 called into question.

    `size` WAS HARDCODED AT 1.0 AND IS NOW AN ARGUMENT. That hardcoding is the
    defect 5.33, the 2026-08-04 archive and paper 3's closing list all name: with
    the grain pinned, this routine cannot see the grain switch that 5.32 showed
    is a second cause of the falling correlation, and it cannot test the
    companion prediction §6.3 draws from the switch. The default is left at 1.0
    so that every number this file has already printed is reproduced exactly;
    check_p5_across_grains sweeps it, check_p5_grain_switch lets the reader
    choose, and check_m5a_switch_lowers_time tests the companion prediction.

    `links` NAMES A SECOND THING THE HARDCODING HID, and the default preserves
    the existing number rather than quietly correcting it. This routine counts
    L/size UNITS, while model.cost.word_accuracy counts L/size - 1 LINKS -- "a
    single unit needs no concatenation and so cannot fail this way", its own
    docstring says. At size = 1.0 that is 7 against 6, so the synthetic sweep has
    been charging one link too many all along. Nothing downstream reads the
    magnitude, only the direction of the fall, and the direction is identical
    under both counts; but the two conventions are not the same model and the
    difference is invisible while size is pinned. Pass links="links" for the
    convention model.cost actually implements.
    """
    sig = _p5_readers(n, seed)
    n_units = L / size
    n_eff = n_units if links == "units" else max(0.0, n_units - 1.0)
    rows = []
    for H in P5_H_SWEEP:
        raw, lat = [], []
        for s in sig:
            eps = 1.0 - math.exp(-s * (H + h0))
            log_acc = n_eff * math.log(max(1e-300, 1.0 - eps))
            raw.append(math.exp(log_acc))
            lat.append(log_acc)
        rows.append((H, _pearson(sig, raw), _pearson(sig, lat),
                     sum(raw) / len(raw)))
    return rows


def check_p5_across_grains(n=4000, seed=7, sizes=P5_SIZE_SWEEP, L=7.0,
                           h0=0.15, links="links", accuracy_fn=None):
    """
    The same conjecture across the WHOLE grain range, which is what the pinned
    version could not do.

    Returns one row per grain size:
        {"size", "n_links", "raw": [...], "lat": [...], "fall", "falls"}
    where raw and lat run over P5_H_SWEEP, `fall` is the end-to-end drop in
    |corr(sigma, accuracy)| and `falls` is p5_series_falls on the raw column.

    WHAT IT ADDS BEYOND A SECOND NUMBER. Floor truncation is a claim about the
    curvature of exp(), and the curvature that matters is the curvature of
    accuracy = exp(-n*sigma*(H+h0)) in sigma, whose scale is set by n as much as
    by H. So the conjecture makes a prediction ACROSS grains that the pinned
    routine could not state: a coarser grain has fewer links, so less curvature
    at the same depth, so its correlation stays nearer -1 and its fall is
    SMALLER. A sweep that finds the fall independent of the grain would be
    reporting that the mechanism is not curvature.

    accuracy_fn is the sabotage hook, with the same contract as in
    check_p5_on_real_languages: it takes (n_links, sigma, H, h0) and returns
    accuracy. check_p5_across_grains_can_fail passes a linear one.
    """
    sig = _p5_readers(n, seed)
    if accuracy_fn is None:
        def accuracy_fn(nl, s, H, hh):
            return math.exp(nl * math.log(max(1e-300,
                                              math.exp(-s * (H + hh)))))
    out = []
    for size in sizes:
        n_units = L / size
        nl = n_units if links == "units" else max(0.0, n_units - 1.0)
        raws, lats = [], []
        for H in P5_H_SWEEP:
            raw = [accuracy_fn(nl, s, H, h0) for s in sig]
            lat = [math.log(max(1e-300, a)) for a in raw]
            raws.append(abs(_pearson(sig, raw)))
            lats.append(abs(_pearson(sig, lat)))
        out.append({"size": size, "n_links": nl, "raw": raws, "lat": lats,
                    "fall": raws[0] - raws[-1],
                    "falls": p5_series_falls(raws)})
    return out


def check_p5_across_grains_can_fail(**kw):
    """The sabotage for check_p5_across_grains: an accuracy LINEAR in the link
    count has no saturating nonlinearity, so no grain in the range may show a
    fall. A check that still reports falls under this is measuring something
    other than truncation."""
    def linear_accuracy(nl, s, H, h0):
        return max(0.0, 1.0 - 0.02 * s * nl * (H + h0))
    rows = check_p5_across_grains(accuracy_fn=linear_accuracy, **kw)
    return not any(r["falls"] for r in rows), rows


def p5_switch_severity(f_i, A_i, f_j, A_j):
    """The exact severity at which grain j overtakes grain i, or None.

    Costs are affine in severity, C_g = f_g + sigma*A_g with
    f_g = H_g + lambda*N_g, so the crossing is a single division and needs no
    search: sigma_0 = (f_j - f_i) / (A_i - A_j), valid when A_i > A_j (the
    coarser grain is the flatter one) and the crossing is at a positive
    severity.
    """
    if A_i <= A_j:
        return None
    s = (f_j - f_i) / (A_i - A_j)
    return s if s > 0 else None


def check_p5_grain_switch(n=4000, seed=7, L=7.0, h0=0.15,
                          fine=(1.0, 0.9), coarse=(3.5, 1.1),
                          switch_at=0.15, floor=None):
    """
    §6.3's explanation, tested with NO floor anywhere and the grain free.

    Each rung is (size, H). The reader takes the cheaper rung under
    C = f_g + sigma*max(0, L/size - 1), exactly the model's rule; accuracy is
    computed in full precision with nothing clipped, so if a positive
    severity/accuracy correlation appears, no floor produced it.

    `switch_at` PLACES THE CROSSING RATHER THAN LETTING IT LAND WHEREVER THE
    STORAGE PRICES PUT IT. Costs are affine in severity, so the crossing is
    sigma_0 = (f_j - f_i)/(A_i - A_j), and inverting that for f_j is one line.
    Placing it matters because the first version of this routine chose round
    inventories, the crossing landed at severity 0.82, only 1.1% of a lognormal
    population sat past it, and the as-run and pinned correlations agreed to four
    decimals -- a null that said nothing about the mechanism and everything about
    where the switch fell. What the severity/accuracy correlation does is a
    function of how much of the population is past the switch, so that is the
    quantity to sweep, not an incidental consequence of a stipulated N.

    Returns the as-run and pinned correlations, the switch severity, the share of
    readers past it, and the jumps in log accuracy and decode time there.

    `floor` optionally censors accuracy from below, which separates "truncation
    is sufficient" from "truncation is necessary": the reversal must survive
    floor=None.
    """
    sig = _p5_readers(n, seed)
    (sz_i, H_i), (sz_j, H_j) = fine, coarse
    A_i, A_j = max(0.0, L / sz_i - 1.0), max(0.0, L / sz_j - 1.0)
    f_i = H_i
    s0 = float(switch_at)
    f_j = f_i + s0 * (A_i - A_j)

    def acc(nl, s, H):
        return math.exp(-nl * s * (H + h0))

    def censor(a):
        return a if (floor is None or a >= floor) else floor

    asrun, pinned = [], []
    for s in sig:
        take_j = (f_j + s * A_j) < (f_i + s * A_i)
        asrun.append(censor(acc(A_j, s, H_j) if take_j else acc(A_i, s, H_i)))
        pinned.append(censor(acc(A_i, s, H_i)))
    past = sum(1 for s in sig if s > s0) / len(sig)
    la_i, la_j = -A_i * s0 * (H_i + h0), -A_j * s0 * (H_j + h0)
    t_i = (L / sz_i) * (1.0 + s0 * (H_i + h0))
    t_j = (L / sz_j) * (1.0 + s0 * (H_j + h0))
    return {"switch_sigma": s0, "share_past_switch": past,
            "corr_as_run": _pearson(sig, asrun),
            "corr_pinned": _pearson(sig, pinned),
            "d_log_accuracy": la_j - la_i, "d_decode_time": t_j - t_i,
            "floor": floor}


def m5a_time_identity_residual(grain, sigma, L, h0=0.05, sigma_r=None):
    """decode_time - (n - log(accuracy)), which §6.3 asserts is zero.

    It is not, and the residual has a closed form. With n = L/size,
    A = max(0, n-1) and K = sigma*H + sigma_r*h0:

        decode_time = n*(1 + K)          -- charged per UNIT
        log accuracy = -A*K = -(n-1)*K   -- charged per LINK

    so decode_time - (n - log accuracy) = n + nK - n - (n-1)K = K, exactly.
    The invariant §6.3 uses is therefore off by K = sigma*H + sigma_r*h0, and the
    difference is not a rounding artefact: it is one link's worth of cost, the
    same off-by-one the pinned check_p5_floor_truncation could not see.
    """
    s_r = sigma if sigma_r is None else sigma_r
    n = L / grain.size
    A = max(0.0, n - 1.0)
    K = sigma * grain.H + s_r * h0
    t = n * (1.0 + K)
    log_acc = -A * K
    return t - (n - log_acc), K


def check_m5a_switch_lowers_time(h0=None, lam=None, tau=None):
    """
    §6.3's companion prediction, tested on the real ladder for the first time.

    THE CLAIM. "Any coarsening switch that raises accuracy must simultaneously
    lower decode time", asserted from the invariant time = n - log(accuracy).

    WHAT THE INVARIANT ACTUALLY IS. time = n - log(accuracy) + K, with
    K = sigma*H_g + sigma_r*h0 -- see m5a_time_identity_residual. So at a switch
    from grain i to a coarser grain j,

        Delta time = (n_j - n_i) - Delta log(accuracy) + (K_j - K_i)

    The first term is negative because coarsening means fewer units; the second
    is negative when the switch raises accuracy; the third is POSITIVE whenever
    the coarser rung is more ambiguous per unit -- which the measurement says
    happens in eight of the twelve orthographies. The prediction is therefore a
    CONDITIONAL and not an identity, and its condition is

        sigma*(H_j - H_i) <= (n_i - n_j) + Delta log(accuracy).

    Returns (rows, all_hold) with one row per ordered grain pair per language at
    the exact severity where the switch happens.
    """
    from model import cost as C
    from model.languages import all_languages
    h0 = C.H0_DEFAULT if h0 is None else h0
    lam = C.LAMBDA_DEFAULT if lam is None else lam
    tau = C.TAU_DEFAULT if tau is None else tau
    rows = []
    for lang in all_languages():
        for gi in lang.grains:
            for gj in lang.grains:
                if gi is gj:
                    continue
                A_i = C.assembly_penalty(gi.size, lang.L)
                A_j = C.assembly_penalty(gj.size, lang.L)
                f_i = C.ambiguity(gi, lang.L) + lam * gi.N
                f_j = C.ambiguity(gj, lang.L) + lam * gj.N
                s0 = p5_switch_severity(f_i, A_i, f_j, A_j)
                if s0 is None:
                    continue
                if f_i + s0 * A_i > tau:
                    continue            # the switch is past affordability
                n_i, n_j = lang.L / gi.size, lang.L / gj.size
                K_i = s0 * gi.H + s0 * h0
                K_j = s0 * gj.H + s0 * h0
                d_log = (-A_j * K_j) - (-A_i * K_i)
                d_time = n_j * (1 + K_j) - n_i * (1 + K_i)
                # How far this crossing sits from breaking the prediction,
                # expressed in the units the condition is actually about. The
                # rearranged slack, (n_i - n_j) + d_log - (K_j - K_i), is
                # identically -d_decode_time and so is not a second piece of
                # information; the informative quantity is how much MORE
                # per-unit ambiguity the coarser rung would need before decode
                # time stopped dropping. Solve n_j*(1 + s0*(H_j + h0)) =
                # n_i*(1 + s0*(H_i + h0)) for H_j.
                if n_j > 0 and s0 > 0:
                    H_break = ((n_i * (1 + s0 * (gi.H + h0)) / n_j - 1) / s0
                               - h0)
                else:
                    H_break = float("inf")
                rows.append({
                    "lang": lang.name, "from": gi.name, "to": gj.name,
                    "sigma": s0, "coarsens": n_j < n_i,
                    "d_log_accuracy": d_log, "d_decode_time": d_time,
                    "K_gap": K_j - K_i,
                    "H_to": gj.H, "H_break": H_break,
                    "break_factor": (H_break / gj.H if gj.H > 0
                                     else float("inf")),
                    "holds": (not (n_j < n_i and d_log > 0)) or d_time < 0,
                })
    relevant = [r for r in rows if r["coarsens"] and r["d_log_accuracy"] > 0]
    return rows, all(r["holds"] for r in relevant), relevant


def check_m5a_can_fail():
    """
    Demonstrate that check_m5a_switch_lowers_time is capable of failing, which
    settles whether the prediction is a theorem or a contingent fact.

    The condition derived above fails when the coarser rung is enough MORE
    ambiguous per unit that K_j - K_i outweighs the unit saving. Nothing in the
    model forbids that -- per-unit H rises with grain size in eight of the twelve
    measured orthographies -- so a synthetic ladder can be built where a
    coarsening switch raises accuracy AND raises decode time. If no such ladder
    exists, the prediction is forced; if one does, it is conditional and holds on
    the real table as a fact about the table.

    Returns (fired, example) where `fired` is True when a counterexample to the
    unconditional reading exists.
    """
    L, h0, lam, tau = 7.0, 0.05, 2e-4, 1e9
    best = None
    for H_i in (0.3, 0.6, 0.9):
        for mult in (2.0, 3.0, 4.0, 5.0, 6.0):
            H_j = H_i * mult
            for sz_j in (2.0, 2.4, 3.0, 3.5):
                A_i = max(0.0, L / 1.0 - 1.0)
                A_j = max(0.0, L / sz_j - 1.0)
                n_i, n_j = L / 1.0, L / sz_j
                # place the switch by choosing N_j so the costs cross at s0
                for s0 in (1.0, 1.5, 2.0, 2.5, 3.0):
                    f_i = H_i + lam * 500
                    f_j = f_i + s0 * (A_i - A_j)
                    if f_j <= 0:
                        continue
                    K_i, K_j = s0 * (H_i + h0), s0 * (H_j + h0)
                    d_log = (-A_j * K_j) - (-A_i * K_i)
                    d_time = n_j * (1 + K_j) - n_i * (1 + K_i)
                    if n_j < n_i and d_log > 0 and d_time > 0:
                        cand = {"H_fine": H_i, "H_coarse": H_j,
                                "size_coarse": sz_j, "sigma": s0,
                                "d_log_accuracy": d_log,
                                "d_decode_time": d_time,
                                "H_coarse_needed": H_j}
                        if best is None or cand["H_coarse"] < best["H_coarse"]:
                            best = cand
    return best is not None, best


def _pearson(xs, ys):
    n = len(xs)
    mx, my = sum(xs) / n, sum(ys) / n
    num = sum((a - mx) * (b - my) for a, b in zip(xs, ys))
    dx = sum((a - mx) ** 2 for a in xs) ** 0.5
    dy = sum((b - my) ** 2 for b in ys) ** 0.5
    return num / (dx * dy) if dx and dy else float("nan")


# =============================================================================
# P6. The Germanic orthographies lose their syllable rung to morphology
# =============================================================================
#
# HISTORY, KEPT BECAUSE THE CLAIM HAS NOW CHANGED TWICE. P6 was first stated as
# "English is the only one of nine languages whose syllable rung is never
# chosen", over a two-rung ladder (phoneme, syllable) plus the word grain. That
# was true of the table as it then stood, and its own caption named the gap:
# "nothing about morphemes ... If a morpheme grain sits on the hull, the ladder
# has three steps after all and one of them is morphological."
#
# pipeline/run_morphs.py measured that rung. The answer changed the proposition,
# and the printed check below detected its own obsolescence because it computes
# what it prints rather than asserting it. The restated version -- English,
# German and Dutch -- then made a prediction about three languages not in the
# table, and pipeline/run_germanic_test.py tested it with criteria committed
# before their rows existed.
#
# STATEMENT, as it now stands. With a morpheme grain in the ladder, at the
# adopted Morfessor alpha:
#
#   (a) The morpheme rung is USED by every language in the table -- it is
#       optimal somewhere in the (lambda, sigma) box for all of them.
#   (b) The six Germanic orthographies (English, German, Dutch, Danish,
#       Swedish, Norwegian) never use their SYLLABLE rung. The six
#       Romance and Finno-Ugric ones still do. No exceptions either way.
#
# STATUS: **theorem given the measurements, at one alpha AND at one sampling of
# the sub-word range.** Two qualifiers, added by 5.18 and 5.21 respectively, and
# the second is the more serious.
#
# 5.21 traced a DENSE sub-word frontier with a second segmenter, and against all
# of it at once -- rather than against three named rungs -- the lose-set is no
# longer a family: it gains Finnish and Spanish. "Never optimal" is a statement
# about the competitor set, and the competitor set is how finely we chose to
# sample a continuum. See check_p6_against_dense_frontier, which computes it.
#
# What survives the dense sampling is narrower and older than the family claim:
# ENGLISH is the only language that loses both NAMED middle rungs -- neither
# syllable nor morpheme is optimal anywhere once the sub-word range is dense.
# "No usable middle rung at all" is FALSE and was the wording here until
# 2026-08-01: under the frontier English's optimal set is {bpe, phoneme, word},
# so it does have a middle rung and that rung is a sub-word grain. Every one of
# the twelve has one. The claim is about the named ladder, not about whether a
# middle grain exists.
# That is P6's ORIGINAL statement, which 5.17 discarded as an artefact of a
# two-rung table. It was an artefact of a two-rung table; it is also true against
# an eight-point frontier, and those are different facts. The first version could
# not tell them apart and this one can. The morpheme grain depends on Morfessor's
# corpus weight, which is that segmenter's own lambda -- see
# pipeline/morphs.py -- and the clean family split occurs at ONE of the five
# alphas in the grid. At 0.8 it gains Spanish (7); at 0.6 it loses German and
# Dutch AND gains Spanish, giving {Danish, English, Norwegian, Spanish,
# Swedish} (5) -- the 'gains Spanish' half was omitted here until 2026-08-01;
# at 0.4 it is English and Finnish. Per language over the alphas where a
# morpheme rung exists at all: English 4/4, the Nordic three 3/5, German and
# Dutch 2/5, Spanish 2/5, Finnish 1/5.
#
# So (b) as a FAMILY claim is a description of one setting. What is alpha-robust
# is the original observation: English, and English alone, loses its syllable
# rung wherever it could. The earlier version of this comment asserted that
# English's alpha-stability meant "the Germanic result does not depend on the
# segmentation"; that inference was wrong and is corrected here rather than
# deleted, because it is the same shape as this file's stale-caption failures --
# a check performed on one case and quoted as covering the general one.
#
# WHY THE GERMANIC SPLIT IS NOT A SURPRISE, and why that matters less than it
# did. Germanic morphology is concatenative and productive, so morphs are
# numerous, reusable, and roughly syllable-sized -- they crowd the syllable rung
# out of the hull by occupying the same region of the (N, H) plane more cheaply.
# In the Romance and Finno-Ugric languages the syllable survives because their
# syllable inventories are small and their H_syllable is low. A model that had
# to be told this would be fitting; this one produces it from two measured
# columns. But an explanation that also has to explain why Spanish joins at one
# alpha and German leaves at another is doing less work than it looks.
#
# WHAT IS STILL PROTECTED. English is the one language transcribed from CMUdict
# rather than espeak-ng, so the comparison that carries (b) for English is
# untouched by the phonemiser artefact of 5.13-5.15. The other five are espeak
# languages and their inclusion is weaker evidence than English's -- though
# 5.18 checked all of them against Schmalz et al. (2026) and four of the six sit
# BELOW the CMUdict control, so "weaker" here does not mean "inflated".


def check_p6_dominated_grains(lam_lo=None, lam_hi=None, n_lam=241,
                              sigma_hi=2.4, n_sigma=121):
    """
    For each language, which grains are optimal somewhere in the (lambda, sigma)
    box. A grain that appears nowhere is never chosen by any reader at any
    memory price.
    """
    import math
    import os
    import sys
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from model.cost import lambda_sweep_box
    from model.languages import all_languages
    # Defaults come from the one accessor rather than from bare literals in the
    # signature, so the box cannot drift between here and run_duality.py, and
    # the headline/sensitivity choice is made in ONE place (cost.LAMBDA_BOX_MODE).
    _lo, _hi = lambda_sweep_box()
    if lam_lo is None:
        lam_lo = math.log10(_lo)
    if lam_hi is None:
        lam_hi = math.log10(_hi)
    out = {}
    for lang in all_languages(include_japanese=False):
        gs = [(g.name, g.H, g.N, g.size) for g in lang.grains]
        seen = set()
        for i in range(n_lam):
            # A single-point sweep is a legitimate call -- it asks "which grains are
            # never optimal AT THIS lambda" -- and the interpolation used to divide by
            # (n_lam - 1), so n_lam = 1 raised ZeroDivisionError. Found 2026-08-25 when
            # run_lambda_floor.py made exactly that call. Both axes carried the bug.
            lam = 10 ** (lam_lo if n_lam == 1
                         else lam_lo + (lam_hi - lam_lo) * i / (n_lam - 1))
            for j in range(n_sigma):
                sig = 0.0 if n_sigma == 1 else sigma_hi * j / (n_sigma - 1)
                costs = [(h + lam * N + sig * max(0.0, lang.L / sz - 1.0), n)
                         for n, h, N, sz in gs]
                seen.add(min(costs)[1])
        out[lang.name] = (sorted(seen),
                          sorted(n for n, _h, _N, _s in gs if n not in seen))
    return out


def check_p6_counterexample():
    """
    Counterexample search for P6. Added 2026-08-05; P6 was the only proposition
    in this file without one, against the file's own stated standard.

    WHAT COULD FALSIFY P6, and it is not what the other searches look for. P6 is
    not a universal claim over random cost functions like P2, P3 and P7 -- it is
    a statement about twelve measured languages, so a random search has nothing
    to quantify over. What it CAN be wrong about is its instrument.
    `check_p6_dominated_grains` decides "never optimal" by sweeping a 241 x 121
    LATTICE of (lambda, sigma). A lattice can only ever fail to find a point. If
    a grain is argmin on a region thinner than the grid spacing, the sweep calls
    it never optimal and P6's lose-set is a sampling artefact.

    So the counterexample is: a grain the lattice excludes and exact optimisation
    admits. `pipeline/run_duality.py` decides reachability exactly, by 2-D LP
    feasibility over the same box -- no sampling, so it cannot miss a sliver.
    Disagreement is the counterexample.

    Returns (ok, counterexamples). See check_p6_search_can_fail for the
    demonstration that this returns False when there is something to find.
    """
    import os
    import sys
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from model.languages import all_languages
    from pipeline.run_duality import classify

    lattice = check_p6_dominated_grains()
    cx = []
    for lang in all_languages(include_japanese=False):
        used_lat = sorted(lattice[lang.name][0])
        exact = classify(lang)
        used_exact = sorted(g for g, r in exact.items() if r["verdict"] == "used")
        if used_lat != used_exact:
            cx.append({"language": lang.name, "lattice": used_lat,
                       "exact": used_exact,
                       "missed": sorted(set(used_exact) - set(used_lat))})
    return (not cx), cx


def check_p6_search_can_fail(sliver=1e-9):
    """
    Demonstrate that check_p6_counterexample returns False when a grain is
    optimal only on a region the lattice cannot resolve.

    Built by construction rather than found: three grains placed so that the
    middle one is argmin on a lambda interval of width `sliver`, far narrower
    than the sweep's spacing. The lattice must miss it and the exact test must
    not. If this ever returns True the counterexample search has stopped being
    able to fail, which is the failure mode this file keeps finding in itself.
    """
    import math
    from model.cost import lambda_sweep_box
    from model.languages import Grain, Language
    from pipeline.run_duality import classify

    # Derived from the CURRENT box, not from the wide one's log bounds. This
    # demo hardcoded -6.0 and 8.0 until 2026-08-06; when the headline box
    # narrowed to lambda's admissible band the sliver landed outside it,
    # the exact test could not see it either, and the demo failed for a reason
    # that had nothing to do with what it demonstrates. A can-fail check has to
    # follow the thing it is checking.
    _lo, _hi = lambda_sweep_box()
    _l0, _span = math.log10(_lo), math.log10(_hi) - math.log10(_lo)

    # Two anchors and a middle grain that beats both only in a hairline band of
    # lambda. All three share A, so sigma cannot separate them and the whole
    # question is one-dimensional -- which makes the width exactly controllable.
    # Placed HALFWAY between two lattice points in log-lambda. Centring it on a
    # lattice point instead made the first version of this demo return False
    # with "the lattice happened to land on the sliver" -- the sweep found the
    # grain, so nothing was demonstrated. A can-fail demo that the instrument
    # accidentally passes is worth as little as a check that cannot fail.
    lam0 = 10 ** (_l0 + _span * 180.5 / 240)
    n_lo, n_mid, n_hi = 1000, 2000, 3000
    h_hi = 0.0
    h_mid = h_hi + lam0 * (n_hi - n_mid) - 0.5 * sliver * (n_hi - n_mid)
    h_lo = h_mid + lam0 * (n_mid - n_lo) + 0.5 * sliver * (n_mid - n_lo)
    L = 4.0
    toy = Language(
        name="Toy", L=L,
        grains=[Grain("lo", h_lo, n_lo, size=L),
                Grain("mid", h_mid, n_mid, size=L),
                Grain("hi", h_hi, n_hi, size=L)],
    )
    exact = classify(toy)
    if exact["mid"]["verdict"] != "used":
        return False, "the exact test cannot see the sliver either"

    gs = [(g.name, g.H, g.N, g.size) for g in toy.grains]
    seen = set()
    for i in range(241):
        lam = 10 ** (_l0 + _span * i / 240)
        for j in range(121):
            sig = 2.4 * j / 120
            seen.add(min((h + lam * N + sig * max(0.0, L / sz - 1.0), n)
                         for n, h, N, sz in gs)[1])
    if "mid" in seen:
        return False, "the lattice happened to land on the sliver"
    return True, None


# =============================================================================

# =============================================================================
# P7. A zero-assembly grain makes a language immune to the reader
# =============================================================================
#
# FOUND, not designed. the project notes computed the Japanese rungs and the
# dissociation passed -- and passed for a reason nobody had written down: past
# a low sigma the Japanese argmin is the kanji-word grain, whose assembly
# penalty is zero, so sigma leaves the cost function and Japanese never crosses
# tau at ANY sigma. That looked like a fact about Japanese. It is not.
#
# STATEMENT. Let g0 be any grain with A(g0) = 0. Then for every sigma >= 0
#
#     min_g C(g, sigma)  <=  C(g0, sigma)  =  H_g0 + lambda*N_g0
#
# and the right-hand side does not contain sigma. Therefore
#
#   (a) min_g C is bounded above by a constant, uniformly in sigma;
#   (b) if H_g0 + lambda*N_g0 <= tau, the language NEVER manifests, at any
#       sigma whatsoever, and sigma* is undefined rather than large;
#   (c) so for a language to be able to disable ANY reader, every one of its
#       zero-assembly grains must satisfy  lambda*N_g0 > tau - H_g0.
#
# STATUS: **theorem**, and a one-line one. A(g0) = 0 kills the sigma term; a
# minimum is at most any particular member. The content is not the proof, it is
# what (c) turns out to say once you notice that EVERY language in this project
# has a zero-assembly grain -- the whole-word rung, by construction, since
# size = L there.
#
# COROLLARY, AND IT IS UNCOMFORTABLE. Whether a reader can fail in a language
# is decided by lambda*N_word against tau ALONE. H_g plays no part in it. The
# entire entropy table -- every alignment, every espeak diagnosis, the
# phonemiser artefact, the Portuguese inversion, the whole of piece 2 -- is
# SILENT on the question "can this orthography disable a reader". Depth decides
# WHICH grain is chosen below the crossover, and how fast reading is, and it
# does not decide WHETHER failure is possible.
#
# That is not a bug in the arithmetic; it is what this cost function says. It
# should be said out loud rather than discovered by a reviewer, because the
# project's framing -- orthography as "an amplifier and a threshold" -- reads as
# though depth controlled the threshold, and in this model it does not.
#
# WHAT IT DOES TO LAMBDA, WHICH IS THE USEFUL PART. cost.py already pins lambda
# between two inequalities. They are exactly (c) applied twice: once to English,
# which must NOT be able to memorise its lexicon, and once to Japanese, which
# MUST be able to recombine its characters. Until 5.19 the Japanese side used a
# hand-entered N = 2,136. Measured, it is 5,855, and the upper bound moves with
# it -- see check_p7_lambda_band, which computes the band rather than quoting it.
#
# GRAIN-SET INDEPENDENT, like P2 and for a related reason. The theorem needs
# ONE grain with A(g) = 0; adding grains cannot remove it, and no non-degenerate
# frontier point has A = 0 (an earlier note's frontier is excluded above units-per-word
# 1.05 precisely so that a "sub-word" rung which has collapsed into the whole
# word cannot masquerade as a cheaper word grain). So the cap, and the
# lambda band it forces, are unaffected by how finely the sub-word range is
# sampled.
#
# HOW IT INTERACTS WITH REACHABILITY, reported and NOT adopted. Under
# k_g = exp(-kappa*sigma*N_g) a large-inventory grain becomes unusable as sigma
# rises, so the zero-assembly escape closes and sigma re-enters. Reachability
# therefore repairs this degeneracy, which is a THIRD independent argument for
# it, arrived at from a direction unrelated to the two in 5.7-5.8. The
# configuration fork is the author's; this is one more thing on the reachability
# side of it, and it is recorded rather than acted on.


def check_p7_sigma_immunity(trials=6000, seed=101, cost_fn=None):
    """
    Counterexample search for P7, rewritten 2026-08-01 because the previous one
    COULD NOT FAIL.

    WHAT WAS WRONG. The old search set `sizes[-1] = L`, manufacturing a
    zero-assembly grain, then filtered on `H[-1] + lam*N[-1] <= tau`, then
    asked whether `min_g C > tau`. The min ranges over a set containing that
    grain, whose cost is sigma-free and was just asserted to be <= tau. The
    predicate is therefore UNSATISFIABLE: instrumented over the shipped seed,
    11,414 trials survive the filter, 913,120 sigma-evaluations, and
    max(min_g C - tau) = -0.001023 -- a supremum of exactly zero, approached
    and never crossed. Worse than P3's vacuous search, which at least needed a
    coincidence to stay silent; this one is refuted by one line of algebra.

    It also re-implemented the cost arithmetic inline and never imported
    `model.cost`, so no change to the executed model could reach it.

    WHAT THIS ONE DOES DIFFERENTLY, per the repair named in the project notes:
      1. It calls `cost.assembly_penalty`, `cost.ambiguity` and
         `cost.best_grain` -- the functions the drivers execute. A change to the
         cost function's FORM now propagates here, which is the only thing about
         P7 that can actually be false: the inequality itself is
         `min <= element`, an identity.
      2. The premise is DETECTED, not manufactured. Grain sizes are drawn
         freely; a zero-assembly grain exists only when the draw happens to
         produce one, and affordability is evaluated with `cost.ambiguity` so
         the ambiguity mode is respected rather than assumed away.
      3. `cost_fn` lets a caller inject a deliberately broken cost, which is how
         `check_p7_search_can_fail` demonstrates that this returns False when it
         should. A check not shown to fail is not a check.
    """
    from model.cost import (Grain, Language, LAMBDA_DEFAULT, ambiguity,
                            assembly_penalty, best_grain)
    del LAMBDA_DEFAULT
    rng = random.Random(seed)
    tested = 0
    for _ in range(trials):
        k = rng.randint(2, 6)
        L = rng.uniform(3.0, 12.0)
        lam = 10 ** rng.uniform(-6.0, -1.0)
        tau = rng.uniform(0.5, 10.0)
        grains = [Grain(f"g{i}", rng.uniform(0.0, 4.0),
                        10 ** rng.uniform(1.0, 5.0),
                        rng.uniform(1.0, 14.0)) for i in range(k)]
        lang = Language("random", grains, L=L)
        zero = [g for g in grains if assembly_penalty(g.size, L) <= 0.0]
        if not zero:
            continue                       # premise absent -- not manufactured
        if not any(ambiguity(g, L) + lam * g.N <= tau for g in zero):
            continue                       # premise present but unaffordable
        tested += 1
        for step in range(80):
            sigma = step * 0.1
            c = (cost_fn(lang, sigma, lam) if cost_fn
                 else best_grain(lang, sigma, lam)[1])
            if c > tau:
                return False, dict(sigma=sigma, tau=tau, lam=lam, L=L,
                                   grains=[(g.H, g.N, g.size) for g in grains])
    if tested == 0:
        return False, dict(error="no trial satisfied the premise -- the search "
                                 "space no longer reaches P7's hypothesis, so "
                                 "a pass here would mean nothing")
    return True, None


def check_p7_search_can_fail():
    """
    Demonstrate that check_p7_sigma_immunity returns False on a broken cost.

    This is the step the old search never had, and its absence is why a
    tautology sat in the file certifying a theorem for months. A cost function
    that charges sigma even at a zero-assembly grain violates P7's conclusion,
    and the search must say so.
    """
    from model.cost import ambiguity

    def broken(lang, sigma, lam):
        # sigma charged unconditionally -- no zero-assembly escape
        return min(ambiguity(g, lang.L) + lam * g.N + sigma
                   for g in lang.grains)

    ok, _cx = check_p7_sigma_immunity(cost_fn=broken)
    return (not ok)


def check_p7_lambda_band(tau=None):
    """
    The lambda band that (c) forces, computed from the table rather than quoted.

    Two constraints, both instances of P7(c):
      lower  English must NOT afford its whole-word rung   lambda > (tau-H)/N
      upper  Japanese MUST afford its kanji-word rung      lambda < (tau-H)/N

    Returns (lo, hi, detail). The Japanese numbers were hand-entered until 5.19,
    so the historical band is returned alongside for comparison -- the point of
    measuring was supposed to be that it moves this, and it does.
    """
    import os
    import sys
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from model.cost import TAU_DEFAULT
    from model.languages import all_languages
    tau = TAU_DEFAULT if tau is None else tau

    langs = {l.name: l for l in all_languages()}
    en, jp = langs.get("English"), langs.get("Japanese")
    if en is None or jp is None:
        return None, None, {}

    ew = en.grain("word")
    jw = jp.grain("kanji-word")
    lo = (tau - ew.H) / ew.N                       # English must exceed this
    hi = (tau - jw.H) / jw.N                       # Japanese must stay below it
    # What the band was when the Japanese rung was hand-entered.
    old_hi = (tau - 0.0) / 2136
    return lo, hi, {
        "en_N": ew.N, "en_H": ew.H, "jp_N": jw.N, "jp_H": jw.H,
        "old_hi": old_hi, "tau": tau,
    }


def check_p7_which_languages(tau=None, lam=None):
    """
    Which languages the model CANNOT disable at the adopted parameters.

    Returns {name: (immune, ceiling)} where ceiling is min over zero-assembly
    grains of H + lambda*N -- the value min_g C can never exceed.
    """
    import os
    import sys
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from model.cost import LAMBDA_DEFAULT, TAU_DEFAULT
    from model.languages import all_languages
    tau = TAU_DEFAULT if tau is None else tau
    lam = LAMBDA_DEFAULT if lam is None else lam

    out = {}
    for l in all_languages():
        # Relative tolerance, not absolute. A grain whose size IS the mean word
        # length is zero-assembly by construction, and asking for exact
        # equality made that depend on how many decimals a data file happened
        # to carry.
        zero = [g for g in l.grains
                if max(0.0, l.L / g.size - 1.0) <= 1e-6]
        if not zero:
            out[l.name] = (False, None)
            continue
        ceiling = min(g.H + lam * g.N for g in zero)
        out[l.name] = (ceiling <= tau, ceiling)
    return out


def check_p6_at_admissible_lambda(npts=241, nsig=121, smax=2.4):
    """
    P6's lose-set restricted to the lambda values the model itself permits.

    WHY THIS EXISTS. P6(b) -- "exactly the six Germanic orthographies never use
    their syllable rung, no exceptions either way" -- is computed over a box
    spanning lambda in [1e-6, 1e2]. That lower edge appears in five files and is
    justified nowhere. P7 gives the model its own floor on lambda (5e-5, from
    the requirement that English cannot afford its lexicon), and the adopted
    value is 2e-4.

    Hungarian's syllable rung is optimal somewhere only for lambda <= 2.148e-5
    -- 2.3x below P7's floor and 9.3x below the adopted value. So on any
    lambda the model admits, Hungarian joins the lose-set and it is SEVEN, not
    a family.

    Returns {"wide": set, "band": set, "adopted": set}.
    """
    from model.cost import LAMBDA_DEFAULT, LAMBDA_SWEEP_BOX, best_grain
    from model.languages import all_languages

    lo, hi, _d = check_p7_lambda_band()
    boxes = {"wide": LAMBDA_SWEEP_BOX, "band": (lo, hi),
             "adopted": (LAMBDA_DEFAULT, LAMBDA_DEFAULT)}
    out = {}
    for name, (a, b) in boxes.items():
        lost = set()
        for lang in all_languages(include_japanese=False):
            if not any(g.name == "syllable" for g in lang.grains):
                continue
            ever = False
            for i in range(npts):
                lam = a if a == b else a * ((b / a) ** (i / (npts - 1)))
                for j in range(nsig):
                    if best_grain(lang, smax * j / (nsig - 1),
                                  lam)[0].name == "syllable":
                        ever = True
                        break
                if ever or a == b:
                    break
            if not ever:
                lost.add(lang.name)
        out[name] = lost
    return out


def check_p6_against_dense_frontier():
    """
    {language: set of grain names optimal somewhere}, with the whole BPE
    frontier competing rather than the three named rungs.

    Returns {} when data/bpe_frontier.tsv has not been built. Degenerate
    frontier points -- where the segmenter has stopped segmenting, so the
    "sub-word" rung is the whole-word rung of the measured lexicon -- are
    excluded, since including them prices the word grain at the lexicon size
    instead of the stipulated adult vocabulary.
    """
    import os
    import sys
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from model.languages import all_languages
    from pipeline.run_bpe import _optimal_set_full_frontier, load_frontier

    rows = load_frontier()
    if not rows:
        return {}
    by = {}
    for r in rows:
        if r["units_per_word"] > 1.05:
            by.setdefault(r["name"], []).append(r)
    out = {}
    for lang in all_languages(include_japanese=False):
        fr = by.get(lang.name)
        if fr:
            out[lang.name] = _optimal_set_full_frontier(lang, fr)
    return out


# =============================================================================
# P8. What the model can say about SPEED is bounded, and the bound is too small
# =============================================================================
#
# FOUND by scoring layer 2 against Seymour et al.'s reading times and
# then asking the question a rank correlation cannot: not "does the model order
# the languages correctly" but "can it put them as far apart as they are".
#
# THE INTUITION FIRST. Reading time in this model is a count times a slowdown:
# how many units a word breaks into, each slowed by ambiguity. Both factors are
# bounded across the languages this project measures -- words are 6.8 to 7.5
# graphemes everywhere, and ambiguity cannot be charged at a severity that
# would make the deepest language unreadable. Two bounded factors multiply to a
# bounded ratio. Children's reading times are not bounded that way: Seymour's
# fastest and slowest groups differ by 7.34x.
#
# STATEMENT. Fix lambda, tau and h0. For a set of languages L, let
#
#     R(sigma)  =  max over l,g affordable  T(g, sigma, L_l)
#                  ----------------------------------------
#                  min over l,g affordable  T(g, sigma, L_l)
#
# where T(g, sigma, L) = (L/size(g)) * (1 + sigma*H_g + sigma*h0) and
# "affordable" means C(g, sigma) <= tau. Let S be the set of severities at which
# EVERY language in L has at least one affordable grain -- the severities at
# which the comparison is even defined, since a reader with no affordable grain
# is not reading. Then the model's expressible spread is
#
#     R*  =  sup over sigma in S  R(sigma)
#
# and no grain-choice rule whatever can produce a spread above R*, because R
# maximises over every affordable grain rather than the chosen one.
#
# STATUS: **theorem** for the bound (a supremum over a superset bounds any
# selection from it), **measurement** for the comparison against 7.34x. The
# theorem is trivial. Its content is the number it returns.
#
# WHAT IT RETURNS, on the eleven orthographies Seymour and this pipeline share:
#
#     lambda      R*        observed
#     5.00e-05    7.78x     7.34x     <- EXCLUDED point, see below
#     1.00e-04    3.98x     7.34x
#     2.00e-04    3.72x     7.34x     <- the adopted value
#     3.19e-04    3.50x     7.34x
#
# So at every lambda strictly inside P7's admissible band, the model cannot put
# the fastest and slowest orthography as far apart as Grade 1 children put them
# -- not with a better grain rule, not at a better severity, not by any means
# available to it.
#
# AND THE ONE ROW THAT CLEARS IS NOT A ROW OF THE BAND (added 2026-08-25).
# P7's lower constraint is written as a STRICT inequality -- English must NOT
# afford its whole-word rung, lambda > (tau - H_w)/N_w -- so lambda = tau/V =
# 5e-5 is excluded, not marginal. R* is DISCONTINUOUS across it, because every
# language's word rung costs exactly lambda*V = tau there and one switch throws
# for all of them at once: measured, R* = 7.777x at the floor and 3.975x at
# lambda*(1 + 2e-8). Over a 60-point grid on the open band R* is FLAT at 3.975x
# from 5.45e-5 to 1.26e-4 and falls after, so its maximum on the range the model
# admits is 3.975x -- a shortfall of 1.85x against 7.34x, with no admissible
# lambda doing better.
#
# THAT KILLS THE "PRESSURE TOWARD THE FLOOR" READING, which the overview drew
# from the four rows above. Lowering lambda from the adopted 2e-4 buys spread
# only down to about 1.26e-4 and then buys nothing at all; the behavioural
# pressure the table shows is "lambda at or below ~1.3e-4", not "lambda toward
# the floor", and the floor itself is unreachable. Reported here rather than
# left to be inferred from four points that happen to look like a curve.
#
# WHY LAMBDA AND NOT SIGMA IS THE LEVER, which is the part worth keeping. The
# spread comes from the RANGE OF AFFORDABLE GRAINS, not from ambiguity: lower
# lambda makes coarse, low-unit-count grains affordable in the shallow
# languages, and a coarse grain is fast because n is small. Charging ambiguity
# harder cannot substitute, because the severity at which the deepest language
# stops being readable caps sigma from above. Speed in this model is bought with
# grains, and grains are priced by lambda.
#
# THE COMPANION MEASUREMENT, and it is the worse of the two. Across the same
# band the model's rank correlation with observed speed runs from -0.655 to
# +0.655 -- it changes SIGN with lambda and sigma, both free. A wrong sign is a
# missing term. An undetermined sign is not a prediction at all, and no fluency
# claim can be quoted from this model until something fixes it.

# THE INDIVIDUAL-TO-GROUP BRIDGE IS A SEPARATE ASSUMPTION, and it was missing
# (added 2026-09-17, third-pass adversarial review finding P3-F, verified).
# R(sigma) is a ratio at ONE COMMON SEVERITY, and R* is its supremum over such
# severities. That bounds the spread between two MATCHED readers. Seymour's
# 7.34x is a ratio of national GROUP MEANS, and carrying a pointwise bound to a
# ratio of means needs a coupling assumption.
#
#   LEMMA (what makes it legitimate). If Y_A(s) <= R * Y_B(s) for every severity
#   s, and both groups' severities are drawn from the SAME distribution F, then
#   E_F[Y_A] <= R * E_F[Y_B]. The bound survives averaging because both sides are
#   averaged against the same weights.
#
#   COUNTEREXAMPLE (what happens without it). Let both languages share one
#   response function, Y(0) = 1 and Y(1) = M. Their matched-severity ratio is
#   exactly 1 at every severity, so ANY pointwise bound R >= 1 holds. Put all of
#   group A's mass at severity 1 and all of group B's at severity 0: the observed
#   ratio of group means is M, which is arbitrary. No finite pointwise bound
#   constrains unmatched group means. The failure is not a loose bound; it is the
#   wrong kind of bound for the quantity.
#
# WHAT THIS DOES AND DOES NOT CHANGE. The theorem is untouched: R* still bounds
# every matched-severity, grain-selecting comparison the model can make. What is
# now conditional is the empirical verdict -- "the model cannot put the languages
# as far apart as Grade 1 children do" -- which requires that the national
# samples share a latent severity distribution, or some other restriction strong
# enough to control the mixture. model/prevalence.py does assume ONE shared
# lognormal reader population across languages, so the assumption is available in
# this project and consistent with its other layers; it had simply never been
# stated where P8 is used. Seymour, Aro & Erskine (2003), Br J Psychol 94:143-174,
# doi:10.1348/000712603321661859, compare 13 orthographies and do not establish
# it. Quote P8's shortfall WITH the premise named, or quote it as a matched-reader
# result only.

P8_STATUS = ("theorem for the bound; measurement for the comparison; "
             "group-mean reading conditional on a shared latent severity law")


def check_p8_spread_bound(lams=(5e-5, 1e-4, 2e-4, 3.19e-4), tau=None, h0=None):
    """
    R* against the observed spread, per lambda. Returns
    {lambda: (expressible, observed)} on the languages Seymour and this
    pipeline share.
    """
    import sys
    import os
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from pipeline.run_fluency import max_expressible_spread, observed
    from model.languages import all_languages

    obs = observed()
    langs = [l for l in all_languages() if l.name in obs]
    R = max(obs.values()) / min(obs.values())
    return {lam: (max_expressible_spread(langs, lam, tau=tau, h0=h0), R)
            for lam in lams}


def check_p8_admissible_band(npts=60):
    """
    R* across P7's admissible band, and what happens at its floor.

    WHY THIS WAS ADDED (2026-08-25). P8's four-row table invites a reading of
    R*(lambda) as a smooth decline from 7.78x at 5e-5 to 3.50x at 3.19e-4, in
    which a lambda a little above the floor would still nearly reach the observed
    spread. It does not. P7's lower constraint is a STRICT inequality --
    "English must NOT afford its whole-word rung", lambda > (tau - H_w)/N_w --
    so lambda = tau/V = 5e-5 is EXCLUDED from the band, and R* is discontinuous
    exactly there: every language's whole-word rung is affordable at lambda*V
    = tau and unaffordable at anything above it, one switch for all of them at
    once. R* falls from 7.78x to 3.98x across that single point.

    Returns a dict. The verdict to quote is the one on the OPEN band, because
    that is the range the model admits; the floor value is reported so the
    discontinuity is visible, not so it can carry a conclusion.

    WHAT IT DOES NOT COVER. `npts` evenly spaced points on the open band, so a
    spike narrower than (hi - lo)/npts would be invisible; tau and h0 are held
    at their adopted values here and are swept in check_p9_dichotomy instead;
    the languages are the eleven Seymour and this pipeline share, and no other
    outcome measure is considered.
    """
    import os
    import sys
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from model.cost import lambda_sweep_box
    from model.languages import all_languages
    from pipeline.run_fluency import max_expressible_spread, observed

    obs = observed()
    langs = [l for l in all_languages() if l.name in obs]
    R = max(obs.values()) / min(obs.values())
    lo, hi = lambda_sweep_box()
    grid = [lo + (hi - lo) * i / npts for i in range(1, npts + 1)]
    vals = [(lam, max_expressible_spread(langs, lam)) for lam in grid]
    best = max(v for _lam, v in vals)
    flat = [lam for lam, v in vals if abs(v - best) < 1e-9]
    return {
        "observed": R,
        "floor": lo,
        "at_floor": max_expressible_spread(langs, lo),
        "just_above_floor": max_expressible_spread(langs, lo * (1 + 2e-8)),
        "open_band_max": best,
        "open_band_min": min(v for _lam, v in vals),
        "argmax_lo": min(flat), "argmax_hi": max(flat),
        "argmax_points": len(flat), "npts": npts,
        "shortfall_at_best": R / best,
        "band": (lo, hi),
    }


def check_p8_can_fail():
    """
    The bound must be capable of CLEARING the observed spread, or the check is
    vacuous and would "confirm" the model's failure on any data whatever.

    CORRECTED 2026-08-25, and the correction is the finding. The demonstration
    used to be "it clears at lambda = 5e-5, so the comparison discriminates".
    That point is EXCLUDED by the strict inequality P7's own floor is stated
    with, so the demonstration was performed where the model says no reader
    lives -- and R* is discontinuous there, so it does not even certify the
    neighbourhood. Inside the open band R* never exceeds 3.975x against an
    observed 7.34x, so no admissible lambda clears the bar.

    A demonstration that the check CAN clear it therefore has to come from
    somewhere other than lambda, and one already exists: check_p9_can_fail
    gives one language a synthetic 20,000-word lexicon and reaches 7.78x at
    lambda = 6e-5, which IS inside the band. That is what makes the shortfall a
    fact about the measured word rungs rather than about how R* is computed.

    Returns (cleared_somewhere_admissible, detail).
    """
    band = check_p8_admissible_band()
    ok, r, r_obs = check_p9_can_fail()
    lo, hi = band["band"]
    return ok, {
        "route": "synthetic 20k word lexicon at lambda = 6e-5, inside the band",
        "reached": r, "observed": r_obs,
        "lambda_route_fails": band["open_band_max"] < band["observed"],
        "open_band_max": band["open_band_max"],
        "excluded_floor_value": band["at_floor"],
        "band": (lo, hi),
    }


# =============================================================================
# P9. The whole-word rung is one shared switch, so P7 and P8 cannot both be
#     satisfied -- at any lambda, any swept tau, and any h0
# =============================================================================
#
# FOUND 2026-08-25, by asking the question P8's table leaves one row short of:
# it shows R* reaching the observed spread "at the band's floor", 5e-5 -- but
# the floor is the OPEN end of P7's band (English must NOT afford its word
# rung, a strict inequality), so "reaches it at the floor" means "reaches it
# only at a lambda the model already excludes". Nobody had checked whether any
# ADMISSIBLE lambda reaches it. None does, and the reason is structural.
#
# THE INTUITION FIRST. The model gives every alphabetic language the SAME
# whole-word rung: zero ambiguity (H_w = 0), zero assembly (A_w = 0), and one
# shared lexicon size (N_w = ADULT_VOCAB = 40,000 -- languages.py says "order
# of magnitude only"). A zero-assembly, zero-entropy grain costs exactly
# lambda*V, independent of the reader and of the language. So affordability of
# the whole-word route is a single switch thrown for all twelve languages at
# once, at lambda = tau/V. P7 needs that switch OFF (an affordable word rung
# makes a language sigma-immune, and English dyslexia exists). The observed
# fluency spread needs it ON: the fast end of Seymour's 7.34x is a reader on a
# whole-word route (at the floor the expressible minimum is Danish reading
# whole words at ~1.0 time units; one step above it, the fastest legal grain
# is a morpheme rung at ~2.0). One switch, two constraints, opposite signs.
#
# STATEMENT. In the four-rung model with a shared word-rung (H_w = 0,
# N_w = V, A_w = 0) for every alphabetic language:
#
#   (i)  If lambda <= tau/V, then min_g C(g, sigma) <= lambda*V <= tau for
#        every sigma, so NO alphabetic reader ever manifests: predicted
#        prevalence is identically zero in all twelve languages.
#   (ii) If lambda > tau/V, then no alphabetic word rung is affordable at any
#        sigma, and the expressible fluency spread R* (P8) is bounded by its
#        word-rung-free value -- measured at 3.98x against Seymour's observed
#        7.34x (tau = 2.0, h0 = 0.05), and short of it at every tau in
#        run_prevalence's sweep (3.85-4.65x across tau in [1.5, 4]) and every
#        h0 in [0, 0.2].
#
# So there is NO lambda at which the model both permits alphabetic dyslexia
# and expresses the observed Grade-1 fluency spread. The adopted value's
# 1.97x shortfall (P8) is not a tuning miss; it is a corollary.
#
# STATUS: **theorem for the dichotomy** ((i) is two lines from P7's argument;
# (ii)'s bound R*(lambda) non-increasing in lambda is immediate, since raising
# lambda only shrinks every affordable set); **measurement for the shortfall**
# (the 3.98x depends on the entropy table, tau and h0 -- hence the sweeps).
#
# PROOF of (i). The word rung has A_w = 0 and H_w = 0, so C(word, sigma) =
# lambda*V for every sigma. min_g C <= lambda*V <= tau, and "manifests" is
# min_g C > tau. This is P7's sigma-immunity argument with one addition: the
# premise holds for EVERY alphabetic language simultaneously, because the rung
# is a shared idealisation rather than a measurement. []
#
# PROOF of (ii), the structural half. For lambda > tau/V, C(word, sigma) =
# lambda*V > tau at every sigma, so word rungs are outside every affordable
# set; R* maximises over affordable grains only, and shrinking the feasible
# set cannot raise a max or lower a min, so R*(lambda) <= R*(tau/V + 0), the
# word-rung-free supremum. That number is a measurement, not a theorem. []
#
# WHAT IT DOES NOT SAY, and this is the precise statement of what is missing.
# The dichotomy is a fact about the SHARED-V idealisation, not about the
# functional form: check_p9_can_fail gives one language a smaller lexicon
# (V' = 20,000, synthetic) and a window opens immediately -- lambda in
# (tau/40000, tau/20000) has that language reading whole words while English
# remains disable-able, and R* back at 7.78x >= 7.34x. So the model COULD
# express both facts if word rungs carried per-language measured (H_w, N_w)
# the way Japanese's kanji-word rung already does (H = 0.1327, N = 5,855,
# measured in 5.19 -- which is exactly why Japanese escapes the dichotomy).
# Measuring per-language word-lexicon sizes is a data task, not a derivation;
# whether to take it is the author's call, since it changes ADULT_VOCAB's role
# (prohibition 1).
#
# CONNECTION TO THE LITERATURE. The two constraints are Seymour, Aro &
# Erskine (2003) Table 5 (the 7.34x familiar-word speed spread, P8's outcome)
# and the existence of dyslexia in English orthography at all (piece 1's
# prevalence sources). Psycholinguistic grain size theory (Ziegler & Goswami
# 2005) asserts qualitatively what (ii) quantifies: cross-linguistic speed
# differences ride on the availability of large-unit recognition, not on
# per-unit ambiguity -- here that availability is priced by lambda alone.

# NO NUMBER IN THIS STRING, deliberately, since 2026-08-25. It used to read
# "(3.98x < 7.34x, robust across swept tau and h0)". 3.98x is R* at lambda =
# 1e-4 in ONE cell; the sweep this status is about peaks at 4.69x, and quoting
# the smaller figure states the shortfall as larger than the sweep's own worst
# case supports. The peak is computed and printed by main() instead, so it
# cannot go stale the way this string did.
P9_STATUS = ("theorem for the dichotomy; measurement for the shortfall "
             "(peak expressible spread vs observed, printed below)")


def check_p9_dichotomy(taus=(1.5, 2.0, 3.0, 4.0), h0s=(0.0, 0.05, 0.2),
                       eps=1e-6):
    """
    Verify the premise and both halves, at every swept tau and h0.

    Returns (ok, detail). ok is True iff (a) every alphabetic language's word
    rung is exactly (H=0, N=V, A=0) -- the shared-switch premise; (b) at
    lambda = tau/V no language manifests at any probed sigma (immunity, half
    (i)); (c) at lambda = tau/V * (1+eps) the expressible spread falls short
    of the observed 7.34x for every (tau, h0) in the sweep (half (ii)).
    A single (tau, h0) cell reaching the observed spread falsifies (ii).
    """
    import os
    import sys
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from model.cost import manifests
    from model.languages import all_languages, ADULT_VOCAB
    from pipeline.run_fluency import max_expressible_spread, observed

    obs = observed()
    langs = [l for l in all_languages() if l.name in obs]
    R_obs = max(obs.values()) / min(obs.values())
    V = ADULT_VOCAB

    # (a) the shared-switch premise, checked rather than assumed.
    for l in all_languages():
        w = [g for g in l.grains if g.name == "word"]
        if not w:
            continue
        g = w[0]
        if not (g.H == 0.0 and g.N == V and l.L / g.size <= 1.0 + 1e-9):
            return False, {"premise_broken_by": (l.name, g.H, g.N)}

    detail = {"V": V, "observed": R_obs, "n_langs": len(langs), "cells": {}}
    for tau in taus:
        floor = tau / V
        # (i) immunity at the floor, probed across severities.
        for l in langs:
            for sigma in (0.0, 0.5, 1.0, 2.0, 4.0):
                if manifests(l, sigma, tau, lam=floor):
                    return False, {"immunity_broken": (l.name, tau, sigma)}
        # (ii) shortfall just above the floor.
        for h0 in h0s:
            r = max_expressible_spread(langs, floor * (1 + eps),
                                       tau=tau, h0=h0)
            detail["cells"][(tau, h0)] = r
            if r >= R_obs:
                return False, detail
    return True, detail


def check_p9_can_fail():
    """
    The dichotomy must be falsifiable by breaking its premise, or the check is
    an arithmetic identity. Give ONE language a smaller word lexicon
    (V' = 20,000, synthetic -- nothing is adopted) and a window must open:
    a lambda strictly above English's floor at which R* reaches the observed
    spread. It does, at 7.78x >= 7.34x with lambda = 6e-5.
    """
    import copy
    import os
    import sys
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from model.languages import all_languages
    from pipeline.run_fluency import max_expressible_spread, observed

    obs = observed()
    langs = []
    for l in all_languages():
        if l.name not in obs:
            continue
        l2 = copy.deepcopy(l)
        if l2.name == "Danish":
            for g in l2.grains:
                if g.name == "word":
                    g.N = 20000
        langs.append(l2)
    R_obs = max(obs.values()) / min(obs.values())
    r = max_expressible_spread(langs, 6e-5)
    return r >= R_obs, r, R_obs


# =============================================================================
# P10. Once the budget origin is sigma-dependent, "disabled" is a WINDOW in
#      severity, not a threshold -- and the exit is set by a stipulated number
# =============================================================================
#
# WHY THIS PROPOSITION EXISTS. P1 says C is the Lagrangian of a constrained
# problem, so `min_g C > tau` compares a Lagrangian VALUE and inherits the
# budget origin (M, B) nobody fixed. `pipeline/run_tau_invariance.py` measured
# what that costs by sweeping the sigma-dependent half of the origin, which
# reduces to a threshold rising with severity:
#
#     min_g [C(g,sigma) - sigma*B] > tau   <=>   min_g C(g,sigma) > tau + sigma*B
#
# and concluded "the orderings tolerate a small offset". That conclusion was
# drawn from a bisection that assumes the predicate is monotone in sigma. It is
# not. Everything below is about what the predicate actually is.
#
# NOTATION. m(sigma) = min_g C(g, sigma) = min_g [f(g) + sigma*A(g)], with
# f(g) = H_g + lambda*N_g. Write d_B(sigma) = m(sigma) - tau - sigma*B, so the
# reader of a language is DISABLED at severity sigma exactly when d_B(sigma) > 0,
# and D_B = {sigma >= 0 : d_B(sigma) > 0} is the disabled set.
#
# -----------------------------------------------------------------------------
# STATEMENT (a). D_B is an interval, for every B.
#
# PROOF. m is a pointwise minimum of finitely many affine functions of sigma,
# hence concave; subtracting the affine tau + sigma*B keeps it concave. The
# strict superlevel set of a concave function is convex, and a convex subset of
# the line is an interval. []
#
# -----------------------------------------------------------------------------
# STATEMENT (b). Let A_min = min_g A(g). Then D_B is BOUNDED ABOVE if
# B > A_min, and UNBOUNDED ABOVE (given it is non-empty) if B < A_min. B > A_min
# is therefore sufficient for a bounded window and B < A_min is sufficient for
# an unbounded one; B = A_min is the knife edge, where d_B is eventually
# constant and boundedness turns on the sign of that constant.
#
# PROOF. For large sigma the minimum is attained by a grain of least assembly
# load, so d_B(sigma) = f_* + sigma*(A_min - B) - tau eventually, with
# f_* = min{f(g) : A(g) = A_min}. That is affine with slope A_min - B, which
# tends to -infinity, +infinity or the constant f_* - tau according to the three
# cases. []
#
# CONSEQUENCE, and it is the point. Every language in this repo has a whole-word
# rung with A = 0 (the word IS the grain, so nothing is assembled), so A_min = 0
# and B > 0 is enough: FOR EVERY STRICTLY POSITIVE ASSEMBLY BUDGET, the disabled
# set is a bounded window. Severity stops disabling readers past its upper end.
# That is not a numerical wobble in sigma*; it is the loss of the monotone
# reading of severity that the whole criterion rests on. "sigma*" at B > 0 is
# the LOWER end of a window and the project has been quoting it as a threshold.
#
# -----------------------------------------------------------------------------
# STATEMENT (c), closed form for the exit. If B > A_min and the least-assembly
# grain attains the minimum at the point
#
#     sigma_up = (f_* - tau) / (B - A_min),
#
# then sigma_up is exactly sup D_B. The activity proviso is SUFFICIENT, not
# decorative: the counterexample search below reports the closed form exact to
# 4.5e-13 across the trials where it holds and wrong by as much as 5.05 in
# severity units across the trials where it does not.
#
# With A_min = 0 and a word rung of (H_w, N_w) = (0, V), this is
# sigma_up = (lambda*V - tau)/B -- so the severity at which the model stops
# calling a reader disabled is fixed by the STIPULATED adult vocabulary V and
# the offset, and carries no measured orthographic quantity at all. It is the
# same stipulation P7's immunity step function turns on, arriving from the
# other side.
#
# -----------------------------------------------------------------------------
# STATEMENT (d), the primal reading tau never had. For every B,
#
#     sup_{sigma >= 0} [m(sigma) - sigma*B]
#        = min { sum_g p_g f(g) : p a distribution over grains,
#                                 sum_g p_g A(g) <= B },
#
# with both sides +infinity when no grain has A(g) <= B. Hence D_B is NON-EMPTY
# if and only if that minimum exceeds tau.
#
# PROOF. Linear-programming duality. The left side is
# max{t : t <= f(g) + sigma*(A(g) - B) for all g, sigma >= 0} in variables
# (t free, sigma >= 0); its dual is min{sum p_g f(g) : sum p_g = 1, p >= 0,
# sum p_g (A(g) - B) <= 0}. []
#
# WHAT (d) BUYS, and this is what blocking gap 0 asked for. P1's complaint is
# that tau is compared against a Lagrangian value with no primal meaning. It has
# one after all, one level up: the best value of m - sigma*B over severities is
# the value of the CONVEXIFIED primal -- the cheapest mixture of grains whose
# mean assembly load fits the budget B. So "some reader of this orthography is
# disabled" is equivalent to "no within-budget mixture of grains costs tau or
# less in H + lambda*N", which is a statement about the orthography and the
# budget with no Lagrange multiplier in it. It does NOT rescue a sigma* VALUE,
# and gap 0's ban on quoting one stands: (d) is a statement about the union over
# sigma, not about any particular sigma.
#
# STATUS: **theorem** for (a)-(d); the language-level table below is measurement.
#
# WHAT THIS BREAKS. `run_tau_invariance.sigma_critical_sloped` bisects
# `manifest` on [0, 6] after testing only the two endpoints, which is valid for
# a monotone predicate and invalid for a window. `check_p10_harness_misses`
# runs the real table and reports which languages it drops.

P10_STATUS = "theorem (a)-(d); measurement for the language table"


def _grain_points(lang, lam):
    """[(A(g), f(g))] for one language, f = H + lambda*N."""
    from model.cost import assembly_penalty
    return [(assembly_penalty(g.size, lang.L), g.H + lam * g.N)
            for g in lang.grains]


def _d_B(pts, B, tau, sigma):
    return min(f + sigma * (A - B) for A, f in pts) - tau


def _sup_shifted(pts):
    """
    (sup_{sigma>=0} min_g [f + sigma*(A - B)], argmax) as a function taking B.

    Exact, not gridded: the objective is concave piecewise linear in sigma, so
    the maximum sits at sigma = 0 or at a crossing of two of the lines.
    """
    def inner(B):
        A_min = min(A for A, _f in pts)
        if A_min > B:
            return float("inf"), None
        cands = [0.0]
        for A1, f1 in pts:
            for A2, f2 in pts:
                if abs(A1 - A2) < 1e-15:
                    continue
                s = (f2 - f1) / (A1 - A2)
                if s > 0:
                    cands.append(s)
        best, arg = -float("inf"), None
        for s in cands:
            v = min(f + s * (A - B) for A, f in pts)
            if v > best:
                best, arg = v, s
        return best, arg
    return inner


def _lp_dual(pts, B):
    """
    min{ sum p_g f(g) : sum p_g A(g) <= B, p a distribution }.

    The feasible set is a polytope cut from the simplex by ONE inequality, so
    an optimal vertex mixes at most two grains -- singletons and pairs suffice.
    """
    best = float("inf")
    for A1, f1 in pts:
        if A1 <= B + 1e-12:
            best = min(best, f1)
    for i, (A1, f1) in enumerate(pts):
        for A2, f2 in pts[i + 1:]:
            if abs(A1 - A2) < 1e-15:
                continue
            if not (min(A1, A2) <= B <= max(A1, A2)):
                continue
            t = (B - A2) / (A1 - A2)
            if -1e-12 <= t <= 1 + 1e-12:
                best = min(best, t * f1 + (1 - t) * f2)
    return best


def check_p10_window(trials=4000, seed=23, grid=4000, span=40.0):
    """
    Counterexample search for (a), (c) and (d) at once, over RANDOM cost
    functions -- not over the twelve orthographies, which occupy a sliver of
    the space and could not falsify any of the three.

    Returns a dict. Every deviation reported is a MAXIMUM over trials, never a
    mean: a median deviation of zero with one trial off by 5 is a failure, and
    this project's rule is to report the worst case.

    WHAT IT DOES NOT COVER, stated rather than left to be assumed. The grid used
    for (a) is 4000 points on [0, 40] in severity, so a window narrower than
    0.01 can be missed entirely and a gap narrower than 0.01 inside a window
    would not be seen -- (a) is proved, and this is corroboration at that
    resolution, not a proof by search. (c) and (d) are checked exactly, with no
    grid. Nothing here varies tau's own definition or the ambiguity mode.
    """
    import random as _r
    rng = _r.Random(seed)
    out = {"trials": trials, "contig_counterexample": None,
           "max_dual_dev": 0.0, "n_unbounded": 0,
           "n_closed_form_ok": 0, "max_closed_form_dev": 0.0,
           "n_closed_form_proviso_fails": 0, "max_dev_when_proviso_fails": 0.0,
           "grid": grid, "span": span}
    for _ in range(trials):
        k = rng.randint(2, 6)
        A = sorted([rng.uniform(0, 6) for _ in range(k)], reverse=True)
        if rng.random() < 0.7:
            A[-1] = 0.0                       # a zero-assembly rung, as here
        f = [rng.uniform(0, 10) for _ in range(k)]
        pts = list(zip(A, f))
        B = rng.choice([0.0, 0.05, 0.2, 0.5, 1.0, 2.0, 4.0, 7.0])
        tau = rng.uniform(0, 8)

        hits = [i for i in range(grid + 1)
                if _d_B(pts, B, tau, i * span / grid) > 0]
        if hits and hits[-1] - hits[0] + 1 != len(hits):
            out["contig_counterexample"] = (pts, B, tau)

        sup, arg = _sup_shifted(pts)(B)
        dual = _lp_dual(pts, B)
        if sup == float("inf"):
            out["n_unbounded"] += 1
            if dual != float("inf"):
                out["contig_counterexample"] = ("dual finite, primal unbounded",
                                                pts, B)
            continue
        out["max_dual_dev"] = max(out["max_dual_dev"], abs(sup - dual))

        A_min = min(A)
        f_star = min(f[i] for i in range(k) if abs(A[i] - A_min) < 1e-15)
        if not (A_min < B - 1e-12 and sup > tau):
            continue
        up = (f_star - tau) / (B - A_min)
        proviso = all(f_star + up * (A_min - B) <= fi + up * (Ai - B) + 1e-12
                      for Ai, fi in pts)
        lo, hi = arg, arg
        while _d_B(pts, B, tau, hi) > 0:
            hi = hi * 2 + 1
        for _ in range(200):
            mid = (lo + hi) / 2
            if _d_B(pts, B, tau, mid) > 0:
                lo = mid
            else:
                hi = mid
        if proviso:
            out["n_closed_form_ok"] += 1
            out["max_closed_form_dev"] = max(out["max_closed_form_dev"],
                                             abs(up - lo))
        else:
            out["n_closed_form_proviso_fails"] += 1
            out["max_dev_when_proviso_fails"] = max(
                out["max_dev_when_proviso_fails"], abs(up - lo))
    return out


def check_p10_can_fail():
    """
    (b) must be capable of reporting an UNBOUNDED window, or "the window is
    bounded" is an arithmetic identity rather than a fact about these grain
    sets. Delete the zero-assembly rung, so A_min = 0.9 > B = 0.5, and the same
    code must report unbounded.

    Returns (bounded_with_word_rung, unbounded_without_it).
    """
    with_word = [(3.0, 0.4), (0.9, 1.0), (0.0, 8.0)]
    without = [(3.0, 0.4), (0.9, 1.0)]
    B, tau = 0.5, 2.0
    a = _sup_shifted(with_word)(B)[0]
    b = _sup_shifted(without)(B)[0]
    return (a != float("inf") and a > tau), b == float("inf")


def check_p10_harness_misses(tau=None, lam=None, grid=6000, span=12.0):
    """
    The real table: for each B on run_tau_invariance's own grid, the true
    window per language, and whether that file's monotone bisection finds it.

    Returns {(B, language): (harness_value, lo, hi, verdict)} for every cell
    where the harness and the truth disagree, plus a "checked" count so the
    reader knows what the sweep covered rather than only what it flagged.

    WHAT IT DOES NOT COVER. The window ends are read off a grid of `grid` points
    on [0, span] in severity, then the closed form of (c) is used for the upper
    end where its proviso holds; a window narrower than span/grid = 0.002 is
    invisible to this, and B is only sampled at run_tau_invariance's eight grid
    values, so a B between them is not examined here.
    """
    import os as _os
    import sys as _sys
    _sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
    from model.cost import LAMBDA_DEFAULT, TAU_DEFAULT, best_grain
    from model.languages import all_languages
    from pipeline.run_tau_invariance import B_GRID, sigma_window_sloped

    tau = TAU_DEFAULT if tau is None else tau
    lam = LAMBDA_DEFAULT if lam is None else lam
    langs = all_languages(include_japanese=True)

    def legacy(lang, slope):
        """The bisection run_tau_invariance used before 2026-08-25, verbatim in
        behaviour: test sigma = 0 and sigma = 6, give up if both are False."""
        def manifest(x):
            return best_grain(lang, x, lam)[1] > tau + slope * x
        if manifest(0.0):
            return 0.0
        if not manifest(6.0):
            return None
        lo_, hi_ = 0.0, 6.0
        while hi_ - lo_ > 1e-5:
            mid = (lo_ + hi_) / 2.0
            if manifest(mid):
                hi_ = mid
            else:
                lo_ = mid
        return hi_

    bad, checked = {}, 0
    for B in B_GRID:
        for lg in langs:
            checked += 1
            pts = _grain_points(lg, lam)
            hits = [i for i in range(grid + 1)
                    if _d_B(pts, B, tau, i * span / grid) > 0]
            w = sigma_window_sloped(lg, tau, B, lam=lam)
            old_h = legacy(lg, B)
            if not hits:
                if w is not None and w[0] <= span:
                    bad[(B, lg.name)] = (None, None, None,
                                         "SHIPPED SOLVER invents a window")
                continue
            lo = hits[0] * span / grid
            hi = hits[-1] * span / grid
            if w is None:
                bad[(B, lg.name)] = (None, lo, hi,
                                     "SHIPPED SOLVER misses a live window")
            elif abs(w[0] - lo) > 2 * span / grid:
                bad[(B, lg.name)] = (w[0], lo, hi, "lower end wrong")
            if old_h is None:
                bad[(B, lg.name)] = (None, lo, hi,
                                     "LEGACY bisection reported never crossing")
    return bad, checked


def main():
    print("Propositions")
    print("=" * 74)
    print()
    print(f"P1  variational form                      STATUS: {P1_STATUS}")
    print("    C is the Lagrangian of (min H_g s.t. N_g<=M, A(g)<=B), so lambda")
    print("    and sigma are shadow prices with units. But tau is compared to a")
    print("    Lagrangian VALUE, which depends on the budget origin -- so tau is")
    print("    not a property of a reader alone. Every sigma* inherits that.")
    print()

    ok, cx = check_p2_monotone_grain()
    print(f"P2  g*(sigma) non-decreasing              STATUS: theorem")
    print(f"    counterexample search over 20000 random cost functions: "
          f"{'none found' if ok else 'FOUND -- ' + str(cx)}")
    print("    Follows from A non-increasing in grain size alone. Independent of")
    print("    every measured number, so 5.13 cannot touch it.")
    print()

    hn_ok, cx = check_p3_dominance()
    hna_ok, _ = check_p3_corrected()
    shared_ok, _ = check_p3_dominance(shared_assembly=True)
    print(f"P3  dominance => sigma* ordering          STATUS: theorem, in the")
    print(f"    CORRECTED form -- dominance must hold in (H, N, A), not (H, N).")
    print(f"    (H,N) only, independent assembly : "
          f"{'no counterexample' if hn_ok else 'COUNTEREXAMPLE -- the (H,N) form is FALSE'}")
    print(f"    (H,N,A), independent assembly    : "
          f"{'no counterexample -- corrected form holds' if hna_ok else 'COUNTEREXAMPLE'}")
    print(f"    (H,N) only, SHARED assembly      : "
          f"{'no counterexample' if shared_ok else 'COUNTEREXAMPLE'}"
          f"   <- what the search did until 2026-08-01, and why it never failed")
    if not hn_ok:
        print(f"    witness: sigma={cx['sigma']:.2f} L_A={cx['L_a']:.3f} "
              f"L_B={cx['L_b']:.3f} -- A dominates in (H,N) yet costs LESS")
        print(f"    In our own table: French dominates Spanish in (H,N) at every")
        print(f"    grain, but L_es > L_fr, and below lambda* = 8.68e-4 Spanish")
        print(f"    costs more. A sigma=0 control over all 66 pairs reverses none.")
    cross = check_p3_crossover()
    print("    Converse: non-dominated pairs reverse at lambda* = dH/dN.")
    for grain, d in cross.items():
        if d["lam_star"] is None:
            print(f"      {grain}: pt and en are dominance-ordered, no crossover")
            continue
        print(f"      {grain}: pt H={d['pt_H']:.4f} N={d['pt_N']}  "
              f"en H={d['en_H']:.4f} N={d['en_N']}")
        print(f"        lambda* = {d['lam_star']:.4e}   adopted = 2.0000e-04   "
              f"ratio = {d['lam_star'] / 2e-4:.3f}")
    # EVERYTHING BELOW IS COMPUTED. An earlier version hardcoded "6.3%" and a
    # set of syllable-grain numbers into these lines; the parse fix in
    # pipeline/corpora.py then moved lambda* by a third and the prose kept
    # asserting the old figure. That is the stale-caption failure this project
    # has now committed four times, and the fourth was in the file whose job is
    # to say what is proved.
    d = cross.get("phoneme")
    if d and d["lam_star"]:
        lam_star, lam_adopted = d["lam_star"], 2e-4
        pct = abs(lam_star / lam_adopted - 1) * 100
        c_pt = d["pt_H"] + lam_adopted * d["pt_N"]
        c_en = d["en_H"] + lam_adopted * d["en_N"]
        side = "Portuguese" if lam_star > lam_adopted else "English"
        print(f"    lambda* sits {pct:.1f}% "
              f"{'above' if lam_star > lam_adopted else 'below'} the adopted "
              f"value, so at lambda = 2e-4 the")
        print(f"    DEEPER language by total cost is {side}: "
              f"C_pt = {c_pt:.4f}, C_en = {c_en:.4f}.")
        if side == "English":
            print("    NOTE THE SPLIT. Portuguese still has the higher raw H")
            print(f"    ({d['pt_H']:.4f} vs {d['en_H']:.4f}), but English's much")
            print(f"    larger inventory ({d['en_N']} vs {d['pt_N']} chunks)")
            print("    outweighs it once inventory is priced. 'Which is deeper'")
            print("    has two different answers depending on whether you look")
            print("    at H alone or at the cost -- which is P3's whole point,")
            print("    now demonstrated on our own table rather than argued.")
    ds = cross.get("syllable")
    if ds:
        if ds["lam_star"] is None:
            print(f"    At the SYLLABLE grain English dominates outright "
                  f"(H {ds['en_H']:.4f} vs {ds['pt_H']:.4f}, "
                  f"N {ds['en_N']} vs {ds['pt_N']}), so no lambda reverses it.")
            print("    The inversion is a phoneme-grain phenomenon, consistent")
            print("    with the vowel-reduction diagnosis: reduction lives on")
            print("    single vowel letters and is absorbed by a syllable unit.")
        else:
            print(f"    At the SYLLABLE grain they ALSO cross, at lambda* = "
                  f"{ds['lam_star']:.4e}. That is new and breaks the")
            print("    phoneme-grain-only reading above.")
    print()

    p4 = check_p4_rank_reversal()
    print(f"P4  percentile criterion returns q        STATUS: {P4_STATUS}")
    print(f"    Its assumption -- phi strictly increasing, i.e. no reader")
    print(f"    reordering across orthographies -- is VIOLATED by the model,")
    print(f"    and now measured rather than conjectured:")
    print(f"      reader-pair x language-pair tests : {p4['tested']:,}")
    print(f"      rank reversals at LAYER 2 (accuracy): {p4['layer2']:,} "
          f"({100 * p4['rate']:.1f}%)")
    print(f"      rank reversals at LAYER 1 (min_g C) : {p4['layer1']:,}")
    print(f"    Layer 1 never reorders, so the reversal is NOT P2's grain")
    print(f"    switch -- it is the layer-2 accuracy discontinuity.")
    print("    Proved in population.py. Assumption: orthography transforms the")
    print("    measure monotonically WITHOUT reordering readers. This model's")
    print("    own sigma-dependence violates that, so P4 applies to the")
    print("    empirical practice being criticised, not to the model.")
    print()

    dom = check_p6_dominated_grains()
    print("P6  strictly dominated grains            STATUS: theorem (measured)")
    print(f"    {'language':<12}{'ever optimal':<28}{'never optimal'}")
    for name, (seen, unseen) in dom.items():
        print(f"    {name:<12}{', '.join(seen):<28}"
              f"{', '.join(unseen) if unseen else '-'}")
    from model.cost import LAMBDA_BOX_MODE, lambda_sweep_box
    _b = lambda_sweep_box()
    print(f"    Swept lambda over {_b[0]:.3g}..{_b[1]:.3g} "
          f"(mode={LAMBDA_BOX_MODE}) and sigma over 0..2.4.")
    p6_ok, p6_cx = check_p6_counterexample()
    can_fail, why = check_p6_search_can_fail()
    print(f"    counterexample search (exact 2-D LP vs the lattice above): "
          f"{'none found' if p6_ok else 'FOUND -- ' + str(p6_cx)}")
    print(f"    and the search can fail: "
          f"{'demonstrated' if can_fail else 'NO -- ' + str(why)}")
    print("    P6 was the only proposition here without a counterexample search")
    print("    until 2026-08-05. What it can be wrong about is its instrument: a")
    print("    lattice can only fail to find a point, so a grain optimal on a")
    print("    sliver would be reported as never optimal. The LP cannot miss one.")
    print("    Separately, run_duality.py splits 'never optimal' into DOMINATED")
    print("    and SHADOWED (nondominated but off the lower convex hull, so no")
    print("    multipliers select it at all). Counted, not asserted:")
    from pipeline.run_duality import run as _dual
    for tag, fr in (("ladder", False), ("frontier", True)):
        try:
            res = _dual(include_frontier=fr)
        except Exception:                                         # noqa: BLE001
            continue
        cnt = {}
        for rec in res.values():
            for r in rec.values():
                cnt[r["verdict"]] = cnt.get(r["verdict"], 0) + 1
        never = sum(v for k, v in cnt.items() if k != "used")
        print(f"      {tag:<9} {never:2d} never optimal = "
              f"{cnt.get('dominated', 0)} dominated + "
              f"{cnt.get('shadowed', 0)} shadowed + "
              f"{cnt.get('box-excluded', 0)} outside the swept box")
    dominated = {k: v for k, (_s, v) in dom.items() if v}
    lost_syll = sorted(k for k, v in dominated.items() if "syllable" in v)
    lost_morph = sorted(k for k, v in dominated.items() if "morpheme" in v)
    # The family set is COMPUTED from the table, not written here. It used to be
    # the literal {English, German, Dutch}, which would have reported failure
    # the moment a fourth Germanic language was added -- for the arithmetic
    # reason that the sets differ, not for any result.
    from model.languages import germanic
    GERMANIC = set(germanic(dom))
    print(f"    syllable rung never used by: "
          f"{', '.join(lost_syll) if lost_syll else 'nobody'}")
    print(f"    morpheme rung never used by: "
          f"{', '.join(lost_morph) if lost_morph else f'nobody -- all {len(dom)} use it'}")
    if set(lost_syll) == GERMANIC and not lost_morph:
        print(f"    Exactly the {len(GERMANIC)} Germanic orthographies "
              "lose the syllable,")
        print("    and every language uses the morpheme. Germanic morphology is")
        print("    concatenative and roughly syllable-sized, so morphs occupy")
        print("    the same region of the (N, H) plane more cheaply and crowd")
        print("    the syllable off the hull. The Romance and Finno-Ugric")
        print("    languages keep it because their syllable inventories are")
        print("    small and their H_syllable is low.")
        untested = [n for n in ("Danish", "Swedish", "Norwegian")
                    if n not in dom]
        if untested:
            print("    FALSIFIABLE: " + ", ".join(untested) + " should pattern")
            print("    with English. Schmalz et al. (2026) have all three.")
        else:
            print("    That prediction has now been TESTED on Danish, Swedish")
            print("    and Norwegian, and they are counted in the set above.")
            print("    See pipeline/run_germanic_test.py, whose criteria were")
            print("    committed before their rows existed.")
        # The alpha qualifier is printed HERE, inside the branch that reports a
        # clean family split, because that is the only claim it undercuts and a
        # reader who sees the split must not leave without it.
        try:
            from pipeline.run_germanic_test import alpha_bands
            bands = alpha_bands()
        except Exception:                                     # noqa: BLE001
            bands = {}
        if bands:
            clean = [a for a in bands if set(bands[a]) == GERMANIC]
            print(f"    BUT: that set appears at {len(clean)} of {len(bands)} "
                  "Morfessor alphas")
            print("    (data/germanic_test.txt). The family reading is a")
            print("    description of one setting; what survives the band is")
            print("    English alone.")
    else:
        # THIS BRANCH COULD NOT FIRE UNTIL 2026-08-01. It was written, but its
        # `else` was attached to `if dense:` thirty lines below, so the only
        # sentence in the repo that announces P6's failure printed when a DATA
        # FILE WAS MISSING and stayed silent when the proposition broke. Fifth
        # check in this repo that could not fail; see the project notes.
        print(f"    NOT the clean Germanic split. Lost-syllable set is")
        print(f"    {sorted(lost_syll)}, which is not {sorted(GERMANIC)}, or some")
        print(f"    language fails to use the morpheme rung ({lost_morph}).")
        print("    Whatever is written in prose about a family split needs")
        print("    rewriting against this.")

    adm = check_p6_at_admissible_lambda()
    print()
    print("    LAMBDA-BOX DEPENDENCE. The split above is computed over")
    print("    The WIDE box [1e-6, 1e2] is now a sensitivity check, not the")
    print("    headline: its lower edge sits ~50x below P7's own floor on")
    print("    lambda, so it sweeps where the model says no reader lives.")
    for k, box in (("wide  [1e-6, 1e2]", "wide"),
                   ("P7 band", "band"), ("adopted 2e-4", "adopted")):
        st = adm[box]
        print(f"      {k:<20} lose-set n={len(st)}  "
              f"{'exactly Germanic' if st == GERMANIC else 'NOT a family: ' + str(sorted(st))}")
    print("    Hungarian's syllable rung is optimal only for lambda <= 2.148e-5,")
    print("    2.3x below P7's own floor on lambda. At every lambda the model")
    print("    admits, the lose-set is SEVEN and the family reading is false.")
    print()
    # AND the competitor set itself is a choice. 5.21 traced a dense sub-word
    # frontier; against all of it at once, rather than against one sub-word
    # point, the lose-set is no longer a family. Printed here because P6's
    # "never optimal" is a statement about what a grain was compared WITH.
    try:
        dense = check_p6_against_dense_frontier()
    except Exception:                                         # noqa: BLE001
        dense = None
    if dense:
        syl = sorted(n for n, u in dense.items() if "syllable" not in u)
        mor = sorted(n for n, u in dense.items() if "morpheme" not in u)
        both = sorted(n for n, u in dense.items()
                      if "syllable" not in u and "morpheme" not in u)
        print()
        print("    AGAINST A DENSE SUB-WORD FRONTIER (5.21, run_bpe.py D4),")
        print("    rather than against three named rungs:")
        print(f"      syllable rung optimal nowhere: {len(syl)} of {len(dense)}"
              f" -- {', '.join(syl)}")
        print(f"      morpheme rung optimal nowhere: {len(mor)} of {len(dense)}"
              f" -- {', '.join(mor) if mor else 'nobody'}")
        print(f"      BOTH middle rungs gone: "
              f"{', '.join(both) if both else 'nobody'}")
        if set(syl) != GERMANIC:
            print("    So the family reading does NOT survive a denser sampling")
            print("    of the sub-word range: the set gains languages outside")
            print("    the family. 'Never optimal' is a claim about the")
            print("    competitor set, and the competitor set is how finely we")
            print("    chose to sample a continuum.")
        if len(both) == 1:
            print(f"    What DOES survive is narrower and older: {both[0]} is the")
            print("    only language that loses both NAMED middle rungs once the")
            print("    sub-word range is sampled densely. It still has a sub-word")
            print("    grain on the hull, as every language does -- which is P6's")
            print("    ORIGINAL claim, now tested against a frontier instead of")
            print("    a two-rung table.")
    else:
        print("    (dense sub-word frontier unavailable -- run "
              "pipeline/run_bpe.py to compare against it)")
    print()

    rows = check_p5_floor_truncation()
    ok7, cx7 = check_p7_sigma_immunity()
    which = check_p7_which_languages()
    lo, hi, d = check_p7_lambda_band()
    print("P7  zero-assembly grain -> sigma-immunity  STATUS: theorem")
    print(f"    counterexample search over random cost functions: "
          f"{'none found' if ok7 else 'FOUND -- ' + str(cx7)}")
    print(f"    ...and that search is DEMONSTRATED to fail on a broken cost: "
          f"{check_p7_search_can_fail()}")
    print("    (the previous search could not fail -- it manufactured the")
    print("     zero-assembly grain it then filtered on, making the predicate")
    print("     unsatisfiable, and never imported model.cost at all)")
    print("    STEP FUNCTION IN A STIPULATED NUMBER: the immune set is")
    print("    {Japanese} only while ADULT_VOCAB > tau/lambda = 10,000.")
    print("    At V <= 10,000 every language is immune and the model predicts")
    print("    no dyslexia anywhere. V = 40,000 is stipulated, 4x above that.")
    immune = sorted(n for n, (i, _c) in which.items() if i)
    print(f"    cannot be disabled at the adopted parameters, at ANY sigma: "
          f"{', '.join(immune) if immune else 'nobody'}")
    for n in immune:
        print(f"      {n}: min_g C is capped at {which[n][1]:.3f} against "
              f"tau, because its")
        print("      whole-word rung has A = 0 and sigma cannot reach it.")
    print("    Every other language is held back only by the PRICE of its")
    print("    word rung, not by its entropy: H plays no part in whether")
    print("    failure is possible, only in which grain is chosen below the")
    print("    crossover. The entropy table is silent on 'can this")
    print("    orthography disable a reader'.")
    if lo is not None:
        print(f"    lambda band forced by this: ({lo:.3g}, {hi:.3g}).")
        print(f"    It was ({lo:.3g}, {d['old_hi']:.3g}) when the Japanese rung "
              f"was hand-entered")
        print(f"    at N = 2136; measured N = {d['jp_N']:,} narrows it "
              f"{(d['old_hi'] - lo) / (hi - lo):.1f}x, and moves the")
        print(f"    adopted 2e-4 from {100 * (2e-4 - lo) / (d['old_hi'] - lo):.0f}%"
              f" to {100 * (2e-4 - lo) / (hi - lo):.0f}% of the way up it.")
    print()

    print("P5  accuracy correlation falls with H     STATUS: theorem (convexity)")
    print(f"    {'H':>6}{'corr raw':>12}{'corr latent':>14}{'mean acc':>11}")
    for H, r_raw, r_lat, macc in rows:
        print(f"    {H:>6.2f}{r_raw:>12.3f}{r_lat:>14.3f}{macc:>11.4f}")
    raws = [abs(r) for _h, r, _l, _m in rows]
    lats = [abs(l) for _h, _r, l, _m in rows]
    raw_falls = raws[-1] < raws[0]
    lat_holds = lats[-1] >= lats[0] - 1e-9
    print()
    print("    The latent column is -1.000 at every H BY CONSTRUCTION -- log")
    print("    accuracy is exactly linear in sigma -- and that is the proof, not")
    print("    a corroboration. The sigma-dependence is deterministic and of")
    print("    constant strength at every depth; the only thing changing is the")
    print("    convexity of exp(), so the fall in the raw column has no other")
    print("    available cause.")
    if raw_falls and lat_holds:
        print()
        print("    CONSEQUENCE. The model does not contradict Ziegler et al. on")
        print("    accuracy. It predicts that their OBSERVABLE turns over at high")
        print("    depth while the underlying dependence does not -- a claim")
        print("    about measurement, and a testable one: the turnover should")
        print("    appear in raw accuracy and vanish under a floor-corrected")
        print("    transform of the same data.")
        print()
        print("    THE CATCH, and piece 3 must state it. Ziegler's languages are")
        print("    NOT in the regime where this bites -- their deepest is French,")
        print("    and their accuracy weights rise across the whole range. To")
        print("    rescue the model this way is to claim their five orthographies")
        print("    sit past the turnover, which their own rising weights deny.")
        print("    So this explains the model's behaviour without excusing it.")
    else:
        print()
        print("    NOT REPRODUCED. The fall in the population layer comes from")
        print("    somewhere else -- grain switching or the reachability mixture")
        print("    -- and needs its own diagnosis.")
    print(f"P8  fluency spread bound                  STATUS: {P8_STATUS}")
    _p8 = check_p8_spread_bound()
    _obs = list(_p8.values())[0][1]
    _bd = check_p8_admissible_band()
    print(f"    observed spread across 11 orthographies: {_obs:.2f}x")
    for _lam, (_exp, _o) in sorted(_p8.items()):
        _v = "reaches it" if _exp >= _o else f"short by {_o / _exp:.2f}x"
        _x = "   <- EXCLUDED by P7's strict floor" if _lam <= _bd["floor"] else ""
        print(f"    lambda {_lam:.2e}: model can express {_exp:.2f}x -- {_v}{_x}")
    print("    THE CLEARING ROW IS NOT IN THE BAND, and R* jumps across it.")
    print(f"      P7 floor (excluded, lambda > tau/V): {_bd['floor']:.3e}")
    print(f"      R* AT the floor                    : {_bd['at_floor']:.3f}x")
    print(f"      R* at the floor times (1 + 2e-8)   : "
          f"{_bd['just_above_floor']:.3f}x")
    print(f"      max R* over the OPEN band ({_bd['npts']} points): "
          f"{_bd['open_band_max']:.3f}x, flat from")
    print(f"        {_bd['argmax_lo']:.3e} to {_bd['argmax_hi']:.3e} "
          f"({_bd['argmax_points']} of {_bd['npts']} points), falling after")
    print(f"      shortfall at the BEST admissible lambda: "
          f"{_bd['shortfall_at_best']:.2f}x")
    print("      So the verdict on the defensible range is a uniform failure,")
    print("      and 'the data push lambda toward the floor' is wrong: lowering")
    print("      lambda buys spread only down to ~1.3e-4 and nothing below it.")
    _cf, _det = check_p8_can_fail()
    print(f"    check can clear the bar (not vacuous): "
          f"{'yes' if _cf else 'NO -- the comparison proves nothing'}, "
          f"at {_det['reached']:.2f}x")
    print(f"      by the route {_det['route']} --")
    print("      NOT by lambda, which cannot clear it anywhere admissible.")
    print("    Speed is bought with grains and grains are priced by lambda, so")
    print("    the lever is lambda, not sigma: the severity at which the deepest")
    print("    orthography stops being readable caps sigma from above.")
    print()

    print(f"P9  P7/P8 incompatibility                 STATUS: {P9_STATUS}")
    _ok, _d = check_p9_dichotomy()
    if _ok:
        _worst = max(_d["cells"].values())
        print(f"    dichotomy holds: below tau/V all {_d['n_langs']} orthographies are")
        print(f"    sigma-immune; above it the expressible spread peaks at")
        print(f"    {_worst:.2f}x against the observed {_d['observed']:.2f}x, "
              f"across every swept (tau, h0)")
    else:
        print(f"    BROKEN: {_d}")
    _cf, _r, _ro = check_p9_can_fail()
    print(f"    check can fail (one synthetic 20k lexicon opens a window): "
          f"{'yes, ' + format(_r, '.2f') + 'x' if _cf else 'NO -- vacuous'}")
    print("    The missing ingredient is named, not vague: per-language measured")
    print("    (H_w, N_w) word rungs, the way Japanese's kanji-word rung already")
    print("    is -- which is exactly why Japanese escapes the dichotomy.")
    print()

    print(f"P10 disabled set is a WINDOW in sigma    STATUS: {P10_STATUS}")
    w = check_p10_window()
    print(f"    counterexample search over {w['trials']:,} random cost functions:")
    print(f"      (a) disabled set contiguous     : "
          f"{'no counterexample' if w['contig_counterexample'] is None else 'FOUND -- ' + str(w['contig_counterexample'])}")
    print(f"      (d) max |sup - LP dual|         : {w['max_dual_dev']:.2e}"
          f"   over {w['trials'] - w['n_unbounded']:,} bounded trials")
    print(f"      (c) max error of the closed form: "
          f"{w['max_closed_form_dev']:.2e} over {w['n_closed_form_ok']:,} trials")
    print(f"          where its activity proviso HOLDS, and "
          f"{w['max_dev_when_proviso_fails']:.2f} over the")
    print(f"          {w['n_closed_form_proviso_fails']:,} where it does not -- "
          f"so the proviso is load-bearing,")
    print("          not decoration. Maxima, not medians.")
    print(f"      (a) resolution withheld         : {w['grid']:,} points on "
          f"[0, {w['span']:g}], so a window")
    print(f"          narrower than {w['span'] / w['grid']:.3f} in sigma is invisible to the search.")
    bounded, unbounded = check_p10_can_fail()
    print(f"    and (b) can report UNBOUNDED, so 'bounded' is not an identity: "
          f"{'yes' if (bounded and unbounded) else 'NO -- vacuous'}")
    print("    Every orthography here has a whole-word rung with A = 0, so A_min")
    print("    = 0 and ANY B > 0 closes the window from above. Past its upper")
    print("    end the model stops calling the reader disabled -- severity")
    print("    ceases to be monotone, which is what the criterion assumed.")
    bad, checked = check_p10_harness_misses()
    print(f"    run_tau_invariance audited over {checked} (B, language) cells,")
    print("    shipped solver AND the bisection it replaced on 2026-08-25:")
    legacy = {k: v for k, v in bad.items() if v[3].startswith("LEGACY")}
    ship = {k: v for k, v in bad.items() if not v[3].startswith("LEGACY")}
    print(f"      shipped sigma_window_sloped, cells it gets wrong: {len(ship)}"
          + ("" if not ship else "  <- REGRESSION"))
    for (B, name), (h, lo, hi, v) in sorted(ship.items()):
        print(f"        B={B:<5g} {name:<12} {v}  true [{lo}, {hi}] got {h}")
    print(f"      the LEGACY bisection, cells it reported as never crossing")
    print(f"      although a window is live: {len(legacy)}")
    for (B, name), (_h, lo, hi, _v) in sorted(legacy.items()):
        print(f"        B={B:<5g} {name:<12} disabled on sigma in "
              f"[{lo:.3f}, {hi:.3f}]")
    print("    That is a regression guard in both directions: the legacy count")
    print("    must stay non-zero or this proposition has nothing to be about,")
    print("    and the shipped count must stay zero.")
    print("    It is also why the file's 'at B >= 1.2 nobody manifests' was an")
    print("    artefact of bisecting a non-monotone predicate, now retracted.")
    print("    WHAT THAT AUDIT DID NOT SEE: it reads window ends off a grid on")
    print("    [0, 12] in sigma, so at B <= 0.4 the upper end lies past 12 and")
    print("    was not examined -- the closed form of (c) supplies it instead:")
    from model.cost import LAMBDA_DEFAULT as _lam, TAU_DEFAULT as _tau
    from model.languages import all_languages as _all
    from pipeline.run_tau_invariance import B_GRID as _BG
    _exit, _empty = {}, {}
    for _lg in _all(include_japanese=True):
        _pts = _grain_points(_lg, _lam)
        _Amin = min(a for a, _f in _pts)
        _fs = min(f for a, f in _pts if a == _Amin)
        if _fs <= _tau:
            _empty[_lg.name] = _fs
            continue
        _exit.setdefault(round(_fs, 6), []).append(_lg.name)
    for _fs, _names in sorted(_exit.items()):
        print(f"      f* = H_w + lambda*N_w = {_fs:.4f} for {len(_names)} "
              f"orthographies; A_min = 0, so")
        print("      sigma_up = (f* - tau)/B, the SAME for all of them:")
        print("        " + "   ".join(
            f"B={_B:g}: {(_fs - _tau) / _B:.2f}" for _B in _BG if _B > 0))
    for _n, _fs in sorted(_empty.items()):
        print(f"      {_n}: f* = {_fs:.4f} <= tau = {_tau:g}, so the window is "
              f"EMPTY at every B --")
        print("      never disabled, which is P7's immunity arriving from (d).")
    print("    Not one measured orthographic quantity appears in that exit")
    print("    severity: it is the stipulated V = 40,000 and tau alone.")
    print()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
