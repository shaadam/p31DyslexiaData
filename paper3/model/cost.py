"""
The P31 rate-distortion model of reading cost.

Two layers, deliberately kept separate.

LAYER 1 -- the cost/threshold model (the headline).
    C(g, sigma) = H_g + lambda * N_g + sigma * A(g)
    A(g)        = max(0, L/g - 1)          links to assemble; 0 for whole words
    manifest    <=>  min_g C(g, sigma) > tau
A reader picks the grain that minimises cost; dyslexia is manifest when even the
best available grain costs more than the reader can afford. Orthography enters
only through (H_g, N_g), the deficit only through sigma -- which is what lets the
same sigma be silent in one language and disabling in another.

LAYER 2 -- the probabilistic decode (what earns the framework its keep).
    eps(sigma, H) = 1 - exp(-sigma * (H + h0))     per-link failure
    accuracy      = (1 - eps)^n,  n = L/g          whole word must survive
    time          = n * (1 + sigma * (H + h0))     per-link slowdown
The h0 term is load-bearing. Ambiguity (H) and assembly effort (h0) are separate
sources of failure: a perfectly transparent orthography still costs a noisy
reader something to blend. That single split predicts the observed dissociation
without being told about it -- in a shallow orthography H~0 so accuracy holds up
while time inflates (the Italian/Finnish fluency profile), in a deep one both
degrade (the English accuracy profile). Layer 1 cannot express that, because a
scalar cost cannot come apart into two symptoms.

Nothing here is fitted to reading data. These are the model's shapes; the
empirical content is H_g and N_g, which come from pipeline/.
"""
import math
from dataclasses import dataclass, field


@dataclass
class Grain:
    """One rung of the grain ladder for one orthography."""
    name: str          # phoneme | mora | syllable | morpheme | word
    H: float           # residual entropy, bits: H(pronunciation | unit)
    N: int             # inventory: how many units must be stored
    size: float        # graphemes per unit, for the assembly count
    estimated: bool = False   # True when H/N were entered by hand


@dataclass
class Language:
    name: str
    grains: list
    L: float = 5.0     # mean word length in graphemes
    note: str = ""
    _by: dict = field(default_factory=dict, repr=False)

    @property
    def estimated(self):
        """
        True only when this language has NO computed backbone -- i.e. every rung
        was entered by hand. A language whose phoneme grain is computed but whose
        syllable rung is estimated is NOT 'estimated'; mark the rung, not the
        language, or every figure ends up dashed and the distinction stops
        carrying information.
        """
        return all(g.estimated for g in self.grains)

    def grain(self, name):
        if not self._by:
            self._by = {g.name: g for g in self.grains}
        return self._by[name]


# Free parameters. lambda is not arbitrary: it is pinned between two
# requirements that the cross-linguistic facts impose.
#
#   lambda * N_word(alphabetic)  >  tau   -- an English reader CANNOT escape by
#                                            memorising the lexicon; if they
#                                            could, nobody would ever fail.
#   lambda * N_kanji             <  tau   -- a Japanese reader CAN escape via
#                                            kanji; if they could not, the
#                                            Wydell & Butterworth case is lost.
#
# With N_word ~ 40,000 and N_kanji = 2,136 that forces lambda into roughly
# (5e-5, 9e-4). We take the middle. So the logographic advantage is NOT that
# whole-word reading is free -- it is that the characters RECOMBINE into the
# lexicon, while 40,000 English spellings do not. That is the model's sharpest
# claim and it is what fixes lambda.
#
# TWO CORRECTIONS, both from later work, and neither changes lambda's value.
#
# 1. These two inequalities are not two arguments. They are ONE theorem applied
#    twice -- theory.py P7: a grain with A(g) = 0 contributes no sigma term, so
#    min_g C is capped at that grain's H + lambda*N whatever the reader is like.
#    "Cannot escape" and "can escape" are just that cap sitting above or below
#    tau. Worth knowing because it says what lambda is doing here: it is not
#    calibrated against reading data, it is positioned between two structural
#    requirements, and nothing in the entropy table has any say in either.
#
# 2. N_kanji = 2,136 was hand-entered. Measured the lexicon uses 5,855
#    distinct characters, and H at that rung is 0.1327 rather than 0. Both push
#    the upper bound DOWN, to about 3.2e-4 from about 9.4e-4, narrowing the band
#    by a factor of ~3.3 and moving the adopted 2e-4 from 17% to 56% of the way
#    up it. Computed by theory.check_p7_lambda_band rather than quoted, because
#    this comment has now been wrong once. 2,136 is the JOUYOU count -- what is
#    taught -- and a lexicon is not a curriculum.
#
# 3. AFFORDABLE IS NOT CHOSEN, and the escape claim above needs the severity
#    qualifier the second inequality does not carry. Added 2026-08-09, decision
#    2=C, the project notes. The kanji-word rung has A(g) = 0, so its cost is flat in
#    sigma at 1.3037 bits and sits below tau = 2.0 for EVERY reader: the cap
#    argument, and with it lambda's pinning, is severity-independent and stands
#    as written. What is severity-dependent is which grain the reader actually
#    takes. Mora is cheaper up to sigma = 0.4381 and dearer above it, so a mild
#    Japanese reader is protected by KANA while the kanji route sits unused
#    above them as a ceiling. So: "a Japanese reader CAN escape via kanji" is
#    true at every severity; "Japanese protection RUNS THROUGH kanji" is true
#    only above 0.4381, the more impaired half of the range. The registry fact
#    japanese-escape-kanji tests the second and now quantifies over severity.
#
# SUPERSEDED IN PART, and only under a configuration this project does not run.
# The line here said "reachability is now adopted" from 2026-07-27 until
# 2026-08-09; it was true for five days and false for eight, because
# REACHABILITY_DEFAULT below is False. Under reachability the FIRST constraint
# stops binding: English is blocked from the whole-word route by k_word ~ 4e-11,
# not by price, so the route can be affordable without being usable. lambda
# would then keep only its UPPER bound from this argument, with the lower bound
# carried by kappa. That is a description of the un-adopted variant, not of what
# runs.
#
# the project notes proposed moving lambda to ~3e-5 to keep the kanji route as the
# Japanese escape. That is abandoned: 5.10 and 5.11 showed the kanji-versus-kana
# question is an internal modelling claim with no observation behind it, while
# moving lambda down costs two facts that were read off papers. lambda stays at
# 2e-4.
LAMBDA_DEFAULT = 2e-4

# tau must exceed every language's cost at sigma = 0, or unimpaired readers come
# out dyslexic. The binding constraint is English (~1.04 bits at sigma=0).
TAU_DEFAULT = 2.0

# The lambda box every "is this grain ever optimal?" sweep runs over.
#
# WHY IT IS A CONSTANT NOW. The lower edge was written as a bare 1e-6 at three
# call sites in two files, and justified at none of them. the project notes
# showed it CARRIES a published result: P6(b), "exactly the six Germanic
# orthographies never use their syllable rung", holds on this box and fails on
# every narrower one, because Hungarian's syllable rung is optimal somewhere
# only for lambda <= 2.148e-5.
#
# WHY THE EDGE IS NOT NEUTRAL, which is the part that was never said. P7 derives
# the model's OWN floor on lambda -- about 5e-5, from the requirement that
# English cannot afford its whole-word lexicon. 1e-6 is FIFTY TIMES BELOW THAT.
# So this box does not merely sweep widely; it sweeps over lambda values the
# model's own theorem forbids, and a grain that is "ever optimal" only down
# there is optimal only where the model says no reader lives. That is an
# argument for reporting the wide box as a sensitivity check and the admissible
# band as the headline -- and it is a change of published claim, so it is
# recorded here and left to the author rather than made. See theory.py
# check_p6_admissible_lambda, which computes all three boxes on every run.
#
# NAMED AND READ, not named and inert: REACHABILITY_DEFAULT sat here for five
# days saying something no code read, and misled an independent referee. Both
# real call sites import this; tests/test_pipeline.py asserts they do.
LAMBDA_SWEEP_BOX = (1e-6, 1e2)

# ADOPTED 2026-08-06 by the author: the HEADLINE box is lambda's admissible
# band, and LAMBDA_SWEEP_BOX above is demoted to a sensitivity check.
#
# The argument is the one in the block above, taken to its conclusion. Sweeping
# below P7's floor asks "is this grain ever optimal?" over lambda values P7
# forbids, so a grain rescued only down there is rescued only where the model
# says no reader lives. Reporting that as the headline overstated P6.
#
# WHAT IT COSTS, measured before it was adopted and not after: the ladder's
# never-optimal set goes 6 -> 7 (Hungarian joins, as box-excluded rather than
# dominated) and the frontier's 15 -> 18. The DOMINATED and SHADOWED counts do
# not move at all, so an earlier note's result -- the duality gap is empty on the ladder --
# is untouched. What changes is a count of exclusions, which is what a narrower
# box should change.
#
# P6 therefore becomes a LIST OF SEVEN, not a family of six, and an earlier note's
# pre-registered Germanic PASS becomes a partial. See the project notes
LAMBDA_BOX_MODE = "admissible"          # "admissible" | "wide"


def lambda_sweep_box(mode=None):
    """The (lo, hi) lambda box a 'is this grain ever optimal?' sweep runs over.

    Computed, not stored: the admissible band's upper edge comes from P7 applied
    to the MEASURED kanji inventory, so it moves if Japanese is remeasured. A
    second hardcoded copy would go stale exactly the way the bare 1e-6 did.

    The theory import is deferred to call time because theory.py imports this
    module; at module scope it would be circular.
    """
    mode = LAMBDA_BOX_MODE if mode is None else mode
    if mode == "wide":
        return LAMBDA_SWEEP_BOX
    if mode != "admissible":
        raise ValueError(f"unknown lambda box mode {mode!r}")
    from model.theory import check_p7_lambda_band
    lo, hi, _detail = check_p7_lambda_band()
    return (lo, hi)

# P7's derived floor, for comparison at the call sites. Recomputed rather than
# stored -- theory.check_p7_lambda_band() is the source; this is a reminder of
# the order of magnitude, not a second copy of the number.
LAMBDA_FLOOR_NOTE = "P7 floor ~5e-5; LAMBDA_SWEEP_BOX[0] is ~50x below it"


# ---------------------------------------------------------------- layer 1

def assembly_penalty(grain_size, L):
    """Links between units in a word of length L. Zero at the whole-word grain."""
    return max(0.0, L / grain_size - 1.0)


def ambiguity_per_word(grain, L):
    """
    Total bits of pronunciation uncertainty a whole word presents at this grain:
    H_g times the number of units the word is made of.

    Not used by the headline cost function -- see AMBIGUITY below for why that
    is an open question rather than an oversight.
    """
    return grain.H * (L / grain.size)


# How the ambiguity term enters C(g, sigma). This became a live question when
# the syllable rung stopped being an estimate.
#
#   "per_unit"  C = H_g + lambda*N_g + sigma*A(g).  The headline model, kept as
#               the default so published shapes do not move underneath us. It
#               charges the reader H_g ONCE per word regardless of how many
#               units the word has, while the assembly term A(g) counts links.
#               That is dimensionally uncomfortable: two terms of the same
#               function scale differently in the same variable.
#
#   "per_word"  C = H_g*(L/size) + lambda*N_g + sigma*A(g).  Charges ambiguity
#               per unit read, which is what a reader actually resolves.
#
# The measurement is what forced the question. The model's prose assumes H_g
# falls as the grain grows; measured per-unit H RISES with grain size (a bigger
# unit swallows more of the word's uncertainty), while ambiguity per word mostly
# falls. So "larger grain = less ambiguity", the intuition the grain ladder rests
# on, is true under per_word and false under per_unit.
#
# RECOUNTED 2026-09-24 ON ALL TWELVE, and the old numbers here were stale. This
# comment said "three of five languages" and "falls in all five", written when
# the project had five. Across the twelve alphabetic orthographies now in
# data/entropy_table.tsv, per-unit H is NOT non-increasing in grain size in
# EIGHT of twelve (Portuguese, English, Norwegian, French, Italian, Swedish,
# Finnish, Hungarian), and per-word ambiguity is non-increasing in only TEN of
# twelve -- French and Hungarian carry more per-word ambiguity at the morpheme
# rung than at the syllable rung. So per_word is the better-behaved reading and
# is no longer the exceptionless one, which is a weaker argument for it than the
# five-language note implied. Checked with a control in
# verification/p31_paper3_review_triage_2026-09-24.py (check 6); both counts are
# now stated in paper 3 §2.1, which had never carried either.
#
# This is a free choice in exactly the sense lambda and tau are free, so it gets
# swept, not decided. Any conclusion that holds under only one of the two is not
# a result.
AMBIGUITY_DEFAULT = "per_unit"


def ambiguity(grain, L, mode=AMBIGUITY_DEFAULT):
    if mode == "per_word":
        return ambiguity_per_word(grain, L)
    if mode == "per_unit":
        return grain.H
    raise ValueError(f"unknown ambiguity mode {mode!r}")


def cost(grain, sigma, L, lam=LAMBDA_DEFAULT, mode=AMBIGUITY_DEFAULT):
    """C(g, sigma) for one grain."""
    return (ambiguity(grain, L, mode) + lam * grain.N
            + sigma * assembly_penalty(grain.size, L))


def best_grain(lang, sigma, lam=LAMBDA_DEFAULT, mode=AMBIGUITY_DEFAULT):
    """The grain a reader with deficit sigma would choose, and its cost."""
    scored = [(cost(g, sigma, lang.L, lam, mode), g) for g in lang.grains]
    c, g = min(scored, key=lambda t: t[0])
    return g, c


def manifests(lang, sigma, tau, lam=LAMBDA_DEFAULT, mode=AMBIGUITY_DEFAULT):
    return best_grain(lang, sigma, lam, mode)[1] > tau


def best_affordable_grain(lang, sigma, tau, lam=LAMBDA_DEFAULT,
                          mode=AMBIGUITY_DEFAULT):
    """
    The cheapest grain the reader can actually AFFORD, or None if none is.

    This is not the same as best_grain, and the difference matters. best_grain
    is a pure argmin, so past the threshold it happily "switches" the reader to
    the whole-word route -- which reports perfect accuracy for a severely
    impaired reader, by having them memorise a lexicon the model has just
    established they cannot afford. That is the escape tau exists to deny.

    Use this whenever a downstream quantity (accuracy, decode time) describes
    what a reader actually does, and treat None as reading failure rather than
    as a grain with convenient properties.
    """
    ok = [(cost(g, sigma, lang.L, lam, mode), g) for g in lang.grains]
    ok = [(c, g) for c, g in ok if c <= tau]
    if not ok:
        return None, None
    c, g = min(ok, key=lambda t: t[0])
    return g, c


def sigma_critical(lang, tau, lam=LAMBDA_DEFAULT, hi=6.0, tol=1e-4,
                   mode=AMBIGUITY_DEFAULT):
    """
    Smallest sigma at which reading fails, i.e. min_g C crosses tau.
    Returns None if the language never crosses within [0, hi] -- and 0.0 if it
    is already over threshold at sigma=0 (a reader who cannot read it at all).

    Monotone in sigma: C rises with sigma at every grain, so the minimum over
    grains does too, which is what makes bisection valid here.
    """
    if manifests(lang, 0.0, tau, lam, mode):
        return 0.0
    if not manifests(lang, hi, tau, lam, mode):
        return None
    lo = 0.0
    while hi - lo > tol:
        mid = (lo + hi) / 2.0
        if manifests(lang, mid, tau, lam, mode):
            hi = mid
        else:
            lo = mid
    return (lo + hi) / 2.0


# ---------------------------------------------------------------- layer 2

# Per-link assembly effort independent of ambiguity.
#
# NOT calibrated. It is set small relative to a deep orthography's H (~0.9 bits)
# so that a transparent orthography stays near ceiling on accuracy while still
# slowing down -- which is the clinical picture for Italian and Finnish readers.
# That makes h0 a parameter chosen to respect a known fact, not one derived from
# anything, and absolute accuracies below should be read as CONTRASTS between
# orthographies, never as predicted percentages.
#
# BUT SEE h0_band(). The PA/RAN predictor dissociation turns out to constrain
# h0 from both sides -- the first empirical purchase on this parameter the
# project has found -- and the value below may be too small to satisfy it.
H0_DEFAULT = 0.05


def predictor_dominance(lang, sigma=0.3, lam=LAMBDA_DEFAULT,
                        mode=AMBIGUITY_DEFAULT):
    """
    Which term of C dominates at the grain this reader would choose.

    Returns (grain, H_share) where H_share = H_g / (H_g + lambda*N_g). Above 0.5
    the ambiguity term dominates; below, the storage/inventory term does.

    Why this exists. The developmental literature reports that different
    reader-side measures predict reading in different orthographies -- broadly
    phonological awareness where the orthography is deep, rapid naming where it
    is shallow. There is a tempting one-sigma explanation: ADD the (independent,
    and asserted rather than derived) mapping

        phonological awareness  <->  resolving H
        rapid naming            <->  retrieving from the N_g inventory

    and the model predicts which measure dominates without any new parameter,
    purely from which cost term binds at the reader's chosen grain. It also
    predicts the developmental shift, since a reader climbing the ladder moves
    from an H-dominated rung to an N-dominated one.

    It is elegant and it does not survive rule 3. See predictor_lambda_band().
    """
    g, _c = best_grain(lang, sigma, lam, mode)
    denom = g.H + lam * g.N
    return g, (g.H / denom if denom > 0 else 0.0)


def predictor_lambda_band(langs, deep="English", lo=1e-5, hi=1e-3, steps=240):
    """
    The lambda values for which predictor_dominance reproduces the literature --
    ambiguity dominant in the deep orthography, inventory dominant in the rest.

    THE ANSWER IS A KNIFE-EDGE, which is the point of computing it. The band is
    about 1.9e-4 to 2.2e-4, a 1.13x window, inside the (5e-5, 9e-4) range that
    the kanji/alphabetic argument leaves open -- an 18x span. So the one-sigma
    grain-shift account of the predictor dissociation requires lambda tuned to
    within a few percent of a value that is otherwise only known to within a
    factor of eighteen.

    the project notes: a conclusion that holds only at one value of lambda is not
    a conclusion. This one holds only at one value of lambda. It therefore does
    NOT displace the two-parameter (sigma_p, sigma_r) account, which needs no
    lambda tuning at all -- and that is worth recording precisely because
    parsimony points the other way and would mislead someone who did not check.

    That the surviving band happens to contain the default lambda is not
    evidence for it. lambda was fixed by the kanji argument long before this
    test existed, so the agreement is a coincidence at a knife-edge, not a
    calibration.
    """
    out = []
    for i in range(steps):
        lam = lo * ((hi / lo) ** (i / (steps - 1)))
        shares = {}
        for lg in langs:
            _g, sh = predictor_dominance(lg, lam=lam)
            shares[lg.name] = sh
        if (shares.get(deep, 0.0) > 0.5
                and all(v < 0.5 for k, v in shares.items() if k != deep)):
            out.append(lam)
    return (min(out), max(out)) if out else None


def h0_band(H_shallow, H_deep):
    """
    The range of h0 consistent with the observed predictor dissociation.

    The finding to be reproduced, from two orthographies:
      * in a TRANSPARENT orthography, phonological awareness predicts neither
        accuracy nor fluency well; rapid naming predicts fluency;
      * in a DEEP orthography, phonological awareness predicts accuracy.

    Under the two-parameter layer 2 (see link_error), a link's difficulty is
    sigma_p*H + sigma_r*h0. For a reader-side phonological measure to be
    IRRELEVANT in a transparent orthography, the assembly term must dominate:

        h0 >> H_shallow

    and for it to DOMINATE in a deep one, the ambiguity term must win there:

        h0 << H_deep

    So the dissociation brackets h0 into (H_shallow, H_deep). That is a wide
    band, but it is a band, and it is the first constraint on h0 that comes from
    outside the model rather than from taste.

    Returns (lo, hi, verdict_on_current_default).
    """
    lo, hi = H_shallow, H_deep
    ok = lo < H0_DEFAULT < hi
    return lo, hi, ok


# TWO READER PARAMETERS, OR ONE?
#
# Layer 2 as first written has a single sigma multiplying (H + h0), so one
# reader-side quantity drives both the accuracy loss and the slowdown. The
# developmental literature says otherwise, and says it in two orthographies:
#
#   Lyytinen et al. (2015) p332, read in full: "phonological awareness predicts
#   reading accuracy and rapid naming predicts reading fluency", and the
#   predictive strength of phonological awareness "diminishes earlier in a
#   transparent as opposed to non-transparent orthography ... and reading
#   accuracy soon hits ceiling".
#
#   Hebrew (literature search, papers unread): phonological awareness predicted
#   neither pointed nor unpointed reading fluency; morphological knowledge was
#   the dominant predictor of both, with rapid naming showing effects on
#   unpointed reading.
#
# Two different reader-side measures predict the two symptoms. A single sigma
# cannot express that: it makes the accuracy deficit and the fluency deficit
# perfectly correlated by construction.
#
# The repair is already half-built. The model separates ambiguity (H) from
# assembly effort (h0); it simply never gave the READER separate sensitivities
# to them. Setting
#
#     eps = 1 - exp(-(sigma_p * H + sigma_r * h0))
#
# with sigma_p phonological (the PA-like quantity) and sigma_r retrieval speed
# (the RAN-like quantity) reproduces the observed predictor structure in both
# regimes: in a transparent orthography H ~ 0, so accuracy and fluency are both
# driven by sigma_r and phonological awareness predicts NEITHER -- which is the
# Hebrew result -- while in a deep orthography sigma_p drives accuracy through
# the large H term.
#
# NOT ADOPTED AS THE DEFAULT. sigma_r defaults to None, meaning sigma_r = sigma,
# which is exactly the old one-parameter model. This is a revision that rescues
# the model from a failed prediction, which is precisely when a modelling choice
# deserves the most suspicion, and it costs a parameter. See the project notes
# for the independent test it has to pass first.


def link_error(sigma, H, h0=H0_DEFAULT, sigma_r=None):
    """
    Probability one unit-to-unit link fails.

    H is the orthography's ambiguity at this grain; h0 is the irreducible cost of
    holding and blending a unit at all. Keeping them additive is the modelling
    commitment that produces the accuracy/fluency split -- see module docstring.

    sigma       sensitivity to ambiguity      (phonological; PA-like)
    sigma_r     sensitivity to assembly effort (retrieval speed; RAN-like).
                None means sigma_r = sigma, i.e. the original single-parameter
                model, which stays the default. See the note above.
    """
    s_r = sigma if sigma_r is None else sigma_r
    return 1.0 - math.exp(-(sigma * H + s_r * h0))


def word_accuracy(grain, sigma, L, h0=H0_DEFAULT, sigma_r=None):
    """
    P(whole word decoded correctly) = (1-eps)^(number of links).

    Uses LINKS, not units -- the same count as assembly_penalty. A single unit
    needs no concatenation and so cannot fail this way, which is exactly why the
    whole-word route is immune to sigma.

    Read this as accuracy on UNFAMILIAR words and nonwords, where every link must
    survive because there is no lexical entry to fall back on. That is also what
    the diagnostic instruments actually measure, so the comparison is fair; for
    familiar words, lexical knowledge rescues partial decodes and real accuracy
    will be higher than this.
    """
    n_links = assembly_penalty(grain.size, L)
    if n_links <= 0.0:
        return 1.0                      # whole-word route: nothing to assemble
    return (1.0 - link_error(sigma, grain.H, h0, sigma_r)) ** n_links


def decode_time(grain, sigma, L, h0=H0_DEFAULT, sigma_r=None):
    """
    Relative decode time: number of units, each slowed by noise.

    sigma_r carries the same meaning as in link_error and defaults to sigma.
    Under the two-parameter reading, a transparent orthography's decode time
    depends on sigma_r alone -- which is what makes rapid naming, and not
    phonological awareness, the predictor of fluency there.
    """
    n = L / grain.size
    s_r = sigma if sigma_r is None else sigma_r
    return n * (1.0 + sigma * grain.H + s_r * h0)


def profile(lang, sigma, tau=TAU_DEFAULT, lam=LAMBDA_DEFAULT, h0=H0_DEFAULT,
            mode=AMBIGUITY_DEFAULT, sigma_r=None):
    """Everything the model says about one reader in one orthography."""
    g, c = best_grain(lang, sigma, lam, mode)
    return {
        "language": lang.name,
        "sigma": sigma,
        "grain": g.name,
        "cost": c,
        "manifest": c > tau,
        "accuracy": word_accuracy(g, sigma, lang.L, h0, sigma_r),
        "time": decode_time(g, sigma, lang.L, h0, sigma_r),
        "estimated": lang.estimated,
    }


# ---------------------------------------------------------------- reachability
#
# THE MISSING TERM. Three independent failures point at the same hole:
#
#   1. Section 8.1 (Hebrew L2). N_g is treated as a property of the orthography,
#      but the morpheme rung that protects a native Hebrew reader is not on the
#      ladder for an English-speaking learner who lacks the morphology. A grain
#      is only usable by a reader who has ACQUIRED its inventory.
#
#   2. G-B, found by the population layer: rising sigma pushes a reader to a
#      larger grain (A(g) shrinks), the larger grain has fewer units per word,
#      so decode time FALLS. Finnish, at the default parameters: sigma 0.1 gives
#      6.87 time units, sigma 0.3 gives 3.11. The model says a worse reader
#      reads more than twice as fast. At fixed grain it behaves correctly, so
#      the pathology is entirely grain migration -- the reader banks the benefit
#      of a larger inventory without ever having to acquire it.
#
#   3. G-A: with grain choice driven by sigma, sigma reaches every outcome
#      through the back door, so no measure can be insensitive to it -- which is
#      why the model cannot reproduce PA-irrelevance in shallow orthographies.
#
# All three are the same missing quantity: how much of grain g this reader
# actually has. Define acquisition
#
#     k_g(sigma) = exp(-sigma * lambda * N_g)          in [0, 1]
#
# -- no new free parameter, since lambda is already the per-unit storage price;
# a perfect reader (sigma = 0) has k = 1 everywhere; a large inventory or a
# large deficit lowers acquisition. Then a word is parsed at grain g only for
# the fraction the reader knows, and decomposed to the smallest grain otherwise:
#
#     n_eff(g) = k_g * (L / size_g) + (1 - k_g) * (L / size_min)
#
# For an L2 reader a grain can be declared simply unreachable by passing
# known=0.0, which is the Hebrew morpheme case and needs no separate machinery.
#
# NOT ADOPTED AS DEFAULT -- see the dated history above REACHABILITY_DEFAULT
# below, which is the authority; this paragraph and the one at "ADOPTED,
# 2026-07-27" were both left standing and contradicted each other for five days.
# The exponential form is
# a choice in exactly the way eps = 1 - exp(-sigma(H + h0)) is a choice; only
# the monotonicity is load-bearing. And this is a rescue of a failed prediction,
# so it must be swept before it is believed -- the parameter-free account of the
# predictor dissociation looked just as good and turned out to hold only in a
# 1.13x window of lambda.
# FIRST ATTEMPT, AND IT FAILED -- recorded because the failure is informative.
# Setting the acquisition rate equal to lambda, k = exp(-sigma*lambda*N_g), is
# the version that costs no new parameter, and it does not work: lambda is ~2e-4
# and readers fail at sigma < 0.7, so the exponent sigma*lambda*N never exceeds
# ~0.35 and a reader still banks 70% of a grain they have barely acquired. The
# inversion survived untouched in all three shallow languages.
#
# The lesson is that the storage PRICE and the acquisition DIFFICULTY are not
# the same quantity and there was never a reason to think they were. So kappa is
# a genuinely new free parameter, and it gets swept like every other one.
# ADOPTED, 2026-07-27, on the evidence in data/evidence_scorecard.txt.
# Reachability at lambda = 2e-4 explains 4 of 6 discriminating literature facts
# (two of them read off papers) against 1 of 6 for the model without it, and it
# is the only setting under which decode time rises with deficit severity in
# every language. What it costs is the argument that a Japanese reader escapes
# specifically via kanji rather than kana -- an internal modelling claim, never
# an observation, and the observed Japanese dissociation itself survives either
# way. Trading an internal argument for two sourced facts is the right trade.
#
# lambda stays at 2e-4. the project notes's lower value was chosen to protect the
# kanji route and is abandoned with it.
# ---------------------------------------------------------------------------
# DATED HISTORY OF THIS CONSTANT. It is the authority; the two comment blocks
# above were both written and neither deleted, so they contradict each other.
#
#   2026-07-27, b14ddcc  ADOPTED (True), on the evidence in the scorecard:
#                        4 of 6 discriminating facts against 1 of 6 without it.
#   2026-07-27, 5.10     The evidence registry REVERSED that count -- the fact
#                        that broke the original tie is one of the two Ziegler
#                        et al. (2010) contradicts. the project notes has held
#                        `LANDS` since: the adoption had no basis left.
#   2026-08-01           UN-ADOPTED (False), author's decision.
#
# WHAT THE UN-ADOPTION DOES NOT CHANGE, AND WHY THAT IS THE POINT. Nothing.
# No tracked number moves, because nothing ever read this constant: `cost()`,
# `best_grain()`, `manifests()` and `sigma_critical()` take no reachability
# argument; `cost_reach`, `best_affordable_grain_reach`, `decode_time_reach`
# and `word_accuracy_reach` are called by one test and no driver;
# `population.py` defaults `reach=False`; `evidence.py` passes every
# configuration explicitly. The executed model has been plain-cost throughout,
# and every artefact in data/ and figures/ was already consistent with that.
#
# So this line was a claim about the model that the model did not honour -- and
# a greppable claim outranks prose. An independent adversarial referee run
# against this repo read `True` here, concluded reachability was the adopted
# configuration, and declared a set of correctly-computed baseline numbers
# "superseded". The numbers were right; this line was wrong. That is the whole
# argument for the change: the repo now says what it does.
#
# WHAT IS GIVEN UP. an earlier note's third independent argument for reachability -- that
# it restores the sigma-dependence P7 removes, so Japanese gets a finite sigma*
# instead of being immune at every sigma. That argument is untouched by this
# decision and is not withdrawn; it is recorded, unadopted, and reachability
# remains implemented and swept. Re-adopting means wiring the drivers to
# `cost_reach`, not flipping this line back.
# ---------------------------------------------------------------------------
REACHABILITY_DEFAULT = False

# The configuration the project runs on. Verified against the code rather than
# asserted: it is what the drivers execute because no driver takes a
# reachability path. kappa is None because nothing consumes it at this setting.
ADOPTED_CONFIG = {"reach": False, "lam": 2e-4, "kappa": None}

# Acquisition difficulty per stored unit. Swept, not calibrated -- see
# pipeline/run_kappa.py for which claims survive the choice, and for the band
# that removes the decode-time inversion.
#
# THIS COMMENT POINTED AT pipeline/run_reachability.py UNTIL 2026-08-08, AND
# THAT FILE HAS NEVER EXISTED. The same rule that killed the inert
# REACHABILITY_DEFAULT line applies to a pointer: a reference naming something
# must resolve, or be deleted. An unresolvable one cannot be caught by any test,
# because there is no output for it to be wrong about, and it sends a reader
# looking for a sweep they cannot find.
#
# AND THE BAND IT PROMISES IS NOT WHAT IT SOUNDS LIKE. run_kappa.py's
# band_disjointness shows NO kappa does both of this term's jobs:
# removing the inversion needs kappa >= 8.1e-4, leaving English's 40,000-unit
# word rung even half acquired needs kappa <= 1.7e-5 at sigma = 1. Disjoint at
# every severity, and worse as sigma rises. So the value below is not a choice
# within a workable band -- there is no workable band, and the form would have
# to change first.
KAPPA_DEFAULT = 2e-3


def reachability(grain, sigma, kappa=KAPPA_DEFAULT, known=None):
    """
    Fraction of this grain's inventory the reader has acquired.

    known overrides it outright, which is how an L2 reader is expressed: the
    Hebrew morpheme rung for an English-speaking learner is known=0.0, and no
    separate machinery is needed for the section 8.1 case.
    """
    if known is not None:
        return max(0.0, min(1.0, known))
    return math.exp(-kappa * sigma * grain.N)


def effective_units(lang, grain, sigma, kappa=KAPPA_DEFAULT, known=None):
    """
    Units a word actually costs this reader at this grain, after falling back
    to the smallest grain for the part of the inventory they do not have.
    """
    k = reachability(grain, sigma, kappa, known)
    smallest = min(lang.grains, key=lambda g: g.size)
    return k * (lang.L / grain.size) + (1.0 - k) * (lang.L / smallest.size)


def reach_split(lang, grain, sigma, kappa=KAPPA_DEFAULT, known=None):
    """
    The two halves a partially-acquired grain decomposes into:
        (k, units_at_grain, fallback_grain, units_at_fallback)

    THE FIX THIS FUNCTION EXISTS FOR. The first version of reachability mixed
    the unit COUNTS but kept charging the chosen grain's ambiguity to all of
    them. That is wrong: a reader who falls back to letters faces the LETTER
    grain's H, not the morpheme grain's.

    The five alphabetic languages could not reveal the error, because their
    rungs sit within a few tenths of a bit of each other. Unpointed Hebrew has
    H = 1.60 at the letter grain against 0.10 at the morpheme grain, and there
    the mistake is worth more than a bit per unit -- which is why the section 8.1
    case found it. A gap between rungs is exactly what an abjad has and an
    alphabet does not.
    """
    k = reachability(grain, sigma, kappa, known)
    smallest = min(lang.grains, key=lambda g: g.size)
    return (k, k * (lang.L / grain.size),
            smallest, (1.0 - k) * (lang.L / smallest.size))


def cost_reach(lang, grain, sigma, lam=LAMBDA_DEFAULT, mode=AMBIGUITY_DEFAULT,
               kappa=KAPPA_DEFAULT, known=None):
    """
    C(g, sigma) with the assembly penalty counting EFFECTIVE units.

    This is where reachability has to act if it is to stop the inversion: the
    inversion happens because a rising sigma makes the larger grain cheaper via
    sigma*A(g), so gating the benefit only in layer 2 leaves the grain CHOICE
    untouched and the reader still jumps.
    """
    n_eff = effective_units(lang, grain, sigma, kappa, known)
    return (ambiguity(grain, lang.L, mode) + lam * grain.N
            + sigma * max(0.0, n_eff - 1.0))


def best_affordable_grain_reach(lang, sigma, tau, lam=LAMBDA_DEFAULT,
                                mode=AMBIGUITY_DEFAULT, kappa=KAPPA_DEFAULT):
    """best_affordable_grain under the reachability-corrected cost."""
    ok = [(cost_reach(lang, g, sigma, lam, mode, kappa), g) for g in lang.grains]
    ok = [(c, g) for c, g in ok if c <= tau]
    if not ok:
        return None, None
    c, g = min(ok, key=lambda t: t[0])
    return g, c


def decode_time_reach(lang, grain, sigma, h0=H0_DEFAULT, kappa=KAPPA_DEFAULT,
                      sigma_r=None, known=None):
    """
    decode_time with the reachability correction, charging each half of the
    decomposition its OWN grain's ambiguity -- see reach_split.
    """
    _k, n_g, fb, n_fb = reach_split(lang, grain, sigma, kappa, known)
    s_r = sigma if sigma_r is None else sigma_r
    return (n_g * (1.0 + sigma * grain.H + s_r * h0)
            + n_fb * (1.0 + sigma * fb.H + s_r * h0))


def word_accuracy_reach(lang, grain, sigma, h0=H0_DEFAULT, kappa=KAPPA_DEFAULT,
                        sigma_r=None, known=None):
    """
    word_accuracy with the reachability correction. The word must survive links
    at BOTH grains, each with its own error rate -- see reach_split.
    """
    _k, n_g, fb, n_fb = reach_split(lang, grain, sigma, kappa, known)
    n_links = max(0.0, n_g + n_fb - 1.0)
    if n_links <= 0.0:
        return 1.0
    share = n_g / (n_g + n_fb) if (n_g + n_fb) > 0 else 1.0
    e_g = link_error(sigma, grain.H, h0, sigma_r)
    e_fb = link_error(sigma, fb.H, h0, sigma_r)
    return ((1.0 - e_g) ** (share * n_links)
            * (1.0 - e_fb) ** ((1.0 - share) * n_links))
