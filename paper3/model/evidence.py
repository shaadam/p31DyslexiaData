"""
The evidence registry: literature facts as predicates the model must satisfy.

WHY THIS EXISTS. This project keeps discovering that a change invalidated an
earlier claim -- a caption that went stale when a rate was sourced, a
falsification test that quietly started testing a different grain, a headline
result stated at a lambda that a later fix excludes. Prose caveats do not
re-run. Predicates do.

So every empirical fact the project has actually sourced is written here as a
callable over a model CONFIGURATION, with its provenance attached. Changing a
parameter or switching a modelling option immediately reports which facts flip.

    fact  =  (statement, provenance, citation, predicate(config) -> bool)

FIVE TAGS, AND THE DISTINCTIONS MATTER.

  discriminating   the configurations disagree about this fact, so it can be
                   used to choose between them
  guard            every configuration satisfies it. Useless for choosing,
                   essential for noticing when something breaks later
  known-failure    no configuration satisfies it, and it is kept anyway
  contested        two SOURCED papers assert opposite things. The model cannot
                   satisfy both, so whether it "passes" is a choice about which
                   literature to believe, not a result. Recorded with the
                   `conflicts_with` field naming the fact it fights.
  not-scored       the finding is on record, but no check here runs the model on
                   it, so every configuration reads n/a

THE `contested` TAG EXISTS BECAUSE OF A SPECIFIC EVENT. Two facts here were
sourced from Lyytinen et al. (2015) and used to choose a configuration. Ziegler
et al. (2010) -- 1,265 children, five languages, read in-session -- reports the
opposite of both. Nothing was deleted: the disagreement is now visible in the
scorecard, and any claim resting on either side has to name which paper it is
standing on.

A scorecard made only of guards measures nothing, and a scorecard with no
failures is usually a sign that the facts were chosen to be passed. Facts the
model FAILS are therefore kept in the registry deliberately, not removed.

PROVENANCE GATES AUTHORITY. "paper" means the PDF was read in-session and the
claim taken off the page. "search" means a literature-search summary, paper
unread. "recall" means memory and may not leave the repo. "derived" means the
claim comes from THIS MODEL rather than from any observation, added 2026-08-08
when one fact turned out to be filed as "recall" while its own citation said it
was internal to the cost.py lambda derivation.

A fact sourced only from search may not decide a structural question on its own;
the driver reports the fork's verdict separately for paper-only facts.

"derived" carries the sharpest warning of the four, and in the opposite
direction from "recall". A recall fact might be true and merely unverified. A
derived fact is CERTAINLY consistent with the model -- that is what derivation
means -- so **its passing is not evidence.** It is in the registry to be visible,
not to be scored, and any count of facts a configuration "explains" should say
whether derived ones are in it.
"""
from .cost import (LAMBDA_DEFAULT, TAU_DEFAULT, best_affordable_grain,
                   best_affordable_grain_reach, decode_time, decode_time_reach,
                   word_accuracy, word_accuracy_reach)
from .languages import all_languages, hebrew, L2_UNREACHABLE
from .population import predictor_weights, sample_readers


# --- configurations ---------------------------------------------------------

# `mu` is the reader population's location parameter, and it is here because
# the T1 figure exposed it as a hidden free choice. sample_readers defaults to
# mu = -1.0, which puts the MEDIAN reader above English's sigma*: 87% of the
# English population then cannot read at all, the accuracy distribution
# collapses onto its floor, and the time correlations are computed on the
# surviving 13%. Any fact involving the population layer has to be evaluated at
# a stated mu and swept like lambda, tau and kappa. -1.0 is kept so the
# published 5.8 numbers remain reproducible; -2.5 (~9% English failure) is the
# non-degenerate comparison.
CONFIGS = {
    # the repo as it stands; every number in the project notes-5.8.
    # ADOPTED (2026-08-01) IN (reach, lambda) ONLY. This is also the
    # configuration the drivers have always EXECUTED, since no driver takes a
    # reachability path -- the adoption made the declared configuration match
    # the run one.
    # `mu` IS NOT ADOPTED and is not implied by this entry. It was declared
    # free on 2026-08-01 rather than settled, so mu = -1.0 here is one arm of a
    # sweep whose other arm is `baseline@sane-pop`, not a chosen value. The
    # distinction is load-bearing: two facts flip between the two, and one of
    # them was mis-tagged `guard` for as long as -1.0 looked settled.
    "baseline": {"reach": False, "lam": 2e-4, "kappa": None, "mu": -1.0},
    # the reachability regime at the lambda its joint region actually forces.
    # 5.9 first said 3e-5, from the min/max of scattered grid hits without
    # checking contiguity; the contiguous region at kappa=2e-3 is
    # (1.08e-5, 2.94e-5) and 3e-5 falls just outside it. This registry is what
    # caught that.
    "reachability": {"reach": True, "lam": 2e-5, "kappa": 2e-3, "mu": -1.0},
    # reachability at the lambda every result in 5.2-5.8 was computed at. Kept
    # because that is where those results live, and it is NOT in the joint
    # region -- the comparison makes the incompatibility visible.
    # WAS ADOPTED at b14ddcc; UN-ADOPTED 2026-08-01 after 5.10 reversed the
    # count this registry supplied. See cost.ADOPTED_CONFIG, which now names
    # `baseline`, and the dated history above cost.REACHABILITY_DEFAULT.
    "reach@old-lambda": {"reach": True, "lam": 2e-4, "kappa": 2e-3, "mu": -1.0},
    # the same configuration at a population that can actually read. If a fact
    # passes at mu=-1.0 and fails here, it was an artefact of the degenerate
    # population and not a property of the model.
    "reach@sane-pop": {"reach": True, "lam": 2e-4, "kappa": 2e-3, "mu": -2.5},
    "baseline@sane-pop": {"reach": False, "lam": 2e-4, "kappa": None,
                          "mu": -2.5},
}

SIGMAS = [0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.6]
_READERS = {}


def _readers(cfg):
    mu = cfg.get("mu", -1.0)
    if mu not in _READERS:
        _READERS[mu] = sample_readers(n=2000, mu_p=mu, mu_r=mu)
    return _READERS[mu]


def _langs(cfg, japanese=False):
    return all_languages(include_japanese=japanese)


def _grain(lang, sigma, cfg, tau=TAU_DEFAULT):
    if cfg["reach"]:
        return best_affordable_grain_reach(lang, sigma, tau, lam=cfg["lam"],
                                           kappa=cfg["kappa"])[0]
    return best_affordable_grain(lang, sigma, tau, lam=cfg["lam"])[0]


def _time(lang, grain, sigma, cfg, known=None):
    if cfg["reach"]:
        return decode_time_reach(lang, grain, sigma, kappa=cfg["kappa"],
                                 known=known)
    return decode_time(grain, sigma, lang.L)


def _acc(lang, grain, sigma, cfg, known=None):
    if cfg["reach"]:
        return word_accuracy_reach(lang, grain, sigma, kappa=cfg["kappa"],
                                   known=known)
    return word_accuracy(grain, sigma, lang.L)


def _weights(lang, cfg):
    kw = {"reach": cfg["reach"], "lam": cfg["lam"]}
    if cfg["reach"]:
        kw["kappa"] = cfg["kappa"]
    return predictor_weights(lang, _readers(cfg), **kw)


def _by_name(cfg, name, japanese=False):
    return [l for l in _langs(cfg, japanese) if l.name == name][0]


# --- the predicates ---------------------------------------------------------

def f_time_monotone(cfg):
    """Decode time must rise with sigma. A worse reader is not faster."""
    for lang in _langs(cfg):
        ts = []
        for s in SIGMAS:
            g = _grain(lang, s, cfg)
            if g is None:
                continue
            ts.append(_time(lang, g, s, cfg))
        if any(ts[i] > ts[i + 1] + 1e-9 for i in range(len(ts) - 1)):
            return False
    return True


def f_ran_predicts_fluency_shallow(cfg):
    """In the most transparent orthography, RAN beats PA as a fluency predictor."""
    w = _weights(_by_name(cfg, "Finnish"), cfg)
    if not w["time_p"]:
        return False
    return abs(w["time_r"]) > abs(w["time_p"])


def f_ran_advantage_graded_by_depth(cfg):
    """The RAN advantage for fluency is monotone in measured H_phoneme."""
    langs = sorted(_langs(cfg), key=lambda l: -l.grain("phoneme").H)
    rr = []
    for lang in langs:
        w = _weights(lang, cfg)
        if not w["time_p"]:
            return False
        rr.append(abs(w["time_r"]) / abs(w["time_p"]))
    return all(rr[i] <= rr[i + 1] + 1e-9 for i in range(len(rr) - 1))


def f_accuracy_ceiling_shallow(cfg):
    """A transparent orthography keeps accuracy near ceiling where a deep one does not."""
    fi, en = _by_name(cfg, "Finnish"), _by_name(cfg, "English")
    gf, ge = _grain(fi, 0.15, cfg), _grain(en, 0.15, cfg)
    if gf is None or ge is None:
        return False
    return _acc(fi, gf, 0.15, cfg) > 0.85 > _acc(en, ge, 0.15, cfg)


def f_japanese_dissociation(cfg):
    """Some sigma leaves Japanese readable while English fails outright."""
    jp, en = _by_name(cfg, "Japanese", True), _by_name(cfg, "English", True)
    return any(_grain(jp, s, cfg) is not None and _grain(en, s, cfg) is None
               for s in SIGMAS)


# The severity grid this predicate quantifies over. Wider at the top than
# SIGMAS because the crossover it looks for sits at 0.438 in `baseline` and a
# configuration is entitled to put it higher; cutting the grid at 0.6 would
# score the grid rather than the model.
_ESCAPE_SIGMAS = SIGMAS + [0.7, 0.8, 0.9, 1.0]


def f_japanese_escape_is_kanji(cfg):
    """
    Japanese protection runs through the kanji-word route ABOVE a severity.

    This is the recombination argument that fixes lambda: 2,136 units usable
    where 40,000 are not. If Japanese is protected by kana at every severity,
    the dissociation survives but the lambda derivation does not.

    RESTATED 2026-08-09 (decision 2=C, the project notes). The old form asked
    whether kanji-word is the argmin at sigma = 0.3 and failed in every
    configuration. That was a fact about the QUESTION, not about the model:
    mora and kanji-word trade a lambda cost against a sigma cost and cross at
    sigma = 0.438 at the adopted lambda, so below the crossover the model
    protects Japanese with kana and above it with kanji. Testing one severity
    on the kana side scored the crossover, not the argument.

    What the lambda derivation actually needs is that the kanji route is in use
    for the readers it is invoked for -- the impaired ones. So the predicate now
    quantifies over severity: kanji-word must be chosen somewhere, and the set
    of severities where it is chosen must be upward-closed, which is what "holds
    above a severity" means. The prose in the project notes and the P7 lambda
    argument carry the same restriction; neither may state the escape without
    the severity qualifier.

    IT CAN STILL FAIL, which is the point of rewriting rather than deleting it.
    A configuration that gates the 2,136-unit rung out of reach never chooses
    kanji-word and fails at every severity. One where kanji-word is chosen and
    then abandoned as the reader worsens fails the upward-closure, and would
    refute the restatement rather than the original.
    """
    jp = _by_name(cfg, "Japanese", True)
    chosen = []
    for s in _ESCAPE_SIGMAS:
        g = _grain(jp, s, cfg)
        if g is None:          # no affordable grain: not a kana escape either
            continue
        chosen.append(g.name == "kanji-word")
    if not any(chosen):
        return False
    first = chosen.index(True)
    return all(chosen[first:])


def f_english_cannot_memorise_lexicon(cfg):
    """The whole-word route must be closed to an impaired English reader."""
    en = _by_name(cfg, "English")
    g = _grain(en, 0.3, cfg)
    return g is None or g.name != "word"


def f_l2_pointed_penalty_zero(cfg):
    """
    An L2 reader lacking the morpheme rung is unpenalised on POINTED Hebrew.

    Structural, not numerical: pointed reading runs at the letter grain, so
    gating morphology must change nothing. Inexpressible without reachability,
    which is why baseline cannot satisfy it.
    """
    if not cfg["reach"]:
        return False
    pt = hebrew(pointed=True)
    for s in (0.15, 0.35):
        g = _grain(pt, s, cfg)
        if g is None:
            return False
        kn = L2_UNREACHABLE.get(g.name)
        if _acc(pt, g, s, cfg, kn) != _acc(pt, g, s, cfg, None):
            return False
    return True


def f_l2_unpointed_penalty_positive(cfg):
    """The same L2 reader IS penalised on unpointed Hebrew."""
    if not cfg["reach"]:
        return False
    up = hebrew(pointed=False)
    g = _grain(up, 0.15, cfg)
    if g is None:
        return False
    kn = L2_UNREACHABLE.get(g.name)
    return _acc(up, g, 0.15, cfg, kn) < _acc(up, g, 0.15, cfg, None) - 1e-9


def f_pa_irrelevant_for_fluency_shallow(cfg):
    """
    STRICT form of the Hebrew null: PA should barely predict fluency at all in a
    transparent orthography, not merely lose to RAN.

    Kept because the model currently FAILS it under every configuration -- see
    G-A in the project notes A registry with no failures is measuring nothing.
    """
    w = _weights(_by_name(cfg, "Finnish"), cfg)
    return abs(w["time_p"]) < 0.25


# --- Ziegler et al. (2010): 1,265 children, five languages ------------------

def _ziegler_langs(cfg):
    """
    Our Language objects for the five languages Ziegler et al. tested, ordered
    shallow -> deep by OUR measured H_phoneme. Returns [] if any is missing from
    the entropy table, which makes the fact report False rather than silently
    testing a subset.
    """
    from .ziegler import STUDY_LANGS
    want = {"fi": "Finnish", "hu": "Hungarian", "nl": "Dutch",
            "pt": "Portuguese", "fr": "French"}
    by_name = {l.name: l for l in _langs(cfg)}
    out = []
    for code in STUDY_LANGS:
        l = by_name.get(want[code])
        if l is None or l.grain("phoneme") is None:
            return []
        out.append(l)
    return sorted(out, key=lambda l: l.grain("phoneme").H)


def f_growth_slower_in_deeper(cfg):
    """
    Reading skill grows more slowly, and on a different trajectory, in a deeper
    orthography.

    Caravolas et al. (2013)'s headline, and the first LONGITUDINAL evidence for
    the amplifier claim this project rests on -- everything else in the repo is
    cross-sectional. Their three languages are English, Spanish and Czech.

    NOT SCORED (since 2026-12-22). Until then this function returned whether
    English's measured H exceeds Spanish's. That compares two measured inputs
    and never reads `cfg`, so no setting could make it fail and it tested
    neither version. The model states no growth curve, so it makes no
    prediction here: None, in every configuration.
    """
    return None


def f_predictor_weights_invariant(cfg):
    """
    The cognitive predictors of reading do NOT differ in importance by depth.

    Caravolas et al. (2012, 2013) against Ziegler et al. (2010), and they cannot
    both be right. Ziegler's gamma_11 says the phonological-awareness weight
    rises with depth; Caravolas says phoneme awareness, letter-sound knowledge
    and RAN "did not differ in importance as predictors" across English, Spanish
    and Czech.

    WHAT THIS MODEL PREDICTS is not obvious, and that is the point of recording
    it. The cost function separates orthography (H_g, N_g) from reader (sigma)
    completely. A clean reading of that separation says the reader-side
    machinery is the SAME everywhere and only the orthography's cost changes --
    which is Caravolas's invariance, not Ziegler's modulation.

    NOT CURRENTLY EVALUABLE, and returning None rather than a verdict is the
    whole point of this entry. The model has no "predictor" in Ziegler's or
    Caravolas's sense: phoneme awareness, letter-sound knowledge and RAN are
    measured child abilities, and the model has one reader parameter, sigma.
    Mapping a published beta weight onto sigma needs an auxiliary assumption,
    and 5.13 made one -- that our H should predict their per-language weights.
    Writing a predicate here without re-examining that assumption would score
    the model against an interpretation rather than against the finding.

    The first version of this function returned True unconditionally. That is a
    check that cannot fail, the failure mode this project catalogues, committed
    inside the registry built to catch it. Recorded rather than quietly fixed.

    THE UNCOMFORTABLE CONSEQUENCE, which stands whether or not this is ever
    scored: 5.13 measured our H against Ziegler's modulation weights and lost,
    and a second sourced paper says the modulation those weights encode does not
    exist. That does not rescue 5.13 -- our measure still lost to onset entropy
    on the same data. It makes the TARGET contested, which is a problem for the
    literature rather than a reprieve for us.
    """
    return None


def f_pa_weight_rises_with_depth(cfg):
    """
    The weight on phonological skill grows as the orthography gets deeper.

    Ziegler et al.'s headline, and this model's central claim. RETRODICTION --
    their result is from 2010. Tested here as a monotone ordering over the five
    languages they actually measured, using our computed H_phoneme for the
    ordering rather than their onset entropy, so it is a test of our measure and
    not a restatement of theirs.
    """
    langs = _ziegler_langs(cfg)
    if not langs:
        return False
    ws = []
    for lang in langs:
        w = _weights(lang, cfg)
        if not w["acc_p"]:
            return False
        ws.append(abs(w["acc_p"]))
    return all(ws[i] <= ws[i + 1] + 1e-9 for i in range(len(ws) - 1))


def f_pa_dominates_accuracy_everywhere(cfg):
    """
    Phonological skill outweighs naming speed for ACCURACY in every language,
    however transparent.

    Ziegler et al. Table 2 p555: the PA beta exceeds the RAN beta for reading
    accuracy and decoding accuracy in all five countries, Finnish included. A
    model in which naming speed takes over the accuracy channel in shallow
    orthographies contradicts the largest cross-language dataset there is.
    """
    langs = _ziegler_langs(cfg)
    if not langs:
        return False
    for lang in langs:
        w = _weights(lang, cfg)
        if abs(w["acc_p"]) <= abs(w["acc_r"]):
            return False
    return True


def f_pa_beats_ran_for_speed_in_finnish(cfg):
    """
    CONTESTED. In the most transparent orthography, phonological skill still
    outweighs naming speed for reading SPEED.

    Ziegler et al. Table 2 p555, Finland: PA 0.31 (p<=.001) against RAN 0.08
    (n.s.) for reading speed; 0.18 against 0.06 for decoding speed. This is the
    exact negation of `ran-fluency-shallow`, which is sourced from Lyytinen et
    al. (2015) and which this project used to help pick a configuration.

    Ziegler et al. give a mechanism for the discrepancy rather than leaving it
    open (p556-557): they measured OBJECT RAN, not alphanumeric RAN, and object
    RAN correlates less with reading; and their PA measures were sensitive
    enough to avoid the ceiling that hands RAN the shared variance in
    transparent orthographies. If that is right, the RAN-dominance finding is an
    artefact of measurement, and this model has been fitted to an artefact.
    Unresolved. Both facts stay.
    """
    langs = _ziegler_langs(cfg)
    if not langs:
        return False
    fi = langs[0] if langs[0].name == "Finnish" else None
    if fi is None:
        fi = [l for l in langs if l.name == "Finnish"]
        if not fi:
            return False
        fi = fi[0]
    w = _weights(fi, cfg)
    if not w["time_p"]:
        return False
    return abs(w["time_p"]) > abs(w["time_r"])


def f_ran_not_modulated_by_depth(cfg):
    """
    CONTESTED. The naming-speed weight does NOT vary systematically with depth.

    Ziegler et al. Table 3 p556: gamma_21, the cross-level effect of entropy on
    the RAN slope, is non-significant for all four outcomes (0.091, 0.230,
    0.341, 0.087). The negation of `ran-advantage-graded`.

    Implemented as a spread test rather than a monotonicity test, because "no
    systematic variation" is not the same statement as "not monotone": the
    naming weight must stay inside a narrow band across the five languages.

    The band is on the naming weight itself (corrected 2026-12-22). Until then
    it was on the ratio of the naming weight to the phonological weight, which
    stayed inside the band in `baseline@sane-pop` only because both weights
    moved together: there the naming weight runs from 0.175 to 0.524.
    """
    langs = _ziegler_langs(cfg)
    if not langs:
        return False
    rr = []
    for lang in langs:
        w = _weights(lang, cfg)
        if not w["time_r"]:
            return False
        rr.append(abs(w["time_r"]))
    return max(rr) <= 1.5 * min(rr)


def f_pa_weight_rises_with_depth_fluency(cfg):
    """
    The same modulation, on the FLUENCY channel rather than accuracy.

    Ziegler et al. report gamma_11 separately per outcome, and the two channels
    behave differently in this model, so encoding their table faithfully means
    two facts rather than one. Their largest and most significant modulation
    (+0.687, p<=.001) is on decoding SPEED.

    That this one passes where the accuracy version fails is not a repair. Both
    are in the registry, both are reported, and the split is Ziegler's, not
    ours.
    """
    langs = _ziegler_langs(cfg)
    if not langs:
        return False
    ws = []
    for lang in langs:
        w = _weights(lang, cfg)
        if not w["time_p"]:
            return False
        ws.append(abs(w["time_p"]))
    return all(ws[i] <= ws[i + 1] + 1e-9 for i in range(len(ws) - 1))


def f_length_slope_falls_with_skill(cfg):
    """The word-length slope on decode time shrinks as the deficit shrinks.

    Hess et al. (2026) measure this developmentally in German Grades 2-4: the
    latency length slope falls 0.09 -> 0.07 -> 0.05, every grade interaction
    p < .001, and our own reanalysis of their trial data puts the Grade-4-minus-
    Grade-2 difference at -0.054, 95% CI [-0.074, -0.032] by a cluster bootstrap
    over items (pipeline/run_development.py, 5.41).

    The model side: time = n*(1 + sigma*(H + h0)) with n = L/g, so the slope in
    L is (1/g)*(1 + sigma*(H + h0)). Falling sigma shrinks it directly, and by
    P2 a falling sigma cannot shrink g, so the grain term cannot work against
    it. Evaluated on German, the language actually measured.

    Note this is NOT a free pass: the same derivative gives an AMBIGUITY slope
    (L/g)*sigma that must fall in step, and the data cannot resolve whether it
    does. See run_development.py's verdict. This fact tests the half that the
    data can see.
    """
    de = _by_name(cfg, "German")
    if de is None:
        return False
    # A DEVELOPING reader, worst first. German's sigma* is ~0.41, so anything
    # above that has already crossed tau and has no affordable grain at all --
    # the first version of this predicate swept 0.6 and got None, which is not
    # the same thing as the prediction failing.
    slopes = []
    for sigma in (0.35, 0.25, 0.15, 0.05):
        g = _grain(de, sigma, cfg)
        if g is None:
            continue
        t = _time(de, g, sigma, cfg)
        if t is None:
            continue
        # time is linear in L through n = L/g, so time/L IS the length slope.
        slopes.append(t / max(de.L, 1e-9))
    if len(slopes) < 3:
        return False
    return all(slopes[i] > slopes[i + 1] for i in range(len(slopes) - 1))


FACTS = [
    dict(id="length-slope-falls-with-skill", tag="discriminating",
         provenance="paper",
         statement="The word-length slope on reading latency shrinks as the "
                   "reader's deficit shrinks.",
         citation="Hess, Karageorgos, Endlich & Richter (2026), Scientific "
                  "Studies of Reading 30(1):1-28, "
                  "doi:10.1080/10888438.2025.2586600. German Grades 2-4, "
                  "lexical decision: latency length slope 0.09 -> 0.07 -> "
                  "0.05, interactions p < .001. Reanalysed on their OSF trial "
                  "data in pipeline/run_development.py.",
         fn=f_length_slope_falls_with_skill),
    dict(id="time-monotone", tag="discriminating", provenance="paper",
         statement="Decode time rises with deficit severity; a worse reader is "
                   "not faster.",
         citation="Universal in the reading literature; Lyytinen et al. (2015) "
                  "report persisting fluency deficits in Finnish.",
         fn=f_time_monotone),
    dict(id="ran-fluency-shallow", tag="discriminating", provenance="paper",
         statement="In a transparent orthography rapid naming predicts reading "
                   "fluency better than phonological awareness does.",
         citation="Lyytinen et al. (2015) p332: 'phonological awareness "
                  "predicts reading accuracy and rapid naming predicts reading "
                  "fluency'.",
         fn=f_ran_predicts_fluency_shallow),
    dict(id="ran-advantage-graded", tag="discriminating", provenance="paper",
         statement="The RAN-over-PA advantage for fluency grows as the "
                   "orthography gets shallower.",
         citation="Lyytinen et al. (2015) p332: PA's predictive strength "
                  "'diminishes earlier in a transparent as opposed to "
                  "non-transparent orthography'.",
         fn=f_ran_advantage_graded_by_depth),
    dict(id="accuracy-ceiling", tag="guard", provenance="paper",
         statement="Accuracy stays near ceiling in a transparent orthography "
                   "while a deep one loses it.",
         citation="Lyytinen et al. (2015) p332: 'reading accuracy soon hits "
                  "ceiling'.",
         fn=f_accuracy_ceiling_shallow),
    dict(id="japanese-dissociation", tag="guard", provenance="paper",
         statement="A reader can be disabled in English and functional in "
                   "Japanese.",
         citation="Wydell & Butterworth (1999).",
         fn=f_japanese_dissociation),
    # PROVENANCE RELABELLED 2026-08-08, recall -> derived. Rule 7: the fact and
    # its predicate are untouched; only the label moves.
    #
    # WHY IT WAS WRONG. "recall" is defined above as memory, and a recall fact
    # "may not leave the repo". But this fact's own citation says it is internal
    # to the cost.py lambda derivation -- it is not a remembered paper at all.
    # So a load-bearing derivation, one that PINS lambda and does leave the repo,
    # sat under a tag meaning unusable. The vocabulary had three slots and no
    # slot for "derived from our own model, never empirically sourced".
    #
    # THE TWO FAIL IN OPPOSITE DIRECTIONS, which is why collapsing them hides
    # something. A "recall" fact might be true and merely unverified. A "derived"
    # fact is certainly consistent with the model -- that is what derivation
    # means -- and might be empirically EMPTY, which is exactly what this one's
    # citation admits when it says the empirical case does not distinguish the
    # routes. Reading it as "recall" understates the problem: the risk is not
    # that nobody checked, it is that there is nothing to check against.
    # ⚠ DIAGNOSED 2026-08-08, pipeline/run_kanji_route.py and 5.66. This fact
    # FAILS under every configuration, and the reason is its SCOPE, not a bug.
    #
    # The mora and kanji-word rungs trade a lambda cost against a sigma cost:
    # mora is nearly unambiguous with a 94-unit inventory but assembles
    # (A = 2.678), while kanji-word has a 5,855-unit inventory and A = 0. So
    # kanji-word wins only below a lambda that RISES with sigma, and at the
    # adopted lambda the two routes cross at sigma = 0.438. The predicate tests
    # at sigma = 0.3, which is on the kana side.
    #
    # WHY IT IS NOT JUST A BADLY CHOSEN SIGMA. This fact is the recombination
    # argument that pins lambda, and the argument needs the kanji route to be in
    # use. At the adopted lambda that holds only for sigma > 0.438 -- the more
    # impaired half of the range. For the route to be in use at a mild sigma=0.2
    # needs lambda < 8.94e-5, which is 15% of the admissible P7 band and does
    # NOT contain the adopted value.
    #
    # RESOLVED 2026-08-09, decision 2=C (the project notes). The author took BOTH
    # halves: the recombination argument is restated in prose as holding above a
    # severity, and the predicate is rewritten to test that restated scope
    # instead of one severity on the kana side. What was rejected is the cheap
    # version -- moving the test from sigma = 0.3 to sigma = 0.5 and leaving the
    # prose claiming an unqualified escape, which would pass without anything
    # true having changed. The predicate can still fail: see its docstring.
    dict(id="japanese-escape-kanji", tag="discriminating", provenance="derived",
         statement="Above a severity, Japanese protection runs through the "
                   "kanji-word route rather than kana -- the recombination "
                   "argument that fixes lambda. At the adopted lambda that "
                   "severity is 0.438, so the route serves the more impaired "
                   "half of the range.",
         citation="DERIVED, not observed. Internal to the model (cost.py "
                  "lambda derivation); the empirical case does not distinguish "
                  "the routes. A derived fact cannot fail against the model it "
                  "comes from, so its passing is not evidence.",
         fn=f_japanese_escape_is_kanji),
    dict(id="english-no-lexicon", tag="guard", provenance="paper",
         statement="An impaired English reader cannot read by a memorised "
                   "sight vocabulary alone.",
         citation="Wydell & Butterworth (1999) framing; universally assumed.",
         fn=f_english_cannot_memorise_lexicon),
    dict(id="l2-pointed-zero", tag="discriminating", provenance="search",
         statement="An L2 reader lacking Hebrew morphology is unpenalised on "
                   "pointed text.",
         citation="OBSERVED AGAINST (an internal note, 2026-12-14). Shahar-Yames & Prior "
                  "(2017), Reading and Writing 30(5):1065-1087, Table 2 p. "
                  "1075 (page image read): language-minority fifth graders "
                  "read vowelized text less accurately than native readers, "
                  "92.3% against 94.4% (p < .05). A penalty on pointed text, "
                  "not the zero this predicate asserts; the printed Table B1 "
                  "row states the observed penalty.",
         fn=f_l2_pointed_penalty_zero),
    dict(id="l2-unpointed-cost", tag="discriminating", provenance="search",
         statement="The same L2 reader is penalised on unpointed text, where "
                   "morphology carries the reading.",
         citation="Shahar-Yames & Prior (2017), Reading and Writing "
                  "30(5):1065-1087, Table 2 p. 1075 (page image read): "
                  "language-minority fifth graders read unvowelized text less "
                  "accurately than native readers, 87.8% against 91.6% "
                  "(p < .01); about 4%, against the 28% the model predicts.",
         fn=f_l2_unpointed_penalty_positive),
    dict(id="pa-irrelevant-fluency", tag="known-failure", provenance="paper",
         statement="Phonological awareness contributes essentially nothing to "
                   "reading fluency in a transparent orthography.",
         citation="CORRECTED 2026-08-18 -- the predicate below tests Finnish, "
                  "and the citation was Hebrew (search summary, paper unread) "
                  "the whole time; that mismatch is fixed, not just noted. "
                  "Khanolainen, Psyridou, Eklund, Aro & Torppa (2024), "
                  "Scientific Studies of Reading 28(5):485-509, "
                  "doi:10.1080/10888438.2024.2346323, read via open-access PMC "
                  "(PMC11346386, no page numbers in that format -- cited by "
                  "table). 200 Finnish children, growth-curve models of "
                  "reading fluency from Grade 2 to age 23: RAN (ages 5-6) is a "
                  "significant predictor at every modelled interval (beta "
                  "-.374, -.316, -.173, -.348, all p<.01 or better); "
                  "phonological awareness (age 5) is non-significant at every "
                  "one (-.073, -.014, -.013, -.117, -.119, .203, none "
                  "p<.05). The Hebrew pointed/unpointed claim this citation "
                  "used to make is UNTOUCHED by this correction and stays "
                  "open under the project notes -- it is a different "
                  "language and a different, still-unread source.",
         fn=f_pa_irrelevant_for_fluency_shallow),
    dict(id="growth-slower-in-deeper", tag="not-scored", provenance="paper",
         statement="Reading skill grows more slowly, and on a different "
                   "trajectory, in a deeper orthography.",
         citation="Caravolas, Lervag, Defior, Seidlova Malkova & Hulme (2013), "
                  "Psychological Science 24(8):1398-1407, "
                  "doi:10.1177/0956797612473122, abstract: 'the growth of "
                  "reading skills is slower and follows a different trajectory "
                  "in English than in two much more consistent orthographies "
                  "(Spanish and Czech)'. 28 months from kindergarten. FIRST "
                  "LONGITUDINAL evidence for the amplifier claim; everything "
                  "else in this repo is cross-sectional. Not scored: the model "
                  "states no growth curve, and the check used until 2026-12-22 "
                  "compared only the measured ambiguity of English and Spanish.",
         fn=f_growth_slower_in_deeper),
    dict(id="predictor-weights-invariant", tag="contested", provenance="paper",
         conflicts_with="pa-weight-rises-with-depth",
         statement="The cognitive predictors of reading do NOT differ in "
                   "importance across orthographies of differing consistency.",
         citation="Caravolas et al. (2013) PS 24(8):1398-1407 abstract: "
                  "'phoneme awareness, letter-sound knowledge, and rapid "
                  "automatized naming measured at the onset of literacy "
                  "instruction did not differ in importance as predictors of "
                  "variations in reading development among the three "
                  "languages'; and Caravolas et al. (2012) PS 23(6):678-686, "
                  "doi:10.1177/0956797611434536, same result over four "
                  "languages. DIRECTLY CONTRADICTS Ziegler et al. (2010)'s "
                  "gamma_11. Both are sourced; the literature disagrees.",
         fn=f_predictor_weights_invariant),
    dict(id="pa-weight-rises-with-depth", tag="discriminating",
         provenance="paper",
         statement="The weight on phonological skill grows as the orthography "
                   "gets deeper, across the five languages Ziegler et al. "
                   "measured.",
         citation="Ziegler et al. (2010) Psychological Science 21(4):551-559, "
                  "Table 3 p556: gamma_11 = +0.445 (p<=.05) reading speed, "
                  "+0.689 (p<=.05) reading accuracy, +0.687 (p<=.001) decoding "
                  "speed; -0.351 n.s. decoding accuracy. RETRODICTION -- "
                  "published 2010, before this model.",
         fn=f_pa_weight_rises_with_depth),
    # RETAGGED guard -> discriminating, 2026-08-01, as a direct consequence of
    # declaring `mu` free. The tag `guard` means "every configuration satisfies
    # it"; this one fails at `baseline@sane-pop`, i.e. at mu = -2.5. It read as
    # a guard only while mu = -1.0 was treated as settled -- and at mu = -1.0
    # the median English reader is above sigma*, so 87% of the population sits
    # on the accuracy floor and the fact is evaluated on the surviving 13%.
    # A fact that flips on a free parameter is discriminating by definition,
    # and calling it a guard was claiming regression protection the registry
    # was not providing. `test_guard_facts_are_guards` now enforces this.
    dict(id="pa-dominates-accuracy", tag="discriminating", provenance="paper",
         statement="Phonological skill outweighs naming speed for accuracy in "
                   "every language, transparent ones included.",
         citation="Ziegler et al. (2010) Table 2 p555: PA beta exceeds RAN beta "
                  "for reading and decoding accuracy in all five countries.",
         fn=f_pa_dominates_accuracy_everywhere),
    dict(id="pa-beats-ran-speed-finnish", tag="contested", provenance="paper",
         conflicts_with="ran-fluency-shallow",
         statement="In the most transparent orthography phonological skill "
                   "still outweighs naming speed for reading SPEED.",
         citation="Ziegler et al. (2010) Table 2 p555, Finland: reading speed "
                  "PA 0.31*** vs RAN 0.08 n.s.; decoding speed 0.18* vs 0.06 "
                  "n.s. They attribute the discrepancy with earlier work to "
                  "object rather than alphanumeric RAN, and to PA measures that "
                  "avoid ceiling (p556-557).",
         fn=f_pa_beats_ran_for_speed_in_finnish),
    dict(id="ran-not-modulated", tag="contested", provenance="paper",
         conflicts_with="ran-advantage-graded",
         statement="The naming-speed weight does not vary systematically with "
                   "orthographic depth.",
         citation="Ziegler et al. (2010) Table 3 p556: gamma_21 non-significant "
                  "for all four outcomes (0.091, 0.230, 0.341, 0.087).",
         fn=f_ran_not_modulated_by_depth),
    dict(id="pa-weight-rises-with-depth-fluency", tag="discriminating",
         provenance="paper",
         statement="The same depth modulation of the phonological-skill weight, "
                   "on the fluency channel.",
         citation="Ziegler et al. (2010) Table 3 p556: gamma_11 = +0.687 "
                  "(p<=.001) for decoding speed, their largest and most "
                  "significant modulation; +0.445 (p<=.05) for reading speed.",
         fn=f_pa_weight_rises_with_depth_fluency),
]


class PredicateError:
    """A predicate that raised. NOT a failed fact -- see score()."""

    def __init__(self, exc):
        self.exc = exc

    def __bool__(self):
        raise TypeError(
            "a PredicateError is neither True nor False; it means the check "
            "did not run. Handle it explicitly.")

    def __repr__(self):
        return f"PredicateError({self.exc!r})"


def score(config_name):
    """
    Evaluate every fact under one configuration. Returns [(fact, verdict)]
    where verdict is True, False, None (not evaluable) or a PredicateError.

    TWO BUGS THIS FUNCTION USED TO HAVE, both found on 2026-08-07 by hitting
    them, and both of the same family: they made the instrument report things it
    had not measured.

      1. `bool(fn(cfg))` collapsed None into False. A predicate returning None
         means "the model makes no crisp prediction here" -- a statement about
         the model's REACH. Printing it as `fail` claimed the model had been
         tested and got it wrong.

      2. `except Exception: (f, False)` recorded a CRASHING predicate as a
         failed fact. This is the worse one. A typo in a predicate silently
         manufactured evidence against the model, in all configurations at once,
         looking exactly like a real and consistent failure. It was found when a
         predicate written that morning referenced a helper that does not exist
         and produced five clean `fail`s across the table.

    Neither could be caught by a test that only checks the registry runs, since
    both produce well-formed output. The fix is to make the states distinct and
    make PredicateError refuse to be treated as a boolean.
    """
    cfg = CONFIGS[config_name]
    out = []
    for f in FACTS:
        try:
            v = f["fn"](cfg)
        except Exception as exc:                              # noqa: BLE001
            v = PredicateError(exc)
        else:
            v = v if v is None else bool(v)
        out.append((f, v))
    return out


def compare(names=None):
    """{fact_id: {config: bool}} across configurations."""
    names = names or list(CONFIGS)
    table = {}
    for n in names:
        for f, ok in score(n):
            table.setdefault(f["id"], {})[n] = ok
    return table
