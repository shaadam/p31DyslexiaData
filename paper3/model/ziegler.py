"""
Ziegler et al. (2010), transcribed: five orthographies, per-language weights.

WHY THIS FILE EXISTS. This project's model says the weight a reader's outcome
places on phonological skill should grow with the ambiguity of the orthography
they are reading. Ziegler et al. measured exactly that -- 1,265 Grade 2 children
across five languages chosen to span a transparency continuum -- and published
the per-language regression weights. So the test is not a prediction. It is a
RETRODICTION against a result already in print, and this file says so where it
cannot be missed.

What the comparison can and cannot show:

  CAN: whether our full-lexicon H(P|G), computed over EM-aligned chunks across
  whole words, orders the five languages the way Ziegler's depth index does, and
  whether it tracks the published phonological-awareness weights at least as
  well. Their index is ONSET entropy from Borgwaldt et al. (2005) -- first letter
  only, one letter at a time, no alignment. Ours is a different measurement of
  the same construct, so agreement is convergent validity for the pipeline and
  disagreement is a finding about one of the two measures.

  CANNOT: establish anything by significance. n = 5 languages. A correlation on
  five points has a standard error wide enough to contain almost any claim, and
  every driver in this repo that touches these numbers prints that warning
  rather than a p-value. Rank agreement over five points is a weak signal
  honestly labelled; a correlation coefficient quoted alone would be a strong
  claim dishonestly labelled.

  ALSO CANNOT: separate the model from Ziegler's own explanation. They read the
  modulation as reciprocal causation -- transparent orthographies teach
  phonemes, homogenising phonological awareness, which shrinks its correlation
  with reading. That account predicts the same ordering. Nothing here
  discriminates the two.

PROVENANCE. Every number below is transcribed by hand from the PDF, which the
author supplied. `paper`, not `recall` and not `search`. Table and page are
recorded per block so a reader can check the transcription against the source.

  Ziegler, J. C., Bertrand, D., Toth, D., Csepe, V., Reis, A., Faisca, L.,
  Saine, N., Lyytinen, H., Vaessen, A., & Blomert, L. (2010). Orthographic
  depth and its impact on universal predictors of reading: A cross-language
  investigation. Psychological Science, 21(4), 551-559.
  DOI 10.1177/0956797610363406
"""

CITATION = ("Ziegler, J. C., Bertrand, D., Toth, D., Csepe, V., Reis, A., "
            "Faisca, L., Saine, N., Lyytinen, H., Vaessen, A., & Blomert, L. "
            "(2010). Orthographic depth and its impact on universal predictors "
            "of reading: A cross-language investigation. Psychological Science, "
            "21(4), 551-559. DOI 10.1177/0956797610363406")

# --- Table 1, p552 -----------------------------------------------------------
# Onset entropy, i.e. H over the pronunciations of each WORD-INITIAL letter,
# averaged over the script. Taken from Borgwaldt, Hellwig & De Groot (2005) for
# every language except Finnish, which Ziegler et al. computed themselves from a
# Finnish text corpus and report as exactly 0.0. That 0.0 is a claim about the
# measure, not about Finnish: the same orthography returns 0.095 bits from our
# whole-word pipeline, and Lyytinen et al. (2015) call Finnish 100% consistent
# in both directions. Three sources, three numbers, one orthography.
#
# English is in their table as a reference point only. There was no English
# sample, so it has no weights and is excluded from every correlation here.
ONSET_ENTROPY = {           # lang -> (n_letters, n_phonemes, onset entropy)
    "fi": (24, 24, 0.00),
    "hu": (33, 62, 0.17),
    "nl": (30, 41, 0.23),
    "pt": (41, 31, 0.42),
    "fr": (33, 36, 0.46),
    "en": (26, 46, 0.83),   # comparison row; no sample, no weights
}

STUDY_LANGS = ["fi", "hu", "nl", "pt", "fr"]

N_CHILDREN = {"fi": 166, "hu": 139, "nl": 597, "pt": 182, "fr": 181}

# --- Table 2, p555 -----------------------------------------------------------
# Standardised beta weights from simultaneous regressions run SEPARATELY within
# each country, on within-country z scores. That within-country standardisation
# is the same move the criterion argument in piece 1 is about: it makes the
# weights comparable across countries precisely by discarding the absolute
# performance differences between them. The weights are therefore about the
# STRUCTURE of individual differences, not about how well anyone reads.
#
# Predictors: pa = phonological awareness, ran = rapid automatized naming
# (object RAN, not alphanumeric -- they say so and say it matters), pstm =
# phonological short-term memory, vocab = vocabulary, iq = nonverbal IQ.
OUTCOMES = ["reading_speed", "reading_accuracy", "decoding_speed",
            "decoding_accuracy"]

WEIGHTS = {
    "reading_speed": {
        "pa":    {"fi": 0.31, "hu": 0.49, "nl": 0.41, "pt": 0.54, "fr": 0.53},
        "ran":   {"fi": 0.08, "hu": 0.30, "nl": 0.12, "pt": 0.15, "fr": 0.11},
        "pstm":  {"fi": 0.03, "hu": 0.04, "nl": 0.04, "pt": -0.01, "fr": 0.05},
        "vocab": {"fi": 0.32, "hu": -0.12, "nl": 0.06, "pt": -0.01, "fr": 0.14},
        "iq":    {"fi": -0.05, "hu": -0.10, "nl": 0.03, "pt": 0.09, "fr": 0.03},
        "r2":    {"fi": 0.25, "hu": 0.34, "nl": 0.23, "pt": 0.41, "fr": 0.38},
    },
    "reading_accuracy": {
        "pa":    {"fi": 0.27, "hu": 0.45, "nl": 0.39, "pt": 0.49, "fr": 0.52},
        "ran":   {"fi": 0.05, "hu": 0.11, "nl": 0.05, "pt": 0.12, "fr": 0.05},
        "pstm":  {"fi": -0.26, "hu": 0.22, "nl": 0.05, "pt": 0.07, "fr": 0.08},
        "vocab": {"fi": 0.41, "hu": -0.10, "nl": 0.00, "pt": -0.02, "fr": 0.06},
        "iq":    {"fi": 0.05, "hu": -0.14, "nl": 0.05, "pt": -0.03, "fr": 0.03},
        "r2":    {"fi": 0.21, "hu": 0.28, "nl": 0.19, "pt": 0.31, "fr": 0.32},
    },
    "decoding_speed": {
        "pa":    {"fi": 0.18, "hu": 0.44, "nl": 0.33, "pt": 0.55, "fr": 0.44},
        "ran":   {"fi": 0.06, "hu": 0.29, "nl": 0.10, "pt": 0.13, "fr": 0.16},
        "pstm":  {"fi": 0.19, "hu": -0.07, "nl": 0.06, "pt": 0.01, "fr": 0.02},
        "vocab": {"fi": 0.09, "hu": -0.11, "nl": 0.00, "pt": -0.01, "fr": 0.12},
        "iq":    {"fi": -0.17, "hu": -0.13, "nl": -0.01, "pt": 0.11, "fr": 0.00},
        "r2":    {"fi": 0.05, "hu": 0.24, "nl": 0.146, "pt": 0.43, "fr": 0.24},
    },
    "decoding_accuracy": {
        "pa":    {"fi": 0.38, "hu": 0.38, "nl": 0.40, "pt": 0.43, "fr": 0.55},
        "ran":   {"fi": 0.08, "hu": 0.01, "nl": -0.06, "pt": 0.02, "fr": 0.12},
        "pstm":  {"fi": 0.11, "hu": 0.32, "nl": 0.10, "pt": 0.15, "fr": -0.01},
        "vocab": {"fi": 0.36, "hu": -0.14, "nl": 0.06, "pt": 0.02, "fr": 0.06},
        "iq":    {"fi": 0.01, "hu": -0.04, "nl": 0.08, "pt": -0.03, "fr": -0.02},
        "r2":    {"fi": 0.33, "hu": 0.26, "nl": 0.22, "pt": 0.24, "fr": 0.34},
    },
}

# --- Table 3, p556 -----------------------------------------------------------
# The multilevel model. Level 2 is entropy, so gamma_11 is the cross-level
# interaction: how much the phonological-awareness slope moves per unit of onset
# entropy. This is Ziegler et al.'s actual claim, and it is the row this project
# has been treating as its own prediction.
#
# Note the fourth column. The modulation is positive and significant for reading
# speed, reading accuracy and decoding speed, and NEGATIVE and non-significant
# for decoding accuracy. That reversal is in their published table and is not
# discussed in their text. Any statement here that "PA weight rises with depth"
# holds for three outcomes out of four.
HLM_ENTROPY_ON_PA = {           # gamma_11, with significance as printed
    "reading_speed":     (0.445, "p<=.05"),
    "reading_accuracy":  (0.689, "p<=.05"),
    "decoding_speed":    (0.687, "p<=.001"),
    "decoding_accuracy": (-0.351, "ns"),
}

HLM_ENTROPY_ON_RAN = {          # gamma_21 -- none reach significance
    "reading_speed":     (0.091, "ns"),
    "reading_accuracy":  (0.230, "ns"),
    "decoding_speed":    (0.341, "ns"),
    "decoding_accuracy": (0.087, "ns"),
}


def pa_weights(outcome="reading_accuracy"):
    """{lang: beta} for phonological awareness, study languages only."""
    return {l: WEIGHTS[outcome]["pa"][l] for l in STUDY_LANGS}


def weights_for(predictor, outcome):
    return {l: WEIGHTS[outcome][predictor][l] for l in STUDY_LANGS}


def onset_entropy(langs=None):
    return {l: ONSET_ENTROPY[l][2] for l in (langs or STUDY_LANGS)}


# --- statistics fit for five points -----------------------------------------

def _rank(xs):
    """Average ranks, so ties do not silently become an arbitrary order."""
    order = sorted(range(len(xs)), key=lambda i: xs[i])
    ranks = [0.0] * len(xs)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and xs[order[j + 1]] == xs[order[i]]:
            j += 1
        avg = (i + j) / 2.0 + 1.0
        for k in range(i, j + 1):
            ranks[order[k]] = avg
        i = j + 1
    return ranks


def pearson(xs, ys):
    n = len(xs)
    mx, my = sum(xs) / n, sum(ys) / n
    num = sum((a - mx) * (b - my) for a, b in zip(xs, ys))
    dx = sum((a - mx) ** 2 for a in xs) ** 0.5
    dy = sum((b - my) ** 2 for b in ys) ** 0.5
    return num / (dx * dy) if dx and dy else float("nan")


def spearman(xs, ys):
    return pearson(_rank(xs), _rank(ys))


def concordant_pairs(xs, ys):
    """
    (concordant, discordant, total) over all language pairs.

    Reported instead of a p-value. With five languages there are ten pairs, and
    "nine of ten pairs ordered the same way" is a statement a reader can check
    by eye and cannot mistake for an inferential claim. A correlation of 0.9 on
    five points invites exactly that mistake.
    """
    c = d = 0
    for i in range(len(xs)):
        for j in range(i + 1, len(xs)):
            s = (xs[i] - xs[j]) * (ys[i] - ys[j])
            if s > 0:
                c += 1
            elif s < 0:
                d += 1
    return c, d, len(xs) * (len(xs) - 1) // 2


def exact_rank_p(xs, ys):
    """
    Exact one-sided permutation p for Spearman: with 5! = 120 orderings this is
    enumerable, so there is no reason to approximate. The smallest attainable
    value is 1/120 = 0.0083, which is BELOW 0.05, so a small p IS attainable at
    five points and this docstring said the opposite until 2026-10-08. What five
    points cannot give is resolution: the grid holds at most two rungs under
    0.05 and its third rung is 0.0667, so one swapped pair carries a result
    across the conventional threshold. Read the pair counts, not the p.
    """
    from itertools import permutations
    obs = spearman(xs, ys)
    perms = list(permutations(ys))
    hits = sum(1 for p in perms if spearman(xs, list(p)) >= obs - 1e-12)
    return obs, hits / len(perms), len(perms)
