"""
The item-level test: pre-registered against data that was thought unfetchable,
then run when it turned out not to be.

    python3 pipeline/run_lexicon.py       -> data/lexicon_test.txt

READ THE DATE ORDER, because it is the point. Everything under THE CRITERIA
below was committed at 9de080e, when every host serving a megastudy returned 403
and the analysis genuinely could not run. The data was found afterwards, through
an aggregator on the one reachable host (see the note above LEXOPS_URL). Not one
criterion has been touched since. `git log` on this path is the audit.

WHY THIS EXISTS. Red team A1 is the project's oldest unanswered attack, and the
only one whose answer was never a matter of thinking harder:

    "Your central cross-linguistic test correlates a computed depth measure
    against published regression weights over FIVE languages. [...] The only
    real repair is item-level validation rather than language-level -- which is
    what Siegelman, Kearns & Rueckl (2020) did six years ago. The instrument
    exists; this project has not used it."

The instrument is a megastudy: tens of thousands of words, each with a mean
lexical-decision reaction time and accuracy. When this file was first written no
such file was reachable -- crr.ugent.be, lexique.org, elexicon.wustl.edu and
osf.io all return 403 through the proxy, and the OpenLexicon repository mirrors
README files rather than data. Those hosts still 403.

So the analysis was written and pre-registered before any data existed, and it
runs unchanged now that some does. That is a stronger form of this project's
usual discipline: not "criteria before I looked at the numbers" but "criteria
before the numbers were obtainable at all".

WHAT IS AND IS NOT BEING TESTED, because this is where an item-level result is
easiest to oversell. The model has two layers. Layer 1 is the grain-choice cost
function, and a megastudy CANNOT test it: reaction times for skilled adult
readers say nothing about which grain a struggling reader would select. What a
megastudy tests is the MEASURE -- whether H(pronunciation | grapheme chunk),
summed over a word, predicts how hard that word is to read. If it does not, the
entropy table is not measuring reading difficulty, and every language-level
claim built on it inherits that. If it does, layer 1 is untouched and only the
input to it has been validated.

THE CRITERIA, FIXED BEFORE ANY DATA IS AVAILABLE.

  PRIMARY PREDICTOR: per-word summed surprisal, -sum log2 P(pronunciation chunk
  | grapheme chunk), from pipeline/run_items.word_rows. One predictor, chosen in
  advance. The other columns that function returns (chunk count, syllable count,
  mean H, worst-chunk H) are EXPLORATORY and any result on them is labelled so.

  PRIMARY OUTCOME: mean lexical-decision reaction time for words.
  Accuracy is the secondary outcome and is reported the same way.

  PRIMARY TEST: change in R^2 when summed surprisal is added to a baseline of
  log word frequency and word length in letters.
  DIRECTION, fixed in advance: a word whose pronunciation is less predictable
  from its spelling should be read SLOWER and LESS accurately, so the
  coefficient must be POSITIVE on reaction time and NEGATIVE on accuracy. A
  significant coefficient with the wrong sign is a FAILURE, not a finding.

  PASSES if delta R^2 > 0.005 on reaction time with the predicted sign. That
  threshold is deliberately low: frequency and length dominate lexical decision,
  and the literature's own orthographic-consistency effects are small. A low bar
  that is stated in advance is honest; a bar chosen after seeing the number is
  not.

  FAILS at delta R^2 < 0.001, or at any delta R^2 with the wrong sign.

  Between those, INCONCLUSIVE, and that verdict is a real outcome here rather
  than a hedge -- it would mean the measure carries item-level signal too small
  to matter against the variables that actually drive reading time.

WHY THE BASELINE IS NOT NEGOTIABLE. Frequency is the largest single predictor of
lexical decision time, and word length is second. Our summed surprisal grows
with word length almost by construction -- more chunks, more surprisal -- so a
raw correlation between surprisal and reaction time would be substantially a
length effect wearing a different name. Any version of this analysis without
both controls is measuring the wrong thing and would "succeed" for the wrong
reason. This is the failure mode the pre-registration exists to prevent.

WHICH DATASET, AND THE MISMATCH EACH ONE CARRIES.

  English Lexicon Project (Balota et al. 2007). PREFERRED, because our English
  alignments come from CMUdict, which is American, and the ELP is American.
  40,481 words with lexical decision and naming.

  British Lexicon Project (Keuleers, Lacey, Rastle & Brysbaert 2012). Usable,
  and the mismatch must be reported rather than absorbed: British reaction times
  against American transcriptions means every word where the two accents differ
  in vowel or rhoticity contributes a predictor computed for the wrong
  pronunciation. That is a bias TOWARD the null, so a positive result under BLP
  is conservative and a null result under BLP is uninformative about the
  measure.

Either is loaded by sniffing column names; neither is assumed.

WHY ORDINARY LEAST SQUARES AND NOT A MIXED-EFFECTS MODEL. The standard advice
for megastudy analysis is lme4 with crossed random effects for items and
participants, and that advice is right -- for TRIAL-level data, where each row
is one participant seeing one word and the random effects absorb the
by-participant and by-item variance. The ELP and BLP ITEM files are already
aggregated: one row per word, the by-participant variance averaged out before
we see it. There are no participants left to model. Fitting a mixed model to
item means would be modelling a random effect with one observation per level.

So OLS on item means is the correct instrument for this file, not a weaker
substitute for one this project cannot run. What is genuinely lost by using item
means is the ability to weight words by how many participants contributed and
how variable they were -- a word with 25 responses and one with 30 count the
same here. If a trial-level file ever arrives, that is the reason to revisit
this, and lme4's absence is not.

This also keeps rule 1 intact: numpy does least squares, and no analysis
dependency is added for a result whose honest form is one delta R-squared.

===========================================================================
SECOND LANGUAGE: FRENCH. PRE-REGISTERED 2026-08-01, WHILE THE FILE IS ABSENT.
===========================================================================

Read the date order here too. `data/raw/` contains no French item file at the
commit that introduced this section; `git log` on this path is the audit, and
the criteria below were fixed before any French reaction time was in reach.
This is the same discipline the English test ran under, applied a second time
rather than assumed to carry over.

WHY A SECOND LANGUAGE, AND WHY IT IS THE POINT. Both 5.26 and 5.27 close with
*n = 1 language*, and red team A1 -- the project's oldest unanswered attack --
is aimed squarely at the cross-linguistic comparison. An English item-level
result does not touch it. A second language does, and it is the only route to
A1 that does not require more languages with published prevalence rates.

WHY FRENCH AND NOT DUTCH, decided 2026-08-01 (the project notes section 7 item 8).
Both have committed alignments, so the choice turns on which way the
transcription bias runs. Against the hand-dictionary reference matched on word
length, espeak French sits at 0.74x -- it UNDER-reports ambiguity --
while espeak Dutch sits at 1.16x, above the CMUdict control's 0.96x. So a
positive French result is conservative and a null one is uninformative about
the measure, exactly the asymmetry already recorded for BLP above. A positive
Dutch result would have run in the direction that flatters.

THE CRITERIA, AND THEY ARE THE ENGLISH ONES UNCHANGED.

  PASS_DELTA_R2 = 0.005, FAIL_DELTA_R2 = 0.001, between them INCONCLUSIVE.
  Predictor: per-word summed surprisal. Outcome: mean lexical-decision RT,
  accuracy secondary. Baseline: log frequency + length in letters. Direction:
  POSITIVE on reaction time, NEGATIVE on accuracy; right size with the wrong
  sign is a FAILURE.

  **The bars are REUSED, not re-chosen, and that is deliberate.** They were set
  blind for English before any megastudy was reachable. French `H` is lower
  than English `H`, so the effect being tested is plausibly smaller, and the
  obvious temptation is a lower French bar. Inventing one now -- after seeing
  English come back at 0.0038 -- would be choosing a threshold with a related
  number in hand, which is the failure the whole pre-registration exists to
  prevent. If the same bar is too strict for French, the honest outcome is
  INCONCLUSIVE and a note that the bar was English-calibrated.

THE FREQUENCY CONTROL, which is the one place French is not simply English
again. The baseline is non-negotiable for the reason given above, and the FLP
item file is not guaranteed to carry a frequency column. If it does, it is
sniffed like any other. If it does not, the fallback is
`corpora.fetch_wordlist("fr")` -- the OpenSubtitles list cached at
`data/raw/fr_50k.txt`, which is the SAME corpus that built `data/align_fr.txt`.
That is a defensible control and arguably a better-matched one than an external
frequency norm, since predictor and control then come from one lexicon. Raw
counts are logged; they are not already on a log scale, unlike Zipf. **Which
source was used is printed on the face of the report**, because a baseline
assembled from a different corpus than the reader expects is exactly the kind
of thing that should not have to be inferred.

===========================================================================
SECOND OUTCOME: NAMING. PRE-REGISTERED 2026-08-09, BEFORE THE FILE IS IN HAND.
===========================================================================

Read the date order a third time. `data/raw/` holds no file with a naming
column at the commit that introduces this section, and the aggregator this
project uses does not carry one: LexOPS ships 68 columns, of which the outcome
columns are RT.ELP, Accuracy.ELP, RT.BLP and Accuracy.BLP -- all lexical
decision. So the criteria below are fixed while the data is out of reach, which
is the same discipline the English and French tests ran under.

WHY A SECOND OUTCOME AT ALL, AND WHY THIS IS THE DANGEROUS ONE. Section an earlier note's
English result was INCONCLUSIVE and the French one FAILED, both on
lexical-decision reaction time. Lim, O'Brien and Onnis (2024) report that
feedforward consistency -- spelling to sound, which is the direction our `H`
measures -- affects NAMING and not lexical decision. So the primary outcome was
plausibly the wrong task for the measure, and naming is the right one.

That reasoning also makes this the textbook way to manufacture a pass: run a
second outcome after the first disappoints, and choose its bar with the first
number in hand. Two guards, both stated before any naming datum exists.

  1. THE BARS ARE THE ENGLISH ONES, UNCHANGED AND UNCHOSEN. PASS_DELTA_R2 =
     0.005, FAIL_DELTA_R2 = 0.001, between them INCONCLUSIVE. They were set
     blind at 9de080e. They are not re-derived for naming, and the fact that
     naming reaction times are more variable than lexical-decision ones is NOT
     grounds to lower them after the fact. If the bar is wrong for naming, the
     honest outcome is INCONCLUSIVE with a note.

  2. THE STAKES RUN AGAINST US, and that is why the outcome is worth running.
     Lim et al.'s result says naming is where a feedforward measure SHOULD
     work. A null on lexical decision is uninformative about the measure; a
     null on naming is not. So this test can hurt more than the one it
     follows, and a FAIL here is evidence against the entropy table in a way
     5.40 never was.

  PREDICTOR: unchanged -- per-word summed surprisal.
  OUTCOME: mean naming reaction time (ELP `I_NMG_Mean_RT`), with mean naming
     accuracy (`I_NMG_Mean_Accuracy`) as the secondary.
  BASELINE: unchanged -- log word frequency and length in letters.
  DIRECTION: POSITIVE on naming reaction time, NEGATIVE on naming accuracy. A
     significant coefficient with the wrong sign is a FAILURE, not a finding.

  ONE THING THE NAMING OUTCOME NEEDS THAT LEXICAL DECISION DID NOT: naming
  reaction time carries an articulatory component the frequency-and-length
  baseline does not control. A word beginning with a plosive trips a voice key
  sooner than one beginning with a fricative, whatever its spelling does.

  AMENDED 2026-08-09, SAME DAY, BEFORE ANY NAMING DATUM IS IN HAND. The first
  version of this section recorded that as an uncorrected limitation, on the
  grounds that correcting it needs a phoneme classification that is itself a
  modelling choice. Reading Balota et al. (2007) the same afternoon showed that
  reasoning to be wrong twice over. The ELP measured naming with an electronic
  voice relay modelled after the Gerbrands G1341T, and the paper cites Kessler,
  Treiman and Mullennix (2002), "Phonetic biases in voice key response time
  measurements", *Journal of Memory and Language* 47:145-171, for the bias by
  name. It also reports (p446, from Spieler & Balota 1997) that log frequency,
  neighbourhood density, orthographic length and PHONOLOGICAL ONSET together
  account for 42% of item-level variance in naming. Onset is not an exotic
  correction here; it is one of the four standard predictors, named by the
  source.

  So the naming baseline is frequency + length + INITIAL PHONEME, the last as
  one indicator per distinct initial phoneme taken from this project's own
  alignments. No phonetic taxonomy is imposed -- no plosive/fricative classes,
  no sonority scale -- because any such grouping would be a modelling choice,
  and identity coding needs none. The lexical-decision baseline is NOT touched:
  there is no voice key in a button press, and changing it would move a
  published result for no reason.

  THE BAR IS UNCHANGED at 0.005 / 0.001. The amendment makes the test HARDER by
  strengthening the baseline the predictor must improve on, which is the only
  direction an amendment may run once bars exist. It is dated, and the data is
  still not here.

WHAT TO SUPPLY FOR IT. The English Lexicon Project by-item file, `elp_items.csv`
(or `elp.csv`), dropped into `data/raw/`. It carries both outcomes, so the
lexical-decision test reruns from the same file and the two become comparable
on identical items. Reference:

  Balota, D. A., Yap, M. J., Cortese, M. J., Hutchison, K. A., Kessler, B.,
  Loftis, B., Neely, J. H., Nelson, D. L., Simpson, G. B., & Treiman, R.
  (2007). The English Lexicon Project. *Behavior Research Methods*, 39(3),
  445-459. doi:10.3758/BF03193014

  Served from elexicon.wustl.edu, which returns 403 through this session's
  proxy. Nothing here downloads it.

WHAT TO SUPPLY. `FLP.words.csv` from Ferrand, New, Brysbaert, Keuleers, Bonin,
Meot, Augustinova & Pallier (2010), "The French Lexicon Project: Lexical
decision data for 38,840 French words and 38,840 pseudowords", Behavior
Research Methods 42(2):488-496, DOI 10.3758/BRM.42.2.488. Dropped into
`data/raw/`, `python3 pipeline/run_lexicon.py fr` runs it. Column names are
sniffed, so no renaming is needed. The file is served from lexique.org, which
403s through this session's proxy; `chrplr/openlexicon` on GitHub is reachable
but mirrors the README and the processing scripts, whose input is that same
host.
"""
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)

DATA = os.path.join(ROOT, "data")
RAW = os.path.join(DATA, "raw")

# Where a supplied file is looked for, in order. Nothing is downloaded: every
# host that serves these returns 403 through this session's proxy.
CANDIDATES = ("lexops.rda", "elp_items.csv", "elp.csv", "blp-items.txt",
              "blp.txt", "lexicon_items.csv", "lexicon_items.tsv")

# THE DATA TURNED OUT TO BE REACHABLE AFTER ALL, and the criteria above were
# committed before it was (9de080e). Not one of them has been touched since.
#
# LexOPS (Taylor, Beith & Sereno 2020, Behav Res Methods 52:2372-2382) bundles a
# lexicon whose columns include RT.ELP, Accuracy.ELP, RT.BLP and Accuracy.BLP,
# already joined to a word list, and it is served from raw.githubusercontent.com
# -- the one host that passes this session's proxy. What blocked the analysis was
# never access; it was that the file is an xz-compressed RData blob and this
# project has no R. pipeline/rdata.py reads it in ~150 lines rather than adding a
# CRAN dependency.
#
# PROVENANCE IS THREE DEEP AND ALL THREE MUST BE CITED. The reaction times are
# the English Lexicon Project's (Balota et al. 2007) and the British Lexicon
# Project's (Keuleers et al. 2012); the frequencies are SUBTLEX; LexOPS is the
# aggregator. Using an aggregator means trusting its join, which is one more
# link than fetching ELP directly would have been, and that is a real cost
# rather than a formality -- a wrong join would silently pair our surprisal with
# another word's reaction time.
# The dataset moved out of the LexOPS package into its own repository,
# lexopsdata; the old path now returns 404. The file at the new path
# (14,394,940 bytes, sha256 b7d2fedf...078c, fetched 2026-12-04) reproduces
# data/lexicon_test.txt and data/length_test.txt byte for byte.
LEXOPS_URL = ("https://raw.githubusercontent.com/JackEdTaylor/lexopsdata/master/"
              "data/lexops.rda")

# Column-name candidates, lowercased. Sniffed rather than hardcoded, because
# ELP and BLP disagree on all three and a wrong guess would silently regress
# against the wrong column.
WORD_COLS = ("word", "spelling", "string", "item")
# ELP FIRST, in both lists, because the pre-registration names ELP as the
# primary and our alignments are CMUdict/American. BLP is the fallback and its
# accent mismatch is reported when it is the one used.
# `i_nmg_mean_rt` WAS IN THIS LIST and was removed 2026-08-09. It is the ELP's
# NAMING column, and sitting here it would have satisfied the LEXICAL-DECISION
# test on any file whose lexical-decision column this list happened to miss --
# silently answering a different question than the pre-registration names. It
# now lives in NAMING_RT_COLS and is reachable only by asking for it.
RT_COLS = ("rt.elp", "rt", "i_mean_rt", "mean_rt", "rt.mean", "lexdec_rt",
           "rt.blp")
ACC_COLS = ("accuracy.elp", "accuracy", "i_mean_accuracy", "mean_accuracy",
            "acc", "pct_correct", "accuracy.blp")
# The naming outcome, kept in SEPARATE lists rather than appended to the two
# above. Appending would let a naming column satisfy the lexical-decision test
# whenever the lexical-decision column happened to be missing, which is the
# outcome switch the 2026-08-09 pre-registration exists to keep visible. The
# outcome is selected explicitly at the command line; it is never inferred.
NAMING_RT_COLS = ("i_nmg_mean_rt", "nmg_mean_rt", "naming_rt", "rt.naming",
                  "rt_naming")
NAMING_ACC_COLS = ("i_nmg_mean_accuracy", "nmg_mean_accuracy",
                   "naming_accuracy", "accuracy.naming")
# Zipf is ALREADY log10 frequency per billion, so it satisfies the
# pre-registered "log word frequency" directly and must not be logged twice.
FREQ_COLS = ("zipf.subtlex_us", "zipf.subtlex_uk", "log_freq", "lgsubtlwf",
             "subtlwf", "freq", "logfreq", "bnc_freq", "celex_freq", "subtlex")
ALREADY_LOG = ("zipf.subtlex_us", "zipf.subtlex_uk", "log_freq", "logfreq",
               "lgsubtlwf")

# Pre-registered thresholds. Not to be edited once data exists.
# ONE SET, SHARED BY EVERY LANGUAGE. See the French section of the docstring for
# why these are reused rather than re-chosen per language.
PASS_DELTA_R2 = 0.005
FAIL_DELTA_R2 = 0.001

# Per-language item files, looked for in order. Nothing is downloaded except
# LexOPS, which is the one host that passes.
LANG_FILES = {
    "en": CANDIDATES,
    "fr": ("FLP.words.csv", "flp_words.csv", "flp.csv"),
    "nl": ("dlp-items.txt", "dlp_items.txt", "dlp.txt"),
}

# Columns whose value marks a row as a NONWORD, and the values that do it.
# The Dutch Lexicon Project ships words and nonwords in ONE by-item file --
# 14,089 of each -- where ELP-via-LexOPS and the FLP words file ship words
# only. Without this filter the nonwords would be carried into the join and
# silently dropped there, because a nonword has no entry in data/align_nl.txt;
# the result would have been right by accident. It is filtered explicitly so
# the count printed in the report is the count that was tested.
LEXICALITY_COLS = ("lexicality", "lexical", "type", "wordtype")
NONWORD_VALUES = {"n", "nw", "nonword", "non-word", "pseudoword", "pw", "0"}


def find_file(lang="en"):
    """The supplied megastudy file for `lang`, or None. Nothing is fetched."""
    for p in find_files(lang):
        return p
    return None


def find_files(lang="en"):
    """
    Every supplied megastudy file for `lang`, in candidate order.

    WHY A LIST AND NOT THE FIRST HIT. `lexops.rda` is first in the English
    candidates and carries lexical-decision outcomes only, so once it has been
    downloaded it SHADOWED the ELP item file for the naming outcome: the
    naming run reported "no data" with the data sitting in the same directory.
    Found 2026-08-09 by running the naming path against a synthetic ELP file.
    The caller now walks this list and takes the first file that actually
    yields the outcome it asked for.
    """
    out = []
    for name in LANG_FILES.get(lang, ()):
        p = os.path.join(RAW, name)
        if os.path.exists(p):
            out.append(p)
    return out


def corpus_frequency(lang):
    """
    {word: raw count} from the frequency list that built this language's
    alignments, or {} if it cannot be loaded.

    The fallback control when an item file carries no frequency column -- see
    the docstring. Deliberately the SAME corpus as data/align_<lang>.txt, so
    predictor and control come from one lexicon.
    """
    try:
        from pipeline.corpora import fetch_wordlist
        return {w.lower(): c for w, c in fetch_wordlist(lang)}
    except Exception:                                         # noqa: BLE001
        return {}


def missing_message(lang="en", outcome="lexdec"):
    if lang == "en" and outcome == "naming":
        return "\n".join(["Item-level test (English, NAMING): NO DATA",
                          "=" * 74, ""]
                         + naming_missing_lines("no megastudy file"))
    if lang == "nl":
        return "\n".join([
            "Item-level test (Dutch): NO DATA",
            "=" * 74,
            "",
            "TO RUN IT, drop this into data/raw/ and re-run",
            "`python3 pipeline/run_lexicon.py nl`:",
            "",
            "  dlp-items.txt -- Dutch Lexicon Project by-item table",
            "    Keuleers, Diependaele & Brysbaert (2010), 'Practice effects in",
            "    large-scale visual word recognition studies: A lexical decision",
            "    study on 14,000 Dutch mono- and disyllabic words and nonwords',",
            "    Frontiers in Psychology 1:174.",
            "",
            "    Supplied by the author 2026-08-06 from the project's OSF",
            "    deposit, https://osf.io/uw7t6/ . crr.ugent.be 403s through this",
            "    proxy and osf.io does not resolve from it at all, so this file",
            "    cannot be fetched by a session.",
            "",
            "    NOT committed: no licence travelled with the file and none",
            "    could be checked from here, so it is outside the .gitignore",
            "    exception that carries FLP.words.csv and the Hess deposit.",
            "",
            "It ships WORDS AND NONWORDS in one table -- 14,089 of each -- unlike",
            "the English and French files. load_items filters on the lexicality",
            "column; without that the nonwords are dropped later by the join and",
            "the answer comes out right for the wrong reason.",
        ])
    if lang == "fr":
        return "\n".join([
            "Item-level test (French): NO DATA",
            "=" * 74,
            "",
            "Pre-registered 2026-08-01 while this file was absent; the criteria",
            "are in this module's docstring and git log on this path is the",
            "audit. Nothing here has been touched since.",
            "",
            "TO RUN IT, drop this into data/raw/ and re-run",
            "`python3 pipeline/run_lexicon.py fr`:",
            "",
            "  FLP.words.csv -- French Lexicon Project item file",
            "    Ferrand, New, Brysbaert, Keuleers, Bonin, Meot, Augustinova &",
            "    Pallier (2010), 'The French Lexicon Project: Lexical decision",
            "    data for 38,840 French words and 38,840 pseudowords',",
            "    Behavior Research Methods 42(2):488-496.",
            "    DOI 10.3758/BRM.42.2.488",
            "",
            "    Served from lexique.org, which 403s through this proxy.",
            "    chrplr/openlexicon on GitHub is reachable but mirrors the",
            "    README and the processing scripts, whose input is that host.",
            "",
            "Column names are sniffed, so no renaming is needed. A frequency",
            "column is used if present; if absent the baseline falls back to",
            "data/raw/fr_50k.txt, the corpus that built data/align_fr.txt, and",
            "the report says which was used.",
        ])
    return "\n".join([
        "Item-level test: NO DATA",
        "=" * 74,
        "",
        "This analysis is pre-registered and cannot run: no megastudy file is",
        "present, and none can be fetched from this session. crr.ugent.be,",
        "lexique.org, elexicon.wustl.edu and osf.io all return 403 through the",
        "proxy; raw.githubusercontent.com passes but OpenLexicon mirrors the",
        "README *and the processing code* rather than data -- its scripts read",
        "results.utf8.csv from lexique.org, which is one of the hosts that 403s.",
        "",
        "TO RUN IT, drop ONE of these into data/raw/ and re-run:",
        "",
        "  PREFERRED -- English Lexicon Project item file, as elp_items.csv",
        "    http://elexicon.wustl.edu -> item-level means for words.",
        "    Needs at minimum: the spelling, mean lexical-decision RT, mean",
        "    accuracy, and a frequency column. Extra columns are ignored.",
        "    American English, which matches our CMUdict alignments.",
        "",
        "  ACCEPTABLE -- British Lexicon Project, as blp-items.txt",
        "    http://crr.ugent.be/blp/txt/",
        "    Same minimum columns. British RTs against American transcriptions",
        "    biases TOWARD the null, so a positive result is conservative and a",
        "    null result is uninformative -- the report says so on its face.",
        "",
        "Column names are sniffed, so no renaming is needed.",
        "The criteria are in this file's docstring and were committed before any",
        "data was obtainable; git log on this path is the audit.",
    ])


def fetch_lexops():
    """Download the LexOPS lexicon into data/raw/ if it is not already there."""
    import urllib.request
    os.makedirs(RAW, exist_ok=True)
    p = os.path.join(RAW, "lexops.rda")
    if not os.path.exists(p):
        urllib.request.urlretrieve(LEXOPS_URL, p)
    return p


def initial_phonemes(lang):
    """
    {word: first phoneme} from this language's committed alignment.

    The naming baseline's articulation control (docstring amendment,
    2026-08-09). Identity coding, so no phonetic taxonomy is imposed: a
    plosive/fricative grouping would be a modelling choice, and the bias the
    control exists for is a property of the segment that trips the voice key.
    """
    from pipeline.run_items import read_alignment_file

    path = os.path.join(DATA, f"align_{lang}.txt")
    if not os.path.exists(path):
        return {}
    out = {}
    for chunks in read_alignment_file(path):
        if not chunks:
            continue
        word = "".join(gc for gc, _pc in chunks).lower()
        first = (chunks[0][1] or "").split()
        if first:
            out[word] = first[0]
    return out


def outcome_cols(outcome):
    """(rt candidates, accuracy candidates) for the named outcome."""
    if outcome == "naming":
        return NAMING_RT_COLS, NAMING_ACC_COLS
    return RT_COLS, ACC_COLS


def load_rdata_items(path, outcome="lexdec"):
    """[(word, rt, accuracy, freq)] from an .rda lexicon."""
    from pipeline.rdata import as_columns, read_rdata

    rt_cands, acc_cands = outcome_cols(outcome)
    objs = read_rdata(path)
    if not objs:
        return None, (None, None, None, None)
    cols = as_columns(list(objs.values())[0])
    low = {k.lower(): k for k in cols}

    def pick(cands):
        for c in cands:
            if c in low:
                return low[c]
        return None

    wcol, rcol = pick(WORD_COLS), pick(rt_cands)
    acol, fcol = pick(acc_cands), pick(FREQ_COLS)
    if not wcol or not rcol:
        return None, (wcol, rcol, acol, fcol)

    words = cols[wcol]
    rts, accs, freqs = cols.get(rcol), cols.get(acol), cols.get(fcol)

    def ok(v):
        return v is not None and v == v          # NaN fails the self-equality

    out = []
    for i, w in enumerate(words):
        if not w or not str(w).isalpha():
            continue
        rt = rts[i] if rts else None
        if not ok(rt):
            continue
        a = accs[i] if accs else None
        f = freqs[i] if freqs else None
        out.append((str(w).lower(), rt, a if ok(a) else None,
                    f if ok(f) else None))
    return out, (wcol, rcol, acol, fcol)


def load_items(path, outcome="lexdec"):
    """[(word, rt, accuracy, freq)] with whatever columns the file provides."""
    if path.endswith((".rda", ".RData")):
        return load_rdata_items(path, outcome)
    rt_cands, acc_cands = outcome_cols(outcome)
    import csv as _csv
    delim = "\t" if path.endswith((".txt", ".tsv")) else ","
    with open(path, encoding="utf-8", errors="replace") as fh:
        rdr = _csv.DictReader(fh, delimiter=delim)
        head = {(h or "").strip().lower(): h for h in (rdr.fieldnames or [])}

        def pick(cands):
            for c in cands:
                if c in head:
                    return head[c]
            return None

        wcol, rcol = pick(WORD_COLS), pick(rt_cands)
        acol, fcol = pick(acc_cands), pick(FREQ_COLS)
        lcol = pick(LEXICALITY_COLS)
        if not wcol or not rcol:
            return None, (wcol, rcol, acol, fcol)
        out = []
        for r in rdr:
            w = (r.get(wcol) or "").strip().lower()
            if not w or not w.isalpha():
                continue
            if lcol and (r.get(lcol) or "").strip().lower() in NONWORD_VALUES:
                continue

            def num(col):
                if not col:
                    return None
                try:
                    return float((r.get(col) or "").strip())
                except ValueError:
                    return None

            rt, acc, fq = num(rcol), num(acol), num(fcol)
            if rt is None:
                continue
            out.append((w, rt, acc, fq))
    return out, (wcol, rcol, acol, fcol)


def ols(X, y):
    """Least squares with an intercept. Returns (coefficients, R^2)."""
    import numpy as np
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float)
    A = np.hstack([np.ones((len(X), 1)), X])
    beta, *_ = np.linalg.lstsq(A, y, rcond=None)
    pred = A @ beta
    ss_res = float(((y - pred) ** 2).sum())
    ss_tot = float(((y - y.mean()) ** 2).sum())
    return beta, (1.0 - ss_res / ss_tot if ss_tot else 0.0)


def report(lang="en", outcome="lexdec"):
    import numpy as np
    from pipeline.run_items import word_rows

    task = "naming" if outcome == "naming" else "lexical decision"
    paths = find_files(lang)
    if not paths:
        try:
            if lang != "en":
                raise FileNotFoundError(lang)
            paths = [fetch_lexops()]
        except Exception:                                     # noqa: BLE001
            return missing_message(lang, outcome)

    # First file that yields the OUTCOME asked for, not merely the first file.
    path, items, cols = paths[0], None, (None, None, None, None)
    for p in paths:
        got, c = load_items(p, outcome)
        if got is not None:
            path, items, cols = p, got, c
            break
    if items is None:
        items, cols = load_items(path, outcome)
    lines, A = [], None
    lines = []
    A = lines.append
    A(f"Item-level test -- outcome: {task.upper()}")
    A("=" * 74)
    A("")
    A(f"Data: {os.path.basename(path)}")
    A(f"Columns used: word={cols[0]}, rt={cols[1]}, accuracy={cols[2]}, "
      f"frequency={cols[3]}")
    if items is None:
        A("")
        if outcome == "naming":
            return "\n".join(lines + [""] + naming_missing_lines(path))
        A("  Could not identify a word column and an RT column. Nothing was")
        A("  regressed. Add the column names to WORD_COLS / RT_COLS rather than")
        A("  renaming the file, so the next dataset works too.")
        return "\n".join(lines)
    A("")

    rows, _res = word_rows(lang)
    if not rows:
        A(f"  data/align_{lang}.txt is missing; run pipeline/run_entropy.py {lang}.")
        return "\n".join(lines)
    ours = {g.lower(): (nchunks, surp) for g, nchunks, _nsyl, surp, *_ in rows}

    joined = [(w, rt, acc, fq, ours[w][1], len(w))
              for (w, rt, acc, fq) in items if w in ours]
    A(f"  megastudy items: {len(items):,}")
    A(f"  our aligned words: {len(ours):,}")
    A(f"  joined: {len(joined):,} "
      f"({100 * len(joined) / max(1, len(items)):.1f}% of the megastudy)")
    if len(joined) < 500:
        A("")
        A("  Too few words joined to say anything. Not run.")
        return "\n".join(lines)
    A("")

    # Frequency fallback. Only reachable when the item file carries NO
    # frequency column at all, which LexOPS does, so the English path cannot
    # enter this branch and its output is unchanged by it.
    if cols[3] is None:
        cf = corpus_frequency(lang)
        if cf:
            joined = [(w, rt, acc, cf.get(w), surp, ln)
                      for (w, rt, acc, _fq, surp, ln) in joined]
            A(f"  no frequency column in the item file; baseline uses")
            A(f"  data/raw/{lang}_50k.txt -- the SAME corpus that built")
            A(f"  data/align_{lang}.txt. Raw counts, so they are logged.")
            A("")

    has_freq = all(r[3] is not None for r in joined)
    if not has_freq:
        joined = [r for r in joined if r[3] is not None]
        A(f"  rows without a frequency value dropped; {len(joined):,} remain.")
        A("  THE BASELINE IS NOT OPTIONAL -- see the docstring. Without a")
        A("  frequency control the primary test is not the pre-registered one.")
        if len(joined) < 500:
            A("  Too few remain. Not run.")
            return "\n".join(lines)
        A("")

    already_log = (cols[3] or "").lower() in ALREADY_LOG

    def freq_val(f):
        if f is None:
            return 0.0
        # Zipf and the other log columns are ALREADY on a log scale. Logging a
        # Zipf value again would compress the strongest control in the baseline
        # and make the primary test easier to pass, which is the direction that
        # matters.
        return f if already_log else (math.log10(f + 1.0) if f > -1 else 0.0)

    # The naming baseline carries one indicator per distinct initial phoneme --
    # see the 2026-08-09 amendment in the docstring. It is added to BOTH the
    # baseline and the full model, so the delta R^2 the verdict reads is the
    # improvement surplus to articulation rather than partly made of it. The
    # lexical-decision path never enters this branch: a button press has no
    # voice key.
    onset_cols = []
    if outcome == "naming":
        firsts = initial_phonemes(lang)
        seen = {}
        for r in joined:
            p = firsts.get(r[0])
            seen[p] = seen.get(p, 0) + 1
        # Drop the commonest as the reference level, or the indicators are
        # collinear with the intercept.
        ref = max(seen, key=lambda k: seen[k]) if seen else None
        levels = sorted(k for k in seen if k is not None and k != ref)
        onset_cols = [(p, [1.0 if firsts.get(r[0]) == p else 0.0
                           for r in joined]) for p in levels]
        A(f"  naming baseline carries {len(levels)} initial-phoneme indicators "
          f"(reference: {ref}); {sum(1 for r in joined if firsts.get(r[0]) is None):,} "
          f"words have no aligned onset and take the reference level.")
        A("  Amendment dated 2026-08-09, before any naming datum -- Balota et")
        A("  al. (2007) report phonological onset as one of four standard")
        A("  item-level predictors of naming, citing Kessler, Treiman &")
        A("  Mullennix (2002) for the voice-key bias.")
        A("")

    def with_onsets(rowsX):
        if not onset_cols:
            return rowsX
        return [row + [col[i] for _p, col in onset_cols]
                for i, row in enumerate(rowsX)]

    base_X = [[freq_val(r[3]), r[5]] for r in joined]
    full_X = [[freq_val(r[3]), r[5], r[4]] for r in joined]

    A("-" * 74)
    A(f"PRIMARY: {task} reaction time")
    A("-" * 74)
    y = [r[1] for r in joined]
    _b0, r2_base = ols(with_onsets(base_X), y)
    beta, r2_full = ols(with_onsets(full_X), y)
    d = r2_full - r2_base
    # Index 3, not -1: intercept, frequency, length, SURPRISAL, then any
    # onset indicators. Reading beta[-1] here would report an initial-phoneme
    # dummy's coefficient as the predictor's, and the sign clause is a FAIL
    # condition, so that would have been a wrong verdict rather than a wrong
    # label.
    coef = beta[3]
    A(f"  baseline (log frequency + length"
      f"{' + initial phoneme' if onset_cols else ''})   R^2 = {r2_base:.4f}")
    A(f"  + summed surprisal                  R^2 = {r2_full:.4f}")
    A(f"  delta R^2 = {d:.4f}   coefficient = {coef:+.4f}")
    A("")
    right_sign = coef > 0
    if not right_sign:
        v = "FAIL"
        why = ("the coefficient has the WRONG SIGN: less predictable words come "
               "out FASTER, which the pre-registration records as a failure "
               "rather than a finding")
    elif d > PASS_DELTA_R2:
        v = "PASS"
        why = (f"delta R^2 {d:.4f} exceeds the pre-registered {PASS_DELTA_R2}, "
               "with the predicted sign")
    elif d < FAIL_DELTA_R2:
        v = "FAIL"
        why = (f"delta R^2 {d:.4f} is below the pre-registered "
               f"{FAIL_DELTA_R2}: no usable item-level signal")
    else:
        v = "INCONCLUSIVE"
        why = ("between the pre-registered bounds -- real signal, too small to "
               "matter against frequency and length")
    A(f"  VERDICT: {v} -- {why}")
    A("")

    accs = [r for r in joined if r[2] is not None]
    if len(accs) >= 500:
        A("-" * 74)
        A(f"SECONDARY: {task} accuracy")
        A("-" * 74)
        ya = [r[2] for r in accs]
        # The onset indicators are built over `joined`; the accuracy block
        # drops rows, so they are rebuilt for this subset rather than sliced.
        keep = [i for i, r in enumerate(joined) if r[2] is not None]
        def sub_onsets(rowsX):
            if not onset_cols:
                return rowsX
            return [row + [col[i] for _p, col in onset_cols]
                    for row, i in zip(rowsX, keep)]
        _b, r2b = ols(sub_onsets([[freq_val(r[3]), r[5]] for r in accs]), ya)
        bb, r2f = ols(sub_onsets([[freq_val(r[3]), r[5], r[4]] for r in accs]),
                      ya)
        acc_coef = bb[3]
        A(f"  baseline R^2 = {r2b:.4f}   + surprisal R^2 = {r2f:.4f}   "
          f"delta = {r2f - r2b:.4f}   coefficient = {acc_coef:+.4f}")
        A("  Predicted sign is NEGATIVE: less predictable words, lower accuracy.")
        A(f"  Sign is {'as predicted' if acc_coef < 0 else 'WRONG'}.")
        A("")

    # EXPLORATORY, and the label is doing real work. These were named in the
    # pre-registration as exploratory precisely so that running them after an
    # inconclusive primary cannot be mistaken for the primary. None of them is
    # the pre-registered test and none changes its verdict.
    A("-" * 74)
    A("EXPLORATORY (pre-registered as such; NOT the test)")
    A("-" * 74)
    by_word = {g.lower(): (nch, nsyl, surp, meanh, worsth)
               for g, nch, nsyl, surp, meanh, worsth, _w in rows}
    alts = [("chunk count", 0), ("syllable count", 1),
            ("mean H per chunk", 3), ("worst-chunk H", 4)]
    A(f"  {'predictor':<20}{'delta R^2':>11}{'coef':>10}   sign")
    for label, idx in alts:
        sub = [(r, by_word[r[0]][idx]) for r in joined if r[0] in by_word]
        if len(sub) < 500:
            continue
        yv = [r[1] for r, _v in sub]
        b = [[freq_val(r[3]), r[5]] for r, _v in sub]
        f = [[freq_val(r[3]), r[5], v] for r, v in sub]
        _bb, r2b = ols(b, yv)
        cc, r2f = ols(f, yv)
        A(f"  {label:<20}{r2f - r2b:>11.4f}{cc[-1]:>+10.4f}   "
          f"{'as predicted' if cc[-1] > 0 else 'WRONG'}")
    A("")
    A("  Reported because the pre-registration said they would be, not because")
    A("  the primary was inconclusive. If any of these beats the primary that")
    A("  is a hypothesis for a future dataset, not a result on this one.")
    A("")

    A("-" * 74)
    A("What this does and does not settle")
    A("-" * 74)
    A("  It tests the MEASURE, not the model. A megastudy of skilled adult")
    A("  readers cannot say which grain a struggling reader would choose, so")
    A("  layer 1 is untouched either way. What a pass buys is that")
    A("  H(pronunciation | chunk) carries item-level signal about reading")
    A("  difficulty; what a failure costs is every language-level claim built")
    A("  on a table that does not.")
    A("")
    A("  Red team A1 is answered only in the sense that the instrument has")
    A("  finally been used. n = 5 languages is unchanged.")
    if outcome == "naming":
        A("")
        A("  NAMING CARRIES ONE UNCONTROLLED VARIABLE the lexical-decision run")
        A("  does not: articulatory onset. A word starting with a plosive is")
        A("  voice-keyed faster than one starting with a fricative whatever its")
        A("  spelling does. Read a pass as 'surprisal predicts naming latency,")
        A("  articulation uncontrolled'. Pre-registered as a limitation on")
        A("  2026-08-09, before the data was in hand.")
    return "\n".join(lines)


def naming_missing_lines(path):
    """Why the naming outcome could not run against the file that was found."""
    return [
        "  NO NAMING COLUMN IN THIS FILE. Nothing was regressed, and no bar",
        "  was moved to make something runnable.",
        "",
        f"  {os.path.basename(path)} carries lexical-decision outcomes only.",
        "  LexOPS aggregates RT.ELP, Accuracy.ELP, RT.BLP and Accuracy.BLP --",
        "  all lexical decision. The English Lexicon Project's own by-item",
        "  file carries naming as I_NMG_Mean_RT and I_NMG_Mean_Accuracy; the",
        "  aggregator does not pass those through.",
        "",
        "  TO RUN IT, drop the ELP by-item file into data/raw/ as elp_items.csv",
        "  (or elp.csv) and re-run `python3 pipeline/run_lexicon.py en naming`:",
        "",
        "    Balota, D. A., Yap, M. J., Cortese, M. J., Hutchison, K. A.,",
        "    Kessler, B., Loftis, B., Neely, J. H., Nelson, D. L., Simpson,",
        "    G. B., & Treiman, R. (2007). The English Lexicon Project.",
        "    Behavior Research Methods, 39(3), 445-459.",
        "    doi:10.3758/BF03193014",
        "",
        "    elexicon.wustl.edu returns 403 through this session's proxy, so",
        "    the file has to be supplied. Column names are sniffed; no",
        "    renaming is needed.",
        "",
        "  The criteria are already fixed and are in this file's docstring:",
        "  same predictor, same baseline, same bars (pass 0.005, fail 0.001),",
        "  direction POSITIVE on naming reaction time. They were committed",
        "  while this file was out of reach, which is the whole point of the",
        "  date order.",
    ]


def main():
    args = [a.lower().lstrip("-") for a in sys.argv[1:]]
    outcome = "naming" if "naming" in args else "lexdec"
    rest = [a for a in args if a not in ("naming", "lexdec")]
    lang = rest[0] if rest else "en"
    if lang not in LANG_FILES:
        print(f"no item-file candidates registered for {lang!r}; "
              f"known: {sorted(LANG_FILES)}")
        return 1
    text = report(lang, outcome)
    print(text)
    if outcome == "naming":
        name = ("lexicon_test_naming.txt" if lang == "en"
                else f"lexicon_test_{lang}_naming.txt")
    else:
        name = "lexicon_test.txt" if lang == "en" else f"lexicon_test_{lang}.txt"
    out = os.path.join(DATA, name)
    with open(out, "w", encoding="utf-8") as fh:
        fh.write(text + "\n")
    print(f"\nwrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main() or 0)
