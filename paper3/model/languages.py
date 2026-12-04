"""
Build Language objects: computed values where we have them, flagged estimates
where we do not.

The honesty rule this file exists to enforce: a number that came out of the
corpus and a number read off the literature must never look alike downstream.
Anything with estimated=True has to carry a visible tag on any figure it enters.

Grains, and where each one's numbers come from:
  phoneme   H, N computed by pipeline/run_entropy.py from aligned lexicons.
  syllable  H, N computed by pipeline/run_syllable.py from the SAME alignments.
            Previously hand-estimated (a 0.35 multiplier on H_phoneme and a
            guessed inventory); see SYLLABLE NOTE below for what the measurement
            did to that guess, because it did not survive it.
  word      H = 0 by construction (a lexicon entry names its own pronunciation);
            N = lexicon size. Rigorous but trivially so -- the whole-word route
            buys certainty and pays for it in storage, which is the model's point.
  kanji     H, N computed by pipeline/run_japanese.py from a hand-curated
            furigana alignment (JmdictFurigana), read from
            data/japanese_grains.tsv. Was hand-entered until then, and every
            one of the entered numbers moved.
  mora      MEASURED 2026-08-06 from UniDic; was the last such rung. The
            furigana source annotates what needs annotating, so it carries 28
            kana spans in 235,610 entries -- an absence consistent with kana
            being transparent but not a measurement of it.

SYLLABLE NOTE -- the estimate was wrong in its direction, not just its size.
The old stand-in assumed H falls as the grain grows (SYLL_H_FACTOR = 0.35),
on the reasoning that a syllable pins down more context than a letter does.
Measured, H_syllable is HIGHER than H_phoneme in English (1.103 vs 0.936),
Italian (0.511 vs 0.437) and Finnish (0.141 vs 0.095), and lower only in
Spanish and German. Per-unit ambiguity does not fall monotonically with grain
size, because a bigger unit carries more of the word's uncertainty inside it.
What does fall, in all five languages, is ambiguity per WORD -- H_g times the
number of units a word needs. See cost.ambiguity_per_word and the discussion in
cost.py: this is a live inconsistency in the cost function, not a settled point,
and it is swept rather than decided.
"""
import csv
import os

from .cost import Grain, Language

DATA = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                    "data")

# Vocabulary a literate adult must be able to read, used as N at the word grain.
# Order of magnitude only; results are reported against a lambda sweep precisely
# because this number is soft.
ADULT_VOCAB = 40000

# Language family. NOT derived from anything in this repo -- it is standard
# historical linguistics, entered by hand, and it is here because section an earlier note's
# claim is a claim about a FAMILY and code that tests a family claim must not
# carry the family membership around as a hardcoded three-element set. It did,
# and adding Danish, Swedish and Norwegian would have made the test report a
# failure for the arithmetic reason that {en, de, nl} != {en, de, nl, da, sv,
# no} rather than for any result.
#
# West vs North Germanic is recorded because it is the obvious fallback
# hypothesis if the prediction splits: English/German/Dutch are West Germanic,
# Danish/Swedish/Norwegian North Germanic, and a 3-3 split along that line would
# be a different (and weaker) finding than a family-wide one.
FAMILY = {
    "English": "Germanic (West)", "German": "Germanic (West)",
    "Dutch": "Germanic (West)",
    "Danish": "Germanic (North)", "Swedish": "Germanic (North)",
    "Norwegian": "Germanic (North)",
    "Spanish": "Romance", "Italian": "Romance", "Portuguese": "Romance",
    "French": "Romance",
    "Finnish": "Finno-Ugric", "Hungarian": "Finno-Ugric",
    "Japanese": "Japonic", "Hebrew": "Semitic",
}


def family(name):
    """Family of a language name, or 'unknown'. Hand-entered, see FAMILY."""
    return FAMILY.get(name, "unknown")


def germanic(names):
    """The Germanic subset of `names`, in sorted order."""
    return sorted(n for n in names if family(n).startswith("Germanic"))


def load_entropy_table(path=None):
    """
    All rows of data/entropy_table.tsv, one per (language, grain).

    Callers that want a single row per language -- there are some, e.g. the MDL
    partition recipe -- should filter on grain rather than assume uniqueness.
    """
    path = path or os.path.join(DATA, "entropy_table.tsv")
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"{path} not found -- run: python3 pipeline/run_entropy.py")
    rows = []
    with open(path) as fh:
        for r in csv.DictReader(fh, delimiter="\t"):
            r["H"] = float(r["H"])
            r["N"] = int(r["N"])
            r["mean_word_len"] = float(r["mean_word_len"])
            r["mean_chunks"] = float(r["mean_chunks"])
            rows.append(r)
    return rows


def phoneme_rows(rows=None):
    """Just the phoneme-grain rows, keyed by lang -- the old table's shape."""
    rows = rows if rows is not None else load_entropy_table()
    return {r["lang"]: r for r in rows if r["grain"] == "phoneme"}


def _grain_from_row(r):
    """
    A computed rung. `size` is graphemes per unit: how many letters the average
    unit at this grain spans, which is what the assembly count needs.
    """
    size = (r["mean_word_len"] / r["mean_chunks"]) if r["mean_chunks"] else 1.0
    return Grain(r["grain"], r["H"], r["N"], size=size)


def build_languages(rows=None, include_syllable=True):
    """
    One Language per language in the table, with every computed rung plus the
    whole-word rung.

    include_syllable exists because some figures are about the phoneme/word
    contrast alone; it no longer has anything to do with rigour, since the
    syllable rung is now measured. For the old flag name see all_languages.
    """
    rows = rows if rows is not None else load_entropy_table()
    by_lang = {}
    for r in rows:
        by_lang.setdefault(r["lang"], []).append(r)

    langs = []
    for lang, lrows in by_lang.items():
        lrows.sort(key=lambda r: {"phoneme": 0, "syllable": 1,
                                  "morpheme": 2}.get(r["grain"], 9))
        phon = next((r for r in lrows if r["grain"] == "phoneme"), lrows[0])
        L = phon["mean_word_len"]

        grains = []
        for r in lrows:
            if r["grain"] == "syllable" and not include_syllable:
                continue
            grains.append(_grain_from_row(r))
        # The alphabetic whole-word route: A(g)=0 like kanji, but the inventory
        # is the whole lexicon because spellings do not recombine. This is the
        # rung English cannot afford, and the reason it has no escape.
        grains.append(Grain("word", 0.0, ADULT_VOCAB, size=L))

        # Computed from the note, not asserted in it. An earlier version
        # hardcoded "phoneme and syllable", which would have gone stale the
        # moment the morpheme rung landed -- the fifth instance of that failure
        # in this project.
        computed = [g.name for g in grains if g.name != "word"]
        langs.append(Language(
            name=phon["name"], grains=grains, L=L,
            note=(", ".join(computed) + " grain"
                  + ("s" if len(computed) > 1 else "")
                  + " computed from aligned lexicons"),
        ))
    return langs


# --- Japanese ---------------------------------------------------------------
# The decisive case (Wydell & Butterworth 1999), and for most of this project's
# life the one it could not compute: the EM aligner needs a letter-to-phoneme
# lexicon and Japanese needs a script-aware one, while edrdg.org 403s through
# this session's proxy.
#
# It is computed now, from a hand-curated furigana alignment rather than an
# inferred one -- better data and a DIFFERENT provenance, which matters when
# comparing against EM-aligned rows. The kanji rungs below are fallbacks used
# only when data/japanese_grains.tsv is absent; see load_japanese_grains.
#
# Kana:  essentially one mora per character. Not literally zero -- the topic
#        particle <ha> reads /wa/, <he> reads /e> -- but a handful of exceptions
#        in a closed set of ~104 characters (base + dakuten + youon).
#
# Kanji: NOT zero, which is the correction worth making. A jouyou kanji carries
#        on'yomi and kun'yomi readings selected by compound; KANJIDIC gives ~2-4
#        readings for a typical jouyou character, so H(reading | character) sits
#        around 1.5 bits -- comparable to English at the phoneme grain. Kanji is
#        opaque AT THE CHARACTER GRAIN and only resolves at the word/compound
#        grain. That is not a problem for the granularity account, it IS the
#        granularity account: the reader escapes upward, and can, because the
#        compound is where the reading becomes deterministic.
#
# Three rungs, and the third one is the whole argument:
#   mora        kana, transparent, but still requires assembly
#   kanji-char  the trap: opaque AND still assembled if you try to sound it out
#   kanji-word  the escape: A(g)=0, and -- crucially -- inventory 2,136, not
#               40,000, because characters RECOMBINE into the lexicon
#
# That last line is why Japanese is protected and English is not. Both have a
# whole-word route with A=0; only Japanese can afford its inventory. See the
# lambda derivation in cost.py.
# MEASURED AS OF data/japanese_grains.tsv, and the fallbacks below are what the
# three rungs used to be. Every one of the kanji numbers moved:
#
#             entered      measured   what the measurement said
#   char H      1.50        1.0704    opaque, but 40% less so than assumed
#   char N      2136        5814      a dictionary is not a curriculum
#   word H      0.00        0.1327    homographs exist; the zero was an ideal
#   word N      2136        5855      recombination holds, 38x fewer than words
#   L           3.0         3.6778
#
# The MORA rung was hand-entered until 2026-08-06, and not because nobody
# looked. The furigana source annotates what needs annotating and kana do not,
# so it carries 28 kana spans in 235,610 entries -- an absence, consistent with
# kana being transparent but NOT a measurement of it. KANJIDIC2 could not supply
# it either: kana have no entry in a kanji dictionary.
#
# MEASURED 5.43 from UniDic, which carries a token's kana SPELLING and its
# PRONUNCIATION as separate fields; their difference is this rung's ambiguity.
# It completes the pattern the kanji rungs set -- every entered Japanese number
# moved once measured:
#
#   mora H      0.05        0.1119    kana is transparent, but not perfectly
#   mora N      104         94
JAPANESE_KANA = Grain("mora", H=0.11185414669627562, N=94, size=1.0,
                      estimated=False)
JAPANESE_KANJI_CHAR = Grain("kanji-char", H=1.5, N=2136, size=1.0,
                            estimated=True)
JAPANESE_KANJI_WORD = Grain("kanji-word", H=0.0, N=2136, size=3.0,
                            estimated=True)

JAPANESE_GRAINS_TSV = os.path.join(DATA, "japanese_grains.tsv")


def load_japanese_grains(path=None):
    """
    (grains, L) from data/japanese_grains.tsv, or (None, None) if absent.

    Kept out of entropy_table.tsv deliberately: build_languages appends a
    synthetic whole-word rung with an adult-vocabulary inventory to every row it
    reads, and that assumption -- spellings do not recombine, so the word route
    costs the whole lexicon -- is precisely what Japanese is the counterexample
    to. Putting Japanese in that table would have given it English's word rung.
    """
    path = path or JAPANESE_GRAINS_TSV
    if not os.path.exists(path):
        return None, None
    grains, L = [], None
    with open(path, encoding="utf-8") as fh:
        head = None
        for line in fh:
            if line.startswith("#"):
                if "L (mean word length" in line:
                    L = float(line.rsplit("=", 1)[1])
                continue
            parts = line.rstrip("\n").split("\t")
            if head is None:
                head = parts
                continue
            r = dict(zip(head, parts))
            grains.append(Grain(r["grain"], float(r["H"]), int(r["N"]),
                                float(r["size"]),
                                estimated=r["estimated"] == "1"))
    order = {"mora": 0, "kanji-char": 1, "kanji-word": 2}
    grains.sort(key=lambda g: order.get(g.name, 9))
    return (grains or None), L


def japanese(mean_len=None):
    """
    Japanese with all three routes available. L is in characters, not letters,
    which is why it is ~3.7 rather than ~7 -- a mora-per-character script writes
    a word in fewer units than an alphabet does.

    Reads the measured grains when they are built, and falls back to the
    hand-entered ones otherwise. The `note` says which, computed rather than
    asserted, because this language's provenance is the single thing a reader
    most needs to know about it (red team A5).
    """
    grains, L = load_japanese_grains()
    if grains is None:
        grains = [JAPANESE_KANA, JAPANESE_KANJI_CHAR, JAPANESE_KANJI_WORD]
        L = mean_len or 3.0
    est = [g.name for g in grains if g.estimated]
    comp = [g.name for g in grains if not g.estimated]
    note = ("all rungs hand-entered from published counts" if not comp else
            ", ".join(comp) + " computed from a furigana alignment"
            + ("; " + ", ".join(est) + " still hand-entered" if est else ""))
    return Language(
        name="Japanese",
        grains=grains,
        L=mean_len or L or 3.0,
        note=note,
    )


def frontier_grains(name, L, min_units_per_word=1.05):
    """
    The dense sub-word competitor set for one language, or [] if not built.

    Reads data/bpe_frontier.tsv. Degenerate points -- where the segmenter has
    stopped segmenting, so the "sub-word" rung is the whole-word rung of the
    MEASURED lexicon -- are excluded, because including them would price the
    word grain at the lexicon size (~20k) instead of the stipulated adult
    vocabulary (ADULT_VOCAB), quietly handing the reader a discount.
    """
    path = os.path.join(DATA, "bpe_frontier.tsv")
    if not os.path.exists(path):
        return []
    out = []
    with open(path, encoding="utf-8") as fh:
        head = None
        for line in fh:
            if line.startswith("#"):
                continue
            parts = line.rstrip("\n").split("\t")
            if head is None:
                head = parts
                continue
            r = dict(zip(head, parts))
            if r.get("name") != name:
                continue
            upw = float(r["units_per_word"])
            if upw <= min_units_per_word:
                continue
            out.append(Grain("bpe", float(r["H"]), int(r["N"]),
                             size=L / max(1e-9, upw)))
    return out


def all_languages(include_japanese=True, include_syllable=True,
                  include_estimated_grains=None, include_frontier=False):
    """
    Every language, with the computed rungs the table provides.

    The default changed when the syllable rung became measured. It used to be
    'computed grains only', which meant phoneme-and-word, because the syllable
    values were guesses and the ordering they produced was an artefact of which
    guess got the biggest number. Now the syllable rung is computed from the
    same alignments as the phoneme rung, so including it is the honest default
    and the ladder in the figures is a measured ladder.

    What the measured rung does to the cross-linguistic reading, at
    lambda = 2e-4, tau = 2.0 and per-unit ambiguity: every language except
    English switches its argmin to the syllable rung, and English does not --
    its syllable inventory is the largest and its H_syllable is the only one
    that exceeds its own H_phoneme, so the rung that rescues the other four is
    the one English cannot use.

    That is the model's central claim (English has no escape upward) arriving
    one rung lower than the prose predicted, and it lands in the direction that
    FLATTERS the theory, so treat it with suspicion and read the control:
    N_syllable scales with lexicon size, and English's alignment file has 113.7k
    words against ~20k for the others. At matched lexicon size English
    N_syllable falls 27,162 -> 9,508 (see data/lexicon_size_control.tsv). The
    conclusion survives the control but is much less dramatic than the raw
    table makes it look, and it is lambda-dependent -- at lambda = 8e-4 no
    language can afford the syllable rung, at 5e-5 English switches to the
    whole-word route. Swept in pipeline/run_prevalence.py.

    include_frontier adds the dense BPE sub-word competitor set from 5.21.
    Default False: the four named rungs are a SAMPLE of a continuum, not the
    continuum, and 5.22-5.23 measured that the sample changes which rungs are
    "never optimal" and moves sigma* for ten of twelve languages. Keeping the
    ladder as the default means no tracked number moves; exposing the flag
    means a caller who wants the other answer has to ask for it in writing.

    include_estimated_grains is the old name for include_syllable and is
    honoured so existing recipes keep working; it is misleading now (the
    syllable grain is not an estimate any more) and should not be used in new
    code.
    """
    if include_estimated_grains is not None:
        include_syllable = include_estimated_grains
    langs = build_languages(include_syllable=include_syllable)
    if include_japanese:
        langs.append(japanese())
    if include_frontier:
        # THE GRAIN SET IS A FREE CHOICE (the project notes, and 5.21-5.23
        # measured what it costs). Default False, so every tracked artefact
        # keeps the four-rung ladder and nothing moves silently; passing True
        # is how a caller says out loud that it is using the dense competitor
        # set instead. Japanese has no frontier -- it is not in the BPE run --
        # so it is returned unchanged and that absence is not hidden.
        for lg in langs:
            extra = frontier_grains(lg.name, lg.L)
            if extra:
                # SORTED BY SIZE. P2's statement begins "order the grains by
                # size", and `best_grain` breaks cost ties by list position, so
                # an unsorted list would make the tie-break pick an arbitrary
                # grain rather than the smallest. Appending the frontier left
                # all twelve lists unsorted until 2026-08-04. No tracked number
                # moved -- no exact cost tie occurs anywhere in the swept box,
                # so the hazard was latent, not active -- but P2 as executed was
                # relying on an ordering the code did not maintain.
                lg.grains = sorted(list(lg.grains) + extra,
                                   key=lambda g: g.size)
                lg._by = {}
    return langs


# --- Hebrew -----------------------------------------------------------------
# EVERY NUMBER BELOW IS HAND-ENTERED AND FLAGGED estimated=True. There is no
# Hebrew lexicon in this repo and the aligner could not process one as it stands
# (its chunk constraint assumes a multi-letter grapheme spells ONE phoneme; an
# abjad routinely has one letter standing for a consonant plus an unwritten
# vowel, the opposite case). These exist to make the section 8.1 argument
# EXECUTABLE, not to measure Hebrew. The conclusion drawn from them is about the
# SIGN and ORDERING of an effect, never its magnitude, and they may not enter a
# figure except with the hollow-marker convention.
#
# Grounds for each, all qualitative statements from the literature rather than
# counts:
#   pointed    niqqud makes the mapping close to one-to-one -> H near the
#              Finnish/Spanish end. Inventory = consonants x vowel points.
#   unpointed  the vowels are not ambiguous, they are ABSENT, so the letter
#              string does not determine the pronunciation. H at the letter
#              grain is therefore high -- taken as above English, since English
#              at least writes its vowels down.
#   morpheme   root + template. H near zero once the pattern is identified, and
#              the inventory RECOMBINES into the lexicon exactly as kanji does,
#              which is why it is affordable at all.
HEBREW_L = 4.5          # mean word length in letters; Hebrew words are compact

HEBREW_POINTED_LETTER = Grain("phoneme", H=0.12, N=180, size=1.0, estimated=True)
HEBREW_UNPOINTED_LETTER = Grain("phoneme", H=1.60, N=27, size=1.0, estimated=True)
HEBREW_MORPHEME = Grain("morpheme", H=0.10, N=3500, size=2.2, estimated=True)


def hebrew(pointed=True):
    """
    Hebrew as two orthographies over one language -- the section 8.1 case.

    Everything here is estimated; see the block comment above.
    """
    letter = HEBREW_POINTED_LETTER if pointed else HEBREW_UNPOINTED_LETTER
    return Language(
        name="Hebrew (pointed)" if pointed else "Hebrew (unpointed)",
        grains=[letter, HEBREW_MORPHEME,
                Grain("word", 0.0, ADULT_VOCAB, size=HEBREW_L, estimated=True)],
        L=HEBREW_L,
        note="ALL VALUES HAND-ENTERED; no Hebrew lexicon exists in this repo",
    )


# An L2 reader is expressed by declaring the morpheme rung unreachable. This is
# the whole content of the reachability argument for second-language reading:
# the rung that protects a native reader is not on the ladder for a learner who
# lacks the morphology, even though N_g is identical for both.
L2_UNREACHABLE = {"morpheme": 0.0}
