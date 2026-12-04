"""
The Japanese grains, measured from a hand-curated furigana alignment.

Produces (unit, reading) pairs in exactly the shape pipeline/entropy.py already
consumes, so H is the same quantity here as in every other language: the
residual entropy of the pronunciation given the orthographic unit.

THE SOURCE, AND WHAT IT IS. data/raw/JmdictFurigana.txt (Doublevil, MIT),
derived from JMdict/EDICT and KANJIDIC (Electronic Dictionary Research and
Development Group). Lines look like

    word | reading | 0:reading ; 1:reading ; 2-3:reading

where the left of each colon is a character index or an inclusive index RANGE.
A range is a reading that belongs to several characters jointly and cannot be
split between them -- the jukujikun case. Those are counted, reported, and
handled explicitly rather than dropped quietly, because "how often does this
script refuse to be read character by character" is a fact about Japanese and
the closest analogue to the morpheme snap rate.

THREE GRAINS, THREE DEFINITIONS.

  mora        Kana are read one mora per character with essentially no
              ambiguity. Measured over the KANA POSITIONS of the same entries:
              a kana character in a word is paired with the reading it
              contributes. This is near-tautological -- kana ARE the
              pronunciation -- and the measurement exists to show the floor is
              where the estimate said, not to discover anything.

  kanji-char  H(reading | single kanji character), over every position where
              one character takes one reading. This is the grain the project
              insists is NOT transparent.

  kanji-word  H(reading | whole written word), over words containing at least
              one kanji. Homographs are the only source of entropy here, so
              this measures how far the compound resolves what the character
              leaves open.

WHY N IS THE INTERESTING NUMBER AND NOT JUST H. At the kanji-word grain the
model claims the reader stores a CHARACTER inventory and recombines it, rather
than storing a word inventory the way an English whole-word reader must. That
asymmetry is what makes lambda identifiable (cost.py). So N at the word grain
is reported as the character count the words are built from, and the word count
is reported beside it so the two cannot be confused.

THE FREQUENCY PROBLEM, WHICH IS NOT SOLVABLE HERE, ONLY BOUNDED. JMdict is a
dictionary: types, unweighted. Rare words carry odd readings, so unweighted
types push H up relative to the frequency-ranked 20k lists every other language
in this repo uses. data/raw/kanji_data.json carries KANJIDIC's newspaper
frequency rank for the 2,501 commonest kanji, which supports a restriction --
words all of whose kanji are frequency-ranked -- as an upper bound on how much
of H is dictionary tail. Both are computed. Neither is adopted.
"""
import json
import os
import re
from collections import Counter, defaultdict

DATA = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                    "data")
RAW = os.path.join(DATA, "raw")

FURIGANA = os.path.join(RAW, "JmdictFurigana.txt")
KANJI_JSON = os.path.join(RAW, "kanji_data.json")

# CJK unified ideographs, plus the iteration mark. Deliberately NOT a list of
# jouyou kanji: which characters the lexicon uses is one of the things being
# measured, so restricting to a taught set in advance would answer C3 by
# assumption.
KANJI = re.compile(r"[一-鿿々]")
KANA = re.compile(r"[぀-ゟ゠-ヿー]")

SOURCE = ("JmdictFurigana (Doublevil, MIT), from JMdict/EDICT and KANJIDIC, "
          "Electronic Dictionary Research and Development Group")


def read_furigana(path=FURIGANA):
    """
    Yield (word, reading, [(start, end, reading), ...]) per entry.

    start/end are inclusive character indices into `word`; start == end for the
    ordinary one-character-one-reading case.
    """
    if not os.path.exists(path):
        return
    with open(path, encoding="utf-8-sig") as fh:
        for line in fh:
            parts = line.rstrip("\n").split("|")
            if len(parts) != 3:
                continue
            word, reading, spans = parts
            out = []
            for span in spans.split(";"):
                idx, _, rd = span.partition(":")
                if not rd:
                    continue
                if "-" in idx:
                    a, _, b = idx.partition("-")
                    try:
                        out.append((int(a), int(b), rd))
                    except ValueError:
                        continue
                else:
                    try:
                        out.append((int(idx), int(idx), rd))
                    except ValueError:
                        continue
            yield word, reading, out


def frequency_ranked_kanji(path=KANJI_JSON, max_rank=2500):
    """
    The kanji KANJIDIC gives a newspaper frequency rank, as a set.

    Used ONLY to define the frequency-restricted variant. `freq` is 0 for
    unranked characters in this file, so the test is 1 <= freq <= max_rank.
    """
    if not os.path.exists(path):
        return set()
    with open(path, encoding="utf-8") as fh:
        j = json.load(fh)
    out = set()
    for ch, v in j.items():
        f = v.get("freq") or 0
        if 1 <= f <= max_rank:
            out.add(ch)
    return out


def grade_kanji(path=KANJI_JSON, max_grade=8):
    """The jouyou set: kanji carrying a school grade. Reported, not imposed."""
    if not os.path.exists(path):
        return set()
    with open(path, encoding="utf-8") as fh:
        j = json.load(fh)
    return {ch for ch, v in j.items()
            if v.get("grade") and 1 <= v["grade"] <= max_grade}


def collect(restrict=None):
    """
    All three grains in one pass.

    restrict: optional set of kanji. A word is kept only if every kanji in it is
    in the set -- not merely the ones being scored -- because scoring a common
    character inside a word full of rare ones would still be reading the
    dictionary tail.

    Returns a dict with the pair lists and the counts a report needs.
    """
    char_pairs, word_pairs, mora_pairs = [], [], []
    n_words = n_kanji_words = 0
    spans_single = spans_multi = 0
    multi_examples = []
    word_lens = []
    chars_used = set()
    words_seen = set()

    for word, reading, spans in read_furigana():
        ks = KANJI.findall(word)
        if not ks:
            continue
        if restrict is not None and not all(k in restrict for k in ks):
            continue
        n_words += 1

        # --- the whole-word grain. One pair per (word, reading) entry; JMdict
        # lists a homograph once per reading, so the Counter inside
        # entropy_from_chunks sees the alternatives.
        word_pairs.append((word, reading))
        if word not in words_seen:
            words_seen.add(word)
            word_lens.append(len(word))
        n_kanji_words += 1

        for a, b, rd in spans:
            if a >= len(word):
                continue
            unit = word[a:b + 1]
            if a == b:
                ch = word[a]
                if KANJI.match(ch):
                    spans_single += 1
                    chars_used.add(ch)
                    char_pairs.append((ch, rd))
                elif KANA.match(ch):
                    mora_pairs.append((ch, rd))
            else:
                # A reading spanning several characters. It cannot be assigned
                # to any one of them, so it is EXCLUDED from the character
                # grain and counted. Splitting it evenly would invent an
                # alignment the source explicitly declines to give.
                if any(KANJI.match(c) for c in unit):
                    spans_multi += 1
                    for c in unit:
                        if KANJI.match(c):
                            chars_used.add(c)
                    if len(multi_examples) < 8:
                        multi_examples.append((unit, rd))

    return {
        "char_pairs": char_pairs,
        "word_pairs": word_pairs,
        "mora_pairs": mora_pairs,
        "words": n_words,
        "distinct_words": len(words_seen),
        "chars_used": len(chars_used),
        "spans_single": spans_single,
        "spans_multi": spans_multi,
        "jukujikun_rate": spans_multi / max(1, spans_single + spans_multi),
        "mean_word_len": (sum(word_lens) / len(word_lens)) if word_lens else 0.0,
        "multi_examples": multi_examples,
    }


def measure(restrict=None):
    """
    (grains, stats) for Japanese under one lexicon restriction.

    grains maps grain name -> {H, N, ...} using the SAME entropy definition as
    every other language in the repo.
    """
    from pipeline.entropy import entropy_from_chunks

    c = collect(restrict=restrict)
    grains = {}

    if c["char_pairs"]:
        r = entropy_from_chunks(c["char_pairs"])
        grains["kanji-char"] = {"H": r["H"], "N": r["N"],
                                "units": len(c["char_pairs"])}
    if c["word_pairs"]:
        r = entropy_from_chunks(c["word_pairs"])
        # N is the CHARACTER inventory, not r["N"] -- see the module docstring.
        # r["N"] (the number of distinct written words) is carried alongside so
        # the recombination claim can be checked rather than assumed.
        grains["kanji-word"] = {"H": r["H"], "N": c["chars_used"],
                                "distinct_words": r["N"],
                                "units": len(c["word_pairs"])}
    if c["mora_pairs"]:
        r = entropy_from_chunks(c["mora_pairs"])
        grains["mora"] = {"H": r["H"], "N": r["N"],
                          "units": len(c["mora_pairs"])}

    return grains, c
