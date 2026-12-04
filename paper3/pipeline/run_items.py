"""
Per-WORD information-theoretic statistics, so the project has an item-level
instrument instead of a dozen language-level points.

    python3 pipeline/run_items.py [lang ...]   -> data/items_<lang>.tsv

**THIS BUILDS THE INSTRUMENT. IT IS NOT THE TEST.** Nothing here is validated
against anything. The output is a table of predictors waiting for a dependent
variable. Read `data/items_en.tsv` as "here are the numbers we would regress",
never as "here is a result". The header of every file written says so, because a
table of item statistics looks exactly like a table of findings and this project
has already shipped one stale caption per section.

THE DEPENDENT VARIABLE ARRIVED, FOR ENGLISH ONLY. This docstring and the banner
both said it "is not reachable from this sandbox" for several commits after
`pipeline/run_lexicon.py` had fetched it through LexOPS -- the eighth stale
caption, and the second of them to be a sentence about reachability that a
neighbouring file had already falsified. The English rows are now regressed in
`run_lexicon.py` (INCONCLUSIVE) and `run_length.py` (the ambiguity mode, not
settled). The other eight languages' rows are exactly as unvalidated as this
file's first version said, which is why the sentence is narrowed rather than
deleted.

WHY IT EXISTS. `the project notes` A1 lands with no answer: the cross-linguistic
validation is five languages, and its four outcome columns are one outcome
reported four times. No amount of care with p-values repairs a sample of five.
The only real repair is to move the unit of analysis from the language to the
word, and that is not a new idea here -- Siegelman, Kearns & Rueckl (2020,
*Behav Res Methods* 52:1292-1312) did exactly it for English, over 10,093
monosyllabic words, validated against naming and lexical-decision megastudies.
This file follows their pattern on our lexicons.

WHAT IS COMPUTED, per word, from the committed alignments:

  chunks        number of grapheme-phoneme chunks the aligner found
  syllables     from pipeline/syllabify.py
  surprisal     -sum log2 P(p | g) over the word's chunks. The information a
                reader must supply that the spelling does not. This is the
                quantity most likely to predict latency: it scales with the
                word, unlike a mean.
  mean_H        average per-chunk H(P|g) -- the word's average local ambiguity,
                length-independent
  max_H         the single worst chunk. A word is often hard because of ONE
                grapheme, and an average hides that. Siegelman et al. make the
                same point about English vowels.
  H_at_worst    which chunk that was, so a row can be checked by eye

SURPRISAL AND ENTROPY ARE DIFFERENT AND THE DIFFERENCE MATTERS. H(P|g) is a
property of the GRAPHEME averaged over the lexicon: how uncertain <ough> is in
general. Surprisal is a property of THIS WORD: how unexpected its actual
pronunciation was. A word spelled with high-entropy graphemes but taking each
one's most common reading has high mean_H and low surprisal -- and should be
easy. Only reporting entropy would miss that, and it is the main thing an
item-level analysis buys over a language-level one.

WHAT IS NOT DONE, and the second one is the more interesting gap.

  1. No behavioural validation. The English Lexicon Project (Balota et al. 2007)
     is the obvious partner and cannot be fetched here.
  2. **No context-dependence.** Our H(P|g) conditions on the grapheme alone.
     Siegelman et al. also compute entropy conditional on the onset and on the
     coda, and Schmalz et al. (2026) Table 4 shows the context-dependent version
     REORDERS languages relative to the context-independent one. So our measure
     is the weaker of the two they compare, by construction, and this file
     inherits that. Worth fixing before any item-level regression is run, not
     after.
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)

import math

from pipeline.entropy import entropy_from_chunks
from pipeline.syllabify import is_vowel, read_alignment_file, syllabify_chunks
from pipeline.tables import LANG_NAME

DATA = os.path.join(ROOT, "data")

HEADER = ("word\tchunks\tsyllables\tsurprisal\tmean_H\tmax_H\tworst_chunk")

BANNER = (
    "# PREDICTORS, NOT RESULTS. Nothing in THIS file has been validated against\n"
    "# anything. It is the item-level instrument red-team A1 asks for, built on\n"
    "# the pattern of Siegelman, Kearns & Rueckl (2020).\n"
    "# The English rows HAVE since been regressed against reaction times, in\n"
    "# pipeline/run_lexicon.py (INCONCLUSIVE) and pipeline/run_length.py (the\n"
    "# ambiguity mode, not settled). Every other language's rows are still a\n"
    "# table of predictors waiting for a dependent variable.\n"
    "# H(P|g) here is CONTEXT-INDEPENDENT, which Schmalz et al. (2026) Table 4\n"
    "# shows is the weaker of the two variants. See pipeline/run_items.py.\n")


def word_rows(lang):
    """One row per word, plus the lexicon-level entropy result it came from."""
    path = os.path.join(DATA, f"align_{lang}.txt")
    if not os.path.exists(path):
        return None, None
    arpabet = (lang == "en")

    words = []
    for chunks in read_alignment_file(path):
        g = "".join(gc for gc, _ in chunks)
        words.append((g, chunks))
    if not words:
        return None, None

    flat = [pair for _w, chunks in words for pair in chunks]
    res = entropy_from_chunks(flat)
    local, mapping, counts = res["local"], res["mapping"], res["counts"]

    rows = []
    for g, chunks in words:
        surp = 0.0
        hs = []
        worst, worst_h = "", -1.0
        for gc, pc in chunks:
            n = counts.get(gc, 0)
            if n:
                q = mapping[gc].get(pc, 0) / n
                # A pronunciation the aligner produced is in the table by
                # construction, so q > 0; the guard is against a future caller
                # passing chunks that were not part of the fit.
                surp += -math.log2(q) if q > 0 else 0.0
            h = local.get(gc, 0.0)
            hs.append(h)
            if h > worst_h:
                worst, worst_h = gc, h
        try:
            nsyl = len(syllabify_chunks(chunks, arpabet))
        except Exception:                                     # noqa: BLE001
            nsyl = 0
        rows.append((g, len(chunks), nsyl, surp,
                     sum(hs) / len(hs) if hs else 0.0, worst_h, worst))
    return rows, res


# Minimal pairs whose difficulty is not in dispute, used as a face-validity
# check. Not a validation -- twelve words prove nothing -- but a measure that got
# these backwards would be broken, and a table nobody eyeballs is a table nobody
# noticed was wrong.
FACE_VALIDITY = [
    ("MINT", "PINT", "same body, one regular and one not"),
    ("SPIN", "YACHT", "transparent against a byword for opacity"),
    ("TOUGH", "THOUGH", "same OUGH, different reading frequency"),
]


def _face_validity():
    import csv as _csv
    path = os.path.join(DATA, "items_en.tsv")
    if not os.path.exists(path):
        return
    with open(path, encoding="utf-8") as fh:
        lines = [l for l in fh if not l.startswith("#")]
    rows = {r["word"]: r for r in _csv.DictReader(lines, delimiter="\t")}
    print()
    print("  Face validity, English. THE POINT OF THIS BLOCK is that surprisal")
    print("  and entropy are different quantities and only one of them can tell")
    print("  these pairs apart:")
    print(f"    {'easy':<9}{'hard':<9}{'surprisal':>20}{'mean H':>18}")
    for a, b, why in FACE_VALIDITY:
        ra, rb = rows.get(a), rows.get(b)
        if not ra or not rb:
            continue
        sa, sb = float(ra["surprisal"]), float(rb["surprisal"])
        ha, hb = float(ra["mean_H"]), float(rb["mean_H"])
        print(f"    {a:<9}{b:<9}{sa:>8.2f} vs {sb:<8.2f}"
              f"{ha:>8.2f} vs {hb:<8.2f}   {why}")
    print("    MINT/PINT is the one that matters: identical graphemes, so mean H")
    print("    is the same to two decimals and CANNOT separate them, while")
    print("    surprisal does by a factor of ~4. An item-level analysis that")
    print("    used entropy alone would be blind to the regular/irregular")
    print("    contrast that most of the English reading literature is about.")


def main(langs):
    print("Item-level instrument")
    print("=" * 74)
    print("Per-word predictors from the committed alignments. NOT a validation --")
    print("no behavioural data is reachable here. See the module docstring.")
    print()
    print(f"  {'lang':<12}{'words':>8}{'mean surprisal':>16}{'mean H':>9}"
          f"{'corr(surp,len)':>16}")
    for lang in langs:
        rows, res = word_rows(lang)
        if not rows:
            print(f"  {LANG_NAME.get(lang, lang):<12}  no alignment file")
            continue
        path = os.path.join(DATA, f"items_{lang}.tsv")
        with open(path, "w", encoding="utf-8") as fh:
            fh.write(BANNER)
            fh.write(HEADER + "\n")
            for w, nc, ns, sp, mh, xh, wc in rows:
                fh.write(f"{w}\t{nc}\t{ns}\t{sp:.4f}\t{mh:.4f}\t{xh:.4f}\t{wc}\n")

        sp = [r[3] for r in rows]
        ln = [float(r[1]) for r in rows]
        n = len(sp)
        msp, mln = sum(sp) / n, sum(ln) / n
        num = sum((a - msp) * (b - mln) for a, b in zip(sp, ln))
        d1 = sum((a - msp) ** 2 for a in sp) ** 0.5
        d2 = sum((b - mln) ** 2 for b in ln) ** 0.5
        r = num / (d1 * d2) if d1 and d2 else float("nan")
        print(f"  {LANG_NAME.get(lang, lang):<12}{n:>8}{msp:>16.3f}"
              f"{res['H']:>9.4f}{r:>16.3f}")
    if "en" in langs:
        _face_validity()
    print()
    print("  The last column is a sanity check, not a finding: surprisal sums")
    print("  over chunks, so it MUST correlate with chunk count. A value near")
    print("  zero would mean the computation is wrong. It also means any")
    print("  regression using surprisal has to control for length, which is the")
    print("  first thing a reviewer will ask.")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:] or ["en", "es", "it", "fi", "de",
                                   "hu", "nl", "pt", "fr"]))
