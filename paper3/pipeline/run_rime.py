"""
The onset-rime grain: does adding it change which
grains Section 5 finds never selected, and what are its H, N and A?

    python3 pipeline/run_rime.py            all twelve aligned languages
    python3 pipeline/run_rime.py en de nl   just these

WHY. Treiman, Mullennix, Bijeljac-Babic & Richmond-Welty (1995, J Exp Psychol
Gen 124(2), 107-136; p. 107) report that English spelling-to-sound is more
predictable at the onset and rime (a syllable's initial consonants, and its
vowel plus everything after it) than at the single letter. The ladder in
data/entropy_table.tsv never tests that grain. This script does, WITHOUT
touching entropy_table.tsv: every tracked number keeps its value, and the rime
rung exists only in this script's outputs.

WHAT A UNIT IS. Each word is syllabified by pipeline/syllabify.py exactly as the
syllable rung is (maximal onset under sonority sequencing, the same heuristic in
every language). Each syllable is then cut before its nucleus chunk, the first
chunk whose phoneme is a vowel:
    onset = the chunks before the nucleus (may be empty, then no unit)
    rime  = nucleus chunk + every later chunk of the syllable (vowel + coda)
So KNIGHT -> onset <KN> /N/, rime <IGHT> /AY T/. A word is then a sequence of
onset and rime units, every letter in exactly one unit (checked). A syllable
with no vowel chunk (initialisms) is one rime unit.

Units are keyed by POSITION as well as spelling, ('O', <ST>) vs ('R', <ST>):
a reader who parses into onset and rime knows which slot a string fills. The
untagged pooling is reported as a sensitivity.

H, N, A exactly as the other rungs: H = H(pronunciation | unit) by
pipeline/entropy.entropy_from_chunks over every unit token in the lexicon;
N = distinct units; size = mean_word_len / mean units per word, and
A = L_phoneme / size - 1 as in pipeline/run_duality.grains_of.

CONTROLS.
  planted   a hand-built alignment whose onset-rime H and N are known in closed
            form must be recovered to 1e-12.
  random    the cut point inside each syllable is drawn uniformly among its
            internal chunk boundaries (same number of units per word as the
            linguistic cut, only the location moves); 20 seeds. The linguistic
            cut must give a lower H than every seed.
  body      the head-coda alternative (onset+vowel | coda), the split Treiman
            et al. contrast with the rime, reported beside it.
"""
import math
import os
import random
import sys
from collections import Counter, defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)

from pipeline.entropy import entropy_from_chunks  # noqa: E402
from pipeline.syllabify import (  # noqa: E402
    NULL, chunk_phonemes, is_vowel, read_alignment_file, syllabify_chunks)
from pipeline.tables import LANG_NAME  # noqa: E402

DATA = os.path.join(ROOT, "data")


def _pair(chunks):
    g = "".join(gc for gc, _ in chunks)
    p = " ".join(x for _g, pc in chunks for x in chunk_phonemes(pc))
    return g, (p or NULL)


def nucleus_index(syl, arpabet):
    for i, (_g, p) in enumerate(syl):
        if any(is_vowel(x, arpabet) for x in chunk_phonemes(p)):
            return i
    return None


def split_syllable(syl, arpabet, mode="rime", rng=None):
    """
    [(tag, grapheme, phoneme)] units for one syllable.

    mode 'rime'   cut before the nucleus (onset | rime)
         'body'   cut after the nucleus (onset+vowel | coda)
         'random' cut at a uniformly drawn internal chunk boundary, but only in
                  syllables where the rime cut produces two units, so the unit
                  count per word equals the linguistic one
    """
    k = nucleus_index(syl, arpabet)
    if k is None:
        return [("R", *_pair(syl))]
    if mode == "rime":
        cut = k
    elif mode == "body":
        cut = k + 1
    elif mode == "random":
        if k == 0 or len(syl) < 2:
            cut = 0
        else:
            cut = rng.randint(1, len(syl) - 1)
    else:
        raise ValueError(mode)
    out = []
    if cut > 0:
        out.append(("O", *_pair(syl[:cut])))
    if cut < len(syl):
        out.append(("R", *_pair(syl[cut:])))
    return out


def unit_stream(path, arpabet, mode="rime", seed=0):
    """Yield (word_letters, [units]) per word of an alignment file."""
    rng = random.Random(seed)
    for chunks in read_alignment_file(path):
        units = []
        for syl in syllabify_chunks(chunks, arpabet):
            units.extend(split_syllable(syl, arpabet, mode, rng))
        yield "".join(g for g, _ in chunks), units


def measure(path, arpabet, mode="rime", seed=0, tagged=True, keep=None):
    """H, N, mean_word_len, mean units/word, plus the Treiman vowel diagnostic."""
    pairs = []
    n_words = n_units = len_sum = 0
    letters_ok = True
    for i, (word, units) in enumerate(unit_stream(path, arpabet, mode, seed)):
        if keep is not None and i not in keep:
            continue
        n_words += 1
        n_units += len(units)
        len_sum += sum(len(g) for _t, g, _p in units)
        if "".join(g for _t, g, _p in units) != word:
            letters_ok = False
        for t, g, p in units:
            pairs.append(((t, g) if tagged else g, p))
    res = entropy_from_chunks(pairs)
    return {"H": res["H"], "N": res["N"], "words": n_words,
            "mean_word_len": len_sum / max(1, n_words),
            "mean_chunks": n_units / max(1, n_words),
            "letters_ok": letters_ok, "res": res}


def vowel_diagnostic(path, arpabet):
    """
    Treiman et al.'s own quantity: how much the vowel's pronunciation depends on
    the letters after it. H(vowel | vowel grapheme) against H(vowel | rime).
    """
    by_vg, by_rime = defaultdict(Counter), defaultdict(Counter)
    for chunks in read_alignment_file(path):
        for syl in syllabify_chunks(chunks, arpabet):
            k = nucleus_index(syl, arpabet)
            if k is None:
                continue
            vg, vp = syl[k][0], syl[k][1]
            rime = "".join(g for g, _ in syl[k:])
            by_vg[vg][vp] += 1
            by_rime[rime][vp] += 1

    def H(tab):
        tot = sum(sum(c.values()) for c in tab.values())
        h = 0.0
        for c in tab.values():
            n = sum(c.values())
            for m in c.values():
                h -= (m / tot) * math.log2(m / n)
        return h
    return H(by_vg), H(by_rime)


# ----------------------------------------------------------- planted control

PLANTED = [
    # onset M/H/L/P each one reading; rime INT read /IH N T/ 3x, /AY N T/ 1x
    "M|I|N|T\tM|IH|N|T",
    "H|I|N|T\tHH|IH|N|T",
    "L|I|N|T\tL|IH|N|T",
    "P|I|N|T\tP|AY|N|T",
]


def planted_control(tmpdir):
    path = os.path.join(tmpdir, "planted_align.txt")
    with open(path, "w") as fh:
        fh.write("\n".join(PLANTED) + "\n")
    m = measure(path, arpabet=True)
    # 8 unit tokens; 4 onsets at 0 bits, 4 rime tokens of <INT> at H(3/4, 1/4)
    h_int = -(0.75 * math.log2(0.75) + 0.25 * math.log2(0.25))
    expect_H = 0.5 * h_int
    ok = abs(m["H"] - expect_H) < 1e-12 and m["N"] == 5 and m["mean_chunks"] == 2
    os.remove(path)
    return ok, m["H"], expect_H, m["N"]


# ----------------------------------------------------------- driver

def run_language(lang, n_seeds=20):
    path = os.path.join(DATA, f"align_{lang}.txt")
    arpabet = lang == "en"
    rime = measure(path, arpabet, "rime")
    untag = measure(path, arpabet, "rime", tagged=False)
    body = measure(path, arpabet, "body")
    rand = [measure(path, arpabet, "random", seed=s)["H"]
            for s in range(n_seeds)]
    hv_g, hv_rime = vowel_diagnostic(path, arpabet)
    return {"lang": lang, "name": LANG_NAME[lang], "rime": rime,
            "untagged": untag, "body": body, "random": rand,
            "vowel_H_given_grapheme": hv_g, "vowel_H_given_rime": hv_rime}


def main(langs):
    import tempfile
    tmp = tempfile.mkdtemp(dir=os.environ.get("TMPDIR"))
    ok, got, exp, n = planted_control(tmp)
    os.rmdir(tmp)
    print(f"planted control: H {got:.12f} expected {exp:.12f}, N {n} "
          f"expected 5 -> {'PASS' if ok else 'FAIL'}")
    if not ok:
        sys.exit(1)

    out_tsv = os.path.join(DATA, "rime_grain.tsv")
    rows = []
    with open(out_tsv, "w") as fh:
        fh.write("# onset-rime grain, pipeline/run_rime.py. NOT merged "
                 "into entropy_table.tsv.\n")
        fh.write("lang\tname\tgrain\tH\tN\twords\tmean_word_len\tmean_chunks\t"
                 "H_untagged\tN_untagged\tH_body\tN_body\tH_random_min\t"
                 "H_random_mean\tH_random_max\tletters_ok\t"
                 "vowelH_given_grapheme\tvowelH_given_rime\n")
        for lang in langs:
            r = run_language(lang)
            m = r["rime"]
            rows.append(r)
            fh.write("\t".join(str(x) for x in (
                lang, r["name"], "rime", f"{m['H']:.4f}", m["N"], m["words"],
                f"{m['mean_word_len']:.4f}", f"{m['mean_chunks']:.4f}",
                f"{r['untagged']['H']:.4f}", r["untagged"]["N"],
                f"{r['body']['H']:.4f}", r["body"]["N"],
                f"{min(r['random']):.4f}",
                f"{sum(r['random']) / len(r['random']):.4f}",
                f"{max(r['random']):.4f}", int(m["letters_ok"]),
                f"{r['vowel_H_given_grapheme']:.4f}",
                f"{r['vowel_H_given_rime']:.4f}")) + "\n")
            print(f"{r['name']:<11} H {m['H']:.4f} N {m['N']:>6} "
                  f"units/word {m['mean_chunks']:.3f}  body H "
                  f"{r['body']['H']:.4f}  random H min {min(r['random']):.4f}  "
                  f"vowel H {r['vowel_H_given_grapheme']:.3f} -> "
                  f"{r['vowel_H_given_rime']:.3f}  letters_ok {m['letters_ok']}")
    print(f"wrote {out_tsv}")
    return rows


def all_aligned():
    import glob
    found = [os.path.basename(p)[len("align_"):-len(".txt")]
             for p in sorted(glob.glob(os.path.join(DATA, "align_*.txt")))]
    return [l for l in found if l in LANG_NAME]


if __name__ == "__main__":
    main(sys.argv[1:] or all_aligned())
