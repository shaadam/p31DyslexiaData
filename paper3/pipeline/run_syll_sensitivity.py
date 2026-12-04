"""
How much does the syllable rung depend on the syllabifier's choices?

    python3 pipeline/run_syll_sensitivity.py

Piece 2's reviewer will ask: the syllable boundaries are yours, so how much of
H_syllable is the orthography and how much is your onset rule? The right answer
is a comparison against a gold-standard syllabified lexicon, which needs a
corpus this sandbox cannot fetch. This is the offline substitute: vary the three
choices the syllabifier actually makes and report how far the numbers move.

Varied:
  max onset length        3 (default), 2, 4
  the /s/-cluster exception   on (default) / off
  sonority strictness     strict rise (default) / plateau allowed

What matters is not that the numbers move -- they will -- but whether the DEPTH
ORDERING survives every variant. The ordering is the falsification test; the
absolute values were never the claim.

Writes data/syllable_sensitivity.tsv.
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)

from pipeline import syllabify as S
from pipeline.entropy import entropy_from_chunks

DATA = os.path.join(ROOT, "data")
# The fifth literal language list to go stale by omission. This file also
# WRITES a tracked artefact, so the stale list meant data/syllable_sensitivity.tsv
# still carried pre-parse-fix German, Spanish and Italian numbers.
def _aligned():
    import glob
    from pipeline.tables import LANG_NAME
    found = [os.path.basename(p)[len("align_"):-len(".txt")]
             for p in sorted(glob.glob(os.path.join(DATA, "align_*.txt")))]
    return [l for l in found if l in LANG_NAME]


LANGS = _aligned()
# The fifth private copy of the language-name map, two of which were stale
# when they were consolidated. Import it.
from pipeline.tables import LANG_NAME as NAME


def variant_legal_onset(max_onset, s_exception, strict):
    """Rebuild legal_onset with one setting changed."""
    def legal(phonemes, arpabet=False):
        if len(phonemes) <= 1:
            return True
        if len(phonemes) > max_onset:
            return False
        son = [S.sonority(p, arpabet) for p in phonemes]
        rest = son
        if s_exception and (phonemes[0] in S.S_LIKE
                            or (arpabet and phonemes[0] in ("S", "Z", "SH"))):
            rest = son[1:]
            if len(rest) <= 1:
                return True
        if strict:
            bad = any(rest[i] >= rest[i + 1] for i in range(len(rest) - 1))
        else:                                   # plateaux allowed
            bad = any(rest[i] > rest[i + 1] for i in range(len(rest) - 1))
        if bad:
            return False
        if len(rest) >= 2 and rest[0] <= S.FRICATIVE and rest[1] <= S.FRICATIVE:
            return False
        return True
    return legal


VARIANTS = [
    ("default (onset<=3, s-exc on, strict)", 3, True, True),
    ("onset<=2", 2, True, True),
    ("onset<=4", 4, True, True),
    ("no /s/ exception", 3, False, True),
    ("sonority plateaux allowed", 3, True, False),
]


def run():
    original = S.legal_onset
    rows = []
    try:
        for label, mx, sexc, strict in VARIANTS:
            S.legal_onset = variant_legal_onset(mx, sexc, strict)
            for lang in LANGS:
                pairs, stats = S.syllabify_language(lang)
                res = entropy_from_chunks(pairs)
                rows.append({"variant": label, "lang": lang,
                             "name": NAME[lang], "H": res["H"], "N": res["N"],
                             "syll_per_word": stats["mean_syll_per_word"]})
    finally:
        S.legal_onset = original
    return rows


def main():
    rows = run()
    out = os.path.join(DATA, "syllable_sensitivity.tsv")
    cols = ["variant", "lang", "name", "H", "N", "syll_per_word"]
    with open(out, "w", encoding="utf-8") as fh:
        fh.write("\t".join(cols) + "\n")
        for r in rows:
            fh.write("\t".join(f"{r[c]:.4f}" if isinstance(r[c], float)
                               else str(r[c]) for c in cols) + "\n")

    by_var = {}
    for r in rows:
        by_var.setdefault(r["variant"], {})[r["name"]] = r

    order = ["English", "German", "Italian", "Spanish", "Finnish"]
    print("H_syllable under each syllabifier variant\n")
    print(f"  {'variant':<38}" + "".join(f"{n[:3]:>8}" for n in order)
          + "   ordering holds?")
    base = None
    for label, _m, _s, _t in VARIANTS:
        hs = [by_var[label][n]["H"] for n in order]
        ok = all(hs[i] >= hs[i + 1] - 1e-12 for i in range(len(hs) - 1))
        # the falsification test proper: English deepest, Finnish shallowest
        falsif = hs[0] == max(hs) and hs[-1] == min(hs)
        if base is None:
            base = hs
        print(f"  {label:<38}" + "".join(f"{v:>8.3f}" for v in hs)
              + f"   {'full' if ok else ('en>fi only' if falsif else 'BROKEN')}")

    print(f"\n  N_syllable, and how far each variant moves H from the default")
    print(f"  {'variant':<38}" + "".join(f"{n[:3]:>8}" for n in order)
          + f"{'max |dH|':>11}")
    for label, _m, _s, _t in VARIANTS:
        hs = [by_var[label][n]["H"] for n in order]
        ns = [by_var[label][n]["N"] for n in order]
        d = max(abs(a - b) for a, b in zip(hs, base))
        print(f"  {label:<38}" + "".join(f"{v:>8d}" for v in ns)
              + f"{d:>11.4f}")
    # Computed. This paragraph asserted "a few hundredths of a bit", "about 1.0
    # bits" and "survives all five" as literals; the first two were written
    # before the parse fix and the third before there were twelve languages.
    worst = max(max(abs(a - b) for a, b in
                    zip([by_var[l][n]["H"] for n in order], base))
                for l, _m, _s, _t in VARIANTS)
    allH = [r["H"] for r in rows if r["variant"] == VARIANTS[0][0]]
    span = max(allH) - min(allH)
    held = sum(1 for l, _m, _s, _t in VARIANTS
               if (lambda hs: hs[0] == max(hs) and hs[-1] == min(hs))(
                   [by_var[l][n]["H"] for n in order]))
    print("\n  The boundary convention is not carrying the result: the largest")
    print(f"  movement in H across every variant is {worst:.4f} bits, against a")
    print(f"  between-language range of {span:.2f} bits over the "
          f"{len(allH)} languages,")
    print(f"  and the English-deepest/Finnish-shallowest ordering survives "
          f"{held} of")
    print(f"  {len(VARIANTS)} variants.")
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
