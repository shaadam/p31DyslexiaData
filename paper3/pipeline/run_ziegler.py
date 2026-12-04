"""
Our computed depth against Ziegler et al. (2010)'s published per-language
weights, over the five languages they tested.

    python3 pipeline/run_ziegler.py        -> data/ziegler_comparison.txt

WHAT THIS IS. Not a prediction. Ziegler et al. published, in 2010, that the
weight on phonological awareness rises with orthographic depth, across five
languages and 1,265 children. This project's model says the same thing. The
model came second. Every line of output here is a retrodiction and the file
says so rather than letting a reader infer otherwise from a correlation table.

WHAT IS ACTUALLY NEW. Their depth index is ONSET entropy -- the first letter of
a word, one letter at a time, no alignment. Ours is H(P|G) over EM-aligned
chunks across whole words, plus a separate inventory N. Schmalz, Marinus,
Coltheart & Castles (2015) argue at length that onset entropy conflates two
things a theory needs apart: the COMPLEXITY of the correspondences and their
UNPREDICTABILITY. Our two quantities are that split, so the interesting
question is not whether our number correlates -- it is whether the split buys
anything the single number does not.

WHY NO p-VALUES ARE QUOTED AS EVIDENCE. n = 5, and the reason is NOT that the
floor is too high -- that is what this docstring said until 2026-10-08 and it is
backwards. The exact one-sided floor is 1/120 = 0.0083, which is conventionally
small, and two of the four onset-entropy rows below already come in under 0.05.
The real limit is resolution: for every one of these four outcomes the attainable
p grid holds at most two rungs below 0.05 and its third rung is 0.0667, so one
swapped pair of languages carries a result across the threshold. The driver
prints the exact p because withholding it would look like hiding, then prints the
pair count, which is the statistic a reader can verify by eye.
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)

from model import ziegler as Z
from model.languages import load_entropy_table
from pipeline.tables import read_table

DATA = os.path.join(ROOT, "data")
TABLE = os.path.join(DATA, "entropy_table.tsv")

# The allophony correction, quantified in pipeline/corpora.py's docstring and
# in data/report_fi.txt, and DELIBERATELY NOT ADOPTED there. It is applied here
# only as a labelled alternative column, never as the main result.
#
# The order of events matters and is recorded so nobody has to reconstruct it:
# the correction was identified from Lyytinen et al. (2015), quantified, and
# rejected as inconsistent (only Finnish is sourced) BEFORE these five languages
# were run. It is not a repair invented to fix an ordering. If it had been, this
# comparison would be worthless.
FI_ALLOPHONY_CORRECTED = 0.03


def our_depth(grain="phoneme"):
    rows = [r for r in read_table(TABLE) if r["grain"] == grain]
    return {r["lang"]: r for r in rows}


def _fmt_rho(xs, ys):
    rho, p, n = Z.exact_rank_p(xs, ys)
    c, d, tot = Z.concordant_pairs(xs, ys)
    return rho, p, n, c, d, tot


def compare(depth_name, depth, out):
    """depth: {lang: value} over the five study languages."""
    langs = [l for l in Z.STUDY_LANGS if l in depth]
    if len(langs) < len(Z.STUDY_LANGS):
        missing = sorted(set(Z.STUDY_LANGS) - set(langs))
        out.append(f"  {depth_name}: MISSING {missing} -- not comparable, "
                   f"skipped")
        return None
    xs = [depth[l] for l in langs]

    out.append(f"  {depth_name}")
    out.append(f"    values: " + "  ".join(f"{l}={depth[l]:.4f}"
                                           for l in langs))
    ordered = sorted(langs, key=lambda l: depth[l])
    out.append(f"    order (shallow->deep): " + " < ".join(ordered))
    res = {}
    for outcome in Z.OUTCOMES:
        ys = [Z.WEIGHTS[outcome]["pa"][l] for l in langs]
        rho, p, n, c, d, tot = _fmt_rho(xs, ys)
        out.append(f"    PA / {outcome:<18} rho={rho:+.3f}  "
                   f"exact p={p:.4f} (floor {1/n:.4f})  "
                   f"pairs concordant {c}/{tot}, discordant {d}")
        res[outcome] = (rho, p, c, d, tot)
    return res


def _pearson(a, b):
    ma, mb = sum(a) / len(a), sum(b) / len(b)
    num = sum((x - ma) * (y - mb) for x, y in zip(a, b))
    return num / (sum((x - ma) ** 2 for x in a) * sum((y - mb) ** 2 for y in b)) ** 0.5


def _pa_collinearity():
    """Pearson r between Ziegler et al.'s (2010, Table 2) PA weight vectors across the five
    languages, COMPUTED here (section 3.5 prints the ranges; until 2026-10-21 this script printed
    them as fixed text, blind G19 C8 on 1886f1f7). Returns (min, max) over the three pairs among
    reading speed, reading accuracy and decoding speed, and (min, max) of decoding accuracy
    against those three."""
    v = {o: [Z.WEIGHTS[o]["pa"][l] for l in Z.STUDY_LANGS] for o in Z.OUTCOMES}
    three = ["reading_speed", "reading_accuracy", "decoding_speed"]
    r3 = [_pearson(v[a], v[b]) for i, a in enumerate(three) for b in three[i + 1:]]
    rda = [_pearson(v["decoding_accuracy"], v[a]) for a in three]
    return min(r3), max(r3), min(rda), max(rda)


def main():
    ours = our_depth("phoneme")
    ours_syll = our_depth("syllable")
    out = []
    A = out.append

    A("Ziegler et al. (2010) comparison")
    A("=" * 74)
    A(Z.CITATION)
    A("")
    A("RETRODICTION. Their result is from 2010; this model is not. Nothing")
    A("below is a prediction, and the ordering it reproduces was known before")
    A("the model existed.")
    A("")
    A(f"Five languages, {sum(Z.N_CHILDREN.values())} Grade 2 children:")
    for l in Z.STUDY_LANGS:
        nl, np_, h = Z.ONSET_ENTROPY[l]
        row = ours.get(l)
        got = f"{row['H']:.4f}" if row else "NOT COMPUTED"
        A(f"  {l}  n={Z.N_CHILDREN[l]:>4}   onset H={h:.2f}   "
          f"our H(P|G)={got}")
    A("")
    A("Ziegler's own multilevel result, Table 3 p556 -- the row this project")
    A("has been treating as its prediction. gamma_11 is the change in the")
    A("phonological-awareness slope per unit of onset entropy:")
    for o, (g, sig) in Z.HLM_ENTROPY_ON_PA.items():
        A(f"  {o:<20} gamma_11 = {g:+.3f}  {sig}")
    A("  -- positive and significant for three outcomes out of four. The")
    A("     decoding-accuracy reversal is in their published table and is not")
    A("     discussed in their text. Any claim that the weight rises with")
    A("     depth is a claim about three quarters of their own evidence.")
    A("")
    A("RAN, for contrast (gamma_21): not significant for any outcome.")
    for o, (g, sig) in Z.HLM_ENTROPY_ON_RAN.items():
        A(f"  {o:<20} gamma_21 = {g:+.3f}  {sig}")
    A("  -- this is the sourced fact that the RAN-advantage story, which this")
    A("     project has leaned on, does not have from this dataset.")
    A("")
    A("-" * 74)
    A("Rank agreement with the published PA weights")
    A("-" * 74)
    A("n = 5. The exact one-sided floor is 1/120 = 0.0083, and a small p IS")
    A("attainable here -- two rows below come in under 0.05. What five points")
    A("cannot give is resolution: at most two rungs of the p grid sit below")
    A("0.05 and the third is 0.0667, so one swapped pair crosses the threshold.")
    A("Read the pair counts.")
    A("")
    A("AND THE FOUR ROWS ARE NOT FOUR TESTS. Reading speed, reading accuracy,")
    A("decoding speed and decoding accuracy come from the SAME five languages")
    A("and the same 1,265 children. In Ziegler's Table 2 three of the four PA")
    A("weight vectors are near-collinear (reading speed, reading accuracy and")
    lo3, hi3, lo_da, hi_da = _pa_collinearity()
    A(f"decoding speed, Pearson r {lo3:.2f} to {hi3:.2f} across the five languages); decoding")
    A(f"accuracy departs from them (r {lo_da:.2f} to {hi_da:.2f}). The four rows are not four")
    A("independent tests, and agreement among them is not corroboration.")
    A("")

    compare("Ziegler's onset entropy (Borgwaldt et al. 2005 for four; Finnish from "
            "Ziegler et al.'s own corpus, their p. 553)",
            Z.onset_entropy(), out)
    A("")
    compare("our H(P|G), phoneme grain, whole word",
            {l: ours[l]["H"] for l in Z.STUDY_LANGS if l in ours}, out)
    A("")
    if all(l in ours_syll for l in Z.STUDY_LANGS):
        compare("our H(P|G), syllable grain",
                {l: ours_syll[l]["H"] for l in Z.STUDY_LANGS}, out)
        A("")

    if all(l in ours for l in Z.STUDY_LANGS):
        alt = {l: ours[l]["H"] for l in Z.STUDY_LANGS}
        alt["fi"] = FI_ALLOPHONY_CORRECTED
        A("ALTERNATIVE COLUMN, NOT THE RESULT. Finnish with the espeak")
        A("allophony stripped -- the correction identified from Lyytinen et al.")
        A("(2015), quantified in data/report_fi.txt, and not adopted because")
        A("only Finnish is sourced. Shown because this comparison bears on")
        A("whether to adopt it, and hiding that would be worse than the risk of")
        A("it being read as the headline.")
        compare(f"our H(P|G) with Finnish set to {FI_ALLOPHONY_CORRECTED}",
                alt, out)
        A("")

    A("-" * 74)
    A("Is the deficit one language, or the approach")
    A("-" * 74)
    A("Leave-one-out on rho, PA / reading accuracy. If some single removal")
    A("brought our measure level with onset entropy, the deficit would be one")
    A("bad measurement. The gap column is computed, not asserted -- the first")
    A("version of this block asserted Portuguese closed the gap and the numbers")
    A("printed directly underneath said it widened it.")
    A("")
    if all(l in ours for l in Z.STUDY_LANGS):
        base_ours = {l: ours[l]["H"] for l in Z.STUDY_LANGS}
        base_onset = Z.onset_entropy()
        gaps = {}
        for drop in [None] + Z.STUDY_LANGS:
            keep = [l for l in Z.STUDY_LANGS if l != drop]
            ys = [Z.WEIGHTS["reading_accuracy"]["pa"][l] for l in keep]
            r_o = Z.spearman([base_ours[l] for l in keep], ys)
            r_z = Z.spearman([base_onset[l] for l in keep], ys)
            gaps[drop] = r_o - r_z
            tag = "all five" if drop is None else f"drop {drop}"
            A(f"  {tag:<12} ours rho={r_o:+.3f}   onset rho={r_z:+.3f}   "
              f"ours - onset = {r_o - r_z:+.3f}")
        A("")
        best = min((d for d in gaps if d is not None), key=lambda d: -gaps[d])
        if max(gaps.values()) >= 0:
            A(f"  Some removal reaches parity (best: drop {best}, gap "
              f"{gaps[best]:+.3f}).")
        else:
            A(f"  NO removal reaches parity. The smallest remaining gap is")
            A(f"  {gaps[best]:+.3f}, dropping {best}. Our measure is behind onset")
            A(f"  entropy on all five languages and on every subset of four, so")
            A(f"  this is not one bad language -- it is the measure.")
        A("")

    # Computed, not quoted. These two numbers were hardcoded here as 1.0102 and
    # 0.9360 and the parse fix at 0b2db30 moved Portuguese to 0.9851 -- so this
    # driver printed a stale value into a tracked artefact for as long as the
    # correction sat in an earlier note's own table. Same rule as theory.py's P3/P6.
    _ph = {r["lang"]: float(r["H"]) for r in read_table(TABLE)
           if r["grain"] == "phoneme"}
    A("Separately, and NOT the explanation for the above. Our Portuguese H")
    A(f"({_ph.get('pt', float('nan')):.4f}) exceeds our English H "
      f"({_ph.get('en', float('nan')):.4f}), which contradicts every")
    A("published ordering of these two orthographies and is a falsification-test")
    A("failure in its own right. data/report_pt.txt shows the three largest")
    A("contributors are <E>, <O> and <A>, carrying European Portuguese's")
    A("PREDICTABLE unstressed reduction -- /e/~/ɨ/, /o/~/ʊ/, /a/~/ɐ/. espeak-ng")
    A("notates the reduction; a reader never has to resolve it. Same artefact as")
    A("the Finnish one documented in pipeline/corpora.py, an order of magnitude")
    A("larger, and this time in the direction that breaks the ordering rather")
    A("than flattering it.")
    A("")
    A("Onset entropy is structurally immune: word-INITIAL letters sit mostly in")
    A("stressed syllables, so it never sees the reduction. Looking at less of the")
    A("word is why their number survives -- which is an argument against the")
    A("premise of our measure, not for it.")
    A("")

    A("-" * 74)
    A("What the comparison cannot do")
    A("-" * 74)
    A("Ziegler et al. explain the modulation by reciprocal causation: a")
    A("transparent orthography teaches phonemes, phonological awareness")
    A("homogenises, and its correlation with reading shrinks. That account")
    A("predicts the same ordering as this model does. Nothing computed here")
    A("separates them, and a paper that presented this as support without")
    A("saying so would be overclaiming.")

    text = "\n".join(out)
    print(text)
    path = os.path.join(DATA, "ziegler_comparison.txt")
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(text + "\n")
    print(f"\nwrote {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
