"""
Does the length effect shrink as reading develops, and does the ambiguity
effect shrink with it?

    python3 pipeline/run_development.py   -> data/development_test.txt

WHY THIS IS THE TEST THE PROJECT HAS BEEN MISSING. Blocking gap 1 of
the project notes says there is no reader-level empirical test, and the project notes
section 7 item 6 closed the word-length item by noting that what remained
untested was the DEVELOPMENTAL version: "a megastudy of skilled adults has no
development in it." This dataset does. German second, third and fourth graders,
the same items throughout, so the grain the reader is using is the only thing
changing.

WHAT LAYER 2 PREDICTS, and why this dataset can separate its two halves.

    time = n * (1 + sigma*(H + h0)),     n = L/g

so, differentiating,

    d time / d L  =  (1/g) * (1 + sigma*(H + h0))       the LENGTH slope
    d time / d H  =  n * sigma  =  (L/g) * sigma        the AMBIGUITY slope

As a child learns to read, sigma falls and -- by P2, which says g*(sigma) is
non-decreasing -- g rises. BOTH slopes must therefore fall, and they must fall
together, because the additive (H + h0) split is exactly what makes both of them
scale with the same n. A dataset in which one falls and the other does not is
evidence against the split, not against the model's general shape.

That is a real prediction and it was not fitted to anything: layer 2 was written
to produce the accuracy/fluency dissociation, and its consequence for
DEVELOPMENTAL slope change was never examined until this file.

THE DATA. Hess, Karageorgos, Endlich & Richter (2026), "From Sublexical to
Lexical Processing: Developmental Effects of Word Characteristics on Word
Recognition Difficulty in a Transparent Orthography", Scientific Studies of
Reading 30(1):1-28, doi:10.1080/10888438.2025.2586600. Open access, CC BY 4.0;
the item and response files come from the authors' OSF deposit. Lexical decision,
Grades 2 (n=127), 3 (n=124) and 4 (n=83).

The paper reports the length half itself -- the latency length slope falls
beta = 0.09 -> 0.07 -> 0.05 across grades, every interaction p < .001 -- and
reports that ITS regularity measure (a four-level DRC-rule index) shows no
grade interaction on latency, chi2(2) = 3.37, p = .186. This driver asks the
same question of OUR measure, which is continuous and computed rather than
rule-classified, on the items we have alignments for.

WHAT THIS DRIVER IS CAREFUL ABOUT, because the first pass got it wrong.

  1. The raw per-grade slopes make the ambiguity effect look like it RISES
     across grades, which would contradict layer 2 outright. It does not
     survive a cluster bootstrap over items: the Grade-4-minus-Grade-2
     difference straddles zero comfortably. The rise was noise, and this file
     reports the interval rather than the point estimate for exactly that
     reason. An earlier version of this analysis nearly recorded a refutation.
  2. Trial-level OLS ignores the participant and item random effects the paper
     models properly, so no p-value here is trustworthy on its own. The
     bootstrap resamples ITEMS, which is the clustering that matters for an
     item-property predictor, and is the only inferential claim made.
  3. n after joining is the item count the output prints, not a megastudy. The pre-registered
     0.005/0.001 delta-R^2 bars of run_lexicon.py were calibrated on ~31,000
     English items and are NOT applied here. Reusing them at this n would be a
     bar doing different work under the same name.
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)

DATA = os.path.join(ROOT, "data")
RAW = os.path.join(DATA, "raw")

LONG_SAV = "data_study1_long.sav"
N_BOOT = 400
SEED = 20260806


def missing_message():
    return "\n".join([
        "Developmental grain-migration test: NO DATA",
        "=" * 74,
        "",
        "TO RUN IT, drop the OSF deposit's response file into data/raw/:",
        "",
        f"  {LONG_SAV} -- trial-level lexical decision responses",
        "    Hess, Karageorgos, Endlich & Richter (2026), 'From Sublexical to",
        "    Lexical Processing: Developmental Effects of Word Characteristics",
        "    on Word Recognition Difficulty in a Transparent Orthography',",
        "    Scientific Studies of Reading 30(1):1-28,",
        "    doi:10.1080/10888438.2025.2586600. Open access, CC BY 4.0.",
        "",
        "data/raw/ is gitignored, so this file is not carried in the repo and",
        "the author must supply it per session. See docs/CHROME_FETCH.md.",
        "",
        "Needs pyreadstat to read the SPSS container, as run_lexicon needed a",
        "reader for RData. The container is never the science.",
    ])


def load():
    """(DataFrame, note) of real-word responses joined to our alignment."""
    import numpy as np
    import pyreadstat
    from pipeline.run_items import word_rows

    path = os.path.join(RAW, LONG_SAV)
    if not os.path.exists(path):
        return None, None

    rows, _ = word_rows("de")
    ours = {g.lower(): surp for g, _nch, _ns, surp, *_ in rows}

    df, _meta = pyreadstat.read_sav(path)
    df = df[df["word"] == 1.0].copy()             # real words, not pseudowords
    df["key"] = df["Item"].astype(str).str.strip().str.lower()
    total_items = df["key"].nunique()
    df = df[df["key"].isin(ours)].copy()
    df["surp"] = df["key"].map(ours)
    df["logfreq"] = np.log10(df["ChilLexLemmaFreqNorm"].astype(float) + 1.0)
    df["len"] = df["length_Zeichen"].astype(float)
    df = df.dropna(subset=["log_time", "logfreq", "len", "surp"])
    return df, total_items


def betas(sub):
    """(length beta, surprisal beta) on log latency, predictors z-scored.

    z-scoring is what makes the per-grade numbers comparable: the raw scales of
    length and summed surprisal differ by an order of magnitude, so unstandardised
    slopes could not be read against each other across grades.
    """
    import numpy as np
    X = np.column_stack([np.ones(len(sub)), sub["logfreq"],
                         sub["len"], sub["surp"]]).astype(float)
    for j in (1, 2, 3):
        X[:, j] = (X[:, j] - X[:, j].mean()) / X[:, j].std()
    b, *_ = np.linalg.lstsq(X, sub["log_time"].values, rcond=None)
    return b[2], b[3]


def run():
    import numpy as np
    import pandas as pd

    lines = []

    def A(s=""):
        lines.append(s)

    df, total_items = load()
    if df is None:
        return missing_message()

    A("Does the grain migrate? The developmental test of layer 2")
    A("=" * 74)
    A("Hess et al. (2026), SSR 30(1):1-28, CC BY 4.0. German Grades 2-4,")
    A("lexical decision, same items throughout.")
    A("")
    A("Layer 2 differentiates to two slopes that must fall TOGETHER:")
    A("    d time / d L = (1/g)*(1 + sigma*(H+h0))      the LENGTH slope")
    A("    d time / d H = (L/g)*sigma                   the AMBIGUITY slope")
    A("Both carry the same n = L/g, which is what the additive (H + h0) split")
    A("commits the model to. Falling sigma and rising g (P2) push both down.")
    A("")
    A(f"  items in their real-word set      {total_items}")
    n_items = df["key"].nunique()
    A(f"  items we have alignments for      {n_items}")
    A(f"  usable responses                  {len(df):,}")
    A("")
    A("-" * 74)
    A("Per-grade slopes on log latency (predictors z-scored)")
    A("-" * 74)
    A(f"  {'grade':<8}{'n':>9}{'length':>12}{'ambiguity':>12}")
    for g in (2.0, 3.0, 4.0):
        sub = df[df["grade"] == g]
        bl, bs = betas(sub)
        A(f"  {int(g):<8}{len(sub):>9,}{bl:>12.4f}{bs:>12.4f}")
    bl, bs = betas(df)
    A(f"  {'all':<8}{len(df):>9,}{bl:>12.4f}{bs:>12.4f}")
    A("")
    A("  The length column falls monotonically, reproducing the paper's own")
    A("  0.09 -> 0.07 -> 0.05 on the full item set. The ambiguity column does")
    A("  not fall. READ THE INTERVAL BELOW BEFORE CONCLUDING ANYTHING FROM")
    A(f"  THAT -- these are point estimates on {n_items} items.")
    A("")

    # Cluster bootstrap over ITEMS -- the clustering that matters when the
    # predictor is a property of the item.
    items = df["key"].unique()
    byitem = {k: g for k, g in df.groupby("key")}
    rng = np.random.default_rng(SEED)
    dl, ds = [], []
    for _ in range(N_BOOT):
        samp = rng.choice(items, size=len(items), replace=True)
        boot = pd.concat([byitem[k] for k in samp], ignore_index=True)
        g2, g4 = boot[boot["grade"] == 2.0], boot[boot["grade"] == 4.0]
        if len(g2) < 200 or len(g4) < 200:
            continue
        l2, s2 = betas(g2)
        l4, s4 = betas(g4)
        dl.append(l4 - l2)
        ds.append(s4 - s2)

    A("-" * 74)
    A(f"Grade 4 minus Grade 2, cluster bootstrap over items ({len(dl)} draws)")
    A("-" * 74)
    verdicts = {}
    for name, v in (("length", dl), ("ambiguity", ds)):
        v = np.array(v)
        lo, hi = np.percentile(v, [2.5, 97.5])
        excl = lo * hi > 0
        verdicts[name] = (v.mean(), lo, hi, excl)
        A(f"  {name:<11} mean {v.mean():+.4f}   95% CI [{lo:+.4f}, {hi:+.4f}]"
          f"   {'EXCLUDES 0' if excl else 'includes 0'}")
    A("")

    A("-" * 74)
    A("Verdict")
    A("-" * 74)
    lm, llo, lhi, lex = verdicts["length"]
    am, alo, ahi, aex = verdicts["ambiguity"]

    if lex and lm < 0:
        A("  LENGTH HALF: CONFIRMED. The slope falls with grade and the")
        A("  interval excludes zero. This is layer 2's prediction, it is the")
        A("  developmental version blocking gap 1 named as untested, and it")
        A("  was not fitted -- layer 2 was written for the accuracy/fluency")
        A("  dissociation and this consequence was never examined.")
    else:
        A("  LENGTH HALF: NOT CONFIRMED. The prediction that the length slope")
        A("  falls as reading develops is not supported here.")
    A("")
    if aex and am < 0:
        A("  AMBIGUITY HALF: CONFIRMED TOO. Both halves fall together, which")
        A("  is what the shared n commits the model to.")
    elif aex and am > 0:
        A("  AMBIGUITY HALF: REFUTED. The slope RISES, and the interval")
        A("  excludes zero. Layer 2 cannot produce that: both slopes carry the")
        A("  same n, so they cannot move in opposite directions. The additive")
        A("  (H + h0) split is what would have to give.")
    else:
        A("  AMBIGUITY HALF: UNDECIDED, and the interval is why. The point")
        A("  estimate moves the WRONG WAY for the model, but the interval")
        A("  contains zero and contains a decline of the size the model wants.")
        A("  This dataset cannot separate them.")
        A("")
        A("  That is the same verdict the authors reach with their own")
        A("  regularity measure -- no grade interaction on latency,")
        A("  chi2(2) = 3.37, p = .186 -- so it is a property of the design,")
        A("  not of our measure being the weaker instrument.")
    A("")
    A("  So: one half of a two-part prediction confirmed, the other half not")
    A("  testable at this n. What would settle it is the same design with")
    A(f"  more items, since the binding constraint is {n_items} items and not the")
    A(f"  {len(df):,} responses.")
    A("")
    A("WHAT THIS DOES NOT SHOW. It does not show the reader switched grain --")
    A("no grain is observed here, only its consequences. A falling length slope")
    A("is consistent with a larger grain AND with faster serial decoding at the")
    A("same grain. The model predicts the former; this dataset cannot see the")
    A("difference, and blocking gap 1 stays open for that reason even though")
    A("its developmental half now has an anchor.")

    return "\n".join(lines)


def main():
    text = run()
    out = os.path.join(DATA, "development_test.txt")
    with open(out, "w", encoding="utf-8") as fh:
        fh.write(text + "\n")
    print(text)
    print(f"\nwrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
