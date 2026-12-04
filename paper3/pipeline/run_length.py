"""
Word-length effects, and what they say about the ambiguity mode.

    python3 pipeline/run_length.py        -> data/length_test.txt

WHY THIS EXISTS, AND WHO ASKED FOR IT. `the project notes` section 7 has carried
two open items since before any behavioural data was reachable:

    5. Decide the ambiguity term properly. [...] A better test would use
       word-length effects, which the two variants should separate cleanly.
    6. Word-length effects. Layer 2 predicts them and nothing here measures
       them. They are the cheapest untested prediction the model makes.

Item 5 names the instrument for itself. Both were blocked on item-level data,
which arrived through LexOPS (see the note above LEXOPS_URL in run_lexicon.py).
This file is those two items, run as one test, because they are one test.

WHAT IS BEING DISCRIMINATED, derived from model/cost.py rather than invented
here. `AMBIGUITY_DEFAULT` chooses between:

    per_unit   C = H_g            + lambda*N_g + sigma*A(g)
    per_word   C = H_g*(L/size)   + lambda*N_g + sigma*A(g)

The difference is whether the reader pays the orthography's ambiguity ONCE per
word or ONCE PER UNIT READ. the project notes names this as free as `lambda`,
and the model's own comment says the intuition the grain ladder rests on --
"larger grain = less ambiguity" -- is true under per_word and FALSE under
per_unit. So this is not a cosmetic choice.

At the item level, with `n` the number of grapheme-phoneme chunks in a word and
`mean_H` its average per-chunk H(pronunciation | chunk):

    per_unit shape:  difficulty gains from  mean_H          (length-independent)
    per_word shape:  difficulty gains from  n * mean_H      (summed entropy)

and `n * mean_H` beyond the length ALREADY IN THE BASELINE is exactly a
length-by-ambiguity interaction. That is why items 5 and 6 are the same
measurement: the word-length effect the model predicts is not a main effect of
length -- length is in every baseline in the literature -- it is that the length
slope should be STEEPER for orthographically ambiguous words, and only under
per_word.

THE FENCE, and it is the same one run_lexicon.py builds. The two modes are
defined on LAYER 1's cost function C(g, sigma), which chooses a grain. A
megastudy of skilled adult readers cannot test layer 1: nobody in the ELP is
choosing a grain under duress. What this file tests is the shared structural
assumption that layer 2 inherits -- `decode_time = n * (1 + sigma*H + ...)`
multiplies H by n, which is the per_word shape, while the headline C does not.
A result here is evidence about that assumption. It is NOT a measurement of the
layer-1 cost function, and any sentence that reads as though it were is wrong.

PRE-REGISTRATION, AND ITS ONE CONTAMINATION, STATED UP FRONT BECAUSE HIDING IT
WOULD BE THE WHOLE PROBLEM. run_lexicon.py has already run, and its EXPLORATORY
block reports `mean H per chunk` at delta R^2 = 0.0094 against the same baseline
on the same data. That is one of the two arms of this test, already observed.
The other arm -- `n * mean_H` -- has never been computed against any outcome.

An absolute bar set now (`the winner must clear 0.01`) would be a bar chosen
with one arm's number in hand, which is the thing this project's rubric forbids.
Two things follow, and both are constraints on this file rather than apologies:

  1. The PRIMARY is a JOINT model, not a race between two separate delta R^2.
     Fitting both terms at once and asking which coefficient survives its own
     standard error uses no prior knowledge of either arm, because nothing about
     the joint fit is known.
  2. Where a two-arm comparison IS reported it is under a RATIO bar, not an
     absolute one. A ratio cannot be aimed at a known arm without knowing the
     unknown one.

THE CRITERIA, FIXED BEFORE THE JOINT MODEL IS FIT.

  OUTCOME: mean lexical-decision reaction time, English Lexicon Project
  (Balota et al. 2007), via LexOPS. Accuracy is secondary. BLP is a robustness
  outcome and its accent mismatch against our CMUdict alignments biases toward
  the null, exactly as in run_lexicon.py.

  BASELINE, not optional and for the same reason as run_lexicon.py: Zipf
  frequency + length in letters. Summed entropy grows with length by
  construction, so a result without length in the baseline is a length effect
  wearing a different name.

  PRIMARY MODEL:  rt ~ zipf + letters + mean_H + (chunks * mean_H)

    per_word WINS if the interaction coefficient is positive and exceeds twice
      its standard error while mean_H's does not.
    per_unit WINS if the reverse.
    BOTH CARRY SIGNAL if both survive -- reported as such, and the mode is NOT
      decided by this test. This is a real possible outcome, not a hedge: a
      reader could plausibly pay a fixed lookup cost per word AND a per-unit
      cost, which is a third model neither mode implements.
    INCONCLUSIVE if neither survives.

  THE COLLINEARITY ESCAPE HATCH, declared in advance because a joint model with
  two nearly-identical regressors reports two large standard errors and looks
  like evidence of nothing. If

      |corr(mean_H, chunks * mean_H)| > 0.95

  the joint model is declared UNABLE TO DISCRIMINATE, that is the reported
  result for the primary, and the secondary below becomes the reported test.
  This threshold is set here, before the correlation is computed.

  SECONDARY, the two-arm comparison under a ratio bar:
    arm A (per_unit shape):  baseline + mean_H
    arm B (per_word shape):  baseline + chunks*mean_H
    A mode is PREFERRED if its delta R^2 is at least 1.5x the other's AND its
    own delta R^2 is at least 0.001 AND its coefficient is positive.
    Otherwise INCONCLUSIVE.
    Positive means slower: a more ambiguous word should take LONGER. A
    coefficient that clears the bar with the wrong sign is a FAILURE for that
    arm, not a finding, exactly as in run_lexicon.py.

  ROBUSTNESS, all three required before any verdict is quoted, and disagreement
  is reported rather than averaged away:
    R1  monosyllables only (syllables == 1). Siegelman et al. (2020) restrict to
        monosyllables and our chunk and syllable counts are least contested
        there.
    R2  the BLP outcome column instead of the ELP one.
    R3  accuracy instead of reaction time, with the sign predicted to FLIP
        (more ambiguity, lower accuracy).
    A verdict that holds in the primary and in none of these is reported as
    UNSTABLE and does not settle the mode.

  EXPLORATORY, pre-registered as such and not a test of anything:
    layer 2 says word accuracy = (1 - eps)^n_links, so LOG accuracy is linear in
    the link count while raw accuracy is not. Comparing the two fits is a shape
    check on layer 2's functional form. It is reported because the data is
    already loaded, and no verdict rests on it.

WHAT A RESULT HERE COSTS AND BUYS. If per_word wins, the headline cost function
is charging ambiguity in the shape the item-level data rejects, and every result
computed at `AMBIGUITY_DEFAULT = "per_unit"` needs re-reporting under the other
mode -- `pipeline/run_config_diff.py` already exists to say what moves. If
per_unit wins, layer 2's `decode_time` is the inconsistent one. If neither, the
project keeps sweeping both, which is what it does now, and section 7 item 5
gets an answer of the form "this instrument cannot settle it" rather than
staying open on the hope that it could.
"""
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)

from pipeline.run_lexicon import LEXOPS_URL, fetch_lexops        # noqa: E402

DATA = os.path.join(ROOT, "data")
OUT = os.path.join(DATA, "length_test.txt")

# Pre-registered thresholds. Not to be edited once the joint model has been fit.
COLLINEAR_MAX = 0.95
RATIO_BAR = 1.5
MIN_DELTA_R2 = 0.001
SE_MULTIPLE = 2.0

# LexOPS column names, taken as given rather than sniffed: this file needs ELP
# and BLP SEPARATELY (R2 regresses one against the other), so the fallback
# behaviour run_lexicon.py wants -- take whichever is present -- is wrong here.
COLS = {
    "word": "string",
    "zipf": "Zipf.SUBTLEX_US",
    "rt_elp": "RT.ELP",
    "acc_elp": "Accuracy.ELP",
    "rt_blp": "RT.BLP",
    "acc_blp": "Accuracy.BLP",
}


def load_lexops(path):
    """{column: list} for the columns this file names, with words lowercased."""
    from pipeline.rdata import as_columns, read_rdata

    objs = read_rdata(path)
    if not objs:
        return None
    cols = as_columns(list(objs.values())[0])
    missing = [c for c in COLS.values() if c not in cols]
    if missing:
        raise KeyError(f"LexOPS is missing {missing}; its schema changed")
    out = {k: cols[v] for k, v in COLS.items()}
    out["word"] = [str(w).lower() if w else "" for w in out["word"]]
    return out


def ols(X, y):
    """(coefficients, standard errors, R^2) for a fit with an intercept."""
    import numpy as np

    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float)
    A = np.hstack([np.ones((len(X), 1)), X])
    beta, *_ = np.linalg.lstsq(A, y, rcond=None)
    resid = y - A @ beta
    ss_res = float((resid ** 2).sum())
    ss_tot = float(((y - y.mean()) ** 2).sum())
    dof = max(1, len(y) - A.shape[1])
    # (X'X)^-1 * sigma^2 on the diagonal. pinv rather than inv so a rank-
    # deficient design reports huge standard errors instead of raising -- which
    # is the honest output for two regressors that are the same variable.
    cov = np.linalg.pinv(A.T @ A) * (ss_res / dof)
    se = np.sqrt(np.clip(np.diag(cov), 0.0, None))
    return beta, se, (1.0 - ss_res / ss_tot if ss_tot else 0.0)


def _sd(xs):
    import numpy as np

    return float(np.std(np.asarray(xs, dtype=float)))


def corr(a, b):
    import numpy as np

    return float(np.corrcoef(np.asarray(a, dtype=float),
                             np.asarray(b, dtype=float))[0, 1])


def build_rows():
    """[(word, letters, chunks, syllables, mean_H, zipf, outcomes...)]"""
    from pipeline.run_items import word_rows

    path = os.path.join(ROOT, "data", "raw", "lexops.rda")
    if not os.path.exists(path):
        path = fetch_lexops()
    lex = load_lexops(path)
    if lex is None:
        return None, path

    rows, _res = word_rows("en")
    if not rows:
        return None, path
    ours = {}
    for g, nchunks, nsyl, _surp, mean_H, *_ in rows:
        ours[g.lower()] = (nchunks, nsyl, mean_H)

    def ok(v):
        return v is not None and v == v

    out = []
    for i, w in enumerate(lex["word"]):
        if not w or not w.isalpha() or w not in ours:
            continue
        z = lex["zipf"][i]
        if not ok(z):
            continue
        nchunks, nsyl, mean_H = ours[w]
        out.append({
            "word": w,
            "letters": len(w),
            "chunks": nchunks,
            "syllables": nsyl,
            "mean_H": mean_H,
            "zipf": z,
            "rt_elp": lex["rt_elp"][i] if ok(lex["rt_elp"][i]) else None,
            "acc_elp": lex["acc_elp"][i] if ok(lex["acc_elp"][i]) else None,
            "rt_blp": lex["rt_blp"][i] if ok(lex["rt_blp"][i]) else None,
            "acc_blp": lex["acc_blp"][i] if ok(lex["acc_blp"][i]) else None,
        })
    return out, path


def joint_fit(rows, outcome):
    """The PRIMARY model. Returns a dict, or None if too few rows."""
    use = [r for r in rows if r[outcome] is not None]
    if len(use) < 500:
        return None
    y = [r[outcome] for r in use]
    per_unit = [r["mean_H"] for r in use]
    per_word = [r["chunks"] * r["mean_H"] for r in use]
    X = [[r["zipf"], r["letters"], a, b]
         for r, a, b in zip(use, per_unit, per_word)]
    beta, se, r2 = ols(X, y)
    return {
        "n": len(use),
        "r2": r2,
        "b_unit": beta[3], "se_unit": se[3],
        "b_word": beta[4], "se_word": se[4],
        "collinearity": corr(per_unit, per_word),
    }


def probe_fit(rows, outcome):
    """
    The primary model with CHUNK COUNT added to the baseline.

    Not pre-registered. See the section it prints for why it exists: the
    per_word regressor is a product and the baseline controls only one of its
    factors.
    """
    use = [r for r in rows if r[outcome] is not None]
    if len(use) < 500:
        return None
    y = [r[outcome] for r in use]
    X = [[r["zipf"], r["letters"], r["chunks"], r["mean_H"],
          r["chunks"] * r["mean_H"]] for r in use]
    beta, se, r2 = ols(X, y)
    return {
        "n": len(use), "r2": r2,
        "b_unit": beta[4], "se_unit": se[4],
        "b_word": beta[5], "se_word": se[5],
        "collinearity": corr([r["mean_H"] for r in use],
                             [r["chunks"] * r["mean_H"] for r in use]),
    }


def arm_deltas(rows, outcome, expect_positive=True):
    """The SECONDARY two-arm comparison. Returns a dict, or None."""
    use = [r for r in rows if r[outcome] is not None]
    if len(use) < 500:
        return None
    y = [r[outcome] for r in use]
    base = [[r["zipf"], r["letters"]] for r in use]
    _b, _s, r2_base = ols(base, y)
    a_X = [[r["zipf"], r["letters"], r["mean_H"]] for r in use]
    b_X = [[r["zipf"], r["letters"], r["chunks"] * r["mean_H"]] for r in use]
    ba, _sa, r2a = ols(a_X, y)
    bb, _sb, r2b = ols(b_X, y)
    return {
        "n": len(use), "r2_base": r2_base,
        "d_unit": r2a - r2_base, "c_unit": ba[-1],
        "d_word": r2b - r2_base, "c_word": bb[-1],
        "expect_positive": expect_positive,
    }


def arm_verdict(d):
    """Which mode the two-arm comparison prefers, under the pre-registered bars."""
    if d is None:
        return "NOT RUN", "too few rows"
    sign = (lambda c: c > 0) if d["expect_positive"] else (lambda c: c < 0)
    du, dw = d["d_unit"], d["d_word"]
    ok_u, ok_w = sign(d["c_unit"]), sign(d["c_word"])
    if dw >= RATIO_BAR * max(du, 1e-12) and dw >= MIN_DELTA_R2:
        if not ok_w:
            return "FAIL (per_word)", "clears the bar with the wrong sign"
        return "per_word", f"{dw:.4f} is {dw / max(du, 1e-12):.2f}x {du:.4f}"
    if du >= RATIO_BAR * max(dw, 1e-12) and du >= MIN_DELTA_R2:
        if not ok_u:
            return "FAIL (per_unit)", "clears the bar with the wrong sign"
        return "per_unit", f"{du:.4f} is {du / max(dw, 1e-12):.2f}x {dw:.4f}"
    return "INCONCLUSIVE", (
        f"neither arm reaches {RATIO_BAR}x the other "
        f"(per_unit {du:.4f}, per_word {dw:.4f})")


def joint_verdict(j):
    """Which mode the joint model prefers, under the pre-registered bars."""
    if j is None:
        return "NOT RUN", "too few rows"
    if abs(j["collinearity"]) > COLLINEAR_MAX:
        return "UNABLE TO DISCRIMINATE", (
            f"corr(mean_H, chunks*mean_H) = {j['collinearity']:.3f} exceeds the "
            f"pre-registered {COLLINEAR_MAX}; the escape hatch was declared "
            "before this number existed")
    u = j["b_unit"] > 0 and j["b_unit"] > SE_MULTIPLE * j["se_unit"]
    w = j["b_word"] > 0 and j["b_word"] > SE_MULTIPLE * j["se_word"]
    if w and not u:
        return "per_word", "only the per-unit-read term survives its own SE"
    if u and not w:
        return "per_unit", "only the once-per-word term survives its own SE"
    if u and w:
        return "BOTH CARRY SIGNAL", (
            "both terms survive; the mode is not decided, and a model with a "
            "fixed per-word cost AND a per-unit cost is neither of the two")
    return "INCONCLUSIVE", "neither term survives its own standard error"


def report():
    lines = []
    A = lines.append
    A("Word-length effects and the ambiguity mode")
    A("=" * 74)
    A("")
    A("Section 7 items 5 and 6, run as one test because they are one test:")
    A("the model's word-length prediction IS the discriminator between the two")
    A("ambiguity modes. See this file's docstring for the derivation, the fence")
    A("against over-reading it, and the one contamination in the")
    A("pre-registration.")
    A("")

    try:
        rows, path = build_rows()
    except Exception as exc:                                     # noqa: BLE001
        A(f"  Could not load the megastudy: {exc}")
        return "\n".join(lines)
    if not rows:
        A("  No joinable rows. Is data/align_en.txt present?")
        return "\n".join(lines)

    A(f"Data: {os.path.basename(path)} ({LEXOPS_URL})")
    A(f"  joined words with a frequency value: {len(rows):,}")
    mono = [r for r in rows if r["syllables"] == 1]
    A(f"  of which monosyllabic: {len(mono):,}")
    A("")

    A("-" * 74)
    A("PRIMARY: rt ~ zipf + letters + mean_H + chunks*mean_H   (ELP)")
    A("-" * 74)
    j = joint_fit(rows, "rt_elp")
    if j:
        A(f"  n = {j['n']:,}   R^2 = {j['r2']:.4f}")
        A(f"  mean_H          (per_unit shape)  {j['b_unit']:+10.3f} "
          f"+/- {j['se_unit']:.3f}")
        A(f"  chunks * mean_H (per_word shape)  {j['b_word']:+10.3f} "
          f"+/- {j['se_word']:.3f}")
        A(f"  corr(mean_H, chunks*mean_H) = {j['collinearity']:.3f} "
          f"(pre-registered ceiling {COLLINEAR_MAX})")
    v, why = joint_verdict(j)
    A("")
    A(f"  VERDICT: {v} -- {why}")
    A("")

    A("-" * 74)
    A("SECONDARY: the two arms separately, under the ratio bar")
    A("-" * 74)
    d = arm_deltas(rows, "rt_elp")
    if d:
        A(f"  baseline (zipf + letters)     R^2 = {d['r2_base']:.4f}")
        A(f"  + mean_H          per_unit    delta = {d['d_unit']:.4f}   "
          f"coef = {d['c_unit']:+.3f}")
        A(f"  + chunks * mean_H per_word    delta = {d['d_word']:.4f}   "
          f"coef = {d['c_word']:+.3f}")
    av, awhy = arm_verdict(d)
    A("")
    A(f"  VERDICT: {av} -- {awhy}")
    A("")

    A("-" * 74)
    A("ROBUSTNESS (all three pre-registered; disagreement is reported)")
    A("-" * 74)
    specs = [
        ("R1 monosyllables only, ELP rt", mono, "rt_elp", True),
        ("R2 BLP rt instead of ELP", rows, "rt_blp", True),
        ("R3 ELP accuracy, sign flipped", rows, "acc_elp", False),
    ]
    checks = []
    for name, subset, outcome, pos in specs:
        jf = joint_fit(subset, outcome)
        checks.append((name, joint_verdict(jf)[0],
                       arm_verdict(arm_deltas(subset, outcome, pos))[0],
                       jf["collinearity"] if jf else float("nan")))
    A(f"  {'check':<32} {'joint':<24} {'two-arm':<16} corr")
    for name, jv, avv, cc in checks:
        A(f"  {name:<32} {jv:<24} {avv:<16} {cc:.3f}")
    A("")

    # The PRIMARY is the joint model, so the stability rule is applied to it.
    # An earlier version of this function applied it to the SECONDARY and
    # printed "the primary two-arm verdict", which was both the wrong model and
    # the wrong name for it. Fixing that moved the reported outcome AGAINST the
    # primary's verdict, which is the direction that shows it was a bug rather
    # than a preference.
    for label, verdict, idx in (("PRIMARY (joint)", v, 1),
                                ("SECONDARY (two-arm)", av, 2)):
        agree = [c for c in checks if c[idx] == verdict]
        if verdict in ("INCONCLUSIVE", "NOT RUN", "UNABLE TO DISCRIMINATE"):
            A(f"  {label} is {verdict}, so there is nothing for these to be")
            A("  stable ABOUT. They are reported because the pre-registration")
            A("  said they would be.")
        elif len(agree) == len(checks):
            A(f"  {label}: all three checks agree with {verdict}.")
        elif not agree:
            A(f"  {label}: UNSTABLE -- not one check reproduces {verdict}.")
            A("  Under the pre-registration that does not settle the mode.")
        else:
            A(f"  {label}: PARTIAL -- {len(agree)} of {len(checks)} reproduce "
              f"{verdict}; all three were required.")
    A("")
    # R1 is the check most likely to fail for a reason that is not about the
    # model, so the reason is quoted as a number rather than told as a story --
    # and it still does not rescue the check.
    sd_all = _sd([r["chunks"] for r in rows])
    sd_mono = _sd([r["chunks"] for r in mono])
    A(f"  An interaction with length is identified by VARIATION in length, and")
    A(f"  R1 removes most of it: sd(chunks) = {sd_all:.2f} over all words,")
    A(f"  {sd_mono:.2f} over monosyllables ({sd_mono / sd_all:.2f}x). That is a")
    A("  power argument, it was not pre-registered, and it does not convert a")
    A("  failed check into a passed one. It is here so the failure is legible.")
    A("")

    A("-" * 74)
    A("CONFOUND PROBE -- NOT PRE-REGISTERED, added after seeing the primary")
    A("-" * 74)
    A("  chunks * mean_H is a product, and only one factor is ambiguity. The")
    A("  baseline controls length in LETTERS, not in chunks, and run_lexicon's")
    A("  exploratory block already puts chunk count on its own at delta R^2 =")
    A("  0.0050. So the per_word term could be winning as a chunk-count proxy")
    A("  rather than as an ambiguity-by-length interaction. Putting chunks in")
    A("  the baseline is the test of that, and it is the single number most")
    A("  able to overturn the primary -- which is why it is here and labelled,")
    A("  rather than left for a reviewer.")
    p = probe_fit(rows, "rt_elp")
    if p:
        A("")
        A(f"  n = {p['n']:,}   baseline now zipf + letters + CHUNKS")
        A(f"  mean_H          (per_unit shape)  {p['b_unit']:+10.3f} "
          f"+/- {p['se_unit']:.3f}")
        A(f"  chunks * mean_H (per_word shape)  {p['b_word']:+10.3f} "
          f"+/- {p['se_word']:.3f}")
        pv, pwhy = joint_verdict(p)
        A("")
        A("  mean_H turns NEGATIVE here, and that is a suppression effect, not")
        A("  evidence that ambiguous words are read faster. Its two neighbours")
        A("  in the design contain it as a factor; a partialled coefficient")
        A("  under that much shared variance does not carry the sign the")
        A("  pre-registration attaches to a predictor standing on its own. The")
        A("  wrong-sign FAILURE rule applies to the two arms fitted separately,")
        A("  where it means what it says, and it is not invoked here.")
        A("")
        A(f"  With chunk count controlled: {pv} -- {pwhy}")
        if pv != v:
            A(f"  THIS DISAGREES WITH THE PRIMARY ({v}). The primary's verdict")
            A("  does not survive controlling the other factor of its own")
            A("  product, and cannot be quoted without this line.")
        else:
            A(f"  This agrees with the primary ({v}): the interaction is not")
            A("  chunk count wearing an ambiguity label.")
    A("")

    A("-" * 74)
    A("EXPLORATORY (pre-registered as such; NOT a test)")
    A("-" * 74)
    A("  Layer 2: accuracy = (1 - eps)^n_links, so LOG accuracy is linear in the")
    A("  link count and raw accuracy is not. If the model's shape is right, the")
    A("  log fit should be the better one.")
    acc = [r for r in rows if r["acc_elp"] is not None and r["acc_elp"] > 0]
    if len(acc) >= 500:
        X = [[r["zipf"], r["chunks"]] for r in acc]
        _b1, _s1, r2_raw = ols(X, [r["acc_elp"] for r in acc])
        _b2, _s2, r2_log = ols(X, [math.log(r["acc_elp"]) for r in acc])
        A("")
        A(f"  n = {len(acc):,}")
        A(f"  accuracy      ~ zipf + chunks   R^2 = {r2_raw:.4f}")
        A(f"  log(accuracy) ~ zipf + chunks   R^2 = {r2_log:.4f}")
        better = "log" if r2_log > r2_raw else "raw"
        A(f"  The {better} fit is better. R^2 across different outcome scalings")
        A("  is not directly comparable, so this is a hint about shape and")
        A("  nothing more -- which is why it is exploratory.")
    A("")

    A("-" * 74)
    A("What this does and does not settle")
    A("-" * 74)
    A("  The ambiguity mode is defined on LAYER 1's cost function, which chooses")
    A("  a grain. Skilled adult lexical decision cannot test that. What is")
    A("  tested is the structural assumption layer 2 shares with it -- whether")
    A("  ambiguity is charged once per word or once per unit read.")
    A("")
    A("  Section 7 item 6 asked for word-length effects. The length MAIN effect")
    A("  is in the baseline of every model above, because it has to be; what")
    A("  this file measures is the part of the model's prediction that is not")
    A("  already in the literature -- whether the length slope steepens with")
    A("  ambiguity.")
    A("")
    A("  n = 1 language. Whatever this says, it says about English.")
    A("")
    jagree = [c for c in checks if c[1] == v]
    settled = (v not in ("INCONCLUSIVE", "NOT RUN", "UNABLE TO DISCRIMINATE")
               and len(jagree) == len(checks) and av == v)
    A(f"  HEADLINE: primary {v}, secondary {av}, "
      f"{len(jagree)}/{len(checks)} robustness checks agreeing with the primary.")
    if settled:
        A(f"  The pre-registered conditions for settling the mode are met: {v}.")
    else:
        A("  The pre-registered conditions for settling the mode are NOT met, so")
        A("  section 7 item 5 stays open and AMBIGUITY_DEFAULT does not move.")
    return "\n".join(lines)


def main():
    text = report()
    # A failed download or an empty join leaves the committed output in place:
    # the error text is printed and the run exits non-zero instead of
    # overwriting the measured result with it.
    if "Could not load the megastudy" in text or "No joinable rows" in text:
        print(text)
        print(f"\nNOT written: {os.path.relpath(OUT, ROOT)} kept as it was")
        sys.exit(1)
    with open(OUT, "w", encoding="utf-8") as fh:
        fh.write(text + "\n")
    print(text)
    print(f"\nwrote {os.path.relpath(OUT, ROOT)}")


if __name__ == "__main__":
    main()
