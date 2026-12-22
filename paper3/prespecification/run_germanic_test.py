"""
The Germanic prediction, written down before the data exists.

    python3 pipeline/run_germanic_test.py    -> data/germanic_test.txt

WHAT IS BEING TESTED. Section 5.17 replaced P6's claim that English uniquely
never uses its syllable rung with a three-language split: English, German and
Dutch lose the syllable once a morpheme grain is available; Portuguese, French,
Italian, Spanish, Finnish and Hungarian keep it. The proposed mechanism is that
Germanic morphology is concatenative and productive, so its morphs are numerous,
reusable and roughly syllable-sized, and they crowd the syllable off the hull.

That mechanism makes a prediction about languages not yet in the table, and
section 5.17 named them: **Danish, Swedish and Norwegian should pattern with
English.** They are Germanic, they are not in the table, and Schmalz, Rueckl &
Siegelman (2026) publish grapheme-level H(P|O) for all three, so they are also
a second, independent check on the phonemiser diagnosis of 5.14.

WHY THIS FILE EXISTS AND WHY IT IS EMPTY OF NUMBERS. Rule 4 forbids tuning the
pipeline to get an expected cross-linguistic ordering. The weaker and more
likely failure is not tuning but REINTERPRETATION: seeing the result and then
deciding what the prediction had really been. The defence is to commit the
criteria first, in their own commit, with no computed value anywhere in the
file. Read `git log` for this path: if the criteria below were edited after the
entropy rows landed, the test is worth less and the history says so.

THE CRITERIA, fixed in advance.

  PASS      all three of Danish, Swedish and Norwegian never use their syllable
            rung anywhere in the swept (lambda, sigma) box, exactly as English,
            German and Dutch do not.

  FAIL      all three keep it. Six Germanic languages would then split 3-3 and
            "Germanic" would be the wrong generalisation -- the real split
            would be something the current story does not name.

  SPLIT     one or two keep it. This is the interesting outcome and it must NOT
            be read as a partial pass. It falsifies the family-level claim just
            as decisively as FAIL does, because the mechanism was stated in
            terms of a property every Germanic language has. If it lands here,
            the honest report is that the mechanism is wrong and the surviving
            regularity is descriptive, plus whatever the keepers have in common.

  VOID      the pipeline cannot produce trustworthy rows for a language -- an
            espeak voice that notates predictable alternation as ambiguity
            (5.13/5.14), an alignment that fails to converge, a segmentation
            that collapses. A VOID language is excluded and SAID, never counted
            as a pass. The published Schmalz values are the check: our value is
            reported beside theirs for all three.

SECOND CRITERION, AND IT IS THE MORE DEMANDING ONE. Losing the syllable is not
enough. The mechanism says the morpheme rung TAKES ITS PLACE, so a language that
loses the syllable and does not use the morpheme grain either has a two-rung
ladder for some other reason and does not support the story. Both halves are
reported per language.

WHAT WOULD MAKE EVEN A PASS WEAK. Danish, Swedish and Norwegian are close
relatives with similar orthographic history; three correlated languages are not
three independent tests, and a pass should be read as roughly one confirmation
rather than three. Section 5.14's warning applies with full force: every one of
these rows comes from espeak-ng, none is CMUdict, and Schmalz's own transcripts
are hand-built dictionaries. If our value disagrees with theirs by more than the
factor already seen for German (1.41x) the row is suspect regardless of which
way the syllable result falls.
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)

import numpy as np

from model.languages import all_languages

DATA = os.path.join(ROOT, "data")

# The prediction, as a set. Named here so the driver can report on exactly the
# languages the prediction was about and no others.
PREDICTED = ("Danish", "Swedish", "Norwegian")
INCUMBENT = ("English", "German", "Dutch")

LAM_GRID = np.logspace(-6, 2, 61)
SIG_GRID = np.linspace(0.0, 2.4, 41)


def grain_shares(lang):
    """Fraction of the (lambda, sigma) box each grain wins. Same sweep as P6."""
    counts = {g.name: 0 for g in lang.grains}
    for lam in LAM_GRID:
        for sig in SIG_GRID:
            best = min(lang.grains,
                       key=lambda g: (g.H + lam * g.N
                                      + sig * max(0.0, lang.L / g.size - 1.0)))
            counts[best.name] += 1
    tot = len(LAM_GRID) * len(SIG_GRID)
    return {k: v / tot for k, v in counts.items()}


def verdict(shares_by_lang):
    """
    PASS / FAIL / SPLIT / VOID over the predicted languages.

    Decided on the sweep alone. A language absent from the table is VOID, which
    is why a missing row can never be counted as agreement.
    """
    present = [n for n in PREDICTED if n in shares_by_lang]
    if not present:
        return "VOID", "none of the predicted languages is in the table"
    missing = [n for n in PREDICTED if n not in present]
    lost = [n for n in present if shares_by_lang[n].get("syllable", 0.0) == 0.0]
    kept = [n for n in present if n not in lost]
    if missing:
        return "VOID", f"not in the table: {', '.join(missing)}"
    if not kept:
        return "PASS", "all three lose the syllable rung"
    if not lost:
        return "FAIL", "all three keep the syllable rung"
    return "SPLIT", (f"{', '.join(lost)} lose it, {', '.join(kept)} keep it -- "
                     "the family-level mechanism is falsified")


def report(langs):
    lines = []
    add = lines.append
    by = {l.name: l for l in langs}
    shares = {n: grain_shares(l) for n, l in by.items()}

    add("The Germanic prediction")
    add("=" * 74)
    add("")
    add("Predicted in section 5.17 and pre-registered in this file's docstring")
    add("BEFORE the three languages were computed. Criteria are in the")
    add("docstring; git log on this path shows whether they moved afterwards.")
    add("")
    add("  prediction: Danish, Swedish and Norwegian never use their syllable")
    add("              rung, as English, German and Dutch do not, AND use their")
    add("              morpheme rung instead.")
    add("")

    add(f"  {'language':<12}{'syllable':>10}{'morpheme':>10}   syllable rung")
    for group, names in (("predicted", PREDICTED), ("incumbent", INCUMBENT),
                         ("control", tuple(n for n in sorted(by)
                                           if n not in PREDICTED
                                           and n not in INCUMBENT))):
        add(f"  -- {group}")
        for n in names:
            if n not in shares:
                add(f"  {n:<12}{'--':>10}{'--':>10}   NOT IN TABLE")
                continue
            sy = shares[n].get("syllable", 0.0)
            mo = shares[n].get("morpheme", 0.0)
            add(f"  {n:<12}{100*sy:>9.1f}%{100*mo:>9.1f}%   "
                f"{'never used' if sy == 0.0 else 'used'}")
    add("")

    v, why = verdict(shares)
    add(f"  VERDICT: {v} -- {why}")
    add("")

    # The second criterion: losing the syllable is not enough.
    weak = [n for n in PREDICTED
            if n in shares and shares[n].get("syllable", 0.0) == 0.0
            and shares[n].get("morpheme", 0.0) == 0.0]
    if weak:
        add(f"  BUT the mechanism is not supported for {', '.join(weak)}: the")
        add("  syllable is gone and the morpheme rung did not replace it, so")
        add("  the ladder lost a step rather than substituting one.")
        add("")

    return "\n".join(lines), shares


def main():
    langs = [l for l in all_languages(include_japanese=False)
             if not getattr(l, "estimated", False)]
    text, _ = report(langs)
    print(text)
    out = os.path.join(DATA, "germanic_test.txt")
    with open(out, "w", encoding="utf-8") as fh:
        fh.write(text + "\n")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
