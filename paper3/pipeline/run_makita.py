"""
Does the kana/kanji split the model asserts show up in Makita's Table 2?

    python3 pipeline/run_makita.py   -> data/makita_scripts.txt

WHY THIS MATTERS MORE THAN ITS SIZE SUGGESTS. Japanese is where this model makes
its sharpest claim: an orthography with an affordable whole-word rung protects
its readers, and the protection runs through KANJI rather than kana. Every
Japanese number in the repo is about the orthography. Makita's Table 2 is the
only thing reachable here that is about Japanese CHILDREN, broken down by script.

THE MODEL'S PREDICTION, derived before looking at the table. `data/
japanese_grains.tsv` gives, at the CHARACTER grain:

    mora (kana)   H = 0.1119    N = 94
    kanji-char    H = 1.0704    N = 5814

Kanji carries 9.6x the per-character ambiguity of kana. `H` is a property of the
orthography alone -- it has no argument for the reader's age, stage or curriculum
-- so the model predicts:

  P1. Kanji difficulty EXCEEDS kana difficulty. Direction only.
  P2. It exceeds it by roughly the entropy ratio, ~9.6x.
  P3. And it does so AT EVERY GRADE, because nothing in the cost function can
      make the ratio move with time. This is the prediction worth testing: it is
      the one the model cannot avoid making.

WHAT WOULD MAKE THIS A CHECK THAT CANNOT FAIL. P1 alone is nearly free -- kanji
is obviously harder than kana and any model would say so, including a model with
no entropy in it. So P1 is reported and then set aside; P2 and P3 carry the
weight, and P3 is the one with a shape that can be wrong.

THE CONFOUND, named before the result and not after. Japanese children learn kana
in Grade 1 and kanji cumulatively across all six years. A child cannot have
difficulty with characters not yet taught. So a pure CURRICULUM account -- no
entropy, no grain, just exposure -- predicts kana difficulty early and falling,
kanji difficulty later and rising. That is a rival explanation for whatever this
table shows, it is at least as plausible as the model's, and this table cannot
separate them. Said here so the result below is not read as more than it is.
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)

DATA = os.path.join(ROOT, "data")
TABLE = os.path.join(DATA, "makita_table2.tsv")


def read_table():
    rows, totals = {}, None
    with open(TABLE, encoding="utf-8") as fh:
        for line in fh:
            if line.startswith("#") or not line.strip():
                continue
            f = line.split()
            vals = dict(zip(("hiragana", "katakana", "kanji", "numerals"),
                            (int(x) for x in f[1:5])))
            if f[0] == "T":
                totals = vals
            else:
                rows[int(f[0])] = vals
    return rows, totals


def grain_H():
    from model.languages import all_languages
    jp = [l for l in all_languages(include_japanese=True)
          if l.name == "Japanese"][0]
    return {g.name: g for g in jp.grains}


def run():
    lines = []

    def A(s=""):
        lines.append(s)

    rows, totals = read_table()
    G = grain_H()
    mora, kchar = G["mora"], G["kanji-char"]
    predicted_ratio = kchar.H / mora.H

    A("The kana/kanji split, against Makita's Table 2")
    A("=" * 74)
    A("Makita, K. (1968), Am J Orthopsychiatry 38(4):599-614, Table 2 p602,")
    A("transcribed from a page image supplied by the author 2026-08-07.")
    A("Counts of child-script difficulties, NOT disjoint across columns.")
    A("")

    # --- arithmetic check, first, because the source was an OCR scan ---------
    A("-" * 74)
    A("0. Transcription check")
    A("-" * 74)
    ok = True
    for col in ("hiragana", "katakana", "kanji", "numerals"):
        s = sum(rows[g][col] for g in sorted(rows))
        good = s == totals[col]
        ok = ok and good
        A(f"  {col:<10} rows sum to {s:>3}, printed total {totals[col]:>3}"
          f"   {'ok' if good else '** MISMATCH'}")
    grand = sum(totals.values())
    A(f"  grand total {grand} script-difficulties, against 89 children in")
    A("  Table 1 -- so children appear in more than one column and no column")
    A("  is a count of children.")
    if not ok:
        A("  ** TRANSCRIPTION IS WRONG. Stop and re-read the page.")
        return "\n".join(lines)
    A("")

    A("-" * 74)
    A("1. The table")
    A("-" * 74)
    A(f"  {'grade':<8}{'hiragana':>10}{'katakana':>10}{'KANA':>8}"
      f"{'KANJI':>8}{'numerals':>10}{'kanji/kana':>12}")
    ratios = {}
    for g in sorted(rows):
        r = rows[g]
        kana = r["hiragana"] + r["katakana"]
        rat = (r["kanji"] / kana) if kana else None
        ratios[g] = rat
        rs = f"{rat:.2f}" if rat is not None else "inf"
        label = "4+" if g == 4 else str(g)
        A(f"  {label:<8}{r['hiragana']:>10}{r['katakana']:>10}{kana:>8}"
          f"{r['kanji']:>8}{r['numerals']:>10}{rs:>12}")
    kana_tot = totals["hiragana"] + totals["katakana"]
    A(f"  {'total':<8}{totals['hiragana']:>10}{totals['katakana']:>10}"
      f"{kana_tot:>8}{totals['kanji']:>8}{totals['numerals']:>10}"
      f"{totals['kanji'] / kana_tot:>12.2f}")
    A("")

    # --- P1 -----------------------------------------------------------------
    A("-" * 74)
    A("2. P1 -- kanji difficulty exceeds kana difficulty (direction only)")
    A("-" * 74)
    p1 = totals["kanji"] > kana_tot
    A(f"  kanji {totals['kanji']} vs kana {kana_tot}: "
      f"{'HOLDS' if p1 else 'FAILS'}")
    A("  Set aside immediately. Any account of Japanese says kanji is harder,")
    A("  including one with no entropy in it. P1 discriminates nothing and is")
    A("  reported only so its passing is not mistaken for evidence.")
    A("")

    # --- P2 -----------------------------------------------------------------
    A("-" * 74)
    A("3. P2 -- it exceeds it by roughly the entropy ratio")
    A("-" * 74)
    obs = totals["kanji"] / kana_tot
    A(f"  model: H(kanji-char) / H(mora) = {kchar.H:.4f} / {mora.H:.4f} "
      f"= {predicted_ratio:.2f}x")
    A(f"  observed, all grades pooled: {totals['kanji']}/{kana_tot} "
      f"= {obs:.2f}x")
    A(f"  the model OVER-predicts the asymmetry by {predicted_ratio / obs:.1f}x")
    A("")
    A("  Read this cautiously in BOTH directions. Nothing licenses reading a")
    A("  difficulty COUNT as proportional to entropy -- the map from bits to")
    A("  children-reported-struggling is unspecified and is certainly not the")
    A("  identity. P2 is a plausibility check, not a fit, and a 6-7x miss on")
    A("  an unspecified link function is weak evidence either way.")
    A("")

    # --- P3, the one that matters -------------------------------------------
    A("-" * 74)
    A("4. P3 -- the ratio is CONSTANT across grades. The real test.")
    A("-" * 74)
    A("  The model's H has no argument for age, stage or curriculum, so the")
    A("  predicted kanji/kana ratio is the same number at every grade.")
    A("")
    A(f"  predicted at every grade: {predicted_ratio:.2f}x")
    A("  observed:")
    for g in sorted(rows):
        rat = ratios[g]
        label = "grade 4+" if g == 4 else f"grade {g}"
        rs = f"{rat:.2f}x" if rat is not None else "infinite (kana = 0)"
        A(f"    {label:<10} {rs}")
    A("")
    seq = [ratios[g] for g in sorted(rows)]
    finite = [r for r in seq if r is not None]
    rising = all(b > a for a, b in zip(finite, finite[1:]))
    A(f"  the ratio is monotonically RISING: {'YES' if rising else 'NO'}")
    A(f"  it moves from {finite[0]:.2f}x to infinite across four grades.")
    A("")
    A("  P3 FAILS, and it fails in a specific and informative way:")
    A(f"    * at grade 1 the ratio is {finite[0]:.2f}x -- BELOW 1, meaning kana")
    A("      difficulty EXCEEDS kanji difficulty. That is the opposite of the")
    A("      model's prediction, not merely a bad fit to its magnitude.")
    A("    * by grade 3 it passes the predicted value, and by grade 4 kana")
    A("      difficulty is zero and the ratio is unbounded.")
    A("    * the model predicts a flat line. The data are a rising curve that")
    A("      crosses the predicted value once, on its way past it.")
    A("")
    A("  So the model gets the LATE-GRADE asymptote approximately right and the")
    A("  TRAJECTORY entirely wrong. A static property of the orthography cannot")
    A("  produce a time course, and this is a time course.")
    A("")

    # --- the confound -------------------------------------------------------
    A("-" * 74)
    A("5. The rival account, which fits better and uses no entropy at all")
    A("-" * 74)
    A("  Japanese children learn kana in Grade 1 and kanji cumulatively across")
    A("  six years. A child cannot struggle with characters not yet taught.")
    A("  So a pure CURRICULUM account predicts exactly what is observed: kana")
    A("  difficulty early and vanishing as it is mastered, kanji difficulty")
    A("  appearing later and persisting as more is introduced.")
    A("")
    A("  That account has no H in it, no grain, and no cost function. It")
    A("  predicts the shape the model got wrong, and it predicts the crossover")
    A("  the model cannot express. On this table it is the better theory.")
    A("")
    A("  THIS TABLE CANNOT SEPARATE THEM, and no reanalysis of it will --")
    A("  entropy and exposure are collinear across grades by construction.")
    A("  Separating them needs kanji difficulty measured against characters")
    A("  ACTUALLY TAUGHT by that grade, which Makita does not report.")
    A("")

    # --- what it is evidence for -------------------------------------------
    A("-" * 74)
    A("Verdict")
    A("-" * 74)
    A("  P1 holds and discriminates nothing.")
    A(f"  P2 misses by {predicted_ratio / obs:.1f}x through an unspecified link")
    A("  function, so it is weak either way.")
    A("  P3 FAILS, and is backwards at grade 1.")
    A("")
    A("  WHAT THIS IS EVIDENCE FOR, and it is the third sighting of one thing.")
    A("  The model has no term for whether a reader can REACH a grain. 8.1")
    A("  reached that conclusion through Hebrew, by reasoning: a morpheme rung")
    A("  protects a native reader and is not on the ladder for a learner.")
    A("  5.55 reached it through Botezatu, by measurement: the acquisition")
    A("  variant cannot express an L1-by-proficiency interaction and at the")
    A("  adopted kappa removes the proficiency main effect entirely. This")
    A("  reaches it a third way, in the language the model's headline claim is")
    A("  about, from a 1968 table: kanji protection cannot be a property of the")
    A("  orthography alone, because in Grade 1 it is not there yet.")
    A("")
    A("  A GRAIN IS NOT AVAILABLE UNTIL IT HAS BEEN TAUGHT. That is the missing")
    A("  term, named the same way by three independent routes, and it is now")
    A("  the most-supported open structural claim in the project.")

    return "\n".join(lines)


def main():
    text = run()
    out = os.path.join(DATA, "makita_scripts.txt")
    with open(out, "w", encoding="utf-8") as fh:
        fh.write(text + "\n")
    print(text)
    print(f"\nwrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
