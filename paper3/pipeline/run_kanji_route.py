"""
Which route actually protects a Japanese reader, and what that costs `lambda`?

    python3 pipeline/run_kanji_route.py   -> data/kanji_route.txt

WHY THIS EXISTS. On 2026-08-08 the registry fact `japanese-escape-kanji` was
relabelled from `recall` to `derived`, and relabelling surfaced that it FAILS
under every configuration. A fact derived from the model cannot coherently fail
that model, so something was wrong -- and the fact is not a minor one. Its own
docstring says:

    "This is the recombination argument that fixes lambda: 2,136 units usable
     where 40,000 are not. If Japanese is protected by kana instead, the
     dissociation survives but THE LAMBDA DERIVATION DOES NOT."

So this is about `lambda`, the model's central free parameter, and about whether
the argument that pins it describes the model that uses it.

WHAT THE DIAGNOSIS IS. Not a bug. At the adopted `lambda = 2e-4` and the sigma
the predicate happens to test (0.3), the cheapest Japanese grain is the MORA, not
kanji-word:

    mora        C = 0.934
    kanji-word  C = 1.304
    kanji-char  C = 3.037

The predicate is right about what it measures. What it measures is one point.

THE REAL STRUCTURE, which is worth more than the failure. mora has almost no
ambiguity (H = 0.112) and a tiny inventory (94), but it assembles: A(mora) =
L/1 - 1 = 2.678 links. kanji-word has H = 0.133, an inventory of 5,855, and
A = 0 -- the whole-word rung P7 turns on. So the two trade a `lambda` cost
against a `sigma` cost, and which wins depends on BOTH:

    kanji-word beats mora  <=>  lambda < (H_mora - H_kanjiword + sigma*A_mora)
                                         / (N_kanjiword - N_mora)

The right-hand side RISES with sigma. So the kanji route is used by the more
impaired readers and not by the milder ones, and there is a crossover severity.
This driver locates it and asks whether the adopted `lambda` sits on the side the
`lambda` derivation needs.

WHAT WOULD MAKE THIS A CHECK THAT CANNOT FAIL. Choosing the sigma that gives the
wanted answer -- which is exactly how the original fact came to be tested at 0.3.
Guarded: the crossover is solved for in closed form and reported as a number, not
searched for, and the whole admissible `lambda` band is swept.
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)

DATA = os.path.join(ROOT, "data")
SIGMAS = (0.1, 0.2, 0.3, 0.438, 0.5, 0.8, 1.0, 2.0)


def japanese():
    from model.languages import all_languages
    return [l for l in all_languages(include_japanese=True)
            if l.name == "Japanese"][0]


def crossover_lambda(jp, sigma):
    """lambda below which kanji-word is cheaper than mora, at this sigma."""
    G = {g.name: g for g in jp.grains}
    m, k = G["mora"], G["kanji-word"]
    A_m = jp.L / m.size - 1.0
    A_k = jp.L / k.size - 1.0
    return ((m.H - k.H) + sigma * (A_m - A_k)) / (k.N - m.N)


def crossover_sigma(jp, lam):
    """sigma above which kanji-word is cheaper than mora, at this lambda."""
    G = {g.name: g for g in jp.grains}
    m, k = G["mora"], G["kanji-word"]
    A_m = jp.L / m.size - 1.0
    A_k = jp.L / k.size - 1.0
    if A_m == A_k:
        return None
    return (lam * (k.N - m.N) - (m.H - k.H)) / (A_m - A_k)


def run():
    lines = []

    def A(s=""):
        lines.append(s)

    from model.cost import (LAMBDA_DEFAULT, AMBIGUITY_DEFAULT, cost,
                            lambda_sweep_box)
    jp = japanese()
    lo, hi = lambda_sweep_box()
    G = {g.name: g for g in jp.grains}

    A("Which route protects a Japanese reader, and what it costs lambda")
    A("=" * 74)
    A("Triggered by `japanese-escape-kanji` failing under every configuration")
    A("after being relabelled `derived` on 2026-08-08. A derived fact cannot")
    A("coherently fail the model it comes from.")
    A("")
    A(f"  adopted lambda = {LAMBDA_DEFAULT:.2e}; "
      f"P7 band = [{lo:.2e}, {hi:.2e}]")
    A(f"  Japanese L = {jp.L:.4f} characters")
    A("")
    A(f"  {'grain':<12}{'H':>9}{'N':>8}{'size':>7}{'A(g)':>8}")
    for g in jp.grains:
        A(f"  {g.name:<12}{g.H:>9.4f}{g.N:>8}{g.size:>7.2f}"
          f"{jp.L / g.size - 1.0:>8.3f}")
    A("")

    # --- 1 -------------------------------------------------------------------
    A("-" * 74)
    A("1. The failure is real and it is one point, not a bug")
    A("-" * 74)
    A("  The predicate asks for the cheapest grain at sigma = 0.3:")
    for g in sorted(jp.grains, key=lambda g: cost(g, 0.3, jp.L, LAMBDA_DEFAULT,
                                                  AMBIGUITY_DEFAULT)):
        A(f"    {g.name:<12} C = "
          f"{cost(g, 0.3, jp.L, LAMBDA_DEFAULT, AMBIGUITY_DEFAULT):.4f}")
    A("  mora is cheapest, so the fact fails. It measures correctly; what it")
    A("  measures is a single severity.")
    A("")

    # --- 2 -------------------------------------------------------------------
    A("-" * 74)
    A("2. The two routes trade lambda against sigma, so there is a crossover")
    A("-" * 74)
    A("  mora: almost no ambiguity, tiny inventory, but it ASSEMBLES")
    A(f"    (A = {jp.L / G['mora'].size - 1.0:.3f} links).")
    A("  kanji-word: similar ambiguity, a 5,855-unit inventory, and A = 0 --")
    A("    the whole-word rung P7 turns on.")
    A("")
    A(f"  {'sigma':>8}{'lambda* (kanji wins below)':>28}   adopted on the")
    A(f"  {'':>8}{'':>28}   kanji side?")
    for sig in SIGMAS:
        ls = crossover_lambda(jp, sig)
        A(f"  {sig:>8.3f}{ls:>28.3e}   "
          f"{'YES' if LAMBDA_DEFAULT < ls else 'no'}")
    A("")
    s_star = crossover_sigma(jp, LAMBDA_DEFAULT)
    A(f"  Solved the other way: at the adopted lambda the routes cross at")
    A(f"  sigma = {s_star:.3f}. Below it the model protects Japanese with")
    A("  KANA; above it, with KANJI.")
    A("")

    # --- 3 -------------------------------------------------------------------
    A("-" * 74)
    A("3. What that does to the lambda derivation")
    A("-" * 74)
    A("  The recombination argument fixes lambda by requiring that a Japanese")
    A("  reader can afford ~2,000 kanji where an English reader cannot afford")
    A("  40,000 words. That argument NEEDS the kanji route to be the one in")
    A("  use. At the adopted lambda it is in use only for readers with")
    A(f"  sigma > {s_star:.3f}.")
    A("")
    A("  So the argument that pins lambda describes the more impaired half of")
    A("  the severity range, and the model at that lambda says milder readers")
    A("  are protected by kana instead. The dissociation P7 claims SURVIVES")
    A("  either way -- both routes cap min_g C below tau, which is why")
    A("  Japanese still crosses at no severity -- but the specific")
    A("  recombination story does not describe the whole range it is quoted")
    A("  over.")
    A("")
    A("  Sweeping the band: at which lambda is the kanji route in use at a")
    A("  MILD severity (sigma = 0.2)?")
    l02 = crossover_lambda(jp, 0.2)
    A(f"    need lambda < {l02:.3e}; band is [{lo:.2e}, {hi:.2e}]")
    frac_lo, frac_hi = lo, min(hi, l02)
    if frac_hi > frac_lo:
        A(f"    so the kanji route holds at sigma = 0.2 over "
          f"[{frac_lo:.2e}, {frac_hi:.2e}],")
        A(f"    which is {100 * (frac_hi - frac_lo) / (hi - lo):.0f}% of the "
          "admissible band. The adopted value is")
        A(f"    {'inside' if LAMBDA_DEFAULT < l02 else 'OUTSIDE'} it.")
    else:
        A("    no admissible lambda puts the kanji route in use at sigma=0.2.")
    A("")

    A("-" * 74)
    A("Verdict")
    A("-" * 74)
    A("  The fact was not wrong to fail and the model is not broken. What is")
    A("  wrong is the fact's SCOPE: it asserts a route as though it held")
    A("  everywhere, and tests it at one severity that happens to fall on the")
    A("  other side of a crossover.")
    A("")
    A(f"  The crossover is at sigma = {s_star:.3f} at the adopted lambda.")
    A("  Below it the model says kana protects Japanese; above it, kanji.")
    A("")
    A("  WHAT THIS DOES NOT DO: change lambda, retag the fact, or weaken it.")
    A("  Rule 7 and the configuration prohibitions both apply. What it does is")
    A("  make the fact's failure legible, and hand the author a real question:")
    A("  should the recombination argument that fixes lambda be restated as")
    A("  holding only above a severity, or should the fact be rewritten to")
    A("  quantify over the range where it holds?")

    return "\n".join(lines)


def main():
    text = run()
    out = os.path.join(DATA, "kanji_route.txt")
    with open(out, "w", encoding="utf-8") as fh:
        fh.write(text + "\n")
    print(text)
    print(f"\nwrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
