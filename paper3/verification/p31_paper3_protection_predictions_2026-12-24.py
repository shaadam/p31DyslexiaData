"""What the plain and the acquisition versions predict for the two tests of protection the paper proposes.

    python3 verification/p31_paper3_protection_predictions_2026-12-24.py        (a second, no network)

Prints, each with a control that must fail:
  A  Japanese and English on a common severity: the range in which both versions predict failure in English and success
     in Japanese, the severity at which the plain version's reader changes to the kanji word, and word accuracy and
     reading time past it. Control: below the change the two versions agree.
  B  Learning whole-word symbols in sets of different sizes: the cost that a deficit adds, in the acquisition version
     and in the pinned variant, when readers read every symbol as a whole and when they choose the cheaper grain.
     Control: with an acquisition rate of 0 set size makes no difference.
  C  A cost per whole-word unit that grows with severity makes Japanese reading fail at a finite severity.
     Control: a cost that does not grow with severity does not.

Every cost is computed twice: by model/cost.py, and by the formulas written out here from the measured rows.
"""
import math
import os
import sys

sys.dont_write_bytecode = True
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from model.cost import (Grain, H0_DEFAULT, KAPPA_DEFAULT, LAMBDA_DEFAULT, Language,      # noqa: E402
                        best_affordable_grain, best_affordable_grain_reach, cost, cost_reach,
                        decode_time, decode_time_reach, word_accuracy, word_accuracy_reach)
from model.languages import all_languages                                               # noqa: E402

TAU = 2.0
ok = True


def control(name, fires):
    global ok
    ok &= bool(fires)
    print(f"  control ({name}):", "FIRES" if fires else "DOES NOT FIRE")


def agree(name, a, b):
    global ok
    ok &= abs(a - b) < 1e-9
    if abs(a - b) >= 1e-9:
        print(f"  TWO ROUTES DISAGREE at {name}: {a} and {b}")


def bisect(f, lo, hi):
    """The point where f changes sign from negative or zero to positive."""
    for _ in range(200):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if f(mid) <= 0 else (lo, mid)
    return (lo + hi) / 2


jp = next(l for l in all_languages() if l.name == "Japanese")
G = {g.name: g for g in jp.grains}
mora, word = G["mora"], G["kanji-word"]
units = jp.L / mora.size


def own(version, H, N, n, s, m=units, kappa=KAPPA_DEFAULT):
    """The cost written out: n units per word at this grain, m at the smallest grain."""
    base = H + LAMBDA_DEFAULT * N
    if version == "plain":
        return base + s * (n - 1)
    if version == "pinned":
        return base + s * n * (H + H0_DEFAULT)
    k = math.exp(-kappa * s * N)
    return base + s * (k * n + (1 - k) * m - 1)


print("A. Readers of Japanese and of English at one severity, lambda = 2e-4, tau = 2")
for s in (0.0, 0.2, 0.44, 0.7, 2.0):
    for g in jp.grains:
        n = jp.L / g.size
        agree(f"plain {g.name} {s}", cost(g, s, jp.L, LAMBDA_DEFAULT), own("plain", g.H, g.N, n, s))
        agree(f"acquisition {g.name} {s}", cost_reach(jp, g, s), own("acquisition", g.H, g.N, n, s))
switch = bisect(lambda s: cost(mora, s, jp.L, LAMBDA_DEFAULT) - cost(word, s, jp.L, LAMBDA_DEFAULT), 0.0, 2.0)
fail = bisect(lambda s: min(cost_reach(jp, g, s) for g in jp.grains) - TAU, 0.0, 3.0)
en = {}
with open(os.path.join(ROOT, "data", "lexicon_size_control.tsv"), encoding="utf-8") as fh:
    for line in fh:
        r = line.rstrip("\n").split("\t")
        if r[0] == "en":
            en[r[2]] = float(r[3]) + LAMBDA_DEFAULT * int(r[4])
with open(os.path.join(ROOT, "data", "matched_english_values.tsv"), encoding="utf-8") as fh:
    en_crit = float(next(l for l in fh if l.startswith("sigma.en.tau2\t")).split("\t")[1])
print(f"  English cost at zero severity: phoneme {en['phoneme']:.3f}, syllable {en['syllable']:.3f}, morpheme {en['morpheme']:.3f}."
      " Only the phoneme grain is affordable, and both versions charge")
print(f"  the smallest grain the same cost, so English reading fails past {en_crit:.3f} in both versions")
ok &= en["phoneme"] < TAU < min(en["syllable"], en["morpheme"])
print(f"  Japanese: the plain reader changes from the mora to the kanji word at {switch:.4f}; the acquisition reader fails past {fail:.4f}")


def reader(version, s):
    if version == "plain":
        g, _c = best_affordable_grain(jp, s, TAU, LAMBDA_DEFAULT)
        return (g.name, word_accuracy(g, s, jp.L), decode_time(g, s, jp.L)) if g else (None, 0.0, None)
    g, _c = best_affordable_grain_reach(jp, s, TAU, LAMBDA_DEFAULT)
    return (g.name, word_accuracy_reach(jp, g, s), decode_time_reach(jp, g, s)) if g else (None, 0.0, None)


print(f"  {'severity':>8}  {'plain: grain, accuracy, time':<34}acquisition: grain, accuracy, time")
for s in (0.2, 0.43, 0.45, 0.55, 0.69, 0.71, 1.5):
    cell = lambda r: (f"{r[0]}, {r[1]:.3f}, {r[2]:.3f}" if r[0] else "fails")
    print(f"  {s:>8}  {cell(reader('plain', s)):<34}{cell(reader('acquisition', s))}")
grid = [switch + 1e-9 + (fail - switch - 2e-9) * i / 2000 for i in range(2001)]
pl, ac = [reader("plain", s) for s in grid], [reader("acquisition", s) for s in grid]
facts = {
    "plain accuracy is 1": all(r[1] == 1.0 for r in pl),
    "the acquisition reader stays on the mora": all(r[0] == "mora" for r in ac),
    "acquisition accuracy falls": all(b[1] < a[1] for a, b in zip(ac, ac[1:])),
    "reading time rises in both": all(b[2] > a[2] for q in (pl, ac) for a, b in zip(q, q[1:])),
}
for name, holds in facts.items():
    ok &= holds
    print(f"  between the two severities, {name}: {holds}")
print(f"  acquisition accuracy {ac[0][1]:.3f} at the change and {ac[-1][1]:.3f} at the failure")
below = [switch * i / 500 for i in range(500)]
control("below the change the two versions give the same accuracy",
        all(abs(reader("plain", s)[1] - reader("acquisition", s)[1]) < 1e-12 for s in below))

print("\nB. Sets of unambiguous whole-word symbols for words that can also be read by the mora, severity 0.44 against 0")
SIZES = (50, 200, 500, 1000)


def harm(version, N, forced, kappa=KAPPA_DEFAULT, s=0.44):
    def c(x):
        w = own(version, 0.0, N, 1.0, x, kappa=kappa)
        return w if forced else min(w, own(version, mora.H, mora.N, units, x, kappa=kappa))
    return c(s) - c(0.0)


for N in SIZES:                                                      # the acquisition column by the model's code
    toy = Language("toy", [mora, Grain("word", 0.0, N, jp.L)], jp.L)
    agree(f"set of {N}", harm("acquisition", N, True), cost_reach(toy, toy.grains[1], 0.44) - cost_reach(toy, toy.grains[1], 0.0))
print(f"  {'added cost in bits, set size':<42}" + "".join(f"{N:>8}" for N in SIZES))
rows = {}
for version in ("acquisition", "pinned"):
    for forced in (True, False):
        v = rows[version, forced] = [harm(version, N, forced) for N in SIZES]
        print(f"  {version + (', symbols read as wholes' if forced else ', reader free to choose'):<42}" + "".join(f"{x:>8.3f}" for x in v))
rises = lambda v: all(b > a + 1e-9 for a, b in zip(v, v[1:]))
flat = lambda v: max(v) - min(v) < 1e-9
ok &= rises(rows["acquisition", True]) and flat(rows["pinned", True])
print(f"  read as wholes, the harm rises with set size in the acquisition version: {rises(rows['acquisition', True])}; it is the same at every size in the pinned variant: {flat(rows['pinned', True])}")
print(f"  with a free choice of grain the pinned variant's harm can rise too: {rows['pinned', False][-1] > rows['pinned', False][0] + 1e-9}")
control("acquisition rate 0 makes the harm the same at every size", flat([harm("acquisition", N, True, kappa=0.0) for N in SIZES]))

print("\nC. Japanese kanji word with a cost per unit that grows with severity")
base = word.H + LAMBDA_DEFAULT * word.N
w = word.H + H0_DEFAULT
print(f"  pinned variant: {base:.3f} bits plus {w:.4f} bits for each unit of severity, so the kanji word is unaffordable past {(TAU - base) / w:.2f}")
control("0.3 bits at every severity leaves it affordable at severity 1000", base + 0.3 < TAU < own("pinned", word.H, word.N, 1.0, 1000.0))

print("\nALL CHECKS HOLD" if ok else "\nA CHECK FAILED")
sys.exit(0 if ok else 1)
