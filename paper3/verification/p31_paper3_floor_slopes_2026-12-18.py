"""An earlier run (G01 round 4). Cited in §6.3.

The accuracy-channel slope of §6.3 (the OLS slope, on Ziegler et al.'s onset entropy, of |r(severity, accuracy)| over
Finnish, Hungarian, Dutch, Portuguese and French) depends on the readers who fail to read, whom the model scores at
accuracy 0 (model/population.py reader_outcomes). This script prints, for the two versions §6.5 compares (plain and
acquisition, both at lambda = 2e-4 and population location mu = -1.0; 2,000 readers, seed 31, as in
verification/p31_paper3_step_test_2026-12-18.py):
  (1) the number and share of readers who fail to read, per language;
  (2) the slope on raw, square-root, log and rank severity with every reader counted, and with those readers left out;
  (3) the same at Table B1's low location, mu = -2.5;
  (4) the French values of the §6.3 floor paragraph (plain, 4,000 readers): failures, grains used, |r| with and
      without the failing readers.
Seven further seeds (1 to 7) check that the signs hold. Pure Python, no numpy.
Controls (must fire): Ziegler et al.'s own Table 2 weights give a positive slope and the reversed weights a negative
one; at mu = -2.5, where few readers fail, the full-sample slopes are already positive, so leaving readers out is not
what makes a slope positive; in Finnish, leaving the failing readers out LOWERS |r| (the filter can move |r| down).
"""
import math, sys, pathlib
from collections import Counter
ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from model.population import sample_readers, reader_outcomes
from model.languages import all_languages
from model.cost import best_affordable_grain, TAU_DEFAULT
from model.ziegler import ONSET_ENTROPY, WEIGHTS, STUDY_LANGS

NAME = {"fi": "Finnish", "hu": "Hungarian", "nl": "Dutch", "pt": "Portuguese", "fr": "French"}
L = {l.name: l for l in all_languages(False)}
X = [ONSET_ENTROPY[l][2] for l in STUDY_LANGS]
Z = [NAME[l] for l in STUDY_LANGS]


def pearson(a, b):
    ma, mb = sum(a) / len(a), sum(b) / len(b)
    sab = sum((x - ma) * (y - mb) for x, y in zip(a, b))
    saa = sum((x - ma) ** 2 for x in a); sbb = sum((y - mb) ** 2 for y in b)
    return sab / math.sqrt(saa * sbb)


def ranks(v):
    order = sorted(range(len(v)), key=lambda i: v[i]); r = [0.0] * len(v); i = 0
    while i < len(v):
        j = i
        while j + 1 < len(v) and v[order[j + 1]] == v[order[i]]:
            j += 1
        for k in range(i, j + 1):
            r[order[k]] = (i + j) / 2 + 1
        i = j + 1
    return r


def mags(rows):
    p = [r[0] for r in rows]; y = [r[2] for r in rows]
    return [abs(pearson(p, y)), abs(pearson([math.sqrt(v) for v in p], y)),
            abs(pearson([math.log(v) for v in p], y)), abs(pearson(ranks(p), ranks(y)))]


def slope(y):
    mx, my = sum(X) / len(X), sum(y) / len(y)
    return sum((a - mx) * (b - my) for a, b in zip(X, y)) / sum((a - mx) ** 2 for a in X)


def draw(n, mu, seed, acq):
    R = sample_readers(n, mu_p=mu, mu_r=mu, seed=seed)
    M = [reader_outcomes(L[z], R, reach=acq) for z in Z]
    fails = [sum(1 for r in m if r[2] == 0.0) for m in M]
    assert all((r[2] == 0.0) == math.isinf(r[3]) for m in M for r in m)   # accuracy 0 exactly when reading fails
    readers = [[r for r in m if r[2] > 0.0] for m in M]
    full = [slope(c) for c in zip(*map(mags, M))]
    only = [slope(c) for c in zip(*map(mags, readers))]
    return M, fails, full, only


fmt = lambda v: "  ".join("%s:%+.3f" % (s, x) for s, x in zip(("raw", "sqrt", "log", "rank"), v))
ok = True
signs = {}
for mu in (-1.0, -2.5):
    for acq in (False, True):
        tag = ("acquisition" if acq else "plain") + (", mu = %.1f" % mu)
        for seed in (31, 1, 2, 3, 4, 5, 6, 7):
            M, fails, full, only = draw(2000, mu, seed, acq)
            signs.setdefault(tag, []).append((full, only, fails))
            if seed == 31:
                print("%-26s n=2000 seed 31  failing readers %s  share %s" % (
                    tag, dict(zip(Z, fails)), " ".join("%.1f%%" % (100 * f / 2000) for f in fails)))
                print("   every reader counted : " + fmt(full))
                print("   failing readers out  : " + fmt(only))
for tag, rows in signs.items():
    for seed, (full, only, _) in zip((31, 1, 2, 3, 4, 5, 6, 7), rows):
        print("   %-24s seed %2d  all: %s   failing out: %s" % (
            tag, seed, " ".join("%+.2f" % v for v in full), " ".join("%+.2f" % v for v in only)))
    shares = [100 * f / 2000 for _, _, fs in rows for f in fs]
    print("%-26s seeds 31,1-7: full-sample slope signs %s; readers-only all positive %s; failing share %.2f%% to %.2f%%" % (
        tag, sorted({"+" if v > 0 else "-" for full, _, _ in rows for v in full}),
        all(v > 0 for _, only, _ in rows for v in only), min(shares), max(shares)))

M, fails, full, only = draw(4000, -1.0, 31, False)
print("\nplain, n=4000, seed 31: raw |r| with every reader counted", {z: round(mags(m)[0], 3) for z, m in zip(Z, M)})
fr = M[Z.index("French")]; fi = M[Z.index("Finnish")]
grains = Counter((lambda g: g.name if g else "fail")(best_affordable_grain(L["French"], p, TAU_DEFAULT)[0])
                 for p, r in sample_readers(4000))
fr_all, fr_read = mags(fr)[0], mags([r for r in fr if r[2] > 0])[0]
fi_all, fi_read = mags(fi)[0], mags([r for r in fi if r[2] > 0])[0]
print("French: failing readers %d of 4000 (%.1f%%); grains %s; raw |r| all %.3f, failing readers out %.3f" % (
    fails[Z.index("French")], 100 * fails[Z.index("French")] / 4000, dict(grains), fr_all, fr_read))
print("Finnish control: raw |r| all %.3f, failing readers out %.3f" % (fi_all, fi_read))

zw = [WEIGHTS["reading_accuracy"]["pa"][l] for l in STUDY_LANGS]
c1 = slope(zw) > 0 and slope(zw[::-1]) < 0
c2 = all(v > 0 for full, _, _ in signs["acquisition, mu = -2.5"] + signs["plain, mu = -2.5"] for v in full)
c3 = fi_read < fi_all
print("\ncontrols: Ziegler weights %+.3f, reversed %+.3f -> %s; mu = -2.5 full-sample slopes all positive -> %s;"
      " Finnish |r| falls when failing readers are left out -> %s" % (slope(zw), slope(zw[::-1]), c1, c2, c3))
ok = c1 and c2 and c3
print("ALL CONTROLS FIRE" if ok else "CONTROL FAILED"); sys.exit(0 if ok else 1)
