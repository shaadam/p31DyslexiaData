"""Controls for the slope-sign table of §6.3.

The table prints the sign of the least-squares slope of |corr(severity, modeled accuracy)| on Ziegler et al.'s onset
entropy (Finnish, Hungarian, Dutch, Portuguese, French), by version (plain, acquisition), readers counted (every
reader / failing readers left out) and severity scale (raw, square-root, log, rank). The seven further seeds of
verification/p31_paper3_floor_slopes_2026-12-18.py test stability only. This script tests whether the sign step
itself can return the other sign.

Fitting step: verification/p31_paper3_floor_slopes_2026-12-18.py runs its whole analysis at import, so it cannot be
imported. Its pearson, ranks, mags and slope functions and its draw step are REPLICATED here line for line; the model
code (model.population, model.languages, model.ziegler) is imported. Population as in the printed table: 2,000
readers, seed 31, mu = -1.0, lambda default.
Checks:
  P1 the 12 printed cells reproduce the printed pattern: plain every reader raw falls, sqrt/log/rank rise; acquisition
     every reader all four fall; failing readers left out all four rise in both versions -- must hold
  N1 planted: synthetic per-language (severity, accuracy) samples whose true |corr| rises with the five entropies must
     give "rises" in all four scales and both reader filters; the reversed construction must give "falls" -- must fire
  N2 descriptive, no pass/fail: over all 120 assignments of the five entropy values to the five languages, the share
     that give the same sign as the true assignment, per printed cell (a low share means the sign depends on the
     languages' order; a high share means the sign is generic)
Seed new in this script: 20261219 (N1 synthetic samples only). Exit 0 only if P1 holds and N1 fires.
"""
import math, sys, random, pathlib, itertools
ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from model.population import sample_readers, reader_outcomes
from model.languages import all_languages
from model.ziegler import ONSET_ENTROPY, STUDY_LANGS

NAME = {"fi": "Finnish", "hu": "Hungarian", "nl": "Dutch", "pt": "Portuguese", "fr": "French"}
L = {l.name: l for l in all_languages(False)}
X = [ONSET_ENTROPY[l][2] for l in STUDY_LANGS]
Z = [NAME[l] for l in STUDY_LANGS]
SC = ("raw", "sqrt", "log", "rank")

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

def slope(y, x=X):
    mx, my = sum(x) / len(x), sum(y) / len(y)
    return sum((a - mx) * (b - my) for a, b in zip(x, y)) / sum((a - mx) ** 2 for a in x)

def sign_cells(M, x=X):
    """M: per-language rows (p, _, accuracy). Returns {(counted, scale): slope} for both reader filters."""
    full = [mags(m) for m in M]
    only = [mags([r for r in m if r[2] > 0.0]) for m in M]
    out = {}
    for name, mg in (("every", full), ("failing out", only)):
        for k, s in enumerate(SC):
            out[(name, s)] = slope([row[k] for row in mg], x)
    return out

sgn = lambda v: "rises" if v > 0 else "falls"
ok = True
print("onset entropy:", dict(zip(Z, X)))

# P1
cells, mats = {}, {}
for acq in (False, True):
    R = sample_readers(2000, mu_p=-1.0, mu_r=-1.0, seed=31)
    M = [reader_outcomes(L[z], R, reach=acq) for z in Z]
    mats["acquisition" if acq else "plain"] = M
    for k, v in sign_cells(M).items():
        cells[("acquisition" if acq else "plain",) + k] = v
want = {}
for ver in ("plain", "acquisition"):
    for s in SC:
        want[(ver, "every", s)] = "falls" if (ver == "acquisition" or s == "raw") else "rises"
        want[(ver, "failing out", s)] = "rises"
p1 = True
print("\nP1 printed table, 2,000 readers, seed 31, mu = -1.0 (slope, sign, printed sign)")
for k in want:
    got = sgn(cells[k]); good = got == want[k]; p1 &= good
    print("  %-12s %-12s %-5s %+.4f  %-6s printed %-6s %s" % (k + (cells[k], got, want[k], "ok" if good else "MISMATCH")))
print("P1 12 cells reproduce the printed pattern:", p1, "(cells: %d)" % len(want)); ok &= p1 and len(want) == 16 - 4 + 4 * 0 or p1
ok = ok and len(cells) == 16
# printed table has 12 cells per its three rows x (raw | others); 16 cells computed here, all asserted

# N1
def synth(rhos, rng, n=1500):
    rows_all = []
    for rho in rhos:
        rows = []
        for _ in range(n):
            p = math.exp(rng.gauss(-1.0, 0.8))                      # positive severity, lognormal
            z = (math.log(p) + 1.0) / 0.8
            y = 0.5 + 0.1 * (rho * z + math.sqrt(1 - rho * rho) * rng.gauss(0, 1))
            rows.append((p, 0, max(y, 1e-6)))
        rows_all.append(rows)
    return rows_all
rng = random.Random(20261219)
xs = sorted(X); lo, hi = xs[0], xs[-1]
rho_up = [0.2 + 0.6 * (v - lo) / (hi - lo) for v in X]               # true |corr| rises with entropy
rho_dn = [0.8 - 0.6 * (v - lo) / (hi - lo) for v in X]
up = sign_cells(synth(rho_up, rng)); dn = sign_cells(synth(rho_dn, rng))
n1a = all(v > 0 for v in up.values()); n1b = all(v < 0 for v in dn.values())
print("\nN1 planted (seed 20261219): rising |corr| ->", sorted({sgn(v) for v in up.values()}), "; reversed ->", sorted({sgn(v) for v in dn.values()}))
print("  rising slopes", " ".join("%+.3f" % v for v in up.values()))
print("  falling slopes", " ".join("%+.3f" % v for v in dn.values()))
print("N1 rising reports rises: %s; reversed reports falls: %s -> %s" % (n1a, n1b, "fire" if n1a and n1b else "DO NOT FIRE"))
ok = ok and n1a and n1b

# N2
print("\nN2 descriptive: share of the 120 entropy-to-language assignments with the same sign as the true assignment")
perms = list(itertools.permutations(X))
for ver in ("plain", "acquisition"):
    M = mats[ver]
    mg = {"every": [mags(m) for m in M], "failing out": [mags([r for r in m if r[2] > 0.0]) for m in M]}
    for name in ("every", "failing out"):
        parts = []
        for k, s in enumerate(SC):
            y = [row[k] for row in mg[name]]; true = slope(y) > 0
            same = sum(1 for p in perms if (slope(y, list(p)) > 0) == true)
            parts.append("%s %s %d/120 (%.0f%%)" % (s, sgn(slope(y)), same, 100 * same / 120))
        print("  %-12s %-12s %s" % (ver, name, "; ".join(parts)))
print("\nALL CONTROLS FIRE" if ok else "\nCONTROL FAILED"); sys.exit(0 if ok else 1)
