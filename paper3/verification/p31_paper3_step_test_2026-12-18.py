"""P31 Grain Paper 3 §6.3 (G34-1, an earlier run): independent re-test of G34-1 (accuracy-channel direction vs severity scale).

Shares no code with model/evidence.py (the scorecard predicates), the appendix-table scripts,
or the adjudicator's check_c01_scale.py: own population sampler (same lognormal law and seed
as the model's documented defaults), own Pearson, own average ranks, own predicates.
Uses only the model's per-reader outcome function (model.population.reader_outcomes),
which is the object under test, and the language table (model.languages.all_languages).

Predicates per configuration and severity scale f:
  A  French minus Finnish |assoc| > 0   (deepest vs shallowest on Ziegler et al.'s depth index)
  B  Table B1 predicate: |assoc| non-decreasing over the five languages sorted by our H_phoneme
  C  Spearman of |assoc| against the Ziegler depth order (fi, hu, nl, pt, fr)
Controls:
  P1 raw scale, n=4000, mu=-1 reproduces 0.780 (Finnish) and 0.669 (French) of paragraph 120
  P2 predicate B on the raw scale reproduces the scorecard's five "fail" cells
  N1 rank statistic identical under exp() of severity (monotone map): must hold
  N2 a non-monotone map (|log s - median|) must change predicate A or move ranks by > 0.05: must fire
  N3 deliberately broken predicate (order reversed) must flip at least one verdict: must fire
"""
import math, random, sys
import os
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from model.population import reader_outcomes
from model.languages import all_languages

CONF = {  # copied by value from the paper's Appendix B column definitions (not imported)
    "baseline":          dict(reach=False, lam=2e-4, kappa=None, mu=-1.0),
    "reach@old-lambda":  dict(reach=True,  lam=2e-4, kappa=2e-3, mu=-1.0),
    "reachability":      dict(reach=True,  lam=2e-5, kappa=2e-3, mu=-1.0),
    "reach@sane-pop":    dict(reach=True,  lam=2e-4, kappa=2e-3, mu=-2.5),
    "baseline@sane-pop": dict(reach=False, lam=2e-4, kappa=None, mu=-2.5),
}
ZORDER = ["Finnish", "Hungarian", "Dutch", "Portuguese", "French"]

def readers(n, mu, s=0.6, rho=0.5, seed=31):
    g = random.Random(seed); out = []
    for _ in range(n):
        a = g.gauss(0.0, 1.0); b = g.gauss(0.0, 1.0)
        out.append((math.exp(mu + s*a), math.exp(mu + s*(rho*a + math.sqrt(1-rho*rho)*b))))
    return out

def r_(x, y):
    n = len(x); mx = sum(x)/n; my = sum(y)/n
    c = sum((p-mx)*(q-my) for p, q in zip(x, y))
    return c / math.sqrt(sum((p-mx)**2 for p in x) * sum((q-my)**2 for q in y))

def avg_ranks(v):
    idx = sorted(range(len(v)), key=v.__getitem__); out = [0.0]*len(v); i = 0
    while i < len(idx):
        j = i
        while j + 1 < len(idx) and v[idx[j+1]] == v[idx[i]]: j += 1
        for k in range(i, j+1): out[idx[k]] = (i + j)/2.0 + 1.0
        i = j + 1
    return out

LANGS = {l.name: l for l in all_languages(include_japanese=False)}
HORDER = sorted(ZORDER, key=lambda n: LANGS[n].grain("phoneme").H)

def outcomes(cfg, n):
    rd = readers(n, cfg["mu"])
    kw = dict(reach=cfg["reach"], lam=cfg["lam"])
    if cfg["reach"]: kw["kappa"] = cfg["kappa"]
    return {nm: reader_outcomes(LANGS[nm], rd, **kw) for nm in ZORDER}

SCALES = {"raw": lambda s: s, "sqrt": math.sqrt, "log": math.log, "rank": None}

def assoc(rows, scale):
    x = [r[0] for r in rows]; y = [r[2] for r in rows]
    if scale == "rank": return abs(r_(avg_ranks(x), avg_ranks(y)))
    f = SCALES[scale]; return abs(r_([f(v) for v in x], y))

def verdicts(a, order=HORDER):
    A = a["French"] > a["Finnish"]
    ws = [a[n] for n in order]
    B = all(ws[i] <= ws[i+1] + 1e-9 for i in range(len(ws)-1))
    C = r_(avg_ranks([a[n] for n in ZORDER]), [1, 2, 3, 4, 5])
    return A, B, C

ok = True
print("H_phoneme order:", [(n, round(LANGS[n].grain('phoneme').H, 4)) for n in HORDER])
# P1
o4 = outcomes(CONF["baseline"], 4000)
raw4 = {n: assoc(o4[n], "raw") for n in ZORDER}
p1 = round(raw4["Finnish"], 3) == 0.780 and round(raw4["French"], 3) == 0.669
print("P1 raw n=4000:", {n: round(v, 3) for n, v in raw4.items()}, "PASS" if p1 else "FAIL"); ok &= p1
for sc in ("sqrt", "log", "rank"):
    a = {n: assoc(o4[n], sc) for n in ZORDER}
    print(f"   n=4000 {sc:5s}", {n: round(v, 3) for n, v in a.items()}, "A=%s B=%s C=%+.2f" % verdicts(a))
print()
res = {}
for c, cfg in CONF.items():
    o = outcomes(cfg, 2000)
    fail0 = {n: sum(1 for r in o[n] if r[2] == 0.0) for n in ZORDER}
    for sc in SCALES:
        a = {n: assoc(o[n], sc) for n in ZORDER}
        res[(c, sc)] = (a, verdicts(a))
        A, B, C = res[(c, sc)][1]
        print(f"{c:18s} {sc:5s}", {n: round(v, 3) for n, v in a.items()}, f"A(Fr>Fi)={A} B(monotone)={B} C={C:+.2f}")
    print("   readers at accuracy 0:", fail0)
    # readers who can read, rank only
    a = {}
    for n in ZORDER:
        rr = [r for r in o[n] if r[2] > 0.0]
        a[n] = assoc(rr, "rank") if len(rr) > 2 else float('nan')
    print("   rank among readers:", {n: round(v, 3) for n, v in a.items()}, "A=%s" % (a["French"] > a["Finnish"]))
# P2: raw predicate B fails in every configuration (scorecard cells all "fail")
p2 = all(not res[(c, "raw")][1][1] for c in CONF)
print("\nP2 raw predicate B fails in all five configurations (scorecard 'fail' x5):", "PASS" if p2 else "FAIL"); ok &= p2
# N1
o = outcomes(CONF["baseline"], 2000)
n1 = all(abs(abs(r_(avg_ranks([math.exp(r[0]) for r in o[n]]), avg_ranks([r[2] for r in o[n]]))) - res[("baseline", "rank")][0][n]) < 1e-12 for n in ZORDER)
print("N1 rank unchanged under exp:", "HOLDS" if n1 else "FAIL"); ok &= n1
# N2
med = sorted(math.log(r[0]) for r in o["Finnish"])[1000]
moved = max(abs(abs(r_(avg_ranks([abs(math.log(r[0]) - med) for r in o[n]]), avg_ranks([r[2] for r in o[n]]))) - res[("baseline", "rank")][0][n]) for n in ZORDER)
n2 = moved > 0.05
print("N2 non-monotone map moves rank assoc by", round(moved, 3), "FIRES" if n2 else "DID NOT FIRE"); ok &= n2
# N3
flip = any(verdicts(res[(c, "rank")][0], order=HORDER[::-1])[1] != res[(c, "rank")][1][1] for c in CONF) or \
       any(verdicts(res[(c, "raw")][0], order=HORDER[::-1])[1] != res[(c, "raw")][1][1] for c in CONF)
print("N3 reversed-order predicate flips a verdict:", "FIRES" if flip else "DID NOT FIRE"); ok &= flip
print("\nSUMMARY per configuration (A = French above Finnish; B = Table B1 monotone predicate):")
for c in CONF:
    print(f"  {c:18s}", "  ".join(f"{sc}:A={'Y' if res[(c,sc)][1][0] else 'n'},B={'Y' if res[(c,sc)][1][1] else 'n'}" for sc in SCALES))
print("ALL CONTROLS HOLD/FIRE" if ok else "A CONTROL FAILED"); sys.exit(0 if ok else 1)
