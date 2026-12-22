"""an earlier run, after the G01 round-2 read (H1, H2). Cited in §6.3 from the G01 repair of an earlier run (H2).
Ziegler et al. (2010) state their depth effect as a slope: the phonological-awareness weight on reading accuracy
grows with onset entropy (HLM gamma_11 = 0.689, p <= .05; model/ziegler.py HLM_ENTROPY_ON_PA). The scorecard tests a
step-wise rise instead. This script (1) applies the step-wise test to Ziegler et al.'s own Table 2 weights, and
(2) fits, for each configuration and severity scale in checks/p31_paper3_step_test_2026-12-18.out, the OLS slope of
the model's |r(severity, accuracy)| on Ziegler et al.'s onset entropy (model/ziegler.py ONSET_ENTROPY).
Controls (must fire): Ziegler et al.'s own weights give a positive slope; the same weights reversed give a negative
slope; a constructed rising vector passes the step test and its reverse fails.
"""
import re, sys, pathlib
ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from model.ziegler import ONSET_ENTROPY, WEIGHTS, STUDY_LANGS
NAME = {"fi": "Finnish", "hu": "Hungarian", "nl": "Dutch", "pt": "Portuguese", "fr": "French"}
x = [ONSET_ENTROPY[l][2] for l in STUDY_LANGS]
def slope(y):
    mx, my = sum(x) / len(x), sum(y) / len(y)
    return sum((a - mx) * (b - my) for a, b in zip(x, y)) / sum((a - mx) ** 2 for a in x)
def rises(v): return all(b >= a for a, b in zip(v, v[1:]))
zw = [WEIGHTS["reading_accuracy"]["pa"][l] for l in STUDY_LANGS]
print("onset entropy:", dict(zip(STUDY_LANGS, x)))
print("Ziegler et al. Table 2 PA weights on reading accuracy:", dict(zip(STUDY_LANGS, zw)))
print(f"  step-wise test on their own weights: {'passes' if rises(zw) else 'FAILS'}; OLS slope on onset entropy: {slope(zw):+.3f}")
ok = slope(zw) > 0 and slope(zw[::-1]) < 0 and rises([1, 2, 3, 4, 5]) and not rises([5, 4, 3, 2, 1])
print(f"controls: own slope {slope(zw):+.3f} > 0, reversed {slope(zw[::-1]):+.3f} < 0, rising passes, reversed fails ->", "fire" if ok else "DO NOT FIRE")
src = ROOT / "checks" / "p31_paper3_step_test_2026-12-18.out"   # repository copy
if not src.exists():                                             # supplement: run_all.py records it here
    src = ROOT / "expected" / "verification__p31_paper3_step_test_2026-12-18.py.txt"
out = src.read_text()
print("\nmodel slope of |r| on onset entropy (positive = Ziegler et al.'s direction)")
res = {}
for l in out.splitlines():
    m = re.match(r"(\S+)\s+(raw|sqrt|log|rank)\s+(\{.*?\})\s+A\(", l)
    if not m: continue
    d = eval(m.group(3)); b = slope([d[NAME[k]] for k in STUDY_LANGS]); res[(m.group(1), m.group(2))] = b
for cfg in dict.fromkeys(k[0] for k in res):
    print(f"  {cfg:18s}", "  ".join(f"{s}:{res[(cfg, s)]:+.2f}" for s in ("raw", "sqrt", "log", "rank")))
ok &= len(res) == 20
print("\n20 cells read" if len(res) == 20 else f"\nONLY {len(res)} CELLS")
print("ALL CONTROLS FIRE" if ok else "CONTROL FAILED"); sys.exit(0 if ok else 1)
