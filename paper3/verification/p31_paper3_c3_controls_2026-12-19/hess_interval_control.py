"""Section 6.4: controls on the trial-data intervals that can fail.

The section 6.4 reanalysis (pipeline/run_development.py) reports a cluster-bootstrap interval for the Grade-4-minus-
Grade-2 change in the length slope, [-0.074, -0.032], and in the ambiguity slope, [-0.029, +0.037]. A bootstrap interval
alone cannot show that the procedure would return zero when there is no change, or find a change of known size.

  P1  Reproduction: the same sample (load() of run_development.py), the same betas() and the same 400-draw item
      bootstrap with seed 20260806 must give the printed length interval to three decimals.
  N1  Null (must hold): grade labels permuted among each item's responses (seed 20261219), which removes any grade
      difference while keeping the items. The length and ambiguity intervals must both contain zero.
  N2  Planted change (must fire): on the permuted data, Grade 4's log latency gets c * (z-scored length) added, with
      c = -0.05, and separately c * (z-scored ambiguity). The interval must exclude zero and contain c.
      If the procedure cannot find a planted change of the printed size, the printed interval means nothing.

Data: data/raw/data_study1_long.sav (Hess et al., 2026, OSF; the article is CC BY 4.0, the deposit names no licence; gitignored). Read through the stdlib SPSS reader
shim of verification/p31_paper3_raw_latency_2026-12-18/, so pyreadstat is not needed.
"""
import os, sys
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "p31_paper3_raw_latency_2026-12-18", "shim"))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, ROOT)
from pipeline.run_development import load, betas, N_BOOT, SEED   # sample, statistic and bootstrap size of section 6.4

df, _ = load()
df = df.reset_index(drop=True)


def interval(d, seed=SEED):
    items = d["key"].unique()
    byitem = {k: g for k, g in d.groupby("key")}
    rng = np.random.default_rng(seed)
    dl, ds = [], []
    for _ in range(N_BOOT):
        samp = rng.choice(items, size=len(items), replace=True)
        boot = pd.concat([byitem[k] for k in samp], ignore_index=True)
        g2, g4 = boot[boot["grade"] == 2.0], boot[boot["grade"] == 4.0]
        if len(g2) < 200 or len(g4) < 200:
            continue
        l2, s2 = betas(g2); l4, s4 = betas(g4)
        dl.append(l4 - l2); ds.append(s4 - s2)
    return [(float(np.mean(v)),) + tuple(float(x) for x in np.percentile(v, [2.5, 97.5])) for v in (dl, ds)]


ok = True
(lm, llo, lhi), (sm, slo, shi) = interval(df)
p1 = (round(lm, 3), round(llo, 3), round(lhi, 3)) == (-0.054, -0.074, -0.032)
print(f"P1 length {lm:+.4f} [{llo:+.4f}, {lhi:+.4f}]  ambiguity {sm:+.4f} [{slo:+.4f}, {shi:+.4f}]  reproduces print: {p1}")
ok &= p1

rng = np.random.default_rng(20261219)
null = df.copy()
null["grade"] = null.groupby("key")["grade"].transform(lambda g: rng.permutation(g.values))
(lm, llo, lhi), (sm, slo, shi) = interval(null)
n1 = llo < 0 < lhi and slo < 0 < shi
print(f"N1 grades permuted within items: length {lm:+.4f} [{llo:+.4f}, {lhi:+.4f}]  ambiguity {sm:+.4f} [{slo:+.4f}, {shi:+.4f}]  both contain zero: {n1}")
ok &= n1

C = -0.05
for name, col, k in (("length", "len", 0), ("ambiguity", "surp", 1)):
    pl = null.copy()
    g4 = pl["grade"] == 4.0
    z = (pl.loc[g4, col] - pl.loc[g4, col].mean()) / pl.loc[g4, col].std(ddof=0)
    pl.loc[g4, "log_time"] = pl.loc[g4, "log_time"].astype(float) + C * z
    m, lo, hi = interval(pl)[k]
    fires = hi < 0 and lo <= C <= hi
    print(f"N2 planted {name} change {C}: {m:+.4f} [{lo:+.4f}, {hi:+.4f}]  excludes zero and contains {C}: {'FIRES' if fires else 'DID NOT FIRE'}")
    ok &= fires

print("ALL CONTROLS HOLD/FIRE" if ok else "CONTROL FAILED")
sys.exit(0 if ok else 1)
