"""G34-3 (an earlier run): the length slope on RAW latency by grade, Heß et al. (2026) trial data,
on exactly the sample of pipeline/run_development.py (real words, the 75 aligned items, rows with
log_time present), plus a Brinley-style check against general slowing.

Model per grade (trial-level OLS): latency_ms = c + m*length + b1*(logfreq - pooled mean) + b2*(surp - pooled mean).
  m      ms per letter;  c_at = latency at the shortest length in the set (covariates at pooled means)
  general slowing (every component scaled by one factor per grade) predicts m4/m2 = c4/c2, i.e. R = 1,
  where R = (m4/m2) / (c4/c2). R < 1: the length component shrinks proportionally more than the rest.
  Brinley slope: OLS of Grade 4 item means on Grade 2 item means (75 items).
Inference: cluster bootstrap over items, 400 draws, seed 181218 (this job's own seed).
Controls:
  P1 exp(log_time) equals the latency column on every kept row (to 1e-6 relative)
  P2 the log-scale length betas reproduce development_test.txt (0.0928, 0.0389) through the same rows
  N1 length shuffled within grade: |m| for every grade within its bootstrap noise (slope ~ 0) -- must hold
  N2 synthetic Grade 4 = Grade 2 trials x 0.6 (pure general slowing): R within 1e-9 of 1 -- must hold
  N3 synthetic Grade 4 = Grade 2 with the length component cut by half beyond x0.6: R < 0.75 -- must fire
"""
import os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "shim"))
ROOT = os.path.dirname(os.path.dirname(HERE))   # repository (or supplement folder) root
sys.path.insert(0, ROOT)
from pipeline.run_development import load   # sample definition only (filters and join); statistics below are this file's
df, _ = load()
df = df.copy()
df["ms"] = np.exp(df["log_time"].astype(float))
ok = True
p1 = np.allclose(df["ms"].values, df["latency"].astype(float).values, rtol=1e-6)
print("P1 exp(log_time) == latency on kept rows:", p1, "rows", len(df)); ok &= bool(p1)
LF, SU = df["logfreq"].mean(), df["surp"].mean(); LMIN = df["len"].min()

def fit(sub, y="ms", lencol="len"):
    X = np.column_stack([np.ones(len(sub)), sub[lencol] - LMIN, sub["logfreq"] - LF, sub["surp"] - SU]).astype(float)
    b, *_ = np.linalg.lstsq(X, sub[y].astype(float).values, rcond=None)
    return b[0], b[1]          # latency at shortest length, ms per letter

def zbeta(sub):
    X = np.column_stack([np.ones(len(sub)), sub["logfreq"], sub["len"], sub["surp"]]).astype(float)
    for j in (1, 2, 3): X[:, j] = (X[:, j] - X[:, j].mean()) / X[:, j].std()
    b, *_ = np.linalg.lstsq(X, sub["log_time"].values, rcond=None); return b[2]
z2, z4 = zbeta(df[df.grade == 2.0]), zbeta(df[df.grade == 4.0])
p2 = round(z2, 4) == 0.0928 and round(z4, 4) == 0.0389
print(f"P2 log-scale length betas {z2:.4f} {z4:.4f} reproduce 0.0928 0.0389:", p2); ok &= p2

print("\nRaw latency per grade (covariate-adjusted, length in letters, shortest length %g):" % LMIN)
est = {}
for g in (2.0, 3.0, 4.0):
    sub = df[df.grade == g]; c, m = fit(sub); est[g] = (c, m)
    print(f"  grade {int(g)}: n {len(sub):>6,}  ms/letter {m:8.1f}   latency at shortest length {c:8.1f} ms   mean {sub.ms.mean():7.1f} ms")
(c2, m2), (c4, m4) = est[2.0], est[4.0]
R = (m4 / m2) / (c4 / c2)
im = df.groupby(["key", "grade"])["ms"].mean().unstack()
bri = np.polyfit(im[2.0].values, im[4.0].values, 1)
print(f"\n  m4 - m2 = {m4 - m2:+.1f} ms/letter;  m4/m2 = {m4/m2:.3f};  c4/c2 = {c4/c2:.3f};  R = {R:.3f};  Brinley slope (G4 item means on G2) {bri[0]:.3f}, intercept {bri[1]:+.1f} ms")

items = df["key"].unique(); byitem = {k: g for k, g in df.groupby("key")}
rng = np.random.default_rng(181218)
import pandas as pd
dm, rr, bb = [], [], []
for _ in range(400):
    samp = rng.choice(items, size=len(items), replace=True)
    boot = pd.concat([byitem[k] for k in samp], ignore_index=True)
    g2, g4 = boot[boot.grade == 2.0], boot[boot.grade == 4.0]
    (a2, s2), (a4, s4) = fit(g2), fit(g4)
    dm.append(s4 - s2); rr.append((s4 / s2) / (a4 / a2))
    imb = boot.groupby(["key", "grade"])["ms"].mean().unstack().dropna()
    bb.append(np.polyfit(imb[2.0].values, imb[4.0].values, 1)[0])
q = lambda v: (np.mean(v), np.percentile(v, 2.5), np.percentile(v, 97.5))
for lab, v in (("m4 - m2 (ms/letter)", dm), ("R = (m4/m2)/(c4/c2)", rr), ("Brinley slope", bb)):
    mu, lo, hi = q(v); print(f"  bootstrap {lab:22s} mean {mu:+.3f}  95% CI [{lo:+.3f}, {hi:+.3f}]")
mlo, mhi = np.percentile(dm, [2.5, 97.5]); rlo, rhi = np.percentile(rr, [2.5, 97.5])
print("\n  raw length slope falls (CI of m4 - m2 below 0):", mhi < 0)
print("  length component shrinks more than general slowing (CI of R below 1):", rhi < 1)

# Controls
sh = df.copy(); rs = np.random.default_rng(7)
sh["len_sh"] = sh.groupby("grade")["len"].transform(lambda s: rs.permutation(s.values))
n1 = all(abs(fit(sh[sh.grade == g], lencol="len_sh")[1]) < 0.25 * abs(est[g][1]) for g in (2.0, 3.0, 4.0))
print("\nN1 shuffled length: slopes", [round(fit(sh[sh.grade == g], lencol='len_sh')[1], 1) for g in (2.0, 3.0, 4.0)], "near 0:", n1); ok &= n1
g2 = df[df.grade == 2.0]
fake4 = g2.copy(); fake4["ms"] = 0.6 * g2["ms"]
cf, mf = fit(fake4); Rg = (mf / m2) / (cf / c2)
n2 = abs(Rg - 1) < 1e-9; print(f"N2 pure general slowing: R = {Rg:.12f}, equals 1:", n2); ok &= n2
fake4b = g2.copy(); fake4b["ms"] = 0.6 * (g2["ms"] - 0.5 * m2 * (g2["len"] - LMIN))
cb, mb = fit(fake4b); Rb = (mb / m2) / (cb / c2)
n3 = Rb < 0.75; print(f"N3 length component cut by half: R = {Rb:.3f} < 0.75:", "FIRES" if n3 else "DID NOT FIRE"); ok &= n3
print("\nALL CONTROLS HOLD/FIRE" if ok else "\nA CONTROL FAILED"); sys.exit(0 if ok else 1)
