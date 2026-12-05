"""P31 Paper 1, section 3 (the worked case): recompute every derived number from the rates and
counts Lindgren, De Renzi and Richman (1985) print, each check paired with a negative control
that must fail. Needs Python 3 with numpy and mpmath. Seed 1985 for every simulation.

Inputs read from the article (Table 1, p. 1411; Table 2, p. 1411; Table 3, p. 1413; pp. 1409-1414):
  Italy 448 children, United States 1,278; rates 8.5/12, 3.6/7.3, 3.6/4.5 percent;
  evaluated children: Italy 38 and 16, United States 106 and 64 (dyslexia 1 and 2);
  norms of 70 children per country; reading-verbal IQ correlations .76 (Italy), .65 (US).
The United States evaluated denominator is not printed. It is taken as 69% of 1,278 (about 882),
the share the evaluated counts imply; the third row uses the rate (4.5% of 882, about 39.7), because
Lindgren gives no evaluated count for dyslexia 3.

Run 2026-12-04zj v31a. Exits non-zero if any check fails or any control does not fire.
"""
import math
import sys
import numpy as np
import mpmath as mp

out = []
def check(name, ok, ctl_fired, note=""):
    out.append((name, ok, ctl_fired))
    print(f"[{'PASS' if ok else 'FAIL'}] {name}  | negative control: {'control fired' if ctl_fired else 'CONTROL DID NOT FIRE'}")
    if note:
        print("    " + note)

ZC = 1.959963984540054
IT, US = 448, 1278

def z_pooled(x1, n1, x2, n2):
    p = (x1 + x2) / (n1 + n2)
    return (x1 / n1 - x2 / n2) / math.sqrt(p * (1 - p) * (1 / n1 + 1 / n2))

def ratio_ci(x1, n1, x2, n2):
    r = (x1 / n1) / (x2 / n2)
    se = math.sqrt(1 / x1 - 1 / n1 + 1 / x2 - 1 / n2)
    return r * math.exp(-ZC * se), r * math.exp(ZC * se)

# 1. Full-sample tests (Lindgren's 2.03 and 2.76; this paper's 0.84 for dyslexia 3)
zf = [z_pooled(.12 * US, US, .085 * IT, IT), z_pooled(.073 * US, US, .036 * IT, IT), z_pooled(.045 * US, US, 16, IT)]
zctl = z_pooled(.10 * US, US, .085 * IT, IT)
check("full-sample z = 2.03, 2.76 (2.766), 0.84",
      [round(z, 2) for z in zf[:1]] == [2.03] and abs(zf[1] - 2.766) < 5e-3 and round(zf[2], 2) == 0.84,
      round(zctl, 2) != 2.03, f"z = {zf[0]:.3f}, {zf[1]:.3f}, {zf[2]:.3f}; control US dyslexia-1 rate 10%: {zctl:.3f}")

# 2. Evaluated children: 69% share, 8.3% bound, z and intervals at D = 0.69 * 1278
share = [106 / (.12 * US), 64 / (.073 * US)]
D = 0.69 * US
ze = [z_pooled(106, D, 38, IT), z_pooled(64, D, 16, IT), z_pooled(.045 * D, D, 16, IT)]
ci = [ratio_ci(106, D, 38, IT), ratio_ci(64, D, 16, IT), ratio_ci(.045 * D, D, 16, IT)]
ze883 = z_pooled(106, 883, 38, IT); ci883 = ratio_ci(106, 883, 38, IT)
z40 = z_pooled(40, 882, 16, IT)
check("evaluated share 69%, none-met bound 8.3%",
      all(round(s, 2) == 0.69 for s in share) and round(106 / US * 100, 1) == 8.3,
      round(106 / (.10 * US), 2) != 0.69, f"shares {share[0]:.4f}, {share[1]:.4f}; 106/1278 = {106/US*100:.2f}%")
check("evaluated z = 1.96, 2.67, 0.80 at D = 0.69 x 1278",
      [round(z, 2) for z in ze] == [1.96, 2.67, 0.80],
      round(ze883, 2) != 1.96 and round(z40, 2) != 0.80,
      f"z = {ze[0]:.3f}, {ze[1]:.3f}, {ze[2]:.3f}; controls: D = 883 gives {ze883:.3f}; a whole count of 40 for row 3 gives {z40:.3f}")
check("evaluated 95% ratio intervals 0.996-2.02, 1.19-3.47, 0.71-2.23",
      round(ci[0][0], 3) == 0.996 and round(ci[0][1], 2) == 2.02 and [round(v, 2) for v in ci[1]] == [1.19, 3.47]
      and [round(v, 2) for v in ci[2]] == [0.71, 2.23],
      round(ci883[1], 2) != 2.02,
      "intervals " + ", ".join(f"{a:.3f}-{b:.3f}" for a, b in ci) + f"; control D = 883: upper end {ci883[1]:.3f}")

# 3. Norm scatter: cutoff = mean - SD of a 70-child normal norm, applied to 448 children
rng = np.random.default_rng(1985)
B, M, N = 100_000, 70, IT
x = rng.standard_normal((B, M))
cut = x.mean(1) - x.std(1, ddof=1)
u = 0.5 * (1 + np.vectorize(math.erf)(cut / math.sqrt(2)))
k = rng.binomial(N, u)
sd_sep = (k / N).std()
binom = math.sqrt(.16 * .84 / N)
rng_c = np.random.default_rng(1985)
kc = rng_c.binomial(N, 0.158655, size=B)          # control: a fixed cutoff gives only counting scatter
# overlap: the 70 norm children are drawn from the 448 counted children
rng2 = np.random.default_rng(1985)
B2 = 20_000
y = rng2.standard_normal((B2, N))
nrm = y[:, :M]                                    # i.i.d. rows, so the first 70 are a random 70 of the 448
cut2 = nrm.mean(1) - nrm.std(1, ddof=1)
sd_ov = ((y < cut2[:, None]).mean(1)).std()
check("norm scatter about 4.0 pp separate, 3.4 pp overlapping, 1.7 pp counting alone",
      round(sd_sep * 100, 1) in (3.9, 4.0, 4.1) and round(sd_ov * 100, 1) in (3.3, 3.4, 3.5) and round(binom * 100, 1) == 1.7,
      abs((kc / N).std() * 100 - 4.0) > 1.5,
      f"separate norm {sd_sep*100:.2f} pp; overlapping norm {sd_ov*100:.2f} pp; binomial {binom*100:.2f} pp; control fixed cutoff {(kc/N).std()*100:.2f} pp")

# 4. Bivariate normal illustration: reading and verbal IQ with r = .76 (Italy), .65 (US)
mp.mp.dps = 20
def rates(r):
    s = mp.sqrt(1 - r * r)
    f1 = lambda v: mp.npdf(v) * mp.ncdf((-1 - r * v) / s)
    f2 = lambda v: mp.npdf(v) * mp.ncdf((min(-1, v - 1) - r * v) / s)
    f3 = lambda v: mp.npdf(v) * mp.ncdf((min(-1, r * v - 2 * s) - r * v) / s)
    return [mp.quad(f1, [-mp.mpf(2) / 3, mp.inf]), mp.quad(f2, [-1, 0, mp.inf]), mp.quad(f3, [-1, mp.inf])]
it, us = rates(mp.mpf('0.76')), rates(mp.mpf('0.65'))
rat = [float(b / a) for a, b in zip(it, us)]
obs = [.085, .036, .036, .12, .073, .045]
frac = [float(v) / o for v, o in zip(it + us, obs)]
eq = rates(mp.mpf('0.70'))
check("model ratios 1.37, 1.68, 1.21; model rates 36-66% of observed",
      [round(v, 2) for v in rat] == [1.37, 1.68, 1.21] and round(min(frac), 2) == 0.36 and round(max(frac), 2) == 0.66,
      [round(float(b / a), 2) for a, b in zip(eq, eq)] != [1.37, 1.68, 1.21],
      f"ratios {rat[0]:.3f}, {rat[1]:.3f}, {rat[2]:.3f}; model/observed {min(frac):.3f} to {max(frac):.3f}; control equal correlations: ratios 1")

# 5. Fisher z for .76 against .65, 70 children each
fz = (math.atanh(.76) - math.atanh(.65)) / math.sqrt(2 / 67)
fzc = (math.atanh(.76) - math.atanh(.66)) / math.sqrt(2 / 67)
check("correlation difference z = 1.28", round(fz, 2) == 1.28, round(fzc, 2) != 1.28, f"z = {fz:.3f}; control .66: {fzc:.3f}")

nf = sum(1 for _, ok, c in out if not (ok and c))
print(f"\n{len(out)} checks, {nf} failing or non-discriminating")
sys.exit(1 if nf else 0)
