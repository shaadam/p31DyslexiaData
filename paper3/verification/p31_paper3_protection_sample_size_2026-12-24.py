"""How many readers a test of protection needs when only readers with low phonological scores are selected.

    python3 verification/p31_paper3_protection_sample_size_2026-12-24.py        (a few seconds, no network)

Phonological and reading scores are normal with correlation 0.25 in the population. The study takes only the lowest
quarter of the phonological scores.
  A  The correlation inside that quarter, by the moments of a truncated normal and by numerical integration.
  B  The readers needed for 80% power (two-sided test at .05), by the Fisher transformation.
  C  The power at about that number, by simulation with a t test.
Controls: with no selection the correlation stays 0.25 and 124 readers are enough; with no true correlation the
simulated test rejects in about 5% of samples.
"""
import math
import sys
from statistics import NormalDist

import numpy as np
from scipy import integrate, stats

RHO, SHARE, REPS = 0.25, 0.25, 20000
Z = NormalDist()
ok = True


def check(name, holds):
    global ok
    ok &= bool(holds)
    print(f"  {name}:", "holds" if holds else "FAILS")


def by_moments(rho, q):
    z = Z.inv_cdf(q)
    h = Z.pdf(z) / q
    sd = math.sqrt(1 - z * h - h * h)                       # of the scores kept, a normal cut above z
    return rho * sd / math.sqrt(rho * rho * sd * sd + 1 - rho * rho)


def by_integration(rho, q):
    c = stats.norm.ppf(q)
    m = [integrate.quad(lambda x, p=p: x ** p * stats.norm.pdf(x), -12, c)[0] / q for p in (1, 2)]
    v = m[1] - m[0] ** 2
    return rho * v / math.sqrt(v * (rho * rho * v + 1 - rho * rho))


def readers(r):
    return math.ceil(((Z.inv_cdf(0.975) + Z.inv_cdf(0.8)) / math.atanh(r)) ** 2 + 3)


rng = np.random.default_rng(20261224)


def power(n, rho=RHO, q=SHARE):
    hits = 0
    for _ in range(REPS // 1000):
        x = stats.norm.ppf(rng.uniform(0, q, (1000, n)))
        y = rho * x + math.sqrt(1 - rho * rho) * rng.standard_normal((1000, n))
        x -= x.mean(1, keepdims=True)
        y -= y.mean(1, keepdims=True)
        r = (x * y).sum(1) / np.sqrt((x * x).sum(1) * (y * y).sum(1))
        hits += int((np.abs(r) * np.sqrt((n - 2) / (1 - r * r)) > stats.t.ppf(0.975, n - 2)).sum())
    return hits / REPS


a, b = by_moments(RHO, SHARE), by_integration(RHO, SHARE)
print("A. Correlation in the lowest quarter of the phonological scores")
print(f"  by the moments {a:.4f}, by integration {b:.4f}")
check("the two routes agree", abs(a - b) < 1e-6)
check("control, no selection gives 0.25 back", abs(by_moments(RHO, 1 - 1e-12) - RHO) < 1e-6)

print("\nB. Readers for 80% power")
print(f"  lowest quarter {readers(a)}; no selection {readers(RHO)}")

print(f"\nC. Simulated power, {REPS:,} samples each (simulation error about 0.003)")
p490, p124, p0 = power(490), power(124, q=1.0), power(490, rho=0.0)
print(f"  490 readers from the lowest quarter {p490:.2f}")
check("within 0.015 of 0.80", abs(p490 - 0.8) < 0.015)
print(f"  control, 124 readers with no selection {p124:.2f}")
check("within 0.015 of 0.80", abs(p124 - 0.8) < 0.015)
print(f"  control, no true correlation, 490 readers {p0:.2f}")
check("within 0.01 of 0.05", abs(p0 - 0.05) < 0.01)

print("\nALL CHECKS HOLD" if ok else "\nA CHECK FAILED")
sys.exit(0 if ok else 1)
