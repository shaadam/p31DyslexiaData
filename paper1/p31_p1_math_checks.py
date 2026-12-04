#!/usr/bin/env python3
"""Cross-national dyslexia prevalence reflects the diagnostic definition: exact checks of the
section-2 statements, the Appendix A lemmas and the numbers behind Figure 1.

Every check prints PASS/FAIL and is paired with a NEGATIVE CONTROL that feeds a
deliberately wrong target through the same code path and must FAIL (i.e. the
check must be able to fire). A control that does not fire is reported as
NON-DISCRIMINATING and makes the run exit non-zero.

Exact arithmetic (fractions.Fraction) wherever an identity is claimed;
mpmath (50 digits) for Gaussian-copula numbers, which are not identities.
Exhaustive enumeration over small n is NUMERICAL EVIDENCE for the finite
lemmas, which are proved in Appendix A of the paper.
"""
from fractions import Fraction as Fr
from itertools import permutations, combinations, product
from math import comb, ceil, floor
import sys
import mpmath as mp

mp.mp.dps = 50
RESULTS = []


def check(name, ok, control_ok):
    """ok: target claim holds. control_ok: the wrong target ALSO 'held' (bad)."""
    status = "PASS" if ok else "FAIL"
    ctrl = "control fired" if not control_ok else "NON-DISCRIMINATING"
    RESULTS.append((name, status, ctrl))
    print(f"[{status}] {name}  | negative control: {ctrl}")


# ---------------------------------------------------------------- selection
def lowest_k_sets(scores, k):
    """All size-k sets an exact-rank rule may return (all tie-breaks)."""
    n = len(scores)
    order = sorted(range(n), key=lambda i: scores[i])
    cut = scores[order[k - 1]]
    below = [i for i in range(n) if scores[i] < cut]
    tied = [i for i in range(n) if scores[i] == cut]
    r = k - len(below)
    return [frozenset(below) | frozenset(c) for c in combinations(tied, r)]


def unique_cut(scores, k):
    s = sorted(scores)
    return s[k - 1] < s[k]


# ===================================================== U1: section-2 numbers
# (a) bounds P(M<Q) <= q <= P(M<=Q) on discrete distributions, exact.
def quantile(atoms, q):  # atoms: sorted list of (value, prob)
    c = Fr(0)
    for v, p in atoms:
        c += p
        if c >= q:
            return v


def lower_upper(atoms, q):
    Q = quantile(atoms, q)
    lo = sum((p for v, p in atoms if v < Q), Fr(0))
    hi = sum((p for v, p in atoms if v <= Q), Fr(0))
    return lo, hi


ok = True
ctrl_ok = True  # control: claim the strict rule always returns exactly q
import random
random.seed(31)
for _ in range(2000):
    m = random.randint(1, 6)
    w = [random.randint(1, 9) for _ in range(m)]
    tot = sum(w)
    atoms = [(i, Fr(wi, tot)) for i, wi in enumerate(w)]
    q = Fr(random.randint(1, 19), 20)
    lo, hi = lower_upper(atoms, q)
    ok &= (lo <= q <= hi)
    ctrl_ok &= (lo == q)
check("S1 bounds P(M<Q)<=q<=P(M<=Q), 2000 random discrete F (exact)", ok, ctrl_ok)

# (b) paper's monotone counterexample: U(0,1), q=1/2, g = 1{x>3/4}
atoms = [(0, Fr(3, 4)), (1, Fr(1, 4))]
lo, hi = lower_upper(atoms, Fr(1, 2))
check("S4 counterexample: strict 0, inclusive 3/4", (lo, hi) == (0, Fr(3, 4)),
      (lo, hi) == (Fr(1, 2), Fr(1, 2)))

# (c) finite-sample convention bound 1/448 + 1/1278 = 0.30 pp
b = Fr(1, 448) + Fr(1, 1278)
check("finite-sample bound 1/448+1/1278 rounds to 0.30 pp",
      round(float(b) * 100, 2) == 0.30, round(float(b) * 100, 2) == 0.50)
# exhaustive: floor/ceil fractions within 1/n of q, all n<=2000, q in 1..99 %
ok = all(abs(Fr(floor(n * Fr(p, 100)), n) - Fr(p, 100)) < Fr(1, n) and
         abs(Fr(ceil(n * Fr(p, 100)), n) - Fr(p, 100)) < Fr(1, n)
         for n in range(1, 2001) for p in (1, 5, 10, 16, 25, 50))
ctrl = all(abs(Fr(floor(n * Fr(p, 100)), n) - Fr(p, 100)) < Fr(1, 2 * n)
           for n in range(1, 2001) for p in (1, 5, 10, 16, 25, 50))
check("floor/ceil within 1/n of q (n<=2000, six q)", ok, ctrl)
# same convention in both countries: difference < 1/448 (sharper than paper)
diffs = [abs(Fr(floor(448 * Fr(p, 1000)), 448) - Fr(floor(1278 * Fr(p, 1000)), 1278))
         for p in range(1, 1000)]
check("same-convention gap max over q=0.001..0.999 is < 1/448",
      max(diffs) < Fr(1, 448), max(diffs) < Fr(1, 1278))

# (d) beta-binomial mean/variance of separately normed rate, exact
def betabin_moments(m, n, k):
    # U_(k) ~ Beta(k, m+1-k); K|U ~ Bin(n,U); exact pmf
    a, bb = k, m + 1 - k
    from math import factorial
    def B(x, y):  # Beta function for integers, exact
        return Fr(factorial(x - 1) * factorial(y - 1), factorial(x + y - 1))
    pmf = [comb(n, j) * B(j + a, n - j + bb) / B(a, bb) for j in range(n + 1)]
    assert sum(pmf) == 1
    mean = sum(Fr(j, n) * p for j, p in enumerate(pmf))
    var = sum((Fr(j, n) - mean) ** 2 * p for j, p in enumerate(pmf))
    return mean, var

ok = True; ctrl = True
for m, n, k in [(20, 15, 3), (50, 40, 5), (9, 7, 2), (100, 30, 10)]:
    mean, var = betabin_moments(m, n, k)
    ok &= mean == Fr(k, m + 1)
    ok &= var == Fr(k * (m + 1 - k) * (m + n + 1), n * (m + 1) ** 2 * (m + 2))
    ctrl &= var == Fr(k * (m + 1 - k), n * (m + 1) ** 2)  # binomial-only (wrong)
check("separate-norm rate: mean k/(m+1), variance formula exact", ok, ctrl)

# (d2) synthetic case: norming F0 = U[0,1], evaluation
#      G = U[0,2]. E[K/n] = E[G(F0^{-1}(U))] = E[U/2] = k/(2(m+1)), exact; with
#      k/(m+1) = 1/2 the cutoff is the norming median 1/2 and the evaluated share
#      below it is G(1/2) = 1/4, half the nominal rate. Control: the nominal 1/2.
ok = True; ctrl = True
for m, k in [(19, 10), (99, 50), (999, 500)]:
    EU = Fr(k, m + 1)                       # mean of Beta(k, m+1-k)
    rate = EU / 2                           # G(x) = x/2 on [0, 2]
    ok &= rate == Fr(1, 4)
    ctrl &= rate == Fr(1, 2)
check("synthetic case: U[0,1] norm, U[0,2] evaluation, rate 1/4 not 1/2", ok, ctrl)

# (e) departure 3: normal vs uniform at mean - 1 sd
nrm = mp.ncdf(-1)
uni = (mp.sqrt(3) - 1) / (2 * mp.sqrt(3))
check("departure 3: 15.9% vs 21.1%, gap 5.3 pp",
      (round(float(nrm) * 100, 1), round(float(uni) * 100, 1),
       round(float(uni - nrm) * 100, 1)) == (15.9, 21.1, 5.3),
      round(float(uni - nrm) * 100, 1) == 0.0)

# (f) departure 4: OR of two 5% tests: 5%, 9.75%, 10%
q = Fr(1, 20)
vals = (q, 2 * q - q * q, 2 * q)
check("departure 4: OR rate 5% / 9.75% / 10%", vals == (Fr(1, 20), Fr(39, 400), Fr(1, 10)),
      vals[1] == Fr(1, 10))

# (g) the 465 pairs: C(31,2)
check("tie count C(31,2)=465", comb(31, 2) == 465, comb(31, 2) == 31 * 2)

# ===================================================== U2: identity lemmas
# L1 (N&S, finite): identity holds for exact-rank rule iff x has unique cut,
#     y has unique cut, and max_{S} y < min_{S^c} y. Exhaustive n<=6, scores
#     drawn from a small alphabet so ties occur.
def identity_holds(x, y, k):
    Sx, Sy = lowest_k_sets(x, k), lowest_k_sets(y, k)
    return len(Sx) == 1 and len(Sy) == 1 and Sx[0] == Sy[0]

def ns_condition(x, y, k):
    if not unique_cut(x, k):
        return False
    S = lowest_k_sets(x, k)[0]
    out = [j for j in range(len(x)) if j not in S]
    return max(y[i] for i in S) < min(y[j] for j in out)

def no_reordering_condition(x, y, k):  # the "usual" sufficient condition
    n = len(x)
    return unique_cut(x, k) and all((x[i] < x[j]) == (y[i] < y[j]) and
                                    (x[i] == x[j]) == (y[i] == y[j])
                                    for i in range(n) for j in range(n))

ok = True; ctrl = True; nec_fail_example = None; cnt = 0
for n in range(2, 6):
    for x in product(range(3), repeat=n):
        for y in product(range(3), repeat=n):
            for k in range(1, n):
                cnt += 1
                a, b2 = identity_holds(x, y, k), ns_condition(x, y, k)
                ok &= (a == b2)
                # control: claim no-reordering is NECESSARY for identity
                if a and not no_reordering_condition(x, y, k):
                    ctrl = False
                    nec_fail_example = nec_fail_example or (x, y, k)
check(f"L1 identity <=> unique x-cut and no cross-cut inversion in y "
      f"({cnt} cases, n<=5, 3-letter alphabet)", ok, ctrl)
print("    minimal case where identity holds WITH reordering:", nec_fail_example)

# L2 (rank perturbation): if every child's rank moves by at most d, the number
#     of LEAVERS (equal to the number of entrants) is at most min(d,k,n-k), and
#     that bound is attained; status changes are twice the leavers.
ok = True; attained = True; ctrl_tight = True; ctrl_att = True
for n in range(2, 8):
    perms = list(permutations(range(n)))
    for k in range(1, n):
        S = set(range(k))
        best = {}
        for p in perms:  # p[i] = new rank of child with old rank i
            d = max(abs(p[i] - i) for i in range(n))
            sw = len(S - {i for i in range(n) if p[i] < k})
            best[d] = max(best.get(d, 0), sw)
        for d, sw in best.items():
            b0 = min(d, k, n - k)
            ok &= sw <= b0
            attained &= sw == b0
            if d > 0:
                ctrl_tight &= sw <= b0 - 1      # control: a bound one tighter
            ctrl_att &= sw == b0 + 1            # control: wrong attained value
check("L2 leavers <= min(d,k,n-k), exhaustive n<=7", ok, ctrl_tight)
check("L2 bound attained for every (n,k,d), n<=7", attained, ctrl_att)

# L3 (score perturbation / margin): if |y-x|_inf <= eps and the gap at the cut
#     x_(k+1)-x_(k) > 2 eps then identity holds; switches <= min(A,B).
random.seed(5)
ok = True; ctrl = True
for _ in range(20000):
    n = random.randint(3, 9); k = random.randint(1, n - 1)
    x = [Fr(random.randint(0, 40), 4) for _ in range(n)]
    if not unique_cut(x, k):
        continue
    eps = Fr(random.randint(0, 12), 8)
    y = [xi + Fr(random.randint(-8, 8), 8) * eps for xi in x]
    xs = sorted(x)
    S = lowest_k_sets(x, k)[0]
    A = sum(1 for i in S if x[i] >= xs[k] - 2 * eps)
    B = sum(1 for j in range(n) if j not in S and x[j] <= xs[k - 1] + 2 * eps)
    for Sy in lowest_k_sets(y, k):
        sw = len(S - Sy)
        ok &= sw <= min(A, B)
        if xs[k] - xs[k - 1] > 2 * eps:
            ok &= sw == 0
        if xs[k] - xs[k - 1] > eps and sw > 0:  # control: margin eps suffices (false)
            ctrl = False
check("L3 margin lemma: gap>2eps => no switch; switches<=min(A,B)", ok, ctrl)

# L4 ties with randomised tie-breaking: t tied, r taken.
ok = True; ctrl = True
for t in range(1, 14):
    for r in range(0, t + 1):
        sets = list(combinations(range(t), r))
        tot = Fr(0)
        for s1 in sets:
            for s2 in sets:
                tot += len(set(s1) - set(s2))
        exp_sw = tot / (len(sets) ** 2)
        ok &= exp_sw == Fr(r * (t - r), t)
        disjoint_possible = any(not (set(s1) & set(s2)) for s1 in sets for s2 in sets)
        ok &= disjoint_possible == (2 * r <= t)
        ctrl &= disjoint_possible == (2 * r < t)  # paper's "smaller than" as iff
check("L4 expected switches r(t-r)/t; disjoint possible iff 2r<=t (t<=13)", ok, ctrl)
print("    control: 'disjoint iff 2r < t' fails at 2r = t, as it should;"
      " the paper states 2r <= t")

# L5 identity at every k <=> same strict order and no ties (n<=5, alphabet 4)
ok = True; ctrl = True
for n in range(2, 6):
    for x in product(range(4), repeat=n):
        for y in product(range(4), repeat=n):
            allk = all(identity_holds(x, y, k) for k in range(1, n))
            same = len(set(x)) == n and all((x[i] < x[j]) == (y[i] < y[j])
                                            for i in range(n) for j in range(n))
            ok &= allk == same
            ctrl &= allk == (len(set(x)) == n)  # control: ignores y
check("L5 identity at every k <=> same strict order, no ties", ok, ctrl)

# C1 switching share under coupling with Gaussian copula: q - Phi2(z,z;rho)
def phi2(z, rho):
    return mp.quad(lambda t: mp.npdf(t) * mp.ncdf((z - rho * t) / mp.sqrt(1 - rho ** 2)),
                   [-mp.inf, z])

zq = mp.sqrt(2) * mp.erfinv(2 * mp.mpf("0.05") - 1)
tab = {}
for rho in ["0.5", "0.7", "0.8", "0.9", "0.95"]:
    c = phi2(zq, mp.mpf(rho))
    tab[rho] = (c, 1 - c / mp.mpf("0.05"))
    print(f"    q=5%, rho={rho}: C(q,q)={mp.nstr(c, 8)}, share of identified "
          f"who switch = {mp.nstr(1 - c / mp.mpf('0.05'), 6)}")
# Monte Carlo cross-check (independent route) at rho=0.9
import numpy as np
rng = np.random.default_rng(31)
Z = rng.standard_normal((2_000_000, 2))
X1 = Z[:, 0]; X2 = 0.9 * Z[:, 0] + np.sqrt(1 - 0.81) * Z[:, 1]
c1, c2 = np.quantile(X1, 0.05), np.quantile(X2, 0.05)
mc = np.mean((X1 < c1) & (X2 < c2))
target = float(tab["0.9"][0])
check(f"C1 Gaussian-copula C(.05,.05;0.9)={target:.5f} vs MC {mc:.5f}",
      abs(mc - target) < 6e-4, abs(mc - 0.05 * 0.05) < 6e-4)

# ===================================================== U3: composites
# Fréchet bounds for AND / OR of two locally normed percentile rules, and the
# claim that the composite rate depends on the copula only (marginal-free).
ok = True; ctrl = True
for q1, q2 in [(Fr(1, 20), Fr(1, 20)), (Fr(1, 10), Fr(1, 20)), (Fr(7, 10), Fr(1, 2))]:
    andlo, andhi = max(Fr(0), q1 + q2 - 1), min(q1, q2)
    orlo, orhi = max(q1, q2), min(Fr(1), q1 + q2)
    # attain them with comonotone / countermonotone uniform couplings on a grid
    N = 400
    u = [Fr(2 * i + 1, 2 * N) for i in range(N)]
    como = sum(1 for a in u if a < q1 and a < q2) / Fr(N)
    cntr = sum(1 for a in u if a < q1 and (1 - a) < q2) / Fr(N)
    ok &= (como == andhi and cntr == andlo)
    ok &= (q1 + q2 - como == orlo and q1 + q2 - cntr == orhi)
    ctrl &= (como == q1 * q2)  # control: independence value claimed as the max
check("composite AND in [max(0,q1+q2-1),min(q1,q2)], OR in [max,min(1,sum)]", ok, ctrl)

# marginal-free: same Gaussian copula, very different marginals -> same AND rate
Y1 = np.exp(2 * X1); Y2 = np.floor(1e6 * (X2 ** 3)) / 1e6  # increasing maps
d1, d2 = np.quantile(Y1, 0.05), np.quantile(Y2, 0.05)
mc2 = np.mean((Y1 < d1) & (Y2 < d2))
# control: change the copula (rho=0.5) with marginals untouched
X3 = 0.5 * Z[:, 0] + np.sqrt(0.75) * Z[:, 1]
mc3 = np.mean((X1 < c1) & (X3 < np.quantile(X3, 0.05)))
check(f"composite AND rate marginal-free: {mc:.5f} vs {mc2:.5f} after monotone maps",
      abs(mc - mc2) < 2e-4, abs(mc - mc3) < 2e-4)
for rho in ["0.5", "0.7", "0.9"]:
    c = tab[rho][0]
    print(f"    q=5% both, rho={rho}: AND={mp.nstr(c*100,4)}%  OR={mp.nstr((mp.mpf('0.1')-c)*100,4)}%")

# discrepancy-type composite: low reading percentile AND not-low IQ percentile
# rate = q1 - C(q1, q2): with q1=q2=0.16 under rho=0.6 vs 0.3 (copula only)
z16 = mp.sqrt(2) * mp.erfinv(2 * mp.mpf("0.16") - 1)
for rho in ["0.3", "0.6"]:
    c = phi2(z16, mp.mpf(rho))
    print(f"    reading<16th AND IQ>=16th, rho={rho}: {mp.nstr((mp.mpf('0.16')-c)*100,4)}%")

# ===================================================== U4: model-free toy
x = list(range(1, 21))                 # shallow orthography: 20 distinct scores
y = [max(0, s - 13) for s in x]        # deep: floor at 0, nondecreasing map (children 1..13 tie)
k = 2                                  # 10th percentile of 20
Sx = lowest_k_sets(x, k); Sy = lowest_k_sets(y, k)
tied = sum(1 for v in y if v == 0)
strict = sum(1 for v in y if v < 0); incl = sum(1 for v in y if v <= 0)
first = frozenset(sorted(i for i in range(20) if y[i] == 0)[:2])
last = frozenset(sorted(i for i in range(20) if y[i] == 0)[-2:])
reorders = any(x[i] < x[j] and y[i] > y[j] for i in range(20) for j in range(20))
toy_ok = (len(Sx) == 1 and tied == 13 and len(Sy) == comb(13, 2) == 78 and
          strict == 0 and incl == 13 and not (first & last) and not reorders and
          all(len(s) == 2 for s in Sy))
print(f"    toy: tied={tied}, admissible sets={len(Sy)}, strict={strict}/20, "
      f"inclusive={incl}/20, P(random set = shallow set)=1/{len(Sy)}, "
      f"expected switches between two random tie-breaks={Fr(2*11,13)}")
check("toy example numbers (20 children, floor at 0, k=2)", toy_ok,
      len(Sy) == comb(13, 2) and incl == 2)

# ===================================================== Figure 1, right panel
# Five populations: beta distributions with parameters (2, 5), (3, 4), (5, 3), (7, 2.5), (9, 2).
# Exact population values from the regularized incomplete beta function (mpmath), then the one
# simulated sample of 3,000 children per population that the figure shows (numpy, seed 31).
POPS = [("A", 2, 5), ("B", 3, 4), ("C", 5, 3), ("D", 7, mp.mpf("2.5")), ("E", 9, 2)]
bcdf = lambda x, a, b: mp.betainc(a, b, 0, x, regularized=True)
def bq(qq, a, b):
    return mp.findroot(lambda x: bcdf(x, a, b) - qq, (mp.mpf("1e-9"), 1 - mp.mpf("1e-9")), solver="bisect")
cutA, cutE = bq(mp.mpf("0.05"), 2, 5), bq(mp.mpf("0.05"), 9, 2)
exA = [bcdf(cutA, a, b) * 100 for _n, a, b in POPS]
exE = [bcdf(cutE, a, b) * 100 for _n, a, b in POPS]
print("    exact, A's 5th-percentile cutoff: " + ", ".join(f"{n} {mp.nstr(v, 4)}%" for (n, _a, _b), v in zip(POPS, exA)))
print("    exact, E's 5th-percentile cutoff: " + ", ".join(f"{n} {mp.nstr(v, 4)}%" for (n, _a, _b), v in zip(POPS, exE)))
check("Figure 1 exact: A's cutoff gives 5.0%, 0.4%, and under 0.01% in C, D, E",
      [round(float(v), 1) for v in exA[:2]] == [5.0, 0.4] and max(exA[2:]) < mp.mpf("0.01"),
      round(float(exA[1]), 1) == 0.6)  # control: the sample value 0.6% read as the population value
check("Figure 1 exact: E's cutoff gives 96%, 83%, 43%, 17% in A to D",
      [round(float(v)) for v in exE[:4]] == [96, 83, 43, 17], [round(float(v)) for v in exE[:4]] == [5, 5, 5, 5])
rng = np.random.default_rng(31)
samp = {n: np.sort(rng.beta(float(a), float(b), 3000)) for n, a, b in POPS}
cA = samp["A"][150]
pct = [100 * np.sum(samp[n] < samp[n][150]) / 3000 for n, _a, _b in POPS]
imp = [100 * np.sum(samp[n] <= cA) / 3000 for n, _a, _b in POPS]
print("    simulated sample (3,000 each, seed 31): percentile rule " + ", ".join(f"{v:.1f}" for v in pct)
      + "; A's cutoff " + ", ".join(f"{v:.1f}" for v in imp))
check("Figure 1 sample: percentile rule 5.0% everywhere; A's cutoff 5.0, 0.6, 0.0, 0.0, 0.0",
      [round(v, 1) for v in pct] == [5.0] * 5 and [round(v, 1) for v in imp] == [5.0, 0.6, 0.0, 0.0, 0.0],
      [round(v, 1) for v in imp] == [5.0] * 5)

bad = [r for r in RESULTS if r[1] == "FAIL" or r[2] == "NON-DISCRIMINATING"]
print(f"\n{len(RESULTS)} checks, {len(bad)} failing or non-discriminating")
for r in bad:
    print("   ", r)
sys.exit(1 if bad else 0)
