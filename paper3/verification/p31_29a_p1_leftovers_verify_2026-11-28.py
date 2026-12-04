"""an earlier run (2026-11-28): checks behind the an internal note round-1 leftover edits in the project notes.

Own route: sympy and exact fractions only; imports nothing from model/ or from the Pro return.
Each claim has a negative control that must fire (print CONTROL FIRES).
  L1  A.1: at H = 0 the log-accuracy slope is -(n-1)*h0; nonzero for h0 > 0, n > 1, but as small as wanted.
  L2  A.3: K_j - K_i at a crossing equals the printed expression; at a held crossing severity a larger
      coarse inventory N_j lowers K_j - K_i (favours the accuracy rise), so "pushes the other way" is wrong.
  L3  A.5 / C3: equal plain envelopes, unequal acquisition affordability (costs 2.09, 1.98, 2.065; tau = 2).
"""
import math
from fractions import Fraction as Fr
import sympy as sp

ok = True

# L1
s, H, h0, n = sp.symbols('sigma H h0 n', nonnegative=True)
logacc = -(n - 1) * s * (H + h0)
slope0 = sp.simplify(sp.diff(logacc, s).subs(H, 0))
c1 = sp.simplify(slope0 - (-(n - 1) * h0)) == 0
small = abs(float(slope0.subs({n: 2, h0: sp.Rational(1, 10**6)}))) < 1e-5
print('L1 slope at H=0 is -(n-1)*h0:', c1, '| can be below 1e-5 at n=2:', small)
# control: a claimed lower bound |slope| >= 0.01 for every h0 > 0 must fail
ctrl1 = not (abs(float(slope0.subs({n: 2, h0: sp.Rational(1, 10**6)}))) >= 0.01)
print('L1 CONTROL FIRES (lower-bound claim refuted):', ctrl1)
ok &= c1 and small and ctrl1

# L2
Hi, Hj, Ni, Nj, ni, nj, s0, lam = sp.symbols('H_i H_j N_i N_j n_i n_j sigma_0 lambda', real=True)
Hj_cross = sp.solve(sp.Eq(Hi + lam * Ni + s0 * (ni - 1), Hj + lam * Nj + s0 * (nj - 1)), Hj)[0]
Ki = (ni - 1) * (Hi + h0)
Kj = (nj - 1) * (Hj_cross + h0)
printed = (ni - nj) * ((nj - 1) * s0 - (Hi + h0)) - (nj - 1) * lam * (Nj - Ni)
c2 = sp.simplify(Kj - Ki - printed) == 0
dN = sp.diff(printed, Nj)
c2b = sp.simplify(dN + (nj - 1) * lam) == 0  # d/dN_j = -(n_j - 1)*lambda <= 0
print('L2 printed K_j - K_i identity:', c2, '| d/dN_j = -(n_j-1)*lambda (<= 0):', c2b)
wrong = (ni - nj) * (nj * s0 - (Hi + h0)) - (nj - 1) * lam * (Nj - Ni)  # control: n_j for n_j - 1 in the first bracket
ctrl2 = sp.simplify(Kj - Ki - wrong) != 0
print('L2 CONTROL FIRES (n_j substituted for n_j - 1 leaves a residual):', ctrl2)
ok &= c2 and c2b and ctrl2

# L3 (exact up to the exponentials, which are exact powers of 1/2 here)
def acq(H_, N_, n_, M, sv, kap, lp):
    k = math.exp(-kap * sv * N_)
    return H_ + lp * N_ + sv * (M - 1 - (M - n_) * k)
def plain(H_, N_, n_, sv, lp):
    return H_ + lp * N_ + sv * (n_ - 1)
A = [(0, 50, 5), (0, 150, 3), (0, 250, 1)]
B = [A[0], A[2]]
sv, kap, lp, tau = 13 / 25, math.log(2) / 26, 1 / 5000, 2.0
ca = [round(acq(*g, 5, sv, kap, lp), 9) for g in A]
cb = [round(acq(*g, 5, sv, kap, lp), 9) for g in B]
c3 = ca == [2.09, 1.98, 2.065] and min(ca) <= tau < min(cb)
grid = all(abs(min(plain(*g, s_, l_) for g in A) - min(plain(*g, s_, l_) for g in B)) < 1e-12
           for s_ in [0, 0.1, 0.52, 1, 3] for l_ in [0, 1e-4, 2e-4, 1e-2, 1])
print('L3 acquisition costs', ca, '| only A affordable at tau=2:', c3, '| plain minima equal on grid:', grid)
pa = [round(plain(*g, sv, lp), 9) for g in A]
ctrl3 = min(pa) == min(round(plain(*g, sv, lp), 9) for g in B) == 0.05
print('L3 CONTROL FIRES (acquisition off restores equal minima 0.05):', ctrl3, pa)
ok &= c3 and grid and ctrl3

# L4 (11-14 review F11): no grain with A_g > 0 and none affordable -> R = -inf, manifest at every sigma >= 0
def reserve(grains, tau_):
    if any(a == 0 and b <= tau_ for b, a in grains):
        return math.inf
    pos = [(tau_ - b) / a for b, a in grains if a > 0]
    return max(pos) if pos else -math.inf
def manifest(grains, tau_, sv_):
    return min(b + sv_ * a for b, a in grains) > tau_
G = [(3.0, 0), (2.5, 0)]  # (B_g, A_g): zero-assembly only, both above tau = 2
R = reserve(G, 2.0)
c4 = R == -math.inf and all(manifest(G, 2.0, x) == (x > R) for x in [0, 0.1, 1, 10])
print('L4 empty positive-slope set: R =', R, '| sigma > R matches brute force:', c4)
ctrl4 = not all(manifest(G, 2.0, x) == (x > max(0.0, 0.0)) for x in [0, 0.1])  # R taken as 0 misses sigma = 0
print('L4 CONTROL FIRES (R = 0 denies manifestation at sigma = 0):', ctrl4)
ok &= c4 and ctrl4

print('ALL', 'PASS' if ok else 'FAIL')
