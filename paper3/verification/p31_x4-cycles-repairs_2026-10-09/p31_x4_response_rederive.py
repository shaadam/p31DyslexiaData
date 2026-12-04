"""
X4 re-derivation: paper 3's response layer under the ADOPTED convention
(accuracy counts links m = max(0, n-1); time counts units n), as model/cost.py
implements it (word_accuracy, decode_time). Every claim carries a control that
can fail. Also re-checks R2's link-form crossing identity (cycles return, A.3).

Run: python3 verification/p31_x4-cycles-repairs_2026-10-09/p31_x4_response_rederive.py
"""
import sys, math, random
import sympy as sp

import os
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
from model import cost as Cm
from model.languages import all_languages

out = []
def log(s=''):
    out.append(s); print(s)

n, s, h, a = sp.symbols('n sigma h a', positive=True)   # h = H + h0
loga = -(n - 1) * s * h          # adopted, n >= 1
T = n * (1 + s * h)

log('=' * 78)
log('1. Identities under the adopted convention (n >= 1), sympy')
r1 = sp.simplify(T - (n - loga) - s * h)
log(f'  T - (n - log a) - sigma*h = {r1}   (0 = section 6.3 form holds)')
r_old = sp.simplify(T - (n - loga))
log(f'  CONTROL old identity T - (n - log a) = {r_old}   (nonzero = old identity fails, fired)')
r2 = sp.simplify(T - (n + n / (n - 1) * (-loga)))
log(f'  T - (n + [n/(n-1)](-log a)) = {r2}   (0 = one channel at fixed n > 1)')
r2c = sp.simplify(T - (n + (-loga)))
log(f'  CONTROL slope-one line T - (n - log a) = {r2c}   (nonzero = fired)')

log('')
log('2. Severity sensitivities')
dla = sp.diff(loga, s); dlt = sp.diff(sp.log(T), s)
ratio_log = sp.simplify(-dla / dlt)
log(f'  |d log a/d sigma| / (d log T/d sigma) = {sp.factor(ratio_log)}')
log(f'  CONTROL old ratio n(1+sigma h) - new = {sp.simplify(n*(1+s*h) - ratio_log)}  (nonzero = fired)')
ex = ratio_log.subs({n: sp.Rational(3, 2), s: 1, h: sp.Rational(1, 2)})
log(f'  counterexample n=3/2, sigma*h=1/2: ratio = {ex}  (< 1: log time MORE sensitive)')
ex2 = ratio_log.subs({n: 2, s: 1, h: sp.Rational(1, 2)})
log(f'  n=2, sigma*h=1/2: ratio = {ex2}  (> 1)')
da = sp.diff(sp.exp(loga), s); dT = sp.diff(T, s)
ratio_raw = sp.simplify(-da / dT)
log(f'  raw |da/dsigma| / (dT/dsigma) = {ratio_raw}')
# sweep
random.seed(31)
viol_log_n2 = viol_raw = flips = 0
ctrl_old = 0
N = 200000
for _ in range(N):
    nn = 1 + random.random() * 9; ss = random.random() * 3; hh = random.random() * 2 + 1e-9
    rl = (nn - 1) * (1 + ss * hh)
    rr = (nn - 1) / nn * math.exp(-(nn - 1) * ss * hh)
    if nn >= 2 and ss > 0 and rl <= 1: viol_log_n2 += 1
    if rr >= 1: viol_raw += 1
    if rl < 1: flips += 1
    if nn * (1 + ss * hh) < 1: ctrl_old += 1
log(f'  sweep {N}: n>=2, sigma>0 with log ratio <= 1: {viol_log_n2} (0 expected)')
log(f'  sweep {N}: raw ratio >= 1: {viol_raw} (0 expected)')
log(f'  sweep {N}: draws where log ratio < 1 (log ordering flips): {flips} (>0 expected, n in (1,2))')
log(f'  CONTROL: old ratio n(1+sigma h) < 1 in {ctrl_old} draws (0: the old claim could not see the flip)')

log('')
log('3. Equal accuracy, different time (adopted), a = 0.8')
for nn in (2, 8):
    t = nn + nn / (nn - 1) * (-math.log(0.8))
    log(f'  n={nn}: time = {t:.3f}')

log('')
log('4. Whole-word grain (n <= 1): accuracy pinned at 1 by convention, time varies')
class G: pass
g = G(); g.size = 7.0; g.H = 0.1
for sig in (0.0, 0.5, 1.0):
    log(f'  sigma={sig}: word_accuracy={Cm.word_accuracy(g, sig, 7.0)}  decode_time={Cm.decode_time(g, sig, 7.0):.4f}')

log('')
log('5. Live functions vs identity, every rung, three severities')
mx = 0.0; nrungs = 0; low = []
for lang in all_languages():
    for gr in lang.grains:
        nn = lang.L / gr.size
        nrungs += 1
        if 1 < nn < 2: low.append((lang.name, gr.name, round(nn, 4), round(gr.H, 4)))
        for sig in (0.1, 0.5, 1.0):
            A = Cm.word_accuracy(gr, sig, lang.L); Tt = Cm.decode_time(gr, sig, lang.L)
            if nn >= 1:
                res = Tt - (nn - math.log(A)) - sig * (gr.H + Cm.H0_DEFAULT)
                mx = max(mx, abs(res))
log(f'  rungs: {nrungs}; max |T - (n - log a) - sigma(H+h0)| over n>=1: {mx:.2e}')
log(f'  rungs with 1 < n < 2 (log-scale ordering can flip): {low}')
for (ln, gn, nn, HH) in low:
    hh = HH + Cm.H0_DEFAULT
    sflip = (1 / (nn - 1) - 1) / hh
    log(f'    {ln} {gn}: log ratio > 1 iff sigma > {sflip:.4f}')

log('')
log('6. Does any alphabetic language afford its whole-word rung in the band?')
lo, hi = 5.0e-5, 3.189e-4
hits = []
for lang in all_languages():
    for gr in lang.grains:
        if Cm.assembly_penalty(gr.size, lang.L) == 0:
            for lam in (lo, Cm.LAMBDA_DEFAULT, hi):
                c = Cm.cost(gr, 0.0, lang.L, lam)
                if c <= Cm.TAU_DEFAULT:
                    hits.append((lang.name, gr.name, lam, round(c, 4)))
log(f'  zero-link rungs affordable at sigma=0 (lambda lo/adopted/hi): {hits}')
log('  (expected: Japanese only; any alphabetic entry means the whole-word case reaches the alphabetic set)')

log('')
log('7. Selected rungs with 1 < n < 2 anywhere in the band (best_affordable_grain, 241 sigma x 41 lambda)')
import numpy as np
sel = set()
for lang in all_languages():
    for lam in np.linspace(lo, hi, 41):
        for sig in np.linspace(0, 3, 241):
            gg, _ = Cm.best_affordable_grain(lang, sig, Cm.TAU_DEFAULT, lam)
            if gg is not None:
                nn = lang.L / gg.size
                if 1 < nn < 2: sel.add((lang.name, gg.name))
log(f'  selected: {sorted(sel)}')

log('')
log('8. R2 link-form crossing identity (A.3), sympy')
ni, nj, Hi, Hj, Ni, Nj, lam, h0, s0 = sp.symbols('n_i n_j H_i H_j N_i N_j lambda h0 sigma0')
Hjx = sp.solve(sp.Eq(Hi + lam*Ni + s0*(ni - 1), Hj + lam*Nj + s0*(nj - 1)), Hj)[0]
dL = ((nj - 1)*(Hj + h0) - (ni - 1)*(Hi + h0)).subs(Hj, Hjx)
cL = (ni - nj)*((nj - 1)*s0 - (Hi + h0)) - (nj - 1)*lam*(Nj - Ni)
log(f'  link form - direct: {sp.simplify(dL - cL)}')
dU = (nj*(Hj + h0) - ni*(Hi + h0)).subs(Hj, Hjx)
cU = (ni - nj)*(nj*s0 - (Hi + h0)) - nj*lam*(Nj - Ni)
log(f'  unit form - direct: {sp.simplify(dU - cU)}')
log(f'  CONTROL link form with n_j for n_j-1: {sp.simplify(dL - ((ni-nj)*(nj*s0-(Hi+h0)) - nj*lam*(Nj-Ni)))}  (nonzero = fired)')

with open(__file__.replace('.py', '.out'), 'w') as f:
    f.write('\n'.join(out) + '\n')
