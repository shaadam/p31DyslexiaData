"""
Seeded counterexample searches for Appendix A.2 and A.3 of Paper 3.

    python3 verification/p31_p3_appendix_searches.py

Prints every count the two appendix sections quote. Each search is evidence for
a statement whose proof is the derivation printed in the appendix; a search is
not a proof. Each search carries a wrong variant of the rule, which must
mispredict, so the search can fail.

A.2  The exact critical reserve. A reader is manifest exactly when sigma > R,
     where R is +infinity if some grain has A = 0 and B <= tau, and otherwise
     the largest (tau - B)/A over grains with A > 0. Wrong variants: the rule
     without the infinite state, and the rule clipped to max(0, R) with a strict
     inequality (wrong only at zero severity).
A.3  The jump condition under a floor ell: the observable jumps upward exactly
     when K_j < K_i and -sigma_0*K_j > ell. Wrong variant: K_j < K_i alone.
     The sign law: a non-increasing response has non-positive covariance with
     severity; responses with an upward step can have a positive one.

Standard library only. Exit status 1 if any statement fails or any wrong
variant fails to mispredict.
"""
import random
import sys

SEED = 20261203
rng = random.Random(SEED)
failures = []


def report(ok, text):
    print(("[holds] " if ok else "[FAILS] ") + text)
    if not ok:
        failures.append(text)


def system():
    k = rng.randint(1, 5)
    gs = []
    for _ in range(k):
        H = rng.uniform(0, 3)
        N = rng.randint(0, 50000)
        A = 0.0 if rng.random() < 0.2 else rng.uniform(0.05, 8)
        gs.append((H, N, A))
    lam = 10 ** rng.uniform(-6, -3)
    tau = rng.uniform(0.2, 4)
    return gs, lam, tau


def reserve(gs, lam, tau, infinite_state=True):
    B = [(H + lam * N, A) for H, N, A in gs]
    if infinite_state and any(A == 0 and b <= tau for b, A in B):
        return float("inf")
    pos = [(tau - b) / A for b, A in B if A > 0]
    return max(pos) if pos else float("-inf")


# A.2 ------------------------------------------------------------------------
n_a2 = 120000
bad_exact = bad_noinf = bad_clip = bad_clip_positive_sigma = 0
for _ in range(n_a2):
    gs, lam, tau = system()
    sig = 0.0 if rng.random() < 0.1 else rng.uniform(0, 6)
    manifest = min(H + lam * N + sig * A for H, N, A in gs) > tau
    R = reserve(gs, lam, tau)
    bad_exact += (sig > R) != manifest
    bad_noinf += (sig > reserve(gs, lam, tau, infinite_state=False)) != manifest
    clip_wrong = (sig > max(0.0, R)) != manifest
    bad_clip += clip_wrong
    bad_clip_positive_sigma += clip_wrong and sig > 0
print(f"A.2: {n_a2:,} seeded severity-and-system pairs (seed {SEED})")
print(f"     exact rule: {bad_exact:,} mispredictions")
print(f"     rule without the infinite state: {bad_noinf:,} mispredictions")
print(f"     clipped rule with a strict inequality: {bad_clip:,} mispredictions, "
      f"{bad_clip_positive_sigma:,} of them at positive severity")
report(bad_exact == 0, "A.2 exact rule never mispredicts")
report(bad_noinf > 0, "A.2 wrong variant (no infinite state) mispredicts")
report(bad_clip > 0 and bad_clip_positive_sigma == 0,
       "A.2 clipped rule mispredicts, and only at zero severity")

# A.3 jump condition ---------------------------------------------------------
n_a3 = 400000
mis_full = mis_nofloor = 0
for _ in range(n_a3):
    Ki, Kj = rng.uniform(0, 6), rng.uniform(0, 6)
    s0 = rng.uniform(0.01, 3)
    ell = -rng.uniform(0, 12) if rng.random() < 0.8 else float("-inf")
    before, after = max(-s0 * Ki, ell), max(-s0 * Kj, ell)
    visible = after > before
    mis_full += ((Kj < Ki) and (-s0 * Kj > ell)) != visible
    mis_nofloor += (Kj < Ki) != visible
print(f"A.3: {n_a3:,} seeded switches")
print(f"     full condition: {mis_full:,} mismatches")
print(f"     without the floor clause: {mis_nofloor:,} mismatches")
report(mis_full == 0, "A.3 jump condition never mismatches")
report(mis_nofloor > 0, "A.3 wrong variant (no floor clause) mismatches")

# A.3 sign law ---------------------------------------------------------------
n_sched = 20000
mono = nonmono = pos_mono = pos_non = 0
for _ in range(n_sched):
    m = rng.randint(2, 5)
    cuts = sorted(rng.uniform(0, 2) for _ in range(m - 1))
    levels = [rng.uniform(-5, 0) for _ in range(m)]
    if rng.random() < 0.33:
        levels.sort(reverse=True)                  # non-increasing response
    S = [rng.lognormvariate(-1.0, 0.6) for _ in range(60)]

    def F(s, cuts=cuts, levels=levels):
        i = sum(s > c for c in cuts)
        return levels[i] - 0.3 * s                 # falls inside each piece
    ys = [F(s) for s in S]
    ms, my = sum(S) / len(S), sum(ys) / len(ys)
    cov = sum((a - ms) * (b - my) for a, b in zip(S, ys))
    if all(levels[i] >= levels[i + 1] for i in range(m - 1)):
        mono += 1
        pos_mono += cov > 1e-12
    else:
        nonmono += 1
        pos_non += cov > 1e-12
print(f"A.3: {n_sched:,} seeded step responses")
print(f"     non-increasing: {mono:,}, of which {pos_mono:,} have positive covariance")
print(f"     with an upward step: {nonmono:,}, of which {pos_non:,} have positive covariance")
report(mono > 0 and pos_mono == 0, "A.3 sign law: no non-increasing response has positive covariance")
report(pos_non > 0, "A.3 the law separates the cases: some responses with an upward step do")

print(f"\n{len(failures)} failing")
sys.exit(1 if failures else 0)
