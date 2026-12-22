"""Independent recompute of P31 Morfessor per-alpha syllable lose-sets.
Shares no code with pipeline/ or model/: reads the TSVs, decides each
(language, alpha) by exact LP feasibility and by a dense grid."""
import csv, sys, numpy as np
from scipy.optimize import linprog
R = sys.argv[1]
LO, HI = float(sys.argv[2]), float(sys.argv[3])
SIG_HI, V = 2.4, 40000
def rows(p):
    with open(p) as f:
        return list(csv.DictReader([l for l in f if not l.startswith('#')], delimiter='\t'))
tab = {(r['lang'], r['grain']): r for r in rows(R + '/data/entropy_table.tsv')}
def ladder(lang, H, N, mpw):
    ph = tab[(lang, 'phoneme')]; L = float(ph['mean_word_len'])
    g = []
    for name in ('phoneme', 'syllable'):
        r = tab.get((lang, name))
        if r: g.append((name, float(r['H']), int(r['N']), float(r['mean_word_len']) / float(r['mean_chunks'])))
    g += [('morpheme', H, N, L / mpw), ('word', 0.0, V, L)]
    return L, [(n, h, N_, max(0.0, L / s - 1.0)) for n, h, N_, s in g]
def syl_feasible_lp(G, lo, hi):
    # variables (lam, sig); syllable cost <= every other grain's cost
    s = [x for x in G if x[0] == 'syllable'][0]
    A, b = [], []
    for o in G:
        if o[0] == 'syllable': continue
        # (Ns-No) lam + (As-Ao) sig <= Ho - Hs
        A.append([s[2] - o[2], s[3] - o[3]]); b.append(o[1] - s[1])
    # scale lam for conditioning: lam = lo + t*(hi-lo)
    A2 = [[a[0] * (hi - lo), a[1]] for a in A]; b2 = [bb - a[0] * lo for a, bb in zip(A, b)]
    res = linprog([0, 0], A_ub=A2, b_ub=b2, bounds=[(1e-9, 1), (0, SIG_HI)], method='highs')
    return res.status == 0
def syl_feasible_grid(G, lo, hi):
    lam = np.logspace(np.log10(lo), np.log10(hi), 2002)[1:][:, None]
    sig = np.linspace(0, SIG_HI, 1201)[None, :]
    C = np.stack([h + lam * N + sig * A for _, h, N, A in G])
    win = C.argmin(0)
    return [x[0] for x in G].index('syllable') in set(np.unique(win))
out = {}
for r in rows(R + '/data/morph_sensitivity.tsv'):
    H, N = float(r['H']), int(r['N'])
    if N >= V and H > 0: continue  # morpheme rung collapsed into word
    if (r['lang'], 'syllable') not in tab: continue
    L, G = ladder(r['lang'], H, N, float(r['morphs_per_word']))
    lp, gr = syl_feasible_lp(G, LO, HI), syl_feasible_grid(G, LO, HI)
    if lp != gr: print('LP/GRID DISAGREE', r['name'], r['alpha'], lp, gr)
    if not lp: out.setdefault(float(r['alpha']), []).append(r['name'])
    else: out.setdefault(float(r['alpha']), [])
GERM = {'Danish', 'Dutch', 'English', 'German', 'Norwegian', 'Swedish'}
for a in sorted(out):
    s = sorted(out[a]); print(f'alpha={a}: {", ".join(s) or "(nobody)"}' + ('   == Germanic exactly' if set(s) == GERM else ''))
print('clean family split at', sum(set(v) == GERM for v in out.values()), 'of', len(out))
