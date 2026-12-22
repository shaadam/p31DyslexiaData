"""Supporting numbers of Paper 3 that no other script prints, on the matched English rows of Section 3.

    python3 verification/p31_paper3_supporting_numbers_2026-12-22.py        (about a minute, no network)

Prints, each with a control that must fail:
  A  Table 3 (Section 6.5): the largest fall in raw decode time per letter that the acquisition version
     can produce for a German reader whose two severities are equal, on a severity grid of step 1e-4.
     Control: the plain version on the same grid gives a different value and is not monotone.
  B  Section 8.1: the critical severity of every alphabetic orthography on the four-grain ladder and on
     the byte-pair set of grains. Control: with the byte-pair rows removed no value moves.
  C  Section 6.5: the sweep of the acquisition rate kappa over the eight values of data/kappa_sweep.txt,
     on the matched rows: Japanese failure, the never-selected syllable grains, and the reversed orderings.
     Control: at kappa = 0 the acquisition cost is the plain cost, so no ordering reverses.
  D  Section 6.5: the storage cost above which the acquisition version's reader never leaves the smallest
     grain at the adopted kappa, from Appendix A.7's exact test. Control: a grid of severities finds a
     change of grain just below that storage cost and none just above it.

The matched rows are built as pipeline/run_matched_english.py builds them, in a throwaway copy of model/,
pipeline/ and data/; nothing in this folder is written.
"""
import contextlib
import io
import os
import sys

sys.dont_write_bytecode = True
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

WORK = r'''
import math, os, sys
sys.dont_write_bytecode = True
sys.path.insert(0, os.getcwd())
from model import languages
from model.cost import (best_affordable_grain, best_affordable_grain_reach, cost_reach, decode_time,
                        decode_time_reach, sigma_critical)
from pipeline import run_kappa as rk
Lad = {l.name: l for l in languages.all_languages()}
Fro = {l.name: l for l in languages.all_languages(include_frontier=True)}
A = [n for n in Lad if n != "Japanese"]
ok = True
en = {g.name: g for g in Lad["English"].grains}["phoneme"]
print("English phoneme grain used here: H", en.H, "N", en.N)

print("\nA. Raw decode time per letter, German, equal severities, tau = 2, lambda = 2e-4, kappa = 2e-3")
de = Lad["German"]
def acq(s):
    g, _ = best_affordable_grain_reach(de, s, 2.0, 2e-4, kappa=2e-3)
    return None if g is None else decode_time_reach(de, g, s, kappa=2e-3, sigma_r=s) / de.L
def plain(s):
    g, _ = best_affordable_grain(de, s, 2.0, 2e-4)
    return None if g is None else decode_time(g, s, de.L, sigma_r=s) / de.L
res = {}
for lab, f in (("acquisition", acq), ("plain", plain)):
    v = []
    while f(len(v) * 1e-4) is not None:
        v.append(f(len(v) * 1e-4))
    lo, worst = v[0], 0.0
    for x in v:
        lo = min(lo, x)
        worst = max(worst, 1 - lo / x)
    mono = all(b >= a - 1e-12 for a, b in zip(v, v[1:]))
    res[lab] = (round(100 * worst, 2), mono)
    print(f"  {lab:12s} severities at which the reader can read: {len(v)}; never falls with severity: {mono}; "
          f"largest fall {100 * worst:.2f}%")
c = res["plain"] != res["acquisition"] and not res["plain"][1]
ok &= c
print("  control (plain version differs):", "FIRES" if c else "DOES NOT FIRE")

print("\nB. Critical severity, tau = 2, lambda = 2e-4: four-grain ladder -> byte-pair set")
moved = 0
for n in A:
    a, b = sigma_critical(Lad[n], 2.0), sigma_critical(Fro[n], 2.0)
    moved += abs(a - b) > 2e-4
    print(f"  {n:<11}{a:.3f} -> {b:.3f}")
print(f"  moved: {moved} of {len(A)}")
again = {l.name: l for l in languages.all_languages(include_frontier=False)}
c = moved > 0 and all(sigma_critical(again[n], 2.0) == sigma_critical(Lad[n], 2.0) for n in A)
ok &= c
print("  control (byte-pair rows removed, no value moves):", "FIRES" if c else "DOES NOT FIRE")

print("\nC. Sweep of the acquisition rate kappa")
print("     kappa  Japanese fails  syllable grains never selected  orderings reversed")
jp = Lad["Japanese"]
for k in (2e-4, 5e-4, 1e-3, 2e-3, 5e-3, 2e-2, 5e-2, 2e-1):
    n, rev = rk.ordering_reversals(k)
    s = rk._sigma_star_reach(jp, k)
    print(f"  {k:8.4f}  {'yes, at %.3f' % s if s is not None else 'no':<14}  {len(rk.lose_set(k)):>30}  {len(rev):>8} of {n}")
n, rev = rk.ordering_reversals(0.0)
c = len(rev) == 0
ok &= c
print(f"  control (kappa = 0): {len(rev)} of {n} reversed:", "FIRES" if c else "DOES NOT FIRE")

print("\nD. Storage cost above which the smallest grain has the lowest cost at every severity (Appendix A.7's exact test)")
def edge(kappa):
    best = None
    for l in Lad.values():
        g0 = min(l.grains, key=lambda g: g.size)
        for g in l.grains:
            if g is g0 or g.size == g0.size:
                continue
            d = l.L / g0.size - l.L / g.size
            lam = (d / (math.e * kappa * g.N) - (g.H - g0.H)) / (g.N - g0.N)
            if best is None or lam > best[0]:
                best = (lam, l.name, g.name)
    return best
def moves(lam, kappa):
    out = []
    for l in Lad.values():
        g0 = min(l.grains, key=lambda g: g.size).name
        if any(min(l.grains, key=lambda g: cost_reach(l, g, 0.001 * i, lam=lam, kappa=kappa)).name != g0
               for i in range(1, 3001)):
            out.append(l.name)
    return out
lam, ln, gn = edge(2e-3)
print(f"  kappa = 2e-3: {lam:.3e}, set by {ln}'s {gn} grain")
lo, hi = moves(0.98 * lam, 2e-3), moves(1.02 * lam, 2e-3)
print(f"  grid check, severities 0.001 to 3: 2% below the edge the grain changes in {lo}; 2% above in {hi}")
c = bool(lo) and not hi
ok &= c
print("  control (a change just below the edge, none just above):", "FIRES" if c else "DOES NOT FIRE")
print("\nALL CONTROLS FIRE" if ok else "\nA CONTROL FAILED")
sys.exit(0 if ok else 1)
'''


def main():
    import pipeline.run_matched_english as m
    os.makedirs(m.OUTDIR, exist_ok=True)
    with contextlib.redirect_stdout(io.StringIO()):
        lengths, bpe = m.matched_bpe_and_lengths()
    d = m.scratch("supporting")
    m.set_english(d, m.control_en(), lengths)
    path = os.path.join(d, "data", "bpe_frontier.tsv")
    with open(path, encoding="utf-8") as fh:
        keep = [l for l in fh if not l.startswith("en\t")]
    with open(path, "w", encoding="utf-8") as fh:
        fh.writelines(keep + bpe)
    print(m.run(d, ["-c", WORK]), end="")


if __name__ == "__main__":
    main()
