"""
Section 5's classification (used / box-excluded / shadowed / dominated) with the
onset-rime rung added, beside the published ladder. Row an internal note.

    python3 pipeline/run_rime.py          first (writes data/rime_grain.tsv)
    python3 pipeline/run_rime_duality.py  writes data/rime_duality.txt

Reuses pipeline/run_duality.classify unchanged: the only difference between the
two runs is one extra Grain per language, built from data/rime_grain.tsv the way
model/languages._grain_from_row builds every other computed rung. Nothing is
written to entropy_table.tsv, so every tracked artefact keeps the ladder.

Also reports, per language, where in the model box the rime rung is the argmin
(share of a 61 x 41 grid, the grid the dominated_rung figure uses), and the
same for the English rime rung at a 20,000-word subsample (the other languages'
lexicon size), since N grows with lexicon size and English's list is 5.7x larger.
"""
import csv
import math
import os
import random
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)

from model.cost import Grain  # noqa: E402
from model.languages import all_languages  # noqa: E402
from pipeline import run_duality as rd  # noqa: E402

DATA = os.path.join(ROOT, "data")
PIN = {"English": "en", "German": "de", "Dutch": "nl"}


def load_rime():
    out = {}
    with open(os.path.join(DATA, "rime_grain.tsv")) as fh:
        rows = [l for l in fh if not l.startswith("#")]
    for r in csv.DictReader(rows, delimiter="\t"):
        out[r["name"]] = r
    return out


def rime_grain(r, H=None, N=None):
    size = float(r["mean_word_len"]) / float(r["mean_chunks"])
    return Grain("rime", float(r["H"]) if H is None else H,
                 int(r["N"]) if N is None else N, size=size)


def with_rime(langs, rime):
    for lg in langs:
        if lg.name in rime:
            lg.grains = sorted(list(lg.grains) + [rime_grain(rime[lg.name])],
                               key=lambda g: g.size)
            lg._by = {}
    return langs


def argmin_share(lg, name, n_lam=61, n_sig=41):
    lo, hi = rd.BOX_LAM
    gr = rd.grains_of(lg)
    hit = 0
    for i in range(n_lam):
        lam = math.exp(math.log(lo) + (math.log(hi) - math.log(lo)) * i / (n_lam - 1))
        for j in range(n_sig):
            sig = rd.BOX_SIG[0] + (rd.BOX_SIG[1] - rd.BOX_SIG[0]) * j / (n_sig - 1)
            costs = [(h + lam * N + sig * A, k) for k, (_n, h, N, A) in enumerate(gr)]
            best = min(costs)[1]
            hit += gr[best][0] == name
    return hit / (n_lam * n_sig)


def verdicts(res):
    return {l: {g: v["verdict"] for g, v in rec.items()} for l, rec in res.items()}


def main():
    rime = load_rime()
    base = verdicts({lg.name: rd.classify(lg)
                     for lg in all_languages(include_japanese=False)})
    langs = with_rime(all_languages(include_japanese=False), rime)
    full = {lg.name: rd.classify(lg) for lg in langs}
    new = verdicts(full)
    byname = {lg.name: lg for lg in langs}

    lines = [__doc__.strip(), "", "H, N, A per rung (A = L / size - 1)", "-" * 36]
    for name in sorted(byname):
        lg = byname[name]
        lines.append(f"  {name}")
        for (g, h, N, A) in rd.grains_of(lg):
            lines.append(f"    {g:<9} H {h:7.4f}  N {N:>6}  A {A:6.3f}")

    lines += ["", "VERDICTS, ladder -> ladder + rime", "-" * 34]
    changed = []
    for name in sorted(new):
        for g in new[name]:
            b = base[name].get(g, "(new rung)")
            mark = "" if b == new[name][g] else "   <-- CHANGED"
            if mark or g == "rime":
                if mark and g != "rime":
                    changed.append(f"{name}/{g}: {b} -> {new[name][g]}")
            dom = full[name][g]["dominators"]
            lines.append(f"  {name:<11} {g:<9} {b:<12} -> {new[name][g]:<12}"
                         f"{' dominated by ' + ','.join(dom) if dom else ''}{mark}")
    never_base = sorted(f"{l}/{g}" for l in base for g, v in base[l].items() if v != "used")
    never_new = sorted(f"{l}/{g}" for l in new for g, v in new[l].items() if v != "used")
    lines += ["", f"never selected, ladder ({len(never_base)}): {', '.join(never_base)}",
              f"never selected, ladder + rime ({len(never_new)}): {', '.join(never_new)}",
              f"existing-rung verdicts that moved: {', '.join(changed) or 'none'}"]

    lines += ["", "share of the model box (61 x 41 grid) where the rime rung is argmin",
              "-" * 66]
    for name in sorted(byname):
        lines.append(f"  {name:<11} {argmin_share(byname[name], 'rime'):.3f}   "
                     f"syllable {argmin_share(byname[name], 'syllable'):.3f}")

    # English at the other languages' lexicon size. Seeded random subsample of
    # the alignment file; H and N re-measured on it, size unchanged in method.
    from pipeline.run_rime import measure
    lines += ["", "English rime rung at a 20,000-word subsample (5 seeds)", "-" * 54]
    path = os.path.join(DATA, "align_en.txt")
    n_words = sum(1 for l in open(path, encoding="utf-8") if l.strip())
    en = byname["English"]
    for seed in range(5):
        keep = set(random.Random(seed).sample(range(n_words), 20000))
        m = measure(path, True, "rime", keep=keep)
        g = Grain("rime", m["H"], m["N"], size=m["mean_word_len"] / m["mean_chunks"])
        lg2 = with_rime(all_languages(include_japanese=False), {})
        lg2 = next(x for x in lg2 if x.name == "English")
        lg2.grains = sorted(list(lg2.grains) + [g], key=lambda x: x.size)
        lg2._by = {}
        v = {k: r["verdict"] for k, r in rd.classify(lg2).items()}
        lines.append(f"  seed {seed}: H {m['H']:.4f} N {m['N']:>5}  verdicts {v}")

    # dense frontier too, for completeness
    langs_f = with_rime(all_languages(include_japanese=False, include_frontier=True), rime)
    nf = verdicts({lg.name: rd.classify(lg) for lg in langs_f})
    bf = verdicts({lg.name: rd.classify(lg)
                   for lg in all_languages(include_japanese=False, include_frontier=True)})
    lines += ["", "DENSE FRONTIER: verdicts that differ with the rime rung added", "-" * 61]
    for name in sorted(nf):
        for g, v in nf[name].items():
            if bf[name].get(g, "(new)") != v:
                lines.append(f"  {name:<11} {g:<10} {bf[name].get(g, '(new rung)')} -> {v}")

    out = os.path.join(DATA, "rime_duality.txt")
    with open(out, "w") as fh:
        fh.write("\n".join(lines) + "\n")
    print("\n".join(lines[lines.index("H, N, A per rung (A = L / size - 1)"):]))


if __name__ == "__main__":
    main()
