"""
Independent recomputation of Paper 3's Appendix B tables.

    python3 verification/p31_paper3_appendix_tables_recheck_2026-12-04.py [draft.md]

SHARES NO CODE with verification/p31_paper3_appendix_tables_2026-12-04.py, with
model/, pipeline/ or the ordering certificate. It reads only the measured tables
(data/entropy_table.tsv, data/lexicon_size_control.tsv, data/japanese_grains.tsv,
data/align_en.txt) and data/evidence_scorecard.txt, re-implements the cost
functions from the paper's own equations (§2.1, §6.5), and compares every value
it can recompute with the tables PRINTED in the draft's Appendix B.

What it recomputes, and how:
  B3 grid     lambda band edges from English's whole-word rung (tau/40000) and
              Japanese's kanji-word rung, at tau = 2; tau and offset grids are
              read from the draft and checked against those edges only.
  B4 pairs    critical severity in closed form, sigma* = max_g (tau - H_g -
              lambda*N_g)/(A_g - B), on a dense lattice (not an exact
              certificate) over the box and the wedge, the offset continuum, the
              acquisition fork at tau = 2, and the acquisition order across tau in
              (1.5, 4.0) by bisection. A dense lattice can only find MORE stable
              pairs than an exact certificate, never fewer.
  B1 card     the scorecard file re-parsed by fixed column positions.
  B2 fluency  a fresh 2,000-reader population (stdlib random, seed 31), grain
              choice and decode time re-implemented, Pearson by hand.
  (d)         at kappa 2e-3, lambda 2e-5 every alphabetic reader leaves the
              finest grain below its critical severity; at lambda 2e-4 none of
              the thirteen does.
Not independent: English's matched syllables per word, which needs the
syllabifier; it is read from data/p31_paper3_appendix_tables.tsv.

NEGATIVE CONTROL: the same comparison run on a copy of the draft with one
fluency value and one wedge mark changed must report exactly those two cells.
"""
import math
import os
import random
import re
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data")
N_WORD = 40000
H0 = 0.05
KAPPA = 2e-3


def tsv(path):
    rows = [l.rstrip("\n").split("\t") for l in open(path, encoding="utf-8")
            if l.strip() and not l.startswith("#")]
    return [dict(zip(rows[0], r)) for r in rows[1:]]


def english_matched():
    ok = []
    for line in open(os.path.join(DATA, "align_en.txt"), encoding="utf-8"):
        line = line.rstrip("\n")
        if not line.strip() or line.count("\t") != 1:
            continue
        g, p = line.split("\t")
        if len(g.split("|")) != len(p.split("|")):
            continue
        ok.append(g.split("|"))
    idx = random.Random(31).sample(range(len(ok)), 20000)
    letters = sum(len(c.replace(" ", "")) for i in idx for c in ok[i]) / 20000
    units = sum(len(ok[i]) for i in idx) / 20000
    gen = dict(l.rstrip("\n").split("\t", 1) for l in
               open(os.path.join(DATA, "p31_paper3_appendix_tables.tsv"), encoding="utf-8")
               if not l.startswith("#"))
    assert abs(letters - float(gen["matched.letters"])) < 5e-5, (letters, gen["matched.letters"])
    assert abs(units - float(gen["matched.phoneme_units"])) < 5e-5
    return letters, units, float(gen["matched.syllable_units"])


def languages(matched=True):
    rows = tsv(os.path.join(DATA, "entropy_table.tsv"))
    ctrl = {r["grain"]: r for r in tsv(os.path.join(DATA, "lexicon_size_control.tsv"))
            if r["lang"] == "en"}
    if matched:
        letters, ph, sy = english_matched()
    out = {}
    for r in rows:
        H, N = float(r["H"]), int(r["N"])
        wl, ch = float(r["mean_word_len"]), float(r["mean_chunks"])
        if matched and r["lang"] == "en":
            H, N = float(ctrl[r["grain"]]["H"]), int(ctrl[r["grain"]]["N"])
            wl = letters
            ch = {"phoneme": ph, "syllable": sy}.get(r["grain"], ch)
        out.setdefault(r["name"], {"grains": []})
        out[r["name"]]["grains"].append((r["grain"], H, N, wl / ch))
        if r["grain"] == "phoneme":
            out[r["name"]]["L"] = wl
    for name, d in out.items():
        d["grains"].append(("word", 0.0, N_WORD, d["L"]))
    jp = [l for l in open(os.path.join(DATA, "japanese_grains.tsv"), encoding="utf-8")]
    L = float(re.search(r"L \(mean word length, characters\) = ([\d.]+)", "".join(jp)).group(1))
    g = [r for r in tsv(os.path.join(DATA, "japanese_grains.tsv"))]
    out["Japanese"] = {"L": L, "grains": [(r["grain"], float(r["H"]), int(r["N"]),
                                           float(r["size"])) for r in g]}
    return out


def sigma_plain(lang, tau, lam, B=0.0):
    """Lower end of the failure window: smallest sigma with every C_g > tau + B*sigma."""
    L = lang["L"]
    lo = 0.0
    for name, H, N, size in lang["grains"]:
        A = max(0.0, L / size - 1.0)
        b = H + lam * N
        if A <= 1e-12:
            if b <= tau:
                return math.inf
            continue
        lo = max(lo, (tau - b) / (A - B))
    return lo


def cost_acq(lang, g, s, lam):
    L = lang["L"]
    smin = min(x[3] for x in lang["grains"])
    name, H, N, size = g
    k = math.exp(-KAPPA * s * N)
    neff = k * L / size + (1 - k) * L / smin
    return H + lam * N + s * max(0.0, neff - 1.0)


def sigma_acq(lang, tau, lam=2e-4):
    f = lambda s: min(cost_acq(lang, g, s, lam) for g in lang["grains"]) > tau
    if f(0.0):
        return 0.0
    if not f(20.0):
        return math.inf
    lo, hi = 0.0, 20.0
    for _ in range(80):
        mid = (lo + hi) / 2
        lo, hi = (lo, mid) if f(mid) else (mid, hi)
    return (lo + hi) / 2


def stable_pairs(langs, names, points, fn):
    vals = np.array([[fn(langs[n], *pt) for n in names] for pt in points])
    out = set()
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            d = vals[:, i] - vals[:, j]
            if np.all(d > 0) or np.all(d < 0):
                out.add(f"{names[i]}/{names[j]}")
    return out


def recompute_pairs(langs):
    names = sorted(n for n in langs if n != "Japanese")
    kw = [g for g in langs["Japanese"]["grains"] if g[0] == "kanji-word"][0]
    upper = lambda t: (t - kw[1]) / kw[2]
    lo_box, hi_box = 2.0 / N_WORD, upper(2.0)
    taus = np.linspace(1.5, 4.0, 201)
    box = [(t, l) for t in taus for l in np.linspace(lo_box, hi_box, 201)
           if l > t / N_WORD * (1 + 1e-12) and l <= upper(t)]
    wedge = [(t, l) for t in taus
             for l in np.linspace(t / N_WORD * (1 + 1e-9), upper(t), 201)]
    bpts = [(2.0, 2e-4, b) for b in np.linspace(0.0, 0.8, 161)]
    s_box = stable_pairs(langs, names, box, sigma_plain)
    s_wedge = stable_pairs(langs, names, wedge, sigma_plain)
    s_b = stable_pairs(langs, names, bpts, sigma_plain)
    pl = {n: sigma_plain(langs[n], 2.0, 2e-4) for n in names}
    ac = {n: sigma_acq(langs[n], 2.0) for n in names}
    fork = {p for p in (f"{a}/{b}" for i, a in enumerate(names) for b in names[i + 1:])
            if (pl[p.split("/")[0]] - pl[p.split("/")[1]]) *
               (ac[p.split("/")[0]] - ac[p.split("/")[1]]) > 0}
    q_box = s_box & s_b & fork
    q_wedge = s_wedge & s_b & fork
    flips = {}
    grid = np.linspace(1.5, 4.0, 101)
    acq = {n: [sigma_acq(langs[n], t) for t in grid] for n in names}
    for p in q_box:
        a, b = p.split("/")
        d = [x - y for x, y in zip(acq[a], acq[b])]
        for i in range(len(d) - 1):
            if d[i] * d[i + 1] < 0:
                lo, hi = grid[i], grid[i + 1]
                for _ in range(50):
                    mid = (lo + hi) / 2
                    dm = sigma_acq(langs[a], mid) - sigma_acq(langs[b], mid)
                    lo, hi = (mid, hi) if dm * d[i] > 0 else (lo, mid)
                flips[p] = (lo + hi) / 2
    return q_box, q_wedge, flips, (lo_box, hi_box)


def leaves_finest(lang, lam, tau=2.0):
    smin = min(g[3] for g in lang["grains"])
    s = 0.0
    while s < 3.0:
        s += 0.001
        ok = [(cost_acq(lang, g, s, lam), g) for g in lang["grains"]]
        ok = [x for x in ok if x[0] <= tau]
        if not ok:
            return False
        if min(ok)[1][3] != smin:
            return True
    return False


def fluency(langs, mu, acquisition, lam=2e-4, tau=2.0, n=2000):
    rng = random.Random(31)
    readers = []
    for _ in range(n):
        z1, z2 = rng.gauss(0.0, 1.0), rng.gauss(0.0, 1.0)
        zr = 0.5 * z1 + math.sqrt(0.75) * z2
        readers.append((math.exp(mu + 0.6 * z1), math.exp(mu + 0.6 * zr)))
    out = {}
    for name in ("Finnish", "Hungarian", "Dutch", "Portuguese", "French"):
        lang = langs[name]
        L = lang["L"]
        fb = min(lang["grains"], key=lambda g: g[3])
        xs, ys = [], []
        for sp, sr in readers:
            best = None
            for g in lang["grains"]:
                if acquisition:
                    c = cost_acq(lang, g, sp, lam)
                else:
                    c = g[1] + lam * g[2] + sp * max(0.0, L / g[3] - 1.0)
                if c <= tau and (best is None or c < best[0]):
                    best = (c, g)
            if best is None:
                continue
            g = best[1]
            if acquisition:
                k = math.exp(-KAPPA * sp * g[2])
                t = (k * L / g[3] * (1 + sp * g[1] + sr * H0)
                     + (1 - k) * L / fb[3] * (1 + sp * fb[1] + sr * H0))
            else:
                t = L / g[3] * (1 + sp * g[1] + sr * H0)
            xs.append(sp)
            ys.append(t)
        mx, my = sum(xs) / len(xs), sum(ys) / len(ys)
        sxy = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
        sxx = sum((x - mx) ** 2 for x in xs)
        syy = sum((y - my) ** 2 for y in ys)
        out[name] = sxy / math.sqrt(sxx * syy)
    return out


def scorecard_by_columns():
    lines = open(os.path.join(DATA, "evidence_scorecard.txt"), encoding="utf-8").read().split("\n")
    hi = next(i for i, l in enumerate(lines) if l.strip().startswith("fact ") and " tag " in l)
    head = lines[hi]
    names = ["baseline", "reachability", "reach@old-lambda", "reach@sane-pop", "baseline@sane-pop"]
    ends = [head.index(n) + len(n) for n in names]
    rows = []
    for l in lines[hi + 1:]:
        if not l.strip():
            break
        cells = []
        prev = 0
        for e in ends:
            start = max(prev, e - 20)
            cells.append(l[start:e].strip())
            prev = e
        d = dict(zip(names, cells))
        d["_prov"] = l.split()[2]
        rows.append((l.split()[0], d))
    return rows


def draft_tables(text):
    """The four Appendix B tables, as lists of cell lists, in order."""
    app = text[text.index("## Appendix B."):text.index("## Data and code availability")]
    tables, cur = [], []
    for line in app.split("\n"):
        if line.startswith("|"):
            cells = [c.strip() for c in line.strip().strip("|").split("|")]
            if not all(set(c) <= set("-:") for c in cells):
                cur.append(cells)
        elif cur:
            tables.append(cur)
            cur = []
    if cur:
        tables.append(cur)
    return tables


def compare(text, R):
    bad = []
    t1, t2, t3, t4 = draft_tables(text)
    mark = {"PASS": "yes", "fail": "no", "n/a": "n/a"}
    order = ["baseline", "reach@old-lambda", "reachability", "reach@sane-pop", "baseline@sane-pop"]
    if len(t1) - 1 != len(R["card"]):
        bad.append(("B1 rows", len(t1) - 1, len(R["card"])))
    for row, (fid, cols) in zip(t1[1:], R["card"]):
        want = [mark[cols[c]] for c in order]
        if fid == "l2-pointed-zero":
            # an internal note: the printed row states the observed penalty, the negation of
            # the registry's zero-penalty predicate in the three reachability
            # configurations; the two plain columns are not negated.
            want = [("no" if w == "yes" else "yes") if c.startswith("reach") else w
                    for c, w in zip(order, want)]
        if cols.get("_prov") == "search":
            # G01 round 5 F04 (an earlier run): the plain version has no
            # second-language reader, so its two columns are "n/a" (no prediction).
            want = ["n/a" if c.startswith("baseline") else w for c, w in zip(order, want)]
        if row[3:8] != want:
            bad.append(("B1", fid, row[3:8], want))
    for row in t2[1:]:
        name = row[0]
        got = [float(x.replace("−", "-")) for x in row[2:6]]
        want = [R["flu"][(False, -1.0)][name], R["flu"][(True, -1.0)][name],
                R["flu"][(False, -2.5)][name], R["flu"][(True, -2.5)][name]]
        for g, w in zip(got, want):
            if abs(g - w) > 0.00005 + 1e-9:
                bad.append(("B2", name, g, round(w, 4)))
    lam_row = [r for r in t3 if "lambda" in r[0]][0][1].split(", ")
    lo, hi = R["band"]
    want = [lo + (hi - lo) * i / 4 for i in range(5)]
    for g, w in zip(lam_row, want):
        if abs(float(g) - w) > 0.0005 * w:
            bad.append(("B3 lambda", g, w))
    printed = {}
    for row in t4[1:]:
        x = row[0]
        for cell in row[1].split(", "):
            m = re.match(r"(\w+)(\\\*)?(?: \[([\d.]+)\])?$", cell.strip())
            printed[f"{x}/{m.group(1)}"] = (bool(m.group(2)), m.group(3))
    if set(printed) != R["q_box"]:
        bad.append(("B4 box set", sorted(set(printed) ^ R["q_box"])))
    for p, (star, ft) in printed.items():
        if star != (p not in R["q_wedge"]):
            bad.append(("B4 wedge mark", p))
        rf = R["flips"].get(p)
        if (ft is None) != (rf is None) or (ft and abs(float(ft) - rf) > 0.0005 + 1e-9):
            bad.append(("B4 threshold", p, ft, rf))
    return bad


def main():
    draft = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "p31_paper3_model_DRAFT.md")
    langs = languages(matched=True)
    q_box, q_wedge, flips, band = recompute_pairs(langs)
    print(f"dense lattice: box quotable {len(q_box)}, wedge {len(q_wedge)}, "
          f"both versions {len(q_box - set(flips))} / {len(q_wedge - set(flips))}; "
          f"band {band[0]:.4e} .. {band[1]:.4e}")
    um = languages(matched=False)
    flu = {}
    for acq in (False, True):
        for mu in (-1.0, -2.5):
            flu[(acq, mu)] = fluency(um, mu, acq)
    alpha = [n for n in um if n != "Japanese"]
    moved_low = [n for n in alpha if leaves_finest(um[n], 2e-5)]
    moved_adopted = [n for n in um if leaves_finest(um[n], 2e-4)]
    print(f"(d) lambda 2e-5: {len(moved_low)} of {len(alpha)} alphabetic leave the finest grain; "
          f"lambda 2e-4: {len(moved_adopted)} of {len(um)} do")
    R = {"card": scorecard_by_columns(), "flu": flu, "q_box": q_box,
         "q_wedge": q_wedge, "flips": flips, "band": band}
    text = open(draft, encoding="utf-8").read()
    bad = compare(text, R)
    print(f"draft vs recomputation: {'AGREE' if not bad else 'DISAGREE'} {bad}")
    planted = text.replace("| Finnish | 0.029 | -0.5032 | +0.4125", "| Finnish | 0.029 | -0.5032 | +0.4152", 1)
    planted = planted.replace("Italian\\*,", "Italian,", 1)
    caught = compare(planted, R)
    fires = (planted != text and len(caught) == 2
             and {c[0] for c in caught} == {"B2", "B4 wedge mark"})
    print(f"NEGATIVE control (two planted changes): {'FIRES' if fires else 'DOES NOT FIRE'} {caught}")
    ok = not bad and fires and len(moved_low) == len(alpha) and not moved_adopted
    print("RESULT:", "PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
