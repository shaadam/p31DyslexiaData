"""Checks behind four disclosures of Paper 3 (sections 2.1, 3, 6.4 and 6.5), each with a control.

    python3 verification/p31_paper3_premise_checks_2026-12-22.py            parts 1 to 4, no download
    python3 verification/p31_paper3_premise_checks_2026-12-22.py kana       part 5, needs data/raw/JmdictFurigana.txt
    python3 verification/p31_paper3_premise_checks_2026-12-22.py latency    part 6, needs data/raw/data_study1_long.sav

  1  Section 3: Japanese's grain switch and its failure on the mora grain with 3.68 and with 5.52 units per word.
     Control: 3.68 must give the printed 0.44 and 0.698.
  2  Section 6.5: which severity predicts accuracy better among simulated Finnish readers, with failing readers scored at zero
     and among the readers who can read (acquisition version, adopted settings). Control: shuffled severities give about zero.
  3  Section 6.5: the acquisition rate below which a worse reader can again read faster.
  4  Section 6.4: the largest fall in the length slope while the plain German reader keeps the phoneme grain.
     Control: across the switch the slope rises.
  5  Section 3: written characters, kana units and kanji per dictionary spelling. Control: the characters must be 3.678.
  6  Section 6.4: the raw length slope on correct responses alone. Control: every response must give the printed 203 and 64.
"""
import csv
import os
import random
import sys

sys.dont_write_bytecode = True
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
D = os.path.join(ROOT, "data")
bad = []


def check(name, ok):
    print("   ", "ok  " if ok else "FAIL", name)
    if not ok:
        bad.append(name)


def core():
    from model import evidence as E, languages, population as P
    lad = {l.name: l for l in languages.all_languages()}
    rows = [r for r in csv.reader((l for l in open(os.path.join(D, "japanese_grains.tsv")) if l[0] != "#"), delimiter="\t")]
    B = {r[0]: float(r[1]) + 2e-4 * float(r[2]) for r in rows[1:]}
    print("1. Japanese with two counts of units per word (cost at zero severity: mora %.3f, kanji word %.3f)" % (B["mora"], B["kanji-word"]))
    for lab, n in (("written characters", 3.6778), ("kana units", 5.516)):
        sw, fail = (B["kanji-word"] - B["mora"]) / (n - 1), (2 - B["mora"]) / (n - 1)
        print("    %-19s n %.3f  leaves the mora at %.3f, fails on the mora at %.3f" % (lab, n, sw, fail))
        if n < 4:
            check("control: 0.44 and 0.698", round(sw, 2) == 0.44 and round(fail, 3) == 0.698)
        else:
            check("0.26 and 0.41", round(sw, 2) == 0.26 and round(fail, 2) == 0.41)
    print("2. Finnish, acquisition version: correlation of accuracy with each severity")
    R = P.reader_outcomes(lad["Finnish"], P.sample_readers(4000), reach=True, kappa=2e-3)
    ok = [r for r in R if r[2] > 0]
    c = lambda S, i: P._pearson([r[i] for r in S], [r[2] for r in S])
    print("    all %d readers: phonological %.2f, naming %.2f" % (len(R), c(R, 0), c(R, 1)))
    print("    the %d who can read: phonological %.2f, naming %.2f" % (len(ok), c(ok, 0), c(ok, 1)))
    check("the order reverses", abs(c(R, 0)) > abs(c(R, 1)) and abs(c(ok, 0)) < abs(c(ok, 1)))
    s = [r[0] for r in ok]
    random.Random(1).shuffle(s)
    check("control: shuffled severity %.2f" % P._pearson(s, [r[2] for r in ok]), abs(P._pearson(s, [r[2] for r in ok])) < 0.08)
    print("3. Is decode time monotone in severity in every orthography?")
    out = {}
    for k in (2e-4, 1e-3, 2e-3, 0.2):
        out[k] = E.f_time_monotone(dict(E.CONFIGS["baseline"], reach=True, kappa=k))
        print("    kappa %.3g: %s" % (k, "yes" if out[k] else "no"))
    check("no at 1e-3 and below, yes at the adopted 2e-3", not out[2e-4] and not out[1e-3] and out[2e-3])
    print("4. German's length slope on the phoneme grain")
    g, m = lad["German"].grains[0], [x for x in lad["German"].grains if x.name == "morpheme"][0]
    slope = lambda q, s_: (1 + s_ * (q.H + 0.05)) / q.size
    f = 1 - slope(g, 0) / slope(g, 0.2077)
    print("    from severity 0.2077 to zero the slope falls by %.1f%%" % (100 * f))
    check("at most 12%", round(100 * f) == 12)
    check("control: from the morpheme grain at 0.35 the slope rises", slope(g, 0.1) > slope(m, 0.35))


def kana():
    import re
    K = re.compile("[\u3400-\u4dbf\u4e00-\u9fff]")
    small = set("ゃゅょぁぃぅぇぉゎャュョァィゥェォヮ")
    seen = {}
    for l in open(os.path.join(D, "raw", "JmdictFurigana.txt"), encoding="utf-8-sig"):
        p = l.rstrip("\n").split("|")
        if len(p) > 2 and K.search(p[0]):
            seen.setdefault(p[0], p[1])
    n = len(seen)
    ch = sum(map(len, seen)) / n
    mo = sum(sum(c not in small for c in r) for r in seen.values()) / n
    ka = sum(len(K.findall(w)) for w in seen) / n
    print("5. %d spellings: %.3f written characters, %.3f kana units, %.3f kanji" % (n, ch, mo, ka))
    check("control: 219,703 spellings and 3.678 characters", n == 219703 and round(ch, 3) == 3.678)
    check("about 5.5 and 2.6", round(mo, 1) == 5.5 and round(ka, 1) == 2.6)


def latency():
    V = os.path.join(ROOT, "verification", "p31_paper3_raw_latency_2026-12-18")
    sys.path[:0] = [os.path.join(V, "shim"), V]
    import numpy as np
    from pipeline.run_development import load
    df, _tot = load()
    df["ms"] = np.exp(df.log_time.astype(float))

    def slope(s):
        X = np.c_[np.ones(len(s)), s.len, s.logfreq, s.surp].astype(float)
        return np.linalg.lstsq(X, s.ms.astype(float).values, rcond=None)[0][1]
    a = [round(slope(df[df.grade == g])) for g in (2.0, 4.0)]
    ok = df[df.accuracy == 1]
    b = [round(slope(ok[ok.grade == g])) for g in (2.0, 4.0)]
    print("6. ms per letter, Grade 2 and Grade 4: every response %s, correct responses %s (%d of %d rows)" % (a, b, len(ok), len(df)))
    check("control: 203 and 64", a == [203, 64])
    check("216 and 67", b == [216, 67])


{"": core, "kana": kana, "latency": latency}[sys.argv[1] if len(sys.argv) > 1 else ""]()
print("ALL PASS" if not bad else "FAILED: " + "; ".join(bad))
sys.exit(1 if bad else 0)
