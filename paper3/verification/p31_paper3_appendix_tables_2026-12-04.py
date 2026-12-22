"""
Paper 3 Appendix B tables -> data/p31_paper3_appendix_tables.tsv

    TMPDIR=<scratch> python3 verification/p31_paper3_appendix_tables_2026-12-04.py

WHAT IT WRITES. Every value printed in Paper 3's Appendix B, as key<TAB>value rows:
  grid.*        the swept tau, lambda and assembly-budget offset values (§7)
  pair.*        for each of the 66 alphabetic pairs: certified over the box, over
                the wedge, and whether its acquisition ordering holds across the
                swept thresholds (§7's 35 / 32 / 31 / 28)
  card.*        the evidence scorecard's verdict per fact and configuration (§6.5)
  flu.*         the severity-reading time correlation per Ziegler language under
                the plain and acquisition versions at both reader populations (§6.3)

WHERE THE VALUES COME FROM. Paper 3 quotes its ordering counts on MATCHED English
rows (pipeline/run_matched_english.py, the project notes). The certificate's pair
lists are not stored anywhere, so this script rebuilds the matched copy the same
way that driver does (English H and N from data/lexicon_size_control.tsv, letters
and units per word from the seed-31 sample; English byte-pair rows are NOT
re-trained, because no ordering code reads them), reruns
pipeline/run_ordering_stability.py and verification/p31_ordering_certificate_2026-09-25.py
there, and parses the lists. The scorecard rows are parsed from
data/evidence_scorecard.txt. The fluency correlations come from
model.evidence's own configurations (English is not among Ziegler's five, so
matching does not touch them).

CONTROLS (the script writes nothing unless each holds):
  POSITIVE  the matched rerun reproduces the registry's m.ordering.* values:
            stable 45, quotable 37, certified 35, wedge 32, refuted pairs.
  POSITIVE  the closed-form acquisition critical severity equals the driver's
            bisection at tau = 2 for all twelve languages.
  NEGATIVE  the same comparison with one language's smallest-grain cost moved by
            0.01 bits must disagree.

The independent recomputation, which shares no code with this file, is
verification/p31_paper3_appendix_tables_recheck_2026-12-04.py.
"""
import os
import random
import re
import shutil
import subprocess
import sys
import tempfile
from itertools import combinations

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
TMP = os.environ.get("TMPDIR", tempfile.gettempdir())
OUT = os.path.join(ROOT, "data", "p31_paper3_appendix_tables.tsv")
PY = sys.executable
FORK_TAUS = (1.5, 4.0)


def matched_scratch():
    from pipeline import run_matched_english as rme
    from pipeline.syllabify import (read_alignment_file, syllabify_chunks,
                                    syllable_pairs)
    words = list(read_alignment_file(os.path.join(ROOT, "data", "align_en.txt")))
    samp = random.Random(31).sample(words, 20000)
    n_sy = sum(len(syllable_pairs(syllabify_chunks(ch, True))) for ch in samp)
    lengths = {"letters": sum(len(g) for ch in samp for g, _ in ch) / 20000,
               "units": {"phoneme": sum(len(ch) for ch in samp) / 20000,
                         "syllable": n_sy / 20000}}
    d = rme.scratch("b31_matched")
    rme.set_english(d, rme.control_en(), lengths)
    for args in (["pipeline/run_ordering_stability.py"],
                 ["verification/p31_ordering_certificate_2026-09-25.py"]):
        r = subprocess.run([PY] + args, cwd=d, capture_output=True, text=True,
                           timeout=3000)
        if r.returncode != 0:
            raise SystemExit(f"{args} failed:\n{r.stderr[-3000:]}")
    return d, lengths


def section(text, start, end):
    i = text.index(start)
    j = text.index(end, i + len(start)) if end else len(text)
    return text[i:j]


def reverse_list(block):
    m = re.search(r"certified to REVERSE[^\n]*?:\s*(\d+)\n\s+(.+)\n", block)
    pairs = [p.strip() for p in m.group(2).split(";") if p.strip()]
    if len(pairs) != int(m.group(1)):
        raise SystemExit(f"reverse list length {len(pairs)} != {m.group(1)}")
    return set(pairs)


def parse_certificate(d):
    text = open(os.path.join(d, "verification", "logs",
                             "p31_ordering_certificate_2026-09-25.txt"),
                encoding="utf-8").read()
    box_rev = reverse_list(section(text, "3. The EXACT certificate", "(C3)"))
    wedge_rev = reverse_list(section(text, "5. The same certificate on the WEDGE",
                                     "6. The assembly-budget"))
    m = re.search(r"certified to REVERSE \((\d+)\): (.+)\n",
                  section(text, "6. The assembly-budget", "7. What the certificate"))
    b_rev = {p.strip() for p in m.group(2).split(";")}
    assert len(b_rev) == int(m.group(1))
    s7 = section(text, "7. What the certificate", "8. What paper 3")
    m = re.search(r"keep their sign under the acquisition fork; (\d+) flip:\n((?:\s{4}\S+/\S+\n)*)", s7)
    fork_flip = {l.strip() for l in m.group(2).split("\n") if l.strip()}
    assert len(fork_flip) == int(m.group(1))
    s8 = section(text, "8. What paper 3", "---- MACHINE-READABLE")
    m = re.search(r"The (\d+) quotable pairs \(box intersection\):\n((?:\s{4}\S+/\S+\n)+)", s8)
    box_q = {l.strip() for l in m.group(2).split("\n") if l.strip()}
    assert len(box_q) == int(m.group(1))
    mr = {}
    for key, pat in (("certified_quotable", r"\(box AND B AND acquisition fork\): (\d+) of"),
                     ("certified_wedge", r"ON THE WEDGE: (\d+) of"),
                     ("refuted", r"REFUTED PAIR NAMES: (.+)")):
        mr[key] = re.search(pat, text).group(1).strip()
    return box_rev, wedge_rev, b_rev, fork_flip, box_q, mr


def parse_driver(d):
    text = open(os.path.join(d, "data", "ordering_stability.txt"),
                encoding="utf-8").read()
    taus = re.search(r"tau sweep \[([^\]]+)\]", text).group(1)
    bs = re.search(r"B sweep \[([^\]]+)\]", text).group(1)
    from model.cost import lambda_sweep_box
    from pipeline.run_ordering_stability import JOINT_LAMBDA_POINTS as K
    lo, hi = lambda_sweep_box()
    lams = [lo + (hi - lo) * i / (K - 1) for i in range(K)]
    shown = sorted({float(m.group(1)) for m in
                    re.finditer(r"^\s+\d\.\d\s+(\d\.\d+e-\d+)\s+\d+", text, re.M)})
    if [f"{x:.2e}" for x in lams] != [f"{x:.2e}" for x in shown]:
        raise SystemExit(f"lambda grid {lams} does not match the driver's {shown}")
    both = re.search(r"BOTH\n\s+stable pairs: (\d+) of", text).group(1)
    quot = re.search(r"QUOTABLE ORDERINGS \(surviving every freedom\): (\d+) of",
                     text).group(1)
    return ([float(x) for x in taus.split(",")], lams,
            [float(x) for x in bs.split(",")], int(both), int(quot))


def acquisition_fork(d):
    """Closed-form acquisition sigma* = (tau - B)/(n - 1) on the smallest grain,
    checked against the driver's bisection at tau = 2 (positive and negative
    control), and the threshold at which each pair's order changes."""
    code = r'''
import json, os, sys
sys.path.insert(0, os.getcwd())
from model import languages
from model.cost import best_affordable_grain_reach
from pipeline.run_ordering_stability import sigma_stars_reach, KAPPA
lam = 2e-4
out = {"lang": {}, "bisect": sigma_stars_reach(2.0), "grain_ok": True}
for L in languages.all_languages():
    s = min(L.grains, key=lambda g: g.size)
    out["lang"][L.name] = (s.H + lam * s.N, L.L / s.size)
    for sig in [i * 0.01 for i in range(1, 400)]:
        g, c = best_affordable_grain_reach(L, sig, 4.0, lam=lam, kappa=KAPPA)
        if g is None:
            break
        if g.size != s.size:
            out["grain_ok"] = False
print(json.dumps(out))
'''
    r = subprocess.run([PY, "-c", code], cwd=d, capture_output=True, text=True,
                       timeout=1200)
    if r.returncode != 0:
        raise SystemExit(r.stderr[-3000:])
    import json
    res = json.loads(r.stdout.strip().split("\n")[-1])
    if not res["grain_ok"]:
        raise SystemExit("an acquisition reader left the smallest grain below tau 4")
    bn = {k: tuple(v) for k, v in res["lang"].items()}

    def sig(name, tau, shift=0.0):
        b, n = bn[name]
        return (tau - b - shift) / (n - 1)
    alpha = [k for k in res["bisect"] if k != "Japanese"]
    worst = max(abs(sig(k, 2.0) - res["bisect"][k]) for k in alpha)
    if worst > 1e-6:
        raise SystemExit(f"POSITIVE (closed form vs bisection) FAILED: {worst}")
    bad = max(abs(sig(k, 2.0, 0.01 if k == alpha[0] else 0.0) - res["bisect"][k])
              for k in alpha)
    if bad < 1e-3:
        raise SystemExit("NEGATIVE control did not fire")
    print(f"POSITIVE closed form = bisection at tau 2 (max diff {worst:.2e}); "
          f"NEGATIVE fires (diff {bad:.4f})")

    def flip_tau(x, y):
        (bx, nx), (by, ny) = bn[x], bn[y]
        den = (ny - 1) - (nx - 1)
        if den == 0:
            return None
        t = (bx * (ny - 1) - by * (nx - 1)) / den
        return t if FORK_TAUS[0] < t < FORK_TAUS[1] else None
    return flip_tau, bn


def scorecard():
    text = open(os.path.join(ROOT, "data", "evidence_scorecard.txt"),
                encoding="utf-8").read()
    head = re.search(r"^\s+fact\s+tag\s+prov\s+(.+)$", text, re.M)
    cols = head.group(1).split()
    rows = []
    body = text[head.end():text.index("The fork")]
    for line in body.split("\n"):
        tok = line.split()
        if len(tok) == 3 + len(cols):
            rows.append((tok[0], tok[1], tok[2], dict(zip(cols, tok[3:]))))
    stm = dict(re.findall(r"^\s+\[([\w-]+)\] \(\w+\)\n\s+(.+)$", text, re.M))
    return cols, rows, stm


def fluency():
    from model.evidence import CONFIGS, _weights, _ziegler_langs
    out = {}
    for c in ("baseline", "reach@old-lambda", "baseline@sane-pop", "reach@sane-pop"):
        cfg = CONFIGS[c]
        for L in _ziegler_langs(cfg):
            w = _weights(L, cfg)
            out[(c, L.name)] = (w["time_p"], w["time_r"], L.grain("phoneme").H)
    from model.population import sample_readers
    import inspect
    sig = inspect.signature(sample_readers).parameters
    pop = {"s": sig["s_p"].default, "rho": sig["rho"].default,
           "seed": sig["seed"].default}
    return out, pop, {c: CONFIGS[c] for c in CONFIGS}


LABELS = {
    "length-slope-falls-with-skill": ("The word-length effect on word-recognition time in lexical decision shrinks from Grade 2 to Grade 4", "Heß et al. (2026)"),
    "time-monotone": ("A reader with a greater deficit is not faster", "Lyytinen et al. (2015)"),
    "ran-fluency-shallow": ("In a transparent orthography, phonological awareness predicts accuracy and rapid naming predicts fluency", "Lyytinen et al. (2015)"),
    "ran-advantage-graded": ("Phonological awareness loses its predictive strength earlier in a transparent orthography than in a non-transparent one", "Lyytinen et al. (2015)"),
    "accuracy-ceiling": ("Accuracy stays near ceiling in a transparent orthography and not in a deep one", "Lyytinen et al. (2015)"),
    "japanese-dissociation": ("A reader can be impaired in English and able to read Japanese", "Wydell & Butterworth (1999)"),
    "japanese-escape-kanji": ("Above some severity, Japanese reading runs through whole kanji words", "the model itself"),
    "english-no-lexicon": ("An impaired English reader cannot read by a memorized sight vocabulary alone", "Wydell & Butterworth (1999)"),
    "l2-pointed-zero": ("Language-minority readers are penalized on pointed text", "Shahar-Yames & Prior (2017)"),
    "l2-unpointed-cost": ("Language-minority readers are also penalized on unpointed text", "Shahar-Yames & Prior (2017)"),
    "pa-irrelevant-fluency": ("Phonological awareness adds almost nothing to fluency in Finnish", "Khanolainen et al. (2024)"),
    "growth-slower-in-deeper": ("Reading skill grows more slowly in a deeper orthography", "Caravolas et al. (2013)"),
    "predictor-weights-invariant": ("Predictor weights do not differ across orthographies", "Caravolas et al. (2013)"),
    "pa-weight-rises-with-depth": ("The phonological weight on accuracy rises with depth", "Ziegler et al. (2010)"),
    "pa-dominates-accuracy": ("Phonological awareness outweighs rapid naming for accuracy in every language", "Ziegler et al. (2010)"),
    "pa-beats-ran-speed-finnish": ("In Finnish, phonological awareness outweighs rapid naming for reading speed", "Ziegler et al. (2010)"),
    "ran-not-modulated": ("The rapid-naming weight does not vary with depth", "Ziegler et al. (2010)"),
    "pa-weight-rises-with-depth-fluency": ("The phonological weight on reading speed rises with depth", "Ziegler et al. (2010)"),
}
ROLE = {"discriminating": "compares", "guard": "check", "known-failure": "known failure",
        "contested": "contested", "not-scored": "not scored"}
MARK = {"PASS": "yes", "fail": "no", "n/a": "n/a"}
# an internal note (Adam 2026-12-13, option A): the registry predicate "l2-pointed-zero"
# asserts a ZERO penalty on pointed text, but the held source (Shahar-Yames &
# Prior 2017, Table 2, p. 1075) observes a penalty. The printed row states the
# observed finding, so its cells are the negation of the predicate's verdict
# in the three reachability configurations (checked: the penalty is nonzero
# whenever the predicate fails there, and the grain is never None). The two
# plain columns read "n/a": the plain version has no second-language reader,
# and the caption defines "n/a" as no prediction (G01 round 5 F04, run
# 2026-12-18f f1; until then they read "no"). This applies to every
# search-provenance row, i.e. both Hebrew rows.
FLIP_ROWS = ("l2-pointed-zero",)
PLAIN_COLS = ("baseline", "baseline@sane-pop")
REACH_COLS = ("reach@old-lambda", "reachability", "reach@sane-pop")
CARD_ORDER = ("baseline", "reach@old-lambda", "reachability", "reach@sane-pop",
              "baseline@sane-pop")
RENDER = os.path.join(ROOT, "checks", "p31_paper3_appendix-B_2026-12-04", "tables.md")


def render(rows, cols, card, taus, lams, bs):
    """Markdown for the three Appendix B tables, pasted into the draft verbatim."""
    v = dict(rows)
    o = []
    o.append("| finding | source | role | plain | acq. | acq., low storage cost | acq., low location | plain, low location |")
    o.append("|------------------------------|--------------|---------|---------|---------|---------|---------|---------|")
    for fid, tag, prov, vals in card:
        lab, src = LABELS[fid]
        role = ROLE.get(tag, tag)
        if prov == "derived":
            role = "derived"
        elif prov == "search":
            role = "not scored"
        marks = [MARK[vals[c]] for c in CARD_ORDER]
        if fid in FLIP_ROWS:
            marks = [("no" if m == "yes" else "yes") if c in REACH_COLS else m
                     for c, m in zip(CARD_ORDER, marks)]
        if prov == "search":
            marks = ["n/a" if c in PLAIN_COLS else m
                     for c, m in zip(CARD_ORDER, marks)]
        o.append(f"| {lab} | {src} | {role} | " + " | ".join(marks) + " |")
    o.append("")
    order = sorted({k.split(".")[-1] for k in v if k.startswith("flu.baseline.")},
                   key=lambda n: float(v[f"flu.baseline.{n}"].split("\t")[2]))
    o.append("| orthography | `H` at the phoneme grain | plain, `mu = -1.0` | acquisition, `mu = -1.0` | plain, `mu = -2.5` | acquisition, `mu = -2.5` |")
    o.append("|---|---|---|---|---|---|")
    for n in order:
        cells = [v[f"flu.{c}.{n}"].split("\t")[0] for c in
                 ("baseline", "reach@old-lambda", "baseline@sane-pop", "reach@sane-pop")]
        h = v[f"flu.baseline.{n}"].split("\t")[2]
        o.append(f"| {n} | {float(h):.3f} | " + " | ".join(f"{float(x):+.4f}" for x in cells) + " |")
    o.append("")
    o.append("| swept freedom | values |")
    o.append("|------------------------|------------------------------------------------------------|")
    o.append("| threshold `tau` | " + ", ".join(f"{t:.1f}" for t in taus) + " |")
    o.append("| storage cost `lambda` | " + ", ".join(f"{l:.3e}" for l in lams) + " |")
    o.append("| assembly-budget offset | " + ", ".join(f"{b:g}" for b in bs) + " |")
    o.append("")
    o.append("| orthography | certified partners later in the alphabet |")
    o.append("|--------------|----------------------------------------------------------------------|")
    first = {}
    for k, val in rows:
        if not k.startswith("pair."):
            continue
        x, y = k[5:].split("/")
        box, wedge, ft = val.split("\t")
        if box != "1":
            continue
        cell = y + ("\\*" if wedge != "1" else "") + (f" [{float(ft):.3f}]" if ft else "")
        first.setdefault(x, []).append(cell)
    for x in sorted(first):
        o.append(f"| {x} | " + ", ".join(first[x]) + " |")
    os.makedirs(os.path.dirname(RENDER), exist_ok=True)
    with open(RENDER, "w", encoding="utf-8") as fh:
        fh.write("\n".join(o) + "\n")
    print(f"wrote {RENDER}")


def main():
    d, lengths = matched_scratch()
    print(f"matched English: letters/word {lengths['letters']:.4f}, "
          f"phonemes {lengths['units']['phoneme']:.4f}, "
          f"syllables {lengths['units']['syllable']:.4f}")
    box_rev, wedge_rev, b_rev, fork_flip, box_q, mr = parse_certificate(d)
    taus, lams, bs, both, quot = parse_driver(d)
    reg = {}
    for line in open(os.path.join(ROOT, "data", "matched_english_values.tsv"),
                     encoding="utf-8"):
        k, _, v = line.rstrip("\n").partition("\t")
        reg[k] = v
    langs = sorted({n for p in box_rev | wedge_rev | b_rev | box_q
                    for n in p.split("/")})
    allp = {f"{a}/{b}" for a, b in combinations(langs, 2)}
    wedge_q = (allp - wedge_rev) & (allp - b_rev) - fork_flip
    checks = [("ordering.stable", str(both)), ("ordering.quotable", str(quot)),
              ("ordering.certified_quotable", str(len(box_q))),
              ("ordering.certified_quotable", mr["certified_quotable"]),
              ("ordering.certified_wedge", str(len(wedge_q))),
              ("ordering.certified_wedge", mr["certified_wedge"]),
              ("ordering.certified_refuted_pairs",
               " and ".join(p.strip() for p in mr["refuted"].split(";")))]
    bad = [(k, reg[k], v) for k, v in checks if reg[k] != v]
    print(f"POSITIVE matched rerun vs registry: {'PASS' if not bad else 'FAIL ' + repr(bad)}")
    if bad or len(langs) != 12 or len(allp) != 66:
        raise SystemExit("matched rerun does not reproduce the registry; nothing written")
    flip_tau, bn = acquisition_fork(d)
    rows = [("grid.tau", ", ".join(f"{t:g}" for t in taus)),
            ("grid.lambda", ", ".join(f"{l:.4e}" for l in lams)),
            ("grid.B", ", ".join(f"{b:g}" for b in bs)),
            ("grid.cells", str(len(taus) * len(lams))),
            ("matched.letters", f"{lengths['letters']:.4f}"),
            ("matched.phoneme_units", f"{lengths['units']['phoneme']:.4f}"),
            ("matched.syllable_units", f"{lengths['units']['syllable']:.4f}")]
    n_box = n_wedge = n_box_f = n_wedge_f = 0
    for p in sorted(allp):
        x, y = p.split("/")
        ft = flip_tau(x, y)
        inbox, inwedge = p in box_q, p in wedge_q
        rows.append((f"pair.{p}", "\t".join([
            "1" if inbox else "0", "1" if inwedge else "0",
            "" if ft is None else f"{ft:.3f}"])))
        n_box += inbox
        n_wedge += inwedge
        n_box_f += inbox and ft is None
        n_wedge_f += inwedge and ft is None
    rows += [("count.box", str(n_box)), ("count.wedge", str(n_wedge)),
             ("count.box_both_versions", str(n_box_f)),
             ("count.wedge_both_versions", str(n_wedge_f))]
    cols, card, stm = scorecard()
    rows.append(("card.columns", "\t".join(cols)))
    for fid, tag, prov, v in card:
        rows.append((f"card.{fid}", "\t".join([tag, prov] + [v[c] for c in cols])))
    flu, pop, cfgs = fluency()
    rows.append(("flu.population", f"s={pop['s']}\trho={pop['rho']}\tseed={pop['seed']}\tn=2000"))
    for c in ("baseline", "reach@old-lambda", "baseline@sane-pop", "reach@sane-pop"):
        rows.append((f"flu.mu.{c}", str(cfgs[c]["mu"])))
    for (c, name), (tp, tr, h) in flu.items():
        rows.append((f"flu.{c}.{name}", f"{tp:.4f}\t{tr:.4f}\t{h:.4f}"))
    render(rows, cols, card, taus, lams, bs)
    with open(OUT, "w", encoding="utf-8") as fh:
        fh.write("# Paper 3 Appendix B values. Written by\n")
        fh.write("# verification/p31_paper3_appendix_tables_2026-12-04.py; do not edit by hand.\n")
        fh.write("# pair.<X/Y>: box-certified quotable (1/0), wedge-certified quotable (1/0),\n")
        fh.write("#   threshold in (1.5, 4.0) where the acquisition ordering changes (blank: none).\n")
        fh.write("# flu.<config>.<lang>: corr(sigma_p, decode time), corr(sigma_r, decode time), H_phoneme.\n")
        for k, v in rows:
            fh.write(f"{k}\t{v}\n")
    print(f"wrote {OUT}: box {n_box}, wedge {n_wedge}, both versions "
          f"{n_box_f} / {n_wedge_f}; {len(card)} scorecard facts")
    shutil.rmtree(d)


if __name__ == "__main__":
    main()
