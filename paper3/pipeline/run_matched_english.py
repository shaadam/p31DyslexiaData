"""
Paper 3's model outputs on MATCHED English rows -> data/matched_english_values.tsv

    python3 pipeline/run_matched_english.py        (about two minutes)

WHY. the project notes: a claim that compares N_g across languages must quote
data/lexicon_size_control.tsv, because English enters data/entropy_table.tsv at
113,724 words and the other eleven at about 20,000. Paper 3 compares inventory
counts across languages almost everywhere, so from an earlier run (an internal note, option B,
2026-11-28) it quotes its model outputs on matched English rows. The tracked
artefacts stay full-lexicon, because Paper 2 (posted) and every other caller
read them; this driver reruns the Paper 3 drivers in throwaway copies of the
repository and writes the matched values to one table, which pipeline/canonical.py
serves as the `m.` keys.

WHAT "MATCHED" MEANS HERE. English H and N at all three rungs from the control
table; letters per word and units per word measured on the same seed-31
20,000-word sample run_control.py draws (morpheme units per word kept at the
full lexicon's 2.17; segmenting the matched sample gives 2.35, and the paper
states which printed values that would change);
English's byte-pair frontier rows re-trained on that sample. The other eleven
languages are unchanged: their control-table phoneme and syllable rows equal the
main table's. Their morpheme rows differ in the third decimal and are NOT
substituted, which is a stated limit, not an oversight.

CONTROLS, each must hold or the driver writes nothing:
  POSITIVE 1  the sample reproduces the control table's English H and N.
  POSITIVE 2  the unmatched rerun reproduces the tracked registry value of
              every key it writes a matched twin for.
  NEGATIVE 1  a planted one-value change is caught by that comparison.
  NEGATIVE 2  the matched rerun moves the Portuguese/English crossover.
The dated first run, against the draft itself, is analysis/p2-28ai/.
"""
import json
import os
import random
import re
import shutil
import subprocess
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUTDIR = os.path.join(TMP_ROOT := os.environ.get("TMPDIR", tempfile.gettempdir()), "matched_english_artefacts")
TMP = os.environ.get("TMPDIR", tempfile.gettempdir())
DRAFT = os.path.join(ROOT, "p31_paper3_model_DRAFT.md")
PY = sys.executable

LINES = []


def P(s=""):
    LINES.append(s)
    print(s, flush=True)


def scratch(name):
    d = os.path.join(TMP, f"v_{name}")
    if os.path.exists(d):
        shutil.rmtree(d)
    os.makedirs(d)
    for sub in ("model", "pipeline", "data"):
        shutil.copytree(os.path.join(ROOT, sub), os.path.join(d, sub),
                        ignore=shutil.ignore_patterns("__pycache__", "*.pdf", "*.png"))
    os.makedirs(os.path.join(d, "verification", "logs"))
    for f in os.listdir(os.path.join(ROOT, "verification")):
        if f.endswith(".py"):
            shutil.copy(os.path.join(ROOT, "verification", f),
                        os.path.join(d, "verification", f))
    shutil.copy(os.path.join(ROOT, "verification", "logs",
                             "p31_ordering_certificate_2026-09-25.txt"),
                os.path.join(d, "verification", "logs"))
    return d


def read_tsv(path):
    with open(path, encoding="utf-8") as fh:
        rows = [l.rstrip("\n").split("\t") for l in fh]
    return rows


def write_tsv(path, rows):
    with open(path, "w", encoding="utf-8") as fh:
        for r in rows:
            fh.write("\t".join(r) + "\n")


def control_en():
    out = {}
    rows = read_tsv(os.path.join(ROOT, "data", "lexicon_size_control.tsv"))
    head = rows[0]
    for r in rows[1:]:
        d = dict(zip(head, r))
        if d["lang"] == "en":
            out[d["grain"]] = (d["H"], d["N"])
    return out


def valid_alignment_lines(path):
    """Raw lines in the order read_alignment_file yields words."""
    out = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            s = line.rstrip("\n")
            if not s.strip():
                continue
            try:
                g, p = s.split("\t")
            except ValueError:
                continue
            if len(g.split("|")) != len(p.split("|")):
                continue
            out.append(s)
    return out


def set_english(d, hn=None, lengths=None):
    path = os.path.join(d, "data", "entropy_table.tsv")
    rows = read_tsv(path)
    head = rows[0]
    for r in rows[1:]:
        if len(r) < len(head) or r[0] != "en":
            continue
        g = r[2]
        if hn:
            r[3], r[4] = hn[g]
        if lengths:
            r[6] = f"{lengths['letters']:.4f}"
            if g in lengths["units"]:
                r[7] = f"{lengths['units'][g]:.4f}"
    write_tsv(path, rows)


def run(d, args, timeout=1800):
    r = subprocess.run([PY] + args, cwd=d, capture_output=True, text=True,
                       timeout=timeout)
    if r.returncode != 0:
        raise RuntimeError(f"{args} failed in {d}:\n{r.stdout[-2000:]}\n{r.stderr[-3000:]}")
    return r.stdout


GAP_WRAPPER = r'''
import os, re, runpy, sys
sys.path.insert(0, os.getcwd())
import pipeline.run_convexification_gap as m
txt = open("data/duality_gap.txt").read()
sec = txt.split("DENSE BPE FRONTIER")[1]
sh = {}
cur = None
for line in sec.split("\n"):
    mm = re.match(r"  (\w+)\s+used", line)
    if mm:
        cur = mm.group(1)
    mm = re.match(r"\s+shadowed: (.*)", line)
    if mm and cur:
        sh[cur] = [x.strip() for x in mm.group(1).split(",")]
m.SHADOWED = sh
m.KEYS = {(n, l): f"{n[:2].lower()}.{l.replace('@','').replace('.','')}"
          for n, ls in sh.items() for l in ls}
print("SHADOWED", sh)
m.main()
'''

DUMP = r'''
import io, json, os, re, sys, contextlib
sys.path.insert(0, os.getcwd())
keys = json.loads(sys.argv[1])
from pipeline.canonical import VALUES
out = {"spans": {}}
for k in keys:
    try:
        out["spans"][k] = VALUES[k]()
    except Exception as e:
        out["spans"][k] = f"ERROR {type(e).__name__}: {e}"
from model import languages
from model.cost import sigma_critical
L = {l.name: l for l in languages.all_languages()}
sig = {}
for t in (2.0, 1.5):
    sig[str(t)] = {n: (None if sigma_critical(l, t, lam=2e-4) is None else round(sigma_critical(l, t, lam=2e-4), 4)) for n, l in L.items()}
out["sigma"] = sig
en = [g for g in L["English"].grains if g.name == "phoneme"][0]
pt = [g for g in L["Portuguese"].grains if g.name == "phoneme"][0]
x = (pt.H - en.H) / (en.N - pt.N)
out["crossover"] = x
out["lam_vs_x_pct"] = round(100 * (2e-4 / x - 1), 1)
out["en_grains"] = [(g.name, g.H, g.N, round(g.size, 4)) for g in L["English"].grains]
# P7 upper wall reaches the crossover at tau where (tau - H_kw)/N_kw = x
jp = L["Japanese"]
kw = [g for g in jp.grains if g.name == "kanji-word"][0]
out["tau_wedge_reaches_x"] = round(kw.H + x * kw.N, 4)
sys.path.insert(0, os.path.join(os.getcwd(), "verification"))
import importlib.util
spec = importlib.util.spec_from_file_location("w12", "verification/p31_derive_wave12_2026-09-17.py")
w12 = importlib.util.module_from_spec(spec)
with contextlib.redirect_stdout(io.StringIO()):
    spec.loader.exec_module(w12)
    v, r = w12.claim_1_28()
    v2, r2 = w12.claim_2_10()
out["p3_pairs"] = r
out["pinned"] = {k: r2[k] for k in ("en_sigma", "jp_sigma", "ratio", "rank", "moved")}
out["p3_lines"] = [s for s in w12.OUT if "certified" in s and "156" in s or "not setwise" in s or "not pointwise" in s]
print(json.dumps(out))
'''


# Every registry key Paper 3 quotes whose value is a model output on the
# language table. The non-English table rows and the item-level test are not
# here: the first are identical in both tables, the second is not a model output.
BASE_KEYS = (
    ["crossover.pt_en.lambda", "tab.english.phoneme.H4", "tab.english.phoneme.N"]
    + [f"duality.{r}.{k}" for r in ("ladder", "frontier")
       for k in ("never", "dominated", "shadowed", "boxonly")]
    + [f"gap.{k}" for k in ("min", "max", "min_share", "max_share", "spread")]
    + [f"ordering.{k}" for k in ("total", "stable", "unstable", "bsweep_unstable",
                                 "quotable", "quotable_total", "notquotable",
                                 "certified_quotable", "certified_quotable_total",
                                 "certified_refuted_pairs", "certified_wedge")]
    + [f"p4.{k}" for k in ("tested", "layer1", "layer2", "rate", "informative",
                           "collapse", "rate_informative", "violation_rate",
                           "atom_max", "readers", "criteria", "criteria_ambiguous",
                           "rate_tau_lo", "rate_tau_hi", "tau_lo", "tau_hi")]
    + [f"slope.{k}" for k in ("cases", "rise", "fall", "switch_rise", "switch_fall",
                              "nosw_rise", "nosw_fall")])

OUTFILE = os.path.join(ROOT, "data", "matched_english_values.tsv")


def extras(r):
    """Derived numbers the prose quotes beside the spans, formatted as printed."""
    from fractions import Fraction
    en = dict((g[0], g) for g in r["en_grains"])
    x = r["crossover"]
    pt_H = Fraction("0.9851")
    gap = pt_H - Fraction(str(en["phoneme"][1]))
    frac = gap / (en["phoneme"][2] - 218)
    return {
        "crossover.pt_en.fraction": f"{frac.numerator:,}/{frac.denominator:,}",
        "crossover.pt_en.pct": f"{abs(r['lam_vs_x_pct']):.0f}",
        "crossover.pt_en.tau_wedge": f"{r['tau_wedge_reaches_x']:.2f}",
        "p3.setwise": f"{r['p3_pairs']['setwise']}",
        "p3.mixture": f"{r['p3_pairs']['mixture']}",
        "p3.mixture_only": f"{r['p3_pairs']['mx_only']}",
        "pinned.en_sigma": f"{r['pinned']['en_sigma']:.3f}",
        "pinned.ratio": f"{r['pinned']['ratio']:.1f}",
        "pinned.moved": f"{r['pinned']['moved']}",
        "sigma.en.tau2": f"{r['sigma']['2.0']['English']:.4f}",
    }


def spans_in_draft():
    t = open(DRAFT, encoding="utf-8").read()
    return [(m.group(1), m.group(2)) for m in
            re.finditer(r"<!--n:([^>]+?)-->(.*?)<!--/n-->", t, re.S)]


def compare(printed, got):
    """[(key, printed, got)] for every span whose value differs."""
    return [(k, v, got.get(k)) for k, v in printed if got.get(k) != v]


def variant(name, hn=None, lengths=None, bpe_rows=None):
    d = scratch(name)
    if hn or lengths:
        set_english(d, hn, lengths)
    if bpe_rows is not None:
        path = os.path.join(d, "data", "bpe_frontier.tsv")
        with open(path, encoding="utf-8") as fh:
            keep = [l for l in fh if not l.startswith("en\t")]
        with open(path, "w", encoding="utf-8") as fh:
            fh.writelines(keep)
            fh.writelines(bpe_rows)
    logs = {}
    logs["duality"] = run(d, ["pipeline/run_duality.py"])
    with open(os.path.join(d, "gapwrap.py"), "w") as fh:
        fh.write(GAP_WRAPPER)
    logs["gap"] = run(d, ["gapwrap.py"])
    logs["ordering"] = run(d, ["pipeline/run_ordering_stability.py"], timeout=3600)
    logs["cert"] = run(d, ["verification/p31_ordering_certificate_2026-09-25.py"], timeout=3600)
    keys = BASE_KEYS
    res = json.loads(run(d, ["-c", DUMP, json.dumps(keys)]).strip().split("\n")[-1])
    res["dir"] = d
    for f in ("duality_gap.txt", "convexification_gap.txt", "ordering_stability.txt"):
        shutil.copy(os.path.join(d, "data", f), os.path.join(OUTDIR, f"{name}_{f}"))
    shutil.copy(os.path.join(d, "verification", "logs", "p31_ordering_certificate_2026-09-25.txt"),
                os.path.join(OUTDIR, f"{name}_ordering_certificate.txt"))
    return res


def matched_bpe_and_lengths():
    """Seed-31 sample: lengths, control reproduction, and an English BPE re-train."""
    sys.path.insert(0, ROOT)
    from pipeline.syllabify import read_alignment_file, syllabify_chunks, syllable_pairs
    from pipeline.entropy import entropy_from_chunks
    src = os.path.join(ROOT, "data", "align_en.txt")
    lines = valid_alignment_lines(src)
    words = list(read_alignment_file(src))
    assert len(lines) == len(words), (len(lines), len(words))
    idx = random.Random(31).sample(range(len(words)), 20000)
    # random.sample's choice depends only on population length, so sampling the
    # index range picks the same positions run_control.py's sample(words) does.
    same = random.Random(31).sample(words, 20000)
    assert [words[i] for i in idx] == same
    samp = same
    ph = entropy_from_chunks((g, p) for ch in samp for g, p in ch)
    sp, n_sy = [], 0
    for ch in samp:
        s = syllable_pairs(syllabify_chunks(ch, True))
        sp.extend(s)
        n_sy += len(s)
    sy = entropy_from_chunks(sp)
    got = (round(ph["H"], 4), ph["N"], round(sy["H"], 4), sy["N"])
    c = control_en()
    want = (float(c["phoneme"][0]), int(c["phoneme"][1]),
            float(c["syllable"][0]), int(c["syllable"][1]))
    P(f"POSITIVE 1: sample gives {got}, control table {want}: "
      f"{'PASS' if got == want else 'FAIL'}")
    if got != want:
        raise SystemExit("positive control 1 failed")
    lengths = {"letters": sum(len(g) for ch in samp for g, _ in ch) / 20000,
               "units": {"phoneme": sum(len(ch) for ch in samp) / 20000,
                         "syllable": n_sy / 20000}}
    P(f"  matched letters/word {lengths['letters']:.4f}; units/word phoneme "
      f"{lengths['units']['phoneme']:.4f}, syllable {lengths['units']['syllable']:.4f}")
    # BPE re-train on the sample, in its own scratch so the tracked file is safe
    d = scratch("bpe")
    with open(os.path.join(d, "data", "align_en.txt"), "w", encoding="utf-8") as fh:
        for i in sorted(idx):
            fh.write(lines[i] + "\n")
    code = ("import os,sys; sys.path.insert(0, os.getcwd()); "
            "import pipeline.run_bpe as b; b.build(langs=['en'])")
    log = run(d, ["-c", code], timeout=3000)
    P("  English BPE re-trained on the 20,000-word sample:")
    for l in log.strip().split("\n"):
        P("    " + l.strip())
    with open(os.path.join(d, "data", "bpe_frontier.tsv"), encoding="utf-8") as fh:
        bpe = [l for l in fh if l.startswith("en\t")]
    return lengths, bpe


def main():
    os.makedirs(TMP, exist_ok=True)
    os.makedirs(OUTDIR, exist_ok=True)
    sys.path.insert(0, ROOT)
    P("Paper 3 model outputs on matched English rows")
    lengths, bpe = matched_bpe_and_lengths()
    c = control_en()
    U = variant("U")
    M = variant("M", hn=c, lengths=lengths, bpe_rows=bpe)
    from pipeline.canonical import VALUES
    tracked = [(k, VALUES[k]()) for k in BASE_KEYS]
    bad = compare(tracked, U["spans"])
    P(f"POSITIVE 2: unmatched rerun reproduces {len(tracked)} tracked registry values: "
      f"{'PASS' if not bad else 'FAIL ' + repr(bad)}")
    planted = list(tracked)
    planted[0] = (planted[0][0], planted[0][1] + "9")
    caught = compare(planted, U["spans"])
    neg1 = len(caught) == 1 and caught[0][0] == planted[0][0]
    P(f"NEGATIVE 1: planted change to {planted[0][0]} caught: {'FIRES' if neg1 else 'DOES NOT FIRE'}")
    neg2 = M["crossover"] != U["crossover"]
    P(f"NEGATIVE 2: matched rerun moves the crossover: {'FIRES' if neg2 else 'DOES NOT FIRE'}")
    errs = [k for k, v in M["spans"].items() if str(v).startswith("ERROR")]
    if bad or not neg1 or not neg2 or errs:
        raise SystemExit(f"a control failed or a key errored ({errs}); nothing written")
    rows = [(k, M["spans"][k]) for k in BASE_KEYS] + sorted(extras(M).items())
    with open(OUTFILE, "w", encoding="utf-8") as fh:
        fh.write("# Paper 3 model outputs on MATCHED English rows. Written by\n")
        fh.write("# pipeline/run_matched_english.py; served by pipeline/canonical.py as m.<key>.\n")
        fh.write("# Do not edit by hand: rerun the driver.\n")
        fh.write("key\tvalue\n")
        for k, v in rows:
            fh.write(f"{k}\t{v}\n")
    P(f"wrote {OUTFILE} ({len(rows)} values)")
    for k, v in rows:
        u = U["spans"].get(k, extras(U).get(k))
        P(f"  {k:<40} {u!s:>14} -> {v}")


if __name__ == "__main__":
    main()
