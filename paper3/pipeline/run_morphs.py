"""
Does English get a third rung from morphology?

    python3 pipeline/run_morphs.py   -> data/entropy_table.tsv (morpheme rows)
                                        data/morph_sensitivity.tsv
                                        data/morph_comparison.txt

model/theory.py P6 established, over a table with no morpheme grain, that
English was the only language never to use its syllable rung, and named the gap
in its own caption:
"nothing about morphemes ... If a morpheme grain sits on the hull, the ladder
has three steps after all and one of them is morphological." This answers that.

WHAT COULD GO WRONG HERE, in order of how badly.

1. Morfessor's alpha is its own lambda, so the morpheme point can be slid along
   a curve in exactly the plane the model optimises over. Read pipeline/morphs.py
   for the full statement. The defence is the SWEEP, and the deliverable is
   whether the P6 answer is stable across it -- not H_morpheme itself.
2. The band in which a morpheme grain exists at all is narrow: alpha >= 2
   collapses to whole words, alpha <= 0.3 degrades to syllable-sized fragments.
   A grain that only exists inside a factor-of-four window of somebody else's
   hyperparameter is a setting, not a robust feature of the lexicon, and the
   report says so wherever it states a result.
3. Morph boundaries do not always fall on chunk boundaries. The snap rate
   measures that disagreement per language, and it is a fact about the
   orthography rather than a defect to bury.

THE ROW WRITTEN TO entropy_table.tsv IS THE alpha=1.0 ONE. That is a choice, it
is stated here, and data/morph_sensitivity.tsv carries the whole sweep so
anybody can see what the choice bought.
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)

from model.cost import LAMBDA_DEFAULT
from pipeline.entropy import entropy_from_chunks
from pipeline.morphs import ALPHA_GRID, segment_language
from pipeline.tables import LANG_NAME, read_table, update_table

DATA = os.path.join(ROOT, "data")
# Derived, not listed. A literal list here would have to be edited every time
# a language is added, and the failure mode is silent: update_table merges, so
# an out-of-date list leaves stale rows in place rather than erroring.
def _aligned():
    import glob
    found = [os.path.basename(p)[len("align_"):-len(".txt")]
             for p in sorted(glob.glob(os.path.join(DATA, "align_*.txt")))]
    return [l for l in found if l in LANG_NAME]


LANGS = _aligned()
ADOPTED_ALPHA = 1.0
ADULT_VOCAB = 40000


def _grains_for(lang_code, table, morph_H, morph_N, morph_size, L):
    """The three-rung ladder for one language, as plain tuples."""
    rows = {r["grain"]: r for r in table if r["lang"] == lang_code}
    out = []
    for g in ("phoneme", "syllable"):
        if g in rows:
            r = rows[g]
            size = r["mean_word_len"] / r["mean_chunks"]
            out.append((g, r["H"], r["N"], size))
    out.append(("morpheme", morph_H, morph_N, morph_size))
    out.append(("word", 0.0, ADULT_VOCAB, L))
    return out


def _lambda_grid(mode=None, n_lam=61):
    """
    The lambda values the verdict sweeps, on the box cost.LAMBDA_BOX_MODE names.

    This hardcoded 10**(-6 + 8 i/60), the WIDE box (1e-6, 1e2), until
    2026-10-15 -- nine weeks after 5.47 made the admissible band the headline
    box and paper 3's caption began stating it. The verdicts in
    morph_sensitivity.tsv, which run_germanic_test.py reads for its per-alpha
    lose-sets, were therefore a wide-box sensitivity check printed as the
    headline. "wide" keeps the old formula exactly, so the old outputs can be
    reproduced as a control.

    Admissible: log-spaced over the P7 band with its lower end OPEN, as the
    figure (dominated_rung.py) and data/lambda_floor_report.txt treat it --
    at lambda = tau/V every alphabetic language is sigma-immune.
    """
    import math
    from model.cost import LAMBDA_BOX_MODE, lambda_sweep_box
    mode = LAMBDA_BOX_MODE if mode is None else mode
    if mode == "wide":
        return [10 ** (-6 + 8 * i / (n_lam - 1)) for i in range(n_lam)]
    lo, hi = lambda_sweep_box(mode)
    a, b = math.log10(lo), math.log10(hi)
    return [10 ** (a + (b - a) * (i + 1) / n_lam) for i in range(n_lam)]


def _never_optimal(grains, L, n_lam=61, n_sig=41, mode=None):
    """Grain names optimal nowhere in the (lambda, sigma) box. The P6 property."""
    import math
    seen = set()
    for lam in _lambda_grid(mode, n_lam):
        for j in range(n_sig):
            sig = 2.4 * j / (n_sig - 1)
            best = min(grains, key=lambda t: (t[1] + lam * t[2]
                                              + sig * max(0.0, L / t[3] - 1.0)))
            seen.add(best[0])
    return [t[0] for t in grains if t[0] not in seen]


def _load_cached_sweep(table):
    """
    Reuse data/morph_sensitivity.tsv instead of re-segmenting.

    The sweep costs about forty minutes, and the verdict logic below has already
    been wrong once, so regenerating the REPORT must not require regenerating the
    MEASUREMENT.
    """
    import csv
    path = os.path.join(DATA, "morph_sensitivity.tsv")
    if not os.path.exists(path):
        return None
    by = {(r["lang"], r["grain"]): r for r in table}
    sweep = {}
    with open(path, encoding="utf-8") as fh:
        lines = [l for l in fh if not l.startswith("#")]
    for r in csv.DictReader(lines, delimiter="\t"):
        ph = by.get((r["lang"], "phoneme"))
        L = ph["mean_word_len"] if ph else 7.0
        mpw = float(r["morphs_per_word"])
        # The sweep file has no word count, so the cache used to write 0 into
        # entropy_table.tsv's morpheme rows. Keep what the table already has.
        mo = by.get((r["lang"], "morpheme"))
        words = int(float(mo["words"])) if mo and mo.get("words") else 0
        sweep[(r["lang"], float(r["alpha"]))] = {
            "H": float(r["H"]), "N": int(r["N"]), "morphs_per_word": mpw,
            "snap_rate": float(r["snap_rate"]), "words": words,
            "size": L / max(1e-9, mpw), "L": L,
        }
    return sweep or None


def _collapsed_into_word(d):
    """
    True when the 'morpheme' rung has become the word rung, only worse.

    At a coarse enough alpha Morfessor stops segmenting, so N_morph reaches the
    lexicon size and H_morph stays above zero -- strictly dominated by the word
    grain the table already has. Its non-use at such an alpha is arithmetic, not
    evidence, and counting it as evidence is exactly the mistake
    run_tau_invariance.py made by sorting empty results alphabetically.
    """
    return d["N"] >= ADULT_VOCAB and d["H"] > 0.0


def main(langs=None, use_cache=True, box=None):
    """box: None = cost.LAMBDA_BOX_MODE (the headline); "wide" = the old box."""
    from model.cost import LAMBDA_BOX_MODE, lambda_sweep_box
    box = LAMBDA_BOX_MODE if box is None else box
    _lo, _hi = lambda_sweep_box(box)
    box_txt = (f"lambda box: {box}, ({_lo:.4g}, {_hi:.4g})"
               + (", lower end open" if box != "wide" else "")
               + ", 61 log-spaced points; sigma 0..2.4, 41 points")
    langs = langs or LANGS
    table = read_table(os.path.join(DATA, "entropy_table.tsv"))
    by = {(r["lang"], r["grain"]): r for r in table}

    sweep = _load_cached_sweep(table) if use_cache else None
    if sweep:
        print("  (reusing data/morph_sensitivity.tsv; pass --fresh to re-segment)")
    else:
        sweep = {}
    # Segment whatever the cache is MISSING, rather than treating the cache as
    # all-or-nothing. The all-or-nothing version silently skipped every
    # requested language whenever a cache file existed, so adding a language
    # produced a report with no rows for it and no error.
    for lang in langs:
        for alpha in ALPHA_GRID:
            if (lang, alpha) in sweep:
                continue
            pairs, st = segment_language(lang, alpha=alpha)
            if not pairs:
                continue
            res = entropy_from_chunks(pairs)
            ph = by.get((lang, "phoneme"))
            L = ph["mean_word_len"] if ph else 7.0
            sweep[(lang, alpha)] = {
                "H": res["H"], "N": res["N"],
                "morphs_per_word": st["morphs_per_word"],
                "snap_rate": st["snap_rate"], "words": st["words"],
                "size": L / max(1e-9, st["morphs_per_word"]),
                "L": L,
            }
            print(f"  {LANG_NAME[lang]:<12} a={alpha:<5} "
                  f"m/w={st['morphs_per_word']:.2f} snap={st['snap_rate']:.1%} "
                  f"H={res['H']:.4f} N={res['N']}", flush=True)

    out = []
    A = out.append
    A("The morpheme grain")
    A("=" * 74)
    A("P6 asked whether English gains a third rung from morphology. Segmented")
    A("with Morfessor Baseline (unsupervised, MDL), swept over its corpus")
    A("weight, and mapped onto the committed alignments.")
    A("")
    A("READ pipeline/morphs.py FIRST. Morfessor's objective has the same form as")
    A("this model's cost function and its alpha is its own lambda, so the")
    A("morpheme point can be slid along a curve in the very plane we optimise")
    A("over. Only the SWEEP is reportable; a single alpha is not.")
    A("")
    A(f"Verdicts below: {box_txt}.")
    A("")

    A("-" * 74)
    A("The sweep")
    A("-" * 74)
    A(f"  {'lang':<12}{'alpha':>6}{'morphs/wd':>11}{'snap':>8}"
      f"{'H':>9}{'N':>8}   3-rung verdict for this language")
    # Over every language in the sweep, not just the ones re-segmented this
    # run: the English block below is unconditional, so restricting this to
    # `langs` made `run_morphs.py da sv no` die on KeyError('en', 0.4).
    verdicts = {}
    wide_verdicts = {}
    for lang in sorted({l for l, _a in sweep}, key=lambda l: LANG_NAME[l]):
        for alpha in ALPHA_GRID:
            d = sweep.get((lang, alpha))
            if not d:
                continue
            grains = _grains_for(lang, table, d["H"], d["N"], d["size"], d["L"])
            dead = _never_optimal(grains, d["L"], mode=box)
            verdicts[(lang, alpha)] = dead
            wide_verdicts[(lang, alpha)] = (
                dead if box == "wide"
                else _never_optimal(grains, d["L"], mode="wide"))
            tag = ("morpheme unused" if "morpheme" in dead
                   else "MORPHEME USED")
            extra = [g for g in dead if g != "morpheme"]
            A(f"  {LANG_NAME[lang]:<12}{alpha:>6}{d['morphs_per_word']:>11.2f}"
              f"{d['snap_rate']:>8.1%}{d['H']:>9.4f}{d['N']:>8}   {tag}"
              + (f"; also unused: {', '.join(extra)}" if extra else ""))
    A("")

    A("-" * 74)
    A("Does English get a third rung")
    A("-" * 74)
    # Alphas where the morpheme rung has collapsed into the word rung are
    # DEGENERATE and excluded: there is no morpheme grain there to be used or
    # unused. Reported explicitly rather than silently dropped.
    en_live = [a for a in ALPHA_GRID
               if ("en", a) in sweep and not _collapsed_into_word(sweep[("en", a)])]
    en_dead = [a for a in ALPHA_GRID if a not in en_live and ("en", a) in sweep]
    en_used = [a for a in en_live if "morpheme" not in verdicts[("en", a)]]
    en_syll = [a for a in ALPHA_GRID
               if (("en", a) in verdicts and "syllable" in verdicts[("en", a)])]
    if en_dead:
        for a in en_dead:
            d = sweep[("en", a)]
            A(f"  alpha={a}: EXCLUDED -- the morpheme rung has collapsed into "
              f"the word rung")
            A(f"    N_morph {d['N']:,} vs the word rung's {ADULT_VOCAB:,}, and "
              f"H_morph {d['H']:.4f} > 0, so it is")
            A("    strictly dominated by a grain the table already has. There is")
            A("    no morpheme grain at this alpha to be used or unused.")
        A("")
    A(f"  live alphas (a morpheme grain distinct from the word grain): {en_live}")
    A(f"  morpheme rung USED by English at alpha in: "
      f"{en_used if en_used else 'none of the live alphas'}")
    A(f"  syllable rung still unused by English at alpha in: "
      f"{en_syll if en_syll else 'none -- P6 no longer holds'}")
    A("")
    if not en_used:
        A("  P6 STRENGTHENS. English has no usable middle rung at all: not the")
        A("  syllable, and not the morpheme at any segmentation granularity")
        A("  tested. Its ladder really is two steps, and the reason is not that")
        A("  nobody looked for a third.")
    elif len(en_used) == len(en_live):
        A("  P6 NARROWS, and to something closer to what the reading literature")
        A("  says. English's ladder has three steps; the one it skips is the")
        A("  SYLLABLE, and the middle rung it does have is MORPHOLOGICAL. That")
        A("  holds at every alpha where a morpheme grain exists at all, so it is")
        A("  not a segmentation artefact.")
    else:
        A(f"  UNSTABLE across the live sweep: used at {en_used}, unused at")
        A(f"  {[a for a in en_live if a not in en_used]}. A conclusion that")
        A("  depends on somebody else's hyperparameter is not a conclusion, and")
        A("  this one does. Report the instability, not the favourable half.")
    A("")

    A("-" * 74)
    A("Every language, at the adopted alpha")
    A("-" * 74)
    A(f"  Rows written to entropy_table.tsv come from alpha = {ADOPTED_ALPHA}.")
    A("  That is a choice; morph_sensitivity.tsv carries the whole sweep.")
    A("")
    A(f"  {'lang':<12}{'H_morph':>9}{'N_morph':>9}{'morphs/wd':>11}{'snap':>8}"
      f"   grains never optimal")
    for lang in langs:
        d = sweep.get((lang, ADOPTED_ALPHA))
        if not d:
            continue
        dead = verdicts.get((lang, ADOPTED_ALPHA), [])
        A(f"  {LANG_NAME[lang]:<12}{d['H']:>9.4f}{d['N']:>9}"
          f"{d['morphs_per_word']:>11.2f}{d['snap_rate']:>8.1%}"
          f"   {', '.join(dead) if dead else '-'}")
    A("")

    A("-" * 74)
    A("Where morphology and the alignment disagree")
    A("-" * 74)
    A("The snap rate is the fraction of morph boundaries that did NOT land on a")
    A("grapheme-phoneme chunk boundary. High means the morphology cuts the word")
    A("somewhere the pronunciation does not.")
    snaps = sorted(((sweep[(l, ADOPTED_ALPHA)]["snap_rate"], l) for l in langs
                    if (l, ADOPTED_ALPHA) in sweep), reverse=True)
    A("  " + "  ".join(f"{LANG_NAME[l]} {s:.1%}" for s, l in snaps))
    A("")

    # --- write the sweep and the adopted rows -------------------------------
    path = os.path.join(DATA, "morph_sensitivity.tsv")
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("# Morfessor corpus weight sweep. alpha is Morfessor's own\n"
                 "# lexicon/corpus exchange rate -- its lambda. See\n"
                 "# pipeline/morphs.py for why that makes a single alpha\n"
                 "# unreportable.\n"
                 f"# never_optimal: {box_txt}.\n"
                 "# never_optimal_wide: the same sweep on the wide box\n"
                 "# (1e-06, 100), kept as the sensitivity check.\n")
        fh.write("lang\tname\talpha\tH\tN\tmorphs_per_word\tsnap_rate\t"
                 "never_optimal\tnever_optimal_wide\n")
        for (lang, alpha), d in sorted(sweep.items()):
            dead = ",".join(verdicts.get((lang, alpha), [])) or "-"
            wdead = ",".join(wide_verdicts.get((lang, alpha), [])) or "-"
            fh.write(f"{lang}\t{LANG_NAME[lang]}\t{alpha}\t{d['H']:.4f}\t"
                     f"{d['N']}\t{d['morphs_per_word']:.4f}\t"
                     f"{d['snap_rate']:.4f}\t{dead}\t{wdead}\n")

    rows = []
    for lang in langs:
        d = sweep.get((lang, ADOPTED_ALPHA))
        if not d:
            continue
        rows.append({
            "lang": lang, "name": LANG_NAME[lang], "grain": "morpheme",
            "H": d["H"], "N": d["N"], "words": d["words"],
            "mean_word_len": d["L"], "mean_chunks": d["morphs_per_word"],
        })
    if rows:
        update_table(os.path.join(DATA, "entropy_table.tsv"), rows)

    text = "\n".join(out)
    print("\n" + text)
    with open(os.path.join(DATA, "morph_comparison.txt"), "w",
              encoding="utf-8") as fh:
        fh.write(text + "\n")
    print(f"\nwrote {path} and the morpheme rows")
    return 0


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if a not in ("--fresh", "--wide")]
    sys.exit(main(args or None, use_cache="--fresh" not in sys.argv,
                  box="wide" if "--wide" in sys.argv else None))
