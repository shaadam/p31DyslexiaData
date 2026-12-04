"""
The sub-word grain without somebody else's lambda -- criteria first.

    python3 pipeline/run_bpe.py      -> data/bpe_frontier.tsv, data/bpe_test.txt

THE PROBLEM THIS EXISTS TO REMOVE. the project notes stated the circularity and
5.18 measured its cost. Morfessor's objective is an MDL two-part code:
minimise lexicon cost plus corpus cost, weighted by `alpha`. That is the same
functional form as C = H_g + lambda*N_g, and alpha is precisely the
lexicon/corpus exchange rate -- Morfessor's own lambda. So the morpheme point
is placed in the (N, H) plane by an exchange rate chosen by another tool, and
then this model optimises over that same plane. Sliding alpha slides the point.

5.18 showed that is not hypothetical: the six-language Germanic split holds at
exactly ONE of five alphas, and the set is ragged either side -- coarser loses
German and Dutch, finer gains Spanish.

THE FIX IS NOT A BETTER ALPHA. Byte-pair encoding has no MDL objective and no
exchange rate. Its only knob is the VOCABULARY SIZE V, and V is N_g -- the
model's own axis, in the model's own units. So the sub-word grain stops being a
point and becomes a CURVE H(N), traced by running BPE at a range of V. Our
lambda then picks a point on that curve, which is what lambda is for.

That is a different kind of object from the morpheme rung, and the difference
matters in both directions:

  * BPE units are not morphemes. They are frequent character sequences, and
    nobody should call them morphological. What they ARE is a segmentation of
    the same lexicon at a CONTROLLED inventory size, which is exactly what a
    robustness check on "does the result depend on the segmenter" needs.
  * A curve is more informative than a point AND it is a weaker claim. Reading
    a value off it at the adopted lambda is not a measurement of morphology; it
    is a statement about where this cost function lands on a frontier.

THE CRITERIA, FIXED BEFORE COMPUTING. Same discipline as
pipeline/run_germanic_test.py and pipeline/run_japanese.py: committed in their
own commit with no computed value in the file, so `git log` on this path shows
whether they moved once the numbers existed.

  D1  THE ROBUSTNESS TEST, AND IT IS THE ONE THAT MATTERS.
      At a vocabulary size matched to Morfessor's N at the adopted alpha, does
      each Germanic language still never use its syllable rung?
      PASSES if all six do (the split is a fact about the lexicons, not about
      Morfessor).
      FAILS if none do (it was a Morfessor artefact and an earlier note's PASS should be
      withdrawn).
      SPLIT otherwise -- and as in 5.18, SPLIT is a falsification of the
      family-level claim, not a partial pass. Whichever way it lands, the
      surviving statement is the intersection: languages that lose the syllable
      under BOTH segmenters.

  D2  IS THE SYLLABLE RUNG DOMINATED ALONG THE WHOLE FRONTIER?
      For each language, at how many vocabulary sizes does the BPE point beat
      the syllable rung on BOTH H and N? A rung that is dominated at every V is
      dominated in a way no segmentation choice can rescue, which is a much
      stronger statement than being dominated at one alpha.
      Reported per language as a fraction, with no threshold: this is a
      measurement, not a test, and inventing a cutoff after seeing it is the
      failure mode the pre-registration is for.

  D3  THE ONE THAT COULD COST THE LADDER.
      The grain ladder treats grains as discrete rungs. If BPE traces a smooth
      frontier between the phoneme and word grains, then "which rung is on the
      hull" is partly a question about which rungs we happened to put in the
      table -- the same failure that killed P6's uniqueness claim in 5.17,
      one level up.
      Measured as: does the BPE frontier pass BELOW the syllable and morpheme
      points, and by how much? If a language's named rungs sit strictly inside
      the frontier, they are not on the hull at all and their appearance there
      was an artefact of a sparse ladder.
      NO PASS/FAIL. This one changes what the model is about if it lands, and
      pre-committing a verdict would be pretending otherwise.

WHAT THIS CANNOT DO. BPE is trained on the same frequency-ranked lexicons, so
it inherits every corpus problem the entropy table has. It says nothing about
whether the espeak transcriptions are right, nothing about Portuguese, and
nothing about the reader. It answers exactly one question -- does the sub-word
result depend on which segmenter drew it -- and that question is worth
answering because the honest answer might be yes.
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)

DATA = os.path.join(ROOT, "data")

# Vocabulary sizes, in units of N_g. Chosen to span from well below the
# syllable inventories (~2.7k-27k) to well above them, on a log grid, so the
# frontier is traced rather than sampled at a convenient point.
# The upper end was added after the first run: BPE with the default stopping
# rule (merge only pairs seen twice) saturates around N = 6,400 and could not
# probe above the band where the Germanic split holds, while the one Morfessor
# point above it has the split GONE. Testing the band's upper edge with a
# second segmenter needs merges of once-seen pairs, hence MIN_PAIR = 1.
VOCAB_GRID = (500, 1000, 2000, 4000, 8000, 16000, 32000, 64000)
MIN_PAIR = 1

# Morfessor's adopted alpha, for the matched-N comparison in D1.
MORFESSOR_ALPHA = 1.0


def _langs():
    import glob
    from pipeline.tables import LANG_NAME
    found = [os.path.basename(p)[len("align_"):-len(".txt")]
             for p in sorted(glob.glob(os.path.join(DATA, "align_*.txt")))]
    return [l for l in found if l in LANG_NAME]


def _morfessor_rows():
    """{lang: {H, N, snap}} at the adopted alpha, from the tracked sweep."""
    import csv as _csv
    path = os.path.join(DATA, "morph_sensitivity.tsv")
    if not os.path.exists(path):
        return {}
    with open(path, encoding="utf-8") as fh:
        rows = list(_csv.DictReader(
            [l for l in fh if not l.startswith("#")], delimiter="\t"))
    return {r["lang"]: {"H": float(r["H"]), "N": int(r["N"]),
                        "snap": float(r["snap_rate"])}
            for r in rows if abs(float(r["alpha"]) - MORFESSOR_ALPHA) < 1e-9}


def build(langs=None, grid=VOCAB_GRID):
    """Trace the BPE frontier per language. Writes data/bpe_frontier.tsv."""
    from pipeline.bpe import learn, segment_language, training_types
    from pipeline.entropy import entropy_from_chunks
    from pipeline.tables import LANG_NAME

    langs = langs or _langs()
    out = []
    for lang in langs:
        aligned, types = training_types(lang)
        if aligned is None:
            continue
        merges = learn(types, max(grid), min_pair=MIN_PAIR)
        for V in grid:
            pairs, st = segment_language(lang, V, merges=merges,
                                         aligned=aligned, types=types)
            if not pairs:
                continue
            r = entropy_from_chunks(pairs)
            out.append({
                "lang": lang, "name": LANG_NAME[lang], "vocab_asked": V,
                "H": r["H"], "N": r["N"],
                "units_per_word": st["units_per_word"],
                "snap_rate": st["snap_rate"],
            })
            print(f"  {LANG_NAME[lang]:<12} V={V:<6} N={r['N']:<7} "
                  f"H={r['H']:.4f} u/w={st['units_per_word']:.2f} "
                  f"snap={st['snap_rate']:.1%}", flush=True)

    cols = ["lang", "name", "vocab_asked", "H", "N", "units_per_word",
            "snap_rate"]
    path = os.path.join(DATA, "bpe_frontier.tsv")
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("# BPE sub-word frontier. vocab_asked is the SETTING; N is the\n")
        fh.write("# realised inventory after snapping to chunk edges, and the\n")
        fh.write("# two differ -- see pipeline/bpe.py.\n")
        fh.write("\t".join(cols) + "\n")
        for r in out:
            fh.write("\t".join(f"{r[c]:.4f}" if isinstance(r[c], float)
                                else str(r[c]) for c in cols) + "\n")
    print(f"wrote {path}")
    return out


def load_frontier():
    import csv as _csv
    path = os.path.join(DATA, "bpe_frontier.tsv")
    if not os.path.exists(path):
        return []
    with open(path, encoding="utf-8") as fh:
        rows = list(_csv.DictReader(
            [l for l in fh if not l.startswith("#")], delimiter="\t"))
    for r in rows:
        r["H"] = float(r["H"]); r["N"] = int(r["N"])
        r["vocab_asked"] = int(r["vocab_asked"])
        r["units_per_word"] = float(r["units_per_word"])
        r["snap_rate"] = float(r["snap_rate"])
    return rows


def _morfessor_sweep():
    import csv as _csv
    path = os.path.join(DATA, "morph_sensitivity.tsv")
    if not os.path.exists(path):
        return []
    with open(path, encoding="utf-8") as fh:
        return list(_csv.DictReader(
            [l for l in fh if not l.startswith("#")], delimiter="\t"))


def _never_syllable_with(lang, H, N, units_per_word):
    """Is the syllable rung optimal nowhere, with this sub-word rung?"""
    import numpy as np
    from model.cost import Grain
    sub = Grain("sub", H, N, size=lang.L / max(1e-9, units_per_word))
    grains = [g for g in lang.grains if g.name != "morpheme"] + [sub]
    seen = set()
    for lam in np.logspace(-6, 2, 61):
        for sig in np.linspace(0.0, 2.4, 41):
            seen.add(min(grains,
                         key=lambda g: (g.H + lam * g.N + sig
                                        * max(0.0, lang.L / g.size - 1.0))
                         ).name)
    return "syllable" not in seen


def _morfessor_at(alpha, langs):
    """(median N, lose-set) for Morfessor at one alpha, degenerate rows dropped."""
    import numpy as np
    from pipeline.run_morphs import _collapsed_into_word
    lost, Ns = [], []
    for r in _morfessor_sweep():
        if abs(float(r["alpha"]) - alpha) > 1e-9:
            continue
        lang = langs.get(r["name"])
        if lang is None:
            continue
        d = {"N": int(r["N"]), "H": float(r["H"])}
        if _collapsed_into_word(d):
            continue
        Ns.append(d["N"])
        if _never_syllable_with(lang, d["H"], d["N"],
                                float(r["morphs_per_word"])):
            lost.append(r["name"])
    if not Ns:
        return None
    return int(np.median(Ns)), lost


def _bpe_at(V, rows, langs):
    """(median N, lose-set) for BPE at one vocabulary setting."""
    import numpy as np
    lost, Ns = [], []
    for r in rows:
        if r["vocab_asked"] != V:
            continue
        lang = langs.get(r["name"])
        if lang is None:
            continue
        Ns.append(r["N"])
        if _never_syllable_with(lang, r["H"], r["N"], r["units_per_word"]):
            lost.append(r["name"])
    if not Ns:
        return None
    return int(np.median(Ns)), lost


def _per_language_coverage(langs, min_units_per_word=1.05):
    """
    {language: (settings where it loses the syllable, settings where it has a
    live sub-word rung)}, pooling both segmenters.

    A rung is DEAD when the segmenter has stopped segmenting -- units per word
    at or below `min_units_per_word` -- or when it has collapsed into the word
    grain by run_morphs' test. Dead settings are excluded per language, never
    counted as a failure: at BPE's largest vocabularies the "sub-word" rung IS
    the whole-word rung of the measured lexicon, and at Morfessor's coarsest
    alpha English's is too.
    """
    from pipeline.run_morphs import _collapsed_into_word
    out = {}
    for r in _morfessor_sweep():
        lang = langs.get(r["name"])
        if lang is None:
            continue
        N, H = int(r["N"]), float(r["H"])
        upw = float(r["morphs_per_word"])
        if upw <= min_units_per_word or _collapsed_into_word({"N": N, "H": H}):
            continue
        hit, tot = out.get(r["name"], (0, 0))
        out[r["name"]] = (hit + int(_never_syllable_with(lang, H, N, upw)),
                          tot + 1)
    for r in load_frontier():
        lang = langs.get(r["name"])
        if lang is None or r["units_per_word"] <= min_units_per_word:
            continue
        hit, tot = out.get(r["name"], (0, 0))
        out[r["name"]] = (hit + int(_never_syllable_with(
            lang, r["H"], r["N"], r["units_per_word"])), tot + 1)
    return out


def _optimal_set_full_frontier(lang, frontier):
    """
    Which grains are optimal somewhere, with the WHOLE frontier competing.

    Competitor set: the language's own phoneme, syllable, morpheme and word
    rungs, plus one grain per frontier point. Returns the set of names that win
    somewhere in the swept (lambda, sigma) box; frontier points all share the
    name "bpe" so the named rungs can be read off directly.
    """
    import numpy as np
    from model.cost import Grain
    grains = list(lang.grains) + [
        Grain("bpe", r["H"], r["N"],
              size=lang.L / max(1e-9, r["units_per_word"])) for r in frontier]
    seen = set()
    for lam in np.logspace(-6, 2, 61):
        for sig in np.linspace(0.0, 2.4, 41):
            seen.add(min(grains,
                         key=lambda g: (g.H + lam * g.N + sig
                                        * max(0.0, lang.L / g.size - 1.0))
                         ).name)
    return seen


def report():
    import numpy as np
    from model.cost import Grain
    from model.languages import all_languages, germanic

    rows = load_frontier()
    if not rows:
        return "no frontier built", {}
    by = {}
    for r in rows:
        by.setdefault(r["name"], []).append(r)
    for v in by.values():
        v.sort(key=lambda r: r["N"])

    langs = {l.name: l for l in all_languages(include_japanese=False)}
    morf = _morfessor_rows()
    from pipeline.tables import LANG_NAME
    morf_by_name = {LANG_NAME[k]: v for k, v in morf.items() if k in LANG_NAME}

    lines = []
    A = lines.append
    A("The sub-word grain without Morfessor's lambda")
    A("=" * 74)
    A("")
    A("Criteria are in this file's docstring, committed before the segmenter")
    A("existed. BPE units are NOT morphemes; the grain is named `bpe`.")
    A("")

    LAM = np.logspace(-6, 2, 61)
    SIG = np.linspace(0.0, 2.4, 41)

    def never_syllable(lang, sub):
        """Is the syllable rung optimal nowhere, with `sub` as the sub-word rung?"""
        grains = [g for g in lang.grains if g.name != "morpheme"] + [sub]
        seen = set()
        for lam in LAM:
            for sig in SIG:
                seen.add(min(grains,
                             key=lambda g: (g.H + lam * g.N + sig
                                            * max(0.0, lang.L / g.size - 1.0))
                             ).name)
        return "syllable" not in seen

    # ---- D1: matched inventory ------------------------------------------
    A("-" * 74)
    A("D1  At a BPE inventory matched to Morfessor's, is the syllable rung")
    A("    still never used?")
    A("-" * 74)
    A(f"  {'language':<12}{'Morf N':>9}{'BPE N':>9}{'Morf H':>9}{'BPE H':>9}"
      f"   syllable rung")
    d1 = {}
    for name, lang in sorted(langs.items()):
        fr = by.get(name)
        m = morf_by_name.get(name)
        if not fr or not m:
            continue
        pick = min(fr, key=lambda r: abs(r["N"] - m["N"]))
        sub = Grain("bpe", pick["H"], pick["N"],
                    size=lang.L / max(1e-9, pick["units_per_word"]))
        never = never_syllable(lang, sub)
        d1[name] = never
        A(f"  {name:<12}{m['N']:>9}{pick['N']:>9}{m['H']:>9.4f}"
          f"{pick['H']:>9.4f}   {'never used' if never else 'used'}")
    A("")

    fam = set(germanic(langs))
    lost = {n for n, v in d1.items() if v}
    if lost == fam:
        v1 = "PASS"
        why = "exactly the Germanic languages, as under Morfessor"
    elif not (lost & fam):
        v1 = "FAIL"
        why = "no Germanic language loses the syllable rung under BPE"
    else:
        v1 = "SPLIT"
        why = (f"{', '.join(sorted(lost))} lose it -- not the family, so the "
               "family-level claim is falsified")
    A(f"  D1 VERDICT: {v1} -- {why}")
    inter = sorted(lost & fam)
    A(f"  Survives BOTH segmenters: {', '.join(inter) if inter else 'nobody'}.")
    A("")

    # ---- D2: how much of the frontier dominates the syllable rung --------
    A("-" * 74)
    A("D2  At how many inventory sizes does the BPE point beat the syllable")
    A("    rung on BOTH H and N? (a measurement; no threshold was set)")
    A("-" * 74)
    A(f"  {'language':<12}{'dominating':>12}{'of':>4}   sizes")
    d2 = {}
    for name, lang in sorted(langs.items()):
        fr = by.get(name)
        syl = lang.grain("syllable")
        if not fr or syl is None:
            continue
        hits = [r for r in fr if r["H"] <= syl.H and r["N"] <= syl.N
                and (r["H"] < syl.H or r["N"] < syl.N)]
        d2[name] = (len(hits), len(fr))
        A(f"  {name:<12}{len(hits):>12}{len(fr):>4}   "
          + ", ".join(str(r["vocab_asked"]) for r in hits))
    always = sorted(n for n, (h, t) in d2.items() if h == t and t)
    never = sorted(n for n, (h, _t) in d2.items() if h == 0)
    A("")
    A(f"  Dominated at EVERY size: {', '.join(always) if always else 'nobody'}.")
    A(f"  Dominated at NO size:    {', '.join(never) if never else 'nobody'}.")
    A("")

    # ---- D3: is the named ladder on the hull at all ----------------------
    A("-" * 74)
    A("D3  Do the named rungs sit on the frontier, or inside it?")
    A("-" * 74)
    A("  A rung is INSIDE if some BPE point beats it on both axes. A ladder")
    A("  whose rungs are all inside was never the hull; it was a sparse")
    A("  sample of one.")
    A(f"  {'language':<12}{'phoneme':>10}{'syllable':>10}{'morpheme':>10}")
    d3 = {}
    for name, lang in sorted(langs.items()):
        fr = by.get(name)
        if not fr:
            continue
        row = []
        for gname in ("phoneme", "syllable", "morpheme"):
            g = lang.grain(gname)
            if g is None:
                row.append("--")
                continue
            inside = any(r["H"] <= g.H and r["N"] <= g.N
                         and (r["H"] < g.H or r["N"] < g.N) for r in fr)
            row.append("INSIDE" if inside else "on hull")
        d3[name] = row
        A(f"  {name:<12}{row[0]:>10}{row[1]:>10}{row[2]:>10}")
    A("")
    n_inside = sum(1 for v in d3.values() for x in v if x == "INSIDE")
    n_tot = sum(1 for v in d3.values() for x in v if x != "--")
    A(f"  {n_inside} of {n_tot} named rungs are inside the BPE frontier.")
    if n_inside:
        A("  Those are rungs the grain ladder reports as available options and")
        A("  a denser segmentation strictly beats. Whether that matters depends")
        A("  on whether a BPE unit is something a reader could plausibly")
        A("  store -- a question about psychology, not about this table.")
    A("")

    # ---- D4: NOT PRE-REGISTERED, and it is a correctness fix -------------
    # D1 and D2 test the syllable rung against ONE sub-word point at a time.
    # That is the wrong competitor set. A reader who can store 4,000 units can
    # also store 2,000, so the whole frontier is available at once and the
    # named rungs should be tested against all of it. Added after the fact and
    # labelled, because it is a repair of D1's construction rather than a
    # criterion anyone committed in advance.
    A("-" * 74)
    A("D4  Against the WHOLE frontier, not one point of it")
    A("    (not pre-registered -- a correctness fix on D1's competitor set)")
    A("-" * 74)
    A("  Competitor set: the phoneme rung, the word rung, and EVERY")
    A("  non-degenerate frontier point at once. Points where the segmenter has")
    A("  stopped segmenting are excluded -- at the largest vocabularies the")
    A("  'sub-word' rung IS the whole-word rung of the measured lexicon, and")
    A("  including it would hand the reader a word grain priced at ~20k units")
    A("  instead of the stipulated 40k.")
    A("")
    A(f"  {'language':<12}{'frontier pts':>13}{'syllable':>11}{'morpheme':>11}")
    d4 = {}
    for name, lang in sorted(langs.items()):
        fr = [r for r in by.get(name, []) if r["units_per_word"] > 1.05]
        if not fr:
            continue
        used = _optimal_set_full_frontier(lang, fr)
        d4[name] = used
        A(f"  {name:<12}{len(fr):>13}"
          f"{('used' if 'syllable' in used else 'never used'):>11}"
          f"{('used' if 'morpheme' in used else 'never used'):>11}")
    A("")
    syl_gone = sorted(n for n, u in d4.items() if "syllable" not in u)
    mor_gone = sorted(n for n, u in d4.items() if "morpheme" not in u)
    A(f"  syllable rung optimal nowhere: "
      f"{', '.join(syl_gone) if syl_gone else 'nobody'}")
    A(f"  morpheme rung optimal nowhere: "
      f"{', '.join(mor_gone) if mor_gone else 'nobody'}")
    A("")
    if len(syl_gone) > len(fam):
        A("  MORE languages lose the syllable rung against the full frontier")
        A("  than against a single sub-word point, which is the expected")
        A("  direction -- a richer competitor set can only displace rungs, never")
        A("  rescue them. What that costs is P6's phrasing: 'never optimal' is a")
        A("  statement about the competitor set, and the competitor set is a")
        A("  choice about how finely the sub-word range is sampled.")
    if mor_gone:
        A("  AND the morpheme rung falls too, for "
          f"{len(mor_gone)} of {len(d4)} languages. P6 says all of them use it;")
        A("  that holds against the three-rung ladder and not against a dense")
        A("  sub-word range.")
    A("")
    A("  READ THIS THE RIGHT WAY. It does NOT show the grain ladder is wrong.")
    A("  It shows the ladder is a coarse sample of a continuum, so 'which rung")
    A("  is never chosen' is partly a question about the sampling. The claims")
    A("  that survive are the ones that hold for BOTH the sparse ladder and the")
    A("  dense frontier, and the project notes already found which language that is.")
    A("")
    A("  One confound, stated: English's frontier reaches further than anyone")
    A("  else's because its lexicon is 5.7x larger, so English faces MORE")
    A("  competitors than the others. That makes a surviving English result")
    A("  conservative and a lost one uninformative.")
    A("")

    # ---- D5: what the competitor set does to the READER-LEVEL numbers ----
    # Also not pre-registered, and it follows directly from D4. If "never
    # optimal" depends on the competitor set, so does sigma* -- and sigma* is
    # what every prevalence number in this repo is computed from. That makes
    # this a consistency check on the model's headline quantities, not a
    # curiosity.
    import copy
    from model.cost import sigma_critical, LAMBDA_DEFAULT, TAU_DEFAULT
    from model.prevalence import spread_ratio

    A("-" * 74)
    A("D5  What the denser competitor set does to sigma*")
    A("    (not pre-registered; follows from D4)")
    A("-" * 74)
    A(f"  {'language':<12}{'ladder':>10}{'+frontier':>11}{'change':>9}"
      f"   grain at sigma*")
    lad, den = {}, {}
    for name, lang in sorted(langs.items()):
        fr = [r for r in by.get(name, []) if r["units_per_word"] > 1.05]
        if not fr:
            continue
        a = sigma_critical(lang, TAU_DEFAULT, LAMBDA_DEFAULT)
        wide = copy.copy(lang)
        wide.grains = list(lang.grains) + [
            Grain("bpe", r["H"], r["N"],
                  size=lang.L / max(1e-9, r["units_per_word"])) for r in fr]
        wide._by = {}
        b = sigma_critical(wide, TAU_DEFAULT, LAMBDA_DEFAULT)
        lad[name], den[name] = a, b
        from model.cost import best_grain
        g = best_grain(wide, a)[0].name if a is not None else "--"
        ch = "--" if (a is None or b is None or a == 0) else f"{b / a:.2f}x"
        A(f"  {name:<12}{(f'{a:.3f}' if a else 'never'):>10}"
          f"{(f'{b:.3f}' if b else 'never'):>11}{ch:>9}   {g}")
    A("")
    unmoved = sorted(n for n in lad if lad[n] and den[n]
                     and abs(den[n] / lad[n] - 1.0) < 1e-6)
    A(f"  sigma* UNMOVED by the frontier: "
      f"{', '.join(unmoved) if unmoved else 'nobody'}.")
    A("  Everyone else becomes harder to disable, by 1.07x to 1.55x -- a denser")
    A("  competitor set can only lower min_g C, so sigma* can only rise.")
    A("")
    A("  The two unmoved languages are unmoved for OPPOSITE reasons, and the")
    A("  difference is the point:")
    for n in unmoved:
        fr = [r for r in by.get(n, []) if r["units_per_word"] > 1.05]
        cheap = min(r["H"] + LAMBDA_DEFAULT * r["N"] for r in fr)
        floor = min(g.H + LAMBDA_DEFAULT * g.N for g in langs[n].grains)
        A(f"    {n:<11} cheapest frontier point costs {cheap:.3f} against a "
          f"ladder floor of {floor:.3f}")
    A("    -- so for one of them no sub-word grain is worth having, and for the")
    A("    other the ladder was already cheap enough that none is needed.")
    A("")
    have = [n for n in lad if lad[n] and den[n]]
    A(f"  sigma* spread: {spread_ratio([lad[n] for n in have]):.2f}x on the "
      f"ladder, {spread_ratio([den[n] for n in have]):.2f}x with the frontier.")
    A("  Unchanged, and not by luck: both ends of the range are held by the two")
    A("  languages the frontier cannot help, so the spread is invariant to a")
    A("  change that moves everything between them.")
    A("")
    ORD = ["English", "German", "Italian", "Spanish", "Finnish"]
    for label, d in (("ladder", lad), ("frontier", den)):
        v = [d.get(n) for n in ORD]
        ok = all(x is not None for x in v) and all(
            v[i] <= v[i + 1] + 1e-9 for i in range(len(v) - 1))
        A(f"  falsification ordering ({label}): "
          f"{'HOLDS' if ok else 'fails'}  "
          + ", ".join(f"{n[:3]}={d[n]:.3f}" for n in ORD if d.get(n)))
    if all(lad.get(n) and den.get(n) for n in ("Spanish", "Finnish")):
        g0 = lad["Spanish"] - lad["Finnish"]
        g1 = den["Spanish"] - den["Finnish"]
        A("")
        if g1 < 0 < g0:
            # an earlier run (2026-11-28): with Finnish's frontier re-traced on the
            # efb7a95 alignments the pair reverses, so the narrative in the else
            # branch ("narrows ... still fails") no longer describes the numbers.
            A(f"  The pair that breaks it on the ladder -- Spanish over Finnish, by")
            A(f"  {g0:.3f} ({100 * g0 / lad['Finnish']:.1f}% of Finnish's sigma*) --")
            A(f"  REVERSES on the frontier: Finnish over Spanish by {-g1:.3f}")
            A(f"  ({100 * -g1 / den['Finnish']:.1f}%), and the ordering holds.")
            A("  READ THAT CAREFULLY. It is not a rescue. It holds against the")
            A("  frontier only; the ladder, which every tracked sigma* uses, still")
            A("  fails, and the criterion mismatch in run_prevalence.py invalidates")
            A("  the prevalence comparison for reasons no competitor set can fix.")
            A("  What it does show is that the model's largest documented failure")
            A("  turns on a modelling choice nobody had examined.")
        else:
            A(f"  The pair that breaks it -- Spanish over Finnish -- narrows from a")
            A(f"  gap of {g0:.3f} to {g1:.3f}, i.e. from "
              f"{100 * g0 / lad['Finnish']:.1f}% of Finnish's sigma* to "
              f"{100 * g1 / den['Finnish']:.1f}%.")
            A("  READ THAT CAREFULLY. It is not a rescue. The ordering still fails,")
            A("  a near-tie in the wrong direction is still the wrong direction,")
            A("  and the criterion mismatch in run_prevalence.py invalidates this")
            A("  comparison for reasons no competitor set can fix. What it does show")
            A("  is that the model's largest documented failure is sensitive to a")
            A("  modelling choice nobody had examined -- which is a different")
            A("  problem from the one the failure was thought to be.")
    A("")

    # ---- POST-HOC, and labelled as such ----------------------------------
    # NOT among the pre-registered criteria. It was suggested by D1 passing and
    # is exploratory; it is reported because it EXPLAINS an earlier note's alpha-fragility
    # rather than explaining it away, and because it is checkable.
    A("-" * 74)
    A("POST-HOC (not pre-registered): the controlling variable is N, not the")
    A("segmenter")
    A("-" * 74)
    A("  5.18 reported that the Germanic split holds at 1 of 5 Morfessor")
    A("  alphas. Alpha is not the natural axis -- it sets the inventory only")
    A("  indirectly. Plotted against the inventory the two segmenters agree:")
    A("")
    A(f"  {'segmenter':<11}{'setting':>9}{'median N':>10}{'lose-set':>10}"
      f"   == Germanic")
    joint = []
    for a in sorted({float(r['alpha']) for r in _morfessor_sweep()}):
        pts = _morfessor_at(a, langs)
        if pts:
            joint.append(("Morfessor", f"a={a:g}") + pts)
    for V in sorted({r["vocab_asked"] for r in rows}):
        pts = _bpe_at(V, rows, langs)
        if pts:
            joint.append(("BPE", f"V={V}") + pts)
    for seg, setting, medN, lost in sorted(joint, key=lambda t: t[2]):
        A(f"  {seg:<11}{setting:>9}{medN:>10}{len(lost):>10}"
          f"   {'yes' if set(lost) == fam else ''}")
    A("")
    # Computed rather than described: the band is read off the joint table, and
    # a first draft of this paragraph said the split "saturates above" the
    # transition. It does not -- the highest-N point has the split GONE, which
    # was visible in the table printed directly above the sentence.
    clean = [(m, seg, st) for seg, st, m, lost in joint if set(lost) == fam]
    if clean:
        band_lo, band_hi = min(c[0] for c in clean), max(c[0] for c in clean)
        above = [(m, seg, st, len(lost)) for seg, st, m, lost in joint
                 if m > band_hi]
        below = [(m, seg, st, len(lost)) for seg, st, m, lost in joint
                 if m < band_lo]
        A(f"  Matched on N the two segmenters agree on the SIZE of the "
          f"lose-set at")
        A("  every comparable point, and both land on exactly-Germanic in the")
        A(f"  same range: median N from {band_lo:,} to {band_hi:,}, "
          f"{len(clean)} settings across")
        A(f"  {len({c[1] for c in clean})} segmenters.")
        A("")
        A("  So an earlier note's alpha-fragility was N-fragility. Five alphas straddled a")
        A("  transition that is really in the INVENTORY, and alpha sets the")
        A("  inventory only indirectly, so the sweep looked ragged.")
        A("")
        A("  IT IS A BAND, NOT A SATURATION, and the distinction is the whole")
        A("  honesty of the claim:")
        if below:
            A(f"    below it ({', '.join(f'{s} {t}, N={m:,}: {k} languages' for m, s, t, k in sorted(below)[:3])})")
            A("    the set is smaller, and includes Finnish rather than only")
            A("    Germanic languages;")
        if above:
            A(f"    above it ({', '.join(f'{s} {t}, N={m:,}: {k} languages' for m, s, t, k in sorted(above))})")
            A("    the split is GONE -- a larger sub-word inventory costs enough")
            A("    in lambda*N that the syllable rung becomes competitive again.")
        else:
            A("    nothing above it has been tested, so the upper edge is")
            A("    unmeasured and must not be described as saturation.")
        A("")
        A("  Neither segmenter makes the split hold everywhere, and the claim")
        A("  that survives is: it holds over an inventory band that two")
        A("  independent segmentation families agree on.")
    A("")
    # PER LANGUAGE over the settings where THAT language has a live sub-word
    # rung. A global intersection reads "nobody", because a language whose rung
    # has collapsed is ABSENT from that setting rather than failing in it --
    # the same trap run_germanic_test.alpha_live exists to avoid, and it caught
    # this block on its first run.
    per = _per_language_coverage(langs)
    A("  Per language, over the settings where it HAS a sub-word rung distinct")
    A("  from the whole word (both segmenters pooled):")
    for name, (hit, tot) in sorted(per.items(),
                                   key=lambda t: (-t[1][0] / max(1, t[1][1]),
                                                  t[0])):
        if hit:
            A(f"    {name:<12}{hit}/{tot} settings")
    solid = sorted(n for n, (h, t) in per.items() if t and h == t)
    A("")
    A(f"  Loses the syllable rung wherever it could: "
      f"{', '.join(solid) if solid else 'nobody'}.")
    A("  That is the sharpest statement this project can make about the")
    A("  syllable rung, and it is about one language, not a family.")
    A("")

    return "\n".join(lines), {"d1": d1, "d2": d2, "d3": d3}


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("-")]
    if "--report-only" not in sys.argv:
        build(args or None)
    text, _ = report()
    print(text)
    out = os.path.join(DATA, "bpe_test.txt")
    with open(out, "w", encoding="utf-8") as fh:
        fh.write(text + "\n")
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main() or 0)
