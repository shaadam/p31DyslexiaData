"""
Canonical values for figures that appear in more than one piece of prose.

NAMED `canonical`, NOT `numbers`. It was `pipeline/numbers.py` for one commit,
which SHADOWED THE STDLIB `numbers` MODULE: running `python3 pipeline/<any
driver>.py` puts `pipeline/` at `sys.path[0]`, and Morfessor does
`import numbers`. That silently broke run_morphs, run_control, run_bpe and
run_germanic_test -- every driver that segments. It survived the commit because
`tests/test_pipeline.py` runs with `tests/` at `sys.path[0]`, so the suite could
not see it, and nothing else run that day touched a segmenter.

    from pipeline.numbers import VALUES
    VALUES["schmalz.ratio.de"]()   -> "1.41"

WHY THIS EXISTS, AND WHY IT IS NOT "EVERY NUMBER IN THE MANUSCRIPT". Twelve
stale captions have been found by hand, one at a time. The obvious fix -- move
every quoted figure into a generated include -- was measured before it was
built: 964 numeric figures across the manuscript and the three pieces, of which
**536 sit in dated 5.x narrative that must NOT be regenerated.** Rewriting "5.13
measured X, then the parse fix moved it to Y" would destroy the record that
makes this project auditable. The live surface -- sections 0, 6, 7, 8 plus the
pieces' claim tables and blocking gaps -- is 76 figures.

Then a second measurement changed the shape again. Of section 6's 29 matches,
sixteen are section references and dates, and **seven of the remainder are one
quantity**: the Schmalz ratios, which went stale in FOUR separate places in a
single week (section 6, an earlier note's table, the project notes, and the project notes retirement
note). Drift is not spread evenly over the prose. It is concentrated in a small
number of quantities that get quoted repeatedly, and it is those that need a
single source.

So this is a registry of canonical quantities, not a span for every digit.

HOW A VALUE GETS IN HERE. It must be (a) computed from a tracked artefact, not
from memory, (b) quoted in at least two places, or in one place that has already
gone stale once, and (c) formatted here rather than at the call site, so every
quotation of it is character-identical.

WHAT MUST NEVER GO IN HERE. Published values from other people's papers --
Lyytinen's "100% in both directions", Schmalz's own column -- are THEIRS. They
do not move when our pipeline moves, and generating them would blur exactly the
computed/sourced line rule 2 exists to protect. Their values are quoted by hand
and cited.
"""
import os
import re

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
DATA = os.path.join(ROOT, "data")

_CACHE = {}


def _read(name):
    path = os.path.join(DATA, name)
    if name not in _CACHE:
        if not os.path.exists(path):
            raise FileNotFoundError(
                f"{name} is missing; run the driver that writes it. A number "
                "registry that silently falls back to a default is worse than "
                "no registry.")
        _CACHE[name] = open(path, encoding="utf-8").read()
    return _CACHE[name]


LOGS = os.path.join(ROOT, "verification", "logs")


def _read_log(name):
    """
    One of the one-off verification logs in `verification/logs/`, which is where
    a proof lives rather than a pipeline artefact.

    WHY A SECOND READER RATHER THAN COPYING THE LOG INTO data/. A file in
    `data/` is a pipeline OUTPUT: a driver rewrites it, so quoting it means
    quoting whatever the pipeline last computed. A certificate is not that. It
    is a dated proof, run once, and copying it into `data/` would put a second
    copy of a proof under a directory whose whole contract is that it gets
    overwritten. So the registry reads the proof where the proof is, and fails
    just as loudly when it is absent.
    """
    path = os.path.join(LOGS, name)
    key = f"logs/{name}"
    if key not in _CACHE:
        if not os.path.exists(path):
            raise FileNotFoundError(
                f"verification/logs/{name} is missing; re-run the verification "
                "script that writes it. Same rule as _read: a registry that "
                "falls back to a default is worse than no registry.")
        _CACHE[key] = open(path, encoding="utf-8").read()
    return _CACHE[key]


# --- Schmalz monosyllabic-matched ratios -------------------------------------
# The step-2 table of data/schmalz_comparison.txt: our monosyllabic H over
# theirs, per language. Quoted in five places and stale in four of them once.
_SCHMALZ_NAMES = {"en": "English", "de": "German", "nl": "Dutch",
                  "fr": "French", "da": "Danish", "sv": "Swedish",
                  "no": "Norwegian"}


def _schmalz_ratio(code):
    name = _SCHMALZ_NAMES[code]
    text = _read("schmalz_comparison.txt")
    step2 = text.split("Step 2: our lexicons restricted")[-1]
    m = re.search(rf"^\s+{name}\s+[\d.]+\s+[\d.]+\s+[\d.]+\s+[\d.]+\s+[\d.]+\s+"
                  rf"([\d.]+)\s", step2, re.M)
    if not m:
        raise ValueError(f"no monosyllabic row for {name} in "
                         "schmalz_comparison.txt -- format changed")
    return f"{float(m.group(1)):.2f}"


# --- P7 zero-assembly ceilings ----------------------------------------------
# Computed from the model rather than an artefact, because they are a property
# of the cost function at the adopted parameters, not a pipeline output.
def _p7_ceiling(which):
    from model import cost, languages
    lam, tau = cost.LAMBDA_DEFAULT, cost.TAU_DEFAULT
    out = {}
    for lang in languages.all_languages():
        zero = [g for g in lang.grains
                if cost.assembly_penalty(g.size, lang.L) <= 0.0]
        if not zero:
            continue
        best = min(zero, key=lambda g: g.H + lam * g.N)
        out[lang.name] = best.H + lam * best.N
    alpha = {v for k, v in out.items() if k != "Japanese"}
    if which == "alphabetic":
        if len(alpha) != 1:
            raise ValueError(
                f"the alphabetic ceiling is no longer a single value: {alpha}. "
                "That was the whole point of the claim quoting it -- fix the "
                "prose, do not widen this function.")
        return f"{alpha.pop():.6f}"
    return f"{out['Japanese']:.6f}"


# --- the duality split of P6's lose-set --------------------------------------
# Six counts from data/duality_gap.txt. In the registry from the day they were
# measured rather than after they went stale, because they are exactly the shape
# the Schmalz ratios turned out to have: one measurement quoted in several
# places (5.38, 03_model's claim table, theory.py's printed P6 block) where a
# rerun on a changed table would move all of them at once.
def _duality(region, kind):
    text = _read("duality_gap.txt")
    head = ("LADDER (phoneme" if region == "ladder"
            else "DENSE BPE FRONTIER")
    if head not in text:
        raise ValueError(f"no {region} section in duality_gap.txt -- "
                         "format changed")
    block = text.split(head)[-1]
    m = re.search(r"totals over (\d+) grain-language pairs: (\d+) used, "
                  r"(\d+) shadowed, (\d+) box-excluded, (\d+) dominated", block)
    if not m:
        raise ValueError(f"no totals line in the {region} section of "
                         "duality_gap.txt -- format changed")
    tot, used, shad, box, dom = (int(x) for x in m.groups())
    vals = {"total": tot, "used": used, "shadowed": shad,
            "boxonly": box, "dominated": dom, "never": tot - used}
    return str(vals[kind])


# --- the quotable ordering set ------------------------------------------------
# From data/ordering_stability.txt. In the registry on entry rather than after
# going stale, for the same reason the duality counts were: blocking gap 0 tells
# the manuscript to quote orderings instead of values, so these counts are the
# scope of what piece 3 is allowed to say, and they are quoted in the draft, in
# the project notes's gap 0, and in TODO. A rerun on a changed entropy table moves all
# of them at once.
def _ordering(kind):
    text = _read("ordering_stability.txt")
    if "BOTH" not in text:
        raise ValueError("no BOTH section in ordering_stability.txt -- "
                         "format changed")
    if kind == "bsweep_unstable":
        # First occurrence, not last: the phrase recurs in the prose verdict
        # below ("run_tau_invariance's B sweep is the WEAKER"), and splitting
        # on the last one lands past the counts entirely.
        parts = text.split("  B sweep ")
        if len(parts) < 2:
            raise ValueError("no B-sweep block in ordering_stability.txt -- "
                             "format changed")
        block = parts[1].split("BOTH")[0]
    else:
        block = text.split("BOTH")[-1]
    m = re.search(r"stable pairs: (\d+) of (\d+)", block)
    if not m:
        raise ValueError(f"no stable-pairs line for {kind} in "
                         "ordering_stability.txt -- format changed")
    stable, total = int(m.group(1)), int(m.group(2))
    vals = {"stable": stable, "total": total, "unstable": total - stable,
            "bsweep_unstable": total - stable}
    return str(vals[kind])


def _ordering_quotable(kind):
    """
    The count that survives EVERY freedom, including the joint (tau, lambda)
    sweep. This is what the manuscript may quote.

    WHY IT IS A SEPARATE ENTRY. `ordering.stable` reads the BOTH block, which is
    the one-at-a-time sweeps -- true about those sweeps, and 47. an earlier note's joint
    sweep kills nine of those and revives three, so the set surviving every
    freedom is the intersection, 38. Until 2026-08-08 the draft quoted 47
    through a span that run_numbers.py --check called clean, because the span
    DID match its artefact; the artefact simply predated the joint sweep. A
    consistency check between prose and artefact cannot notice that the artefact
    has been superseded, which is why the newer number gets its own key rather
    than silently replacing the older one.
    """
    text = _read("ordering_stability.txt")
    m = re.search(r"QUOTABLE ORDERINGS \(surviving every freedom\): "
                  r"(\d+) of (\d+)", text)
    if not m:
        raise ValueError("no QUOTABLE ORDERINGS line in "
                         "ordering_stability.txt -- format changed, or the "
                         "joint sweep did not run")
    q, total = int(m.group(1)), int(m.group(2))
    return str({"quotable": q, "quotable_total": total,
                "notquotable": total - q}[kind])


# --- the CERTIFIED quotable count, added 2026-09-25 --------------------------
#
# A THIRD KEY FOR THE SAME QUANTITY, FOR THE REASON `_ordering_quotable`'s
# docstring gives ABOVE. `ordering.stable` is 47 and true of the one-at-a-time
# sweeps. `ordering.quotable` is 38 and true of the joint GRID sweep. Neither is
# retired, because each remains the right number for the sentence that describes
# its own sweep. This key is the count that survives an EXACT certificate over
# the continuum rather than a lattice of 25 sampled cells -- 36 -- and it gets
# its own name for the third time rather than overwriting 38, which would leave
# the section's grid paragraph quoting a certificate figure as if the grid had
# produced it.
#
# WHAT MAKES THE 38 AND THE 36 DIFFERENT SETS AND NOT JUST DIFFERENT COUNTS.
# The certificate's count on the (tau, lambda) axis ALONE is also 38, by
# coincidence, so comparing counts would have concluded "the certificate
# confirms the manuscript". The certificate therefore diffs the SETS: two pairs
# in the driver's quotable set -- Danish/Dutch and Portuguese/Swedish -- hold
# their sign at every sampled cell and reverse strictly inside one of them, and
# nothing is certified that the driver missed. Hence the subset guard below: if
# the certificate ever certifies a pair the driver's grid called unstable, the
# containment argument (C3 in that file) has broken and no count here is
# quotable until someone reads why.
def _ordering_certified(kind):
    text = _read_log("p31_ordering_certificate_2026-09-25.txt")
    pats = {
        "certified_quotable":
            r"CERTIFIED QUOTABLE ORDERINGS \(box AND B AND acquisition fork\): "
            r"(\d+) of (\d+)",
        "certified_quotable_total":
            r"CERTIFIED QUOTABLE ORDERINGS \(box AND B AND acquisition fork\): "
            r"(\d+) of (\d+)",
        "certified_notquotable":
            r"CERTIFIED QUOTABLE ORDERINGS \(box AND B AND acquisition fork\): "
            r"(\d+) of (\d+)",
        "certified_wedge":
            r"CERTIFIED QUOTABLE ORDERINGS ON THE WEDGE: (\d+) of (\d+)",
        "certified_refuted":
            r"DRIVER QUOTABLE PAIRS REFUTED BY THE CERTIFICATE: (\d+)",
    }
    if kind == "certified_refuted_pairs":
        m = re.search(r"REFUTED PAIR NAMES: (.+)", text)
        if not m:
            raise ValueError("no REFUTED PAIR NAMES line in the ordering "
                             "certificate log -- its machine-readable block "
                             "changed, so the prose naming those pairs cannot "
                             "be regenerated and must not be served stale")
        pairs = [p.strip() for p in m.group(1).split(";") if p.strip()]
        if len(pairs) == 1:
            return pairs[0]
        return ", ".join(pairs[:-1]) + (" and " if len(pairs) == 2
                                        else ", and ") + pairs[-1]
    m = re.search(pats[kind], text)
    if not m:
        raise ValueError(
            f"no machine-readable line for '{kind}' in the ordering certificate "
            "log -- the block's labels changed, or the certificate did not run")
    sub = re.search(r"CERTIFIED QUOTABLE BUT NOT IN THE DRIVER'S SET: (\d+)",
                    text)
    if not sub or int(sub.group(1)) != 0:
        raise ValueError(
            "the ordering certificate no longer certifies a SUBSET of the "
            "driver's grid-stable set. The grid's cells are points of the "
            "certified region, so that containment cannot fail by accident -- "
            "read the certificate before quoting any count from it.")
    q, total = int(m.group(1)), int(m.group(2) if m.lastindex == 2 else 0)
    return str({"certified_quotable": q,
                "certified_quotable_total": total,
                "certified_notquotable": total - q,
                "certified_wedge": q,
                "certified_refuted": q}[kind])


VALUES = {f"schmalz.ratio.{c}": (lambda c=c: _schmalz_ratio(c))
          for c in _SCHMALZ_NAMES}
for _k in ("stable", "total", "unstable", "bsweep_unstable"):
    VALUES[f"ordering.{_k}"] = (lambda k=_k: _ordering(k))
for _k in ("quotable", "quotable_total", "notquotable"):
    VALUES[f"ordering.{_k}"] = (lambda k=_k: _ordering_quotable(k))
for _k in ("certified_quotable", "certified_quotable_total",
           "certified_notquotable", "certified_wedge", "certified_refuted",
           "certified_refuted_pairs"):
    VALUES[f"ordering.{_k}"] = (lambda k=_k: _ordering_certified(k))
for _r in ("ladder", "frontier"):
    # No hyphens: run_numbers.SPAN keys are [A-Za-z0-9_.]+ only.
    for _k in ("never", "shadowed", "dominated", "boxonly"):
        VALUES[f"duality.{_r}.{_k}"] = (
            lambda r=_r, k=_k: _duality(r, k))


# --- the SIZE of the duality gap, not just which grains have one --------------
# ADDED 2026-09-24. Paper 3 §5 named the convexification gap as a computable
# quantity and then said "we quote no magnitude rather than one nobody has
# produced" -- correct at the time. pipeline/run_convexification_gap.py produces
# them, and they come in here rather than into the prose because this is exactly
# the shape the crossover was in before 2026-08-08: five numbers, quoted in one
# place, with a driver that can be rerun and a table underneath that moves.
def _gap(key):
    """
    One value from data/convexification_gap.txt.

    `key` is a summary name (MIN, MAX, MIN_SHARE, MAX_SHARE, SPREAD,
    CERT_MAX_GRAINS) or a per-grain short key (en.morpheme, en.bpe355,
    en.bpe392, hu.bpe344, es.syllable).
    """
    text = _read("convexification_gap.txt")
    if "." in key:
        m = re.search(rf"^GAP {re.escape(key)}: ([0-9.]+)$", text, re.M)
    else:
        m = re.search(rf"^GAP_{key}: ([0-9.]+)$", text, re.M)
    if not m:
        raise ValueError(f"no gap value '{key}' in convexification_gap.txt -- "
                         "format changed, or the driver did not run")
    if not re.search(r"^CONTROL SEPARATES THE TWO CLASSES: True$", text, re.M):
        raise ValueError("convexification_gap.txt's two-sided control did NOT "
                         "separate the classes -- the magnitudes are not "
                         "quotable and must not be served from here")
    return m.group(1)


for _k in ("MIN", "MAX", "MIN_SHARE", "MAX_SHARE", "SPREAD",
           "en.morpheme", "en.bpe355", "en.bpe392", "hu.bpe344", "es.syllable"):
    VALUES[f"gap.{_k.lower()}"] = (lambda k=_k: _gap(k))
# --- piece 2's main results table --------------------------------------------
# ADDED 2026-08-08, after the table was found STALE in three of its five
# languages. It carried German H 0.634 / N 143 against a live 0.6044 / 174,
# Italian 0.437 / 169 against 0.4318 / 182, and Spanish 0.319 against 0.3233.
#
# WHY IT WENT WRONG AND STAYED WRONG. Piece 2 had NO spans at all -- 0 of the
# ~78 numeric tokens in it were registry-backed -- so `run_numbers.py --check`
# reported a clean repo while the paper's central results table, the one the
# abstract quotes, disagreed with the entropy table it is supposed to report.
# The check covered 17 numbers in one draft out of ~211 across three.
#
# These read model.languages, which reads data/entropy_table.tsv, so a rerun of
# the entropy pipeline moves the manuscript with it.
# Piece 2's table is these five; piece 3's is all twelve. One list, so a new
# language reaches both manuscripts at once.
_TABLE_LANGS = ("English", "German", "Italian", "Spanish", "Finnish",
                "Portuguese", "Danish", "Norwegian", "Dutch", "French",
                "Swedish", "Hungarian")
# The five with a syllable row quoted in piece 2's control table.
_CONTROL_LANGS = ("English", "German", "Italian", "Spanish", "Finnish")


def _entropy_cell(lang_name, grain_name, field):
    from model import languages
    lang = [l for l in languages.all_languages() if l.name == lang_name]
    if not lang:
        raise ValueError(f"{lang_name} is not in all_languages() -- the table "
                         "in the project notes quotes it")
    g = [x for x in lang[0].grains if x.name == grain_name]
    if not g:
        raise ValueError(f"{lang_name} has no {grain_name} grain")
    if field == "H":
        return f"{g[0].H:.3f}"
    if field == "H4":
        # Piece 3's table quotes four decimals where piece 2 quotes three.
        # Two fields rather than one rounding rule, so neither manuscript's
        # precision is silently changed by the other's.
        return f"{g[0].H:.4f}"
    return f"{g[0].N:,}"


def _entropy_chunks(lang_name, grain_name):
    """
    Units per word at a grain, from data/entropy_table.tsv's `mean_chunks`.

    Read from the TABLE and not from a Language object, because units-per-word
    is a measured property of the alignment rather than of the grain: the
    Language carries `size`, which is a per-unit width, and dividing L by it
    would REDERIVE this number by a different route and quietly disagree in the
    last digit. The column exists; use it.

    Added 2026-08-09 to close the syll/word column, which was the last
    unprotected cell in piece 2's central table after 5.70 spanned the rest.
    """
    text = _read("entropy_table.tsv")
    for line in text.split("\n"):
        f = line.split("\t")
        if len(f) >= 8 and f[1] == lang_name and f[2] == grain_name:
            return f"{float(f[7]):.2f}"
    raise ValueError(f"no {grain_name} row for {lang_name} in "
                     "entropy_table.tsv")


def _control_cell(lang_name, field):
    """A cell of the matched-lexicon control table, from lexicon_size_control.tsv.

    Piece 2's control table quoted the FULL-lexicon N in its 'matched' column
    for four of five languages, which is right only where used == available.
    German's matched N is 6,357 and the draft said 6,180. Registry-backed from
    2026-08-08 for the same reason as the results table -- see 5.70.
    """
    text = _read("lexicon_size_control.tsv")
    for line in text.split("\n"):
        f = line.split("\t")
        if len(f) >= 7 and f[1] == lang_name and f[2] == "syllable":
            vals = {"N": f"{int(f[4]):,}", "H": f"{float(f[3]):.3f}",
                    "used": f"{int(f[5]):,}", "avail": f"{int(f[6]):,}"}
            return vals[field]
    raise ValueError(f"no syllable row for {lang_name} in "
                     "lexicon_size_control.tsv")


for _ln in _CONTROL_LANGS:
    for _fd in ("N", "H"):
        VALUES[f"ctl.{_ln.lower()}.{_fd}"] = (
            lambda ln=_ln, fd=_fd: _control_cell(ln, fd))

# --- section 3.3's corpus-sensitivity paragraph ------------------------------
# ADDED 2026-10-07, because every number in that paragraph was loose prose and one of them
# was the wrong quantity: it said corpus size "reproduces 59% of the effect" where the gap falls
# 52.4%, 59% being the syllable-grain shift as a share of the gap, which is a different thing. The
# guard reads tagged spans and nothing else, so an untagged number in prose is exactly as fragile
# as it was before any of this existed -- the failure this project has now met in two papers.
def _sensitivity(field):
    """English's corpus sensitivity at the two grains, and what matching does to the §3.2 gap.

    Computed from the two canonical tables and nothing else: data/entropy_table.tsv is the full
    lexicon and data/lexicon_size_control.tsv is the same pipeline at a matched 20,000 words.

    THE PREMISE IS CHECKED BEFORE ANY VALUE IS SERVED. The paragraph's whole argument is that
    English is the only language whose lexicon exceeds the cap, so it is the only row matching can
    move. If that stops being true the numbers stop meaning what the prose says they mean, and this
    raises rather than serving them.
    """
    full = {(r.split("\t")[0], r.split("\t")[2]): r.split("\t")
            for r in _read("entropy_table.tsv").split("\n")
            if len(r.split("\t")) >= 4 and r.split("\t")[0] != "lang"}
    ctl = {(r.split("\t")[0], r.split("\t")[2]): r.split("\t")
           for r in _read("lexicon_size_control.tsv").split("\n")
           if len(r.split("\t")) >= 7 and r.split("\t")[0] != "lang"}
    capped = sorted({k[0] for k, f in ctl.items() if int(f[6]) > int(f[5])})
    if capped != ["en"]:
        raise ValueError("section 3.3 says English is the only lexicon over the cap; the control "
                         "table now says %r, so these figures are not quotable" % (capped,))
    H = lambda t, g: float((full if t == "full" else ctl)[("en", g)][3])
    d_ph, d_sy = H("full", "phoneme") - H("ctl", "phoneme"), H("full", "syllable") - H("ctl", "syllable")
    gap_f = H("full", "syllable") - H("full", "phoneme")
    gap_m = H("ctl", "syllable") - H("ctl", "phoneme")
    out = {
        "shift.phoneme.bits": "%.3f" % d_ph,
        "shift.phoneme.pct": "%.1f" % (100 * d_ph / H("full", "phoneme")),
        "shift.syllable.bits": "%.3f" % d_sy,
        "shift.syllable.pct": "%.1f" % (100 * d_sy / H("full", "syllable")),
        "sens.bits": "%.1f" % (d_sy / d_ph),
        "sens.relative": "%.1f" % ((d_sy / H("full", "syllable")) / (d_ph / H("full", "phoneme"))),
        "gap.full": "%.3f" % gap_f,
        "gap.matched": "%.3f" % gap_m,
        "gap.share": "%.0f" % (100 * (gap_f - gap_m) / gap_f),
        "gap.survives": "%.0f" % (100 * gap_m / gap_f),
    }
    return out[field]


for _fd in ("shift.phoneme.bits", "shift.phoneme.pct", "shift.syllable.bits",
            "shift.syllable.pct", "sens.bits", "sens.relative",
            "gap.full", "gap.matched", "gap.share", "gap.survives"):
    VALUES["sens.en." + _fd] = (lambda fd=_fd: _sensitivity(fd))


for _ln in _TABLE_LANGS:
    for _gn in ("phoneme", "syllable"):
        for _fd in ("H", "H4", "N"):
            VALUES[f"tab.{_ln.lower()}.{_gn}.{_fd}"] = (
                lambda ln=_ln, gn=_gn, fd=_fd: _entropy_cell(ln, gn, fd))
        VALUES[f"tab.{_ln.lower()}.{_gn}.chunks"] = (
            lambda ln=_ln, gn=_gn: _entropy_chunks(ln, gn))


def _pt_en_crossover():
    """
    The lambda at which Portuguese and English swap which is "deeper" once N is
    priced. Piece 3's P5 counterexample turns on it, and it was hardcoded as
    1.5637e-04 until 2026-08-08 -- correct then and unprotected, so a rerun of
    the entropy table would have moved the languages and left the number.
    """
    from model import languages
    L = {l.name: l for l in languages.all_languages()}
    pt = [g for g in L["Portuguese"].grains if g.name == "phoneme"][0]
    en = [g for g in L["English"].grains if g.name == "phoneme"][0]
    if pt.N == en.N:
        raise ValueError("Portuguese and English have equal phoneme N -- there "
                         "is no crossover to quote")
    return f"{(en.H - pt.H) / (pt.N - en.N):.4e}"


# --- the item-level test ------------------------------------------------------
# Added 2026-08-09. Piece 3 quoted these six figures in prose over no
# artefact. All six verified by a live rerun and persisted to
# data/item_level.tsv, which is a CACHE -- run_lexicon.py takes minutes per
# language, so recomputing here would make the drift check unusable. That makes
# this file the shape 5.69 warned about, and its own header says so.
def _item(lang, field):
    text = _read("item_level.tsv")
    for line in text.split("\n"):
        if line.startswith("#") or not line.strip():
            continue
        f = line.split("\t")
        if f[0] == lang:
            return {"d": f"{float(f[1]):.4f}", "n": f"{int(f[2]):,}"}[field]
    raise ValueError(f"no {lang!r} row in item_level.tsv")


for _l in ("en", "nl", "fr"):
    for _f in ("d", "n"):
        VALUES[f"item.{_l}.{_f}"] = (lambda l=_l, f=_f: _item(l, f))


# --- piece 1's Lindgren table -------------------------------------------------
# Added 2026-08-08. Piece 1 had ZERO registry spans; its central table and the
# three derived ratios were prose over no artefact, the same shape as P4's
# figures. The percentages are LITERATURE values, hand-transcribed and
# verified against the PDF in 5.57 -- they cannot drift from the pipeline
# because they do not come from it. What CAN drift is the arithmetic: the
# ratios are derived, and a correction to a transcribed cell would leave them
# stale. So the rates read the transcription and the ratios are recomputed.
_LINDGREN_ROWS = ("poor_readers", "dyslexia_1", "dyslexia_2", "dyslexia_3")


def _lindgren(row, field):
    text = _read("lindgren_table1.tsv")
    for line in text.split("\n"):
        if line.startswith("#") or not line.strip():
            continue
        f = line.split("\t")
        if f[0] == row:
            it, us = float(f[1]), float(f[2])
            if field == "it":
                return f"{it:g}"
            if field == "us":
                return f"{us:g}"
            if it == 0:
                raise ValueError(f"{row}: Italian rate is zero, no ratio")
            return f"{us / it:.2f}"
    raise ValueError(f"no row {row!r} in lindgren_table1.tsv")


for _r in _LINDGREN_ROWS:
    for _f in ("it", "us", "ratio"):
        VALUES[f"lindgren.{_r}.{_f}"] = (
            lambda r=_r, f=_f: _lindgren(r, f))


def _p4(kind):
    """
    P4's rank-reversal counts, recomputed live from model.theory.

    Piece 3 quoted 51,480 / 0 / 6,091 / 11.8% in prose. All four verified
    against a live run on 2026-08-08 -- and none of them appeared in ANY tracked
    artefact, so there was nothing for the drift check to compare them to even in
    principle. Registry-backed from here.
    """
    from model.theory import check_p4_rank_reversal
    r = check_p4_rank_reversal()
    return {"tested": f"{r['tested']:,}",
            "layer1": f"{r['layer1']:,}",
            "layer2": f"{r['layer2']:,}",
            "rate": f"{100 * r['rate']:.1f}",
            # the tie decomposition, added 2026-09-08 with 5.94. The bare rate
            # divides its numerator by a denominator a third of which cannot
            # contribute to it, so the caveat quotes these rather than repeating
            # the rate with a hedge attached.
            "informative": f"{r['informative']:,}",
            "collapse": f"{r['collapse']:,}",
            "both_tied": f"{r['both_tied']:,}",
            "violation": f"{r['violation']:,}",
            "rate_informative": f"{100 * r['rate_informative']:.1f}",
            "violation_rate": f"{100 * r['violation_rate']:.1f}",
            "readers": f"{r['readers']:,}",
            "atom_max": f"{r['atom_max']:,}",
            "atom_lang": r["atom_lang"],
            "criteria": f"{r['criteria']:,}",
            "criteria_ambiguous": f"{r['criteria_ambiguous']:,}",
            "languages": f"{r['languages']:,}",
            "disjoint_at_5pct": f"{r['disjoint_at_5pct']:,}"}[kind]


def _slope(kind):
    """
    What decides the developmental length slope's sign. Quoted in piece 3's
    section 6.4 and in the project notes
    """
    from model.theory import check_length_slope_sign
    r = check_length_slope_sign()
    return {k: f"{v:,}" for k, v in r.items()}[kind]


for _k in ("rise", "fall", "cases", "switch_rise", "switch_fall",
           "nosw_rise", "nosw_fall"):
    VALUES[f"slope.{_k}"] = (lambda k=_k: _slope(k))


def _p4_robust(kind):
    """
    The reversal rate across the free threshold. Quoted in piece 3's P4
    paragraph and in the project notes, which is the two-places bar this
    registry exists for.
    """
    from model.theory import check_p4_rate_is_not_robust
    r = check_p4_rate_is_not_robust()
    return {"rate_tau_lo": f"{100 * r['lo']:.1f}",
            "rate_tau_hi": f"{100 * r['hi']:.1f}",
            "tau_lo": f"{r['tau_lo']:g}",
            "tau_hi": f"{r['tau_hi']:g}"}[kind]


for _k in ("rate_tau_lo", "rate_tau_hi", "tau_lo", "tau_hi"):
    VALUES[f"p4.{_k}"] = (lambda k=_k: _p4_robust(k))


for _k in ("tested", "layer1", "layer2", "rate", "informative", "collapse",
           "both_tied", "violation", "rate_informative", "violation_rate",
           "readers", "atom_max", "atom_lang", "criteria",
           "criteria_ambiguous", "languages", "disjoint_at_5pct"):
    VALUES[f"p4.{_k}"] = (lambda k=_k: _p4(k))


def _p4_lemma1(kind):
    """
    an internal note (an earlier run): how many of the 468 percentile criteria select the
    same readers in every orthography, by Paper 1's Lemma 1 (exact condition:
    a clean cut in the first scoring, and every selected reader strictly below
    every unselected one in the second). Quoted in piece 3's P4 paragraph.
    Two routes (Lemma 1, brute-force set comparison) must agree.
    Served unmatched: the matched-English rerun gives the same three counts
    (analysis/p4-lemma1_2026-12-04a/p31_p4_lemma1_matched.out, whose positive
    control reproduces m.p4.layer2 and m.p4.criteria_ambiguous).
    """
    import importlib.util
    path = os.path.join(ROOT, "analysis", "p4-lemma1_2026-12-04a",
                        "p31_p4_lemma1_count.py")
    spec = importlib.util.spec_from_file_location("p31_p4_lemma1", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    r = mod.lemma1_counts()
    a, t = r["route_agreement_lemma1_vs_brute"].split("/")
    if a != t:
        raise RuntimeError("Lemma 1 and brute force disagree: " + r["route_agreement_lemma1_vs_brute"])
    return {"criteria_determined": f"{r['determined']:,}",
            "criteria_change": f"{r['determined_changes_in_at_least_one_other']:,}",
            "criteria_stable": f"{r['determined_same_set_in_all_11_others']:,}"}[kind]


for _k in ("criteria_determined", "criteria_change", "criteria_stable"):
    VALUES[f"p4.{_k}"] = (lambda k=_k: _p4_lemma1(k))


# --- the evidence-registry fork counts ---------------------------------------
# From data/evidence_scorecard.txt's "The fork" block. Quoted twice in
# the project notes's claim table (the evidence-registry row and the
# Heß-et-al. developmental row) and once in the project notes's standing table --
# exactly the "quoted in more than one place" bar this file's own docstring
# sets, and it was plain text in all three, not a span, until 2026-08-18.
_FORK_LINE = re.compile(
    r"^\s*([\w@.-]+)\s+explains (\d+)/(\d+) discriminating facts", re.M)


def _evidence_fork(config, kind):
    """
    (numerator, denominator) for one configuration, read from the scorecard's
    fork block rather than recomputed here -- run_evidence.py owns the
    baseline/reachability/reach@old-lambda/reach@sane-pop math (which facts a
    config predicts and which contradict it); this only reads its answer.
    """
    text = _read("evidence_scorecard.txt")
    if "The fork" not in text:
        raise ValueError("no 'The fork' section in evidence_scorecard.txt "
                         "-- format changed")
    block = text.split("The fork", 1)[1]
    for name, num, den in _FORK_LINE.findall(block):
        if name == config:
            return num if kind == "count" else den
    raise ValueError(f"no fork line for config {config!r} in "
                     "evidence_scorecard.txt -- run pipeline/run_evidence.py")


for _c in ("baseline", "reach@old-lambda", "reach@sane-pop"):
    _key = _c.replace("@", "_at_").replace("-", "_")
    for _k in ("count", "total"):
        VALUES[f"evidence.{_key}.{_k}"] = (
            lambda c=_c, k=_k: _evidence_fork(c, k))

VALUES["crossover.pt_en.lambda"] = _pt_en_crossover
VALUES["p7.ceiling.alphabetic"] = lambda: _p7_ceiling("alphabetic")
VALUES["p7.ceiling.japanese"] = lambda: _p7_ceiling("japanese")


# --- the naming test (item 19's unfitted prediction) --------------------------
# Added 2026-08-25. Piece 3's item-19 claim row quotes the naming test's
# headline figures; they are read from data/lexicon_test_naming.txt, the
# tracked artefact run_lexicon.py wrote when the test ran on 2026-08-09
#. Like item_level.tsv this is a CACHE -- the ELP source file lives in
# gitignored data/raw/ and the driver takes minutes -- and the same staleness
# warning applies: regenerate with `python3 pipeline/run_lexicon.py en naming`
# whenever the entropy table or the alignments move. The pre-registered bars
# (0.005 / 0.001, frozen at 724ea3d) are quoted as prose, not spans, because
# they are frozen by definition and MUST NOT track anything.
_NAMING_DELTA = re.compile(r"delta R\^2 = ([\d.]+)\s+coefficient = \+([\d.]+)")


def _naming(kind):
    text = _read("lexicon_test_naming.txt")
    primary = text.split("PRIMARY: naming reaction time", 1)[1]
    m = _NAMING_DELTA.search(primary)
    if not m:
        raise ValueError("no 'delta R^2 = ... coefficient = +...' line in "
                         "lexicon_test_naming.txt's PRIMARY block -- format "
                         "changed, or the coefficient lost its predicted "
                         "positive sign (which is a FAILURE to report, not a "
                         "parse problem)")
    if "VERDICT: PASS" not in primary.split("SECONDARY")[0] and \
       "VERDICT: PASS" not in primary:
        raise ValueError("lexicon_test_naming.txt's primary verdict is no "
                         "longer PASS -- the item-19 claim row must be "
                         "rewritten, not silently re-spanned")
    return {"delta": f"{float(m.group(1)):.4f}",
            "coef": f"{float(m.group(2)):.2f}"}[kind]


VALUES["naming.delta"] = lambda: _naming("delta")
VALUES["naming.coef"] = lambda: _naming("coef")


# --- Paper 3 on matched English rows (an earlier run, an internal note option B) ----------
# the project notes: a claim comparing N_g across languages quotes the matched
# 20,000-word English rows, not English's 113,724-word table rows. The tracked
# artefacts stay full-lexicon because Paper 2 and every other caller read them,
# so Paper 3's matched values come from one driver-written table:
# data/matched_english_values.tsv, written by pipeline/run_matched_english.py.
# `m.<key>` is the matched twin of `<key>`; a few derived prose numbers
# (crossover fraction and margin, P3 pair counts, the pinned variant) are
# matched-only. Same contract as _read: a missing table raises, never defaults.
def _matched(key):
    text = _read("matched_english_values.tsv")
    for line in text.split("\n"):
        if line.startswith("#") or not line.strip():
            continue
        k, _, v = line.partition("\t")
        if k == key:
            return v
    raise ValueError(f"no {key!r} row in matched_english_values.tsv -- rerun "
                     "pipeline/run_matched_english.py")


for _line in (open(os.path.join(DATA, "matched_english_values.tsv"),
                   encoding="utf-8").read().split("\n")
              if os.path.exists(os.path.join(DATA, "matched_english_values.tsv"))
              else []):
    if _line.startswith("#") or not _line.strip() or _line.startswith("key\t"):
        continue
    _k = _line.split("\t")[0]
    VALUES[f"m.{_k}"] = (lambda k=_k: _matched(k))
