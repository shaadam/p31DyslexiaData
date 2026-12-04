"""
The lambda-floor counterfactual: what actually moves if lambda goes to 5e-5.

    python3 pipeline/run_lambda_floor.py       -> data/lambda_floor_report.txt

WHY THIS EXISTS. the project notes's close of 2026-08-09 nominated exactly this as the
"best next unit, runnable by anyone": lambda is pulled two ways -- P7's
kanji-recombination argument holds it UP, P8's fluency spread bound pushes it
DOWN toward the band floor of 5e-5 -- and nobody had measured what adopting
the floor would cost. This is a REPORT ON A COUNTERFACTUAL, not an adoption:
prohibition 1 stands, LAMBDA_DEFAULT is untouched, and nothing here changes
what any driver executes.

WHAT THE MEASUREMENT FOUND (2026-08-25), which is sharper than the question:
the floor is not a value the model could adopt at all. theory.P9: every
alphabetic language shares one word rung (H=0, N=ADULT_VOCAB, A=0), so
lambda <= tau/V makes ALL of them sigma-immune at once (predicted prevalence
identically zero, twelve languages), while lambda > tau/V removes every
whole-word route and caps the expressible fluency spread at 3.98x against
Seymour's observed 7.34x. "Go to the floor" therefore does not resolve the
P7/P8 tension; it trades one falsification (cannot express the spread) for a
worse one (no alphabetic dyslexia anywhere). The tables below put numbers on
both arms.

WHAT THIS REPORT DELIBERATELY OMITS, stated per the project notes's silent-drop rule:
the quotable-ordering joint sweep (section an earlier note's 38 pairs) is NOT rerun at
the floor, because at lambda = 5e-5 sigma* is None for every language (arm
(i) below) and a pairwise ordering over an all-None column is not defined --
the sweep would report vacuously, not informatively. Just above the floor the
sigma* column is computed here directly instead.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from model.cost import LAMBDA_DEFAULT, TAU_DEFAULT, sigma_critical
from model.languages import all_languages, ADULT_VOCAB
from model.theory import (check_p6_dominated_grains, check_p7_lambda_band,
                          check_p9_dichotomy, check_p9_can_fail)
from model.evidence import CONFIGS, score
from pipeline.run_fluency import max_expressible_spread, observed

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(os.path.dirname(HERE), "data")

FLOOR = TAU_DEFAULT / ADULT_VOCAB            # 5e-5 at tau=2.0, V=40000
JUST_ABOVE = FLOOR * (1 + 1e-5)              # the open-interval limit


def sigma_table():
    """sigma* per language at adopted lambda, the floor, and just above it."""
    rows = []
    for l in all_languages():
        row = [l.name]
        for lam in (LAMBDA_DEFAULT, FLOOR, JUST_ABOVE):
            s = sigma_critical(l, TAU_DEFAULT, lam=lam)
            row.append("immune" if s is None else f"{s:.4f}")
        rows.append(row)
    return rows


def ordering_flips(rows):
    """Pairwise sigma* orderings, adopted vs just-above-floor."""
    vals = {}
    for name, adopted, _floor, above in rows:
        if adopted != "immune" and above != "immune":
            vals[name] = (float(adopted), float(above))
    names = sorted(vals)
    flips, ties, kept = [], [], 0
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            d1 = vals[a][0] - vals[b][0]
            d2 = vals[a][1] - vals[b][1]
            if d1 * d2 > 0:
                kept += 1
            elif d2 == 0 or d1 == 0:
                ties.append((a, b))
            else:
                flips.append((a, b))
    return kept, flips, ties


def evidence_at(lam, label):
    """Fork facts under baseline/reachability geometry with lambda replaced.

    Registers TEMPORARY config entries; CONFIGS is restored before returning,
    so nothing another importer sees is changed.
    """
    added = {
        f"{label}:baseline": {"reach": False, "lam": lam, "kappa": None,
                              "mu": -1.0},
        f"{label}:reach": {"reach": True, "lam": lam, "kappa": 2e-3,
                           "mu": -1.0},
    }
    out = {}
    try:
        CONFIGS.update(added)
        for name in added:
            out[name] = score(name)
    finally:
        for name in added:
            CONFIGS.pop(name, None)
    return out


def main():
    lines = []
    A = lines.append
    A("The lambda-floor counterfactual (a report, NOT an adoption)")
    A("=" * 74)
    A("")
    lo, hi, d = check_p7_lambda_band()
    A(f"P7 band: ({lo:.4e}, {hi:.4e}), tau = {d['tau']}, V = {ADULT_VOCAB}.")
    A(f"The floor IS tau/V exactly, and it is the band's OPEN end: at")
    A(f"lambda = tau/V the English word rung costs exactly tau, is affordable,")
    A(f"and P7 makes English sigma-immune -- contradicting English dyslexia.")
    A("")
    A("ARM (i): lambda AT the floor (5e-5). sigma* column below: every")
    A("alphabetic language is immune -- predicted prevalence identically zero.")
    A("ARM (ii): lambda just above the floor. The whole-word route is gone in")
    A("all twelve languages at once (shared switch, theory.P9), and:")
    obs = observed()
    langs = [l for l in all_languages() if l.name in obs]
    R = max(obs.values()) / min(obs.values())
    r_at = max_expressible_spread(langs, FLOOR)
    r_above = max_expressible_spread(langs, JUST_ABOVE)
    r_adopted = max_expressible_spread(langs, LAMBDA_DEFAULT)
    A(f"  expressible fluency spread R*: {r_at:.2f}x at the floor,")
    A(f"  {r_above:.2f}x just above it, {r_adopted:.2f}x at the adopted "
      f"2e-4; observed {R:.2f}x (Seymour et al. 2003, Table 5).")
    A(f"  The drop at the boundary is discontinuous because the fast end of")
    A(f"  the spread was a whole-word reader (Danish/word at 1.01 time units;")
    A(f"  one step above the floor the fastest legal grain is French/morpheme")
    A(f"  at 1.97).")
    A("")
    ok, det = check_p9_dichotomy()
    A(f"P9 dichotomy check: {'HOLDS' if ok else 'BROKEN -- ' + repr(det)}.")
    if ok:
        worst = max(det["cells"].values())
        A(f"  Across tau in [1.5, 4] and h0 in [0, 0.2] the just-above-floor")
        A(f"  R* peaks at {worst:.2f}x -- short of {det['observed']:.2f}x in "
          f"every cell.")
    cf, r_cf, _ = check_p9_can_fail()
    A(f"  Can-fail: one synthetic 20k lexicon opens a window at {r_cf:.2f}x "
      f"-- {'yes' if cf else 'NO'}.")
    A("")
    A("sigma* per language (tau = 2.0)")
    A("-" * 74)
    A(f"  {'language':12s} {'adopted 2e-4':>14s} {'floor 5e-5':>12s} "
      f"{'just above':>12s}")
    rows = sigma_table()
    for name, a, f, ab in rows:
        A(f"  {name:12s} {a:>14s} {f:>12s} {ab:>12s}")
    kept, flips, ties = ordering_flips(rows)
    A("")
    A(f"  Pairwise orderings, adopted vs just-above-floor: {kept} kept, "
      f"{len(flips)} flipped, {len(ties)} tied.")
    for a, b in flips:
        A(f"    FLIPPED: {a} / {b}")
    A("")
    A("P6 never-optimal grains, at a single lambda across sigma in [0, 2.4]")
    A("-" * 74)
    import math
    for lam, label in ((LAMBDA_DEFAULT, "adopted 2e-4"),
                       (JUST_ABOVE, "just above floor")):
        got = check_p6_dominated_grains(lam_lo=math.log10(lam),
                                        lam_hi=math.log10(lam), n_lam=1)
        never = {n: g[1] for n, g in got.items() if g[1]}
        A(f"  {label}: " + ("; ".join(f"{n} loses {','.join(g)}"
                                      for n, g in sorted(never.items()))
                            if never else "every grain optimal somewhere"))
    A("")
    A("Evidence-registry facts, lambda replaced by the floor value 5e-5")
    A("-" * 74)
    A("  (counterfactual configs, registered temporarily; the tracked")
    A("   scorecard is untouched)")
    base = {f["id"]: v for f, v in score("baseline")}
    reach = {f["id"]: v for f, v in score("reach@old-lambda")}
    ev = evidence_at(FLOOR, "floor")
    fb = {f["id"]: v for f, v in ev["floor:baseline"]}
    fr = {f["id"]: v for f, v in ev["floor:reach"]}

    def fmt(v):
        if v is None:
            return "n/a"
        if not isinstance(v, bool):
            return "ERROR"
        return "PASS" if v else "fail"

    A(f"  {'fact':36s} {'base@2e-4':>10s} {'base@floor':>10s} "
      f"{'reach@2e-4':>10s} {'reach@floor':>11s}")
    moved = 0
    for fid in base:
        b0, b1, r0, r1 = fmt(base[fid]), fmt(fb[fid]), fmt(reach[fid]), fmt(fr[fid])
        mark = ""
        if (b0 != b1) or (r0 != r1):
            moved += 1
            mark = "  <- moves"
        A(f"  {fid:36s} {b0:>10s} {b1:>10s} {r0:>10s} {r1:>11s}{mark}")
    A("")
    A(f"  {moved} of {len(base)} facts change verdict in at least one "
      f"geometry when lambda goes to the floor.")
    A("")
    A("OMITTED, not silently: the section-5.64 quotable-ordering joint sweep")
    A("is not rerun here -- at the floor the sigma* column is all-immune and")
    A("pairwise orderings are undefined; just above it the flips are counted")
    A("above from sigma* directly.")

    text = "\n".join(lines) + "\n"
    out = os.path.join(DATA, "lambda_floor_report.txt")
    with open(out, "w", encoding="utf-8") as fh:
        fh.write(text)
    print(text)
    print(f"-> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
