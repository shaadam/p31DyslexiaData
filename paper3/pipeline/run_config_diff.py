"""
What actually moves between model configurations.

    python3 pipeline/run_config_diff.py

Preparatory only. Adopts nothing, changes no default. This is the evidence the
configuration fork needs decided on, laid out side by side: sigma* per language,
the grain each reader ends up at, the falsification ordering, the RAN-advantage
gradient, and the evidence scorecard.

Writes data/config_diff.txt.
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)

from model.cost import (TAU_DEFAULT, best_affordable_grain,
                        best_affordable_grain_reach)
from model.evidence import CONFIGS, FACTS, compare
from pipeline.run_evidence import _cell
from model.languages import all_languages
from model.population import predictor_weights, sample_readers

DATA = os.path.join(ROOT, "data")
ORDER = ["English", "German", "Italian", "Spanish", "Finnish"]


def _grain(lang, sigma, c):
    if c["reach"]:
        return best_affordable_grain_reach(lang, sigma, TAU_DEFAULT,
                                           lam=c["lam"], kappa=c["kappa"])[0]
    return best_affordable_grain(lang, sigma, TAU_DEFAULT, lam=c["lam"])[0]


def sigma_star(lang, c, hi=6.0, tol=1e-3):
    if _grain(lang, 0.0, c) is None:
        return 0.0
    if _grain(lang, hi, c) is not None:
        return None
    lo = 0.0
    while hi - lo > tol:
        mid = (lo + hi) / 2.0
        if _grain(lang, mid, c) is None:
            hi = mid
        else:
            lo = mid
    return (lo + hi) / 2.0


def report():
    langs = {l.name: l for l in all_languages(include_japanese=True)}
    lines, add = [], lambda s: lines.append(s)

    add("Configuration diff")
    add("=" * 78)
    add("")
    add("Preparatory only. No default is changed by this script.")
    add("")
    for n, c in CONFIGS.items():
        k = "" if c["kappa"] is None else f", kappa={c['kappa']:g}"
        add(f"  {n:<20} reach={str(c['reach']):<5} lambda={c['lam']:<8g}{k}"
            f", mu={c.get('mu', -1.0)}")
    add("")

    names = list(CONFIGS)
    add("sigma* per language (smallest deficit at which reading fails)")
    add("-" * 78)
    add(f"  {'language':<10}" + "".join(f"{n[:16]:>18}" for n in names))
    for ln in ORDER + ["Japanese"]:
        row = []
        for n in names:
            sc = sigma_star(langs[ln], CONFIGS[n])
            row.append("none" if sc is None else f"{sc:.3f}")
        add(f"  {ln:<10}" + "".join(f"{v:>18}" for v in row))
    add("")

    add("grain chosen at sigma = 0.3")
    add("-" * 78)
    add(f"  {'language':<10}" + "".join(f"{n[:16]:>18}" for n in names))
    for ln in ORDER + ["Japanese"]:
        row = []
        for n in names:
            g = _grain(langs[ln], 0.3, CONFIGS[n])
            row.append(g.name if g else "FAILS")
        add(f"  {ln:<10}" + "".join(f"{v:>18}" for v in row))
    add("")

    add("falsification ordering (English deepest -> Finnish shallowest by sigma*)")
    add("-" * 78)
    for n in names:
        scs = [(ln, sigma_star(langs[ln], CONFIGS[n])) for ln in ORDER]
        vals = [s for _l, s in scs if s is not None]
        ok = len(vals) == len(ORDER) and all(
            vals[i] <= vals[i + 1] + 1e-9 for i in range(len(vals) - 1))
        add(f"  {n:<20}{'HOLDS' if ok else 'check'}   "
            + ", ".join(f"{l[:3]}={'-' if s is None else f'{s:.3f}'}"
                        for l, s in scs))
        if not ok and len(vals) == len(ORDER):
            bad = [f"{ORDER[i]} > {ORDER[i + 1]}"
                   for i in range(len(vals) - 1) if vals[i] > vals[i + 1] + 1e-9]
            add(f"  {'':<20}       out of order: {'; '.join(bad)}")
    add("")
    # WHAT CHANGED HERE, AND IT WAS NOT TUNED. The baseline configuration used
    # to report HOLDS on this test. Adding the measured morpheme rung broke it:
    # every language's sigma* rises when a rung is added, but by different
    # factors -- Spanish 1.31x, Finnish 1.04x, because Finnish's phoneme grain
    # is already nearly free and has little left to gain from morphology. So
    # Spanish overtook Finnish and the English-deepest/Finnish-shallowest chain
    # broke at its last link.
    #
    # Under REACHABILITY the ordering still holds, because k_g penalises the
    # large-inventory morpheme rung and blunts exactly the gains that reordered
    # the baseline. That is the first thing in this repo to separate the two
    # configurations on a FALSIFICATION test rather than on the evidence
    # registry, and it points the opposite way from 5.7's kanji argument -- the
    # configuration that fixes this is the one that weakens the case for lambda.
    # Reported, not resolved: the fork is the author's.
    add("  Note: this test is where the configuration fork now bites. See the")
    add("  comment above this block in the source -- adding the morpheme rung")
    add("  broke the baseline ordering and left the reachability one intact,")
    add("  which is the first falsification-test difference between them.")
    add("")

    add("RAN-advantage for fluency, |corr(sigma_r,time)| / |corr(sigma_p,time)|")
    add("-" * 78)
    add("  >1 means rapid naming outpredicts phonological awareness.")
    add(f"  {'config':<20}" + "".join(f"{l[:3]:>9}" for l in ORDER)
        + "   monotone in depth?")
    for n in names:
        c = CONFIGS[n]
        R = sample_readers(n=2000, mu_p=c.get("mu", -1.0),
                           mu_r=c.get("mu", -1.0))
        kw = {"reach": c["reach"], "lam": c["lam"]}
        if c["reach"]:
            kw["kappa"] = c["kappa"]
        rr = []
        for ln in ORDER:
            w = predictor_weights(langs[ln], R, **kw)
            rr.append(abs(w["time_r"]) / abs(w["time_p"]) if w["time_p"] else 0)
        mono = all(rr[i] <= rr[i + 1] + 1e-9 for i in range(len(rr) - 1))
        add(f"  {n:<20}" + "".join(f"{v:>9.2f}" for v in rr)
            + f"   {'yes' if mono else 'no'}")
    add("")

    add("evidence scorecard")
    add("-" * 78)
    table = compare(names)
    by_id = {f["id"]: f for f in FACTS}
    add(f"  {'fact':<24}{'prov':<8}" + "".join(f"{n[:16]:>18}" for n in names))
    for fid, res in table.items():
        add(f"  {fid:<24}{by_id[fid]['provenance']:<8}"
            + "".join(f"{_cell(res[n]):>18}" for n in names))
    add("")
    add("Reading this: compare reach@old-lambda with reach@sane-pop. They differ")
    add("only in the reader population, and the one fact that separates them is")
    add("ran-fluency-shallow. That fact's PASS at mu=-1.0 is an artefact of a")
    add("population in which 87% of English readers cannot read at all; the")
    add("gradient (ran-advantage-graded) survives the correction, the crossing")
    add("does not. the project notes claimed 5/6 for reach@old-lambda; the")
    add("defensible figure is 4/6, and the preferred configuration is unchanged.")
    return "\n".join(lines)


def main():
    text = report()
    print(text)
    out = os.path.join(DATA, "config_diff.txt")
    with open(out, "w", encoding="utf-8") as fh:
        fh.write(text + "\n")
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
