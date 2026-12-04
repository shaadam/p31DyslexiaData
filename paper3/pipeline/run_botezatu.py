"""
Can the cost function express what Botezatu (2023) found? No, and this says why.

    python3 pipeline/run_botezatu.py   -> data/botezatu.txt

THE CLAIM UNDER TEST IS OUR OWN. `the project notes` §3 gap 1 says:

    Botezatu et al. (2023) report that L2 proficiency moderates grain-size
    transfer: distinct-from-L1 units at low proficiency, L1-consistent units at
    high. The acquisition term k_g = exp(-kappa*sigma*N_g) predicts exactly this
    shape and was not written with the finding in view.

That paragraph was written from a search summary. The PDF arrived 2026-08-07,
and two of the three reader-level anchors reached the same way had already been
described wrongly (Mauti does not measure grain size; Landerl is not the German
prevalence source). This driver checks the third.

WHAT THE PAPER ACTUALLY REPORTS, read off the page.

  The DIRECTION in our paragraph is right. Botezatu (2023, p255): bilinguals
  with a shallow L1 "approach reading a deep L2 orthography with a larger grain
  at lower levels of [L2] proficiency, but employ a smaller reading unit as
  their L2 proficiency increases", while bilinguals with a deep L1 "approach
  reading a relatively more transparent L2 orthography with a small grain size,
  but increase their reading unit as their L2 proficiency goes up". Both groups
  start away from their L1 preference and converge on it. That is what we said.

  THE EVIDENCE IS MUCH WEAKER THAN "REPORT", in three ways our paragraph hides:
    1. "No differences were found in behavioral data" (p255). The finding is
       ERP-only.
    2. Grain size was never measured. It is inferred from P200 amplitude to a
       regularity/consistency contrast, and the paper hedges it as "may
       suggest". Our paragraph turns a hedged inference into a measurement.
    3. The between-group comparison was NULL -- the ERP signature "did not
       fundamentally differ between bilingual groups, when the groups were
       compared as a whole". The pattern appears only after splitting each
       group by phonemic decoding score. It is a subgroup analysis.

  Also: it is a SINGLE-AUTHOR paper. "Botezatu et al." is wrong in five files.

WHAT THIS DRIVER MEASURES, and it is the part that is ours to get right. The
finding is an INTERACTION: L1 depth x L2 proficiency, on grain choice in one
fixed L2. Both groups read English. So the question is whether the cost
function, with the acquisition term switched on, can return different grains for
two readers who differ only in their L1.

It cannot, and the reason is structural rather than a matter of parameters:
`cost_reach(lang, grain, sigma, lam, mode, kappa, known)` takes no argument that
carries the reader's other language. At matched proficiency the two groups are
the same reader. Section 1 below confirms that by construction and section 2
confirms the null is not trivial -- the model DOES move the grain with
proficiency, just not differently by L1.

WHY THIS IS WORTH MORE THAN THE CLAIM IT REPLACES. the project notes's standing question
8.1 already records that `N_g` is treated as a property of the orthography when
a grain is only usable by a reader who can parse it, and that the cost function
"has no term for grain REACHABILITY, and needs one before it can speak about
second-language reading". Botezatu is that gap observed in a second place, by a
different method, in languages 8.1 never mentions. The honest sentence for
piece 3 is not "the acquisition term predicts this" but "this is the measurement
that sizes what the acquisition term is missing".
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)

DATA = os.path.join(ROOT, "data")
L2 = "English"

# Botezatu's two groups, and the L1 grain preference each is said to carry.
# Spanish is shallow -> small units; Chinese is deep/logographic -> large units.
GROUPS = {"Spanish-English": "small (shallow L1)",
          "Chinese-English": "large (deep L1)"}

# Proficiency read as an inverse of the reader-side deficit: a less proficient
# L2 reader faces the L2 with a larger effective sigma. The mapping is a
# CHOICE, not a measurement, and nothing below depends on its calibration --
# section 1's result holds for every sigma in the sweep.
SIGMAS = (0.05, 0.15, 0.25, 0.35, 0.45, 0.60, 0.80)
# Deliberately wider than any plausible reader, so a NEVER-SWITCHES result
# cannot be an artefact of a narrow sweep. sigma_critical for English is
# ~0.2; sigma = 20 is two orders of magnitude past it.
SIGMA_WIDE = (0.05, 0.2, 0.5, 1.0, 1.33, 1.5, 2.0, 3.0, 5.0, 10.0, 20.0)
KAPPAS = (0.0005, 0.002, 0.01, 0.05)


def english():
    from model.languages import all_languages
    return [l for l in all_languages() if l.name == L2][0]


def run():
    lines = []

    def A(s=""):
        lines.append(s)

    from model.cost import (KAPPA_DEFAULT, LAMBDA_DEFAULT, AMBIGUITY_DEFAULT,
                            best_grain, cost_reach)

    def best_grain_reach(lang, sigma, lam, mode, kappa):
        """argmin of the reachability-corrected cost. There is no unbudgeted
        chooser in cost.py -- best_affordable_grain_reach takes a tau -- and a
        budget would confound this test with P7's threshold, so the argmin is
        taken directly here."""
        return min(lang.grains,
                   key=lambda g: cost_reach(lang, g, sigma, lam, mode, kappa))

    def best_grain_plain(lang, sigma):
        g, _c = best_grain(lang, sigma, LAMBDA_DEFAULT, AMBIGUITY_DEFAULT)
        return g
    lang = english()

    A("Can the cost function express Botezatu's (2023) interaction?")
    A("=" * 74)
    A("Botezatu, M. R. (2023). The impact of L1 orthographic depth and L2")
    A("proficiency on mapping orthography to phonology in L2-English: an ERP")
    A("investigation. Applied Psycholinguistics, 44(2), 237-263.")
    A("doi:10.1017/S0142716423000176. PDF read 2026-08-07.")
    A("")
    A("SINGLE AUTHOR. Five files in this repo say 'Botezatu et al.'")
    A("")
    A("The finding is an INTERACTION -- L1 depth x L2 proficiency on grain")
    A("choice -- and both groups read the SAME L2. So the test is whether the")
    A("model returns different grains for two readers differing only in L1.")
    A("")

    # --- 1. the structural result ------------------------------------------
    A("-" * 74)
    A("1. Can the model tell the two groups apart at all?")
    A("-" * 74)
    A(f"  L2 = {L2}; lambda = {LAMBDA_DEFAULT}; mode = {AMBIGUITY_DEFAULT};")
    A(f"  kappa = {KAPPA_DEFAULT} (the adopted reachability value)")
    A("")
    A("  cost_reach's full signature is")
    A("    (lang, grain, sigma, lam, mode, kappa, known)")
    A("  and NONE of those carries the reader's other language. Entering")
    A("  Botezatu's two groups means making the same call twice. At matched")
    A("  proficiency, reading the same L2, they ARE the same reader as far as")
    A("  the model is concerned.")
    A("")
    A("  This is not a null result to be improved with better parameters. It")
    A("  is a statement about the function's arguments, and no sweep can")
    A("  change it. `known=` is the one reader-specific hook, and nothing in")
    A("  the model fixes it FROM an L1 -- see section 3.")
    A("")

    # --- 2. the main effect, which is the part that CAN be measured ---------
    A("-" * 74)
    A("2. Set the interaction aside: is there even a proficiency MAIN effect?")
    A("-" * 74)
    A("  Botezatu's headline needs grain choice to move with L2 proficiency.")
    A("  Read a less proficient L2 reader as facing the L2 with a larger")
    A("  sigma. Does English's chosen grain move at all?")
    A("")
    A(f"  {'grain':<10}{'H':>8}{'N':>8}{'size':>7}   lambda*N at "
      f"{LAMBDA_DEFAULT}")
    for g in sorted(lang.grains, key=lambda g: g.size):
        A(f"  {g.name:<10}{g.H:>8.3f}{g.N:>8}{g.size:>7.2f}"
          f"   {LAMBDA_DEFAULT * g.N:>8.3f}")
    A("")

    def sweep(fn, label):
        seq, switch = [], None
        prev = None
        for s in SIGMA_WIDE:
            g = fn(s)
            if prev is not None and g.name != prev:
                switch = s if switch is None else switch
            prev = g.name
            seq.append((s, g.name))
        return seq, switch

    plain_seq, plain_switch = sweep(
        lambda s: best_grain_plain(lang, s), "plain")
    reach_seq, reach_switch = sweep(
        lambda s: best_grain_reach(lang, s, LAMBDA_DEFAULT,
                                   AMBIGUITY_DEFAULT, KAPPA_DEFAULT), "reach")

    A("  PLAIN cost C = H + lambda*N + sigma*A:")
    A(f"    {' -> '.join(n for _s, n in plain_seq)}")
    if plain_switch is not None:
        A(f"    grain switches by sigma = {plain_switch}")
    else:
        A("    grain never switches across the sweep")
    A("")
    A("  WITH the acquisition term:")
    A(f"    {' -> '.join(n for _s, n in reach_seq)}")
    if reach_switch is not None:
        A(f"    grain switches by sigma = {reach_switch}")
    else:
        A(f"    grain NEVER switches, up to sigma = {max(SIGMA_WIDE)}")
    A("")
    A("  WHY, and it is arithmetic rather than tuning. Reachability is")
    A("  k_g = exp(-kappa*sigma*N_g). English's word rung has N = "
      f"{[g.N for g in lang.grains if g.name == 'word'][0]}, so at")
    A(f"  kappa = {KAPPA_DEFAULT} and sigma = 1 the exponent is already")
    A(f"  {-KAPPA_DEFAULT * 1 * [g.N for g in lang.grains if g.name == 'word'][0]:.0f}"
      " and k_g underflows to zero. Every coarse grain is")
    A("  unreachable at any sigma a reader could have, so the reader falls")
    A("  back to the smallest grain and the choice is pinned there.")
    A("")
    if reach_switch is None and plain_switch is not None:
        A("  SO THE ACQUISITION TERM DOES NOT MERELY FAIL TO PRODUCE")
        A("  BOTEZATU'S INTERACTION -- IT REMOVES THE MAIN EFFECT TOO. The")
        A("  plain cost at least moves the grain with sigma. Switching the")
        A("  term on makes English's grain constant in proficiency, which is")
        A("  the opposite of what the draft credits it with.")
    elif reach_switch is not None:
        A("  The term keeps a proficiency main effect. The interaction is")
        A("  still outside its range, for the reason in section 1.")
    A("")

    # --- 3. what would be needed -------------------------------------------
    A("-" * 74)
    A("3. What a model that COULD express this would need")
    A("-" * 74)
    A("  `known=` already overrides reachability per grain, and section 8.1")
    A("  uses it for an L2 Hebrew reader (known={'morpheme': 0.0}). So the")
    A("  machinery for a reader-specific grain inventory exists. What does not")
    A("  exist is any principle fixing `known` FROM THE READER'S L1 -- nothing")
    A("  in the model says a Chinese L1 grants more English whole-word")
    A("  knowledge, or a Spanish L1 more English phoneme knowledge, at matched")
    A("  proficiency. Supplying that by hand per group would be fitting the")
    A("  finding, not predicting it.")
    A("")
    A("  Note also the direction Botezatu reports is HARDER than a transfer")
    A("  story. Both groups start AWAY from their L1 preference and converge")
    A("  on it as proficiency rises. A plain transfer account predicts the")
    A("  opposite -- L1 habits strongest when L2 skill is weakest.")
    A("")

    A("-" * 74)
    A("Verdict")
    A("-" * 74)
    A("  The direction our draft attributes to Botezatu is CORRECT.")
    A("  The strength is OVERSTATED: ERP-only, no behavioural difference, a")
    A("  null between-group comparison, grain inferred from P200 amplitude")
    A("  rather than measured, and the paper's own hedge is 'may suggest'.")
    A("  And the claim that the acquisition term 'predicts exactly this shape'")
    A("  is FALSE. The term has no L1 argument, so it cannot produce an L1 x")
    A("  proficiency interaction at all.")
    A("")
    A("  WHAT REPLACES IT, and it is worth more. Botezatu is a second,")
    A("  independent sighting of the gap the project notes's standing question 8.1")
    A("  already names: the cost function has no term for grain REACHABILITY")
    A("  from the reader's side, and needs one before it can speak about")
    A("  second-language reading. 8.1 reached that through Hebrew, by")
    A("  reasoning. This reaches it through Spanish and Chinese, by")
    A("  measurement. Two routes, same missing term.")

    return "\n".join(lines)


def main():
    text = run()
    out = os.path.join(DATA, "botezatu.txt")
    with open(out, "w", encoding="utf-8") as fh:
        fh.write(text + "\n")
    print(text)
    print(f"\nwrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
