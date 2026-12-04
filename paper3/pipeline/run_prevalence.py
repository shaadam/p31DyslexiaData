"""
Run the cross-linguistic prevalence test and write data/prevalence_fit.txt.

    python3 pipeline/run_prevalence.py

Asks whether one shared lognormal distribution of sigma, plus the five computed
(H_g, N_g) pairs, can reproduce five published prevalence rates at once -- and
over how much of the (lambda, tau, ambiguity-mode) space it can do so.

The report leads with the caveats rather than the fit, because the caveats are
larger than the fit -- and after four of the five rates were checked against
their papers, larger than the test. In order of severity:

  * the outcome variable differs by country (Finnish fluency, English
    comprehension-plus-IQ-discrepancy, Spanish accuracy-or-speed), so the rates
    are not commensurable;
  * the one within-study cross-national comparison (Lindgren et al. 1985)
    reports FOUR prevalences per country, and the English/Italian ratio ranges
    from 1.00x to 2.03x across them -- the target is not identified;
  * a matching ordering would not be evidence anyway, though a mismatching one
    is, and the ordering does mismatch.

The driver still fits, because the fit is what makes the size of those problems
legible. It should not be read as a score.
"""
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)

from model.cost import LAMBDA_DEFAULT, TAU_DEFAULT
from model.languages import all_languages
from model.prevalence import (ACCURACY_CRITERION_EVIDENCE, LINDGREN_1985,
                              MU_RANGE, PUBLISHED_PREVALENCE, S_RANGE,
                              at_boundary, criterion_mismatch, critical_sigmas,
                              fit_mu_s, in_published_range, lindgren_ratios,
                              ordering_matches, predicted_ratio, residual_df,
                              spread_ratio, sweep, unsourced)

DATA = os.path.join(ROOT, "data")

# lambda is pinned to roughly (5e-5, 9e-4) by the kanji/alphabetic argument in
# cost.py; the sweep covers that interval and a little either side.
LAMBDAS = [2e-5, 5e-5, 1e-4, 2e-4, 4e-4, 8e-4]
TAUS = [1.5, 2.0, 3.0, 4.0]
MODES = ("per_unit", "per_word")


def _pct(x):
    return "  --  " if x is None else f"{100 * x:5.2f}%"


def report(langs):
    lines = []
    add = lines.append

    add("Cross-linguistic prevalence test")
    add("=" * 74)
    add("")
    add(f"One shared lognormal sigma distribution + {len(PUBLISHED_PREVALENCE)} scored orthographies")
    add(f"-> {len(PUBLISHED_PREVALENCE)} predicted prevalence rates. Published rates are HAND-ENTERED")
    add("literature values (see model/prevalence.py); everything else is")
    add("computed from data/entropy_table.tsv.")
    add("")
    add("Caveats, all of which outrank the fit:")
    add("  1. A MATCHING ordering is not evidence -- any monotone sigma")
    add("     distribution reproduces whatever ordering sigma* already has.")
    add("     A MISMATCHING ordering IS evidence against, because no choice of")
    add("     mu, s, lambda or tau can repair it. Read caveat 1 one way only.")
    add(f"  2. {len(PUBLISHED_PREVALENCE)} rates, two fitted parameters (mu, s) at fixed lambda/tau/mode")
    add(f"     -> {residual_df(langs)} residual degrees of freedom. Let lambda and tau")
    add("     move too and there are essentially none.")
    add("  3. The rates are not measured the same way across countries. This")
    add("     is no longer a suspicion -- it is sourced for Finnish, and it is")
    add("     large enough to invalidate the comparison. See the criterion")
    add("     section immediately below, which now outranks everything after it.")
    add("")

    add("Published rates used (hand-entered):")
    add(f"  {'language':<10}{'rate':>8}{'range':>14}"
        f"{'criterion':>32}  provenance")
    for name, e in sorted(PUBLISHED_PREVALENCE.items(),
                          key=lambda t: -t[1]["rate"]):
        rng = f"{100*e['lo']:.1f}-{100*e['hi']:.1f}%"
        # sourced is a three-level string, not a flag: "recall" is truthy and
        # an earlier version of this line printed it as "yes".
        add(f"  {name:<10}{100*e['rate']:>7.1f}%{rng:>14}"
            f"{e.get('criterion', '?'):>32}  {e.get('sourced', 'recall')}")
    add("")
    for name, e in sorted(PUBLISHED_PREVALENCE.items()):
        add(f"  {name}: {e['source']}")
    add("")

    # --- the criterion problem, ahead of everything else ---------------------
    groups = criterion_mismatch()
    add("CRITERION MISMATCH -- read this before the fit")
    add("-" * 74)
    for crit, names in sorted(groups.items()):
        add(f"  {crit:<16} {', '.join(sorted(names))}")
    add("")
    if len([c for c in groups if c != "unknown"]) > 1:
        add("  The rates being compared were not measured the same way.")
        add("  Lyytinen et al. (2015) state that in a transparent orthography")
        add("  reading accuracy 'soon hits ceiling', so dyslexia there is")
        add("  identified by FLUENCY rather than accuracy. English rates are")
        add("  accuracy-based. Finnish rates are fluency-based by construction.")
        add("")
        add("  This is not a caveat the model can absorb. It means the test")
        add("  cannot discriminate in EITHER direction: a Finnish rate above")
        add("  the model's prediction is equally consistent with 'transparency")
        add("  does not protect readers' and with 'Finland counts a different")
        add("  construct'. The overview previously offered the second reading")
        add("  as the model's defence; sourced, it removes the test instead of")
        add("  winning it.")
        add("")
        add("  The experiment that would settle it has now been part-answered,")
        add(f"  from a literature search ({ACCURACY_CRITERION_EVIDENCE['sourced']}"
            ", papers unread -- treat as a lead):")
        add("    * the JLD dropped accuracy measures ENTIRELY from grade 8,")
        add("      because Finnish readers including dyslexic ones hit ceiling;")
        add("      identification past that point is purely fluency-based")
        add("    * an accuracy-only criterion in later grades identifies almost")
        add("      nobody")
        add("  So the prediction holds, and in the strong direction: Finnish")
        add("  accuracy-based identification does not fall to Spanish/Italian")
        add("  levels, it collapses toward zero.")
        add("")
        add("  Be careful what that is evidence FOR. It does not repair the")
        add("  prevalence test. It supports LAYER 2, which says that when H is")
        add("  near zero accuracy becomes nearly immune to sigma while decode")
        add("  time does not. A ceiling effect on accuracy in the most")
        add("  transparent alphabetic orthography, with speed deficits")
        add("  persisting for years, is that claim observed -- and layer 2")
        add("  derived it from the additive (H + h0) split rather than being")
        add("  fitted to it.")
        add("")
        add("  Which is the real outcome of this driver: the best empirical")
        add("  support the project has found is not the prevalence test, it is")
        add("  the reason the prevalence test cannot be run.")
        add("")
    miss = unsourced()
    if miss:
        add(f"  Not read off a paper: {', '.join(sorted(miss))}.")
        add("  Recalled or taken from a search summary, not read off the page,")
        add("  and must not be quoted outside this repo.")
        add("")

    # --- the target is not identified ---------------------------------------
    add("THE OBSERVED TARGET IS ITSELF A FREE PARAMETER")
    add("-" * 74)
    add(f"  {LINDGREN_1985['citation']}")
    add("  The only within-study cross-national comparison available: same")
    add("  instruments, same design, same year, Modena (N=448) and Cedar Rapids")
    add("  (N=1278). It does not report a prevalence. It reports four.")
    add("")
    add(f"  {'definition':<48}{'Italy':>7}{'US':>7}{'US/IT':>8}")
    for label, ratio, rates in lindgren_ratios():
        add(f"  {label:<48}{100*rates['Italian']:>6.1f}%"
            f"{100*rates['English']:>6.1f}%{ratio:>7.2f}x")
    add("")
    stars_l = critical_sigmas(langs, TAU_DEFAULT, LAMBDA_DEFAULT, "per_unit")
    mu_l, s_l, _e, _p = fit_mu_s(sigma_stars=stars_l, mode="per_unit")
    pr = predicted_ratio(stars_l, mu_l, s_l, "English", "Italian")
    ratios = [r for _l, r, _rt in lindgren_ratios()]
    add(f"  model's predicted English/Italian ratio: {pr:.2f}x")
    add(f"  observed English/Italian ratio: anywhere in "
        f"[{min(ratios):.2f}x, {max(ratios):.2f}x]")
    add("")
    add("  Read the first row again. Under the simplest definition -- how many")
    add("  children read badly -- Italy and the United States are IDENTICAL,")
    add("  16% and 16%. The cross-national difference this project exists to")
    add("  explain appears only once an IQ-discrepancy criterion is layered on")
    add("  top, and its size depends on which one is chosen.")
    add("")
    add("  So the quantity the model is being fitted to is not a measurement.")
    add("  It is a measurement plus a definitional choice worth a factor of two,")
    add("  made by the epidemiologist, on one set of children. the project notes")
    add("  says a conclusion holding at only one lambda is not a conclusion;")
    add("  the same applies on the data side, and had not been applied there.")
    add("  The model's predicted ratio sits inside the observed interval, which")
    add("  means only that the interval is too wide to say anything.")
    add("")

    # --- what the orthographies alone say -----------------------------------
    add("The ordering test (independent of the fitted distribution)")
    add("-" * 74)
    stars = critical_sigmas(langs, TAU_DEFAULT, LAMBDA_DEFAULT, "per_unit")
    add(f"  sigma* at lambda={LAMBDA_DEFAULT:g}, tau={TAU_DEFAULT}, per_unit:")
    for name, sc in sorted(stars.items(),
                           key=lambda t: (t[1] is None, t[1])):
        add(f"    {name:<10}{'  none' if sc is None else f'{sc:6.3f}'}")
    pred_order = [n for n in sorted(stars, key=lambda n: (stars[n] is None,
                                                         stars[n]))
                  if n in PUBLISHED_PREVALENCE]
    obs_order = sorted(PUBLISHED_PREVALENCE,
                       key=lambda n: -PUBLISHED_PREVALENCE[n]["rate"])
    obs_order = [n for n in obs_order if n in stars]
    add("")
    add(f"  predicted prevalence order: {' > '.join(pred_order)}")
    add(f"  observed prevalence order:  {' > '.join(obs_order)}")
    add(f"  match: {pred_order == obs_order}")
    add("")
    if pred_order != obs_order:
        # COMPUTED, after this block was found asserting that Finnish is the
        # model's last-to-fail language -- true when written, false once the
        # morpheme rung landed, because Spanish gains more from morphology
        # (1.31x on sigma*) than Finnish does (1.04x) and overtook it. The
        # displacement is measured in rank positions rather than named.
        disp = sorted(((abs(pred_order.index(n) - obs_order.index(n)), n)
                       for n in pred_order), reverse=True)
        worst, gap = disp[0][1], disp[0][0]
        add("  THE ORDERING DOES NOT MATCH, and by caveat 1 that is real evidence")
        add(f"  against the model as it stands. Worst-placed is {worst}, "
            f"{gap} rank(s) out:")
        add(f"  predicted {pred_order.index(worst) + 1} of {len(pred_order)}, "
            f"observed {obs_order.index(worst) + 1}. The model reads it as one")
        add("  of the SAFEST orthographies and the rates make it one of the")
        add("  worst affected.")
        add("")
        if worst == "Finnish" and gap < len(pred_order) - 1:
            add("  That gap has NARROWED, and not because anything was tuned to")
            add("  narrow it. Adding the morpheme rung raised every language's")
            add("  sigma* by a different factor, and Finnish -- whose phoneme")
            add("  grain is already nearly free -- gained least, so languages")
            add("  that gained more moved past it. Finnish was last in the")
            add("  predicted order before the rung and is not now. It is still")
            add("  at the wrong end,")
            add("  and one rank is not a rescue.")
            add("")
        add("  That gap widened when the Finnish entry was checked against its")
        add("  source. It previously read 5.5%, recalled rather than sourced;")
        add("  Lyytinen et al. (2015) supports 9%, and does so from the control")
        add("  arm of a family-risk study screened to EXCLUDE familial risk --")
        add("  so if anything 9% understates the population rate. Checking the")
        add("  number moved it away from the model.")
        add("")
        add("  But see the criterion section above before scoring this against")
        add("  the model. The same source establishes that Finnish identification")
        add("  is fluency-based because accuracy is at ceiling, so the Finnish")
        add("  9% and the English 8.5% are rates of different constructs. That")
        add("  does not rescue the model -- it means this comparison cannot")
        add("  score it either way. The honest verdict is that the test as")
        add("  designed does not work, not that the model passed or failed it.")
        add("")

    # --- headline fit --------------------------------------------------------
    stars_default = stars
    mu, s, err, pred = fit_mu_s(tau=TAU_DEFAULT, lam=LAMBDA_DEFAULT,
                                mode="per_unit", sigma_stars=stars_default)
    hits, total = in_published_range(pred)
    bnd = at_boundary(mu, s)
    add(f"Fit at the defaults (lambda={LAMBDA_DEFAULT:g}, tau={TAU_DEFAULT}, "
        f"per_unit ambiguity)")
    add("-" * 74)
    add(f"  sigma ~ LogNormal(mu={mu:.3f}, s={s:.3f});  "
        f"median sigma = {math.exp(mu):.4f}")
    add(f"  RMS log error {err:.3f};  {hits}/{total} predictions inside the "
        f"published range")
    if bnd:
        add(f"  ** boundary solution: {', '.join(bnd)} -- search box was "
            f"mu in {MU_RANGE}, s in {S_RANGE}.")
        add("     A fit sitting on the edge of its box is not a converged fit.")
        add("     It means the objective wanted to keep going in that direction,")
        add("     and the number quoted is where the box stopped it.")
    add("")
    add(f"  {'language':<10}{'sigma*':>9}{'predicted':>11}{'published':>11}"
        f"{'in range':>10}")
    for name in sorted(pred, key=lambda n: -pred[n]):
        if name not in PUBLISHED_PREVALENCE:
            continue
        e = PUBLISHED_PREVALENCE[name]
        inr = "yes" if e["lo"] <= pred[name] <= e["hi"] else "NO"
        sc = stars_default[name]
        star = "  --  " if sc is None else f"{sc:6.3f}"
        add(f"  {name:<10}{star:>9}{_pct(pred[name]):>11}"
            f"{_pct(e['rate']):>11}{inr:>10}")
    add("")

    ps = spread_ratio(pred.values())
    os_ = spread_ratio([e["rate"] for e in PUBLISHED_PREVALENCE.values()])
    sig_spread = spread_ratio([v for v in stars_default.values()])
    # A pointer, not a recomputation. sigma* here is computed on the named
    # ladder, and 5.23 showed that choice is not innocent: with a dense
    # sub-word competitor set ten of twelve sigma* values rise by up to 1.55x
    # and Finnish's sigma* rises past Spanish's (an earlier run, 2026-11-28, once
    # Finnish's frontier was re-traced; before that the gap "shrank 30-fold").
    # The numbers below are the ladder ones and stay that way -- adopting the
    # frontier would be a modelling decision, not a bug fix -- but no reading
    # of them should treat the competitor set as given.
    add("  NOTE: every sigma* below is computed on the named grain ladder.")
    add("  data/bpe_test.txt section D5 shows what a denser sub-word competitor")
    add("  set does to them: ten of twelve rise, and Finnish's rises past")
    add("  Spanish's. Not adopted here; recorded so the ladder is visible as a")
    add("  choice.")
    add("")
    add("  Spread -- the part of this test that is not free:")
    add(f"    sigma* spread (max/min across languages):  {sig_spread:.2f}x")
    add(f"    predicted prevalence spread:               {ps:.2f}x")
    add(f"    observed prevalence spread:                {os_:.2f}x")
    add("    The orthographies differ by a factor the reader distribution can")
    add("    rescale but never reorder. s controls the rescaling: a narrow sigma")
    add("    distribution turns the sigma* gaps into huge prevalence gaps, a wide")
    add("    one compresses them toward 1x. So the fitted s is a readout of how")
    add("    much compression the data demand, and it is large.")
    add("")

    # --- what the morpheme rung did to the spread ----------------------------
    # Added because this file was found STALE: it predated both the espeak
    # parse fix and the morpheme rung, and regenerating it moved
    # the predicted ordering and widened the spread. A widened spread flatters
    # the model -- the orthographies separate more -- so the two causes have to
    # be told apart rather than banked together. Dropping a rung can only RAISE
    # a language's min cost, so this is a lower bound on the sigma* each
    # language would have had without morphology.
    no_morph = []
    for lg in langs:
        keep = [g for g in lg.grains if g.name != "morpheme"]
        if len(keep) < len(lg.grains):
            import copy
            lg2 = copy.copy(lg)
            lg2.grains = keep
            no_morph.append(lg2)
        else:
            no_morph.append(lg)
    stars_nm = critical_sigmas(no_morph, tau=TAU_DEFAULT,
                               lam=LAMBDA_DEFAULT, mode="per_unit")
    have = [n for n in stars_default
            if stars_default[n] is not None and stars_nm.get(n) is not None]
    if have:
        add("  What the morpheme rung itself contributed:")
        add(f"    {'language':<10}{'sigma* now':>12}{'without morph':>15}"
            f"{'change':>9}")
        for n in sorted(have, key=lambda n: -stars_default[n]):
            d = stars_default[n] / stars_nm[n]
            add(f"    {n:<10}{stars_default[n]:>12.3f}{stars_nm[n]:>15.3f}"
                f"{d:>8.2f}x")
        sp_nm = spread_ratio([stars_nm[n] for n in have])
        sp_now = spread_ratio([stars_default[n] for n in have])
        add(f"    sigma* spread {sp_nm:.2f}x without the morpheme rung, "
            f"{sp_now:.2f}x with it.")
        add("    The rest of the movement in this file since it was last")
        add("    regenerated is the parse fix, not the new rung.")
        add("")

    # --- attribution ---------------------------------------------------------
    add("Leave-one-out: which language is the fit fighting?")
    add("-" * 74)
    from model.prevalence import leave_one_out
    loo = leave_one_out(stars_default)
    add(f"  {'dropped':<10}{'mu':>8}{'s':>7}{'RMSlogerr':>11}{'spread':>9}  bnd")
    for r in loo:
        add(f"  {str(r['dropped'] or '(none)'):<10}{r['mu']:>8.2f}{r['s']:>7.2f}"
            f"{r['err']:>11.3f}{r['pred_spread']:>8.2f}x  "
            f"{','.join(r['boundary']) if r['boundary'] else '-'}")
    add("")
    conv = [r for r in loo if r["dropped"] and not r["boundary"]]
    if conv:
        names = ", ".join(str(r["dropped"]) for r in conv)
        add(f"  Dropping {names} is what makes the fit converge inside the search")
        add("  box; every other leave-one-out still rails against s@max. So the")
        add("  boundary solution above is not a search artefact and not a")
        add("  general misfit -- it is one language, and it is the same language")
        add("  the ordering test flagged.")
    add("")
    add("  Even with that language removed the fitted s is around 3, meaning a")
    add("  sigma distribution whose 84th centile is ~20x its median. Population")
    add("  measures of phonological skill are not distributed anything like")
    add("  that. So the model reproduces the observed prevalence rates only by")
    add("  assuming a severity distribution far broader than the phonological")
    add("  measures it is supposed to describe. That is a quantitative,")
    add("  checkable strain on the model and it is independent of the Finnish")
    add("  problem.")
    add("")

    # --- the sweep -----------------------------------------------------------
    add("Sweep over the free parameters")
    add("-" * 74)
    add("Rule 3: a conclusion that holds at one lambda is not a conclusion.")
    add("'bnd' flags fits that stopped at the edge of the search box rather than")
    add("converging inside it; those rows are not fits and are not counted.")
    add("")
    records = sweep(langs, LAMBDAS, TAUS, MODES)
    add(f"  {'mode':<10}{'lambda':>9}{'tau':>6}{'mu':>8}{'s':>7}"
        f"{'RMSlogerr':>11}{'range':>8}{'spread':>9}  bnd")
    for r in records:
        mu_t = "   --  " if r["mu"] is None else f"{r['mu']:7.2f}"
        s_t = "   -- " if r["s"] is None else f"{r['s']:6.2f}"
        sp = "   -- " if r["pred_spread"] is None else f"{r['pred_spread']:5.2f}x"
        rng = f"{r['hits']}/{r['total']}"
        add(f"  {r['mode']:<10}{r['lam']:>9.0e}{r['tau']:>6.1f}{mu_t}{s_t}"
            f"{r['err']:>11.3f}{rng:>8}{sp:>9}  "
            f"{','.join(r['boundary']) if r['boundary'] else '-'}")
    add("")

    clean = [r for r in records if not r["boundary"]]
    full = [r for r in clean if r["hits"] == r["total"]]
    add(f"  {len(clean)} of {len(records)} settings produced a fit inside the "
        f"search box")
    add(f"  {len(full)} of those put ALL {len(PUBLISHED_PREVALENCE)} predictions inside their "
        f"published ranges")
    if clean:
        best = min(clean, key=lambda r: r["err"])
        add(f"  best converged fit: {best['mode']}, lambda={best['lam']:g}, "
            f"tau={best['tau']}, RMS log error {best['err']:.3f}, "
            f"{best['hits']}/{best['total']} in range")
    by_mode = {}
    for r in clean:
        by_mode.setdefault(r["mode"], []).append(r["err"])
    for m in MODES:
        errs = by_mode.get(m, [])
        spreads = [r["pred_spread"] for r in clean
                   if r["mode"] == m and r["pred_spread"] is not None]
        if errs:
            sp_txt = (f", predicted spread {min(spreads):.1f}x-{max(spreads):.1f}x"
                      if spreads else "")
            add(f"  {m:<9} best RMS log error {min(errs):.3f} "
                f"over {len(errs)} converged settings{sp_txt}")
        else:
            add(f"  {m:<9} no converged fit anywhere in the sweep")
    add("")
    add("Reading. Two things this sweep decides and one it does not:")
    add("  * per_word ambiguity fits markedly worse than per_unit everywhere it")
    add("    converges. The dimensional tidy-up flagged in cost.py is the")
    add("    variant the prevalence data likes LESS, which is worth knowing")
    add("    before anyone adopts it on aesthetic grounds.")
    add("  * The admissible region is small, so the test does have bite -- but")
    add("    what it bites is the Finnish rate, and it bites in the direction of")
    add("    the ordering failure above, not in favour of a tidy fit.")
    add("  * It does not decide lambda or tau. Nothing here should be quoted as")
    add("    a calibration of either.")
    return "\n".join(lines), records


def unscored_predictions():
    """Languages the model makes a prevalence prediction for and this test never scores.

    WHY THIS EXISTS. `main` builds its languages with include_japanese=False, so
    the model's SHARPEST empirical consequence has been structurally exempt from
    the only test that scores predictions against observed rates. P7 says a grain
    with A(g)=0 caps min_g C, so an orthography with an affordable whole-word
    rung never crosses tau at any severity -- and Japanese is that orthography.
    Predicted prevalence is therefore exactly ZERO.

    That zero needs no fit to state. If sigma* is None the predicted rate is 0
    for EVERY reader distribution, at every (mu, s), so it is not conditional on
    anything this driver estimates. the project notes says it in prose and
    nothing computed it; excluding the language from the scoring loop meant the
    prediction could not fail here however wrong it was. That is the same species
    as the eight checks-that-cannot-fail this project has catalogued, and it was
    hiding in an argument default rather than in a test.
    """
    from model.cost import TAU_DEFAULT, sigma_critical
    out = []
    for lang in all_languages(include_japanese=True):
        if lang.name in PUBLISHED_PREVALENCE:
            continue
        s = sigma_critical(lang, tau=TAU_DEFAULT)
        out.append((lang.name, s))
    return out


def main():
    langs = all_languages(include_japanese=False)
    text, _records = report(langs)

    extra = ["", "-" * 74,
             "PREDICTIONS THIS TEST DOES NOT SCORE",
             "-" * 74]
    unscored = unscored_predictions()
    if not unscored:
        extra.append("  None: every language with a prediction has a published")
        extra.append("  rate above. If this line ever prints, the exemption")
        extra.append("  this block exists to expose has closed.")
    for name, sstar in unscored:
        if sstar is None:
            extra += [
                f"  {name}: sigma* is None -- the model predicts prevalence",
                "  EXACTLY ZERO, and does so for every reader distribution, at",
                "  every (mu, s). No fit is involved.",
                "",
                "  This is P7's sharpest consequence and it is FALSE. Dyslexia",
                "  is diagnosed in Japanese readers; a model predicting none at",
                "  any severity is contradicted by the existence of the cases,",
                "  before any rate is quoted.",
                "",
                "  It is NOT SCORED above because model/prevalence.py carries no",
                "  published Japanese rate, so the language is absent from the",
                "  comparison rather than failing it. The rate is a SOURCES",
                "  NEEDED item: entering one from memory is forbidden (rule 6),",
                "  and the qualitative fact is already enough to falsify a",
                "  prediction of exactly zero.",
            ]
        else:
            extra += [f"  {name}: sigma* = {sstar:.4f}, no published rate to "
                      "score it against."]
    text = text + "\n" + "\n".join(extra)

    print(text)
    out = os.path.join(DATA, "prevalence_fit.txt")
    with open(out, "w", encoding="utf-8") as fh:
        fh.write(text + "\n")
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
