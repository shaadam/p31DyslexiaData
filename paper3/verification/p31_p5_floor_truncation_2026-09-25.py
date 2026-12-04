"""
check_p5_floor_truncation, with the grain no longer pinned -- and what that shows.

    python3 verification/p31_p5_floor_truncation_2026-09-25.py
        -> verification/logs/p31_p5_floor_truncation_2026-09-25.txt

THE DEFECT. `model/theory.py`'s check_p5_floor_truncation opened with

    L, h0, size = 7.0, 0.15, 1.0

so the grain was a literal. the project notes, the 2026-08-04 archive and paper
3's own closing list all name it, and all three say the same thing: with the grain
pinned, the routine cannot see the grain switch that 5.32 showed is a SECOND cause
of the falling correlation, so it cannot test the explanation §6.3 actually gives.
Since 2026-09-24 it is also the test that would check §6.3's new companion
prediction -- that decode time drops at the same switch that raises accuracy.

WHAT §6.3 CLAIMS, in three parts, because they need separating.

  (1) FLOOR TRUNCATION IS SUFFICIENT AT A FIXED GRAIN. accuracy is
      exp(-n*sigma*(H+h0)); log accuracy is exactly linear in severity, so the
      latent correlation is -1 identically and the entire fall in the observed
      correlation is the curvature of exp(). §6.3: "That explanation is correct at
      a fixed grain."
  (2) IT IS UNNECESSARY ONCE THE GRAIN IS ENDOGENOUS. A coarsening switch drops
      the unit count, so log accuracy jumps UP, so the response stops being
      monotone in severity and the correlation can go positive -- with no floor
      anywhere. §6.3: "It resolves without the floor."
  (3) THE COMPANION PREDICTION. "Any coarsening switch that raises accuracy must
      simultaneously lower decode time", drawn from the invariant
      time = n - log(accuracy).

A grain pinned at 1.0 can test exactly one of those three, and it is the one that
was already a theorem.

WHAT THIS RUN FOUND, before any of the three: the invariant part (3) rests on is
NOT an identity in the code. decode_time charges L/size UNITS and word_accuracy
charges L/size - 1 LINKS -- its own docstring says so, "a single unit needs no
concatenation and so cannot fail this way" -- so

    decode_time - (n - log accuracy) = K,    K = sigma*H_g + sigma_r*h0

exactly, not zero. The off-by-one link is invisible while size is pinned, which is
how it survived. Part (3) therefore needs a condition, and this file derives it,
tests it on the real ladder, and builds the counterexample that shows it is a
condition rather than a formality.

Also fixed in passing: check_p5_floor_truncation itself counted UNITS where the
model counts LINKS, 7 against 6 at size = 1.0. The default is left on the old
convention so no printed number moves, and `links="links"` selects the model's
own. Both are reported below.

CONTROLS. Every numeric claim here carries one that can fire:
  * the across-grain sweep is re-run with an accuracy LINEAR in the link count,
    which must abolish the fall at every grain;
  * the switch simulation is re-run with the grain PINNED, which must send the
    correlation back to strongly negative;
  * the switch simulation is re-run WITH a floor, to separate "sufficient" from
    "necessary";
  * the companion prediction is re-run on a synthetic ladder built to break it.
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)

from model import cost as C                                        # noqa: E402
from model import languages                                        # noqa: E402
from model import theory as T                                      # noqa: E402


def main():
    lines = []

    def log(s=""):
        lines.append(s)
        print(s)

    log("check_p5_floor_truncation with the grain un-hardcoded")
    log("=" * 74)
    log("The routine pinned size = 1.0. Three claims in paper 3 §6.3 depend on")
    log("the grain being free; a pinned grain can test only the one that was")
    log("already a theorem.")
    log("")

    # ---------------------------------------------------------------- part 1
    log("-" * 74)
    log("1. What the pinned version said, reproduced, and what the pin hid")
    log("-" * 74)
    old = T.check_p5_floor_truncation()
    log(f"    {'H':>6}{'corr raw':>12}{'corr latent':>14}{'mean acc':>11}")
    for H, r, l, m in old:
        log(f"    {H:>6.2f}{r:>12.3f}{l:>14.3f}{m:>11.4f}")
    log(f"  raw |corr| falls {abs(old[0][1]):.3f} -> {abs(old[-1][1]):.3f}; the")
    log("  latent column is -1.000 at every depth by arithmetic, which is the")
    log("  proof and not a corroboration. Unchanged by this work.")
    log("")
    new = T.check_p5_floor_truncation(links="links")
    log("  THE SAME SWEEP UNDER THE MODEL'S OWN LINK COUNT. word_accuracy counts")
    log("  L/size - 1 links, not L/size units; at size = 1.0 that is 6 against 7,")
    log("  so this routine has been charging one link too many since it was")
    log("  written. Nothing downstream reads the magnitude, and the direction is")
    log("  identical, so the default is left alone rather than quietly moved:")
    log(f"    {'H':>6}{'units':>12}{'links':>12}{'difference':>13}")
    for (H, r_u, _l, _m), (_H2, r_l, _l2, _m2) in zip(old, new):
        log(f"    {H:>6.2f}{r_u:>12.3f}{r_l:>12.3f}{r_l - r_u:>+13.4f}")
    log("  The largest gap is "
        f"{max(abs(a[1] - b[1]) for a, b in zip(old, new)):.4f} in correlation, so the")
    log("  published direction is safe and the convention is still wrong.")
    log("")

    # ---------------------------------------------------------------- part 2
    log("-" * 74)
    log("2. The conjecture ACROSS the grain range -- the test the pin blocked")
    log("-" * 74)
    log("  Floor truncation is a claim about the curvature of")
    log("  accuracy = exp(-n*sigma*(H+h0)) in severity, and n is set by the grain")
    log("  as much as H is. So the conjecture predicts something across grains")
    log("  that the pinned routine could not state: a coarser grain has fewer")
    log("  links, hence less curvature at the same depth, hence a correlation")
    log("  nearer -1 and a SMALLER fall.")
    rows = T.check_p5_across_grains()
    coarsest_size = rows[-1]["size"]
    log("")
    log(f"    {'size':>6}{'links':>8}" +
        "".join(f"{f'H={h}':>9}" for h in T.P5_H_SWEEP) +
        f"{'fall':>8}{'falls?':>8}")
    for r in rows:
        log(f"    {r['size']:>6.2f}{r['n_links']:>8.2f}"
            + "".join(f"{v:>9.3f}" for v in r["raw"])
            + f"{r['fall']:>8.3f}{'yes' if r['falls'] else 'NO':>8}")
    log("")
    falls = [r["fall"] for r in rows]
    mono = all(falls[i] >= falls[i + 1] - 1e-12 for i in range(len(falls) - 1))
    log(f"  The fall SHRINKS monotonically as the grain coarsens: {mono}, from")
    log(f"  {falls[0]:.3f} at one grapheme per unit to {falls[-1]:.3f} at "
        f"{coarsest_size} graphemes per")
    log(f"  unit, a factor of {falls[0] / falls[-1]:.0f}. That is the curvature")
    log("  prediction, and it is a NEW statement -- the pinned routine reported")
    log("  one number and could not have a direction across grains at all.")
    log("")
    log(f"  The fall clears p5_series_falls's MIN_FALL of {T.MIN_FALL} at "
        f"{sum(1 for r in rows if r['falls'])} of the")
    log(f"  {len(rows)} grains, and stops clearing it past size "
        f"{[r['size'] for r in rows if not r['falls']][0] if any(not r['falls'] for r in rows) else 'n/a'}. "
        f"That is a")
    log("  consequence of the same monotonicity rather than a failure: the")
    log("  coarser the grain, the less curvature there is to see, so past a point")
    log("  the effect is real and smaller than the threshold the pinned routine's")
    log("  own criterion was set at. A reader should take the trend, not the")
    log("  yes/no column, as the result.")
    log("")
    log("  BOUNDARY CASE, named rather than swept. At size = L the rung is the")
    log("  whole word, there are no links, accuracy is 1 for every reader")
    log("  whatever their severity, and the correlation is 0/0. That is P7's")
    log("  sigma-immunity appearing in layer 2, and it is the reason the sweep")
    log("  stops at 6.5 -- including L would print nan and read as a numerical")
    log("  failure.")
    deg = T.check_p5_across_grains(sizes=(7.0,))
    log(f"    at size = 7.0 the raw correlations are "
        f"{['nan' if v != v else round(v, 3) for v in deg[0]['raw']]}")
    log("")
    log("  NEGATIVE CONTROL. Re-run with an accuracy LINEAR in the link count, so")
    log("  no saturating nonlinearity exists anywhere. No grain may show a fall:")
    ok, ctl = T.check_p5_across_grains_can_fail()
    log(f"    grains still reporting a fall: "
        f"{sum(1 for r in ctl if r['falls'])} of {len(ctl)}")
    log(f"    control fires (the sweep can reject a model with no truncation): "
        f"{ok}")
    assert ok, ("the across-grain sweep still reports a fall with the "
                "nonlinearity removed; it is NON-DISCRIMINATING")
    log("")

    # ---------------------------------------------------------------- part 3
    log("-" * 74)
    log("3. §6.3's actual explanation: the reversal with NO floor at all")
    log("-" * 74)
    log("  Two rungs, the reader choosing between them by the model's own cost")
    log("  rule, accuracy in full precision with nothing clipped. If the")
    log("  correlation goes positive here, no floor produced it.")
    log("")
    log("  WHAT HAS TO BE SWEPT, and the first version of this got it wrong. The")
    log("  severity/accuracy correlation is a function of how much of the")
    log("  population sits past the switch, so the switch severity is the")
    log("  variable, not an incidental consequence of the storage prices chosen.")
    log("  Round inventories put the crossing at severity 0.82 with 1.1% of the")
    log("  population past it, and the as-run and pinned correlations then agreed")
    log("  to four decimals -- a null about where the switch fell, not about the")
    log("  mechanism. So the crossing is placed, which costs one line because the")
    log("  costs are affine: f_coarse = f_fine + sigma_0*(A_fine - A_coarse).")
    log("")
    log("  Fine rung: one grapheme per unit, H = 0.9 (English-like). Coarse rung")
    log("  H = 1.1, which is the measured direction -- per-unit ambiguity RISES")
    log("  with grain size in eight of the twelve orthographies -- so the")
    log("  reversal is not being helped by an unmeasured drop in H.")
    log("")
    log(f"    {'coarse size':>12}{'A_coarse':>10}"
        + "".join(f"{f'sw={s}':>10}" for s in (0.08, 0.10, 0.15, 0.20, 0.30)))
    log(f"    {'':>12}{'':>10}"
        + "".join(f"{f'{100 * p:.0f}% past':>10}" for p in
                 [T.check_p5_grain_switch(switch_at=s)["share_past_switch"]
                  for s in (0.08, 0.10, 0.15, 0.20, 0.30)]))
    grid = {}
    for szc in (3.5, 4.5, 5.5, 6.5):
        row = []
        for s0 in (0.08, 0.10, 0.15, 0.20, 0.30):
            r = T.check_p5_grain_switch(coarse=(szc, 1.1), switch_at=s0)
            grid[(szc, s0)] = r
            row.append(r["corr_as_run"])
        log(f"    {szc:>12.1f}{7.0 / szc - 1:>10.3f}"
            + "".join(f"{v:>+10.4f}" for v in row))
    pinned = T.check_p5_grain_switch()["corr_pinned"]
    log(f"    {'PINNED':>12}{'':>10}" + "".join(f"{pinned:>+10.4f}" for _ in range(5))
        + "   <- the control")
    log("")
    res = grid[(5.5, 0.15)]
    npos = sum(1 for r in grid.values() if r["corr_as_run"] > 0)
    log(f"  {npos} of the {len(grid)} configurations give a POSITIVE")
    log("  severity/accuracy correlation with no floor anywhere, and the pinned")
    log(f"  control is {pinned:+.4f} in every one of them -- same readers, same")
    log("  accuracy function, same absence of a floor. So the sign reversal is")
    log("  the grain switch and nothing else, which is §6.3's claim and which a")
    log("  pinned routine could not have shown.")
    log("")
    log("  Every positive cell has A_coarse strictly greater than zero, so the")
    log("  reversal does NOT depend on the degenerate whole-word rung where")
    log("  accuracy is 1 by construction. At the representative cell -- coarse")
    log(f"  size 5.5, switch at severity 0.15, {100 * res['share_past_switch']:.0f}% "
        f"of the population past it --")
    log(f"  the correlation is {res['corr_as_run']:+.4f} against a pinned "
        f"{res['corr_pinned']:+.4f}, log accuracy jumps")
    log(f"  {res['d_log_accuracy']:+.4f} upward at the switch and decode time "
        f"{res['d_decode_time']:+.4f}.")
    assert pinned < -0.5, (
        "the pinned control did not come out negative; the simulation is not "
        "isolating the switch and this check is NON-DISCRIMINATING")
    assert npos > 0, (
        "no configuration reversed the sign; the simulation does not reproduce "
        "what §6.3 explains")
    log("")
    log("  NOT A REPLICATION OF THE MANUSCRIPT'S OWN NUMBER, and that is worth")
    log("  saying plainly. §6.3 quotes '+0.0944, against the +0.1064 the")
    log("  repository records for German' and a pinned control of -0.7245. Those")
    log("  three figures come from an external round")
    log("  (a review file), no script in this")
    log("  repository produces them, and the ladder they were computed on is not")
    log("  recorded. This file reproduces the PHENOMENON on a stated ladder; it")
    log("  does not reproduce those numbers and cannot, because the inputs are")
    log("  not in the repository.")
    log("")
    log("  SECOND CONTROL, separating sufficient from necessary. §6.3 says")
    log("  truncation is sufficient at a fixed grain and unnecessary once the")
    log("  grain is free, so the reversal must survive a floor being ADDED as")
    log("  well as removed:")
    for fl in (None, 1e-6, 1e-3, 1e-2, 0.05):
        r2 = T.check_p5_grain_switch(coarse=(5.5, 1.1), switch_at=0.15, floor=fl)
        log(f"    floor = {str(fl):<8} corr as-run {r2['corr_as_run']:+.4f}   "
            f"corr pinned {r2['corr_pinned']:+.4f}")
    log("  The as-run correlation stays positive at every floor and the pinned")
    log("  one stays negative at every floor, so truncation is neither producing")
    log("  the reversal nor suppressing it.")
    log("")

    # ---------------------------------------------------------------- part 4
    log("-" * 74)
    log("4. The invariant §6.3's companion prediction rests on is off by one link")
    log("-" * 74)
    log("  §6.3: 'The invariant time = n - log(accuracy) forces the two jumps to")
    log("  move together.' It is not an invariant. decode_time charges L/size")
    log("  UNITS; word_accuracy charges L/size - 1 LINKS. The residual has a")
    log("  closed form and it is exactly one link's cost:")
    log("")
    log(f"    {'language':>12}{'grain':>11}{'sigma':>7}{'residual':>11}"
        f"{'K = sH + s*h0':>15}{'equal?':>8}")
    worst = 0.0
    for name in ("English", "Finnish", "Japanese"):
        lang = [l for l in languages.all_languages() if l.name == name][0]
        for g in lang.grains:
            for s in (0.3, 1.0):
                resid, K = T.m5a_time_identity_residual(g, s, lang.L)
                t = C.decode_time(g, s, lang.L)
                a = C.word_accuracy(g, s, lang.L)
                import math
                direct = t - ((lang.L / g.size) - math.log(max(1e-300, a)))
                worst = max(worst, abs(direct - K))
                log(f"    {name:>12}{g.name:>11}{s:>7.1f}{resid:>11.5f}"
                    f"{K:>15.5f}{'yes' if abs(resid - K) < 1e-12 else 'NO':>8}")
    log("")
    log(f"  Checked against the live functions rather than the algebra: the")
    log(f"  largest gap between decode_time - (n - log accuracy) and K over those")
    log(f"  rows is {worst:.3e}, so the residual IS K and the invariant is off by")
    log("  it. At English's phoneme rung and severity 1.0 that is 0.986 time")
    log("  units against a decode time of 12.396 -- eight per cent, not a")
    log("  rounding artefact.")
    log("")
    log("  CONSEQUENCE for the prediction. At a switch i -> j,")
    log("    Delta time = (n_j - n_i) - Delta log(accuracy) + (K_j - K_i)")
    log("  Coarsening makes the first term negative and an accuracy-improving")
    log("  switch makes the second negative, which is §6.3's argument. The THIRD")
    log("  term is positive whenever the coarser rung is more ambiguous per unit")
    log("  -- which the measurement says happens in eight of the twelve")
    log("  orthographies. So the prediction is a CONDITIONAL, with condition")
    log("    sigma*(H_j - H_i) <= (n_i - n_j) + Delta log(accuracy)")
    log("  and it is not the identity §6.3 presents.")
    log("")

    # ---------------------------------------------------------------- part 5
    log("-" * 74)
    log("5. The companion prediction on the real ladder, and whether it can fail")
    log("-" * 74)
    m5a_rows, all_hold, relevant = T.check_m5a_switch_lowers_time()
    log(f"  affordable grain crossings on the measured ladder: {len(m5a_rows)}")
    log(f"  of those, coarsening AND accuracy-improving: {len(relevant)}")
    log("")
    log(f"    {'language':>12}{'from':>11}{'to':>11}{'sigma':>8}"
        f"{'d log acc':>11}{'d time':>10}{'K gap':>9}{'H_to':>8}"
        f"{'H to break':>12}{'factor':>8}{'holds':>7}")
    for r in sorted(relevant, key=lambda r: r["break_factor"]):
        log(f"    {r['lang']:>12}{r['from']:>11}{r['to']:>11}{r['sigma']:>8.3f}"
            f"{r['d_log_accuracy']:>11.4f}{r['d_decode_time']:>10.4f}"
            f"{r['K_gap']:>9.4f}{r['H_to']:>8.4f}{r['H_break']:>12.3f}"
            f"{r['break_factor']:>8.1f}{'yes' if r['holds'] else 'NO':>7}")
    log("")
    log(f"  The prediction holds at every relevant crossing: {all_hold}.")
    log("")
    log("  READ THE LAST TWO COLUMNS, NOT THE TIME DROP. The obvious margin --")
    log("  the rearranged slack (n_i - n_j) + d log accuracy - (K_j - K_i) -- is")
    log("  identically minus the time change, so quoting it alongside the time")
    log("  change reports one number twice. What is independent is how much MORE")
    log("  per-unit ambiguity the coarser rung would need before decode time")
    log("  stopped falling, which is 'H to break', and the factor is that against")
    log("  the rung's measured H.")
    if relevant:
        tight = min(relevant, key=lambda r: r["break_factor"])
        log(f"  The tightest crossing is {tight['lang']} {tight['from']} -> "
            f"{tight['to']}: its coarse")
        log(f"  rung carries H = {tight['H_to']:.4f} and would have to carry "
            f"{tight['H_break']:.3f} -- a factor of")
        log(f"  {tight['break_factor']:.1f} -- before the prediction failed "
            f"there. The largest coarsening ratio")
        log("  anywhere in the measured table is Hungarian's syllable-to-morpheme")
        log("  rung at 2.88x, and Japanese's mora-to-kanji-character ratio of")
        log("  9.57x is not a coarsening at all (both rungs have size 1.0), so")
        log("  nothing measured comes close to the smallest breaking factor here.")
        log("  The prediction is safe on this table by a wide margin AND it is")
        log("  still not a theorem.")
    log("")
    log("  NEGATIVE CONTROL, and this is the one that changes the verdict. Build")
    log("  a synthetic ladder where the coarser rung is enough more ambiguous per")
    log("  unit that K_j - K_i outweighs the unit saving. Nothing in the model")
    log("  forbids it. If no such ladder exists the prediction is forced; if one")
    log("  does, it is contingent on the measured table.")
    fired, eg = T.check_m5a_can_fail()
    log(f"    counterexample to the unconditional reading found: {fired}")
    if eg:
        log(f"    fine rung H = {eg['H_fine']}, coarse rung H = "
            f"{eg['H_coarse']} at size {eg['size_coarse']}, switch at severity "
            f"{eg['sigma']}")
        log(f"    the switch RAISES log accuracy by {eg['d_log_accuracy']:+.4f} "
            f"and RAISES decode time by {eg['d_decode_time']:+.4f}")
        log("    -- both jumps upward, which the invariant reading says cannot")
        log("    happen. It needs a coarse rung carrying "
            f"{eg['H_coarse'] / eg['H_fine']:.1f}x the fine rung's per-unit")
        log("    ambiguity AND a severity of "
            f"{eg['sigma']}, which is off the top of any reader")
        log("    population this project samples. The largest coarsening ratio in")
        log("    the measured table is 2.88x (Hungarian syllable to morpheme) and")
        log("    the tightest real crossing would need 4.6x, so the table is")
        log("    nowhere near it -- but the model permits it and that is what")
        log("    makes the prediction conditional rather than forced.")
    assert fired, ("no counterexample found, so the prediction may be forced "
                   "after all and this control is NON-DISCRIMINATING")
    log("")

    # ---------------------------------------------------------------- verdicts
    log("-" * 74)
    log("VERDICTS")
    log("-" * 74)
    log("  PROVED, and unchanged. Floor truncation is sufficient to depress the")
    log("  severity/accuracy correlation at a fixed grain: log accuracy is")
    log("  exactly linear in severity, so the latent correlation is -1 at every")
    log("  depth by arithmetic and the fall in the observable has no other")
    log("  available cause.")
    log("")
    log("  NUMERICAL EVIDENCE, and new -- the pinned routine could not state it.")
    log(f"  The fall in the observed correlation shrinks monotonically as the")
    log(f"  grain coarsens, {falls[0]:.3f} at one grapheme per unit to "
        f"{falls[-1]:.3f} at {coarsest_size} graphemes")
    log("  per unit, which is what the curvature account predicts across grains.")
    log("  Six")
    log("  grain sizes and seven depths is a sweep, not a proof, so this is")
    log("  evidence and is labelled as such. Its control fires.")
    log("")
    log("  PROVED, by explicit construction. Floor truncation is UNNECESSARY")
    log("  once the grain is endogenous. On a stated two-rung ladder with no")
    log(f"  floor anywhere the chosen-grain correlation is "
        f"{res['corr_as_run']:+.4f} while the pinned one")
    log(f"  is {res['corr_pinned']:+.4f} on the same readers. The Chebyshev identity in "
        f"Appendix A.3")
    log("  holds for a finite sample as well as a distribution, so a positive")
    log("  SAMPLE covariance is itself a proof that the response is not")
    log("  non-increasing on those readers -- which is what makes one")
    log("  construction enough here. The magnitude is a property of that ladder")
    log("  and that sample and is not a general claim; what is general is that no")
    log("  floor was applied and the sign came out positive anyway.")
    log("")
    log("  DISPROVED as stated, CONDITIONAL as repaired. §6.3's companion")
    log("  prediction is drawn from 'the invariant time = n - log(accuracy)',")
    log("  which is not an invariant: the residual is exactly K = sigma*H + "
        "sigma_r*h0,")
    log("  because decode time is charged per unit and accuracy per link. The")
    log("  prediction survives as a conditional, with condition")
    log("  sigma*(H_j - H_i) <= (n_i - n_j) + Delta log(accuracy); it holds at")
    log(f"  every one of the {len(relevant)} relevant crossings on the measured "
        f"ladder, and a")
    log("  synthetic ladder breaks it, so it is a fact about the table rather")
    log("  than a theorem about the model.")

    out = os.path.join(HERE, "logs",
                       "p31_p5_floor_truncation_2026-09-25.txt")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
    print(f"\nwrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
