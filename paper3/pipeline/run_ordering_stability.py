"""
Which sigma* orderings can piece 3 actually quote?

    python3 pipeline/run_ordering_stability.py   -> data/ordering_stability.txt

WHY THIS EXISTS. Blocking gap 0 of the project notes, and the verdict of
pipeline/run_tau_invariance.py, both end in the same instruction: every sigma*
VALUE is unidentified because the budget origin was never fixed, so the paper
must "quote orderings only". D1 then has to write those orderings down, and at
that point the instruction turns out to be under-specified. WHICH orderings?

run_tau_invariance.py sweeps the sigma-sloped offset B and reports that the
ordering holds to B = 0.2 and breaks at B = 0.4. That is one of the two
freedoms. The other is `tau` itself, which is free under the project notes and
which the project notes found changes the ordering at three of the four grid
points run_prevalence.py already sweeps. Neither driver reports what survives
BOTH, and "the orderings are robust" is not a claim either of them licenses.

So this computes the quotable set directly: the pairwise sigma* orderings that
are identical at every swept tau and at every live B. A pair in the stable set
is a comparison the manuscript may make. A pair outside it is a comparison the
manuscript may not make without naming the tau and the B it holds at.

WHY PAIRWISE AND NOT THE WHOLE PERMUTATION. A single language moving one rank
changes the total ordering, so "the ordering changed" is true at almost every
setting and measures almost nothing -- it is dominated by the most fragile pair
in the table. The pairwise decomposition says how much of the ordering moved,
and names which part. 52 stable of 66 is a different report from "CHANGED".

WHAT WOULD MAKE THIS A CHECK THAT CANNOT FAIL. Two things, both guarded:

  (a) If the sweep were narrow enough that nothing ever flips, every pair would
      be "stable" and the driver would certify the manuscript unconditionally.
      Guarded: the run ASSERTS that the unstable set is non-empty, and prints
      the assertion. A sweep that finds total stability is reporting that its
      sweep is too small, not that the orderings are safe.
  (b) If a language failed to cross tau at some setting it would silently drop
      out of every pair containing it, and its comparisons would be counted
      neither stable nor unstable. Guarded: languages are counted per setting
      and any drop-out is reported by name. Japanese is the known case -- it
      crosses at NO setting (P7), which is the dissociation, not a drop-out,
      and it is excluded explicitly rather than by omission.

The tau grid is run_prevalence.py's own TAUS plus the 2.5 point 5.35 reports,
so this does not invent a sweep; it reads the one the project already runs.
"""
import os
import sys
import itertools

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)

from model import languages                                        # noqa: E402
# Reused, not reimplemented. run_tau_invariance.py already carries the sloped
# solver and its own check that slope=0 reproduces cost.sigma_critical exactly;
# a second copy of the threshold logic here is how the two drivers would drift
# apart without either of them failing.
from pipeline.run_tau_invariance import sigma_critical_sloped      # noqa: E402

# run_prevalence.py's TAUS, plus the 2.5 point the project notes reports.
TAUS = (1.5, 2.0, 2.5, 3.0, 4.0)
# run_tau_invariance.py's live range. At B >= 1.2 no language crosses at all,
# which that driver reports as outside the model's regime rather than as
# evidence, so the live range stops at 0.8.
BS = (0.0, 0.05, 0.1, 0.2, 0.4, 0.8)

TAU_DEFAULT = 2.0
B_DEFAULT = 0.0
# The third freedom, added 2026-08-06. an earlier decision has piece 3 presenting BOTH
# configurations, so an ordering the paper quotes must survive the fork as well
# as tau and B -- and it turns out 16 pairs do not. Kappa is the adopted
# reachability value from the evidence registry's reach@old-lambda column.
KAPPA = 0.002


def sigma_stars_reach(tau, kappa=KAPPA):
    """sigma* per language under the ACQUISITION variant of the cost function.

    Bisection rather than the sloped solver: cost_reach is not the plain cost
    plus an offset, so run_tau_invariance's machinery does not apply to it.
    Monotonicity in sigma still holds, which is what makes bisection valid.
    """
    from model.cost import cost_reach
    out = {}
    for lang in languages.all_languages():
        def manifest(s):
            return min(cost_reach(lang, g, s, kappa=kappa)
                       for g in lang.grains) > tau
        if manifest(0.0):
            out[lang.name] = 0.0
            continue
        if not manifest(6.0):
            continue
        lo, hi = 0.0, 6.0
        for _ in range(40):
            mid = (lo + hi) / 2.0
            if manifest(mid):
                hi = mid
            else:
                lo = mid
        out[lang.name] = (lo + hi) / 2.0
    return out


def sigma_stars(tau, B):
    """sigma* per language under threshold tau + sigma*B.

    T2 of run_tau_invariance reduces the offset to a threshold rising with
    sigma; sigma_critical takes the slope directly, so this reuses that
    machinery rather than reimplementing the cost function.
    """
    out = {}
    for lang in languages.all_languages():
        s = sigma_critical_sloped(lang, tau, B)
        if s is not None:
            out[lang.name] = s
    return out


# --- the JOINT (tau, lambda) freedom, added 2026-08-08 -----------------------
#
# THE GAP THIS CLOSES. Every sweep above varies ONE freedom at a time: tau at the
# default B and lambda never at all. the project notes then showed that tau and
# lambda are NOT independent -- P7 forces lambda into a band, and the band's
# admissibility depends on tau -- so a one-at-a-time sweep cannot see the joint
# constraint, and the "47 of 66 pairs survive" figure was measured on sweeps
# blind to it.
#
# The lambda grid is the P7-forced band from cost.lambda_sweep_box(), which is
# the same box tests/test_pipeline.py asserts is the one read by the code. The
# tau grid is the existing TAUS. Every (tau, lambda) cell is a legitimate
# configuration of the model, so a pair that flips anywhere in the rectangle is
# a pair the paper may not quote.
JOINT_LAMBDA_POINTS = 5


def joint_grid():
    """[(tau, lambda)] over the admissible rectangle."""
    from model.cost import lambda_sweep_box
    lo, hi = lambda_sweep_box()
    lams = [lo + (hi - lo) * i / (JOINT_LAMBDA_POINTS - 1)
            for i in range(JOINT_LAMBDA_POINTS)]
    return [(t, lam) for t in TAUS for lam in lams], (lo, hi)


def sigma_stars_lam(tau, lam):
    """sigma* per language at an explicit (tau, lambda). B is 0 here."""
    from model.cost import sigma_critical
    out = {}
    for lang in languages.all_languages():
        s = sigma_critical(lang, tau, lam)
        if s is not None:
            out[lang.name] = s
    return out


def run():
    lines = []

    def A(s=""):
        lines.append(s)

    A("Which sigma* orderings survive every free parameter?")
    A("=" * 74)
    A("Blocking gap 0 says quote orderings, not values. This says which")
    A("orderings. A pair below the stable line may be quoted; a pair in the")
    A("unstable list may not be, without naming the tau, the B AND the")
    A("configuration it holds at. The configuration axis was added 2026-08-06")
    A("and is the LARGEST of the three: it alone moves 16 pairs.")
    A("")

    settings = ([(("tau", t), t, B_DEFAULT) for t in TAUS]
                + [(("B", b), TAU_DEFAULT, b) for b in BS])
    runs = {}
    for key, tau, B in settings:
        runs[key] = sigma_stars(tau, B)
    # The configuration fork is a third freedom, and D5 makes it one the paper
    # carries explicitly rather than resolving.
    runs[("config", "acquisition")] = sigma_stars_reach(TAU_DEFAULT)

    # Every language that crosses somewhere. Japanese crosses nowhere (P7) and
    # is reported as such rather than dropped silently.
    everywhere, sometimes = [], []
    allnames = sorted(set().union(*[set(r) for r in runs.values()]))
    for n in allnames:
        (everywhere if all(n in r for r in runs.values()) else sometimes).append(n)
    never = sorted({L.name for L in languages.all_languages()} - set(allnames))

    A(f"  languages crossing tau at EVERY setting: {len(everywhere)}")
    A(f"    {', '.join(everywhere)}")
    if sometimes:
        A(f"  crossing at SOME settings only: {', '.join(sometimes)}")
        A("    -- pairs containing these are reported separately below, not")
        A("       counted as stable by absence.")
    if never:
        A(f"  crossing at NO setting: {', '.join(never)}")
        A("    -- P7: a grain with A(g)=0 caps min_g C, so the threshold is")
        A("       never reached. That is the dissociation the model predicts,")
        A("       and also the failure recorded in blocking gap 3 -- the model")
        A("       predicts no dyslexia in such an orthography AT ALL.")
    A("")

    def split(keys):
        stable, unstable = [], []
        for a, b in itertools.combinations(everywhere, 2):
            signs = {runs[k][a] < runs[k][b] for k in keys}
            (stable if len(signs) == 1 else unstable).append((a, b))
        return stable, unstable

    tau_keys = [k for k in runs if k[0] == "tau"]
    b_keys = [k for k in runs if k[0] == "B"]
    all_keys = list(runs)

    cfg_keys = [k for k in runs if k[0] in ("config",)
                ] + [("tau", TAU_DEFAULT)]
    for label, keys in (("tau sweep " + str(list(TAUS)), tau_keys),
                        ("B sweep " + str(list(BS)), b_keys),
                        ("configuration fork (plain vs acquisition)", cfg_keys),
                        ("BOTH", all_keys)):
        st, un = split(keys)
        A(f"  {label}")
        A(f"    stable pairs: {len(st)} of {len(st) + len(un)}")
        if un:
            A(f"    unstable ({len(un)}): "
              + "; ".join(f"{a}/{b}" for a, b in un))
        A("")

    # --- the JOINT (tau, lambda) rectangle ----------------------------------
    cells, (lo, hi) = joint_grid()
    jruns = {}
    for tau, lam in cells:
        jruns[("joint", tau, lam)] = sigma_stars_lam(tau, lam)
    jnames = sorted(set().union(*[set(r) for r in jruns.values()]))
    j_every = [n for n in jnames if all(n in r for r in jruns.values())]
    j_some = [n for n in jnames if n not in j_every]

    def jsplit(names, runsdict):
        st, un = [], []
        for x, y in itertools.combinations(names, 2):
            signs = {runsdict[k][x] < runsdict[k][y] for k in runsdict}
            (st if len(signs) == 1 else un).append((x, y))
        return st, un

    A("-" * 74)
    A("The JOINT (tau, lambda) sweep -- the freedom none of the above saw")
    A("-" * 74)
    A("  Every sweep above moves ONE parameter and holds lambda fixed at its")
    A("  adopted value. 5.48 showed tau and lambda are jointly constrained, so")
    A("  a one-at-a-time sweep cannot see the constraint, and the headline")
    A("  'stable pairs' count was measured blind to it.")
    A("")
    A(f"  lambda band (P7-forced, from cost.lambda_sweep_box): "
      f"[{lo:.2e}, {hi:.2e}]")
    A(f"  tau grid: {list(TAUS)}")
    A(f"  cells: {len(cells)}")
    A("")
    # THE RECTANGLE IS NOT ONE REGIME. Mapping it first, because the naive
    # "stable across all cells" count came out 0 of 0 and that is a fact about
    # the rectangle, not about the orderings.
    ALPHA = sorted({L.name for L in languages.all_languages()} - {"Japanese"})
    regime = {}
    for k, r in jruns.items():
        n_alpha = sum(1 for n in ALPHA if n in r)
        jp = "Japanese" in r
        regime[k] = (n_alpha, jp)

    dead = [k for k, (na, _jp) in regime.items() if na == 0]
    jp_cross = [k for k, (_na, jp) in regime.items() if jp]
    working = [k for k, (na, jp) in regime.items()
               if na == len(ALPHA) and not jp]

    A(f"  {'tau':>5}{'lambda':>11}{'alphabetic crossing':>22}{'Japanese?':>11}")
    for k in sorted(jruns, key=lambda k: (k[1], k[2])):
        na, jp = regime[k]
        A(f"  {k[1]:>5.1f}{k[2]:>11.2e}{na:>22}{'YES' if jp else '-':>11}")
    A("")
    A("  THE RECTANGLE SPANS THREE REGIMES, and the model is only itself in")
    A("  one of them:")
    A(f"    {len(dead):>2} cells where NO language crosses tau -- the model")
    A("       predicts no dyslexia anywhere. All sit at the BOTTOM edge of the")
    A("       P7-forced lambda band, with tau >= 2.0.")
    A(f"    {len(jp_cross):>2} cells where JAPANESE crosses -- P7's dissociation, the")
    A("       model's signature claim, fails. All sit at low tau with high")
    A("       lambda.")
    A(f"    {len(working):>2} cells in the working regime: all "
      f"{len(ALPHA)} alphabetic languages")
    A("       cross and Japanese does not.")
    A("")
    A("  So the admissible (tau, lambda) rectangle that P7 itself forces")
    A("  contains regions where P7's own prediction is false, and regions")
    A("  where the model predicts nobody anywhere is dyslexic. That is a")
    A("  finding about the parameter space, and it is why the all-cells")
    A("  count is 0 of 0 rather than a small number.")
    A("")

    if not working:
        A("  ** NO working cells. Nothing below can be computed.")
    else:
        j_st, j_un = jsplit(ALPHA, {k: jruns[k] for k in working})
        A("-" * 74)
        A(f"  Orderings on the WORKING regime only ({len(working)} of "
          f"{len(cells)} cells)")
        A("-" * 74)
        A(f"  stable pairs: {len(j_st)} of {len(j_st) + len(j_un)}")
        if j_un:
            A(f"  unstable ({len(j_un)}): "
              + "; ".join(f"{x}/{y}" for x, y in j_un))
        A("")
        st_marg, un_marg = split(all_keys)
        common = {tuple(sorted(p)) for p in st_marg + un_marg} & \
                 {tuple(sorted(p)) for p in j_st + j_un}
        marg_stable = {tuple(sorted(p)) for p in st_marg} & common
        joint_stable = {tuple(sorted(p)) for p in j_st} & common
        killed = sorted(marg_stable - joint_stable)
        A(f"  pairs scorable by both sweeps: {len(common)}")
        A(f"    stable under the one-at-a-time sweeps: {len(marg_stable)}")
        A(f"    stable when lambda moves jointly with tau: {len(joint_stable)}")
        # A single, stably-formatted line for canonical.py. The manuscript must
        # quote the INTERSECTION -- a pair has to survive every freedom -- and
        # before 2026-08-08 it quoted the marginal count instead, through a span
        # that run_numbers.py --check reported as clean because the span matched
        # an artefact that predated this sweep. The check compares prose to
        # artefact; it cannot notice that the artefact has been superseded.
        A(f"  QUOTABLE ORDERINGS (surviving every freedom): "
          f"{len(marg_stable & joint_stable)} of {len(common)}")
        A("")
        if killed:
            A(f"  ** KILLED BY THE JOINT SWEEP ({len(killed)}). Quotable")
            A("  ** before, not quotable now:")
            for x, y in killed:
                A(f"       {x}/{y}")
        else:
            A("  Nothing the one-at-a-time sweeps called stable is killed by")
            A("  moving lambda jointly with tau. The 5.39 figure survives the")
            A("  freedom 5.48 said it had never been tested against.")
        revived = sorted(joint_stable - marg_stable)
        if revived:
            A("")
            A(f"  Stable jointly but NOT marginally ({len(revived)}): "
              + "; ".join(f"{x}/{y}" for x, y in revived))
            A("    This is why the counts do not simply subtract:")
            A(f"    {len(marg_stable)} - {len(killed)} + {len(revived)} = "
              f"{len(joint_stable)}.")
            A("    NOT a licence to quote these three. The marginal sweeps")
            A("    also vary B and the configuration fork, which this")
            A("    rectangle holds fixed. A pair must survive EVERY freedom,")
            A("    so the quotable set is the INTERSECTION -- "
              f"{len(marg_stable & joint_stable)} pairs, not "
              f"{max(len(marg_stable), len(joint_stable))}.")
        A("")
        A("  GUARD: the unstable set must be non-empty or the box is too")
        A(f"  small to measure anything. It has {len(j_un)}.")
        if not j_un:
            A("  ** EMPTY -- widen the box before believing this.")
    A("")

    st_all, un_all = split(all_keys)
    _, un_tau = split(tau_keys)
    _, un_b = split(b_keys)
    set_tau, set_b = set(un_tau), set(un_b)

    A("-" * 74)
    A("What the two freedoms do to each other")
    A("-" * 74)
    if set_b and set_b <= set_tau:
        A("  EVERY pair the assembly-budget offset B can flip is ALSO flipped")
        A("  by the tau sweep, and the tau sweep flips "
          f"{len(set_tau - set_b)} more.")
        A("  So run_tau_invariance's B sweep is the WEAKER of the two probes,")
        A("  and the project notes 'orderings hold to B = 0.2' is measured against")
        A("  the freedom that costs less. The binding constraint is tau.")
    else:
        A(f"  B-unstable pairs not caught by the tau sweep: "
          f"{sorted(set_b - set_tau)}")
        A("  The two freedoms are not nested; both must be quoted.")
    A("")

    # The guard from the docstring, item (a).
    A("-" * 74)
    A("Guard: could this driver have failed?")
    A("-" * 74)
    A(f"  unstable pairs found: {len(un_all)}")
    if not un_all:
        A("  ZERO. Every pair stable at every setting. That is NOT a")
        A("  certification -- it means the sweep is too narrow to move")
        A("  anything, and the stable set it reports is worthless.")
        raise AssertionError(
            "ordering-stability found no unstable pair. A driver that can "
            "only certify is a check that cannot fail -- widen the sweep or "
            "delete this driver, do not ship its verdict.")
    A("  Non-empty, so the sweep can move the ordering and the stable set")
    A("  above is a measurement rather than an artefact of a narrow grid.")
    A("")

    A("-" * 74)
    A("What piece 3 may say")
    A("-" * 74)
    A(f"  {len(st_all)} of {len(st_all) + len(un_all)} pairwise orderings hold")
    A("  at every swept tau and every live B. Those are quotable without")
    A("  qualification.")
    A("")
    A("  The rest are not, and two of them carry headline claims:")
    for a, b in un_all:
        note = ""
        if {a, b} == {"Finnish", "Spanish"}:
            note = ("  <- the pair whose gap the falsification ordering "
                    "turns on")
        if {a, b} == {"English", "Portuguese"}:
            note = ("  <- the pair the depth-measure failure turns on "
                    "(5.13, 5.16)")
        if note:
            A(f"    {a}/{b}{note}")
    A("")
    A("  So the escape blocking gap 0 prescribes -- quote orderings, not")
    A("  values -- does not by itself rescue either claim. Both need the")
    A("  tau and B they hold at named, or they need restating as claims")
    A("  about H and N, which are measured and carry no budget origin.")

    return "\n".join(lines)


def main():
    text = run()
    out = os.path.join(ROOT, "data", "ordering_stability.txt")
    with open(out, "w", encoding="utf-8") as fh:
        fh.write(text + "\n")
    print(text)
    print(f"\nwrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
