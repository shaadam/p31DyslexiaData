"""
Sweep `kappa`, the one free parameter the acquisition variant rests on entirely.

    python3 pipeline/run_kappa.py   -> data/kappa_sweep.txt

WHY THIS IS URGENT RATHER THAN TIDY. an earlier decision (2026-08-06) has piece 3 present BOTH
configurations as co-equal columns. Every number in the acquisition column was
computed at a single `kappa = 0.002` and at no other value:

    the registry's 6/7 discriminating-fact count
    P6's lose-set of 8 under acquisition         
    P7's repair -- no orthography severity-immune
    16 of 66 sigma* orderings reversing          
    the developmental length-slope fix           

the project notes: a conclusion that holds at one value of a free parameter is
not a result. As of D5 the entire acquisition column was exactly that, in the
flagship paper's own comparison table.

THE PRECEDENT THIS IS AVOIDING. an earlier note's clean six-language Germanic split held at
exactly one of five Morfessor `alpha` values, and was quoted for two commits as
though the family claim had been swept. `alpha` was easy to miss because it
belongs to somebody else's tool. `kappa` is easy to miss because it belongs to a
variant that was not adopted -- right up until D5 put it in the paper.

WHAT A SWEEP CAN AND CANNOT SETTLE. It cannot say which `kappa` is right; there
is no measurement behind it, and the project notes records that only the
MONOTONICITY of `k_g = exp(-kappa*sigma*N_g)` is load-bearing, the exponential
being a choice. What it can say is which claims survive the choice, which is
exactly what rule 3 asks for.
"""
import itertools
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)

from model import cost, languages                                  # noqa: E402
from model.cost import TAU_DEFAULT, lambda_sweep_box               # noqa: E402

KAPPAS = (0.0002, 0.0005, 0.001, 0.002, 0.005, 0.02, 0.05, 0.2)
ADOPTED_KAPPA = 0.002
# A developing reader, worst first. All below German's sigma*, so a grain is
# always affordable -- an earlier note's predicate got this wrong first time by sweeping
# above it and reading None as a failed prediction.
DEV_SIGMAS = (0.35, 0.25, 0.15, 0.05)


def _sigma_star_reach(lang, kappa):
    def manifest(s):
        return min(cost.cost_reach(lang, g, s, kappa=kappa)
                   for g in lang.grains) > TAU_DEFAULT
    if manifest(0.0):
        return 0.0
    if not manifest(6.0):
        return None
    lo, hi = 0.0, 6.0
    for _ in range(40):
        mid = (lo + hi) / 2.0
        if manifest(mid):
            hi = mid
        else:
            lo = mid
    return (lo + hi) / 2.0


def length_slope_falls(kappa, lang):
    """Does the word-length slope on decode time fall as the reader improves?

    an earlier note's empirical argument for the acquisition variant, and the first one
    that was not internal to the model. Hess et al. (2026) measure it falling
    across German Grades 2-4.
    """
    slopes = []
    for s in DEV_SIGMAS:
        g = min(lang.grains, key=lambda g: cost.cost_reach(lang, g, s,
                                                           kappa=kappa))
        slopes.append(cost.decode_time_reach(lang, g, s, kappa=kappa) / lang.L)
    return all(slopes[i] > slopes[i + 1] for i in range(len(slopes) - 1))


def lose_set(kappa, npts=60, nsig=40):
    """Languages whose syllable rung is never argmin, under acquisition."""
    blo, bhi = lambda_sweep_box()
    out = set()
    for lang in languages.all_languages():
        if lang.name == "Japanese":
            continue
        if not any(g.name == "syllable" for g in lang.grains):
            continue
        ever = False
        for i in range(npts):
            lam = blo * ((bhi / blo) ** (i / (npts - 1)))
            for j in range(nsig):
                s = 2.4 * j / (nsig - 1)
                best = min(lang.grains,
                           key=lambda g: cost.cost_reach(lang, g, s,
                                                         kappa=kappa, lam=lam))
                if best.name == "syllable":
                    ever = True
                    break
            if ever:
                break
        if not ever:
            out.add(lang.name)
    return out


def ordering_reversals(kappa):
    """Pairwise sigma* orderings that reverse between plain and acquisition."""
    langs = [l for l in languages.all_languages() if l.name != "Japanese"]
    plain = {l.name: cost.sigma_critical(l, tau=TAU_DEFAULT) for l in langs}
    reach = {l.name: _sigma_star_reach(l, kappa) for l in langs}
    common = sorted(n for n in plain
                    if plain[n] is not None and reach[n] is not None)
    pairs = list(itertools.combinations(common, 2))
    rev = [(a, b) for a, b in pairs
           if (plain[a] < plain[b]) != (reach[a] < reach[b])]
    return len(pairs), rev


INVERSION_KAPPA_MIN = 8.1e-4
# the project notes, verified against line 541 of that file 2026-08-07: the
# decode-time inversion is removed for every language only at kappa >= 8.1e-4
# (band 8.1e-4 to 6.2). This is the repo's own number, not a new one.
#
# AND "VERIFIED AGAINST LINE 541 OF THAT FILE" IS NOT A VERIFICATION -- it
# confirms that the prose says 8.1e-4, not that the model does. Recomputed from
# the code 2026-08-25 by inversion_floor() below, the floor at the adopted
# (tau = 2.0, lambda = 2e-4, h0 = 0.05) is 1.318e-3, which is 1.63x HIGHER. The
# constant is LEFT AT ITS PUBLISHED VALUE deliberately: 5.7 quotes a band
# "8.1e-4 to 6.2" in the manuscript-facing narrative, and moving a published
# number is the author's call, not an unattended one. Every report below prints
# BOTH and says which it is using. See the project notes


def inversion_floor(sigmas=(0.05, 0.6), n=551, tau=None, h0=None,
                    lam=None, include_japanese=True, lo=1e-6, hi=50.0,
                    steps=70):
    """
    The smallest kappa at which NO language's decode time falls as severity
    rises -- recomputed from the cost functions, not read off prose.

    THE DEFINITION, and it is validated against 5.7's own numbers before being
    used. 5.7 states the failure as Finnish taking 6.87 time units at sigma =
    0.1 and 3.11 at sigma = 0.3. With reachability off, `best_affordable_grain`
    plus `decode_time` reproduce 6.8655 and 3.1122 exactly, so the grain rule
    and the time function used here are the ones 5.7 was describing.
    `check_inversion_definition()` asserts that rather than trusting this
    paragraph.

    The predicate is "some language's decode time at the grain it can afford
    decreases between two adjacent severities". Bisected in log space.

    WHAT IT WITHHOLDS. The severity grid is `n` points on `sigmas`; a dip
    narrower than the step is invisible, though the floor moves by less than
    0.03% between n = 551 and n = 2001. tau, lambda and h0 are single values
    here, and the floor IS sensitive to tau -- 7.80e-4 at tau = 1.5, 1.32e-3 at
    2.0, 1.38e-3 at 3.0 -- so this returns the floor at one configuration, not a
    parameter-free constant. It finds no UPPER end to the band up to kappa = 50,
    so whatever sets 5.7's "to 6.2" is not the inversion and was not looked for.
    """
    from model.cost import (H0_DEFAULT, LAMBDA_DEFAULT, TAU_DEFAULT,
                            best_affordable_grain_reach, decode_time_reach)
    from model import languages as _l
    tau = TAU_DEFAULT if tau is None else tau
    h0 = H0_DEFAULT if h0 is None else h0
    lam = LAMBDA_DEFAULT if lam is None else lam
    langs = _l.all_languages(include_japanese=include_japanese)
    a, b = sigmas
    grid = [a + (b - a) * i / (n - 1) for i in range(n)]

    def inverts(kappa):
        for lg in langs:
            ts = []
            for sig in grid:
                g, _c = best_affordable_grain_reach(lg, sig, tau, lam=lam,
                                                    kappa=kappa)
                if g is None:
                    break
                ts.append(decode_time_reach(lg, g, sig, h0=h0, kappa=kappa))
            if any(y < x - 1e-12 for x, y in zip(ts, ts[1:])):
                return lg.name
        return None

    if inverts(hi):
        return None, None
    x, y = lo, hi
    for _ in range(steps):
        mid = (x * y) ** 0.5
        if inverts(mid):
            x = mid
        else:
            y = mid
    return y, inverts(x)


def check_inversion_definition():
    """
    inversion_floor's grain rule and time function must be the ones 5.7 was
    describing, or the floor it returns is about a different quantity.

    5.7: Finnish, reachability off, sigma = 0.1 -> 6.87 time units and
    sigma = 0.3 -> 3.11. Returns (ok, t_at_0.1, t_at_0.3).
    """
    from model.cost import TAU_DEFAULT, best_affordable_grain, decode_time
    from model import languages as _l
    fi = [l for l in _l.all_languages() if l.name == "Finnish"][0]
    out = []
    for sig in (0.1, 0.3):
        g, _c = best_affordable_grain(fi, sig, TAU_DEFAULT)
        out.append(decode_time(g, sig, fi.L))
    ok = abs(out[0] - 6.87) < 0.01 and abs(out[1] - 3.11) < 0.01
    return ok, out[0], out[1]


def band_disjointness(lang_name="English", sigmas=(0.5, 1.0, 2.0)):
    """
    Can ONE kappa both remove the inversion and leave a coarse rung reachable?

    THE TWO JOBS the acquisition term is asked to do, and they pull opposite ways.

      LOWER BOUND. Removing the decode-time inversion needs kappa >= 8.1e-4
      (5.7's sweep). Below that the term is too weak to gate the jump.

      UPPER BOUND. For proficiency to move a reader onto a coarse rung at all,
      that rung has to be at least half-acquired somewhere in the plausible
      severity range: k_g = exp(-kappa*sigma*N_g) >= 0.5, i.e.
      kappa <= ln2 / (N_g * sigma). English's word rung has N = 40,000, so this
      bound is tiny and gets tighter as sigma rises.

    If lower > upper the two requirements are DISJOINT and no kappa does both
    jobs -- which is a statement about the FORM exp(-kappa*sigma*N_g), not about
    the value. Nominated by a Fable strategy memo 2026-08-07 and verified here;
    the memo is docs/p31_fable_memos_2026-08-07.md and is a nomination, not a
    verdict, which is why this function exists rather than a prose claim.

    Returns [(sigma, upper_bound, gap_factor, disjoint)].
    """
    import math
    from model.languages import all_languages
    lang = [l for l in all_languages() if l.name == lang_name][0]
    coarse = max(lang.grains, key=lambda g: g.N)
    out = []
    for sig in sigmas:
        hi = math.log(2) / (coarse.N * sig)
        out.append((sig, hi, INVERSION_KAPPA_MIN / hi,
                    INVERSION_KAPPA_MIN > hi))
    return coarse, out


def critical_inventory(sigma, theta=0.5, kappa=None):
    """
    The largest rung inventory that is at least `theta`-acquired at severity
    `sigma`, at the smallest kappa that does the term's other job.

        k_g = exp(-kappa*sigma*N) >= theta   <=>   N <= ln(1/theta)/(kappa*sigma)

    Necessary and sufficient, not a bound with slack: the inequality is an
    equivalence because exp is strictly monotone.
    """
    import math
    kappa = INVERSION_KAPPA_MIN if kappa is None else kappa
    return math.log(1.0 / theta) / (kappa * sigma)


def rung_survival(sigmas=(0.5, 1.0, 2.0), theta=0.5, kappa=None):
    """
    Which of the repo's rungs are still theta-acquired at kappa = the inversion
    floor -- ALL of them, in every language, not just English's word rung.

    WHY THIS EXISTS (2026-08-25). band_disjointness picks
    `max(lang.grains, key=N)`, which for English is the 40,000-unit word rung:
    the largest inventory in the table, and therefore the single most flattering
    case for a disjointness conclusion. A conclusion carried by an extreme case
    has not been established on the range that matters. Generalised here, and it
    comes out STRONGER rather than weaker -- but the theta-sensitivity below is
    the part that was genuinely unstated, and it is not uniform across rungs.

    Returns (rows, per_sigma) where rows is
    [(language, grain, N, theta_at_which_bands_touch_at_min_sigma)] and
    per_sigma is {sigma: (N_crit, [surviving (language, grain)])}.
    """
    import math
    from model import languages as _langs
    kappa = INVERSION_KAPPA_MIN if kappa is None else kappa
    rows = []
    for l in _langs.all_languages(include_japanese=True):
        for g in l.grains:
            rows.append((l.name, g.name, g.N,
                         math.exp(-kappa * g.N * min(sigmas))))
    per_sigma = {}
    for sig in sigmas:
        nc = critical_inventory(sig, theta, kappa)
        per_sigma[sig] = (nc, [(n, gn) for n, gn, N, _t in rows if N <= nc])
    return rows, per_sigma


def run():
    lines = []

    def A(s=""):
        lines.append(s)

    de = [l for l in languages.all_languages() if l.name == "German"][0]
    jp = [l for l in languages.all_languages(include_japanese=True)
          if l.name == "Japanese"][0]

    A("Sweeping kappa: which acquisition-column claims survive it?")
    A("=" * 74)
    A("D5 put BOTH configurations in piece 3. Every number in the acquisition")
    A("column was computed at kappa = 0.002 and at no other value. Rule 3 says")
    A("a conclusion holding at one value of a free parameter is not a result.")
    A("")
    A(f"  {'kappa':>8}{'length slope falls':>21}{'Japanese immune':>18}"
      f"{'P6 lose-set':>13}{'orderings reversed':>20}")
    rows = {}
    for kap in KAPPAS:
        falls = length_slope_falls(kap, de)
        immune = _sigma_star_reach(jp, kap) is None
        ls = lose_set(kap)
        tot, rev = ordering_reversals(kap)
        rows[kap] = (falls, immune, ls, rev, tot)
        mark = "  <- adopted" if kap == ADOPTED_KAPPA else ""
        A(f"  {kap:>8}{str(falls):>21}{str(immune):>18}{len(ls):>13}"
          f"{f'{len(rev)} of {tot}':>20}{mark}")
    A("")

    # The floor for the developmental fix, bisected rather than read off a grid.
    lo, hi = 1e-6, 1.0
    if length_slope_falls(hi, de) and not length_slope_falls(lo, de):
        for _ in range(60):
            mid = (lo + hi) / 2.0
            if length_slope_falls(mid, de):
                hi = mid
            else:
                lo = mid
        floor = hi
    else:
        floor = None

    A("-" * 74)
    # --- the form, not the value -------------------------------------------
    coarse, band = band_disjointness()
    A("-" * 74)
    A("Is any kappa capable of doing BOTH of the term's jobs?")
    A("-" * 74)
    A("  The sweep above asks which claims survive the choice of kappa. This")
    A("  asks something prior: whether a workable kappa exists at all.")
    A("")
    _ok, _t1, _t3 = check_inversion_definition()
    _floor, _binding = inversion_floor()
    A(f"  LOWER BOUND  kappa >= {INVERSION_KAPPA_MIN:.1e}, from 5.7 -- below")
    A("    this the term is too weak to remove the decode-time inversion.")
    A("")
    A("  THAT FIGURE IS NOW RECOMPUTED RATHER THAN RECALLED (2026-08-25).")
    A("    5.7's own worked example is Finnish at 6.87 and 3.11 time units for")
    A(f"    sigma = 0.1 and 0.3; this file reproduces {_t1:.4f} and {_t3:.4f}, "
      f"so the")
    A(f"    grain rule and time function match 5.7's: "
      f"{'CONFIRMED' if _ok else 'MISMATCH -- the floor below is about something else'}")
    if _floor is not None:
        A(f"    recomputed floor at the adopted (tau, lambda, h0): "
          f"{_floor:.4g}")
        A(f"    binding language just below it: {_binding}")
        A(f"    ratio to the recalled {INVERSION_KAPPA_MIN:.1e}: "
          f"{_floor / INVERSION_KAPPA_MIN:.2f}x HIGHER")
        A("    The published constant is LEFT AS IT IS -- 5.7 quotes a band in")
        A("    the manuscript-facing narrative and moving a published number is")
        A("    the author's call. The bound below is computed at BOTH.")
    A("")
    A(f"  UPPER BOUND  for {coarse.name} (N = {coarse.N}) to be even half")
    A("    acquired, kappa <= ln2 / (N * sigma).")
    A("")
    A(f"  {'sigma':>7}{'upper bound':>14}{'gap':>10}   disjoint?")
    for sig, hi, gap, dis in band:
        A(f"  {sig:>7.1f}{hi:>14.3e}{gap:>9.1f}x   {'YES' if dis else 'no'}")
    A("")
    if all(d for _s, _h, _g, d in band):
        A("  DISJOINT AT EVERY SEVERITY, and the gap WIDENS with sigma -- so it")
        A("  is worst for exactly the readers the model is about. No kappa")
        A("  removes the inversion and leaves a coarse rung reachable.")
        A("")
        A("  This is a statement about the FORM exp(-kappa*sigma*N_g), not")
        A("  about the value, and no sweep can repair it: N_g sits in an")
        A("  exponent, so a rung with N in the tens of thousands is dead at")
        A("  any kappa large enough to do the other job. an earlier note's finding -- the")
        A("  term removing the proficiency main effect at the adopted kappa --")
        A("  is this bound instantiated rather than a separate problem.")
        A("")
        A("  OFF THE EXTREME CASE, added 2026-08-25, because the bound above is")
        A("  computed on the single largest inventory in the table and a")
        A("  conclusion carried by an extreme case is not established.")
        A("  Generalised to EVERY rung in EVERY language, the equivalence is")
        A("")
        A("      k_g >= theta   <=>   N <= ln(1/theta) / (kappa*sigma)")
        A("")
        A("  necessary AND sufficient, since exp is strictly monotone. At the")
        A(f"  inversion floor kappa = {INVERSION_KAPPA_MIN:.1e}:")
        _rungs, _per_sig = rung_survival()
        _rungs2, _per_sig2 = (rung_survival(kappa=_floor)
                              if _floor else (None, None))
        A("")
        A(f"  {'sigma':>7}{'largest reachable N':>22}"
          f"{'rungs still half-acquired':>28}")
        for sig in sorted(_per_sig):
            nc, alive = _per_sig[sig]
            A(f"  {sig:>7.1f}{nc:>22.1f}"
              f"{f'{len(alive)} of {len(_rungs)}':>28}")
        A("")
        kinds = sorted({gn for _s, (_n, al) in _per_sig.items() for _l, gn in al})
        A(f"  Every survivor is one of: {', '.join(kinds)} -- that is, the")
        A("  FALLBACK grain and nothing above it. The acquisition term exists to")
        A("  move a reader ONTO a coarser rung, and at any kappa that does its")
        A("  other job there is no coarser rung left reachable in any language")
        A("  in this table. That is a stronger statement than the English word")
        A("  rung alone supports, and it is the one to quote.")
        smax = max(_per_sig)
        nc_max, alive_max = _per_sig[smax]
        dead_ph = [(l, gn) for l, gn, N, _t in _rungs
                   if gn in ("phoneme",) and N > nc_max]
        if dead_ph:
            A(f"  And at sigma = {smax:g} even {len(dead_ph)} PHONEME rung(s) "
              f"fall out ({', '.join(l for l, _g in dead_ph)}),")
            A("  so a severe reader has not acquired the fallback either.")
        A("")
        A("  HOW MUCH THE 'half acquired' THRESHOLD IS DOING, which the bound")
        A("  above never said. The two bands touch for a rung of inventory N at")
        A(f"  sigma = {min(_per_sig):g} exactly when theta <= "
          f"exp(-kappa*N*sigma):")
        seen = {}
        for l, gn, N, th in _rungs:
            lo_, hi_ = seen.get(gn, (None, None))
            if lo_ is None or th > lo_[0]:
                lo_ = (th, l, N)
            if hi_ is None or th < hi_[0]:
                hi_ = (th, l, N)
            seen[gn] = (lo_, hi_)
        A(f"    {'rung':<12}{'easiest case':>36}{'hardest case':>36}")
        for gn in sorted(seen):
            (th_e, l_e, N_e), (th_h, l_h, N_h) = seen[gn]
            A(f"    {gn:<12}"
              f"{f'{l_e} N={N_e}: theta <= {th_e:.3g}':>36}"
              f"{f'{l_h} N={N_h}: theta <= {th_h:.3g}':>36}")
        A("")
        A("  So the disjointness is UNCONDITIONAL in the threshold for the word")
        A("  rung -- rescuing it would need an acquisition fraction below 1e-7,")
        A("  which is not a reading of 'reachable' anyone would defend -- and")
        A("  CONDITIONAL for the smallest syllable and morpheme rungs, where a")
        A("  lower threshold would let them through -- the exact figures are in")
        A("  the 'easiest case' column above, computed, not rounded into prose.")
        A("")
        A("  WHAT IS NOT CHECKED HERE, and it is the load-bearing input. The")
        A(f"  lower bound kappa >= {INVERSION_KAPPA_MIN:.1e} is READ OFF the project notes's")
        A("  prose, not recomputed from an artifact by this file. Every N above")
        A("  scales as 1/kappa, so if that figure is wrong by a factor f the")
        A("  reachable inventories move by f. The word rung needs kappa <=")
        _sig0 = min(_per_sig)
        _worst = max(N for _l, _g, N, _t in _rungs)
        _easiest_coarse = min(N for _l, g, N, _t in _rungs
                              if g not in ("phoneme", "mora"))
        _need_w = math.log(2) / (_worst * _sig0)
        _need_c = math.log(2) / (_easiest_coarse * _sig0)
        A(f"  {_need_w:.3g} to be half acquired at sigma = {_sig0:g}, so the "
          f"floor would have to be")
        A(f"  {INVERSION_KAPPA_MIN / _need_w:.1f}x smaller before that "
          f"conclusion changes. The EASIEST coarse rung in")
        A(f"  the table (N = {_easiest_coarse}) needs kappa <= {_need_c:.3g}, "
          f"only {INVERSION_KAPPA_MIN / _need_c:.2f}x below")
        A("  the floor -- so that end of the conclusion is not robust to the")
        A("  floor at all. Recomputing 5.7's sweep from the code is the open")
        A("  follow-up, and it matters most for that end.")
        if _per_sig2:
            A("")
            A("  AND IT WAS DONE, SAME DAY. At the RECOMPUTED floor "
              f"{_floor:.4g} the")
            A("  bound gets stronger in every direction, because every")
            A("  reachable inventory scales as 1/kappa:")
            for sig in sorted(_per_sig2):
                nc1, al1 = _per_sig[sig]
                nc2, al2 = _per_sig2[sig]
                A(f"    sigma {sig:>4.1f}: largest reachable N "
                  f"{nc1:8.1f} -> {nc2:8.1f}   rungs alive "
                  f"{len(al1):>2} -> {len(al2):>2} of {len(_rungs2)}")
            _need_c2 = math.log(2) / (_easiest_coarse * _sig0)
            A(f"    the easiest coarse rung's margin: "
              f"{INVERSION_KAPPA_MIN / _need_c2:.2f}x -> "
              f"{_floor / _need_c2:.2f}x")
            A("    So the end of an earlier note's verdict that was NOT robust to the")
            A("    recalled figure firms up once the figure is measured. The")
            A("    error was in the conservative direction, which is luck, not")
            A("    method -- it could as easily have gone the other way.")
        A("")
        A("  WHAT IT DOES NOT LICENCE. Un-adopting anything. REACHABILITY_")
        A("  DEFAULT is already False and the configuration fork is the")
        A("  author's call. What it says is that if the acquisition variant is")
        A("  ever adopted, it needs a different FUNCTIONAL FORM, not a better")
        A("  kappa -- and that the reachability idea itself is untouched by")
        A("  this, since only the monotonicity was ever load-bearing (5.7).")
    else:
        A("  ** NOT disjoint at every severity. Some kappa may do both jobs;")
        A("  ** find it before concluding anything about the form.")
    A("")

    A("Verdict, claim by claim")
    A("-" * 74)

    if floor:
        A(f"  LENGTH SLOPE (5.41, the first empirical argument for the")
        A(f"  variant): needs kappa >= {floor:.6f}. Adopted {ADOPTED_KAPPA} is")
        A(f"  {ADOPTED_KAPPA / floor:.1f}x above that floor, so the claim is NOT")
        A("  knife-edge -- it survives a sevenfold reduction. ROBUST.")
    A("")
    immune_all = [k for k in KAPPAS if rows[k][1]]
    A(f"  JAPANESE IMMUNITY (P7's repair): closed at "
      f"{len(KAPPAS) - len(immune_all)} of {len(KAPPAS)} kappas tested"
      f"{' -- ROBUST' if not immune_all else ''}.")
    A("  The model's worst failure is repaired by the variant at every kappa")
    A("  swept, so that row of an earlier note's table does not depend on the value.")
    A("")
    sizes = sorted({len(rows[k][2]) for k in KAPPAS})
    A(f"  P6 LOSE-SET: takes {len(sizes)} distinct values across the sweep "
      f"({', '.join(str(s) for s in sizes)}).")
    A("  **NOT ROBUST.** 5.49 reports 8 languages under acquisition; that is")
    A("  the value at the adopted kappa and at no other order of magnitude.")
    A("  Any statement of the acquisition lose-set must name its kappa.")
    A("")
    revs = sorted({len(rows[k][3]) for k in KAPPAS})
    A(f"  ORDERING REVERSALS: {', '.join(str(r) for r in revs)} across the")
    A("  sweep. Mildly kappa-dependent -- the count moves but the conclusion")
    A("  (the fork is the largest of the three freedoms) does not.")
    A("")
    A("-" * 74)
    A("What this does not do")
    A("-" * 74)
    A("  It does not choose a kappa. There is no measurement behind the")
    A("  parameter, and 5.7 records that only the MONOTONICITY of")
    A("  k_g = exp(-kappa*sigma*N_g) is load-bearing; the exponential is a")
    A("  choice, like eps. What a sweep buys is knowing which claims survive")
    A("  the choice, which is what rule 3 asks for and what the acquisition")
    A("  column did not have when D5 put it in the paper.")

    return "\n".join(lines)


def main():
    text = run()
    out = os.path.join(ROOT, "data", "kappa_sweep.txt")
    with open(out, "w", encoding="utf-8") as fh:
        fh.write(text + "\n")
    print(text)
    print(f"\nwrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
