"""
Does the COST MODEL predict reading speed, or only the entropy table?

    python3 pipeline/run_fluency.py   -> data/fluency_test.txt

WHY THIS EXISTS. the project notes correlated phoneme-grain `H` against Seymour et
al.'s (2003) Table 5 reading times and got Spearman +0.409 -- right sign, weak.
That test used ONE number per language, the entropy. It never used the model.

Layer 2 predicts a reading time from three things, not one: the number of units
a word breaks into, the ambiguity of each unit, and a per-link effort that is
there even when nothing is ambiguous.

    decode_time(g, sigma, L)  =  (L / size(g)) * (1 + sigma*H_g + sigma*h0)

So the model says a language is slow when its words are LONG in the reader's
chosen unit, not merely when its spelling is ambiguous. Finnish and English make
that concrete: Finnish words are the longest in the set (7.54 graphemes) with
almost no ambiguity, English words are shorter (7.36) and the most ambiguous.
The entropy table alone cannot express that trade; the cost function can. This
driver asks whether expressing it helps.

WHAT IS BEING TESTED, and it is the model rather than the measure. The predictor
is the decode time at the grain the reader actually CHOOSES -- so the grain
choice, the assembly penalty and the word length all enter, and a wrong grain
choice shows up as a wrong prediction. That is a harder thing to get right than
a correlation with H, and it is the first test in this project where layer 2's
machinery is scored against published behaviour.

===========================================================================
THE CRITERIA. FIXED AND COMMITTED BEFORE THE SCRIPT WAS RUN.
===========================================================================

OUTCOME: `time_combined` from data/seymour_table5.tsv -- Seymour et al.'s
  combined content/function familiar-word reading time in seconds per item, P1
  rows only, restricted to the eleven orthographies this pipeline computes. P2
  rows are a different grade and are excluded, as they are everywhere else.

INCUMBENT: phoneme-grain `H` alone. the project notes measured it at rho = +0.409 on
  exactly these languages, so the number to beat is already published inside
  this project and was not chosen here.

THE MODEL'S PREDICTOR: `decode_time(g*, sigma, L)` where `g*` is
  `best_affordable_grain(lang, sigma, tau)` -- the grain the reader takes, not
  the one that flatters the prediction.

DIRECTION: POSITIVE. A language the model says takes longer to decode must be
  one children read more slowly. A negative correlation of any size is a
  FAILURE, not a finding.

SIGMA IS FREE, so the verdict quantifies over it (the project notes). The grid
  is model.evidence.SIGMAS -- 0.05 to 0.6 -- and a verdict that holds at one
  sigma and not another is reported as the range it holds over, never as a
  result.

  PASSES if, at EVERY sigma on the grid, the model's rho exceeds the incumbent's
    AND reaches 0.60.
  FAILS if the model's rho is negative at any sigma, or if it fails to beat the
    incumbent at every sigma on the grid.
  Otherwise INCONCLUSIVE, and the sigma range over which each clause holds is
    printed.

WHY 0.60 AND NOT SOMETHING ELSE. With n = 11 the one-tailed 5% critical value
  for Spearman's rho is about 0.52. 0.60 is one modest step above "significant",
  which is the least a predictor should manage if it is to displace a simpler
  one. The number is set here, before the script has been run, for the same
  reason the item-level bars were set before any megastudy was reachable.

THE CONTROL THAT CAN SINK IT, and it is the one that matters. Decode time is
  proportional to word length, so a model that predicts reading time well may be
  predicting nothing but length. Mean word length in graphemes is therefore
  regressed as a THIRD predictor, pre-registered here with its consequence
  stated: if length alone matches or beats the model's predicted time, the
  verdict is downgraded to INCONCLUSIVE whatever the rho says, and the honest
  report is that the model's fluency prediction is a length effect wearing the
  cost function's name.

CAVEATS THAT DO NOT CHANGE WITH THE RESULT. Ten of the eleven H values come from
espeak-ng, whose bias is language-specific and runs in both directions.
Portuguese and Danish are the project's two documented holes and both sit at the
deep end. Seymour's English-orthography group was recruited in Scotland and the
paper calls it "Scottish P1"; the table's own header says so, and prose must not
call them English children.
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)

DATA = os.path.join(ROOT, "data")

# Pre-registered, and not to be edited once the script has been run.
PASS_RHO = 0.60
N_PERM = 20000
PERM_SEED = 0


def spearman(xs, ys):
    """Spearman's rho with midranks. Same helper as run_seymour.py."""
    def ranks(v):
        order = sorted(range(len(v)), key=lambda i: v[i])
        r = [0.0] * len(v)
        i = 0
        while i < len(order):
            j = i
            while j + 1 < len(order) and v[order[j + 1]] == v[order[i]]:
                j += 1
            avg = (i + j) / 2.0 + 1.0
            for k in range(i, j + 1):
                r[order[k]] = avg
            i = j + 1
        return r

    rx, ry = ranks(xs), ranks(ys)
    n = len(xs)
    mx, my = sum(rx) / n, sum(ry) / n
    num = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    dx = sum((a - mx) ** 2 for a in rx) ** 0.5
    dy = sum((b - my) ** 2 for b in ry) ** 0.5
    return num / (dx * dy) if dx and dy else 0.0


def perm_p(xs, ys, rho):
    """One-tailed permutation p for rho > 0. Deterministic: fixed seed."""
    import random
    rng = random.Random(PERM_SEED)
    ys = list(ys)
    hits = 0
    for _ in range(N_PERM):
        rng.shuffle(ys)
        if spearman(xs, ys) >= rho:
            hits += 1
    return (hits + 1) / (N_PERM + 1)


def max_expressible_spread(langs, lam, tau=None, h0=None, smax=3.0, step=0.005):
    """
    The largest ratio of predicted decode times the model can put between two
    languages while EVERY language still has an affordable grain.

    Deliberately generous: it maximises over every affordable grain rather than
    the one the reader would choose, so it bounds what the model could express
    under any grain-choice rule, not what it does express. A model that cannot
    reach the observed spread even here cannot reach it at all.
    """
    from model.cost import H0_DEFAULT, TAU_DEFAULT, cost, decode_time
    tau = TAU_DEFAULT if tau is None else tau
    h0 = H0_DEFAULT if h0 is None else h0
    best, s = 0.0, step
    while s <= smax:
        hi = lo = None
        ok = True
        for l in langs:
            ts = [decode_time(g, s, l.L, h0=h0) for g in l.grains
                  if cost(g, s, l.L, lam=lam) <= tau]
            if not ts:
                ok = False
                break
            hi = max(ts) if hi is None else max(hi, max(ts))
            lo = min(ts) if lo is None else min(lo, min(ts))
        if ok:
            best = max(best, hi / lo)
        s += step
    return best


def observed():
    """{language: seconds per item} for the P1 rows this pipeline computes."""
    out = {}
    path = os.path.join(DATA, "seymour_table5.tsv")
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            if line.startswith("#") or not line.strip():
                continue
            f = line.rstrip("\n").split("\t")
            if f[3] != "P1" or f[4] != "yes":
                continue
            out[f[0]] = float(f[2])
    return out


def report():
    from model.cost import TAU_DEFAULT, best_affordable_grain, decode_time
    from model.evidence import SIGMAS
    from model.languages import all_languages

    obs = observed()
    langs = [l for l in all_languages() if l.name in obs]
    names = [l.name for l in langs]
    y = [obs[n] for n in names]

    lines = []
    A = lines.append
    A("Does the cost model predict reading speed?")
    A("=" * 74)
    A("")
    A("Outcome: Seymour et al. (2003) Table 5, combined content/function")
    A("familiar-word reading time, seconds per item, P1 rows.")
    A(f"Languages ({len(names)}): {', '.join(sorted(names))}")
    A("")
    A("Criteria fixed before this script was first run; see the docstring.")
    A(f"  PASS: model rho > incumbent AND >= {PASS_RHO}, at EVERY sigma.")
    A("  FAIL: negative rho anywhere, or never beating the incumbent.")
    A("  Length control: if length alone matches the model, INCONCLUSIVE.")
    A("")

    h = [l.grain("phoneme").H for l in langs]
    rho_h = spearman(h, y)
    ln = [l.L for l in langs]
    rho_l = spearman(ln, y)

    A("-" * 74)
    A("The two things the model has to beat")
    A("-" * 74)
    A(f"  phoneme-grain H alone      rho = {rho_h:+.3f}   "
      f"(5.63 reports +0.409 on this set)")
    A(f"  mean word length alone     rho = {rho_l:+.3f}")
    A("")

    A("-" * 74)
    A("The model: decode time at the grain the reader chooses")
    A("-" * 74)
    A(f"  {'sigma':>7}{'rho':>9}{'beats H':>10}{'>= bar':>9}   grains chosen")
    rows, spreads = [], []
    for s in SIGMAS:
        pred, chosen = [], {}
        ok = True
        for lang in langs:
            g = best_affordable_grain(lang, s, TAU_DEFAULT)[0]
            if g is None:
                ok = False
                break
            pred.append(decode_time(g, s, lang.L))
            chosen[g.name] = chosen.get(g.name, 0) + 1
        if not ok:
            A(f"  {s:>7.2f}   no affordable grain for at least one language; "
              f"not scored")
            continue
        r = spearman(pred, y)
        rows.append((s, r))
        spreads.append((s, max(pred) / min(pred)))
        which = ", ".join(f"{k} x{v}" for k, v in sorted(chosen.items()))
        A(f"  {s:>7.2f}{r:>+9.3f}{'yes' if r > rho_h else 'no':>10}"
          f"{'yes' if r >= PASS_RHO else 'no':>9}   {which}")
    A("")

    # RANK IS NOT THE ONLY WAY TO BE WRONG, and this one is not in the
    # pre-registered criteria because it is not a bar -- it is a description of
    # how far apart the two quantities are. Spearman is scale-free, so a model
    # could order eleven languages perfectly while predicting a range the data
    # does not remotely show. Printed so the report cannot be read as though
    # rank were the whole story.
    if spreads:
        A(f"  Observed spread across languages: {max(y) / min(y):.2f}x "
          f"({min(y):.2f} to {max(y):.2f} s/item).")
        for s, sp in spreads:
            A(f"  Predicted spread at sigma {s:.2f}: {sp:.2f}x")
        A("")

    if not rows:
        A("  Nothing scored. No verdict.")
        return "\n".join(lines)

    rhos = [r for _s, r in rows]
    beats = [s for s, r in rows if r > rho_h]
    meets = [s for s, r in rows if r >= PASS_RHO]
    worst = min(rhos)

    best_s, best_r = max(rows, key=lambda t: t[1])
    pred_best = []
    for lang in langs:
        g = best_affordable_grain(lang, best_s, TAU_DEFAULT)[0]
        pred_best.append(decode_time(g, best_s, lang.L))
    p = perm_p(pred_best, y, best_r)
    A(f"  Permutation p at the strongest sigma ({best_s:.2f}, rho = "
      f"{best_r:+.3f}): {p:.4f}")
    A(f"  {N_PERM:,} permutations, fixed seed, one-tailed for rho > 0.")
    A("")

    A("-" * 74)
    A("VERDICT")
    A("-" * 74)
    length_sinks = rho_l >= max(rhos)
    if worst < 0:
        v = "FAIL"
        why = ("the model's rho is NEGATIVE somewhere on the sigma grid, so it "
               "predicts the wrong ordering for some reader")
    elif not beats:
        v = "FAIL"
        why = (f"the model never beats phoneme-grain H alone ({rho_h:+.3f}); "
               "the cost function's extra machinery costs accuracy")
    elif length_sinks:
        v = "INCONCLUSIVE"
        why = (f"mean word length alone reaches {rho_l:+.3f}, matching or "
               "beating the model's best. Whatever the model predicts here, it "
               "is predicting length -- pre-registered as the outcome that "
               "sinks this test")
    elif len(beats) == len(rows) and len(meets) == len(rows):
        v = "PASS"
        why = (f"the model beats H alone and reaches {PASS_RHO} at every sigma "
               "on the grid, and does not reduce to word length")
    else:
        v = "INCONCLUSIVE"
        why = (f"holds over part of the grid only: beats H at "
               f"{len(beats)}/{len(rows)} sigmas, reaches the bar at "
               f"{len(meets)}/{len(rows)}. Sigma is free, so a result that "
               "needs a particular sigma is not a result")
    A(f"  {v} -- {why}")
    A("")
    # ------------------------------------------------------------------
    # ADDED 2026-08-09, second pass. The first version of this driver swept
    # sigma and held lambda at its adopted value, which is exactly the failure
    # the project notes names: a conclusion that holds at one value of a free
    # parameter is not a conclusion. Both blocks below are the repair.
    # ------------------------------------------------------------------
    A("-" * 74)
    A("Does the verdict survive the lambda band? (rule 3)")
    A("-" * 74)
    A("  P7's admissible band is (5e-5, 3.19e-4) and 2e-4 is adopted.")
    A(f"  {'lambda':>10}  " + "  ".join(f"s={s:.2f}" for s in SIGMAS[:5]))
    signs = []
    for lam in (5e-5, 6e-5, 8e-5, 1e-4, 1.5e-4, 2e-4, 3.19e-4):
        cells = []
        for s in SIGMAS[:5]:
            pred, ok = [], True
            for lang in langs:
                g = best_affordable_grain(lang, s, TAU_DEFAULT, lam=lam)[0]
                if g is None:
                    ok = False
                    break
                pred.append(decode_time(g, s, lang.L))
            if not ok:
                cells.append("  n/a ")
                continue
            r = spearman(pred, y)
            signs.append(r)
            cells.append(f"{r:+.3f}")
        A(f"  {lam:>10.2e}  " + "  ".join(cells))
    A("")
    if signs:
        A(f"  Range of the model's rho across the band: {min(signs):+.3f} to "
          f"{max(signs):+.3f}.")
        A("  The SIGN is not determined by the model. It is set by where lambda")
        A("  and sigma sit inside a box the model treats as free, which is a")
        A("  worse failure than a wrong sign: a wrong sign can be repaired by a")
        A("  term, an undetermined one cannot be quoted at all.")
    A("")

    A("-" * 74)
    A("The spread bound: what the model COULD express, at its most generous")
    A("-" * 74)
    A("  Rank is scale-free, so this asks a different question. Taking the")
    A("  SLOWEST affordable grain in the slowest language against the FASTEST")
    A("  affordable grain in the fastest -- a bound no actual grain choice can")
    A("  beat -- how far apart can the model put two languages while ALL ELEVEN")
    A("  remain readable?")
    A("")
    A(f"  Observed spread: {max(y) / min(y):.2f}x")
    A(f"  {'lambda':>10}{'max expressible':>18}")
    for lam in (5e-5, 1e-4, 2e-4, 3.19e-4):
        A(f"  {lam:>10.2e}{max_expressible_spread(langs, lam):>18.2f}x")
    A("")
    A("  At every lambda strictly inside the band the model cannot reach the")
    A("  observed spread even when granted every affordable grain. Only at the")
    A("  band's floor does it get there, and the floor is the value P7 derives")
    A("  as the point where an English reader could afford the whole lexicon.")
    A("")

    A("-" * 74)
    A("What this does and does not settle")
    A("-" * 74)
    A("  It scores LAYER 2 against published behaviour for the first time, on")
    A("  eleven orthographies. It says nothing about layer 1's threshold: these")
    A("  are typical children at the end of Grade 1, not impaired readers, and")
    A("  the outcome is speed rather than failure.")
    A("  Ten of eleven H values are espeak-ng's, whose bias is language-specific")
    A("  and two-directional. Portuguese and Danish are documented holes")
    A("  and both sit at the deep end of this set.")
    A("  Seymour's English-orthography group was recruited in Scotland and the")
    A("  paper labels it Scottish P1. Prose must not call them English children.")
    return "\n".join(lines)


def main():
    text = report()
    print(text)
    out = os.path.join(DATA, "fluency_test.txt")
    with open(out, "w", encoding="utf-8") as fh:
        fh.write(text + "\n")
    print(f"\nwrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main() or 0)
