"""
Score every model configuration against the evidence registry.

    python3 pipeline/run_evidence.py

Writes data/evidence_scorecard.txt. This is the project's cycle instrument: any
change to the model, the parameters, or the entropy table shows up here as facts
flipping, rather than as prose somewhere going quietly stale.

Read the verdict with the provenance column in view. A fork decided by
search-sourced facts alone is not decided.
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)

from model.evidence import CONFIGS, FACTS, compare, score

DATA = os.path.join(ROOT, "data")


def _cell(v):
    """Four states. None = not evaluable; ERROR = the predicate itself crashed."""
    from model.evidence import PredicateError
    if isinstance(v, PredicateError):
        return "ERROR"
    return "n/a" if v is None else ("PASS" if v else "fail")


def _true(v):
    return v is True


def report():
    names = list(CONFIGS)
    table = compare(names)
    by_id = {f["id"]: f for f in FACTS}

    lines = []
    add = lines.append
    add("Evidence scorecard")
    add("=" * 78)
    add("")
    add("Every sourced literature fact as a predicate over a model")
    add("configuration. Tags: discriminating (separates configurations),")
    add("guard (all pass; regression protection), known-failure (kept because a")
    add("registry with no failures measures nothing).")
    add("")
    add("Configurations:")
    for n, c in CONFIGS.items():
        k = "" if c["kappa"] is None else f", kappa={c['kappa']:g}"
        add(f"  {n:<14} reachability={str(c['reach']):<5} lambda={c['lam']:g}{k}")
    add("")

    w = max(len(n) for n in names)
    add(f"  {'fact':<36}{'tag':<16}{'prov':<8}" +
        "".join(f"{n:>{w + 3}}" for n in names))
    for fid, res in table.items():
        f = by_id[fid]
        add(f"  {fid:<36}{f['tag']:<16}{f['provenance']:<8}" +
            "".join(f"{_cell(res[n]):>{w + 3}}" for n in names))
    add("")

    # --- the fork ------------------------------------------------------------
    disc = [fid for fid, r in table.items()
            if by_id[fid]["tag"] == "discriminating"
            and len({v for v in r.values() if v is True or v is False}) > 1]
    add("The fork")
    add("-" * 78)
    if not disc:
        add("  No discriminating fact separates the configurations.")
    else:
        for n in names:
            hits = sum(1 for fid in disc if table[fid][n] is True)
            paper = sum(1 for fid in disc
                        if table[fid][n] is True
                        and by_id[fid]["provenance"] == "paper")
            add(f"  {n:<14} explains {hits}/{len(disc)} discriminating facts "
                f"({paper} of them paper-sourced)")
        add("")
        add("  fact-by-fact:")
        for fid in disc:
            winners = [n for n in names if table[fid][n] is True]
            add(f"    {fid:<36} -> {', '.join(winners) if winners else 'NEITHER'}"
                f"   [{by_id[fid]['provenance']}]")
    add("")

    # A fact whose predicate returns None is NOT EVALUABLE, and until 2026-08-07
    # it printed as 'fail' -- indistinguishable from a fact the model gets wrong.
    # That is a scoring error in both directions: it inflated the failure count,
    # and it hid "we cannot test this" behind "we got this wrong". The three
    # states are now distinct, and n/a facts are excluded from the unexplained
    # list rather than counted as unexplained.
    na = [fid for fid, r in table.items()
          if all(v is None for v in r.values())]
    from model.evidence import PredicateError
    errs = [fid for fid, r in table.items()
            if any(isinstance(v, PredicateError) for v in r.values())]
    fails = [fid for fid, r in table.items()
             if fid not in na and not any(_true(v) for v in r.values())]
    add(f"  Facts NO configuration explains: "
        f"{', '.join(fails) if fails else 'none'}")
    if errs:
        add(f"  ** PREDICATE ERRORS (the check did not run; NOT failures): "
            f"{', '.join(errs)}")
        add("   ** A crashing predicate is a bug in this file, not evidence")
        add("   ** against the model. Fix it before reading anything else.")
    if na:
        add(f"  Facts NOT EVALUABLE by any configuration (n/a, NOT failures): "
            f"{', '.join(na)}")
        add("   A predicate returning None means the model makes no crisp")
        add("   prediction about that finding -- a statement about the model's")
        add("   REACH rather than about its accuracy.")
    add("")

    add("Statements and citations")
    add("-" * 78)
    for f in FACTS:
        add(f"  [{f['id']}] ({f['provenance']})")
        add(f"      {f['statement']}")
        add(f"      {f['citation']}")
    return "\n".join(lines)


def main():
    text = report()
    print(text)
    out = os.path.join(DATA, "evidence_scorecard.txt")
    with open(out, "w", encoding="utf-8") as fh:
        fh.write(text + "\n")
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
