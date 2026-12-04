"""an internal note (an earlier run): how many of Paper 3's 468 percentile criteria change
their selected set between orthographies, by Paper 1's Lemma 1.

A criterion is (orthography a, k): select the k lowest-scoring of the 40
simulated readers (severities 0.02..0.80) under a's layer-2 score, exactly as
model/theory.py check_p4_rank_reversal builds the 468 (12 x 39).

Lemma 1 (Paper 1, Appendix A): scorings x, y select one and the same set iff
 (i) x_(k) < x_(k+1) and (ii) max_{i in S} y_i < min_{j not in S} y_j.

Routes: R1 = Lemma 1 conditions; R2 = brute force (both selections determined
and equal as sets, computed by sorting). They share no code beyond the scores.
Controls: C1 self-comparison gives identity for every determined criterion;
C2 the stronger 'no reordering at all' condition gives a different (smaller)
identity count, so the Lemma-1 count is not the reversal count relabelled;
C3 reversed scores (y -> -y) must change nearly every determined selection.
"""
import itertools, json, os, sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))
from model.cost import (LAMBDA_DEFAULT, TAU_DEFAULT, best_affordable_grain, word_accuracy)
from model.languages import all_languages

EPS = 1e-12


def lemma1_counts(verbose=False):
    sig = [0.02 * i for i in range(1, 41)]
    langs = {l.name: l for l in all_languages(include_japanese=False)}

    def acc(lang, s):
        g, _ = best_affordable_grain(lang, s, TAU_DEFAULT, LAMBDA_DEFAULT)
        return word_accuracy(g, s, lang.L) if g is not None else 0.0

    SC = {n: [acc(langs[n], s) for s in sig] for n in sorted(langs)}
    n = len(sig)

    def determined(x, k):
        z = sorted(x)
        return z[k] - z[k - 1] > EPS          # x_(k) < x_(k+1), 1-indexed

    def sel(x, k):
        return set(sorted(range(n), key=lambda i: x[i])[:k])

    def lemma1(x, y, k):
        if not determined(x, k):
            return False
        S = sel(x, k)
        return max(y[i] for i in S) < min(y[j] for j in range(n) if j not in S) - EPS

    def brute(x, y, k):
        return determined(x, k) and determined(y, k) and sel(x, k) == sel(y, k)

    def noreorder(x, y, k):
        # stronger condition: the same strict order of all 40 readers
        if not (determined(x, k)):
            return False
        for i, j in itertools.combinations(range(n), 2):
            dx, dy = x[i] - x[j], y[i] - y[j]
            if abs(dx) <= EPS or abs(dy) <= EPS or (dx > 0) != (dy > 0):
                return False
        return True

    names = sorted(langs)
    crit = [(a, k) for a in names for k in range(1, n)]
    assert len(crit) == 468, len(crit)
    det = [(a, k) for a, k in crit if determined(SC[a], k)]

    r1 = {}; agree = 0; total = 0; nr = 0
    for a, k in crit:
        others = [b for b in names if b != a]
        same1 = [b for b in others if lemma1(SC[a], SC[b], k)]
        same2 = [b for b in others if brute(SC[a], SC[b], k)]
        total += len(others); agree += sum(1 for b in others if lemma1(SC[a], SC[b], k) == brute(SC[a], SC[b], k))
        nr += sum(1 for b in others if noreorder(SC[a], SC[b], k))
        r1[(a, k)] = len(same1)

    det_set = set(det)
    never_change = [c for c in crit if c in det_set and r1[c] == len(names) - 1]
    change_some = [c for c in crit if c in det_set and r1[c] < len(names) - 1]
    change_all = [c for c in crit if c in det_set and r1[c] == 0]
    pairs_k = [(a, b, k) for a, b in itertools.combinations(names, 2) for k in range(1, n)]
    ident_pairs = sum(1 for a, b, k in pairs_k if lemma1(SC[a], SC[b], k))
    # controls
    c1 = all(lemma1(SC[a], SC[a], k) for a, k in det)
    nr_ident = sum(1 for a, b, k in pairs_k if noreorder(SC[a], SC[b], k))
    c3 = sum(1 for a, k in det if lemma1(SC[a], [-v for v in SC[a]], k))
    out = {
     "criteria": len(crit), "determined": len(det), "undetermined_tie_at_cut": len(crit) - len(det),
     "determined_same_set_in_all_11_others": len(never_change),
     "determined_changes_in_at_least_one_other": len(change_some),
     "determined_changes_in_every_other": len(change_all),
     "orthography_pair_by_k_comparisons": len(pairs_k),
     "pair_by_k_identical_by_lemma1": ident_pairs,
     "pair_by_k_identical_by_no_reordering": nr_ident,
     "route_agreement_lemma1_vs_brute": f"{agree}/{total}",
     "C1_self_identity_all_determined": c1,
     "C2_no_reordering_count_differs": nr_ident != ident_pairs,
     "C3_reversed_scores_identities_among_determined": c3,
     "per_language_determined_and_changing": {a: [sum(1 for k in range(1, n) if (a, k) in det_set), sum(1 for k in range(1, n) if (a, k) in det_set and r1[(a, k)] < 11)] for a in names},
    }
    if verbose:
        print(json.dumps(out, indent=1))
    if verbose:
        print("never-change criteria (orthography, k):", never_change)
    if verbose:
        print("k values among identical pair-by-k comparisons:", sorted({k for a, b, k in pairs_k if lemma1(SC[a], SC[b], k)}))
    out['never_change'] = never_change
    return out


if __name__ == '__main__':
    lemma1_counts(verbose=True)
