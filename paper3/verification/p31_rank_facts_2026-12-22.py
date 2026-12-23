"""The facts about ranks of Paper 3, Appendix A.8 (used in Section 4), by exhaustive
enumeration.

    python3 verification/p31_rank_facts_2026-12-22.py        (a few seconds, no network)

Scores come from {0, 1, 2, 3} for 2, 3 and 4 readers, which covers every pattern of order and ties, at every
cutoff k. Selected = the k lowest scores. Fact 1: with no tie at the cutoff exactly one set of k readers has
the k lowest scores. Fact 2: a second orthography selects the same k readers alone exactly when each of them
scores strictly below every other reader there. Fact 3: the selection agrees at every cutoff exactly when both
orthographies order the readers in the same strict order. Two controls, which let ties through, must fail."""
from itertools import product, combinations
import sys
def sets(z,k):
    n=len(z); return [set(c) for c in combinations(range(n),k) if max(z[i] for i in c)<=min(z[j] for j in range(n) if j not in c)]
a=b=c=0; bad1=bad2=bad3=ctl1=ctl2=0
for n in range(2,5):
    V=list(product(range(4),repeat=n))
    S={(v,k):sets(v,k) for v in V for k in range(1,n)}
    for v in V:
        o=sorted(v)
        for k in range(1,n):
            clean=o[k-1]<o[k]; s=S[(v,k)]; a+=1
            # fact 1: no tie at the cutoff <=> exactly one set of k lowest, and {score<=kth lowest} has size k
            bad1+= clean!=(len(s)==1) or (clean and sum(x<=o[k-1] for x in v)!=k)
            ctl1+= sum(x<=o[k-1] for x in v)!=k            # control: drop the no-tie condition
    for x in V:
        ox=sorted(x)
        for y in V:
            same_all=True
            for k in range(1,n):
                if ox[k-1]>=ox[k]: same_all=False; continue
                s=S[(x,k)][0]; b+=1
                cond=max(y[i] for i in s)<min(y[j] for j in range(n) if j not in s)
                truth=len(S[(y,k)])==1 and S[(y,k)][0]==s
                bad2+=cond!=truth; same_all&=truth
                weak=max(y[i] for i in s)<=min(y[j] for j in range(n) if j not in s)
                ctl2+=weak!=truth                           # control: weak inequality in place of strict
            strict=all((x[i]<x[j])==(y[i]<y[j]) and x[i]!=x[j] and y[i]!=y[j] for i in range(n) for j in range(i))
            c+=1; bad3+=same_all!=strict
print(f'fact 1 (share): {a} cases, {bad1} mismatches; CONTROL without the no-tie condition: {ctl1} failures')
print(f'fact 2 (same readers at one cutoff): {b} cases, {bad2} mismatches; CONTROL weak inequality: {ctl2} mismatches')
print(f'fact 3 (every cutoff <=> same strict order, no ties): {c} pairs, {bad3} mismatches')
ok=not(bad1 or bad2 or bad3) and ctl1 and ctl2
print('PASS' if ok else 'FAIL')
sys.exit(0 if ok else 1)
