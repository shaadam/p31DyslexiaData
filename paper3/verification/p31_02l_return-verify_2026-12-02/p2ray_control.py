import sys, numpy as np
sys.path.insert(0, sys.argv[1])
from model.languages import all_languages
from model.cost import cost_reach
langs = all_languages(); langs = dict(langs) if isinstance(langs, dict) else {l.name:l for l in langs}
L=langs['Japanese']; order={g.name:i for i,g in enumerate(sorted(L.grains,key=lambda g:g.size))}
sig=np.concatenate([[0],np.logspace(-4,5,20001)]); prev=None; v=0
for s in sig:
    c,i=min((cost_reach(L,g,s,7.5e-5,kappa=3.5e-4),order[g.name]) for g in L.grains)
    if prev is not None and i<prev: v+=1
    prev=i
print('CONTROL Japanese lam=7.5e-5 kappa=3.5e-4: finer moves found =',v,'(must be > 0 for the detector to fire)')
