import sys, numpy as np
sys.path.insert(0, sys.argv[1])
from model.languages import all_languages
from model.cost import cost_reach, ambiguity, LAMBDA_DEFAULT as LAM, KAPPA_DEFAULT as KAP, TAU_DEFAULT as TAU
langs = all_languages()
langs = langs.items() if isinstance(langs, dict) else [(l.name, l) for l in langs]
sig = np.concatenate([[0], np.logspace(-4, 5, 20001)])
def run(kap, label):
    out=[]
    for name, L in langs:
        order = {g.name:i for i,g in enumerate(sorted(L.grains, key=lambda g:g.size))}
        prev=None; viol=[]
        for s in sig:
            cs=[(cost_reach(L,g,s,LAM,kappa=kap),order[g.name],g.name) for g in L.grains]
            c,i,n=min(cs)
            if prev is not None and i<prev[0]: viol.append((s,prev[1],n,c,c<=TAU))
            prev=(i,n)
        B=min(L.grains,key=lambda g: ambiguity(g,L.L)+LAM*g.N)
        out.append((name,len(viol),viol[:1],B.name))
    print(label); [print(' ',o) for o in out]
run(KAP,'acquisition kappa=2e-3, sigma 0..1e5 log grid')
run(0.0,'control kappa=0 (plain): expect zero finer moves')
