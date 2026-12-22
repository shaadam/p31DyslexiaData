import sys, math, numpy as np
sys.path.insert(0, sys.argv[1])
from model.languages import all_languages
from model.cost import cost_reach, ambiguity, LAMBDA_DEFAULT as LAM, KAPPA_DEFAULT as KAP, TAU_DEFAULT as TAU
langs = all_languages(); langs = langs.items() if isinstance(langs, dict) else [(l.name,l) for l in langs]
def cert(L, lam, kap):
    f=min(L.grains,key=lambda g:g.size); n0=L.L/f.size
    Bf=ambiguity(f,L.L)+lam*f.N; worst=None
    for g in L.grains:
        if g is f: continue
        d=n0-L.L/g.size; q=kap*g.N
        margin=(ambiguity(g,L.L)+lam*g.N-Bf) - (d/(math.e*q) if q>0 else math.inf)
        if worst is None or margin<worst[0]: worst=(margin,g.name)
    return worst
def path(L, lam, kap):
    sig=np.concatenate([[0],np.logspace(-4,4,4001)])
    return sorted({min((cost_reach(L,g,s,lam,kappa=kap),g.name) for g in L.grains)[1] for s in sig})
for name,L in langs:
    print(name,'adopted: cert worst margin',cert(L,LAM,KAP),'grains selected on grid',path(L,LAM,KAP))
L=dict(langs)['Japanese']
print('CONTROL Japanese lam=7.5e-5 kap=3.5e-4: cert',cert(L,7.5e-5,3.5e-4),'selected',path(L,7.5e-5,3.5e-4))
