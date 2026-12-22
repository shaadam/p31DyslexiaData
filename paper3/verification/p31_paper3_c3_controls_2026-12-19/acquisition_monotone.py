"""Appendix A.3, population step: at a fixed grain, does accuracy ever rise with severity?
Plain version: proved in A.3 (word_accuracy is exp of minus a non-negative multiple of each severity). Acquisition version:
the reachable share moves with severity, so this is a computation, not a proof: word_accuracy_reach on 2,400 severities
from 0.001 to 2.4, every grain of every language, retrieval severity sigma_r tied to sigma or fixed at 0.05, 0.3, 1.0, 2.4.
  M1  the largest step-to-step rise is 0 in all twelve alphabetic orthographies (printed in A.3)
  N1  control (must fire): the same detector on accuracy exp(-|sigma - 1|), which rises below 1, reports a rise
Japanese is reported, not asserted: A.3 claims the twelve alphabetic orthographies only."""
import os, sys
import numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); sys.path.insert(0, ROOT)
import model.languages as ml, model.cost as mc
S = np.linspace(0.001, 2.4, 2400)
rise = {}
for lang in ml.all_languages():
    w = 0.0
    for g in lang.grains:
        for sr in (None, 0.05, 0.3, 1.0, 2.4):
            a = np.array([mc.word_accuracy_reach(lang, g, s, mc.H0_DEFAULT, mc.KAPPA_DEFAULT, sr) for s in S])
            w = max(w, float(np.max(np.diff(a))))
    rise[lang.name] = w; print(f"  {lang.name:<11} largest rise {w:.3g}")
alpha = [k for k in rise if k != "Japanese"]
m1 = len(alpha) == 12 and all(rise[k] <= 0 for k in alpha)
n1 = float(np.max(np.diff(np.exp(-np.abs(S - 1))))) > 0
print(f"M1 twelve alphabetic orthographies never rise: {m1}; N1 planted rising accuracy detected: {'FIRES' if n1 else 'DID NOT FIRE'}")
sys.exit(0 if m1 and n1 else 1)
