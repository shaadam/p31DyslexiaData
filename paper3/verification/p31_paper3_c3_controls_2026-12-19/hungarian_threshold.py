"""Section 5 and section 3: the largest storage cost at which Hungarian's syllable rung is selected, and the whole-word
vocabulary at which the admissible band's lower edge (tau / V) falls below it.
Exact LP over (lambda, sigma), sigma in [0, 2.4], on the default-alpha ladder (phoneme, syllable, morpheme at alpha = 1.0,
whole word with H = 0 and N = V = 40,000), the same ladder as p31_indep_alpha_losesets.py.
  H1  lambda_max is about 2.4e-5 and tau / lambda_max is about 84,000 (printed in sections 3 and 5)
  N1  control (must fire): at V = 90,000 the band edge tau / V is below lambda_max, so the rung becomes selectable
usage: python3 hungarian_threshold.py <repository root>"""
import csv, os, sys
from scipy.optimize import linprog
R = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")
TAU, V = 2.0, 40000
rows = lambda p: list(csv.DictReader([l for l in open(p) if not l.startswith("#")], delimiter="\t"))
tab = {(r["lang"], r["grain"]): r for r in rows(os.path.join(R, "data", "entropy_table.tsv"))}
ms = [r for r in rows(os.path.join(R, "data", "morph_sensitivity.tsv")) if r["lang"] == "hu" and r["alpha"] == "1.0"][0]
L = float(tab[("hu", "phoneme")]["mean_word_len"])
G = [(g, float(tab[("hu", g)]["H"]), int(tab[("hu", g)]["N"]),
      max(0.0, L / (float(tab[("hu", g)]["mean_word_len"]) / float(tab[("hu", g)]["mean_chunks"])) - 1)) for g in ("phoneme", "syllable")]
G.append(("morpheme", float(ms["H"]), int(ms["N"]), max(0.0, float(ms["morphs_per_word"]) - 1)))
def lam_max(v):
    gg = G + [("word", 0.0, v, 0.0)]; s = gg[1]
    A = [[s[2] - o[2], s[3] - o[3]] for o in gg if o[0] != "syllable"]; b = [o[1] - s[1] for o in gg if o[0] != "syllable"]
    r = linprog([-1, 0], A_ub=A, b_ub=b, bounds=[(0, 1), (0, 2.4)], method="highs"); assert r.status == 0
    return r.x[0]
lm = lam_max(V)
h1 = 2.35e-5 < lm < 2.45e-5 and 83000 < TAU / lm < 85000
print(f"H1 lambda_max {lm:.4e}; tau/lambda_max {TAU / lm:,.0f}; band edge at V = 40,000 is {TAU / V:.1e}: {h1}")
lm9 = lam_max(90000); n1 = TAU / 90000 < lm9
print(f"N1 control V = 90,000: band edge {TAU / 90000:.3e} below lambda_max {lm9:.3e}, rung selectable: {'FIRES' if n1 else 'DID NOT FIRE'}")
sys.exit(0 if h1 and n1 else 1)
