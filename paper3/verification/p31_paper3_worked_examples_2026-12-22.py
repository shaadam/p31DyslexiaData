"""Worked examples, grain table and Danish mixture of Paper 3, on the matched English rows of Section 3.

    python3 verification/p31_paper3_worked_examples_2026-12-22.py        (about a minute, no network)

Prints, each with a control that must fail:
  A  Sections 2.1 and 6.3: the severities of the worked examples (English, German, Japanese, and Finnish for Figure 4)
     at lambda = 2e-4 and tau = 2, the kanji-word line of Figure 1's last panel, and layer 2's word accuracy on both sides of German's grain switch.
     Control: at lambda = 4e-4 German's switch moves.
  B  Appendix Table B5: H, N and units per word for every measured grain, and each orthography's
     cost at zero severity and critical severity.
     Control: English's full-lexicon rows give a different phoneme row.
  C  Section 5: the mixture that shadows Danish's syllable grain and its distance below that grain.
     Control: with 6,300 unit types the syllable grain is dominated by the morpheme grain.
  D  Figure 2: the status of each syllable grain over the admissible band, on the four-grain ladder and on
     the byte-pair set. Control: over the wide sweep Hungarian's ladder status changes.

The matched rows are built as pipeline/run_matched_english.py builds them, in a throwaway copy of model/,
pipeline/ and data/; nothing in this folder is written.
"""
import contextlib
import io
import os
import sys

sys.dont_write_bytecode = True
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

WORK = r'''
import os, sys
sys.dont_write_bytecode = True
sys.path.insert(0, os.getcwd())
from model import languages
from model.cost import cost, cost_reach, sigma_critical, word_accuracy
from pipeline import run_duality as rd
LAM, TAU = 2e-4, 2.0
Lad = {l.name: l for l in languages.all_languages()}
ok = True
units = lambda l, g: l.L / g.size
B = lambda g, lam=LAM: g.H + lam * g.N
def switches(l, lam=LAM):
    """(from, to, severity) along the lower envelope, exact up to float arithmetic."""
    cur, s, out = min(l.grains, key=lambda g: B(g, lam)), 0.0, []
    while True:
        c = [((B(g, lam) - B(cur, lam)) / (units(l, cur) - units(l, g)), g.name, g)
             for g in l.grains if units(l, g) < units(l, cur) - 1e-9]
        c = [x for x in c if x[0] >= s - 1e-12]
        if not c:
            return out
        s, _n, g = min(c, key=lambda x: (x[0], units(l, x[2])))
        out.append((cur, g, s)); cur = g
def crit(l, g, lam=LAM):
    return (TAU - B(g, lam)) / (units(l, g) - 1)

print("A. Worked examples, lambda = 2e-4, tau = 2")
for n in ("English", "German", "Japanese", "Finnish"):
    l = Lad[n]; c = sigma_critical(l, TAU); sw = switches(l)
    print(f"  {n:<9} fails past {'no severity' if c is None or c == float('inf') else '%.3f' % c}; switches below it:",
          "; ".join(f"{a.name} to {b.name} at {s:.4f}" for a, b, s in sw if c is None or s < c) or "none")
    print("            cost at zero severity:", ", ".join(f"{g.name} {B(g):.3f}" for g in l.grains))
de = Lad["German"]; ph = {g.name: g for g in de.grains}["phoneme"]
print(f"  German with the phoneme grain alone fails past {crit(de, ph):.3f}")
a, b, s0 = switches(de)[0]
print(f"  German at the switch, equal severities: accuracy {word_accuracy(a, s0, de.L):.3f} before, {word_accuracy(b, s0, de.L):.3f} after")
s1 = switches(de, 4e-4)[0][2]
c = abs(s1 - s0) > 0.01; ok &= c
print(f"  control (lambda = 4e-4 moves the switch, to {s1:.3f}):", "FIRES" if c else "DOES NOT FIRE")

jp = Lad["Japanese"]; jg = {g.name: g for g in jp.grains}
diff = lambda f: min(f(jg["kanji-word"], i / 1000) - f(jg["mora"], i / 1000) for i in range(0, 20001))
acq = diff(lambda g, x: cost_reach(jp, g, x, lam=LAM)); pl = diff(lambda g, x: cost(g, x, jp.L, LAM))
print(f"  Japanese kanji word minus mora, smallest difference over severities 0 to 20: acquisition version {acq:.3f} bits")
c = acq > 0 > pl; ok &= c
print(f"  control (plain version, {pl:.3f}, the kanji word becomes the cheaper):", "FIRES" if c else "DOES NOT FIRE")

print("\nB. Measured inputs (Table B5): H, N, units per word; then cost at zero severity")
for n, l in Lad.items():
    print(f"  {n:<11}", " | ".join(f"{g.name} {g.H:.4f} {g.N:,} {units(l, g):.2f} ({B(g):.3f})" for g in l.grains),
          "| critical severity", "none" if sigma_critical(l, TAU) in (None, float("inf")) else f"{sigma_critical(l, TAU):.3f}")
full = [r.split("\t") for r in open(os.environ["P31_ROOT"] + "/data/entropy_table.tsv", encoding="utf-8")]
fr = [r for r in full if r[0] == "en" and r[2] == "phoneme"][0]
en = {g.name: g for g in Lad["English"].grains}["phoneme"]
c = (float(fr[3]), int(fr[4])) != (en.H, en.N); ok &= c
print(f"  control (full-lexicon English phoneme row is {fr[3]}, {fr[4]}):", "FIRES" if c else "DOES NOT FIRE")

print("\nC. Danish syllable grain against a mixture of phoneme and morpheme grains with the same inventory")
l = Lad["Danish"]; d = {g.name: g for g in l.grains}; p, s, m = d["phoneme"], d["syllable"], d["morpheme"]
w = (m.N - s.N) / (m.N - p.N)
mix = lambda f: w * f(p) + (1 - w) * f(m)
print(f"  weight on the phoneme grain {w:.4f} (one part to {(1 - w) / w:.2f}); mixture H {mix(lambda g: g.H):.4f} against {s.H:.4f}, gap {s.H - mix(lambda g: g.H):.4f}")
print(f"  links per word: phoneme {units(l, p) - 1:.2f}, syllable {units(l, s) - 1:.3f}, morpheme {units(l, m) - 1:.2f}, mixture {mix(lambda g: units(l, g)) - 1:.3f}")
dom = lambda N: m.N <= N and m.H <= s.H and units(l, m) <= units(l, s)
c = dom(6300) and not dom(s.N); ok &= c
print("  control (6,300 unit types make it dominated, 5,367 do not):", "FIRES" if c else "DOES NOT FIRE")

print("\nD. Status of each syllable grain over the admissible band: four-grain ladder, byte-pair set")
lad, fro = rd.run(False), rd.run(True)
for n in lad:
    print(f"  {n:<11}{lad[n]['syllable']['verdict']:<14}{fro[n]['syllable']['verdict']}")
rd.BOX_LAM = (1e-6, 1e2)
wide = rd.run(False)
c = wide["Hungarian"]["syllable"]["verdict"] == "used" and lad["Hungarian"]["syllable"]["verdict"] == "box-excluded"; ok &= c
print("  control (wide sweep 1e-6 to 100 lets Hungarian's be selected):", "FIRES" if c else "DOES NOT FIRE")
print("\nALL CONTROLS FIRE" if ok else "\nA CONTROL FAILED")
sys.exit(0 if ok else 1)
'''


def matched_copy(name):
    """The throwaway copy with matched English rows, the byte-pair rows included."""
    import pipeline.run_matched_english as m
    os.makedirs(m.OUTDIR, exist_ok=True)
    with contextlib.redirect_stdout(io.StringIO()):
        lengths, bpe = m.matched_bpe_and_lengths()
    d = m.scratch(name)
    m.set_english(d, m.control_en(), lengths)
    path = os.path.join(d, "data", "bpe_frontier.tsv")
    with open(path, encoding="utf-8") as fh:
        keep = [l for l in fh if not l.startswith("en\t")]
    with open(path, "w", encoding="utf-8") as fh:
        fh.writelines(keep + bpe)
    return m, d


def main():
    os.environ["P31_ROOT"] = ROOT
    m, d = matched_copy("worked")
    print(m.run(d, ["-c", WORK]), end="")


if __name__ == "__main__":
    main()
