"""English rime grain on 20,000-word samples (Paper 3, section 8.1).

    python3 verification/p31_rime_english_subsample.py

Section 8.1 compares the English rime grain with the English phoneme grain "on
20,000-word samples": about 0.77 bits per unit against 0.93. The phoneme figure is
the English row of data/lexicon_size_control.tsv (0.9254, the seed-31 sample of
20,000 words). The rime figure comes from five seeded samples (seeds 1 to 5). This
script measures the rime grain on those five and, for a same-sample comparison, on
the seed-31 sample, with pipeline/run_rime.py's own measure().

Check: on seeds 1 to 5 every rime value lies in [0.765, 0.775] (prints as "about
0.77"); on every sample, seed 31 included, the rime value is below the phoneme value
read from the table.
Control: the same samples cut at a random point inside each syllable instead of at
the vowel ("random" mode in run_rime.py) must fall outside that band. If it does
not, the check cannot tell the rime cut from any other cut and the run fails.
Exit status 0 only if the check passes and the control fires.
"""
import os
import random
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)

from pipeline.run_rime import measure                              # noqa: E402
from pipeline.syllabify import read_alignment_file                 # noqa: E402

PATH = os.path.join(ROOT, "data", "align_en.txt")
SEEDS = (31, 1, 2, 3, 4, 5)
SAMPLE = 20000
BAND = (0.765, 0.775)


def phoneme_h():
    with open(os.path.join(ROOT, "data", "lexicon_size_control.tsv"), encoding="utf-8") as fh:
        for line in fh:
            f = line.rstrip("\n").split("\t")
            if len(f) > 3 and f[0] == "en" and f[2] == "phoneme":
                return float(f[3])
    raise SystemExit("no English phoneme row in data/lexicon_size_control.tsv")


def main():
    n = sum(1 for _ in read_alignment_file(PATH))
    ph = phoneme_h()
    print(f"English list: {n} words; phoneme grain on the seed-31 sample: H = {ph:.4f}")
    ok, fired = True, True
    for seed in SEEDS:
        keep = set(random.Random(seed).sample(range(n), SAMPLE))
        r = measure(PATH, True, "rime", keep=keep)
        c = measure(PATH, True, "random", seed=0, keep=keep)
        inside = r["H"] < ph and (seed == 31 or BAND[0] <= r["H"] <= BAND[1])
        c_inside = BAND[0] <= c["H"] <= BAND[1]
        ok &= inside
        fired &= not c_inside
        print(f"  seed {seed:2d}: rime H = {r['H']:.4f}, N = {r['N']}, words = {r['words']}"
              f"  {'pass' if inside else 'FAIL'}"
              f" | control (random cut) H = {c['H']:.4f}"
              f"  {'fired' if not c_inside else 'DID NOT FIRE'}")
    print("CHECK", "PASS" if ok else "FAIL", "| CONTROL", "fired" if fired else "DID NOT FIRE")
    sys.exit(0 if ok and fired else 1)


if __name__ == "__main__":
    main()
