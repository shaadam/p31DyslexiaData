"""an internal note on MATCHED English rows (Paper 3 quotes m.<key> values; the project notes).

Builds a scratch copy (argv[1]) whose data/entropy_table.tsv carries English's
matched 20,000-word rows, exactly as pipeline/run_matched_english.py does
(set_english with the control table's H and N and the seed-31 sample lengths;
the BPE re-train is skipped because the P4 score reads only the four-rung ladder),
then runs lemma1_counts() there.

POSITIVE control: in the scratch copy, check_p4_rank_reversal() must reproduce the
tracked matched values m.p4.layer2 = 5,929 and m.p4.criteria_ambiguous = 190.
"""
import json, os, random, subprocess, sys
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
sys.path.insert(0, ROOT)
import pipeline.run_matched_english as rme
from pipeline.syllabify import read_alignment_file, syllabify_chunks, syllable_pairs

if len(sys.argv) > 1:
    S = sys.argv[1]
else:
    # No folder given: build the scratch copy the same way run_matched_english.py
    # does, and add this folder so the count script is importable there.
    import shutil
    S = rme.scratch("lemma1")
    shutil.copytree(os.path.dirname(os.path.abspath(__file__)),
                    os.path.join(S, "analysis", os.path.basename(os.path.dirname(os.path.abspath(__file__)))),
                    ignore=shutil.ignore_patterns("__pycache__", "*.out"))
src = os.path.join(ROOT, "data", "align_en.txt")
words = list(read_alignment_file(src))
samp = random.Random(31).sample(words, 20000)
n_sy = sum(len(syllable_pairs(syllabify_chunks(ch, True))) for ch in samp)
lengths = {"letters": sum(len(g) for ch in samp for g, _ in ch) / 20000,
           "units": {"phoneme": sum(len(ch) for ch in samp) / 20000,
                     "syllable": n_sy / 20000}}
hn = rme.control_en()
rme.set_english(S, hn=hn, lengths=lengths)
print("matched English rows set:", hn, lengths)
code = r'''
import json, os, sys, importlib.util
sys.path.insert(0, os.getcwd())
from model.theory import check_p4_rank_reversal
r = check_p4_rank_reversal()
spec = importlib.util.spec_from_file_location("l1", "analysis/p4-lemma1_2026-12-04a/p31_p4_lemma1_count.py")
m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
out = m.lemma1_counts()
out["POS_layer2"] = r["layer2"]; out["POS_criteria_ambiguous"] = r["criteria_ambiguous"]
print(json.dumps(out, default=str))
'''
res = subprocess.run([sys.executable, "-c", code], cwd=S, capture_output=True, text=True, timeout=1800)
if res.returncode:
    print(res.stderr[-3000:]); raise SystemExit(1)
out = json.loads(res.stdout.strip().split("\n")[-1])
print(json.dumps(out, indent=1))
print("POSITIVE control (matched layer2 5929, ambiguous 190):",
      "PASS" if (out["POS_layer2"], out["POS_criteria_ambiguous"]) == (5929, 190) else "FAIL")
