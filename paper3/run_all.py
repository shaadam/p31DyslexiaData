"""Run every script behind the numbers of Paper 3 and check that they come out.

    python3 run_all.py                    # the core run: no network, under 15 minutes
    python3 run_all.py --with-downloads   # also the ten checks that need third-party files
    python3 run_all.py --record           # maintainer: record the expected outputs

The core run executes each script in SCRIPTS from this folder, then checks three
things, and exits 0 only if all three hold:

  1. every script exits 0;
  2. every file under data/, verification/ and analysis/ that the scripts write is
     byte for byte the file shipped here (SHA-256, listed in CHECKSUMS.sha256), and
     what each script prints matches expected/<script>.txt once this folder's path
     is replaced by "." and the temporary folder by "<tmp>";
  3. every number the paper prints from the project's registry (numbers.tsv, one row
     per number, with the section it is in) is recomputed by check_numbers.py.

A file that a script did not write is checked too, so an input changed by one byte
fails the run.
"""
import hashlib
import os
import shutil
import subprocess
import sys
import tempfile
import time

ROOT = os.path.dirname(os.path.abspath(__file__))

SCRIPTS = [
    ("pipeline/run_matched_english.py", []),
    ("pipeline/run_duality.py", []),
    ("pipeline/run_convexification_gap.py", []),
    ("pipeline/run_ordering_stability.py", []),
    ("pipeline/run_evidence.py", []),
    ("pipeline/run_kanji_route.py", []),
    ("pipeline/run_kappa.py", []),
    ("pipeline/run_lambda_floor.py", []),
    ("pipeline/run_value_function.py", []),
    ("pipeline/run_config_diff.py", []),
    ("pipeline/run_botezatu.py", []),
    ("pipeline/run_makita.py", []),
    ("pipeline/run_tau_invariance.py", []),
    ("pipeline/run_prevalence.py", []),
    ("pipeline/run_fluency.py", []),
    ("pipeline/run_germanic_test.py", []),
    ("pipeline/run_morphs.py", []),
    ("pipeline/run_ziegler.py", []),
    ("pipeline/run_syll_sensitivity.py", []),
    ("pipeline/run_rime.py", []),
    ("pipeline/run_rime_duality.py", []),
    ("verification/p31_prevalence_gauge_2026-09-25.py", []),
    ("verification/p31_p5_floor_truncation_2026-09-25.py", []),
    ("verification/p31_derive_wave12_2026-09-17.py", []),
    ("verification/p31_paper3_review_triage_2026-09-24.py", []),
    ("verification/p31_ordering_certificate_2026-09-25.py", []),
    ("verification/p31_mixture_example_2026-11-28.py", []),
    ("verification/p31_coupling_rederive_2026-10-09/p31_response_rederive.py", []),
    ("verification/p31_p3_appendix_searches.py", []),
    ("verification/p31_rime_english_subsample.py", []),
    ("verification/p31_appendix_checks_2026-12-02/cert.py", ["{root}"]),
    ("verification/p31_appendix_checks_2026-12-02/p2ray.py", ["{root}"]),
    ("verification/p31_appendix_checks_2026-12-02/p2ray_control.py", ["{root}"]),
    ("analysis/p4-lemma1_2026-12-04a/p31_p4_lemma1_count.py", []),
    ("analysis/p4-lemma1_2026-12-04a/p31_p4_lemma1_matched.py", []),
    ("verification/p31_paper3_appendix_tables_2026-12-04.py", []),
    ("verification/p31_paper3_step_test_2026-12-18.py", []),
    ("verification/p31_paper3_slope_vs_ziegler_2026-12-18.py", []),   # reads the line above's printed output
    ("verification/p31_paper3_floor_slopes_2026-12-18.py", []),
    ("verification/p31_paper3_c3_controls_2026-12-19/acquisition_monotone.py", []),
    ("verification/p31_paper3_c3_controls_2026-12-19/alpha_count_control.py", []),
    ("verification/p31_paper3_c3_controls_2026-12-19/hungarian_threshold.py", []),
    ("verification/p31_paper3_c3_controls_2026-12-19/slope_sign_control.py", []),
    ("verification/p31_paper3_supporting_numbers_2026-12-22.py", []),
    ("verification/p31_paper3_worked_examples_2026-12-22.py", []),
    ("verification/p31_rank_facts_2026-12-22.py", []),
    ("verification/p31_paper3_premise_checks_2026-12-22.py", []),
    ("verification/p31_paper3_protection_predictions_2026-12-24.py", []),
    ("verification/p31_paper3_protection_sample_size_2026-12-24.py", []),
]

# Each needs a third-party file in data/raw/ (see README.md, "Optional checks").
OPTIONAL = [
    ("pipeline/run_lexicon.py", ["en"], ["lexops.rda"]),
    ("pipeline/run_lexicon.py", ["fr"], ["FLP.words.csv", "fr_50k.txt"]),
    ("pipeline/run_length.py", [], ["lexops.rda"]),
    ("verification/p31_japanese_check.py", [], ["JmdictFurigana.txt"]),
    ("pipeline/run_development.py", [], ["data_study1_long.sav"]),
    ("verification/p31_paper3_raw_latency_2026-12-18/raw_latency_slopes.py", [], ["data_study1_long.sav"]),
    ("verification/p31_paper3_c3_controls_2026-12-19/hess_interval_control.py", [], ["data_study1_long.sav"]),
    ("verification/p31_paper3_premise_checks_2026-12-22.py", ["kana"], ["JmdictFurigana.txt"]),
    ("verification/p31_paper3_premise_checks_2026-12-22.py", ["latency"], ["data_study1_long.sav"]),
    ("verification/p31_verify_rows_1_23_1_24_2026-09-08.py", [], ["de_50k.txt", "es_50k.txt", "fi_50k.txt"]),
]

WATCH = ("data", "verification", "analysis")
SKIP_EXT = (".py", ".wls", ".pyc")


def slug(script, args):
    s = script.replace("/", "__")
    return s + ("__" + "_".join(a for a in args if a != "{root}") if any(a != "{root}" for a in args) else "")


def files():
    out = {}
    for sub in WATCH:
        for base, dirs, names in os.walk(os.path.join(ROOT, sub)):
            dirs[:] = [d for d in dirs if d not in ("__pycache__", "raw")]
            for n in names:
                if n.endswith(SKIP_EXT):
                    continue
                p = os.path.join(base, n)
                out[os.path.relpath(p, ROOT)] = hashlib.sha256(open(p, "rb").read()).hexdigest()
    return out


def run_one(script, args, tmp):
    env = dict(os.environ, MPLBACKEND="Agg", TMPDIR=tmp, PYTHONHASHSEED="0")
    for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
              "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
        env[k] = "1"
    a = [x.replace("{root}", ROOT) for x in args]
    t0 = time.time()
    r = subprocess.run([sys.executable, os.path.join(ROOT, script)] + a, cwd=ROOT, env=env,
                       capture_output=True, text=True)
    out = r.stdout + r.stderr
    # longest form first: on macOS /tmp is /private/tmp, and replacing the short form
    # first would leave "/private" in front of the placeholder
    for path, mark in sorted(((os.path.realpath(ROOT), "."), (ROOT, "."),
                              (os.path.realpath(tmp), "<tmp>"), (tmp, "<tmp>")),
                             key=lambda pm: -len(pm[0])):
        out = out.replace(path, mark)
    return r.returncode, time.time() - t0, out


def main():
    record = "--record" in sys.argv
    downloads = "--with-downloads" in sys.argv
    jobs = [(s, a) for s, a in SCRIPTS]
    skipped = []
    if downloads or record:
        for s, a, need in OPTIONAL:
            missing = [n for n in need if not os.path.exists(os.path.join(ROOT, "data", "raw", n))]
            if missing:
                skipped.append((s, a, missing))
            else:
                jobs.append((s, a))
    expected_dir = os.path.join(ROOT, "expected")
    checksums = os.path.join(ROOT, "CHECKSUMS.sha256")
    if not record:
        want = {}
        for line in open(checksums, encoding="utf-8"):
            h, p = line.rstrip("\n").split("  ", 1)
            want[p] = h
        before = files()
        changed_before = sorted(p for p in want if before.get(p) != want[p])
        if changed_before:
            print("Shipped files that differ from CHECKSUMS.sha256 BEFORE the run:")
            for p in changed_before:
                print("  ", p)
    tmp = tempfile.mkdtemp(prefix="p31_paper3_")
    rows, bad = [], 0
    t_all = time.time()
    try:
        for script, args in jobs:
            code, secs, out = run_one(script, args, tmp)
            name = slug(script, args) + ".txt"
            if record:
                os.makedirs(expected_dir, exist_ok=True)
                open(os.path.join(expected_dir, name), "w", encoding="utf-8").write(out)
                same = "recorded"
            else:
                ref = os.path.join(expected_dir, name)
                same = ("same" if os.path.exists(ref)
                        and open(ref, encoding="utf-8").read() == out else "DIFFERS")
                if (script, args) not in SCRIPTS and not os.path.exists(ref):
                    same = "not held"        # an optional check: no printed output is included for it
            ok = code == 0 and same in ("same", "recorded", "not held")
            bad += not ok
            rows.append((script + (" " + " ".join(a for a in args if a != "{root}") if args else ""),
                         code, secs, same))
            print(f"{'ok ' if ok else 'BAD'} exit {code}  {secs:6.1f} s  printed output {same:<8}  "
                  f"{rows[-1][0]}", flush=True)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    after = files()
    if record:
        with open(checksums, "w", encoding="utf-8") as fh:
            for p in sorted(after):
                fh.write(f"{after[p]}  {p}\n")
        print(f"recorded {len(after)} file checksums and {len(rows)} printed outputs")
        return 0 if bad == 0 else 1
    differ = sorted(p for p in set(want) | set(after) if want.get(p) != after.get(p))
    print(f"\n{len(rows)} scripts run in {time.time() - t_all:.0f} s; {bad} failed or printed something else")
    print(f"{len(after)} files checked against CHECKSUMS.sha256; {len(differ)} differ")
    for p in differ[:20]:
        print("   differs:", p)
    for s, a, missing in skipped:
        print(f"   not run (missing data/raw/{', '.join(missing)}): {s} {' '.join(a)}")
    r = subprocess.run([sys.executable, os.path.join(ROOT, "check_numbers.py")], cwd=ROOT)
    ok = bad == 0 and not differ and r.returncode == 0
    print("\nALL CHECKS PASS" if ok else "\nFAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
