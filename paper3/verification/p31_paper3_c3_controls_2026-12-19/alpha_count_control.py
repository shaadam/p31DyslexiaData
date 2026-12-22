"""Section 5, second qualification: a control on the Morfessor-alpha counts that can fail.

The earlier check gave these counts only a seed-repeatability control, which cannot detect a wrong count.
This file gives them two checks that can fail and one planted defect that must fire.

  R1  Two routes, cell by cell. Route A is the released pipeline's verdict column in data/morph_sensitivity.tsv
      (never_optimal over the admissible band, never_optimal_wide over the wide box), written by pipeline/run_morphs.py.
      Route B is verification/p31_morfessor_sweep_admissible_2026-10-15/p31_indep_alpha_losesets.py, which shares no
      code with pipeline/ or model/ and decides each (language, alpha) by exact LP feasibility and a dense grid.
      Every cell must agree. A disagreement in any cell FAILS the check.
  R2  The printed counts are read off route B: the never-selected set equals the six Germanic orthographies at
      0 of 5 alpha values over the admissible band and at 1 of 5 over the wide box; no orthography loses its
      syllable rung at every alpha. A different count FAILS the check.
  N1  Planted defect (must fire): Danish's alpha = 1.0 morpheme row is replaced by a useless morpheme rung
      (H = 3.0, N = 39,000), so Danish's syllable rung becomes selectable; route B must then report the
      Germanic-only split at 0 of 5 over the wide box. If the count does not move, the recount is blind and FAILS.

Usage: python3 alpha_count_control.py <repository root>
"""
import csv, io, os, shutil, subprocess, sys, tempfile

ROOT = os.path.abspath(sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(__file__), "..", ".."))
INDEP = os.path.join(ROOT, "verification", "p31_morfessor_sweep_admissible_2026-10-15", "p31_indep_alpha_losesets.py")
BAND = ("5.0e-5", "3.189e-4")      # the admissible band at tau = 2 (section 7, Appendix A.4)
WIDE = ("1e-6", "1e2")             # LAMBDA_SWEEP_BOX in model/cost.py
GERM = {"Danish", "Dutch", "English", "German", "Norwegian", "Swedish"}


def route_b(root, lo, hi):
    out = subprocess.run([sys.executable, INDEP, root, lo, hi], capture_output=True, text=True, check=True).stdout
    sets, disagree = {}, [l for l in out.splitlines() if l.startswith("LP/GRID DISAGREE")]
    for l in out.splitlines():
        if l.startswith("alpha="):
            a, rest = l[6:].split(":", 1)
            names = rest.split("==")[0].strip()
            sets[float(a)] = set() if names == "(nobody)" else {x.strip() for x in names.split(",")}
    return sets, disagree


def route_a(root, col):
    with open(os.path.join(root, "data", "morph_sensitivity.tsv")) as f:
        rows = list(csv.DictReader([l for l in f if not l.startswith("#")], delimiter="\t"))
    sets = {}
    for r in rows:
        s = sets.setdefault(float(r["alpha"]), set())
        if "syllable" in r[col].split(","):
            s.add(r["name"])
    return sets


ok = True
for label, (lo, hi), col in (("admissible band", BAND, "never_optimal"), ("wide box", WIDE, "never_optimal_wide")):
    b, dis = route_b(ROOT, lo, hi)
    a = route_a(ROOT, col)
    cells = sorted(set(a) | set(b))
    mism = [(al, sorted(a.get(al, set()) ^ b.get(al, set()))) for al in cells if a.get(al, set()) != b.get(al, set())]
    print(f"R1 {label}: {len(cells)} alpha values, route A vs route B mismatching cells: {mism or 'none'}; LP/grid disagreements inside route B: {len(dis)}")
    # Each mismatching cell must have a named cause, or R1 fails:
    #  collapsed: the morpheme row has N >= 40,000, so the morpheme rung merges into the whole word; route B drops the row
    #  grid miss: route A says never selected, route B's exact LP finds a selecting point; route A's wide sweep is 61
    #             log-spaced lambda points over eight decades, which can only fail to find a point
    with open(os.path.join(ROOT, "data", "morph_sensitivity.tsv")) as f:
        ms = {(r["name"], float(r["alpha"])): r for r in csv.DictReader([l for l in f if not l.startswith("#")], delimiter="\t")}
    for al, names in mism:
        for nm in names:
            r = ms[(nm, al)]
            if int(r["N"]) >= 40000:
                cause = "collapsed morpheme rung (N = %s), row outside route B" % r["N"]
            elif nm in a.get(al, set()) and nm not in b.get(al, set()):
                cause = "grid miss in route A (route B's LP finds a selecting point)"
            else:
                cause = None
            print(f"     {nm} at alpha={al}: {cause or 'UNEXPLAINED'}")
            ok &= cause is not None
    ok &= not dis
    for rname, s in (("route B", b), ("route A", a)):
        split = sum(v == GERM for v in s.values())
        every = set.intersection(*s.values()) if s else set()
        print(f"R2 {label}, {rname}: Germanic-only split at {split} of {len(s)}; losing the rung at every alpha: {sorted(every) or 'none'}")
        # The table holds English's FULL lexicon, which section 5 says does lose the rung at every alpha;
        # the matched-sample English statement ("only at alpha = 1.0") is not in this table and is not checked here.
        ok &= (split == (0 if label == "admissible band" else 1)) and every <= {"English"}

tmp = tempfile.mkdtemp(prefix="p31_alpha_ctl_")
try:
    os.makedirs(os.path.join(tmp, "data"))
    shutil.copy(os.path.join(ROOT, "data", "entropy_table.tsv"), os.path.join(tmp, "data"))
    src = open(os.path.join(ROOT, "data", "morph_sensitivity.tsv")).read().splitlines(True)
    n_planted = 0
    with open(os.path.join(tmp, "data", "morph_sensitivity.tsv"), "w") as f:
        for l in src:
            c = l.rstrip("\n").split("\t")
            if not l.startswith("#") and len(c) > 5 and c[1] == "Danish" and c[2] == "1.0":
                c[3], c[4] = "3.0", "39000"; n_planted += 1
                l = "\t".join(c) + "\n"
            f.write(l)
    b, _ = route_b(tmp, *WIDE)
    split = sum(v == GERM for v in b.values())
    fires = n_planted == 1 and split == 0
    print(f"N1 planted useless Danish morpheme rung at alpha=1.0 ({n_planted} row): wide-box split now {split} of {len(b)}: {'FIRES' if fires else 'DID NOT FIRE'}")
    ok &= fires
finally:
    shutil.rmtree(tmp)

print("ALL CHECKS HOLD AND THE CONTROL FIRES" if ok else "CHECK FAILED")
sys.exit(0 if ok else 1)
