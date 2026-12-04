"""The Japanese numbers of Paper 3, recomputed from the public furigana dictionary.

    python3 verification/p31_japanese_check.py

Needs data/raw/JmdictFurigana.txt from JmdictFurigana release 2.3.1+2026-07-25
(Doublevil, https://github.com/Doublevil/JmdictFurigana, MIT; built from JMdict and
KANJIDIC of the Electronic Dictionary Research and Development Group, CC BY-SA 4.0).
fetch_sources.py downloads it and checks its SHA-256. A later release gives slightly
different counts (on the 2026-12 release, 5,824 kanji in place of 5,814 for the
character rung), which is why the release is pinned.

Checks, each against a stated value:
  1. the kanji-char and kanji-word rows of data/japanese_grains.tsv (H, N, and the
     mean word length L), to full floating-point precision;
  2. section 4's counts: 219,703 distinct kanji spellings and 5,855 distinct kanji;
  3. section 4's costs at zero severity, under the adopted storage price: 1.30 bits
     with the rung counted as 5,855 characters, 44.07 bits as 219,703 spellings,
     8.13 bits as 40,000 spellings;
  4. with 40,000 spellings, Japanese fails at severity 0.698 (threshold 2).
Controls, which must fire:
  a. the same measurement with the dictionary's first 1,000 lines removed must NOT
     reproduce check 1;
  b. with the rung counted as 5,855 characters Japanese must never fail (no critical
     severity), so check 4's value is not produced whatever the count.
Exit status 0 only if every check passes and both controls fire.
"""
import copy
import hashlib
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)

import pipeline.japanese as jpn                                     # noqa: E402
from model.cost import LAMBDA_DEFAULT, cost, sigma_critical        # noqa: E402
from model.languages import all_languages                          # noqa: E402

SHA256 = "2d5a6a11195ecfbaa56586720fa4e869e5db146eb2973683161fa54fce3936d7"
FAILS = []


def check(label, ok, detail):
    print(f"  {'PASS' if ok else 'FAIL'}  {label}: {detail}")
    if not ok:
        FAILS.append(label)


def table_rows():
    rows, L = {}, None
    with open(os.path.join(ROOT, "data", "japanese_grains.tsv"), encoding="utf-8") as fh:
        for line in fh:
            if line.startswith("# L (mean word length"):
                L = float(line.split("=")[1])
            elif not line.startswith("#") and not line.startswith("grain"):
                f = line.rstrip("\n").split("\t")
                rows[f[0]] = (float(f[1]), int(f[2]))
    return rows, L


def main():
    path = jpn.FURIGANA
    if not os.path.exists(path):
        print(f"missing {os.path.relpath(path, ROOT)}: run python3 fetch_sources.py first")
        sys.exit(2)
    digest = hashlib.sha256(open(path, "rb").read()).hexdigest()
    check("release", digest == SHA256, f"sha256 {digest[:16]}... (pinned 2.3.1+2026-07-25)")

    rows, L = table_rows()
    grains, c = jpn.measure(restrict=None)
    for g in ("kanji-char", "kanji-word"):
        got = (grains[g]["H"], grains[g]["N"])
        check(f"table row {g}", got == rows[g], f"H {got[0]!r}, N {got[1]} against {rows[g]}")
    check("table L", c["mean_word_len"] == L, f"{c['mean_word_len']!r} against {L!r}")
    check("distinct kanji spellings", c["distinct_words"] == 219703, f"{c['distinct_words']:,}")
    check("distinct kanji", c["chars_used"] == 5855, f"{c['chars_used']:,}")

    jp = {l.name: l for l in all_languages()}["Japanese"]
    for n, want in ((5855, "1.30"), (219703, "44.07"), (40000, "8.13")):
        j2 = copy.deepcopy(jp)
        g = [x for x in j2.grains if x.name == "kanji-word"][0]
        g.N = n
        got = f"{cost(g, 0, j2.L):.2f}"
        check(f"zero-severity cost, {n:,} stored units", got == want, f"{got} bits (lambda {LAMBDA_DEFAULT})")
        if n == 40000:
            s = sigma_critical(j2, 2.0, tol=1e-7)
            check("critical severity at 40,000", s is not None and f"{s:.3f}" == "0.698", f"{s}")
        if n == 5855:
            s = sigma_critical(j2, 2.0, tol=1e-7)
            fired = s is None
            print(f"  CONTROL b (5,855 characters): critical severity {s} -> "
                  f"{'fired' if fired else 'DID NOT FIRE'}")
            if not fired:
                FAILS.append("control b")

    # Control a: a truncated copy of the dictionary must not reproduce the table.
    tmp = os.path.join(os.environ.get("TMPDIR", "/tmp"), "p31_jmdict_control.txt")
    with open(path, encoding="utf-8") as src, open(tmp, "w", encoding="utf-8") as dst:
        for i, line in enumerate(src):
            if i >= 1000:
                dst.write(line)
    jpn.read_furigana.__defaults__ = (tmp,)
    try:
        g2, _ = jpn.measure(restrict=None)
    finally:
        jpn.read_furigana.__defaults__ = (path,)
        os.remove(tmp)
    same = all((g2[g]["H"], g2[g]["N"]) == rows[g] for g in ("kanji-char", "kanji-word"))
    print(f"  CONTROL a (first 1,000 lines removed): kanji-char H {g2['kanji-char']['H']:.6f}, "
          f"N {g2['kanji-char']['N']} -> {'DID NOT FIRE' if same else 'fired'}")
    if same:
        FAILS.append("control a")

    print("ALL PASS" if not FAILS else f"FAILED: {FAILS}")
    sys.exit(0 if not FAILS else 1)


if __name__ == "__main__":
    main()
