"""Recompute every registry number Paper 3 prints and compare it with the printed text.

    python3 check_numbers.py

numbers.tsv lists each number the paper wraps in the project's registry: its key,
the text printed in the paper, and the section it appears in. The registry
(pipeline/canonical.py) computes each key from the files in data/ and
verification/logs/, or live from the model. A number is reproduced when the
computed text equals the printed text exactly. Exit status 0 only if every number
is reproduced.
"""
import os
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)

from pipeline.canonical import VALUES                              # noqa: E402


def main():
    rows = []
    with open(os.path.join(ROOT, "numbers.tsv"), encoding="utf-8") as fh:
        next(fh)
        for line in fh:
            key, printed, section = line.rstrip("\n").split("\t")
            rows.append((key, printed, section))
    bad = []
    for key, printed, section in rows:
        try:
            got = VALUES[key]()
        except Exception as exc:                                    # noqa: BLE001
            got = f"<could not compute: {exc}>"
        if got != printed:
            bad.append((key, printed, got, section))
    print(f"{len(rows) - len(bad)} of {len(rows)} printed registry numbers reproduced "
          f"({len(set(k for k, _, _ in rows))} distinct keys)")
    for key, printed, got, section in bad:
        print(f"  NOT REPRODUCED  {key}: printed {printed!r}, computed {got!r}  ({section})")
    return 0 if not bad else 1


if __name__ == "__main__":
    sys.exit(main())
