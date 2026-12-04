"""
Read/merge/write for data/entropy_table.tsv.

The table carries one row per (language, grain). Two different drivers write
into it -- run_entropy.py owns the phoneme rows, run_syllable.py owns the
syllable rows -- so each needs to replace its own rows without destroying the
other's. Hence merge-by-key rather than truncate-and-write.
"""
import os

# Every driver that writes a row needs this, and it used to be copied into each
# of them. Adding four languages broke two drivers that still had the old copy.
LANG_NAME = {
    "en": "English", "es": "Spanish", "it": "Italian", "fi": "Finnish",
    "de": "German",
    # added for the Ziegler et al. (2010) comparison
    "hu": "Hungarian", "nl": "Dutch", "pt": "Portuguese", "fr": "French",
    # added to test the Germanic prediction of the project notes
    "da": "Danish", "sv": "Swedish", "no": "Norwegian",
}

COLS = ["lang", "name", "grain", "H", "N", "words", "mean_word_len",
        "mean_chunks"]

GRAIN_ORDER = {"phoneme": 0, "syllable": 1, "morpheme": 2, "word": 3}


def read_table(path):
    """[{col: value}] with H/N/lengths typed; [] if the file does not exist."""
    if not os.path.exists(path):
        return []
    rows = []
    with open(path, encoding="utf-8") as fh:
        header = fh.readline().rstrip("\n").split("\t")
        for line in fh:
            line = line.rstrip("\n")
            if not line.strip():
                continue
            r = dict(zip(header, line.split("\t")))
            r["H"] = float(r["H"])
            r["N"] = int(r["N"])
            r["words"] = int(r["words"])
            r["mean_word_len"] = float(r["mean_word_len"])
            r["mean_chunks"] = float(r["mean_chunks"])
            rows.append(r)
    return rows


def merge_rows(existing, new):
    """New rows replace existing ones with the same (lang, grain)."""
    by_key = {(r["lang"], r["grain"]): r for r in existing}
    for r in new:
        by_key[(r["lang"], r["grain"])] = r
    return sorted(by_key.values(),
                  key=lambda r: (GRAIN_ORDER.get(r["grain"], 9), -r["H"]))


def write_table(path, rows):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("\t".join(COLS) + "\n")
        for r in rows:
            fh.write("\t".join(
                f"{r[c]:.4f}" if isinstance(r[c], float) else str(r[c])
                for c in COLS) + "\n")
    return path


def update_table(path, new_rows):
    rows = merge_rows(read_table(path), new_rows)
    return write_table(path, rows)
