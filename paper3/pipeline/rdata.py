"""
A minimal reader for R's serialization format, because the data was reachable
after all and only the container was in the way.

WHY THIS EXISTS. The item-level megastudy files are unreachable from this
session: elexicon.wustl.edu, crr.ugent.be, lexique.org and osf.io all return 403
through the proxy. But LexOPS (Taylor, Beith & Sereno 2020) bundles a lexicon
with `RT.ELP`, `Accuracy.ELP`, `RT.BLP` and `Accuracy.BLP` columns already
joined to a word list, and it lives on raw.githubusercontent.com, which passes.
The obstacle was never the data -- it was that the file is an xz-compressed
RData blob and this project has no R.

So: about 150 lines of format reader instead of a dependency. Rule 1 says the
pipeline is deliberately self-contained; adding rpy2 or a CRAN toolchain to read
four columns would trade that away for nothing.

THE FORMAT, as much of it as is needed. R's version-3 serialization is
big-endian XDR after a short header. Every object starts with a 32-bit flags
word:

    type    = flags & 0xFF
    has_attr = flags & (1 << 9)
    has_tag  = flags & (1 << 10)

Vectors are a length followed by that many elements. Strings are CHARSXP, each
a length plus bytes, with length -1 meaning NA. Attributes and pairlists are
LISTSXP chains terminated by NILVALUE. A data.frame is a VECSXP (generic list of
columns) carrying `names`, `row.names` and `class` attributes.

WHAT IS NOT IMPLEMENTED, and would raise rather than guess: environments,
closures, S4 objects, weak references, and byte code. None appears in a
data.frame of atomic columns. ALTREP is handled for the compact integer
sequences R uses for row.names, since a data.frame virtually always has one.

REFERENCE STRINGS. R interns symbols and encodings, referring back to them by
index. Getting that wrong silently shifts every column name by one, so the
reference table is maintained rather than skipped.
"""
import struct

# R SEXP type codes, only those a data.frame of atomic columns can contain.
NILSXP, SYMSXP, LISTSXP, CHARSXP = 0, 1, 2, 9
LGLSXP, INTSXP, REALSXP, STRSXP, VECSXP = 10, 13, 14, 16, 19
ALTREP_SXP, ATTRLANGSXP, ATTRLISTSXP = 238, 240, 241
REFSXP, NILVALUE_SXP, GLOBALENV_SXP = 255, 254, 253
UNBOUNDVALUE_SXP, MISSINGARG_SXP, BASENAMESPACE_SXP = 252, 251, 250
EMPTYENV_SXP, BASEENV_SXP = 242, 241

NA_INT = -2147483648


class RReader:
    def __init__(self, buf):
        self.b = buf
        self.i = 0
        self.refs = []

    # --- primitives -------------------------------------------------------
    def _int(self):
        v = struct.unpack_from(">i", self.b, self.i)[0]
        self.i += 4
        return v

    def _double(self):
        v = struct.unpack_from(">d", self.b, self.i)[0]
        self.i += 8
        return v

    def _doubles(self, n):
        # struct.unpack_from over a slice is ~40x faster than a Python loop at
        # the 260k-row scale this file has.
        v = struct.unpack_from(f">{n}d", self.b, self.i)
        self.i += 8 * n
        return list(v)

    def _ints(self, n):
        v = struct.unpack_from(f">{n}i", self.b, self.i)
        self.i += 4 * n
        return list(v)

    def _bytes(self, n):
        s = self.b[self.i:self.i + n]
        self.i += n
        return s

    # --- objects ----------------------------------------------------------
    def read(self):
        flags = self._int()
        t = flags & 0xFF
        has_attr = bool(flags & (1 << 9))
        has_tag = bool(flags & (1 << 10))

        if t in (NILVALUE_SXP, NILSXP):
            return None
        if t == REFSXP:
            idx = flags >> 8
            if idx == 0:
                idx = self._int()
            return self.refs[idx - 1]
        if t in (GLOBALENV_SXP, EMPTYENV_SXP, BASEENV_SXP, BASENAMESPACE_SXP,
                 UNBOUNDVALUE_SXP, MISSINGARG_SXP):
            return None

        if t == SYMSXP:
            name = self.read()
            self.refs.append(name)
            return name

        if t == CHARSXP:
            n = self._int()
            if n < 0:
                return None                      # NA_character_
            return self._bytes(n).decode("utf-8", "replace")

        if t in (LGLSXP, INTSXP):
            n = self._int()
            vals = self._ints(n)
            vals = [None if v == NA_INT else v for v in vals]
            if has_attr:
                self.read()
            return vals

        if t == REALSXP:
            n = self._int()
            vals = self._doubles(n)
            if has_attr:
                self.read()
            return vals

        if t == STRSXP:
            n = self._int()
            vals = [self.read() for _ in range(n)]
            if has_attr:
                self.read()
            return vals

        if t == VECSXP:
            n = self._int()
            vals = [self.read() for _ in range(n)]
            attrs = self.read() if has_attr else None
            return {"__list__": vals, "__attr__": attrs}

        if t in (LISTSXP, ATTRLISTSXP, ATTRLANGSXP):
            out = {}
            while True:
                attr = self.read() if has_attr else None
                tag = self.read() if has_tag else None
                val = self.read()
                if tag is not None:
                    out[tag] = val
                flags = self._int()
                t = flags & 0xFF
                has_attr = bool(flags & (1 << 9))
                has_tag = bool(flags & (1 << 10))
                if t in (NILVALUE_SXP, NILSXP):
                    return out
                if t not in (LISTSXP, ATTRLISTSXP, ATTRLANGSXP):
                    # Not a pairlist continuation: rewind so the caller sees it.
                    self.i -= 4
                    return out

        if t == ALTREP_SXP:
            info = self.read()
            state = self.read()
            self.read()                          # attributes, unused
            # The only ALTREP that appears here is a compact integer sequence
            # for row.names: state is [n, start, step].
            if isinstance(state, list) and len(state) == 3:
                n, start, step = state
                return list(range(int(start), int(start) + int(n) * int(step),
                                  int(step) or 1))
            return state if state is not None else info

        raise NotImplementedError(
            f"R SEXP type {t} at byte {self.i}: not needed for a data.frame of "
            "atomic columns, so it is refused rather than guessed at")


def read_rdata(path):
    """
    {name: dataframe} from an .rda / .RData file. dataframe is {column: list}.

    Handles the xz, gzip and uncompressed cases; R writes any of the three.
    """
    with open(path, "rb") as fh:
        magic = fh.read(6)
    if magic[:6] == b"\xfd7zXZ\x00":
        import lzma
        raw = lzma.open(path).read()
    elif magic[:2] == b"\x1f\x8b":
        import gzip
        raw = gzip.open(path).read()
    else:
        with open(path, "rb") as fh:
            raw = fh.read()

    # "RDX3\n" then "X\n" then three version ints, then an encoding string.
    if not raw.startswith(b"RDX"):
        raise ValueError("not an RData file")
    i = raw.index(b"\n") + 1
    if raw[i:i + 2] != b"X\n":
        raise ValueError("only XDR-format RData is supported")
    r = RReader(raw)
    r.i = i + 2
    ver = r._int()
    r._int(); r._int()                           # writer / min-reader versions
    if ver >= 3:
        n = r._int()
        r._bytes(n)                              # native encoding name

    # An .rda file's top level is a PAIRLIST of name -> object, so the reader
    # hands back {"lexops": <the data.frame>} rather than the frame itself. An
    # earlier version checked for the frame directly and silently returned
    # nothing -- the parse had worked and the unwrapping had not.
    top = r.read()
    out = {}
    if isinstance(top, dict) and "__list__" not in top:
        for name, obj in top.items():
            if isinstance(obj, dict) and "__list__" in obj:
                out[name] = obj
    elif isinstance(top, dict):
        out["__data__"] = top
    return out


def as_columns(obj):
    """{column: list} from the VECSXP a data.frame deserialises to."""
    if not isinstance(obj, dict) or "__list__" not in obj:
        return {}
    cols = obj["__list__"]
    attrs = obj.get("__attr__") or {}
    names = attrs.get("names") or []
    return {n: c for n, c in zip(names, cols)}
