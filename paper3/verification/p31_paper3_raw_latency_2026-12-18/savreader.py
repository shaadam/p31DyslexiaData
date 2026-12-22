"""Minimal reader for SPSS system files ($FL2, uncompressed or bytecode-compressed), stdlib only.
an earlier run, because pyreadstat cannot be built or loaded on this machine (x86_64 Python
under Rosetta; no compiler for that architecture). Format per the PSPP documentation of the
system-file format. Raises on anything it does not implement (zlib $FL3, very long strings).
"""
import struct

def read_sav(path):
    b = open(path, "rb").read()
    if b[:4] != b"$FL2":
        raise ValueError("not an uncompressed/bytecode SPSS file: %r" % b[:4])
    layout, ncase_size, compression, weight_idx, ncases = struct.unpack_from("<5i", b, 64)
    if layout not in (2, 3):
        raise ValueError("big-endian or unknown layout %d" % layout)
    bias = struct.unpack_from("<d", b, 84)[0]
    pos = 176
    slots = []          # per 8-byte slot: (name, type) ; type -1 = continuation
    longnames = {}
    encoding = "latin-1"
    sysmis = None
    while True:
        rt = struct.unpack_from("<i", b, pos)[0]; pos += 4
        if rt == 2:
            typ, has_lab, nmiss, _pf, _wf = struct.unpack_from("<5i", b, pos); pos += 20
            name = b[pos:pos+8]; pos += 8
            if has_lab:
                ln = struct.unpack_from("<i", b, pos)[0]; pos += 4
                pos += (ln + 3) // 4 * 4
            pos += abs(nmiss) * 8
            slots.append((name, typ))
        elif rt == 3:
            n = struct.unpack_from("<i", b, pos)[0]; pos += 4
            for _ in range(n):
                pos += 8
                ln = b[pos]; pos += 1
                pos += (ln + 1 + 7) // 8 * 8 - 1
            rt4, nv = struct.unpack_from("<2i", b, pos); pos += 8
            if rt4 != 4: raise ValueError("value-label record not followed by type 4")
            pos += 4 * nv
        elif rt == 6:
            n = struct.unpack_from("<i", b, pos)[0]; pos += 4 + 80 * n
        elif rt == 7:
            sub, size, count = struct.unpack_from("<3i", b, pos); pos += 12
            data = b[pos:pos + size * count]; pos += size * count
            if sub == 4:
                sysmis = struct.unpack_from("<d", data, 0)[0]
            elif sub == 13:
                for kv in data.decode("latin-1").split("\t"):
                    if "=" in kv:
                        k, v = kv.split("=", 1); longnames[k.strip()] = v
            elif sub == 14 and data.strip(b"\x00 "):
                raise ValueError("very long string variables are not implemented")
            elif sub == 20:
                encoding = data.decode("ascii").strip() or encoding
        elif rt == 999:
            pos += 4; break
        else:
            raise ValueError("unknown record type %d at %d" % (rt, pos - 4))
    if len(slots) != ncase_size:
        raise ValueError("slot count %d != header case size %d" % (len(slots), ncase_size))
    if sysmis is None:
        sysmis = -struct.unpack("<d", b"\xff\xff\xff\xff\xff\xff\xef\x7f")[0]
    enc = {"windows-1252": "cp1252", "UTF-8": "utf-8"}.get(encoding, encoding)
    # variables: start slot, number of slots, type
    vars_ = []
    i = 0
    while i < len(slots):
        name, typ = slots[i]
        if typ == -1: raise ValueError("continuation slot without a string variable")
        nsl = 1 if typ == 0 else (typ + 7) // 8
        short = name.decode(enc).strip()
        vars_.append((longnames.get(short, short), typ, i, nsl)); i += nsl
    # data
    rows = []
    def emit(vals):
        rec = {}
        for nm, typ, st, nsl in vars_:
            if typ == 0:
                v = vals[st]; rec[nm] = None if v is None else v
            else:
                raw = b"".join(vals[st:st+nsl])[:typ]
                rec[nm] = raw.decode(enc, "replace").rstrip()
        rows.append(rec)
    nslot = len(slots); isstr = [t != 0 for _, t in slots]
    if compression == 0:
        for _ in range(ncases):
            vals = []
            for k in range(nslot):
                chunk = b[pos:pos+8]; pos += 8
                if isstr[k]: vals.append(chunk)
                else:
                    v = struct.unpack("<d", chunk)[0]; vals.append(None if v == sysmis else v)
            emit(vals)
    elif compression == 1:
        vals = []; done = False
        while not done:
            ctrl = b[pos:pos+8]; pos += 8
            if len(ctrl) < 8: break
            for c in ctrl:
                k = len(vals)
                if c == 0: continue
                if c == 252: done = True; break
                if c == 253:
                    chunk = b[pos:pos+8]; pos += 8
                    vals.append(chunk if isstr[k] else struct.unpack("<d", chunk)[0])
                elif c == 254:
                    if not isstr[k]: raise ValueError("code 254 on a numeric slot")
                    vals.append(b" " * 8)
                elif c == 255:
                    if isstr[k]: raise ValueError("code 255 on a string slot")
                    vals.append(None)
                else:
                    if isstr[k]: raise ValueError("numeric code on a string slot")
                    vals.append(c - bias)
                if len(vals) == nslot:
                    emit(vals); vals = []
    else:
        raise ValueError("compression %d not implemented" % compression)
    if len(rows) != ncases and ncases != -1:
        raise ValueError("read %d cases, header says %d" % (len(rows), ncases))
    return [v[0] for v in vars_], rows, {"ncases": ncases, "encoding": encoding}
