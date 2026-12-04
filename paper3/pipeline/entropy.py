"""
Orthographic depth as conditional entropy.

H(P|G) = - sum_g P(g) sum_p P(p|g) log2 P(p|g)

That scalar is the "how unpredictable is the sound given the spelling unit" term
the P31 cost function calls H_g. The per-chunk breakdown matters as much as the
total: it is what shows the bits in English live in the vowels.
"""
import math
from collections import Counter, defaultdict


def entropy_from_chunks(chunk_pairs):
    """
    chunk_pairs: iterable of (grapheme_chunk, phoneme_chunk).
    Returns dict with H (bits), N (inventory), per-chunk local entropies and
    their weights, and the mapping table.
    """
    g_to_p = defaultdict(Counter)
    g_counts = Counter()
    total = 0
    for g, p in chunk_pairs:
        g_counts[g] += 1
        g_to_p[g][p] += 1
        total += 1
    if total == 0:
        raise ValueError("no chunk pairs")

    H = 0.0
    local = {}
    weight = {}
    for g, n in g_counts.items():
        pg = n / total
        h = 0.0
        for _p, c in g_to_p[g].items():
            q = c / n
            h -= q * math.log2(q)
        local[g] = h
        weight[g] = pg
        H += pg * h

    return {
        "H": H,
        "N": len(g_counts),
        "local": local,
        "weight": weight,
        "counts": g_counts,
        "mapping": {g: dict(c) for g, c in g_to_p.items()},
        "total": total,
    }


def entropy_from_alignments(alignments):
    """alignments: iterable of (word, [(gchunk, pchunk), ...])."""
    def pairs():
        for _word, chunks in alignments:
            for g, p in chunks:
                yield g, p
    return entropy_from_chunks(pairs())


def parse_m2m(lines):
    """Read m2m-aligner format: 'K|N|IGH|T \\t <Nul>|N|AY|T'."""
    for line in lines:
        if not line.strip():
            continue
        try:
            g_seq, p_seq = line.rstrip("\n").split("\t")
        except ValueError:
            continue
        gs = g_seq.split("|")
        ps = p_seq.split("|")
        if len(gs) != len(ps):
            continue
        for g, p in zip(gs, ps):
            yield g.replace(" ", "").upper(), p.strip()


def top_entropy_chunks(res, k=15, min_weight=1e-4):
    """
    The danger zones: chunks that are both ambiguous and common. Ranked by
    contribution to H (weight * local entropy), not raw entropy -- a chunk seen
    twice with two readings has 1.0 bits but costs a reader nothing.
    """
    rows = []
    for g, h in res["local"].items():
        w = res["weight"][g]
        if w < min_weight:
            continue
        rows.append((g, h, w, w * h))
    rows.sort(key=lambda r: r[3], reverse=True)
    return rows[:k]


def format_report(res, k=15):
    lines = [
        f"H(P|G) = {res['H']:.4f} bits",
        f"N      = {res['N']} unique grapheme chunks",
        f"chunks = {res['total']}",
        "",
        f"Top {k} contributors to H (weight x local entropy):",
        f"  {'chunk':<8} {'H(P|g)':>8} {'weight':>9} {'contrib':>9}   readings",
    ]
    for g, h, w, contrib in top_entropy_chunks(res, k=k):
        rd = sorted(res["mapping"][g].items(), key=lambda x: -x[1])[:4]
        n = sum(res["mapping"][g].values())
        rdtxt = "  ".join(f"/{p}/ {100*c/n:.0f}%" for p, c in rd)
        lines.append(f"  {g:<8} {h:>8.3f} {w:>9.5f} {contrib:>9.5f}   {rdtxt}")
    return "\n".join(lines)
