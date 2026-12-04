"""
Byte-pair encoding, as a way of setting N_g directly instead of inheriting it.

WHY NOT JUST USE MORFESSOR. See pipeline/run_bpe.py's docstring. In one line:
Morfessor's alpha is an exchange rate between inventory and corpus cost, which
is the same quantity this model calls lambda, so the sub-word point's POSITION
in the (N, H) plane is chosen by another tool's version of our free parameter.
BPE has no such parameter. You ask for a vocabulary of size V and you get one.

WITH ONE CAVEAT THAT COST THE FRAMING ITS FIRST SENTENCE. "V is N_g, in the
model's own units" is not true. Units must be snapped to grapheme-phoneme chunk
edges before H can be computed -- the same step morphs.py takes -- and snapping
MERGES adjacent units, producing strings the vocabulary does not contain.
English at V = 4,000 realises N = 8,072. So V controls N monotonically and does
not equal it. What survives is the part that mattered: the knob is an inventory
size rather than an exchange rate, so the sub-word grain is traced as a curve
rather than placed at a point by another tool's lambda. The realised N is
reported everywhere; V is carried only as the setting that produced it.

WHAT THIS IS AND IS NOT. BPE units are frequent character sequences. They are
not morphemes and are not called morphemes anywhere in this module or its
outputs -- the grain is named `bpe`. What they are is a segmentation of the
SAME lexicon at a CONTROLLED inventory size, which is what the question "does
the sub-word result depend on the segmenter" actually needs.

TRAINED ON TYPES, and this is not a detail. pipeline/morphs.py records that
Morfessor on token frequencies converges back to whole-word storage at every
alpha tried. BPE has the opposite failure -- on token counts it spends its
merges on the handful of very frequent function words -- but the fix is the
same and the reason is the same: sub-word structure is a property of the type
lexicon. Both segmenters therefore see identical input, which is what makes the
comparison in run_bpe.py a comparison of segmenters rather than of corpora.

THE MERGE RULE, stated because it is a choice. Standard BPE: start from
characters, repeatedly merge the most frequent adjacent pair, stop at V symbols.
Word boundaries are not crossed. No end-of-word marker is used, so a unit may
appear word-initially and word-finally without distinction -- the alternative
(marking finals) inflates N by roughly a factor of two for no gain in what is
being tested here.
"""
import os
from collections import Counter, defaultdict

DATA = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                    "data")


def learn(words, vocab_size, min_pair=2):
    """
    BPE merges over a list of word TYPES. Returns the ordered merge list.

    words: iterable of strings (types, not tokens -- see the module docstring).
    vocab_size: target number of symbols, counting the initial character set.
    """
    seqs = [tuple(w) for w in words if w]
    alphabet = {c for s in seqs for c in s}
    merges = []
    n_symbols = len(alphabet)
    if vocab_size <= n_symbols:
        return merges

    # pair -> count, maintained incrementally rather than recounted each round;
    # a full recount per merge is O(V * corpus) and takes minutes at V = 32k.
    pairs = Counter()
    where = defaultdict(set)
    for i, s in enumerate(seqs):
        for a, b in zip(s, s[1:]):
            pairs[(a, b)] += 1
            where[(a, b)].add(i)

    while n_symbols < vocab_size:
        if not pairs:
            break
        best, cnt = pairs.most_common(1)[0]
        if cnt < min_pair:
            break
        merges.append(best)
        new = best[0] + best[1]
        n_symbols += 1

        for i in list(where.get(best, ())):
            s = seqs[i]
            # remove this word's contribution, rewrite it, add it back
            for a, b in zip(s, s[1:]):
                pairs[(a, b)] -= 1
                if pairs[(a, b)] <= 0:
                    del pairs[(a, b)]
                    where.pop((a, b), None)
                else:
                    where[(a, b)].discard(i)
            out, j = [], 0
            while j < len(s):
                if j + 1 < len(s) and (s[j], s[j + 1]) == best:
                    out.append(new)
                    j += 2
                else:
                    out.append(s[j])
                    j += 1
            s = tuple(out)
            seqs[i] = s
            for a, b in zip(s, s[1:]):
                pairs[(a, b)] += 1
                where[(a, b)].add(i)
        pairs.pop(best, None)
        where.pop(best, None)

    return merges


def segmenter(merges):
    """merges -> segment(word) -> [units], with a cache."""
    ranks = {p: i for i, p in enumerate(merges)}
    cache = {}

    def segment(word):
        if word in cache:
            return cache[word]
        s = list(word)
        while len(s) > 1:
            best, bi = None, None
            for i, (a, b) in enumerate(zip(s, s[1:])):
                r = ranks.get((a, b))
                if r is not None and (best is None or r < best):
                    best, bi = r, i
            if bi is None:
                break
            s[bi:bi + 2] = [s[bi] + s[bi + 1]]
        cache[word] = s
        return s

    return segment


def training_types(lang, top=20000):
    """The type list both segmenters see. Shared so neither gets a head start."""
    from pipeline.corpora import fetch_wordlist
    from pipeline.syllabify import read_alignment_file

    path = os.path.join(DATA, f"align_{lang}.txt")
    if not os.path.exists(path):
        return None, None
    aligned = list(read_alignment_file(path))
    if lang == "en":
        # As in morphs.py: English alignments come from CMUdict, so train on
        # the words actually present rather than a subtitle ranking that only
        # partly overlaps them.
        types = sorted({"".join(g for g, _ in ch).lower() for ch in aligned})
    else:
        types = [w for w, _c in fetch_wordlist(lang, top=top)]
    return aligned, types


def segment_language(lang, vocab_size, top=20000, merges=None, aligned=None,
                     types=None):
    """
    (pairs, stats) for one language at one vocabulary size.

    Mirrors pipeline/morphs.segment_language exactly, including the chunk-edge
    snapping and the snap-rate accounting, so the two segmenters are compared
    through identical downstream machinery and any difference is theirs.

    `merges` may be a merge list learned at a LARGER vocabulary: BPE merges are
    nested, so the first k of them are exactly the vocabulary of size
    |alphabet| + k. Learning once per language and slicing is the same
    computation as learning per size, and about seven times less of it.

    N IS NOT V, AND THE MODULE DOCSTRING'S FIRST DRAFT SAID IT WAS. Units are
    snapped to grapheme-phoneme chunk edges before entropy is computed, and
    snapping MERGES adjacent units, creating strings the BPE vocabulary does
    not contain. English at V = 4,000 realises N = 8,072. So V controls N
    monotonically and does not equal it; the realised N is what goes in the
    table and the asked-for V is carried alongside as `vocab_asked`.
    """
    from pipeline.morphs import morph_chunk_groups, morph_pairs

    if aligned is None or types is None:
        aligned, types = training_types(lang, top=top)
        if aligned is None:
            return None, None

    if merges is None:
        merges = learn(types, vocab_size)
    else:
        alphabet = {c for w in types for c in w}
        merges = merges[:max(0, vocab_size - len(alphabet))]
    segment = segmenter(merges)

    pairs, n_words, n_units, snapped_total, boundary_total = [], 0, 0, 0, 0
    units_seen = set()
    for chunks in aligned:
        word = "".join(g for g, _p in chunks)
        units = segment(word.lower()) or [word]
        groups, snapped = morph_chunk_groups(chunks, units)
        if not groups:
            continue
        n_words += 1
        n_units += len(groups)
        snapped_total += snapped
        boundary_total += max(0, len(units) - 1)
        for grp in groups:
            units_seen.add("".join(g for g, _ in grp))
        pairs.extend(morph_pairs(groups))

    stats = {
        "words": n_words,
        "units_per_word": n_units / max(1, n_words),
        "snap_rate": snapped_total / max(1, boundary_total),
        "boundaries": boundary_total,
        "distinct_units": len(units_seen),
        "vocab_asked": vocab_size,
    }
    return pairs, stats
