"""
The morpheme grain, segmented by Morfessor and mapped onto the alignments.

WHY. model/theory.py P6 established -- over a table that then had no morpheme
grain -- that English was the only language never to use its syllable rung, and
its own caption names the gap:
"nothing about morphemes, which are not in the table and are the obvious
candidate for English's missing middle rung. If a morpheme grain sits on the
hull, the ladder has three steps after all and one of them is morphological."
This module measures that rung. It is a measurement, not a theory change.

THE CIRCULARITY, STATED BEFORE IT IS WALKED INTO. Morfessor's objective is an
MDL two-part code: minimise lexicon cost plus corpus cost. That is the same
functional form as C = H_g + lambda*N_g, and its `alpha` weight is precisely the
lexicon/corpus exchange rate -- Morfessor's own lambda.

So "is the morpheme grain optimal at our lambda?" is a question whose answer is
co-determined by an alpha somebody chose. A coarse alpha yields few, long morphs
(small N, high H); a fine alpha yields many short ones (large N, low H). Sliding
alpha slides the morpheme point along a curve in exactly the plane the model
optimises over, so a determined person could place that point almost anywhere.

The defence is not to pick a good alpha. It is to SWEEP alpha and report whether
the CONCLUSION is stable, together with the width of the band over which it
holds. Rule 3, applied to a hyperparameter that is not even ours.

SECOND HAZARD, AND IT IS THE MEASUREMENT ONE. Morfessor segments ORTHOGRAPHY.
The model needs H(pronunciation | morph), so morph boundaries have to fall on
chunk boundaries in the committed alignments. They do not always. Boundaries
landing inside a chunk are snapped to the nearest chunk edge, and the SNAP RATE
is reported per language: it measures how far the morphology and the
grapheme-phoneme alignment disagree about where units end, which is a fact about
the orthography rather than a defect to bury. English <-ed> is the canonical
case: a morph boundary that the phonology does not respect.

This follows pipeline/syllabify.py exactly -- segment the chunk sequence, never
the raw string.
"""
import io
import os
from collections import Counter

DATA = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                    "data")

# Morfessor's corpus weight, and the direction was established empirically
# rather than assumed. HIGHER alpha = whole words; LOWER alpha = finer morphs.
# Probed on English, where the answers can be judged by eye:
#
#   alpha=0.5   un+happ+iness  walk+ing  dar+k+ness  re+build+ing  cat+s
#   alpha=1.0   un+happ+iness  walk+ing  dark+ness   rebuild+ing   cat+s
#   alpha=2.0   unhappiness    walking   darkness    rebuilding    cats
#
# So alpha >= 2 collapses to the WORD grain, which the table already has, and
# below ~0.3 segmentation degrades into syllable-sized fragments (Finnish at
# 0.1 gives a+a+l+lo+t). The live band is narrow and the grid stays inside it.
# That narrowness is itself worth knowing: the morpheme grain is not a robust
# feature of the lexicon, it is a setting.
ALPHA_GRID = (0.4, 0.6, 0.8, 1.0, 1.5)


def train_segmenter(freq, alpha=1.0, seed=31):
    """
    Morfessor Baseline on a {word: count} table. Returns segment(word) -> [morphs].

    Trained on the same frequency-ranked list the entropy pipeline uses, so the
    segmentation and the alignment describe the same lexicon.
    """
    import random

    import morfessor
    # SEED. Morfessor Baseline draws from Python's global `random` (it shuffles
    # the compounds every epoch of train_batch; it uses no numpy). Until
    # 2026-11-28 this function accepted `seed` and never applied it, so every
    # tracked sweep was one unrepeatable draw: two unseeded Spanish runs at
    # alpha 1.0 gave N = 4,636 and 4,571 (an earlier run). The global state is
    # saved and restored so seeding here does not reach any caller's draws.
    saved_state = random.getstate()
    random.seed(seed)
    model = morfessor.BaselineModel(corpusweight=alpha)
    # TYPES, not token counts. Morfessor on token frequencies converges back to
    # whole-word storage -- verified here at every alpha from 1e-4 to 5e3, and
    # even from a random 50% initial split, which returned to whole words.
    # Morphology is a property of the type lexicon, and Creutz & Lagus train on
    # types for the same reason.
    try:
        model.load_data(((1, tuple(w)) for w in freq))
        model.train_batch()
    finally:
        random.setstate(saved_state)

    cache = {}

    def segment(word):
        if word not in cache:
            try:
                # ATOM TUPLE, not the string. viterbi_segment on a str treats
                # the whole string as one atom and silently returns it
                # unsegmented -- which is what the first version of this file
                # did, producing morphs_per_word = 1.00 across every alpha and
                # looking like a null result rather than a bug.
                cache[word] = ["".join(p)
                               for p in model.viterbi_segment(tuple(word))[0]]
            except Exception:                                 # noqa: BLE001
                cache[word] = [word]
        return cache[word]

    return segment


def morph_chunk_groups(chunks, morphs):
    """
    Group the alignment's chunks into morphs, snapping boundaries to chunk edges.

    chunks: [(gchunk, pchunk), ...] for one word.
    morphs: ['un', 'happi', 'ness'] over the same spelling.

    Returns (groups, snapped) where groups is [[(g, p), ...], ...] and snapped is
    the number of morph boundaries that did NOT coincide with a chunk boundary.

    A boundary inside a chunk is resolved by closing the current group at the
    chunk that straddles it -- i.e. the chunk goes to the LEFT morph. That is a
    choice; the alternative (right) is symmetric and the snap rate reports how
    often it could matter.
    """
    # Character offset at which each chunk ends.
    edges, pos = [], 0
    for g, _p in chunks:
        pos += len(g)
        edges.append(pos)
    edge_set = set(edges)

    # Character offset at which each morph ends (drop the final, it is the word).
    mpos, targets = 0, []
    for m in morphs[:-1]:
        mpos += len(m)
        targets.append(mpos)

    snapped = sum(1 for t in targets if t not in edge_set)

    groups, cur, ti = [], [], 0
    for i, (g, p) in enumerate(chunks):
        cur.append((g, p))
        while ti < len(targets) and targets[ti] <= edges[i]:
            ti += 1
            if ti <= len(targets) and cur:
                groups.append(cur)
                cur = []
                break
    if cur:
        groups.append(cur)
    return groups, snapped


def morph_pairs(groups, null="<Nul>"):
    """
    (grapheme_morph, phoneme_morph) pairs, the shape entropy.py consumes.

    Silent letters stay on the grapheme side, as in syllabify.syllable_pairs and
    for the same reason: the reader is given the spelling and has to produce the
    sound, so dropping silent letters would understate the ambiguity.
    """
    out = []
    for grp in groups:
        g = "".join(gc for gc, _ in grp)
        ps = []
        for _gc, pc in grp:
            if pc and pc != null:
                ps.extend(pc.split())
        out.append((g, " ".join(ps) or null))
    return out


def segment_language(lang, alpha=1.0, top=20000):
    """
    (pairs, stats) for one language at one alpha, from the committed alignment.

    Returns the morph-level (grapheme, phoneme) pairs plus the counts a report
    needs: words, morphs per word, and the snap rate.
    """
    from pipeline.corpora import fetch_wordlist
    from pipeline.syllabify import read_alignment_file

    path = os.path.join(DATA, f"align_{lang}.txt")
    if not os.path.exists(path):
        return None, None

    if lang == "en":
        # English alignments come from CMUdict, not the frequency list, so the
        # segmenter is trained on the words actually present rather than on a
        # subtitle ranking that only partly overlaps them.
        words = ["".join(g for g, _ in ch)
                 for ch in read_alignment_file(path)]
        freq = {w.lower(): 1 for w in words}
    else:
        freq = dict(fetch_wordlist(lang, top=top))

    segment = train_segmenter(freq, alpha=alpha)

    pairs, n_words, n_morphs, snapped_total, boundary_total = [], 0, 0, 0, 0
    per_word = Counter()
    for chunks in read_alignment_file(path):
        word = "".join(g for g, _p in chunks)
        morphs = segment(word.lower())
        if not morphs:
            morphs = [word]
        groups, snapped = morph_chunk_groups(chunks, morphs)
        if not groups:
            continue
        n_words += 1
        n_morphs += len(groups)
        per_word[len(groups)] += 1
        snapped_total += snapped
        boundary_total += max(0, len(morphs) - 1)
        pairs.extend(morph_pairs(groups))

    stats = {
        "words": n_words,
        "morphs": n_morphs,
        "morphs_per_word": n_morphs / max(1, n_words),
        "snap_rate": snapped_total / max(1, boundary_total),
        "boundaries": boundary_total,
        "hist": per_word,
    }
    return pairs, stats
