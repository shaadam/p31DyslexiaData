"""
Syllabification of the aligned lexicons, so the syllable rung stops being a
hand-entered estimate.

Everything here runs off the committed data/align_<lang>.txt files, which means
no espeak-ng, no CMUdict and no network: the same alignments that produced the
phoneme-grain numbers produce the syllable-grain ones, which is what makes the
two rungs comparable at all.

WHAT A SYLLABLE IS HERE
    A word's alignment is a sequence of chunks (gchunk, pchunk). Because the
    aligner's chunk constraint allows at most one phoneme per chunk (bar the
    whitelisted X -> /K S/), a chunk contains at most one vowel, so
        number of syllables == number of chunks whose phoneme is a vowel.
    Syllable boundaries are then placed *between chunks*, and a syllable is the
    concatenation of its chunks' graphemes paired with the concatenation of its
    chunks' phonemes. That gives H(pronunciation | grapheme syllable) and an
    inventory N of distinct grapheme syllables -- the same two quantities the
    phoneme grain reports, computed the same way by pipeline/entropy.py.

MODELLING COMMITMENTS (not facts the data forced -- cf. the aligner's chunk
constraint, and the same warning applies):

  1. Maximal onset, constrained by the sonority sequencing principle. Of the
     consonant chunks between two nuclei, the longest suffix that forms a legal
     onset starts the next syllable; the rest close the previous one. This is
     the standard heuristic, and it is a heuristic: it puts NAP-KIN and NA-TION
     right, and it will get genuinely contested cases (English ambisyllabic
     /VCV/, Finnish compound seams) wrong in ways no boundary convention avoids.

  2. Legality = strictly rising sonority, with the /s/-type exception that lets
     /st/ /sp/ /sk/ (and German /ʃt/ /ʃp/) through, and a ban on
     obstruent+obstruent onsets otherwise. That ban is what stops X -> /K S/
     from opening a syllable in BOXER, since /ks/ rises in sonority but is not
     a possible onset.

  3. A chunk is never split. A boundary that would fall inside X -> /K S/ is
     resolved by giving the whole chunk to the coda -- BOX-ER, not BO-XER.

  4. Onsets are capped at three phonemes, and may not begin with a silent chunk
     (letters that spell nothing belong with the coda that precedes them).

A word with no vowel chunk at all (initialisms that survived the lexicon filter)
is returned as a single syllable rather than dropped, and counted in the report.
"""
import os
import unicodedata
from collections import Counter

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(os.path.dirname(HERE), "data")

NULL = "<Nul>"

# --------------------------------------------------------------- phonology
#
# Two phoneme notations reach this module: ARPABET for English (CMUdict) and
# espeak-ng IPA for everything else. They need separate vowel tests -- ARPABET
# <Y> is the glide, IPA <y> is a close front rounded vowel, and getting that
# backwards would silently move every Finnish syllable boundary.

ARPABET_VOWELS = frozenset("""
    AA AE AH AO AW AY EH ER EY IH IY OW OY UH UW
""".split())

# U+03B5 (Greek epsilon) is how eSpeak-ng writes the Danish vowel of <med>
# ("mˈεð"); it is not U+025B (IPA open-mid front), which is also listed. Until
# 2026-10-22 only U+025B was here, so every Danish syllable whose nucleus was
# U+03B5 merged into a neighbour and 257 Danish words had no vowel at all
# (checks/p31_paper2_syllabifier-symbol-verdicts_2026-10-22.md).
IPA_VOWEL_CHARS = frozenset("aeiouyɑɐɒɔəɘɛɜɞɤɨɪʉʊʌʏøœɶæɵ\u03b5")

# sonority ranks; higher is more sonorous. Onsets must rise toward the nucleus.
STOP, AFFRICATE, FRICATIVE, NASAL, LIQUID, GLIDE, VOWEL = 1, 2, 3, 4, 5, 6, 7

ARPABET_SONORITY = {
    **{p: STOP for p in ("B", "D", "G", "K", "P", "T")},
    **{p: AFFRICATE for p in ("CH", "JH")},
    **{p: FRICATIVE for p in ("F", "V", "TH", "DH", "S", "Z", "SH", "ZH", "HH")},
    **{p: NASAL for p in ("M", "N", "NG")},
    **{p: LIQUID for p in ("L", "R")},
    **{p: GLIDE for p in ("W", "Y")},
}

IPA_STOPS = frozenset("pbtdkɡgcɟqʔ")
IPA_FRICATIVES = frozenset("fvθðszʃʒçxɣhβɸʝʁʂɕɬ")   # ʂ ɕ ɬ added 2026-10-22; no reported value moved
IPA_NASALS = frozenset("mnŋɲɳ")
IPA_LIQUIDS = frozenset("lrɾɭʎɹɽ")
# ʋ, the labiodental approximant eSpeak-ng writes for Danish <v>/<hv> and Dutch <w>,
# ranks with the glides (the approximant step of the scale). Before 2026-10-22 it
# fell through to STOP, which banned the onsets /tʋ/ /kʋ/ (Dutch twee, Danish kvinde).
IPA_GLIDES = frozenset("jwɥʋ")

# multi-character IPA tokens espeak emits as one phoneme
IPA_AFFRICATES = frozenset({"ts", "dz", "tʃ", "dʒ", "pf", "tɕ", "dʑ"})

# fricatives that may precede an obstruent in an onset: English /s/-clusters
# and their German /ʃ/ counterpart. This is the classic SSP exception, and it
# is listed rather than derived.
S_LIKE = frozenset("sʃzʒS")


def is_vowel(phoneme, arpabet=False):
    """True if this phoneme can be a syllable nucleus."""
    if not phoneme or phoneme == NULL:
        return False
    if arpabet:
        return phoneme in ARPABET_VOWELS
    # espeak diphthongs are single tokens ("ai", "aɪ", "ɔø"); any vowel
    # character in the token makes it a nucleus.
    return any(ch in IPA_VOWEL_CHARS for ch in phoneme)


def sonority(phoneme, arpabet=False):
    """Sonority rank of one phoneme; VOWEL for nuclei, STOP for the unknown."""
    if is_vowel(phoneme, arpabet):
        return VOWEL
    if arpabet:
        return ARPABET_SONORITY.get(phoneme, STOP)
    if phoneme in IPA_AFFRICATES:
        return AFFRICATE
    base = unicodedata.normalize("NFD", phoneme)[0] if phoneme else ""
    if base in IPA_GLIDES:
        return GLIDE
    if base in IPA_LIQUIDS:
        return LIQUID
    if base in IPA_NASALS:
        return NASAL
    if base in IPA_FRICATIVES:
        return FRICATIVE
    if base in IPA_STOPS:
        return STOP
    return STOP          # unknown token: treated as the least sonorous


MAX_ONSET_PHONEMES = 3


def legal_onset(phonemes, arpabet=False):
    """
    Can this consonant sequence begin a syllable?

    Strictly rising sonority, with an /s/-type first member allowed to violate
    it, and obstruent+obstruent otherwise banned. See commitment 2 in the module
    docstring -- this is a heuristic standing in for real phonotactics, and it
    is deliberately the same heuristic in every language so the cross-linguistic
    comparison is not made by five different conventions.
    """
    if len(phonemes) <= 1:
        return True
    if len(phonemes) > MAX_ONSET_PHONEMES:
        return False
    son = [sonority(p, arpabet) for p in phonemes]
    rest = son
    if phonemes[0] in S_LIKE or (arpabet and phonemes[0] in ("S", "Z", "SH")):
        rest = son[1:]
        if len(rest) <= 1:
            return True
    if any(rest[i] >= rest[i + 1] for i in range(len(rest) - 1)):
        return False
    if len(rest) >= 2 and rest[0] <= FRICATIVE and rest[1] <= FRICATIVE:
        return False                       # /ks/: rises, but cannot open one
    return True


# --------------------------------------------------------------- boundaries

def chunk_phonemes(pchunk):
    """Phonemes in a chunk; empty for a silent one."""
    if not pchunk or pchunk == NULL:
        return []
    return pchunk.split()


def syllabify_chunks(chunks, arpabet=False):
    """
    chunks: [(gchunk, pchunk), ...] for one word.
    Returns [[(gchunk, pchunk), ...], ...] -- one list of chunks per syllable.
    """
    nuclei = [i for i, (_g, p) in enumerate(chunks)
              if any(is_vowel(x, arpabet) for x in chunk_phonemes(p))]
    if not nuclei:
        return [list(chunks)]

    # split point before each nucleus after the first
    cuts = []
    for k in range(1, len(nuclei)):
        prev_nuc, this_nuc = nuclei[k - 1], nuclei[k]
        run = list(range(prev_nuc + 1, this_nuc))     # consonant chunks between
        cut = this_nuc                                # default: bare onset
        # maximal onset: longest suffix of `run` that can legally open
        for start in run:
            if not chunk_phonemes(chunks[start][1]):
                continue                              # never open on a silent chunk
            phons = [x for i in range(start, this_nuc)
                     for x in chunk_phonemes(chunks[i][1])]
            if legal_onset(phons, arpabet):
                cut = start
                break
        cuts.append(cut)

    out, prev = [], 0
    for c in cuts:
        out.append(list(chunks[prev:c]))
        prev = c
    out.append(list(chunks[prev:]))
    return [s for s in out if s]


def syllable_pairs(syllables):
    """
    Turn syllable chunk-lists into the (grapheme, phoneme) pairs entropy.py eats.

    The grapheme side keeps silent letters -- KNIGHT's syllable is <KNIGHT>,
    not <NIGHT> -- because the reader is given the spelling, silent letters and
    all, and has to map that to a sound. Dropping them would understate exactly
    the ambiguity the model is about.
    """
    pairs = []
    for syl in syllables:
        g = "".join(gc for gc, _ in syl)
        p = " ".join(x for _gc, pc in syl for x in chunk_phonemes(pc))
        pairs.append((g, p or NULL))
    return pairs


# --------------------------------------------------------------- driver bits

def read_alignment_file(path):
    """Yield [(gchunk, pchunk), ...] per word from an m2m-format file."""
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.rstrip("\n")
            if not line.strip():
                continue
            try:
                g_seq, p_seq = line.split("\t")
            except ValueError:
                continue
            gs = g_seq.split("|")
            ps = p_seq.split("|")
            if len(gs) != len(ps):
                continue
            yield [(g.replace(" ", "").upper(), p.strip())
                   for g, p in zip(gs, ps)]


def syllabify_language(lang, path=None):
    """
    Syllabify one language's committed alignments.

    Returns (pairs, stats) where pairs is [(grapheme_syllable, phoneme_syllable)]
    over the whole lexicon and stats carries the counts a report needs.
    """
    path = path or os.path.join(DATA, f"align_{lang}.txt")
    arpabet = (lang == "en")
    pairs, n_words, n_syll, no_nucleus = [], 0, 0, 0
    len_sum = 0
    syll_per_word = Counter()
    for chunks in read_alignment_file(path):
        n_words += 1
        if not any(is_vowel(x, arpabet)
                   for _g, p in chunks for x in chunk_phonemes(p)):
            no_nucleus += 1
        sylls = syllabify_chunks(chunks, arpabet)
        sp = syllable_pairs(sylls)
        pairs.extend(sp)
        n_syll += len(sp)
        syll_per_word[len(sp)] += 1
        len_sum += sum(len(g) for g, _ in sp)
    stats = {
        "words": n_words,
        "syllables": n_syll,
        "mean_syll_per_word": n_syll / max(1, n_words),
        "mean_word_len": len_sum / max(1, n_words),
        "no_nucleus": no_nucleus,
        "hist": syll_per_word,
    }
    return pairs, stats
