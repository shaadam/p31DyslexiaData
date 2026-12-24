"""
The MDL vocabulary partition.

A reader does not pick one grain for the whole language. Each word is either
stored whole (V_word) or assembled from smaller units (V_assemble), and the
reader minimises

    total = sum_w [ lambda           if w in V_word
                    P(w) * C_asm(w)  if w in V_assemble ]

The asymmetry is the point: storage is paid ONCE per word (it is memory), while
assembly is paid on EVERY encounter (it is effort). So the comparison for a
single word is

    memorise w  <=>  lambda < P(w) * C_asm(w, sigma)

and the frequency weighting falls out rather than being stipulated. High-frequency
words migrate to V_word on their own, which is the sight-word vocabulary every
reading curriculum already teaches.

What the deficit does: sigma inflates C_asm, so the memorise-me threshold sweeps
down the frequency rank and |V_word| grows. In a deep orthography C_asm starts
high, so a modest sigma pushes an implausible number of words across -- the
reader is driven toward memorising a vocabulary that will not fit. That is the
model's account of why English reading failure is systemic rather than merely
slow, and it is a prediction with a number attached: compare |V_word|(sigma)
against a plausible memory budget.
"""
from .cost import H0_DEFAULT, link_error


def assembly_cost(n_links, H, sigma, h0=H0_DEFAULT):
    """
    Expected effort to assemble one word of n_links links.

    Two terms, matching cost.py's two layers: the ambiguity you must resolve at
    each link, and the noise-driven extra work. Both scale with the number of
    links, which is why long words are where a deficit shows first.
    """
    return n_links * (H + sigma * (H + h0))


def memorise(freq_prob, n_links, H, sigma, lam_store, h0=H0_DEFAULT):
    """True if this word is cheaper stored whole than assembled."""
    return lam_store < freq_prob * assembly_cost(n_links, H, sigma, h0)


def partition(vocab, H, sigma, lam_store, h0=H0_DEFAULT):
    """
    vocab: [(word, freq_prob, n_links), ...] -- freq_prob should sum to ~1.
    Returns (V_word, V_assemble) as lists of words.
    """
    stored, assembled = [], []
    for w, p, n in vocab:
        (stored if memorise(p, n, H, sigma, lam_store, h0)
         else assembled).append(w)
    return stored, assembled


def partition_curve(vocab, H, sigmas, lam_store, h0=H0_DEFAULT):
    """|V_word| as a function of sigma -- the headline of this module."""
    return [len(partition(vocab, H, s, lam_store, h0)[0]) for s in sigmas]


def total_cost(vocab, H, sigma, lam_store, h0=H0_DEFAULT):
    """The objective itself, for checking the partition actually minimises it."""
    tot = 0.0
    for _w, p, n in vocab:
        c_asm = p * assembly_cost(n, H, sigma, h0)
        tot += min(lam_store, c_asm)
    return tot


def build_vocab(freq_table, alignments_len, top=None):
    """
    Turn a frequency table and per-word link counts into the vocab triples.

    freq_table: {word: raw_count}
    alignments_len: {word: n_chunks}
    Words missing from either are dropped rather than guessed.
    A word of n chunks has n - 1 links, so a one-chunk word has none, costs
    nothing to assemble and is never stored.
    """
    words = [w for w in freq_table if w in alignments_len]
    words.sort(key=lambda w: -freq_table[w])
    if top:
        words = words[:top]
    total = sum(freq_table[w] for w in words)
    return [(w, freq_table[w] / total, alignments_len[w] - 1)
            for w in words]


# -----------------------------------------------------------------------------
# h0 DEFAULT, CORRECTED 2026-09-17 (third-pass review finding P3-C, verified).
#
# This module defaulted h0=0.15 while the rest of the model uses
# cost.H0_DEFAULT = 0.05. Because the per-word storage switchpoint is
#
#     sigma_w(h0) = [ lambda/(P(w)*n_w) - H ] / (H + h0),
#
# a different h0 moves every nontrivial crossover, so the partition was not
# parameter-linked to the headline model by default. The divergence is now
# removed rather than documented.
#
# BLAST RADIUS, checked before changing it, because a default is a silent
# input: no pipeline driver calls this module at all; both verification scripts
# that use it (verification/p31_verify_rows_1_23_1_24_2026-09-08.py,
# verification/p31_verify_cycle1_five_2026-09-08.py) pass h0=H0_DEFAULT
# explicitly, so every recorded result already used 0.05; and the one bare-
# default caller, tests/test_pipeline.py::test_partition_monotone, tests
# monotonicity, which holds for any h0 with H + h0 > 0 and so cannot see the
# value. No reported number in any of the three papers changes.
# -----------------------------------------------------------------------------
