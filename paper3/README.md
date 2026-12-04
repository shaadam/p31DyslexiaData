# When a Phonological Deficit Becomes Dyslexia: Grain Size as Cost Minimization Across Orthographies: code

Supplement to the preprint by Adam Y. Shavit (Hunter College, City University of New York).
Repository: https://github.com/shaadam/p31DyslexiaData (this folder, paper3/).

File paths in the paper are relative to this folder: `model/cost.py` in the paper is
`paper3/model/cost.py` here.

## Running

    python3 run_all.py

This runs every script listed below from this folder and checks three things: each script
exits without error, every file it writes is byte for byte the file included here, and every
number the paper prints from the project's registry comes out of the code (`check_numbers.py`
against `numbers.tsv`, which lists each such number with its section). It needs no network.
It took 272 seconds (about four and a half minutes) on a 2026 laptop with Python 3.11.3, numpy 2.4.6, scipy 1.17.1 and sympy
1.14.0, and prints `ALL CHECKS PASS` at the end. Each script also runs on its own, for example
`python3 pipeline/run_duality.py`.

## What each script reproduces

The model is in `model/` (`cost.py` is the cost function and the response layer, `languages.py`
reads the measured tables into orthographies, `theory.py` holds the propositions' checks,
`partition.py` the per-word model of §2.3, `prevalence.py` and `population.py` the prevalence
fit of §6.2, `evidence.py` and `ziegler.py` the published findings the model is scored against).
`pipeline/canonical.py` computes every registry number from the files in `data/`.

The measured tables are `data/entropy_table.tsv` (twelve alphabetic orthographies, four grains
each, §3), `data/lexicon_size_control.tsv` (English on 20,000-word samples, §3),
`data/japanese_grains.tsv` (§3, §6.1), `data/bpe_frontier.tsv` and `data/morph_sensitivity.tsv`
(the denser grain sets of §5), and `data/rime_grain.tsv` (§8.1). The alphabetic tables are computed
from the aligned word lists in `data/align_<lang>.txt`. The aligner and the entropy measurement
of `data/entropy_table.tsv` are in the deposit of Shavit (2026), the companion paper.
`pipeline/run_morphs.py` and `pipeline/run_rime.py` here recompute the morpheme and rime rows.
`NOTICES.md` says where the Japanese rows come from.

The first table lists the scripts the paper names, with the sections that name them. The
second lists scripts that write files the registry or the first table's scripts read, or that
recompute published comparisons the paper discusses; the paper does not name them.

| Script | Named in | Computes |
|---|---|---|
| `pipeline/run_convexification_gap.py` | §5 | the size of each shadowed grain's gap (`data/convexification_gap.txt`) |
| `pipeline/run_evidence.py` | §6.5 (`data/evidence_scorecard.txt`) | the scorecard of the two model versions against published findings |
| `verification/p31_paper3_review_triage_2026-09-24.py` | §2.1, §2.2, §6.2, §6.4, Appendix A | checks of the response layer, the prevalence fit's identification, the slope split and the turnover severities |
| `verification/p31_x4-cycles-repairs_2026-10-09/p31_x4_response_rederive.py` | §2.2, Appendix A.1 | the response-layer identity on all 51 rungs, with its control |
| `verification/p31_prevalence_gauge_2026-09-25.py` | §6.2 | the conditions under which the prevalence fit recovers the thresholds |
| `verification/p31_p5_floor_truncation_2026-09-25.py` | §6.3 | the grain-switch simulation (+0.311 against −0.820, 11 of 20 settings positive) |
| `verification/p31_ordering_certificate_2026-09-25.py` | §7 | the exact certificate for the quotable orderings |
| `verification/p31_derive_wave12_2026-09-17.py` | Appendix A | the counterexample searches for the appendix statements |
| `verification/p31_p3_appendix_searches.py` | Appendix A.2, A.3 | the seeded searches and every count those sections quote |
| `verification/p31_29a_p1_leftovers_verify_2026-11-28.py` | Appendix A.5 | the two-orthography example and its control |
| `verification/p31_02l_return-verify_2026-12-02/` | Appendix A.1, A.5, A.7 | `cert.py`, `p2ray.py` and `p2ray_control.py` (the acquisition margins and the grid search for a move to a finer grain), and a Wolfram Language file with its output |
| `verification/p31_rime_english_subsample.py` | §8.1 | the English rime figure on 20,000-word samples (about 0.77 bits, against 0.93 for the phoneme grain) |
| `pipeline/run_rime.py`, `pipeline/run_rime_duality.py` | §8.1 (the rime grain) | the onset-rime grain (`data/rime_grain.tsv`) and §5's classification with it added |

| Script | Computes |
|---|---|
| `pipeline/run_matched_english.py` | the model's outputs on English's matched 20,000-word rows, which every comparison of English with another orthography uses (`data/matched_english_values.tsv`) |
| `pipeline/run_duality.py` | which grains are never selected, and whether each is dominated, shadowed or excluded by the price range (`data/duality_gap.txt`) |
| `pipeline/run_ordering_stability.py` | which orderings of critical severity hold across the parameter range (`data/ordering_stability.txt`) |
| `analysis/p4-lemma1_2026-12-04a/` | the count of percentile criteria that change their selected set (P4) |
| `pipeline/run_kanji_route.py` | the Japanese reading routes and the storage price each needs |
| `pipeline/run_kappa.py` | a sweep of the acquisition version's one parameter |
| `pipeline/run_lambda_floor.py`, `pipeline/run_value_function.py`, `pipeline/run_config_diff.py`, `pipeline/run_tau_invariance.py` | what moves with the storage price, the value function's shape, what differs between model configurations, and what moves with the threshold's origin |
| `pipeline/run_prevalence.py` | the prevalence fit |
| `pipeline/run_fluency.py`, `pipeline/run_ziegler.py` | the model against reading-speed data and against Ziegler et al. (2010) |
| `pipeline/run_botezatu.py`, `pipeline/run_makita.py`, `pipeline/run_germanic_test.py` | the model against Botezatu (2023), against Makita (1968), and the Germanic prediction |
| `pipeline/run_morphs.py`, `pipeline/run_syll_sensitivity.py` | the morpheme rows of the measured table and the syllabifier sensitivity |

`verification/p31_derive_wave12_2026-09-17.wls` and the `.wls` file in
`verification/p31_02l_return-verify_2026-12-02/` are Wolfram Language checks of the symbolic
steps. Their output is included beside them (`verification/logs/p31_derive_wave12_wolfram_2026-09-17.txt`
and `p31_02l_return_checks_wolfram.out`); `run_all.py` does not run them. Run one with
`wolframscript -file <file>`.

Every check script pairs its check with a negative control, a deliberately wrong variant that
must fail, and says in its output whether the control fired. The searches are evidence; the
derivations in the paper's Appendix A are the proofs.

## Optional checks that need third-party files

Five checks read data that this folder does not redistribute. `python3 fetch_sources.py`
downloads three of the files into `data/raw/` and checks each one's SHA-256; two have to be
downloaded by hand (see `NOTICES.md`). Then

    python3 run_all.py --with-downloads

also runs the five checks below (284 seconds in all, with the core run):

| Script | Reproduces | Needs |
|---|---|---|
| `pipeline/run_lexicon.py en` and `fr` | the item-level validation of §8.1 (English 0.0038 over 31,513 items, French 0.0001 over 15,429) | `lexops.rda`; `FLP.words.csv` and `fr_50k.txt` |
| `pipeline/run_length.py` | the word-length test of §8.1 | `lexops.rda` |
| `verification/p31_japanese_check.py` | the Japanese table rows, 219,703 spellings, 5,855 kanji, and the costs and severity of §6.1 | `JmdictFurigana.txt` (release 2.3.1+2026-07-25) |
| `pipeline/run_development.py` | the German developmental test of §6.4 (−0.054 and +0.009, 82 items) | `data_study1_long.sav`, and the Python package pyreadstat (1.3.8 used) |

The Dutch row of §8.1 (0.0017 over 7,111 items) is read from `data/item_level.tsv`. It was
computed from the Dutch Lexicon Project's item file, which came with no licence for passing it on,
so neither the file nor a rerun is included here.

## The advance specification of §5

`prespecification/` holds the two files that fixed the six-language test of §5 before any of its
rows was computed, exactly as they were committed on 28 July 2026 at 20:17 UTC (commit
123bf8eaead2fb047ec31d462350ad53d49b1fd4 in the author's project repository, which is private).
`run_germanic_test_as-committed-2026-07-28.py` states the pass, fail and split criteria in its
docstring, and `germanic_test_as-committed-2026-07-28.txt` is its output at that moment, before the
three new languages existed in the table. The files are byte for byte the committed versions
(git blob a71ded24a7ca57ad103fe2949b5970f58ca42fe6 and 57ce1538528ab1c40a47118ae7de8d39c6e1831e),
so they still carry the working draft's section numbers and were not edited like the other
scripts. The author shares the repository history that dates them on request. They are records,
not part of `run_all.py`.

## Not included

No figures and no figure scripts. No third-party dataset: the word-frequency lists, CMUdict,
the megastudy files, the furigana dictionary, UniDic and the German trial data are named in
`NOTICES.md`
with their sources and licences. The aligned word lists in `data/align_<lang>.txt` contain words
from those lists and carry their licences (`LICENSE-DATA.md`).

Comments and printed text in the scripts were edited to remove references to the project's
internal notes. No computation changed: the outputs included here were written by these copies.

## Licence

Code: MIT (`LICENSE`). Data: `LICENSE-DATA.md` and `NOTICES.md`.
