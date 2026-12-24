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
It takes under 15 minutes on a 2026 laptop. Six timed runs, all while other jobs were running, took between 321 seconds (46 scripts) and 709 seconds (43 scripts); the last one, with all 49 scripts, took 421 seconds, with Python 3.11.3, numpy 2.4.6, scipy 1.17.1 and sympy
1.14.0, and prints `ALL CHECKS PASS` at the end. Each script also runs on its own, for example
`python3 pipeline/run_duality.py`.

cold-run: 7 min (421 s for all 49 scripts in a fresh copy under `env -i`, Python 3.11.3, other jobs running, 2026-12-24)
cold-run-reason: `pipeline/run_rime.py` recomputes the onset-rime grain for every language and takes about half of the time

## What each script reproduces

The model is in `model/` (`cost.py` is the cost function and the response layer, `languages.py`
reads the measured tables into orthographies, `theory.py` holds the propositions' checks,
`partition.py` the partition version of Appendix C, `prevalence.py` and `population.py` the prevalence
fit of §6.2, `evidence.py` and `ziegler.py` the published findings the model is scored against).
`pipeline/canonical.py` computes every registry number from the files in `data/`.

The measured tables are `data/entropy_table.tsv` (twelve alphabetic orthographies, four grains
each, §3), `data/lexicon_size_control.tsv` (English on 20,000-word samples, §3),
`data/japanese_grains.tsv` (§3, §6.1), `data/bpe_frontier.tsv` and `data/morph_sensitivity.tsv`
(the byte-pair set of §5 and the morpheme sensitivity rows), and `data/rime_grain.tsv` (§8.1). The alphabetic tables are computed
from the aligned word lists in `data/align_<lang>.txt`. The aligner and the entropy measurement
of `data/entropy_table.tsv` are in the deposit of Shavit (2026), the companion paper.
`pipeline/run_morphs.py` and `pipeline/run_rime.py` here recompute the morpheme and rime rows.
`NOTICES.md` says where the Japanese rows come from.

The first table lists the scripts the paper names, with the sections whose numbers they
produce; the paper's Appendix D names them section by section. The
second lists scripts that write files the registry or the first table's scripts read, or that
recompute published comparisons the paper discusses; the paper does not name them.

| Script | Sections it supports | Computes |
|---|---|---|
| `pipeline/run_convexification_gap.py` | §5 | the size of each shadowed grain's gap (`data/convexification_gap.txt`) |
| `pipeline/run_matched_english.py` | §4, §6.1, Appendix A | the model's outputs on English's matched 20,000-word rows, which every comparison of English with another orthography uses (`data/matched_english_values.tsv`) |
| `pipeline/run_kanji_route.py` | §6.1 | the Japanese reading routes, the severity at which Japanese moves to the kanji-word grain, and the storage price each route needs |
| `verification/p31_paper3_supporting_numbers_2026-12-22.py` | §6.5, §8.1 | Table 3's 14% fall, the acquisition version's counts in Table 4, the storage cost of 1.7e-4, and the critical severities on the two sets of grains |
| `verification/p31_paper3_worked_examples_2026-12-22.py` | §2.1, §5, §6.3, Appendix B | the severities and accuracies of the worked examples, every value of Table B5, the mixture that shadows Danish's syllable grain, and the statuses in Figure 2 |
| `verification/p31_rank_facts_2026-12-22.py` | §4, Appendix A.8 | the three facts about ranks, by exhaustive enumeration, with two controls |
| `verification/p31_paper3_premise_checks_2026-12-22.py` | §3, §6.4, §6.5 | what the assumed units per word do to Japanese, the predictor finding among readers who can read, the acquisition rate below which the term fails, and the 12% bound, each with a control |
| `verification/p31_paper3_protection_predictions_2026-12-24.py` | §8.3 | what the plain and acquisition versions, and the pinned variant, predict for the two proposed tests of protection: accuracy and reading time past the severity at which the plain version's reader changes to the kanji word, and the cost a deficit adds in sets of 50 to 1,000 symbols |
| `verification/p31_paper3_protection_sample_size_2026-12-24.py` | §8.3 | the correlation of 0.126 left in the lowest quarter of the phonological scores, and the power at 490 readers |
| `pipeline/run_evidence.py` | §6.5 (`data/evidence_scorecard.txt`) | the scorecard of the two model versions against published findings |
| `verification/p31_paper3_review_triage_2026-09-24.py` | §2.1, §2.2, §6.2, §6.4, Appendix A | checks of the response layer, the prevalence fit's identification, the slope split and the turnover severities |
| `verification/p31_coupling_rederive_2026-10-09/p31_response_rederive.py` | §2.2, Appendix A.1 | the response-layer identity on all 51 rungs, with its control |
| `verification/p31_prevalence_gauge_2026-09-25.py` | §6.2, Appendix A.9 | the conditions under which the prevalence fit recovers the thresholds |
| `verification/p31_p5_floor_truncation_2026-09-25.py` | §6.3 | the grain-switch simulation (+0.311 against −0.820, 11 of 20 settings positive) |
| `verification/p31_ordering_certificate_2026-09-25.py` | §7 | the exact certificate for the quotable orderings |
| `verification/p31_derive_wave12_2026-09-17.py` | §6.1, §6.5, Appendix A | the counterexample searches for the appendix statements, the 4,000-orthography search of §6.5, and §6.1's 3.81 |
| `verification/p31_p3_appendix_searches.py` | Appendix A.2, A.3 | the seeded searches and every count those sections quote |
| `verification/p31_mixture_example_2026-11-28.py` | Appendix A.5 | the two-orthography example and its control |
| `verification/p31_appendix_checks_2026-12-02/` | Appendix A.1, A.5, A.7 | `cert.py`, `p2ray.py` and `p2ray_control.py` (the acquisition margins and the grid search for a move to a finer grain), and a Wolfram Language file with its output |
| `verification/p31_rime_english_subsample.py` | §8.1 | the English rime figure on 20,000-word samples (about 0.77 bits, against 0.93 for the phoneme grain) |
| `pipeline/run_rime.py`, `pipeline/run_rime_duality.py` | §8.1 (the rime grain) | the onset-rime grain (`data/rime_grain.tsv`) and §5's classification with it added |
| `verification/p31_paper3_appendix_tables_2026-12-04.py` | Appendix B | every value printed in Appendix B's tables (`data/p31_paper3_appendix_tables.tsv`). `verification/p31_paper3_appendix_tables_recheck_2026-12-04.py` recomputes them with no shared code; it reads the paper's source text, so run it with that file's path as its argument (`run_all.py` does not run it) |
| `verification/p31_paper3_step_test_2026-12-18.py`, `verification/p31_paper3_slope_vs_ziegler_2026-12-18.py` | §6.3 | the accuracy channel's direction on raw, square-root, log and rank severity, and its slope on Ziegler et al.'s depth index (the second reads the first's printed output) |
| `verification/p31_paper3_floor_slopes_2026-12-18.py` | §6.3 | the readers who fail to read and the accuracy-channel slope with and without them, at the adopted and the low population location; the French values of the floor paragraph (4,000 readers: failures, grains used, the correlation with and without the failing readers); seven further seeds |
| `verification/p31_paper3_c3_controls_2026-12-19/` | §5, §6.3, §6.4, Appendix A.3 | controls that can fail: `alpha_count_control.py` (the Morfessor `alpha` counts by a second route, `verification/p31_morfessor_sweep_admissible_2026-10-15/p31_indep_alpha_losesets.py`), `hungarian_threshold.py` (the storage cost below which Hungarian's syllable rung is selected), `slope_sign_control.py` (the sign step behind the slope table) and `acquisition_monotone.py` (accuracy never rises with severity at a fixed grain). `hess_interval_control.py` is an optional check, below |

| Script | Computes |
|---|---|
| `pipeline/run_duality.py` | which grains are never selected, and whether each is dominated, shadowed or excluded by the price range (`data/duality_gap.txt`) |
| `pipeline/run_ordering_stability.py` | which orderings of critical severity hold across the parameter range (`data/ordering_stability.txt`) |
| `analysis/p4-lemma1_2026-12-04a/` | the count of percentile criteria that change their selected set (P4) |
| `pipeline/run_kappa.py` | a sweep of the acquisition version's one parameter |
| `pipeline/run_lambda_floor.py`, `pipeline/run_value_function.py`, `pipeline/run_config_diff.py`, `pipeline/run_tau_invariance.py` | what moves with the storage price, the value function's shape, what differs between model configurations, and what moves with the threshold's origin |
| `pipeline/run_prevalence.py` | the prevalence fit |
| `pipeline/run_fluency.py`, `pipeline/run_ziegler.py` | the model against reading-speed data and against Ziegler et al. (2010) |
| `pipeline/run_botezatu.py`, `pipeline/run_makita.py`, `pipeline/run_germanic_test.py` | the model against Botezatu (2023), against Makita (1968), and the Germanic prediction |
| `pipeline/run_morphs.py`, `pipeline/run_syll_sensitivity.py` | the morpheme rows of the measured table and the syllabifier sensitivity |

`verification/p31_derive_wave12_2026-09-17.wls` and the `.wls` file in
`verification/p31_appendix_checks_2026-12-02/` are Wolfram Language checks of the symbolic
steps. Their output is included beside them (`verification/logs/p31_derive_wave12_wolfram_2026-09-17.txt`
and `p31_appendix_checks_wolfram.out`); `run_all.py` does not run them. Run one with
`wolframscript -file <file>`.

Every check script pairs its check with a negative control, a deliberately wrong variant that
must fail, and says in its output whether the control fired. The searches are evidence; the
derivations in the paper's Appendix A are the proofs.

## Optional checks that need third-party files

Ten checks read data that this folder does not redistribute. `python3 fetch_sources.py`
downloads six of the files into `data/raw/` and checks each one's SHA-256; two have to be
downloaded by hand (see `NOTICES.md`). Then

    python3 run_all.py --with-downloads

also runs the ten checks below:

| Script | Reproduces | Needs |
|---|---|---|
| `pipeline/run_lexicon.py en` and `fr` | the item-level validation of §8.1 (English 0.0038 over 31,513 items, French 0.0001 over 15,429) | `lexops.rda`; `FLP.words.csv` and `fr_50k.txt` |
| `pipeline/run_length.py` | the word-length test of §8.1 | `lexops.rda` |
| `verification/p31_japanese_check.py` | the Japanese table rows, 219,703 spellings, 5,855 kanji, and the costs and severity of §6.1 | `JmdictFurigana.txt` (release 2.3.1+2026-07-25) |
| `pipeline/run_development.py` | the German developmental test of §6.4 (−0.054 and +0.009, 75 items) | `data_study1_long.sav`, and the Python package pyreadstat (1.3.8 used) |
| `verification/p31_paper3_raw_latency_2026-12-18/` | the raw-latency test of §6.4 (203 to 64 ms per letter; ratio 0.45) | `data_study1_long.sav`, read by the included standard-library reader, so pyreadstat is not needed |
| `verification/p31_paper3_c3_controls_2026-12-19/hess_interval_control.py` | the shuffled and planted controls on §6.4's intervals | `data_study1_long.sav`, and the Python package pandas |
| `verification/p31_paper3_premise_checks_2026-12-22.py kana` and `latency` | the written characters, kana units and kanji per spelling (§3); the raw length slope on correct responses alone (§6.4) | `JmdictFurigana.txt`; `data_study1_long.sav`, and the Python package pandas |
| `verification/p31_verify_rows_1_23_1_24_2026-09-08.py` | the share of stored words that are not among the most frequent (Appendix C: words assembled at the phoneme grain, 12% to 20% over the three languages and severities 0.05 to 0.35), with a control. The script counts a word's links, one fewer than its units, and a word with no link is never stored | `de_50k.txt`, `es_50k.txt`, `fi_50k.txt` |

The Dutch row of §8.1 (0.0017 over 7,111 items) is read from `data/item_level.tsv`. It was
computed from the Dutch Lexicon Project's item file, which came with no licence for passing it on,
so neither the file nor a rerun is included here.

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
