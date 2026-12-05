# Cross-national dyslexia prevalence reflects the diagnostic definition: code

Supplement to the preprint by Adam Y. Shavit (Hunter College, City University of New York).
Repository: https://github.com/shaadam/p31DyslexiaData (this folder, paper1/).

## What is here

- `p31_p1_math_checks.py` runs the exhaustive small-case checks of Appendix A (Lemmas 1 to 4 and
  Corollary 1) and recomputes the numbers derived in section 2: the finite-sample bound (0.30
  percentage points), the separate-norm mean and variance, the synthetic uniform case (a quarter
  instead of a half), departure 3 (15.9% against 21.1%), departure 4 (5%, 9.75%, 10%), the
  twenty-child example (78 pairs, 22/13), and Figure 1's right panel. Figure 1's five populations are
  beta distributions with parameters (2, 5), (3, 4), (5, 3), (7, 2.5) and (9, 2). The script gives
  their exact rates under population A's and population E's fifth-percentile cutoffs, then the one
  simulated sample of 3,000 children per population that the figure shows (seed 31). Every check is paired with a negative control
  that feeds a wrong target through the same code and must fail; the run exits non-zero if any check
  fails or any control does not fire. Exhaustive enumeration is numerical evidence beside the proofs
  in Appendix A, not a substitute for them.
- `p31_p1_math_checks_output.txt` is the output the script printed for the paper.
- `p31_p1_math_wolfram.wl` checks the beta-binomial variance and the tie-break identity of Lemma 4
  symbolically, with controls; `p31_p1_math_wolfram_output.txt` is its output.

- `p31_p1_section3_checks.py` recomputes the numbers derived in section 3 from the rates and counts
  Lindgren, De Renzi and Richman (1985) print: the z tests on all children and on the children
  evaluated, the three 95% intervals, the scatter a 70-child norm adds (simulated, seed 1985), the
  bivariate normal ratios, and the test of the two correlations. Each check has a negative control.
  `p31_p1_section3_checks_output.txt` is its output.

The rates in the table of section 3 are transcribed from Lindgren, De Renzi and Richman (1985,
Table 1, p. 1411), and no script recomputes them.

## Running

    python3 p31_p1_math_checks.py
    python3 p31_p1_section3_checks.py

Needs Python 3 with the mpmath and numpy packages; it ran in about 40 seconds on a 2026 laptop. The Wolfram file runs
with `wolframscript -file p31_p1_math_wolfram.wl`.

## Licence

MIT (LICENSE).
