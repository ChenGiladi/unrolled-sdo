Unrolled-SDO release notes (plain-text twin of README.md)
==========================================================

Revision 2026-08-20: corrected-comparator release.

WHAT CHANGED
- Headline results now come from the revision-4 benchmark, in which the
  classical SDO comparator scales its sparsity constant with its own noise
  estimate: s = clip(30*(12/sigma_hat)^2, 1, 30). The earlier revision-3
  fixed-sparsity headline (macro F1 0.7598 vs 0.5622) is superseded and
  retained under code/results/controlled_benchmark_v3/ for provenance.
- Added the revision-4 confirmation corpus (seed 9780000000) under
  code/results/controlled_benchmark_v4/confirmation_seed_9780000000/.
- Added experiments/ with the audited scripts EXP-14, EXP-16, EXP-17,
  EXP-19, EXP-20 and their reference outputs (*.reference.json). Paths
  resolve from the repository root; scripts run from a fresh clone.
- Added scripts/controlled_benchmark_v4.py and refreshed figure scripts.

KEY NUMBERS (revision 4, per-regime event F1, classical vs unrolled)
  nominal        0.6888 vs 0.8714  (+0.1826)
  elevated noise 0.6361 vs 0.7754  (+0.1393)
  shape mismatch 0.8526 vs 0.8484  (-0.0043)
  severe pile-up 0.6907 vs 0.4456  (-0.2451)
  macro          0.7171 vs 0.7352  (+0.0181)
Dictionary-mismatch sweep (EXP-20): fixed-dictionary untrained ISTA falls
0.9492 -> 0.1603 detection AP; oracle-dictionary variant retains 0.8903;
the unrolled estimator falls 0.9478 -> 0.1514 because its response
refinement saturates (recovered kappa ~3.10 across true 2.60-6.20).
Median forward latency: unrolled(7) 1.32 ms; ISTA 0.52 ms (3 it.),
1.58 ms (15 it.).

CLASSICAL REFERENCE SOLVER
The original reference SDO source is not redistributed. Co-authors place it
at code/reference_sdo/sdo.py (see README_PLACEMENT.txt there); EXP-17 and
all shipped results work without it.

REPRODUCTION
See README.md section "Reproducing the reported numbers" for the exact
commands (benchmark ~11 min; EXP-20 ~8 min; EXP-19 ~30 min; 34 unit tests).

PAPERS
- Journal manuscript in preparation for Radiation Measurements.
- EUSIPCO 2027 submission: "Unrolled Sparse Double Optimization for
  Time-Domain Gamma Spectroscopy: Regime-Level Gains and the Price of the
  Dictionary" (Sepulcre, Giladi, Trigano).
