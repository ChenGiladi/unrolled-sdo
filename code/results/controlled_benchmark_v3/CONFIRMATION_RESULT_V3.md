# Controlled benchmark revision 3 - corrected confirmation result

Status: **COMPLETE - OVERALL FAIL (4 of 6 gates passed)**  
Frozen accuracy protocol: `CONTROLLED_BENCHMARK_PROTOCOL_V3.md`  
Corrective timing protocol: `CORRECTIVE_TIMING_PROTOCOL.md`  
Corrected audit: `CORRECTED_VERDICT_AUDIT.json` and `.md`  
Confirmation seed: 9680000000  
Analysis bootstrap: 10,000 trace-stratified paired resamples, seed 9683000000

## Primary result

On the frozen four-regime synthetic test, classical SDO had macro-F1 0.5622
and Unrolled-SDO had macro-F1 0.7598. The paired difference was 0.1976 with a
95% bootstrap interval of [0.1824, 0.2127]. The predeclared macro-superiority
gate passed.

The overall confirmation nevertheless failed two gates. Nominal Unrolled-SDO
F1 was 0.87685 versus the unchanged 0.88000 requirement, a shortfall of
0.00315. In addition, the original v3 run recorded no warm-up and did not
enforce or record the required one-thread timing control. Its analyzer used a
substring test that incorrectly accepted `none` as containing `one`, so the
original integrity PASS and original 137.98-fold timing evidence are invalid.
The frozen accuracy, bootstrap, threshold, rate, and deployment results are
unchanged.

## Event recovery

| Method | Regime | Precision | Recall | F1 |
|---|---|---:|---:|---:|
| Classical SDO | Nominal | 0.5993 | 0.7131 | 0.6513 |
| Classical SDO | Elevated noise | 0.5172 | 0.0299 | 0.0566 |
| Classical SDO | Shape mismatch | 0.8921 | 0.8248 | 0.8571 |
| Classical SDO | Severe pile-up | 0.6289 | 0.7495 | 0.6839 |
| Unrolled-SDO | Nominal | 0.8558 | 0.8990 | 0.8768 |
| Unrolled-SDO | Elevated noise | 0.7986 | 0.8862 | 0.8401 |
| Unrolled-SDO | Shape mismatch | 0.8834 | 0.8798 | 0.8816 |
| Unrolled-SDO | Severe pile-up | 0.5406 | 0.3719 | 0.4407 |

Unrolled-SDO exceeded classical SDO in nominal, elevated-noise, and
shape-mismatch F1. Classical SDO remained decisively better under severe
pile-up (0.6839 versus 0.4407; recall 0.7495 versus 0.3719). Revision 3
improved Unrolled severe-pile-up F1/recall from 0.1631/0.0907 in v2 to
0.4407/0.3719, but this does not make Unrolled-SDO the better pile-up method.

## Thresholds and corrected gates

- Classical SDO threshold: 0.7911210271. No near-optimal validation candidate
  reached precision 0.80, so the predeclared fallback was used.
- Unrolled-SDO threshold: 0.3976330149. Validation F1 was 0.90086 versus a
  maximum of 0.91415, and the precision floor was satisfied.
- Both thresholds used nominal validation only and were frozen before test
  generation. The threshold-selection reconstruction remains valid.

| Gate | Corrected result |
|---|---:|
| 1. Macro-F1 advantage and paired interval | PASS |
| 2. Per-regime F1 and pile-up recall | **FAIL - nominal F1 only** |
| 3. Calibrated rate error at most 5% in every regime | PASS |
| 4. Controlled inference speed at least 20-fold | PASS - corrective audit |
| 5. Long-trace deployment throughput | PASS |
| 6. Integrity and frozen-evidence protocol | **FAIL - warm-up/thread breach** |

## Rate and energy endpoints

Unrolled calibrated rate errors were 0.96% nominal, 2.99% elevated noise,
2.52% shape mismatch, and 0.63% severe pile-up. Raw occurrence-state errors
were 37.95%, 128.74%, 25.95%, and 625.59%, respectively. The calibrated
waveform-integral head and raw occurrence state are not interchangeable.

Conditional matched-event energy MAPE favored Unrolled-SDO in the first three
regimes and classical SDO in severe pile-up. Coverage differs sharply, however:
in elevated noise the classical value uses only 15 of 501 truth events, whereas
the Unrolled value uses 444 of 501. These conditional errors are descriptive
and are not a like-for-like method-level energy-accuracy claim.

## Corrective runtime and deployment

The separately frozen corrective audit selected 128 traces per regime from the
frozen test set (512 total), gave each method/trace pair one untimed warm-up and
five measured calls, enforced one native numerical thread, alternated order,
and verified all 6,144 warm-up/measured outputs against frozen predictions.
Classical and Unrolled method-core throughputs were 911.25 and 124,283.53
samples/s, respectively: a **136.3885-fold** ratio, above the 20-fold gate.

The timers preserve the original method-specific boundaries: classical SDO
times `fit_hybrid` after adapter setup, while Unrolled-SDO times `infer_numpy`
including its internal conversion/preparation. This asymmetry is favorable to
classical SDO and must not be described as an identical or common boundary.
The corrective result establishes gate 4 but cannot retroactively repair gate
6 for the original frozen run.

The independent eight-by-500,000-sample deployment benchmark achieved
1,177,885 samples/s aggregate throughput. The slowest per-trace median was
1,087,173 samples/s. Of 40 individual repeats, 38 were at least 1 MSample/s;
two were approximately 0.960 and 0.989 MSample/s. The separate untimed peak
Python-traced allocation was 72,533,644 bytes (69.17 MiB), not total process
memory.

## Claim boundary

Supported: on this frozen controlled synthetic benchmark, Unrolled-SDO had
higher four-regime macro event F1 and 136.39-fold higher corrective
method-core throughput than the preserved classical hybrid SDO. On the
separate long-trace corpus, its aggregate and slowest per-trace-median
throughputs exceeded 1 MSample/s.

Not supported: general superiority, superiority under severe pile-up,
natural measured-event accuracy, measured-source activity calibration, or an
all-gates-passed claim.

## Authoritative evidence

- Corrected audit JSON SHA-256:
  `faa573206f5a6ae13e624e605855506d54ede17c689bf231fca9701e3fdae0fc`
- Corrective timing JSON SHA-256:
  `59a38e3cfd2fa0213e8e6e7aaf76b251b710a6ec6fbec63f6cbafa4094c5cad1`
- Corrective timing protocol SHA-256:
  `1f75f5753e8eb667df7a0fb0ffb6e8960f089ae38cdd273bd53f2742d7b82c7d`
- Original analysis JSON SHA-256 (retained, but its timing/integrity verdict is
  superseded):
  `0a00670cf6df5469ceb4bd6b1bba1e3a7508571cd6e5db9171a5c6273ef92df5`
- Frozen run manifest SHA-256:
  `705f1f7dbfc2526f1ec3f200c34fd5c3b8fce4f194603037fb04710f23087078`
- Deployment report SHA-256:
  `cb5da8ecdc51d7b5939c3691926015329e6981d7c7a4b233ea58a7db812579e3`
