# Controlled benchmark v2 data contract

Status: FROZEN

This directory defines the data side of the controlled comparison between
Unrolled-SDO, iterative SDO, ISTA, and the matched filter. It contains inputs
and simulator truth only. It contains no algorithm predictions, scores,
runtimes, tables, conclusions, or pass/fail outcomes.

## Frozen record

The protocol was frozen on 2026-07-12 at 05:39:08 UTC by the Codex
controlled-benchmark supervisor under author instruction.

| Frozen item | SHA-256 |
|---|---|
| Model | 3adac93a0bfc72d2b771beb205cb51c815d671f2c76e68d9c24c78b51b4f8ddd |
| Iterative-SDO source | 29de9f43bf37eab26bf677a8a1aa8fb5c1d465b4afc0848ec54500e9a13017c1 |
| Unrolled inference source | 115d107bb6c286ba5fceb0cd67c66023b36c4a247c1944cb6c1746db288e2e61 |
| Preprocessing source | 67aabf26166e2ed79d50afece28dc1b167293e1580a60ac34166b7db179416c5 |
| Scoring source | d6215e49262bf6ff8ad19dfd470b15c098ff875427db688ddb5cb4f38da5524a |
| Environment lock | bae2dcd4209c6300055c0e8d1758c1abcacc4a50aa1cf02a411a240bf70b1302 |
| Frozen benchmark config | abf34580563c90f291feecdfba6ea2b200f260e6cf58adf11c82c5cd6b0bd8c3 |
| Input generator | 504789b915d0b1ce867b03c03bd52d7d56fb3e1de2da91d1e059285010570249 |
| Frozen input manifest | 6e436bb6a98291456fdd6da25995ddb505d47d097ebbc4f8a11dd299d9b8bcc6 |

## Frozen corpora

The accuracy corpus uses 256-sample traces and a 96-sample kernel/right guard,
matching the frozen trained architecture. It contains four regimes: nominal,
elevated noise, shape mismatch, and pile-up.

- Validation seed: 9380010000.
- Validation count: 256 traces per regime, 1,024 total.
- Test seed: 9380020000.
- Test count: 512 traces per regime, 2,048 total.

The deployment corpus uses seed 9382000000 and seed stride 1000003. It contains
eight independently seeded nominal traces of 500,000 samples each: 0.5 s per
trace at 1 MHz. Its Poisson mean is 42.5 events per trace (85 events/s), with a
96-sample kernel, signal scale 200, noise sigma 0.06, nominal kappa/beta
3.2/0.12 and their documented spreads, right guard 96, minimum spacing 96, and
at most 80 events.

The deployment corpus is only for Unrolled-SDO streaming throughput, latency,
memory, and length-scaling checks. Classical-SDO accuracy and runtime
comparisons use the shared short-trace validation/test corpus. The deployment
timing must not be divided by a classical-SDO time or presented as a
head-to-head speedup.

## Frozen inputs and regeneration

The committed inputs are under frozen_inputs/:

- four validation NPZ files;
- four test NPZ files;
- one deployment NPZ file;
- INPUT_MANIFEST.json, which records file and array hashes.

To regenerate them, choose a new empty directory:

    python generate_inputs.py --output path/to/empty/regeneration

Do not overwrite frozen_inputs/. A fresh independent regeneration on
2026-07-12 matched all nine NPZ hashes and the complete input-manifest hash
byte-for-byte.

The package-level verifier checks both the root manifest and every frozen input:

    python ../scripts/data_package.py verify

## Fairness invariants

- All algorithms receive the same short-corpus float32 signal arrays without
  method-specific denoising, cropping, normalization, or calibration.
- Each method selects its operating threshold using validation traces only.
- Test traces cannot alter a threshold, checkpoint, iteration count, stopping
  rule, kernel, calibration, or post-processing parameter.
- Event matching is one-to-one with the same tolerance and assignment rule.
- Runtime covers the same preprocessing, inference, and post-processing
  boundary. One-time imports and checkpoint loading are reported separately.
- Accuracy, energy, rate, throughput, latency, and memory metrics use identical
  trace-level units and aggregation.
- Stress regimes and their names were fixed before test generation.

## Post-freeze disclosure

The inputs were sequestered until the hashes and protocol above were frozen.
They are now included for reproducibility. Predictions, estimated events,
method thresholds, timings, scores, summaries, and outcomes remain prohibited
from this data tree and belong only outside the data package.

No measured detector waveform is used or copied by this generator.
