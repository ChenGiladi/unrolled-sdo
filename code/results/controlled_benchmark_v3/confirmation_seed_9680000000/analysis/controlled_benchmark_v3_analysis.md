# Controlled benchmark analysis — CONTROLLED_BENCHMARK_PROTOCOL_V3

**Verdict: FAIL**

## Acceptance gates

| Gate | Status |
|---|---:|
| gate 1 macro f1 | **PASS** |
| gate 2 regime f1 and pile recall | **FAIL** |
| gate 3 calibrated rate head | **PASS** |
| gate 4 controlled inference speed | **PASS** |
| gate 5 deployment throughput | **PASS** |
| gate 6 integrity and frozen evidence | **PASS** |

## Event recovery and rate endpoints

| Method | Regime | Precision | Recall | F1 | Count error | Rate-head/native error | Raw-occurrence error | Energy MAPE | Raw NMSE |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| classical_sdo | nominal | 0.599 | 0.713 | 0.651 | 18.99% | 132.76% | n/a | 39.85% | 1.081 |
| classical_sdo | elevated noise | 0.517 | 0.030 | 0.057 | 94.21% | 89.97% | n/a | 44.25% | 0.9849 |
| classical_sdo | shape mismatch | 0.892 | 0.825 | 0.857 | 7.54% | 76.24% | n/a | 42.12% | 0.859 |
| classical_sdo | severe pile-up | 0.629 | 0.749 | 0.684 | 19.18% | 129.85% | n/a | 77.71% | 0.4897 |
| full_sdo_unroll | nominal | 0.856 | 0.899 | 0.877 | 5.05% | 0.96% | 37.95% | 15.00% | 0.3351 |
| full_sdo_unroll | elevated noise | 0.799 | 0.886 | 0.840 | 10.98% | 2.99% | 128.74% | 17.92% | 0.45 |
| full_sdo_unroll | shape mismatch | 0.883 | 0.880 | 0.882 | 0.41% | 2.52% | 25.95% | 11.70% | 0.3664 |
| full_sdo_unroll | severe pile-up | 0.541 | 0.372 | 0.441 | 31.20% | 0.63% | 625.59% | 181.03% | 0.9647 |

## Primary comparison

- Classical macro-F1: 0.5622
- Unrolled macro-F1: 0.7598
- Difference: 0.1976
- Paired-bootstrap 95% CI: [0.1824, 0.2127] (10,000 resamples; seed 9683000000)
- Controlled inference speed ratio: 137.98x
- Inference plus event-extraction ratio: 135.57x
- Classical peak memory: not recorded
- Unrolled peak memory: not recorded

## Integrity

- Manifest: 41 files verified.
- Frozen hashes: PASS.
- Protocol conformance: PASS.

Energy, reconstruction, memory, and non-SDO baseline comparisons are descriptive endpoints, not acceptance gates.
