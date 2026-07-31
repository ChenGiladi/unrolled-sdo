# Corrected v3 confirmation verdict

**Overall: FAIL - 4/6 gates passed.**

This derived audit supersedes only the erroneous gate-4 timing evidence and gate-6 verdict in the original analyzer output. It does not modify the frozen run, its inputs, predictions, thresholds, or accuracy statistics.

## Defect found

The original analyzer used a substring test for the required warm-up; because `none` contains the letters `one`, it incorrectly marked the nonconforming run as protocol-conformant. The run also lacked enforced or recorded one-thread control.

- the frozen run recorded no warm-up although one was required
- one-thread execution was neither enforced nor recorded for the frozen run
- the analyzer's substring test treated `none` as satisfying the required `one` warm-up

## Gate disposition

| Gate | Key | Corrected status | Evidence |
|---:|---|---|---|
| 1 | `gate_1_macro_f1` | **PASS** | difference 0.197579; bootstrap lower 0.182415 |
| 2 | `gate_2_regime_f1_and_pile_recall` | **FAIL** | nominal F1 requirement failed; other regime checks passed |
| 3 | `gate_3_calibrated_rate_head` | **PASS** | all four calibrated-rate errors were at most 5% |
| 4 | `gate_4_controlled_inference_speed` | **PASS** | corrective one-thread ratio 136.388509x |
| 5 | `gate_5_deployment_throughput` | **PASS** | aggregate 1.177885 MSamples/s; slowest trace median 1.087173 MSamples/s |
| 6 | `gate_6_integrity_and_frozen_evidence` | **FAIL** | original run violated warm-up/thread contract; analyzer accepted `none` as `one` |

The corrective timing can establish gate 4, but it cannot retroactively repair the frozen confirmation's integrity gate. The defensible paper-level statement is therefore four of six gates passed, with the nominal-F1 and protocol-integrity gates failed.

## Timing boundary

classical fit_hybrid core after adapter setup versus Unrolled infer_numpy core; this preserves the original method-specific core boundary and is favorable to classical SDO

## Source hashes

- `original_analysis`: `0a00670cf6df5469ceb4bd6b1bba1e3a7508571cd6e5db9171a5c6273ef92df5` - `L:\work\SCE\Research\RD\SCE_Unrolling_for_spectroscopy\03_manuscript\code\results\controlled_benchmark_v3\confirmation_seed_9680000000\analysis\controlled_benchmark_v3_analysis.json`
- `original_run_metadata`: `93233346995d0f682af70cfc306e24370bf75e441052b289081e2749fcb486be` - `L:\work\SCE\Research\RD\SCE_Unrolling_for_spectroscopy\03_manuscript\code\results\controlled_benchmark_v3\confirmation_seed_9680000000\run_metadata.json`
- `corrective_timing`: `59a38e3cfd2fa0213e8e6e7aaf76b251b710a6ec6fbec63f6cbafa4094c5cad1` - `L:\work\SCE\Research\RD\SCE_Unrolling_for_spectroscopy\03_manuscript\code\results\controlled_benchmark_v3\corrective_timing\corrective_timing_v1.json`
- `corrective_protocol`: `1f75f5753e8eb667df7a0fb0ffb6e8960f089ae38cdd273bd53f2742d7b82c7d` - `L:\work\SCE\Research\RD\SCE_Unrolling_for_spectroscopy\03_manuscript\code\results\controlled_benchmark_v3\CORRECTIVE_TIMING_PROTOCOL.md`
- `original_analyzer`: `55a8e017a32e5fdd3437fdf9284c57b36f2988f248495f9c755bbbbb0ad9ec4f` - `L:\work\SCE\Research\RD\SCE_Unrolling_for_spectroscopy\03_manuscript\code\scripts\analyze_controlled_benchmark_v2.py`
- `audit_builder`: `10b1db0c88815c3217601bcc338464c481b9e924f3e6afa0961ded5be6d82262` - `L:\work\SCE\Research\RD\SCE_Unrolling_for_spectroscopy\03_manuscript\code\scripts\build_corrected_v3_audit.py`
