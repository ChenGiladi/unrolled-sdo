# Corrective controlled-timing protocol (v1)

Status: frozen before the corrective timing run on 2026-07-12.

## Reason and scope

The frozen v3 protocol required one untimed warm-up, five measured inference
calls, and one CPU thread.  The completed v3 run recorded `warmup: none` and did
not enforce or record a one-thread limit.  Its analyzer also tested whether the
letters `one` occurred in the warm-up string, so the value `none` was
incorrectly accepted.  Consequently, v3 acceptance gate 6 (protocol and
artifact integrity) fails, and the original short-trace timing cannot establish
gate 4.

This post-confirmation audit may independently establish only gate 4.  It does
not alter frozen signals, predictions, thresholds, accuracy endpoints, the
failed nominal-F1 gate, or the failed v3 integrity gate, and it cannot
retroactively make the frozen confirmation protocol-conformant.

## Frozen inputs and code

- Test run: `confirmation_seed_9680000000`; its complete artifact manifest is
  verified before timing.
- Original v3 protocol SHA-256:
  `f86fef4334150efcacca8d2aa0f1a3dafc409d647adfaa83d01f6d03ed6a3f6a`.
- Original v3 analysis SHA-256:
  `0a00670cf6df5469ceb4bd6b1bba1e3a7508571cd6e5db9171a5c6273ef92df5`.
- Original run-metadata SHA-256:
  `93233346995d0f682af70cfc306e24370bf75e441052b289081e2749fcb486be`.
- Corrective runner SHA-256:
  `b12bafd3eea9f6e7d6bd95e9511d7aa66a21cf74a98f91015a1d27f284cefaf6`.
- Exported model and every implementation file named by the corrective runner
  are hashed at start and end.  Any change aborts the audit.

## Frozen timing design

1. Select source indices 0, 4, ..., 508: 128 traces from each of the four
   frozen 512-trace test regimes (512 traces total).
2. Give each method one untimed warm-up on every selected trace, followed by
   five measured calls.  Alternate method order by trace and repeat parity.
3. Enforce one native numerical thread with `threadpoolctl`, record the detected
   pools before/during/after, and abort unless every detected pool reports one
   thread during timing.
4. Use the original method-specific core timers: classical SDO times
   `fit_hybrid` after adapter setup; Unrolled-SDO times `infer_numpy`, including
   its internal conversion/preparation.  File I/O, metric calculation, and
   event matching are excluded.  This asymmetry is retained and is favorable
   to classical SDO; it must not be described as an identical boundary.
5. Verify every warm-up and measured output against the frozen prediction for
   that trace (exact float32 code/kernel; native rate within 2e-7 relative
   tolerance).  Any disagreement aborts the audit.
6. For each trace and method, take the median of five calls.  Aggregate time is
   the sum of trace medians.  The speed ratio is classical aggregate time
   divided by Unrolled aggregate time.

Gate 4 passes only if the corrective ratio is at least 20.0.  Regardless of the
outcome, the corrected overall v3 verdict must continue to mark integrity gate
6 as failed and explain the original analyzer defect.
