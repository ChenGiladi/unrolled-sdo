# Historical source-hash audit - 2026-07-11

Older pre-confirmation evaluation metadata recorded these source hashes:

- `sdo_unroll/data.py`: `df9536f3fcb4e0e2639c52dd1f2bf32b428c9bef4f8ac315acde3fd89b8eebcc`
- `sdo_unroll/model.py`: `06f96ed4870b265f590b541daf6972013240d14ef1e953bcf388fc150e46e329`

A read-only search hashed 216 candidate Python files outside the protected
`08_manuscript` tree and inspected 12,578 entries in 34 ZIP archives, including
the 940,150,789-byte pre-supervisor snapshot. Neither target hash was found. The
missing historical files therefore remain a training/evaluation provenance gap;
no exact historical retraining trajectory is claimed.

This gap does not describe the fresh confirmation. The runs under
`results/evaluation_confirmation_9170000000/` record the current shipped source
hashes, and all six recorded hashes match. The packaged-checkpoint tests verify
PT-to-JSON export and PyTorch/NumPy inference equivalence for all three models.
The confirmation-input test regenerates all eight primary input archives exactly
from base seed 9170000000. The fail-closed verifier independently regenerates all
deterministic saved event fields for 20,480 synthetic traces across the four
registered runs; see
`results/PACKAGED_ARTIFACT_VERIFICATION_SYNTHETIC_20260711.json`.

These checks establish current inference and evaluation regeneration from the
exported parameters. They do not recover the unavailable pre-refactor sources or
prove byte identity of the original optimization process.
