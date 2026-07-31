# Canonical checkpoint provenance

The three canonical checkpoints were trained on 2026-07-10 with the nominal
synthetic regime, four layers, 5,000 training traces, 1,000 validation traces,
15 epochs, batch size 64, learning rate 0.003, and seeds 20260710--20260712.
Their original command metadata predates the explicit `training_regimes` field;
the saved metadata and histories retain the effective nominal configuration. No
separate full-retraining audit log is shipped, so this record does not claim
source-level reproduction of the original optimization trajectory.

Validation losses were 0.605351, 0.660007, and 0.648907
(best_validation_loss in each run_metadata.json). The primary checkpoint
was chosen by the lowest seed-specific validation objective before testing. The
validation corpora differ across seeds.

## Checkpoint hashes (SHA-256)

- seed 20260710: PT `A821ACFE91C0314B1D38DD28AEE11FC4F766E31FD94BBF0AFCE29D9E5C961993`;
  JSON `E2E78BA288EC72B6521FE0A362A10910996A5C203CADFA939EA3310940CC574B`.
- seed 20260711: PT `F650D9320308E933E48B7AF3A075C782800973F9D1AC89F8C27CDA0FA2C9771A`;
  JSON `CCB1AC568EC308B85ABBDDBF0F03AEDEA6E1D0B6EBB7B28FB180D5C8F17ECC8F`.
- seed 20260712: PT `4832E2342B7DA4C810957411B7E741A2D28238A2E2970F262D5A5CF4D40BBB28`;
  JSON `A6F9BF225340933F26E8780B48930325DD08DA519C3DF544ED5B6FB1D3462368`.

## Current reproduction-source hashes (SHA-256)

- `scripts/train.py`: `75B451B619F91854B78CA4728AA379C3CCDD9D4B3E4B5EEC1C74167A9C181C62`
- `sdo_unroll/model.py`: `B7739E121DAC059268F7A3D329F209DBF316F554D80B28FE90228B502CD0117C`
- `sdo_unroll/data.py`: `67AABF26166E2ED79D50AFECE28DC1B167293E1580A60AC34166B7DB179416C5`
- `sdo_unroll/physics.py`: `04EBDD94679E4822EEA0C6857EF4D21AC4B347BC0307194B9EE94B3D9E2A148B`

The current `physics.py` module centralizes the NumPy Gamma-kernel calculation so
exported inference does not require PyTorch. Because the exact pre-refactor files
are unavailable, source-level identity across that split cannot be established.

## Source-hash caveat and current verification

The exact pre-refactor source files used for the 2026-07-10 optimization runs
were not preserved, so an exact retraining trajectory is not claimed. The older
pre-confirmation evaluation metadata recorded two unavailable source hashes; the
read-only search is retained in `SOURCE_HASH_AUDIT_20260711.md` as historical
provenance rather than current evidence.

The fresh confirmation runs under
`results/evaluation_confirmation_9170000000/` were executed with the shipped
generator, model definition, inference, baselines, metrics, and evaluation code;
their run metadata hashes all six files and those hashes match the current files.
`test_packaged_checkpoints_roundtrip_and_numpy_equivalence` loads all three PT
checkpoints, reproduces their exported JSON parameters, and compares PyTorch and
NumPy outputs. `test_primary_evaluation_inputs_regenerate_exactly` reconstructs
all eight primary confirmation input archives (256 validation and 1,024 test
traces per regime) from the recorded base seed 9170000000.

The fail-closed artifact verifier reports `FULL_SYNTHETIC` in
`results/PACKAGED_ARTIFACT_VERIFICATION_SYNTHETIC_20260711.json`: four registered
runs, 20,480 regenerated traces, 164 verified run-manifest entries, and all
deterministic serialized event fields equal. The separate full-local report adds
the ten rights-gated locked continuity windows. These checks establish current
inference/evaluation regeneration from the exported parameters; they do not
establish identity of the missing historical training source or exact retraining.
