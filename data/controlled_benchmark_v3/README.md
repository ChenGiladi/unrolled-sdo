# Controlled benchmark v3 input package

This directory is the data-only record for the prospective revision-3
controlled comparison. It contains the four validation and four test corpora
used by both classical SDO and Unrolled-SDO. It contains no predictions,
selected operating thresholds, scores, runtimes, summary statistics, or
pass/fail outcomes.

## Frozen split

- Benchmark base seed: 9680000000.
- Validation regime-0 seed: 9680010000; 256 traces per regime.
- Test regime-0 seed: 9680020000; 512 traces per regime.
- Regime seed stride: 1009 in the order nominal, elevated_noise,
  shape_mismatch, pile_up.
- Trace length: 256 samples; response length: 96 samples; sampling rate:
  1 MHz.

The validation and test namespace is disjoint from revision 2 and from the
discarded 9580000000 smoke-test namespace. The v3 protocol, model, controlled
runner, analysis source, simulator, matcher, evaluator, inference, classical
adapter, reference SDO, model definition, baseline, and environment hashes are
bound in benchmark_config.json.

## Preserved generator contract

Revision 3 changes only the prospective threshold-selection policy. Its
synthetic simulator contract is unchanged. Therefore this package deliberately
uses the byte-preserved revision-2 standalone input generator at
`../controlled_benchmark_v2/generate_inputs.py` (SHA-256
`504789b915d0b1ce867b03c03bd52d7d56fb3e1de2da91d1e059285010570249`).
The compatibility fields `schema_version=2.0` and
`protocol_name=controlled_benchmark_v2` in benchmark_config.json are required
by that frozen executable contract; `benchmark_revision` and the protocol
record unambiguously identify these inputs as revision 3.

From the data directory, independently regenerate into a new empty directory:

    python controlled_benchmark_v2/generate_inputs.py --config controlled_benchmark_v3/benchmark_config.json --output path/to/empty_directory

The preserved generator emits a deployment NPZ as well as the eight accuracy
NPZ files. Revision 3 reuses the frozen revision-2 deployment corpus, so that
large file is not duplicated here. A valid regeneration must reproduce its
declared revision-2 SHA-256 hash exactly; only the eight validation/test files
belong in this v3 frozen_inputs directory.

## Namespace mapping to the controlled run

The standalone generator preserves its legacy `cbv2_*` trace-ID prefix,
`elevated_noise` regime label, and `truth_energies_keV` array key. The
controlled runner writes namespace-normalized IDs beginning `synthetic_*`,
uses the regime label `noise`, and writes `truth_energies_kev`. These are names
only. The mapping is fixed in input_schema.json, and row index is preserved.

The package does not claim byte-identical NPZ containers between these two
namespaces. It requires exact array equality after the declared mapping for
signal, truth_code, truth_positions, truth energies, and truth_count, plus a
one-to-one index-preserving trace-ID mapping. Verify an existing controlled-run
input directory with:

    python scripts/data_package.py verify-run-inputs ../code/results/controlled_benchmark_v3/confirmation_seed_9680000000/inputs

The command fails on any scientific-array value, dtype, shape, row order,
regime, key, or mapped-ID mismatch.

## Shared deployment corpus

The v3 input manifest references, but does not duplicate:

    controlled_benchmark_v2/frozen_inputs/deployment/synthetic_deployment_nominal.npz

Its required SHA-256 is
`7124b2e11928243a80304a1e375d1def01b60d0458c8a2513bf1bfd6fca843ae`.
It remains restricted to Unrolled-SDO streaming throughput and length scaling;
it is not a classical-SDO comparison corpus.

## Integrity

`frozen_inputs/INPUT_MANIFEST.json` records file-level and array-level hashes.
From the data root, run `python scripts/data_package.py verify --deep` for
independent regeneration and exact comparison. The root MANIFEST.json and
SHA256SUMS.txt provide the package-level inventory.
