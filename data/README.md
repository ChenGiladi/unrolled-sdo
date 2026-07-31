# Standalone data package

This directory contains all data definitions needed by the Unrolled-SDO paper.
It is self-describing and does not require access to an earlier manuscript tree.
Run the package verifier before analysis, archiving, or submission.

## Quick verification

From this directory:

    python scripts/data_package.py verify

For the slower regeneration check of the 10 s trace and the frozen v3
benchmark inputs:

    python scripts/data_package.py verify --deep

Python 3.10 or newer and NumPy are required for ordinary verification. The deep
check also requires SciPy because the preserved historical generator imports
scipy.special.gamma.

## Directory map

- cs137/: deterministic 1-MHz synthetic simulator output and simulator truth.
- measured/: a restricted local-only detector subset with no event-level truth.
- controlled_benchmark_v2/: the independent comparison-data contract for
  Unrolled-SDO, iterative SDO, ISTA, and the matched filter.
- controlled_benchmark_v3/: the independent revision-3 controlled-comparison
  validation/test inputs and frozen source/protocol bindings.
- scripts/data_package.py: integrity, schema, deep-regeneration, and safe-release
  entry point.
- DATA_DICTIONARY.md: field, array, unit, and sentinel definitions.
- RIGHTS_AND_RELEASE.md: rights boundaries and author gates.
- MANIFEST.json and SHA256SUMS.txt: machine-readable and portable integrity
  records.
- RELEASE_ALLOWLIST.txt: the only files eligible for the synthetic-data release
  builder.

## Truth status

The cs137 trace is synthetic. It was generated with seed 137 and contains
10,000,000 float32 samples and 859 latent events. The two CSV files are subsets
of simulator truth, not human annotation. Their legacy annotator columns are
constant compatibility fields and must not be described as an agreement study.

The measured file is a cropped subset of one detector acquisition. It has no
pulse-level truth and cannot support precision, recall, F1, energy-error, or
counting-accuracy claims. It is retained locally only for the exploratory
transfer diagnostic.

## Release boundary

No redistribution permission was verified for the measured waveform.
Consequently, measured/signal_1_cropped.npz is classified
restricted_local_only and is absent from RELEASE_ALLOWLIST.txt. Never zip this
whole directory for a repository or journal portal.

After author rights and licensing review, create a candidate synthetic-only
archive outside this directory with:

    python scripts/data_package.py build-release path/to/data_release.zip

The command fails closed if an allowlisted path is missing, classified as
restricted, or fails its checksum.

After extracting the resulting archive, run the same verify command from its
data directory. The release-specific manifest records that measured arrays were
deliberately excluded.

## Controlled benchmark v2

controlled_benchmark_v2 is frozen. Its config records the model, algorithm,
preprocessing, scoring, and environment hashes plus distinct validation, test,
and deployment seeds. frozen_inputs/ contains nine generated NPZ files and
their input manifest: 1,024 validation traces, 2,048 test traces, and eight
long deployment traces.

The test inputs were hidden until the protocol/model record was frozen and are
now included for reproducibility. Predictions, runtimes, scores, tables, and
pass/fail outcomes remain prohibited from this data tree.

## Controlled benchmark v3

controlled_benchmark_v3 is a separately versioned prospective confirmation
package. It uses base seed 9680000000, with regime-0 validation and test seeds
9680010000 and 9680020000. Its frozen_inputs/ directory contains eight NPZ
files: 1,024 validation traces and 2,048 test traces across nominal, elevated
noise, shape mismatch, and pile-up. It does not duplicate the 14.8-MB
deployment NPZ; its manifest references and verifies the frozen v2 deployment
file by SHA-256.

Revision 3 preserves the byte-frozen standalone generator contract. Its NPZ
namespace therefore retains legacy standalone names that differ from the
controlled runner's names. The verifier maps only the documented regime,
array-key, and trace-ID namespaces and then requires exact scientific-array
equality and row order. To verify the frozen controlled-run inputs directly:

    python scripts/data_package.py verify-run-inputs ../code/results/controlled_benchmark_v3/confirmation_seed_9680000000/inputs

The v3 config binds the frozen protocol, model, runner, analyzer, simulator,
matcher, evaluator, inference, classical adapter, reference SDO, model
definition, baseline, generator, and environment hashes. It records the
prospective stable-threshold rule but contains no selected thresholds,
predictions, scores, runtimes, metrics, bootstrap results, or outcomes.

## Provenance and limitations

cs137/generate_surrogate.py is retained unchanged for provenance. Its main
function writes obsolete filenames and metadata, so do not run it in place. The
deep verifier imports its generation function and performs all work in memory.

The simulator data and measured subset have no verified DOI or redistribution
license. This package therefore makes no license or public-deposit claim.
