# Controlled benchmark v3 provenance

## Prospective freeze

The revision-3 design record was frozen before any input in the 9680000000
namespace was generated. It preserves the revision-2 model, algorithms,
simulator regimes, matcher, metrics, and numerical gates. The only prospective
methodological change is the validation-only stable-threshold rule recorded in
benchmark_config.json. No test statistic may alter that rule or any model or
algorithm setting.

The design record is
`code/results/controlled_benchmark_v3/CONTROLLED_BENCHMARK_PROTOCOL_V3.md`,
SHA-256
`f86fef4334150efcacca8d2aa0f1a3dafc409d647adfaa83d01f6d03ed6a3f6a`.
The frozen record discloses that a one-trace smoke test used the separate
9580000000 namespace and that the namespace was discarded.

## Input generation

The data-only generator is the byte-preserved revision-2 standalone generator,
SHA-256
`504789b915d0b1ce867b03c03bd52d7d56fb3e1de2da91d1e059285010570249`.
The simulator implementation bound by the controlled run has SHA-256
`67aabf26166e2ed79d50afece28dc1b167293e1580a60ac34166b7db179416c5`.
The two implementations were independently checked through exact equality of
all generated signal and truth arrays after the naming-only mapping declared
in input_schema.json.

Revision-3 validation and test seeds are 9680010000 and 9680020000,
respectively. Regime seeds add 1009 per regime in the order nominal,
elevated_noise, shape_mismatch, pile_up. The eight packaged NPZ files contain
3,072 short traces in total.

The deployment corpus is unchanged from revision 2 and is referenced by path
and SHA-256 instead of copied. Independent deep regeneration must also
reproduce that shared file byte-for-byte.

## Data/result separation

This directory was assembled from the frozen generator contract and input
seeds only. It intentionally excludes controlled-run predictions, classical
solver state, chosen thresholds, threshold sweeps, timings, metrics, analysis
tables, bootstrap results, and acceptance-gate outcomes. Those artifacts live
under `code/results/controlled_benchmark_v3/` and are outside this data tree.

The frozen test inputs are publishable reproducibility inputs only after the
authors complete the licensing and rights gates in ../RIGHTS_AND_RELEASE.md.
