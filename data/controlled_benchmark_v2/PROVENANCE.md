# Provenance

The benchmark generator is a self-contained, NumPy-only specification of the
paper's synthetic Gamma-pulse model. It imports no evaluated algorithm,
checkpoint, prediction, score, runtime, or result artifact.

The nominal parameterization follows the frozen trained Unrolled-SDO
architecture: a 1-MHz sampling convention, 256-sample traces, 96-sample Gamma
kernels with a 96-sample right guard, a three-component Cs-137-like energy
mixture, random event-specific pulse shapes, and additive Gaussian noise. The
elevated-noise, shape-mismatch, and pile-up regimes are explicit config
overrides rather than code branches.

## Freeze and independence

The protocol/model record was frozen at 2026-07-12T05:39:08Z before the final
inputs were generated. The validation seed is 9380010000 and the test seed is
9380020000; they produce 256 and 512 traces per regime, respectively. Training,
validation, and test generation use separate generator instances and seed
ranges.

The deployment corpus uses base seed 9382000000 with stride 1000003, yielding
eight independently seeded 0.5-s, 1-MHz nominal traces at 85 expected events/s.
It is a streaming/scaling corpus for Unrolled-SDO only. It is not used to
compare classical-SDO speed or accuracy, which remain restricted to the common
short-trace corpus.

The frozen model, algorithm-source, preprocessing, scoring, and environment
hashes are recorded in benchmark_config.json and README.md. The frozen config
hash is abf34580563c90f291feecdfba6ea2b200f260e6cf58adf11c82c5cd6b0bd8c3;
the generator hash is
504789b915d0b1ce867b03c03bd52d7d56fb3e1de2da91d1e059285010570249.

The nine generated NPZ files contain simulator inputs/truth only. Their
INPUT_MANIFEST.json has SHA-256
6e436bb6a98291456fdd6da25995ddb505d47d097ebbc4f8a11dd299d9b8bcc6.
Independent regeneration in a disposable directory reproduced all ten file
hashes byte-for-byte.

All method outputs and outcomes are stored outside this data tree. This is
simulated data, not a detector acquisition and not a NIST-traceable reference.
It has no verified DOI or selected public license at present.
