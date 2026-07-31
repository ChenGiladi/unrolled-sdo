# Unrolled-SDO — Physics-Constrained Unrolling of Sparse Double Optimization for Time-Domain Gamma Spectroscopy

Reproducibility code and synthetic data for the manuscript
*Accelerated Physics-Constrained Unrolling of Sparse Double Optimization for
Time-Domain Gamma Spectroscopy* by Chen Giladi, Yann Sepulcre, and Tom Trigano
(in preparation for *Radiation Measurements*).

Unrolled-SDO replaces the costly alternating solver of Sparse Double
Optimization (SDO) with a seven-layer, physics-constrained estimator (32
exported continuous scalars, fixed pulse-shape-update mask) that jointly
recovers event occurrence, energy proxies, detector response, and a
Poisson-derived rate state directly from digitized detector waveforms.

## Headline results (prospectively frozen revision-3 benchmark)

- Four-regime macro event F1: **0.7598** (Unrolled-SDO) vs **0.5622**
  (classical SDO); paired difference **0.1976**, 95% paired-bootstrap CI
  [0.1824, 0.2127].
- Corrective controlled speed audit: **136.39×** higher method-core
  throughput than the classical solver (one warm-up, five measured calls,
  enforced one-thread pools).
- Long-trace deployment throughput: **1.1779 MSamples/s** aggregate; slowest
  per-trace median 1.0872 MSamples/s.

**Full disclosure:** the frozen revision-3 confirmation is an **overall FAIL
(4 of 6 gates passed)**. Nominal F1 was 0.87685 versus the frozen 0.88000
requirement, and the original timing run violated its warm-up/one-thread
contract (integrity gate). Classical SDO remains better under severe pile-up
(F1 0.6839 vs 0.4407). All gate evidence, protocols, and the corrective audit
are included under `code/results/controlled_benchmark_v3/`.

## Layout

- `code/` — source (`sdo_unroll/`), scripts, 34-test suite, exported
  seven-layer model, frozen v3 controlled results/predictions/analysis, and the
  hash-bound deployment timing report.
- `data/` — standalone synthetic allowlist: frozen v2/v3 benchmark inputs and
  the deterministic simulator-generated Cs-137 corpus (simulator truth only —
  **not** a measured acquisition).
- `README.txt`, `VERIFICATION_REPORT.json`, `SHA256SUMS.txt` — release notes
  and the fail-closed integrity record of the original release archive.

Measured acquisitions, measured-derived artifacts, and the historical
reference-SDO source are deliberately excluded pending redistribution rights.

## Quick start

Linux/macOS:

```bash
cd code
python -m pytest -q -p no:cacheprovider          # expect 34 passed
cd ../data
python scripts/data_package.py verify --deep      # byte-exact PASS on Windows; see note below
python scripts/data_package.py verify-run-inputs \
  ../code/results/controlled_benchmark_v3/confirmation_seed_9680000000/inputs
```

**Platform note:** `verify --deep` compares regenerated NPZ files byte-for-byte
and is scoped to the original Windows build environment. On Linux/macOS every
contained array regenerates with **zero numerical difference**, but NPZ
container bytes can differ, so the byte-for-byte step may report FAIL. The
platform-independent acceptance checks are the 34-test suite,
`verify-run-inputs`, and `SHA256SUMS.txt` (see the release revision note in
`README.txt`).

Windows (PowerShell):

```powershell
cd code
python -m pytest -q -p no:cacheprovider
cd ..\data
python scripts\data_package.py verify --deep
python scripts\data_package.py verify-run-inputs ..\code\results\controlled_benchmark_v3\confirmation_seed_9680000000\inputs
```

`SHA256SUMS.txt` covers the payload of the original release archive; this
repository adds only `README.md` and `.gitignore` on top of that payload.

## License

Newly authored code is released under the MIT License — see
`code/LICENSE_NEW_CODE.txt` for the exact scope (third-party datasets, model
inputs, and journal-template material are excluded).

## Citation

A citation entry will be added once the manuscript is accepted. Until then,
please cite this repository directly.
