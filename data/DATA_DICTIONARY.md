# Data dictionary

All sample indices are zero-based. Interval ends are exclusive unless stated
otherwise. Energies are in keV and sampling rates are in Hz.

## cs137/cs137_trace_10s.npy

- Format: NumPy NPY, pickle disabled.
- Array: one-dimensional float32, shape (10000000,).
- Sampling: 1,000,000 Hz for 10 s.
- Values: simulated ADC-domain waveform, including additive Gaussian noise.
- Truth source: latent values from cs137/generate_surrogate.py, seed 137.

## Synthetic annotation CSV files

cs137_annotations_segment.csv contains the 47 events whose global sample_index
falls in [250000, 750000).

cs137_annotations_multiwindow.csv contains 446 events in ten 0.5-s windows. For
window w, the global interval is [(w-1)*500000, w*500000). Included window IDs
are 1, 2, 5, 6, 10, 11, 14, 15, 19, and 20.

Columns:

| Field | Type | Meaning |
|---|---|---|
| sample_index | integer | Global event-onset sample in the 10 s trace |
| energy_keV | decimal | Latent simulated energy rounded to 0.01 keV |
| window | integer | Present only in the multiwindow file |
| annotator_1 | integer | Legacy constant 1; not a human label |
| annotator_2 | integer | Legacy constant 1; not a human label |
| consensus | integer | Legacy constant 1; not an adjudication result |

## measured/signal_1_cropped.npz

This file is restricted_local_only and has no event-level truth.

| Array | Dtype | Shape | Meaning |
|---|---|---:|---|
| segments_concat | uint16 | (910869,) | Concatenated reset-free segments |
| segment_lengths | int64 | (200,) | Length of each segment |
| segment_orig_starts | int64 | (200,) | Start in the original acquisition |
| segment_orig_ends | int64 | (200,) | Exclusive end in the acquisition |
| calibration | uint16 | (2500000,) | Preserved first 0.25 s source window |
| cal_orig_start | int64 | (1,) | Single value 0 |
| cal_orig_end | int64 | (1,) | Single value 2500000 |

Sampling is 10,000,000 Hz. The word calibration is inherited from the source
artifact; the manuscript does not treat this array as ground truth. The current
transfer diagnostic uses the 20 longest segments, not the entire NPZ.

## controlled_benchmark_v2 generated NPZ schema

After protocol freeze, each split/regime input file contains:

| Array | Dtype | Shape | Meaning |
|---|---|---:|---|
| trace_ids | Unicode | (n,) | Stable unique trace identifiers |
| signal | float32 | (n, length) | Identical algorithm input waveforms |
| truth_code | float32 | (n, length) | Sparse simulator coefficient truth |
| truth_positions | int64 | (n, width) | Padded event positions; -1 is padding |
| truth_energies_keV | float64 | (n, width) | Padded event energies; NaN is padding |
| truth_count | int64 | (n,) | Valid entries in each padded truth row |

No prediction, inferred energy, threshold, runtime, score, summary metric, or
algorithm name is allowed inside these input files.

## controlled_benchmark_v3 generated NPZ schema

Revision 3 uses the same six-array standalone schema, dtypes, padding, trace
length, response length, simulator regimes, and energy convention as revision
2. Validation contains 256 traces per regime and test contains 512 per regime.
The split/regime files are under controlled_benchmark_v3/frozen_inputs/.

The byte-frozen standalone generator retains three legacy namespace details:

| Standalone v3 package | Controlled-run input | Meaning |
|---|---|---|
| elevated_noise | noise | Same elevated-noise regime |
| truth_energies_keV | truth_energies_kev | Same padded float64 truth-energy array |
| cbv2_{split}_{regime}_{index} | synthetic_{split}_{regime}_{index} | Same trace row after the declared regime mapping |

The package and run NPZ containers are not claimed to be byte-identical.
`scripts/data_package.py verify-run-inputs` requires exact dtype, shape, value,
and index-order equality for signal, truth_code, truth_positions, truth
energies, and truth_count after the naming-only mapping. It also requires every
trace identifier to map one-to-one at the same row index.

Revision 3 references rather than duplicates the revision-2 deployment file:
controlled_benchmark_v2/frozen_inputs/deployment/synthetic_deployment_nominal.npz,
SHA-256
7124b2e11928243a80304a1e375d1def01b60d0458c8a2513bf1bfd6fca843ae.
The v3 input manifest records the shared file's array-level hashes.
