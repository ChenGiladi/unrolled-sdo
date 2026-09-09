# Seven-layer Unrolled-SDO reproducibility code

This directory accompanies **Accelerated Physics-Constrained Unrolling of
Sparse Double Optimization for Time-Domain Gamma Spectroscopy**. The final
candidate is a seven-layer, physics-constrained Unrolled-SDO model with a
96-sample Gamma-response kernel, nonnegative sparse-code event readout, and
trace-global shape updates in layers 1, 3, and 7. Its NumPy CPU implementation
uses direct convolution for this short kernel and retains the frozen learned
parameters and analytical update structure.

Before the Poisson-state logarithm, occurrence occupancy is clipped explicitly
to `[1e-7, 1-1e-5]`; the calibrated integral-rate occupancy uses the same
bounds. These are numerical safeguards, not fitted validation thresholds.

The narrow supported claim is a controlled synthetic comparison, not general
superiority: on the frozen revision-3 corpus, Unrolled-SDO had higher
four-regime macro event F1 and much lower controlled inference time than the
preserved classical hybrid SDO. Classical SDO remained better in severe
pile-up, and the revision-3 confirmation **failed overall** because the
predeclared nominal-F1 requirement was missed and the original timing run
violated its frozen warm-up and one-thread contract.

## Confirmation status and claim boundary

Revision 2 and revision 3 are separate, immutable confirmation attempts. A
later result does not erase or rescue an earlier failure.

| Record | Primary result | Overall verdict |
|---|---|---|
| v2, seed 9380000000 | Macro-F1 advantage 0.1296; 95% paired-bootstrap CI [0.1134, 0.1451] | **FAIL.** The maximum-F1 validation threshold collapsed pile-up recovery (Unrolled F1 0.1631, recall 0.0907), and the original memory-evidence wording was not met. |
| v3, seed 9680000000 | Macro-F1 0.7598 vs 0.5622; advantage **0.1976**; 95% CI **[0.1824, 0.2127]** | **FAIL (4/6 gates pass).** Nominal Unrolled F1 was **0.87685**, below the frozen **0.88000** gate by 0.00315; integrity gate 6 also fails because the run omitted its required warm-up and did not enforce or record one-thread control. Corrective speed gate 4 passed at 136.3885-fold. |

The v3 stable-threshold rule was declared before its unused validation/test
seeds were generated. It repaired the v2 pile-up threshold collapse, but it did
not make Unrolled-SDO the better pile-up method. On v3 severe pile-up,
Unrolled-SDO F1 was 0.4407 versus 0.6839 for classical SDO; Unrolled energy
MAPE was also worse (181.03% versus 77.71%). No post-test retuning is permitted.

Supported v3 statements are limited to this frozen benchmark:

- macro-F1 advantage 0.1976 with paired-bootstrap 95% CI [0.1824, 0.2127];
- **136.39-fold** short-trace ratio from the separate
  protocol-conformant corrective audit; and
- independent long-trace Unrolled-SDO throughput of **1.1779 MSamples/s**
  aggregate, with 1.0872 MSamples/s on the slowest per-trace median. Across the
  40 individual repeats, 38 reached at least 1.0 MSample/s; the two minima were
  0.960 and 0.989 MSamples/s.

The long-trace corpus measures Unrolled-SDO streaming only. It must not be used
to calculate a classical-SDO speedup. The corrective comparison preserves the
original method-specific core timers: classical `fit_hybrid` is timed after
adapter setup, while Unrolled `infer_numpy` includes internal conversion and
parameter preparation. This asymmetry favors classical SDO and must not be
called a common or identical timing boundary.

The original v3 timing record cannot establish speed gate 4: it recorded
`warmup: none` and did not enforce or record the frozen one-thread limit. The
analyzer incorrectly accepted `none` because its substring test found `one`.
This permanently fails integrity gate 6. The separate corrective audit uses one
warm-up, five measured calls, and enforced one-thread numerical pools. Its
136.3885-fold ratio exceeds 20 and passes gate 4, but cannot repair gate 6.

The calibrated rate head and raw occurrence state are different endpoints.
The calibrated head estimates rate from the baseline-subtracted waveform
integral and the frozen training-mixture mean event area. Its v3 absolute
errors were 0.96%, 2.99%, 2.52%, and 0.63% in nominal, elevated-noise,
shape-mismatch, and severe-pile-up regimes. The corresponding raw
occurrence-state errors were 37.95%, 128.74%, 25.95%, and 625.59%. The raw
state is retained for transparency and cannot be described as calibrated.

The measured-background injection experiment is semi-synthetic, not natural
measured event truth. It obtained precision 0.9925, recall 0.6856, and F1
0.8110 on 194 injected test pulses. Its predeclared recall gate was 0.75, so
the experiment **failed overall**. It cannot establish measured-event
precision, measured energy accuracy, source activity, or natural pile-up
performance.

Authoritative status records are:

- `results/controlled_benchmark_v2/confirmation_seed_9380000000/analysis_with_deployment/`;
- `results/controlled_benchmark_v3/CONFIRMATION_RESULT_V3.md`;
- `results/controlled_benchmark_v3/CORRECTIVE_TIMING_PROTOCOL.md` and the
  corresponding frozen corrective timing report;
- `results/controlled_benchmark_v3/CORRECTED_VERDICT_AUDIT.json`, which
  supersedes the original analyzer only for timing conformance and gate count;
- `results/controlled_benchmark_v3/confirmation_seed_9680000000/analysis/`; and
- `results/controlled_benchmark_v2/MEASURED_INJECTION_PROTOCOL_REV2.md` plus
  `measured_injection_rev2_seed_9481000000/`.

## Directory map

- `sdo_unroll/`: seven-layer model, optimized NumPy inference, synthetic
  generator, classical adapter, baselines, and one-to-one event metrics.
- `reference_sdo/sdo.py`: preserved classical hybrid-SDO implementation used
  by the controlled arm.
- `scripts/controlled_benchmark_v3.py`: frozen v3 controlled runner.
- `scripts/analyze_controlled_benchmark_v2.py`: fail-closed analyzer used for
  both protocol versions when supplied the corresponding protocol.
- `scripts/benchmark_deployment_v2.py`: hash-bound long-trace Unrolled-SDO
  throughput and untimed peak-allocation benchmark.
- `scripts/evaluate_measured_injection.py`: paired semi-synthetic pulse
  injection on measured backgrounds.
- `scripts/make_figures.py`: scientific figures derived from frozen v3
  artifacts.
- `scripts/make_submission_visuals.py`: deterministic measured-background
  figure and data-driven graphical abstract; no image-generation model is
  used.
- `tests/`: operator, inference, threshold-policy, controlled-benchmark,
  analyzer, deployment, and measured-injection tests.
- `results/controlled_benchmark_v2/model/unrolled_sdo_v2_parameters.json`: the
  frozen seven-layer deployment parameters. The `v2` path is retained because
  v3 deliberately reused the unchanged model.

The copied classical source is a local comparison dependency. It is not
licensed by `LICENSE_NEW_CODE.txt`. Nothing in the final workflow reads from or
writes to the protected sibling `08_manuscript` tree.

## Exact standalone data boundary

The sibling `../data` directory is self-describing and independent of
`08_manuscript`. Its root `MANIFEST.json` records 44 payload files and
`SHA256SUMS.txt` records their hashes; `RELEASE_ALLOWLIST.txt` contains the 40
synthetic/software/documentation candidates eligible for the guarded archive
builder.

- `data/controlled_benchmark_v2/frozen_inputs` contains four validation NPZs,
  four test NPZs, and one eight-trace deployment NPZ: 1,024 validation traces,
  2,048 test traces, and 8 x 500,000 deployment samples.
- `data/controlled_benchmark_v3/frozen_inputs` contains the disjoint v3 four
  validation and four test NPZs: 1,024 validation and 2,048 test traces. It
  references the byte-identical v2 deployment NPZ instead of duplicating it.
- `data/cs137` is a deterministic synthetic 10,000,000-sample simulator trace
  with latent simulator truth. It is not measured annotation.
- `data/measured/signal_1_cropped.npz` is one unlabelled measured acquisition
  subset. It is `restricted_local_only`, has no event truth, and is excluded
  from the allowlist. Its provenance/context records are also excluded.

Predictions, thresholds, scores, runtimes, bootstrap results, and verdicts are
not data-contract contents; they live under `code/results`. Raw or
reconstructable measured-waveform derivatives remain rights-gated. Aggregate
plots and non-reconstructable summary statistics from the measured-injection
experiment are a separate release class and may be distributed only after the
authors approve the relevant rights decision.

No DOI, public license, or redistribution grant has been verified. A checksum
proves identity, not permission. After author rights and license review, build
only the fail-closed synthetic candidate from the data root:

```powershell
python scripts\data_package.py build-release path\to\new_data_release.zip
```

Do not recursively zip the complete data directory.

## Environment

The recorded CPU environment used Python 3.13.14, NumPy 2.2.6, SciPy 1.16.3,
Matplotlib 3.10.8, PyTorch 2.10.0, and pytest 9.1.0. The lock file records
top-level versions, not a complete transitive lock.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements-lock.txt
```

## Safe reproduction workflow

From this code directory, inspect the plan without writing anything:

```powershell
.\run_reproduction.ps1 -PlanOnly
```

The default workflow verifies the standalone data package and exact v3 run
input identity, runs the test suite without bytecode or pytest caches,
recomputes the accuracy analysis from frozen results, and regenerates the
scientific figures plus submission visuals into a new timestamped directory
under `reproduction_runs/`. It explicitly rejects the legacy analyzer's
timing-conformance verdict and validates the frozen corrective timing against
the corrected audit before plotting:

```powershell
.\run_reproduction.ps1
```

Add `-DeepDataVerification` to regenerate the synthetic data in temporary
storage and compare it with the frozen inputs. This is slower but still does
not overwrite frozen data.

The classical solver makes a complete confirmation rerun expensive. It is
therefore disabled by default and requires an explicit opt-in:

```powershell
.\run_reproduction.ps1 -RerunExpensiveConfirmation
```

That switch uses the frozen v3 command and seed but writes to a new child of
the reproduction directory, verifies its inputs against the standalone data,
and analyzes it separately. That raw analyzer output is not an integrity-gate
verdict; the warm-up/thread corrective protocol remains separate.
`run_reproduction.ps1` rejects any `RunRoot`
inside `code/results` or `data`, requires an absent or empty destination, and
never overwrites a frozen output.

## License and limitations

`LICENSE_NEW_CODE.txt` applies only to newly authored code. It grants no rights
to the measured acquisition, measured-derived artifacts, the preserved
historical SDO source, journal templates, or third-party material. General
superiority, superiority in severe pile-up, natural measured-event accuracy,
and an all-gates-passed confirmation are explicitly unsupported.
