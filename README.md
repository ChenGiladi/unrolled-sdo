# Unrolled-SDO for time-domain gamma-ray spectroscopy

Research code, frozen model, and synthetic evidence for the study by Chen Giladi,
Yann Sepulcre, and Tom Trigano. The conference version is **Classical versus
Unrolled Sparse Double Optimization for Time-Domain Gamma-Ray Spectroscopy**
(submitted to ICASSP 2027 as paper 14720; EUSIPCO version retained as a fallback).
The journal manuscript studies why the unrolled network loses under pulse pile-up
and what repairs it, and states the comparator specification such benchmarks need.

## Journal revision (branch `journal/per-atom-deconvolution`)

This branch adds the per-atom unrolled SDO of the journal manuscript: one Gamma
shape per atom refined by damped Gauss-Newton steps, occurrence and energy updates
along a Wiener deconvolution of the residual whose regularization is the
noise-to-pulse power ratio estimated from each signal, and a nonnegative
least-squares refit of the occupied atoms. It also adds the paper's one-pass
Wiener-deconvolution ablation, the network's deconvolution applied once without
layers or training, without and with that refit (benchmark methods
`untrained_deconvolution` and `untrained_deconvolution_refit`), every benchmark run of the
revision in two seed namespaces, the pile-up diagnosis, threshold-rule,
response-mismatch, and development-variant experiments (EXP-20 to EXP-23), and a
signal-level paired bootstrap. `experiments/journal_audit/README.md` lists what
was added and the commands that re-run it. The default reproduction below still
covers the conference results.

The seven-layer estimator uses 32 exported continuous parameters and bounded
trace-global Gamma-response updates in layers 1, 3, and 7. The released checkpoint
is sufficient for CPU evaluation; no training or measured detector data are needed.

## Start from a fresh clone

Use **Python 3.12**. Run all commands below from the repository root. This repository
is private: each colleague needs an accepted GitHub collaborator invitation and
their own GitHub authentication. No shared credentials are required.

```bash
git -c core.longpaths=true clone git@github.com:ChenGiladi/unrolled-sdo.git
cd unrolled-sdo
python -m venv .venv
```

Activate on Linux/macOS with `source .venv/bin/activate`, or on Windows PowerShell
with `.\.venv\Scripts\Activate.ps1`. On Windows, clone into a short path such as
`C:\work` to avoid long-path limits. Then:

```bash
python -m pip install -r code/requirements-reproduce.txt
python verify_release.py
python reproduce.py --figures
```

The NumPy/SciPy analysis environment has exact top-level pins. This is not a full
transitive lock. The default workflow does not install or import PyTorch.

**Expected outcome:** `RELEASE_INTEGRITY: PASS` and `REPRODUCTION: PASS`. A new
`reproduction_runs/<UTC timestamp>/` contains `verification.json`, per-trace
learned checks, recomputed conference numbers and provenance, bootstrap intervals,
response statistics, the mismatch-sweep PDF, and its plotted CSVs. Any mismatch
produces a nonzero exit code. Frozen inputs/results are never output destinations.

## What the default command reproduces

| Result | Inputs and computation | Scope |
|---|---|---|
| Main revision-4 table, peak separation 1 | `code/results/controlled_benchmark_v4/confirmation_seed_9780000000/` | All 16 validation/test method-regime cells recomputed from trace counts; all 3,072 learned traces rerun and event locations checked |
| ICASSP peak-extraction control, separation 5 | `code/results/controlled_benchmark_v4/mindist5_seed_9780000000/` | Same checks on all 3,072 traces; thresholds remain those selected separately for this control |
| Table I uncertainty | `experiments/conference_audit/bootstrap_f1_ci.py` | Paired trace bootstrap, 2,000 resamples, seed 20260904; eight test F1 cells and four paired differences |
| Classical refined response | `experiments/conference_audit/classical_theta_stats.py` | Statistics recomputed from all 2,048 frozen classical test traces |
| Current ICASSP numerical macros | `experiments/conference_audit/extract_numbers.py` | Every generated macro compared with `numbers.reference.tex` |
| Mismatch-sweep figure | `experiments/conference_audit/make_conf_figures.py` | Regenerated from the EXP-20 reference measurements; this does not rerun EXP-20 |

The two controls use the same 3,072 underlying signals, with different peak
separation and reselected validation thresholds. Thus 6,144 learned executions
cover **3,072 unique signals**, not 6,144 independent examples. The default audits
classical results from frozen evidence; it does not execute the historical solver.

Point precision/recall/F1 from stored counts must agree within `1e-12`. Recomputed
learned codes are compared with float32 archives using `rtol=2e-6, atol=2e-7`, and
predicted event locations and TP/FP/FN must match exactly. The per-trace deviations
are recorded. A platform that fails these checks is not silently accepted. Timing
and training are separate reproduction tasks; no timing equality is asserted.

To run the complete unit suite as well, install CPU PyTorch separately:

```bash
python -m pip install torch==2.9.1 --index-url https://download.pytorch.org/whl/cpu
python reproduce.py --tests --figures
```

The CPU wheel command supports the Linux/Windows validation environments. On
macOS, install `torch==2.9.1` from the normal PyPI index. CI exercises the full
test suite and default reproduction on Linux and Windows with Python 3.12.

Windows wrapper: `./code/run_reproduction.ps1 -Tests -Figures`. Preview without
creating outputs: `python reproduce.py --plan`.

## Rerun the complete classical comparison

The historical classical-SDO implementation is separately supplied. See
[`code/reference_sdo/README_PLACEMENT.txt`](code/reference_sdo/README_PLACEMENT.txt)
for its exact identity and placement. The runner checks its SHA-256 before
starting the expensive stages. It never substitutes another solver silently.

```bash
python reproduce.py --full-benchmarks --tests --figures
```

This reruns both complete paired v4 comparisons in new directories, using seed
9780000000, 256 validation and 512 test traces per regime, 256 samples per trace,
96 threshold candidates, tolerance 5 samples, and minimum peak separations 1
and 5 respectively. Every fresh precision/recall/F1 cell is compared with the
corresponding reference to `5e-5` absolute tolerance. It uses one recorded core
timing call per trace, matching the original v4 command. These timings are new
machine-dependent observations, not replacements for the paper's timing evidence.
Budget tens of minutes or more depending on CPU.

The separate experimental scripts also resolve paths relative to the clone:

```bash
python experiments/EXP-17/exp17_all_arms_ctp1.py
python experiments/EXP-19/exp19_terminal_confirmation.py
python experiments/EXP-20/exp20_dictionary_mismatch.py
```

EXP-17 reanalyzes the frozen threshold grid without the classical solver. EXP-19
regenerates the fresh-data comparison; EXP-20 regenerates the dictionary-mismatch
sweep. Both require the original solver for their classical arm and can take
tens of minutes. They write ignored `metrics.json` outputs beside their scripts;
the `metrics.reference.json` files remain unchanged. Compare scientific fields
separately from wall-clock, latency, and memory fields. The verification report
states which of these experiments were rerun in this release audit.

For retraining, use `code/scripts/train.py` with the full saved arguments in
`code/results/controlled_benchmark_v2/model/training_run_metadata.json`; write
into a new reproduction directory. The exported checkpoint also includes the
post-training preparation performed by `code/scripts/prepare_v2_model.py`.
Retraining and post-training calibration have not been rerun for this update;
freshly trained weights are not promised to be byte-identical.

## Results and interpretation

Revision 4 uses the noise-adaptive classical sparsity rule
`s = clip(30*(12/sigma_hat)^2, 1, 30)`. Test F1, 512 paired traces per regime:

| Regime | Classical SDO | Unrolled SDO | Unrolled minus classical |
|---|---:|---:|---:|
| Nominal | 0.6888 | 0.8714 | +0.1826 |
| Elevated noise | 0.6361 | 0.7754 | +0.1393 |
| Shape mismatch | 0.8526 | 0.8484 | -0.0043 |
| Severe pile-up | 0.6907 | 0.4456 | -0.2451 |
| Macro | 0.7171 | 0.7352 | +0.0181 |

The macro difference averages substantial regime-specific gains and losses.
With minimum peak separation 5, consult the generated `Md*` macros and the
control's evaluation summary; it is a distinct extraction-policy comparison.
It must not be silently combined with the main table.

EXP-20 shows strong sensitivity to dictionary mismatch: fixed-dictionary ISTA
AP falls from 0.9492 to 0.1603, while the true-response oracle retains 0.8903;
the learned estimator falls from 0.9478 to 0.1514. Its bounded response update
does not establish robustness outside its supported response range. Regime
results alone do not prove that the training mixture caused the pile-up deficit.

Archived timings use different recorded timer boundaries. The v4 classical
nominal core median is about 170 ms/trace; EXP-20's interleaved, one-thread
learned forward median is 1.32 ms. Do not divide values from different harnesses
to claim a controlled speedup. The learned v4 core median also varied across
two runs (about 1.2–2.3 ms).

Historical v3 evidence is preserved unchanged. Its confirmation failed overall:
the nominal-F1 gate and original timing-integrity gate failed. The later v4
comparison does not retroactively repair those gates. See
`code/README_LEGACY_V3.md` for the historical interpretation.

## Layout, integrity, and rights

- `code/sdo_unroll/`, `code/scripts/`: model, simulator, metrics, training and evaluation.
- `code/results/`: frozen model and synthetic evidence, including both v4 controls.
- `data/`: the earlier standalone synthetic v2/v3 and simulator Cs-137 package.
- `experiments/`: analysis scripts and reference measurements.
- `SHA256SUMS.txt`, `RELEASE_MANIFEST.json`: explicit release file identities and roles.
- `VERIFICATION_REPORT.json`: measured verification scope for this update.

The root manifest is the current release inventory; older nested manifests
describe their original historical packages. `.gitattributes` preserves file
bytes across Git checkouts. Scientific artifacts may retain historical source
path labels in metadata; all current executable entry points resolve local
repository files and require no original workstation paths.

New code retains the existing terms in `code/LICENSE_NEW_CODE.txt`. Measured
acquisitions and measured-derived data are excluded. The historical solver has
separate rights and is not covered by the new-code license. This update does not
change repository visibility or grant new rights to third-party material.
