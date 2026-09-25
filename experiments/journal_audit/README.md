# Journal revision: per-atom unrolled SDO and its one-pass Wiener-deconvolution ablation

This folder holds the audit layer of the journal revision (2026-09-25). Every number of
the journal manuscript is a LaTeX macro in `numbers.reference.tex`; `numbers_provenance.reference.json`
maps each macro to the artifact and JSON path it was read from and to its raw value.

## What was added

- `code/sdo_unroll/model.py` and `code/sdo_unroll/inference.py`: the per-atom network
  (`PerAtomSDOUnroll`, `variant: per_atom_deconvolution`) with per-atom Gamma shapes refined by
  damped Gauss-Newton steps, Wiener-preconditioned occurrence and energy updates whose
  regularization is the noise-to-pulse power ratio estimated from each signal, and an optional
  nonnegative least-squares refit of the occupied atoms (`final_refit`), which makes the per-atom
  estimator.
- `code/sdo_unroll/baselines.py`: `adaptive_deconvolution`, the one-pass Wiener deconvolution of the paper:
  the network's preconditioner applied once with the nominal Gamma response and regularization twice
  the estimate, with an optional refit of all positive local maxima.
- `code/scripts/controlled_benchmark_v4.py`: methods `untrained_deconvolution` and
  `untrained_deconvolution_refit`, and the classical shape ablations (`--classical-shape-mode`).
- `code/results/development_v2/`: the per-atom networks (moderate and extreme training mixtures),
  the one-shape deconvolution and per-atom gradient ablations, and two rejected development variants.
- `code/results/controlled_benchmark_v4/`: every run of the benchmark namespace 9780000000 and of
  the fresh namespace 9720000000 used by the manuscript. Each run's `run_metadata.json` records its
  exact command and the source hashes checked by the runner.
- `experiments/EXP-20`: response-mismatch sweeps of the per-atom arms and of the one-pass
  Wiener deconvolution, and one interleaved latency run (`metrics_line_latency_interleaved.reference.json`).
- `experiments/EXP-21`: pile-up diagnosis (code sparsity, recall by separation, validation probes).
- `experiments/EXP-22`: threshold-rule sensitivity (nominal-only rule against the all-regime rule).
- `experiments/EXP-23`: development variants of the per-atom network (validation signals only).
- `experiments/EXP-02`, `EXP-03`, `EXP-05` (outputs only; their scripts were not kept): the
  same-data comparator correction and the ISTA and matched-filter evaluations behind the
  untrained-comparator table. `experiments/EXP-06`: the block-design timing of that table;
  `experiments/EXP-07`: the paired interleaved timing; `experiments/EXP-08`: the energy comparison
  on the common event subset (scripts and outputs). The matched-filter macro-F1 of that table is
  a recorded value only.
- `experiments/EXP-25`: components between the per-atom estimator and the one-pass Wiener
  deconvolution with refit (layers, support rule, refit dictionary), both namespaces; it first
  reproduces the two reported arms exactly.
- `experiments/journal_audit/make_journal_figures_20260925.py`: Figures 3 and 4 of the journal
  manuscript (writes `figures/pileup_diagnosis.pdf` and `figures/mismatch_sweeps.pdf`).
- `experiments/journal_audit/bootstrap_pairs.py` and its outputs: signal-level paired bootstrap of
  F1 and detection AP between arms of different runs of the same namespace (inputs checked identical).

## Re-running (from the repository root)

```bash
# benchmark arm, e.g. the one-pass Wiener deconvolution with refit (method untrained_deconvolution_refit), fresh namespace
PYTHONPATH=code python code/scripts/controlled_benchmark_v4.py \
  --model-json code/results/development_v2/peratom_wiener_mixed_l7_seed_20260725/unrolled_sdo_peratom_refit_parameters.json \
  --output-dir /tmp/fresh_untrained_refit --seed 9720000000 --validation-per-regime 256 --test-per-regime 512 \
  --length 256 --sample-rate-hz 1000000 --signal-scale-adc 200 --energy-kev-per-adc 0.089 \
  --threshold-grid-size 96 --minimum-distance 1 --tolerance 5 --runtime-repeats 1 \
  --methods untrained_deconvolution_refit

# paired bootstrap (arms: LABEL RUN_DIR METHOD)
V=code/results/controlled_benchmark_v4
python experiments/journal_audit/bootstrap_pairs.py \
  --arm Cls $V/confirmation_seed_9780000000 classical_sdo \
  --arm Pam $V/peratom_moderate_refit_seed_9780000000 full_sdo_unroll \
  --arm DecR $V/untrained_deconvolution_refit_seed_9780000000 untrained_deconvolution_refit \
  --pair Pam Cls --pair DecR Cls --pair Pam DecR --output /tmp/bootstrap.json

# threshold rule, pile-up diagnosis, development variants, mismatch sweep of the untrained arms
python experiments/EXP-22/exp22_threshold_rule.py --run v4_untrainedrefit $V/untrained_deconvolution_refit_seed_9780000000 untrained_deconvolution_refit --output /tmp/exp22.json
python experiments/EXP-21/exp21_pileup_diagnosis.py --run DecR $V/untrained_deconvolution_refit_seed_9780000000 untrained_deconvolution_refit --output /tmp/exp21.json
python experiments/EXP-20/exp20_dictionary_mismatch.py --direction line --tag untrained_deconvolution --arms untrained_deconvolution untrained_deconvolution_refit

# component analysis (writes experiments/EXP-25/metrics.json; compare with metrics.reference.json)
python experiments/EXP-25/exp25_refit_components.py

# Figures 3 and 4
python experiments/journal_audit/make_journal_figures_20260925.py
```

The benchmark and bootstrap are deterministic: a re-run reproduces the stored summaries and
intervals exactly (the runner's timing fields vary). Per-atom networks are trained with
`code/scripts/train.py`; each model folder's `run_metadata.json` records the command, and GPU
training is deterministic only where PyTorch provides deterministic kernels.

Paths inside the reference JSON files (for example the `arms` of a bootstrap file) record where
the artifacts lived when they were produced; the same files are at the repository-relative paths
above.
