# Unrolled-SDO — Physics-Constrained Unrolling of Sparse Double Optimization for Time-Domain Gamma Spectroscopy

Reproducibility code and synthetic data for the Unrolled-SDO study by
Chen Giladi, Yann Sepulcre, and Tom Trigano:

- the journal manuscript on comparator specification in unrolling benchmarks
  (in preparation for *Radiation Measurements*), and
- the EUSIPCO 2027 conference submission *"Unrolled Sparse Double Optimization
  for Time-Domain Gamma Spectroscopy: Regime-Level Gains and the Price of the
  Dictionary"* (Y. Sepulcre, C. Giladi, T. Trigano).

Unrolled-SDO replaces the alternating solver of Sparse Double Optimization
(SDO) with a seven-layer, physics-constrained estimator (32 exported
continuous scalars; a bounded trace-global Gamma-response update in layers 1,
3, and 7) that recovers event occurrences, energy proxies, a detector-response
state, and a Poisson-derived rate state directly from digitized traces.

## Headline results (revision-4 benchmark, noise-adaptive comparator)

Classical SDO is evaluated with its sparsity constant scaled to its own
noise estimate, `s = clip(30*(12/sigma)^2, 1, 30)`, which removes the
regularization/data-term inconsistency that dominated earlier comparisons.
Per-regime event F1 on the paired test set (512 traces per regime,
Unrolled minus classical):

| Regime          | Classical F1 | Unrolled F1 | Delta   |
|-----------------|--------------|-------------|---------|
| Nominal         | 0.6888       | 0.8714      | +0.1826 |
| Elevated noise  | 0.6361       | 0.7754      | +0.1393 |
| Shape mismatch  | 0.8526       | 0.8484      | -0.0043 |
| Severe pile-up  | 0.6907       | 0.4456      | -0.2451 |
| **Macro**       | **0.7171**   | **0.7352**  | **+0.0181** |

The +0.0181 macro difference is the near-cancellation of two large wins, one
tie, and one large loss; the severe pile-up deficit traces to the training
mixture (moderate pile-up only) rather than to the architecture.

Dictionary decomposition (EXP-20): perturbing the true detector response away
from the fixed analytic template bank collapses a fixed-dictionary untrained
ISTA from 0.9492 to 0.1603 detection average precision while an oracle
variant given the true response retains 0.8903; the learned estimator falls
alongside the fixed-dictionary solver (0.9478 to 0.1514) because its
trace-global response refinement saturates near its initialization
(recovered kappa ~= 3.10 across true 2.60-6.20).

Where each method is stronger (the division of labour the EUSIPCO 2027 paper
draws from these results): the unrolled estimator owns the regimes its training
covered — nominal and elevated noise — and owns latency; the classical solver
owns severe pile-up and response mismatch beyond the network's projection box
Theta, where it degrades far less than the network; the two tie under shape
mismatch. On the same v4 test corpus the benchmark's common timer (method core
only, input/output and matching excluded) gives a nominal-regime median of about
170 ms per trace for classical SDO (two independent runs agree to about 1%), two
orders of magnitude above the unrolled estimator's 1.32 ms forward pass measured
by the interleaved harness of EXP-20. The unrolled arm's own time under the
common timer is not stable across runs (1.2-2.3 ms), so no ratio is quoted from
it. Source:
`code/results/controlled_benchmark_v4/confirmation_seed_9780000000/evaluation_summary.json`.

Median per-trace forward latency (interleaved harness, one thread):
unrolled 7-layer 1.32 ms; untrained ISTA 0.52 ms (3 iterations) and 1.58 ms
(15 iterations).

**History.** Earlier revision-3 results with a fixed sparsity constant
(macro F1 0.7598 vs 0.5622) are superseded by the noise-adaptive comparator
above; the revision-3 runs, their gate evidence, and the corrective timing
audit are retained unchanged under `code/results/controlled_benchmark_v3/`
for provenance.

## Layout

- `code/` — source (`sdo_unroll/`), benchmark and analysis scripts, 34-test
  suite, the exported seven-layer model
  (`code/results/controlled_benchmark_v2/model/unrolled_sdo_v2_parameters.json`),
  and archived results including the revision-4 confirmation corpus
  (`code/results/controlled_benchmark_v4/confirmation_seed_9780000000/`).
- `data/` — standalone synthetic allowlist: frozen v2/v3 benchmark inputs and
  a deterministic simulator-generated Cs-137 corpus (simulator truth only —
  **not** a measured acquisition).
- `experiments/` — the audited experiment scripts (EXP-14, EXP-16, EXP-17,
  EXP-19, EXP-20) with reference outputs (`*.reference.json`). Each script
  regenerates its data deterministically from seeds; paths resolve relative
  to the repository root, so they run from a fresh clone.
- `README.txt`, `VERIFICATION_REPORT.json`, `SHA256SUMS.txt` — release notes
  and integrity records.

Measured acquisitions, measured-derived artifacts, and the historical
reference-SDO source are deliberately excluded pending redistribution rights.
The classical-SDO arms therefore expect co-authors to drop the original
solver at `code/reference_sdo/sdo.py` (see
`code/reference_sdo/README_PLACEMENT.txt`); EXP-17 and all shipped results
work without it.

## Setup

```bash
python -m venv .venv && . .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r code/requirements.txt              # or requirements-inference.txt (no torch)
cd code && python -m pytest tests/ -q             # 34 tests, ~10 s
```

## Reproducing the reported numbers

Everything below is deterministic (seeded); expect float agreement to
reference values at ~1e-9 or better on the same numpy/scipy generation, and
to the printed 4-decimal precision across platforms.

1. **Per-regime comparison table** (journal Table "adaptive recovery";
   conference Table I), ~11 min:

   ```bash
   cd code
   python scripts/controlled_benchmark_v4.py \
     --model-json results/controlled_benchmark_v2/model/unrolled_sdo_v2_parameters.json \
     --output-dir results/controlled_benchmark_v4/rerun \
     --seed 9780000000 --validation-per-regime 256 --test-per-regime 512 \
     --length 256 --sample-rate-hz 1000000 --signal-scale-adc 200 \
     --energy-kev-per-adc 0.089 --threshold-grid-size 96 \
     --minimum-distance 1 --tolerance 5 --runtime-repeats 1
   ```

   Compare `rerun/evaluation_summary.json` with the shipped
   `results/controlled_benchmark_v4/confirmation_seed_9780000000/evaluation_summary.json`.

2. **Dictionary-mismatch sweep** (conference Fig. 1, Fig. 2; journal
   dictionary section), ~8 min:

   ```bash
   python experiments/EXP-20/exp20_dictionary_mismatch.py
   diff <(python -m json.tool experiments/EXP-20/metrics.json) \
        <(python -m json.tool experiments/EXP-20/metrics.reference.json)
   ```

3. **Fresh-data untrained-vs-unrolled comparison** (macro AP 0.7375 vs
   0.7433), ~30 min:

   ```bash
   python experiments/EXP-19/exp19_terminal_confirmation.py
   ```

4. **Threshold-grid exactness analysis** over the shipped corpus:

   ```bash
   python experiments/EXP-17/exp17_all_arms_ctp1.py
   ```

The conference paper's LaTeX pulls every empirical number from these outputs
through a generated macro file; no number is typed by hand.

5. Conference-paper audit numbers (EUSIPCO 2027 paper: Table I bootstrap
   intervals and the classical solver's refined-response statistics), from the
   shipped v4 corpus, seconds each:

   ```bash
   python experiments/conference_audit/bootstrap_f1_ci.py
   python experiments/conference_audit/classical_theta_stats.py
   ```

## Rights and licensing

All shipped data are synthetic simulator output (`data/*/metadata.json`
declares `is_measured_data: false`). New code is released under the terms in
`code/LICENSE_NEW_CODE.txt`.
