# Controlled SDO versus Unrolled-SDO benchmark — revision-3 frozen design record

Status: **FROZEN; no revision-3 validation or test input has been generated**  
Protocol date: 2026-07-12  
Revision-3 generator base seed: 9680000000  
Revision-3 validation regime-0 seed: 9680010000  
Revision-3 test regime-0 seed: 9680020000  
Paired-bootstrap seed: 9683000000

## Purpose and revision history

This is a prospective confirmation of the narrow claim that the selected
seven-layer Unrolled-SDO has higher four-regime macro event F1 than the
preserved classical hybrid SDO under one controlled harness.  It does not test
or claim superiority in every regime, on every spectrum, or on measured event
truth.

Revision 2 remains an immutable failed confirmation.  It passed the macro-F1,
rate, controlled-speed, and long-trace deployment gates, but its threshold
chosen at maximum nominal-validation F1 was overly conservative and collapsed
severe-pile-up recall.  A clearly post-hoc v2 diagnostic showed that a lower
threshold within 0.02 absolute F1 of the nominal-validation maximum materially
improved pile-up recovery.  That diagnostic does not alter or rescue v2.

Revision 3 changes only the prospective threshold-selection rule and uses an
entirely unused validation/test seed namespace.  The model, training outcome,
inference, classical solver, regimes, matcher, metrics, timing boundary, and
all numerical performance gates are unchanged.  A one-trace smoke test used
base seed 9580000000; that entire namespace was discarded before this record
was frozen.  No trace from the 9680000000 namespace has been generated or
inspected.

## Frozen model and algorithms

The deployment model has seven learned layers and trace-global Gamma-shape
updates in layers 1, 3, and 7.  Training used the pre-existing mixed synthetic
training option and seed 20260725.  The event score is the nonnegative sparse
coefficient output.  The calibrated rate head divides the baseline-subtracted
waveform integral by the frozen training-mixture mean event area
(36.63483146067415 scaled samples); the raw occurrence-derived rate remains a
separate mandatory endpoint.

- deployment model json: `3adac93a0bfc72d2b771beb205cb51c815d671f2c76e68d9c24c78b51b4f8ddd`
- classical reference SDO: `29de9f43bf37eab26bf677a8a1aa8fb5c1d465b4afc0848ec54500e9a13017c1`
- Unrolled NumPy inference: `115d107bb6c286ba5fceb0cd67c66023b36c4a247c1944cb6c1746db288e2e61`
- synthetic generator: `67aabf26166e2ed79d50afece28dc1b167293e1580a60ac34166b7db179416c5`
- one-to-one matcher: `d6215e49262bf6ff8ad19dfd470b15c098ff875427db688ddb5cb4f38da5524a`
- shared evaluator: `3a16036d768285eb6dc5d567569cc3e04fafb3f243387997fd22c7c5ea4c532f`
- environment lock: `bae2dcd4209c6300055c0e8d1758c1abcacc4a50aa1cf02a411a240bf70b1302`
- controlled runner: `343fe48a2a528878a35604f07e3569a296e0d5b0667bbca455dca09046018554`
- classical adapter: `6f199cf51784d13bfa2572499fd93762a841f66cf594e2217afcb6a41abe949f`
- standalone input generator: `504789b915d0b1ce867b03c03bd52d7d56fb3e1de2da91d1e059285010570249`
- analysis source: `55a8e017a32e5fdd3437fdf9284c57b36f2988f248495f9c755bbbbb0ad9ec4f`

Any change to a frozen file invalidates this confirmation and requires a new
protocol version and unused seeds.

## Data, threshold, and evaluation contract

- 256 validation and 512 test traces per regime; 256 samples per trace;
  96-sample response; 1 MHz sampling.
- Regimes are nominal, elevated noise, shape mismatch, and severe pile-up,
  with the same generator settings as revision 2.
- Both methods receive the same in-memory float32 signal array for each trace,
  without method-specific denoising, cropping, or test-time calibration.
- For each method, sweep the same 96-candidate grid on nominal validation only.
  Let F1max be the maximum pooled nominal-validation micro-F1.  Retain
  candidates with F1 at least F1max minus 0.02 and precision at least 0.80,
  then choose the lowest threshold.  If none reaches precision 0.80, choose
  the lowest threshold within 0.02 of F1max.  Freeze both thresholds before
  the test generator is called.  Test statistics cannot change any choice.
- Event extraction uses local maxima with minimum distance 1 sample for every
  method.  Matching is maximum-cardinality, minimum-total-distance one-to-one
  assignment with maximum absolute distance 5 samples.
- Energy conversion, preprocessing, rate definitions, and aggregation are
  shared.  Classical SDO uses its frozen robust-noise, raw-ADC, sparsity-30,
  300-iteration support plus 5-by-10 refinement configuration.
- Runtime uses one warm-up plus five measured inference calls on one CPU
  thread.  Common event extraction is timed separately; loading and result
  writing are excluded.
- Short-trace peak-memory gate: **NOT_REQUIRED**.  Memory is measured by a
  separate untimed, hash-bound 500,000-sample deployment probe because tracing
  every short call would contaminate the controlled timing endpoint.

## Unchanged predeclared acceptance gates

1. Four-regime macro-F1(Unrolled) minus macro-F1(classical SDO) is at least
   0.10 and the lower bound of a trace-stratified paired-bootstrap 95% interval
   is above zero.
2. Unrolled F1 is at least 0.88 nominal, 0.78 elevated noise, 0.82 shape
   mismatch, and 0.38 severe pile-up; severe-pile-up recall is at least 0.30.
3. The calibrated rate-head absolute aggregate error is at most 5% in every
   regime.  Threshold-count and raw occurrence-state errors remain mandatory
   descriptive endpoints and cannot substitute for this gate.
4. Controlled short-trace Unrolled inference is at least 20 times faster than
   classical SDO under the common boundary.
5. On eight independently seeded 500,000-sample deployment traces, aggregate
   Unrolled throughput is at least 1.0 MSamples/s and the slowest trace is at
   least 0.90 MSamples/s.  The deployment report must pass all hash checks and
   include an untimed peak-memory probe.
6. The manifest, model/source hashes, threshold rule, inputs, predictions,
   finite-output checks, trace pairing, and protocol settings all verify.

Energy MAPE, reconstruction NMSE, memory magnitude, and comparisons with
matched filtering and nonnegative ISTA are descriptive, not gates.  Every
failed gate must remain visible in the manuscript abstract, Results,
Discussion, and Conclusion.

## Command frozen for the confirmation

    python scripts/controlled_benchmark_v3.py --model-json results/controlled_benchmark_v2/model/unrolled_sdo_v2_parameters.json --output-dir results/controlled_benchmark_v3/confirmation_seed_9680000000 --seed 9680000000 --validation-per-regime 256 --test-per-regime 512 --length 256 --sample-rate-hz 1000000 --signal-scale-adc 200 --energy-kev-per-adc 0.089 --threshold-grid-size 96 --minimum-distance 1 --tolerance 5 --runtime-repeats 5

## Measured-data boundary

This confirmation is synthetic.  The measured-background injection experiment
is semi-synthetic and has its own failed recall gate.  The unlabelled detector
acquisition contains no natural pulse-level truth and cannot establish measured
precision, recall, F1, or energy accuracy.
