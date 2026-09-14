Unrolled-SDO reproducibility release, 2026-09-09

Current evidence: revision-4 comparison and the ICASSP 2027 minimum-distance-5
control, with EXP-19 and EXP-20 reference results. See README.md for setup,
exact commands, scientific scope, and the separately supplied classical solver.

Quick start (Python 3.12, repository root):
  python -m pip install -r code/requirements-reproduce.txt
  python reproduce.py --figures

The default reruns learned inference on both complete validation/test corpora
and audits frozen classical results. It does not retrain or rerun classical SDO.

2026-09-14 additions (ICASSP 2027 revision after the co-author meeting):
  code/scripts/train.py            --training-regimes extreme trains on the four benchmark test conditions (fresh draws)
  code/results/development_v2/extreme_l7_original_loss_seed_20260725/   that checkpoint (export, deployment file, metadata)
  code/results/controlled_benchmark_v4/extreme_train_seed_9780000000/   its four-regime benchmark on the primary run's traces
  experiments/EXP-20/exp20_dictionary_mismatch.py --direction {line,kappa,beta}   two further sweep directions;
  experiments/EXP-20/metrics_{kappa,beta}.reference.json                 their reference results
