Unrolled-SDO reproducibility release, 2026-09-09

Current evidence: revision-4 comparison and the ICASSP 2027 minimum-distance-5
control, with EXP-19 and EXP-20 reference results. See README.md for setup,
exact commands, scientific scope, and the separately supplied classical solver.

Quick start (Python 3.12, repository root):
  python -m pip install -r code/requirements-reproduce.txt
  python reproduce.py --figures

The default reruns learned inference on both complete validation/test corpora
and audits frozen classical results. It does not retrain or rerun classical SDO.
