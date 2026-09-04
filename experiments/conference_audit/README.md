# Conference-paper audit scripts (EUSIPCO 2027)

Two read-only analyses of the shipped v4 corpus that back numbers printed in the
conference paper. Both are deterministic and write a JSON file next to the script.

- `bootstrap_f1_ci.py` — trace-level paired bootstrap of the Table I F1 cells
  (2000 resamples, seed 20260904): per-cell 95% intervals and the paired ΔF1
  intervals. Also asserts that the point P/R/F1 recomputed from
  `predicted_events.csv` equal `evaluation_summary.json`.
- `classical_theta_stats.py` — per-regime mean/median of the classical solver's
  per-trace refined (κ, β) on the test split, from `trace_metrics.csv`.

Run from anywhere:

```bash
python experiments/conference_audit/bootstrap_f1_ci.py
python experiments/conference_audit/classical_theta_stats.py
```
