# ICASSP / EUSIPCO conference evidence

Run `python reproduce.py --figures` from the repository root. This recomputes
the paired F1 bootstrap, classical response statistics, and every numerical
macro in the current ICASSP paper. It compares the generated values with
`f1_bootstrap.json`, `classical_theta.json`, and `numbers.reference.tex`.

`make_conf_figures.py` regenerates the mismatch-sweep PDF and its two plotted
data CSVs from EXP-20 reference results. `--with-recovered-shape` additionally
renders the response-recovery figure used by the longer conference variant.

All scripts write beneath `reproduction_runs/conference/` when invoked alone.
The unified runner supplies a fresh output directory through `SDO_OUTPUT_DIR`.
The frozen reference files are never used as output destinations.

`v4_run2_evaluation_summary.reference.json` retains the independent timing run
used for the paper's timing range. Timing numbers are archival measurements;
replotting or extracting them is not a new timing experiment.
