The classical-SDO arms load the original reference SDO implementation from
this directory (sdo.py). That historical source is not redistributed in this
repository pending rights clearance, so sdo.py is intentionally absent and
gitignored.

Co-authors: place your copy of the original solver here as

    code/reference_sdo/sdo.py

and every classical-SDO arm (controlled_benchmark_v4.py, EXP-19, EXP-20)
runs. Without it, the learned and untrained arms still run, and all classical
predictions and results are already shipped under
code/results/controlled_benchmark_v4/confirmation_seed_9780000000/
(EXP-17 analyzes those shipped predictions directly and needs no sdo.py).
