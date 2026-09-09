Classical-SDO source required for full solver reruns
=====================================================

The default `python reproduce.py` needs no historical solver. Full paired
benchmarks and EXP-19/EXP-20 require the byte-preserved source used by the paper.

Obtain the original sdo.py from a co-author with permission to share it, then
place it at code/reference_sdo/sdo.py. Do not use a different implementation.
The exact source SHA-256 recorded in both v4 run metadata files is:

29de9f43bf37eab26bf677a8a1aa8fb5c1d465b4afc0848ec54500e9a13017c1

The full-benchmarks runner verifies this identity before starting. Preserve
the source's original bytes and line endings. Hash mismatch is an error.

The historical source is excluded from Git pending redistribution clearance.
It is not licensed by code/LICENSE_NEW_CODE.txt. No measured data are required
for these synthetic benchmark calls. Do not run the solver's legacy main()
workflow; use the shipped classical adapter through reproduce.py.
