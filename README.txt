RELEASABLE_reproducibility_code.zip is a synthetic-only, fail-closed release
candidate. Author licensing and repository approval are still required.

Archive layout:
- code/: current new source, scripts, 34-test suite, requirements, exported
  seven-layer model, frozen v3 controlled result/predictions/analysis, and
  hash-bound long-trace deployment report;
- data/: the explicit standalone synthetic allowlist, including v2 and v3
  frozen benchmark inputs and the simulator-generated Cs-137 corpus; and
- README.txt, VERIFICATION_REPORT.json, and SHA256SUMS.txt at archive root.

The included Cs-137 trace is deterministic simulator output with simulator
truth. It is not a measured acquisition, independent measured annotation, or
natural event truth.

The revision-3 result is an OVERALL FAIL (four of six gates passed): nominal
Unrolled-SDO F1 was 0.87685 versus the frozen 0.88000 gate, and the original
run violated its warm-up/thread timing contract. Four-regime
macro-F1 was 0.7598 versus 0.5622 for classical SDO, with difference 0.1976
and 95% paired-bootstrap CI [0.1824, 0.2127]. A separately frozen one-warm-up,
five-repeat, one-thread corrective audit measured 136.39x higher method-core
throughput; it establishes the speed gate but cannot repair the original
integrity failure. Classical SDO remained better in severe pile-up (F1 0.6839
versus 0.4407). Independent long-trace throughput was 1.1779 MSamples/s
aggregate, and the slowest per-trace median was 1.0872 MSamples/s.

Run after extraction:

  cd code
  python -m pytest -q -p no:cacheprovider
  cd ..\data
  python scripts\data_package.py verify --deep
  python scripts\data_package.py verify-run-inputs ..\code\results\controlled_benchmark_v3\confirmation_seed_9680000000\inputs

Expected results are 34 passing tests, DATA_PACKAGE_VERIFICATION: PASS, and
V3_RUN_INPUT_IDENTITY: PASS.
Byte-exact --deep regeneration is scoped to the original Windows build
environment; see the release revision note at the end of this file. SHA256SUMS.txt covers every other file entry.
VERIFICATION_REPORT.json records the clean extraction, CRC/path/duplicate/hash
scans, local analyzer confirmation, and exclusion scan used to build this ZIP.

The historical reference-SDO source is deliberately excluded because no
redistribution license has been verified. Consequently, a complete classical
rerun is rights-gated. Supply the cleared source separately at
code/reference_sdo/sdo.py only if authorized; its required SHA-256 is
29de9f43bf37eab26bf677a8a1aa8fb5c1d465b4afc0848ec54500e9a13017c1.
The frozen classical predictions, thresholds, timing records, per-trace rows,
artifact manifest, and independent analysis remain included and checksum-
auditable without redistributing that source.

Excluded material includes all measured waveform arrays, measured-injection
artifacts and measured-derived visuals, rights-gated legacy locked-evaluation
predictions/derivatives, reference_sdo/, internal graphical abstracts and their
provenance, obsolete prediction trees, caches, bytecode, temporary directories,
and build products. Minimal older synthetic checkpoint/input fixtures are kept
only because two current regression tests require them; they are not promoted
as revision-3 evidence. The safe data release contains no measured arrays. A
checksum proves identity, not redistribution permission.

Release revision 2026-07-31

- The superseded internal verifier (code/scripts/verify_packaged_artifacts.py)
  was removed from this release. It validated an earlier, superseded evidence
  chain whose run directories are intentionally not part of this archive, so
  it could only fail here. results/CANONICAL_RUN_REGISTRY.json is retained
  because a regression test reads it.
- Platform scope for byte-exact checks: "data_package.py verify --deep"
  regenerates the corpus and compares NPZ files byte-for-byte. Byte identity
  holds on the original Windows build environment. On other platforms
  (verified on Linux), every contained array regenerates with zero numerical
  difference, but the NPZ container bytes can differ, so the byte-for-byte
  step may report FAIL. "verify-run-inputs", SHA256SUMS.txt, and the 34-test
  suite are platform-independent and remain the cross-platform acceptance
  checks.
- SHA256SUMS.txt and VERIFICATION_REPORT.json were updated for this revision.
