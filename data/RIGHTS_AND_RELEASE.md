# Rights and release boundary

## Classification

| Material | Classification | Current release decision |
|---|---|---|
| cs137 simulator outputs and truth | synthetic_publication_candidate | Hold until authors select a license |
| controlled_benchmark_v2 contract and frozen inputs | synthetic_publication_candidate | Frozen; hold until authors select a license |
| controlled_benchmark_v3 contract and frozen validation/test inputs | synthetic_publication_candidate | Frozen; hold until authors select a license |
| measured detector NPZ | restricted_local_only | Exclude from every public/editor archive |
| measured provenance text/index | restricted_context | Excluded by the release allowlist |

No DOI, public license, or redistribution grant has been verified for this data
package. A checksum proves identity, not permission to distribute.

## Mandatory author gates

Before public deposit or journal upload, the authors must:

1. Confirm ownership and redistribution rights for each allowlisted item.
2. Select and record an explicit license for the synthetic simulator, generated
   arrays, schemas, and scripts.
3. Confirm that the measured waveform is absent from the archive at both file
   and nested-archive level.
4. Decide whether measured provenance text may be quoted publicly; it is
   excluded by default.
5. Preserve both frozen controlled-benchmark configs, the shared generator,
   input manifests, seeds, protocol/source bindings, and hashes; any change
   requires a separately versioned benchmark.
6. Deposit only the resulting allowlisted archive and record its final DOI and
   SHA-256 hash in the manuscript and submission checklist.

## Safe archive rule

Use scripts/data_package.py build-release. Do not archive the directory with a
generic recursive zip command. The builder reads RELEASE_ALLOWLIST.txt, checks
MANIFEST.json, rejects restricted classifications, and writes deterministic ZIP
metadata. The controlled-benchmark inputs are allowlisted because their protocol
is frozen and every generated-file hash is incorporated into its input manifest
and the root package manifest.
The v3 release entries reference the already allowlisted v2 deployment NPZ;
the file is included once only.
