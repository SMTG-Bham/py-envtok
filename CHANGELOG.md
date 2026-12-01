# Changelog

## Unreleased

## 1.1.0 — 2026-12-01

### Experimental molecular workflow

- New molecular runs store geometry prototypes as descriptor row IDs and
  reconstruct each class's float64 vectors on access. Older vector and JSON
  target formats remain readable, and compatible feature caches are reused.
- Molecular preparation retains compact candidate metadata. Featurisation
  rereads candidates in bounded batches, with temporary disk staging for
  compressed sources. Python callers can use `prepare()` for the ingestion
  report and `ingest()` for the full prepared records.
- On 100,000 synthetic records with two workers, peak parent memory through
  selection fell from 2,267 MiB to 1,208 MiB. Selection and export outputs
  matched byte for byte. The scaling measurements cover engineering
  performance. Downstream model accuracy requires separate held-out evaluation.
  See the [molecular benchmarks](docs/molecular.md#scale-measurements).

## 1.0.0 — 2026-11-27

First stable release of the documented periodic workflow. Install it as
`py-envtok` and use `envtok` for both the Python import and the command line.

### Periodic workflow

- Fit coverage classes to local-environment tokens and select whole structures
  by atom cost. Audit the selected IDs against the fitted classes and configured
  presence constraints in the eligible training pool.
- Read ASE iterables, extended XYZ, and ASE databases. The `omat24` extra adds
  OMat24 ASE-LMDB support. Export selected structures with their original
  geometry and stored labels.
- Resume tokenisation, distribute shards across workers, and sweep support
  thresholds without rebuilding the token cache. Fit coverage separately within
  metadata strata or opt into net-charge tokens.

### Experimental molecular workflow

- The optional `molecular` extra provides RDKit and DScribe for the
  `molecular_v1` workflow. It combines state-aware graph tokens and SOAP geometry
  and supports hard atom budgets. A budgeted run can report unmet constraints in
  its coverage audit.

### Support and upgrade

- Standard CPython 3.11–3.14 on Linux is the qualification scope. Use held-out
  model errors to assess training accuracy separately from coverage and
  compression results.
- Uninstall GitHub wheels distributed as `envtok` before installing `py-envtok`
  into the same environment. Existing `py-envtok` installations can upgrade
  directly.

## 0.1.0a5 — 2026-11-27

### Changed

- The distribution name changed to `py-envtok` in preparation for PyPI
  publication. The public Python import and CLI are both `envtok`.

## 0.1.0a4 — 2026-11-27

### Changed

- Streaming molecular featurisation retains a 16-byte collision-check digest
  per token. Worker batches share a signature table and encode token references
  as integers. Saved features and per-record signatures retain their format.
- Molecular preparation computes each eligible record's exact identity once.
  Only records with matching identities need entries in the label comparison
  table used for deduplication.

## 0.1.0a3 — 2026-11-27

### Added

- Molecular `execution.memory_budget`. Before featurisation, the pipeline adds
  its resident memory, which includes the loaded records, to
  `estimate_molecular_bytes` for the remaining stages, and refuses to continue
  above the budget. The budget does not change run fingerprints.
- `geometry.DescriptorPool` lets `build_geometry_regions` and
  `nearest_selected_distances` take descriptors as arrays, such as the
  memory-mapped cache, with results identical to the per-atom mapping.

### Changed

- Molecular selection and audit keep compact candidate metadata after
  featurisation. Export reads selected frames from the source. Saved runs can
  audit and export using verified split assignments without loading the full
  record pool into memory.
- Molecular feature caches and run targets are stored as Parquet tables and
  NumPy arrays, indexed by small `features.json` and `targets.json` manifests
  that record each file's digest. Token strings are stored once and shared when
  loaded, signatures are read only when looked up, and audits read only the
  tables they need. `targets.json` no longer repeats the token signatures,
  which stay in the feature cache. New runs use `molecular_v1.7`. Saved runs
  from earlier molecular implementations can still load, audit and export.
- Periodic tokenisation scores ChemEnv's candidate neighbour orderings in
  batches rather than one pymatgen call each, with bit-identical symmetry
  measures. On the bundled OMat24 sample it is about 1.5 times faster on one
  worker and 1.3–1.4 times with four. The batched finder is used only with the
  pymatgen code it was checked against, and only if a start-up comparison with
  pymatgen on the running machine's BLAS matches exactly; otherwise pymatgen's
  own finder runs.
- Molecular hierarchy fitting counts token support without a set per token,
  and parallel featurisation keeps at most `2 * workers` batches of at most 64
  records waiting to be written, rather than every finished batch. Selections
  and features are unchanged.
- On 29,696 perturbed OMol records with 4 workers, peak anonymous memory fell
  from 4,569 to 1,991 MiB, the frozen targets from 1,272 to 222 MiB and the
  feature metadata from 441 to 37 MiB, with byte-identical selections,
  coverage reports and selected manifests. Before the record-lifetime change,
  a 100,050-record run peaked at
  5,376 MiB, of which 2,650 MiB was the loaded records. See the
  [molecular guide](docs/molecular.md#scale-measurements).

### Fixed

- Molecular deduplication and export preserve atomic movement constraints.
  Molecular extended XYZ reads also restore per-atom tensor shapes in ASE
  calculator results. Interrupted feature builds resume from the cache commit
  marker.
- Periodic database exports preserve custom atom arrays. Stratified audits
  use the saved selected IDs for each stratum, and regenerating reports
  preserves selection artifacts.
- Partition cleanup protects in-flight shard writes. Staged compressed XYZ
  inputs use the configured source checksum when determining cache reuse.

The molecular workflow remains experimental. Fresh runs still hold full
records through featurisation. The scale benchmarks measure engineering
performance on sample pools and do not establish downstream model accuracy.

## 0.1.0a2 — 2026-11-24

### Fixed

- Molecular graph perception no longer falls back for molecules with a nonzero
  coordinate smaller than 1e-4 in magnitude. Such coordinates were written to
  RDKit in exponent notation, which its XYZ reader rejects, so perception
  silently reported `fallback_perception_unsupported`. Coordinates are now
  written positionally and parse to the same values; other coordinates keep
  their previous text. The molecular implementation version is now
  `molecular_v1.4`, so runs and feature caches from `molecular_v1.3` are not
  reused.

### Changed

- Molecular selection, geometry regions, the nearest-selected audit and token
  construction are faster and use less memory, with identical selections and
  tokens. Selection uses lazy-heap greedy stages that score only each
  component's own targets; the previous rescanning loops remain available as
  `select_candidates(..., algorithm="transparent")`. `build_tools/benchmark_molecular.py`
  measures how the stages scale.
- Molecular featurisation can run in local worker processes with
  `execution.workers` and `execution.threads_per_worker`; worker settings do not
  change run fingerprints.
- The molecular feature cache now stores descriptors in one memory-mapped
  `descriptors.npy` instead of a compressed `descriptors.npz` with one member
  per record, and `features.json` stores each signature once. The molecular
  implementation version is now `molecular_v1.5`, so new runs recompute
  `molecular_v1.4` feature caches; saved older runs still load their
  `descriptors.npz` for auditing and export.
- Molecular stages no longer re-hash the whole source on every call. `select()`
  and `export()` hash it in full; other stages re-hash it only when its stat
  signature changes, as described in the [molecular guide](docs/molecular.md).
  `run()` audits the selection once instead of again before exporting.

## 0.1.0a1 — 2026-11-24

Initial alpha release. Public APIs and saved-run formats may change in later
versions; keep the source data and resolved configuration needed to rerun a job.

### Included

- Reference-compatible local-environment tokens, support-based coarsening,
  whole-structure selection and independent class/presence coverage audits.
- ASE iterable, extended XYZ, ASE database and optional OMat24 ASE-LMDB inputs;
  original structure and label preservation on export.
- Resumable token caches, bounded local workers, external token aggregation,
  sharded tokenisation, selection reports and a Python API and CLI.
- Optional net-charge tokens and protected metadata strata.
- Experimental `molecular_v1` workflow with explicit charge/spin state, graph
  and SOAP representations, conservative deduplication, hard atom budgets and
  reports of unmet constraints.
- Reference golden fixtures, bundled periodic and molecular engineering
  samples, and isolated wheel/sdist end-to-end qualification.

### Supported scope and known limits

- Standard CPython 3.11–3.14 on Linux are the CI qualification targets. Python 3.15,
  free-threaded builds and other operating systems are unqualified.
- Coverage is defined over fitted classes and presence constraints in the
  eligible training pool. It does not imply complete full-token coverage,
  preserved sampling distributions or equivalent model accuracy.
- Periodic selection supports coverage mode with atom cost; periodic hard
  budgets are not implemented.
- Molecular selection is an experimental serial, in-memory workflow. A hard
  budget can leave constraints unmet; inspect the audit before using the subset.
- Small bundled experiments establish workflow correctness. Molecular model
  accuracy remains unvalidated, and the bundled periodic development data is
  unsuitable for its small accuracy model. No general compression ratio,
  million-record throughput or scientific accuracy claim is made.

See the [usage guide](README.md), [molecular contracts](docs/molecular.md) and
[release procedure](docs/releasing.md).
