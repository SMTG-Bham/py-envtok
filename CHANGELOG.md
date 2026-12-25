# Changelog

## Unreleased

## 1.5.0 — 2026-12-25

EnvTok can now choose the support threshold for your dataset, for periodic
structures and for molecules. Say how many atoms you can afford, and it keeps as
much chemical detail as fits.

- Choose the periodic support threshold automatically with
  `coverage.min_structure_support: auto`, `--min-support auto` or `envtok tune`.
  Give an `atom_budget` or `atom_fraction` to keep the most distinct tokens that
  fit. EnvTok tries every threshold that gives a different selection, following
  the proofs in [py-envtok-lean](https://github.com/LouieSlocombe/py-envtok-lean).
  The default threshold is still 100.
  [Tuning rules](docs/specification.md#21-automatic-threshold)
- Choose the molecular support threshold the same way with
  `hierarchy.min_source_support: auto`. With an atom budget, EnvTok takes the
  smallest threshold whose chemical core meets every requirement. The default
  is still 20, and saved runs remain readable.
  [Molecular rules](docs/molecular.md#choose-the-support-threshold)
- `tune_support` offers the periodic choice in Python. `pick_by_loss` chooses a
  threshold from the held-out losses of trained models.
- Presence repair finds each structure with a lazy heap, which speeds up
  selection at high thresholds. Selections do not change.
- Fixed molecular runs that stopped with `conflicting lineage for token` when
  an interatomic distance lay about 1e-10 bin widths below a bin edge.
  Coarser distance bins of fallback tokens now merge the finest bins instead of
  rounding the distance again. Only distances that close to an edge can change
  token.
- Fixed RDKit bond perception (`allow_validated_perception: true`) giving a
  molecule different tokens when its atoms were listed in another order. This
  affected molecules with several resonance structures, such as nitro groups,
  carboxylates and azides. Some nitroaromatics also fell back to distance
  tokens in some orders. EnvTok now orders atoms by their bonds before calling
  RDKit, and leaves out R/S and E/Z labels that rest only on the resonance
  structure drawn. Tokens from supplied graphs do not change.
- `molecular_v1.10` rebuilds cached features. Saved runs remain readable.
- `SiteToken.from_key` rejects moments and bins that are negative, signed,
  zero-padded or contain spaces, as it already did for charges. It also rejects
  empty neighbour symbols. Every key that EnvTok writes still parses.
- Periodic pruning visits each record once instead of repeating a pass that
  could never remove anything, and molecular hierarchy fitting tests rare
  classes once. Selections do not change.

## 1.4.0 — 2026-12-18

- Configure the HDF5 reader and writer for periodic and molecular datasets.
  Before reading or exporting HDF5, set `ENVTOK_HDF5_CODEC` to the importable
  Python module for your dataset. EnvTok checks the module's interface and
  reports configuration errors before processing frames.
  [HDF5 setup and label mapping](README.md#hdf5-exchange)
- Compare the [periodic quick start](examples/quickstart/README.md) with
  three random subsets at the same atom ceiling. The
  [molecular guide](docs/molecular.md) walks through a 25% budget and shows
  how to check missing targets and geometry coverage. Expand the detailed
  sections for configuration, benchmarks and reproduction steps.

## 1.3.0 — 2026-12-15

On the 1,024-structure OMat24 sample, eight-worker tokenisation took 12.57 s
after the second round of optimisations, down from 25.18 s after the first.
All four output tables matched byte for byte at the same partition size.
The median repeat run on 512 OMol25 records fell from 1.546 s to 0.875 s.
[Periodic benchmarks](docs/periodic-plan.md#plane-search-and-voronoi-results)
· [Molecular benchmarks](docs/molecular.md#feature-cache-and-target-tables)

### Periodic tokenisation and input checks

- Staged compressed XYZ inputs with `checksum: full` recheck the content
  once per pass, even when a replacement preserves all file timestamps.
  Individual reads reuse the verified copy. (#35)
- Seed ChemEnv fallback permutations per record, neighbour set and model on
  verified pymatgen versions. This replaces the ineffective global NumPy
  seed and invalidates older periodic geometry caches. (#37)
- Limit ChemEnv symmetry measures to sets read by the two cutoff strategies.
  A separate pymatgen source check restores full scoring on a mismatch or
  unavailable source. Hint searches also use full scoring. (#36)
- Isolate warnings raised by garbage collection during periodic geometry
  analysis without forcing a full collection before every structure. (#38)
- Choose between distinct default and extended neighbour sets before fitting
  the polyhedron, preserving the prominence test and fallback events. (#39)
- Add 128 OMat24 test structures with distinct parents and compare full and
  restricted scoring in CI. [Timings and equivalence](docs/periodic-plan.md#chemenv-timing-and-equivalence)
- Reuse cross products during plane construction, score consecutive planes
  in bounded batches, and visit only central Voronoi ridges. Keep the
  independent prominence search for the extended cutoff. (#41, #42, #43, #44)
- Reuse the winning symmetry measure and build the requested neighbour
  condition for verified light strategies. Recover the original neighbour
  index before a random fit. (#45, #46)
- Document [worker and batch tuning](docs/periodic-plan.md#choosing-workers-and-batch-size)
  with OMat24 timings. (#47)

### Molecular selection

- Resume molecular selections from verified candidate metadata and skip
  distance searches for environments that are their own witnesses. (#48, #49)

## 1.2.0 — 2026-12-15

- Read indexed structures with the `hdf5` extra and a compatible codec.
  Use `source.adapter: hdf5` or `Corpus.from_hdf5` for periodic data and
  `iter_extxyz` for molecular `.h5` files. The reader retrieves configurations
  in selection order without scanning earlier frames.
- Export periodic subsets with `output.format: hdf5` or `--format hdf5`.
  Molecular exports choose HDF5 from an `.h5` or `.hdf5` suffix or
  `--format hdf5`. ASE constraints cannot be stored and stop the export.
- Extended XYZ exports from HDF5 sources write mirrored energy, forces and
  stress once.
- Selection passes Fermi targets, raw and midpoint columns, band edges and
  provenance through between HDF5 and extended XYZ unchanged. An explicit
  0 eV and an absent target stay distinct, and per-atom arrays stay with their
  frame after reordering. [HDF5 exchange](README.md#hdf5-exchange)

## 1.1.1 — 2026-12-11

- Clarified what the selection audit verifies and how to interpret its
  results in the README, workflow guides and package description.
- Updated CLI help for input inspection, support thresholds and atom budgets.
- Refreshed the dependency lockfile, pre-commit hooks and CI tooling.

## 1.1.0 — 2026-12-01

- Molecular preparation now keeps compact candidate metadata. Featurisation
  rereads frames in bounded batches and temporarily stages compressed inputs
  on disk. Use `prepare()` for the ingestion report or `ingest()` for full records.
- New molecular targets store prototype descriptor row IDs. Reading a class's
  vectors reconstructs its float64 values from the matching feature cache.
  Older vector and JSON target formats remain readable.
- On 100,000 synthetic records with two workers, peak parent anonymous memory
  through selection fell from 2,267 to 1,208 MiB. Selected IDs and exports
  matched byte for byte. [Scale measurements](docs/molecular.md#scale-measurements)

## 1.0.0 — 2026-11-27

First stable release of the periodic Python API and CLI, qualified on standard
CPython 3.11–3.14 on Linux.

- Select whole structures by atom cost and independently audit fitted classes
  and presence signatures on the eligible training split.
- Read ASE iterables, extended XYZ, ASE databases and native OMat24 ASE-LMDB
  (the `omat24` extra). Export original geometries and stored labels.
- Resume or shard tokenisation, reuse the index for threshold sweeps, protect
  metadata strata and optionally include net charge in site tokens.
- The experimental `molecular` extra adds state-aware graph tokens, SOAP
  descriptors, hard atom budgets and an audit of unmet targets.

Uninstall older wheels distributed as `envtok` before installing `py-envtok`
in the same environment. Both provide the `envtok` import and command.

## 0.1.0a5 — 2026-11-27

Renamed the distribution to `py-envtok`. The import and CLI remain `envtok`.

## 0.1.0a4 — 2026-11-27

- Molecular workers share a signature table per batch and send integer token
  references. The parent retains a 16-byte collision-check digest per token.
  Saved features retain their format.
- Molecular deduplication computes each exact identity once and compares labels
  only for matching identities.

## 0.1.0a3 — 2026-11-27

- Added molecular `execution.memory_budget` to check resident memory plus the
  estimated remaining working set before featurisation. Worker and budget
  settings are excluded from run fingerprints.
- `DescriptorPool` supports array-backed geometry fitting and distance audits.
  New `molecular_v1.7` runs use digest-checked Parquet and NumPy files.
  Signatures are shared and loaded on demand. Earlier runs remain readable.
- Selection and audit retain compact metadata after featurisation. Export
  rereads selected frames. Saved runs can reuse verified split assignments.
  Hierarchy fitting avoids per-token record sets and workers queue at most
  twice the worker count in batches of up to 64 records.
- On 29,696 perturbed OMol records with four workers, peak anonymous memory
  fell from 4,569 to 1,991 MiB, targets from 1,272 to 222 MiB and feature
  metadata from 441 to 37 MiB. Selections and coverage reports matched.
- Batched ChemEnv scoring accelerated periodic tokenisation on the bundled
  OMat24 sample by about 1.5× with one worker and 1.3–1.4× with four. A source
  digest and a runtime equality check gate the optimisation.
- Fixed molecular constraint preservation in deduplication and export, tensor
  shapes on XYZ reads, and restart handling for interrupted feature caches.
- Fixed custom arrays in periodic database exports, saved IDs in stratified
  audits and report regeneration overwriting selection artifacts. Partition
  cleanup protects active shard writes. Staged compressed XYZ reuse respects
  the configured checksum.

## 0.1.0a2 — 2026-11-24

- Fixed RDKit graph perception for coordinates below 1e-4 in magnitude by
  writing decimal coordinates positionally. `molecular_v1.4` invalidated the
  affected `molecular_v1.3` caches.
- Added lazy-heap molecular selection, faster geometry fitting, distance audits
  and token construction. `algorithm="transparent"` retains the rescanning
  selector for comparison.
- Added local featurisation workers and native thread limits. `molecular_v1.5`
  stores descriptors in one memory-mapped array and shares token signatures.
  Fresh runs rebuild earlier features. Saved runs can still read the NPZ format.
- Selection and export verify the full source hash. Other stages reuse a
  verified file signature where possible. A full run audits once before export.

## 0.1.0a1 — 2026-11-24

Initial alpha with reference-compatible periodic tokens, support-based
coarsening, atom-cost cover selection, protected strata, net-charge tokens
and independent audits. Included original-record export, resumable caches,
bounded workers, sharded tokenisation and external aggregation.

The experimental molecular workflow added state-aware representations,
deduplication and hard budgets with reported deficits. Golden fixtures,
bundled samples and installed wheel/sdist checks exercised the workflows.
