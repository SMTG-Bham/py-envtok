# Experimental finite-molecule profile

`molecular_v1` selects whole finite molecules. Its chemical targets distinguish
charge, spin multiplicity, electronic state and reference method. You can run
an unrestricted cover or set an atom ceiling. Both report the mandatory targets
achieved and the geometry regions represented by the selected molecules.

## Run the engineering example

From the repository root, run the [bundled configuration](https://github.com/SMTG-Bham/py-envtok/blob/main/examples/molecular/config.yaml)
on 22 synthetic molecular configurations. The fixture includes known charge
and multiplicity, supplied graphs, distortions and a water-dimer separation
scan. Its energy and force labels come from a toy function.

```bash
uv run --extra molecular envtok run --config examples/molecular/config.yaml
```

Open the printed directory under `runs/molecular/`. Paths in the YAML resolve
relative to its location. For a base installation use `geometry.backend: radial`
and `chemistry.allow_validated_perception: false`. The radial descriptor
measures element-resolved distances and discards angular information.

## Read a budgeted run

The [OMol25 sample](https://github.com/SMTG-Bham/py-envtok/blob/main/examples/molecular/omol/README.md) contains 29 training
configurations and 650 atoms. Its configuration sets `selection.mode: budget`
and `atom_fraction: 0.25`. A fractional ceiling is rounded down after grouping,
deduplication and training-split assignment. For a fixed ceiling, replace
`atom_fraction` with an integer `atom_budget`. Omit both for `mode: cover`.

```bash
uv run --extra molecular envtok run --config examples/molecular/omol/config.yaml
```

Open `coverage.json` in the printed selection directory.

| Fields | What the sample shows |
|---|---|
| `achieved_cost`, `budget`, `selected_configurations` | 10 whole configurations cost 154 atoms, within the 162-atom ceiling. |
| `complete`, `covered_targets`, `mandatory_targets` | All 15 mandatory targets have the required number of distinct selected witnesses. An incomplete run lists each deficit in `unmet_constraints` and can still exit successfully. |
| `covered_refinement_targets`, `refinement_targets` | The subset represents 80 of 133 modeled geometry regions. These counts are separate from `complete`. |
| `geometry_overflow_environments` | 481 source environments lie outside the fitted prototype radii. This can include sites in selected molecules. |
| `nearest_selected_distances` | The distance audit compares source descriptors to selected environments in the same fitted class. Read `p95` alongside `sample_count` and `missing_class_count`. |

To study geometry resolution at a larger scale, the [512-configuration
example](https://github.com/SMTG-Bham/py-envtok/blob/main/examples/molecular/omol/compression-demo/README.md) compares two
prototype caps on the same source descriptors.

## Data contract

### Configure an extended XYZ source

Set `source.label_namespace` to the reference method. This example reads energy
from frame metadata `E`, forces from the atom array `F`, and charge and spin
from `charge` and `mult`. Save the YAML next to the source.

```yaml
profile: molecular_v1
source:
  path: molecules.extxyz
  dataset: conformers
  revision: v1
  label_namespace: HF/sto-3g
  label_sources:
    energy: info:E
    forces: arrays:F
  label_units:
    energy: Hartree
    forces: Hartree/Bohr
state:
  charge_key: charge
  multiplicity_key: mult
```

The adapter accepts plain and compressed extended XYZ. Defaults read ASE
calculator energies in eV and forces in eV/Å. Use `calc:`, `info:` or `arrays:`
to map other stored labels. A frame's own label namespace overrides the default.

### Use the Python API

To run the same file-backed pipeline as the CLI and reopen its saved selection,
use the directory returned by `run()`.

```python
from envtok.molecular import MolecularPipeline

pipeline = MolecularPipeline("examples/molecular/config.yaml")
directory = pipeline.run()
saved = MolecularPipeline.load_run(directory)
report = saved.audit()
print(report["selected_configurations"], report["achieved_cost"])
```

To inspect training candidates from an ASE iterable in memory, pass the frames
to `from_atoms` and `prepare_records`. Here the iterable comes from the bundled
fixture. The same calls accept frames produced by application code.

```python
from ase.io import iread
from envtok.molecular import from_atoms, prepare_records

frames = iread("examples/molecular/molecules.extxyz")
prepared = prepare_records(from_atoms(frames, label_namespace="synthetic-harmonic-v1"))
print(len(prepared.candidates), len(prepared.exclusions))
```

### State, labels and splits

The protected state is `(label_namespace, total_charge, spin_multiplicity,
electronic_state_id)`. Positive total charge denotes removed electrons.
Multiplicity is the supplied molecular value (2S+1). Map these fields
explicitly when source names differ. Partial charges and site magnetic moments
cannot supply them.

Missing state fields remain unknown and distinct. The electronic state ID is
optional. Set `state.unknown_policy: reject` to exclude missing charge or
multiplicity during ingestion. Strict training export (the default) requires
both. Set `state.strict_training_export: false` to preserve unknowns on export.

Validation rejects malformed coordinates, periodic structures and invalid
states or labels. Mapped energies and forces are normalised to eV and eV/Å
with original units recorded. Export preserves source atom order, positions,
constraints, supported arrays, JSON metadata and stored calculator results.
An unrepresentable XYZ array, such as a string column containing whitespace
or a reserved `pos` or `species` array, fails before the output is replaced.

Official splits take precedence. `split.validation_fraction` creates a grouped
development split within training. Family, trajectory, scan, reaction and
matched-state links include aliases from deduplication. Group uncertainty and
cross-split duplicates are reported. Deduplication compares exact geometry,
species, boundary conditions, state and relevant metadata within each split
and method. Label or graph conflicts keep both records. Only deduplicated
training candidates fit vocabularies, supports and prototypes.

## Supplied graphs and fallback

Prefer an atom-mapped dictionary in `Atoms.info["graph"]`, with
`graph_status: supplied` (the default for a supplied dictionary):

```python
atoms.info["graph"] = {
    "bonds": [[0, 1, "single"], [0, 2, "single"]],
    "formal_charges": [0, 0, 0],
    "radicals": [0, 0, 0],
    "stereochemistry": [None, None, None],
    "aromatic": [False, False, False],
    "rings": [False, False, False],
}
```

Index bonds in original atom order, including explicit hydrogens. Use
`single`, `double`, `triple`, `aromatic` or `1`, `2`, `3`, `1.5`.
An optional fourth entry specifies bond stereochemistry. Atom-indexed lists
must match the atom count. Remap them and the endpoints together when
permuting atoms. Use order-independent stereochemistry such as R/S or E/Z.
Connectivity and bond types can supply ring and aromatic flags. Missing
formal charges and radical counts remain unknown.

Rooted induced subgraphs start at radius two. The package checks token digests
against canonical signatures and reduces radius during coarsening while
protecting state and known central charge/radicals. Missing, malformed or
ambiguous graphs use a separate token channel based on central species,
available charge/radicals, neighbour composition and distance bins. Fallback
tokens can cover only fallback targets.

With the molecular extra installed, `chemistry.allow_validated_perception: true`
enables RDKit perception for singlets with known integral charge and elements
H, B, C, N, O, F, Si, P, S, Cl, Br or I. Perception uses the supplied total
charge. Unsupported states, inferred radicals or failed perception use fallback.

## Geometry and safeguards

DScribe computes one nonperiodic SOAP descriptor per atom with averaging off.
Defaults are a 5 Å cutoff, `n_max=4`, `l_max=4` and `sigma=0.5` Å.
Nonzero vectors are normalised and cached in float32. Specify the species
vocabulary or fit it on training candidates.

Two optional metadata fields protect whole-configuration geometry.

- Supply one string or integer `fragment_ids` entry per atom in `Atoms.info`
  or a per-atom array. Each fragment pair's minimum separation is binned in
  1 Å intervals by default, independently of the local descriptor cutoff.
- Supply `torsions` as, for example,
  `[{"id": "central-bond", "atoms": [0, 1, 2, 3], "symmetry": 1}]`.
  Use a stable `family_id` and torsion ID, remapping equivalent atoms in the
  adapter. Angles wrap at the repeat period set by `symmetry` and use 30°
  bins by default. Undefined torsions raise an error.

`hierarchy.min_source_support` counts distinct source configurations.
`hierarchy.min_selected_representatives` sets the number of distinct selected
witnesses. Rare classes are protected by default. Use
`hierarchy.rare_policy: optional` to report them as optional.

Within each fitted class, refinement samples a family-balanced reservoir and
chooses farthest-point prototypes. `selection.prototype_region_radius` limits
which sites can join each region. Read the overflow count alongside distances
to actual selected environments. A budgeted selection with unmet mandatory
targets establishes only what the heuristic achieved at that cost.

## Commands, restart and outputs

Run these stages with `--config` pointing to a `profile: molecular_v1` YAML.

| Command | Output or effect |
| --- | --- |
| `ingest`, `split` | Validate, group and deduplicate the full source. Write `ingestion.json` and `splits.json`. Molecular `inspect` does the same even with `--sample`. |
| `featurize` | Compute or reuse checked local descriptor arrays and token signatures. |
| `build-targets` | Fit the hierarchy and geometry regions and save their incidence. |
| `select` | Select, audit, and write selected IDs and the source manifest. |
| `audit` | Audit existing IDs against saved mandatory targets and the hard budget. |
| `export` | Audit and export the original selected configurations. |
| `run` | Select, audit and optionally export. |
| `benchmark` | Compare target coverage and cost for random, token-only and combined selection. |

`benchmark` defaults to the three selectors at `--fractions 0.25 --seeds 0`,
with the full training pool included once as a separate control. To opt into a
larger comparison, pass e.g. `--fractions 0.25 0.5 --seeds 0 1`. The source
configuration defines the pool; the command does not silently subsample it.

For an individual selection, `selected_ids.txt` gives the export order and
`selected_manifest.parquet` records each molecule's state, source locator
and selection reason. Look in `provenance.json` for stage timings and cache
paths. `output.format: none` skips writing `subset.extxyz` during `run`.
The saved selection can still be exported later.

### Reopen a saved selection

Pass the directory printed by the synthetic example's `run` command to
`report` or `export`. Replace `<fingerprint>` with its actual suffix.

```bash
run_dir="runs/molecular/molecular-<fingerprint>"
uv run --extra molecular envtok report --run "$run_dir"
uv run --extra molecular envtok export --run "$run_dir" --output "$run_dir/subset.extxyz"
```

Loading uses the supplied run directory, even after a move. It verifies the
saved configuration and software lock against the fingerprint, the source
against its digest, and the frozen targets against their manifest. Audits count
the current `selected_ids.txt` against those targets. A runtime change appears
in `software_environment_matches_selection`.

Source and feature paths in a saved run are absolute. The original source must
remain accessible. Selection and export rehash it in full. Intermediate stages
reuse a verified size, mtime, ctime and inode only for a file settled for two
seconds. Cached filesystem attributes can delay detection until the next full
hash.

### Feature cache and target tables

| File | What it stores |
|---|---|
| `candidates.jsonl`, `candidate-index.json` | Training record summaries and source references in record-ID order, with checksums for the rows and ingestion reports. |
| `descriptors.npy` | One memory-mapped float32 array in candidate order. Geometry operations convert bounded chunks to float64. |
| `records.parquet`, `signatures.parquet` | Record metadata and hierarchies as integer token IDs, plus one signature per token. |
| `features.json`, `commit.json` | File digests and the final commit marker. Keep files immutable while memory-mapped views are open. |
| `targets.json`, `targets/` | Digests and tables for vocabulary, hierarchy, incidence, requirements, geometry and overflow. `atom_classes.npy` maps descriptor rows to classes. |

In `molecular_v1.8`, `prototype_rows.npy` stores descriptor row IDs. Reading
one entry in the `prototypes` mapping reconstructs that class's read-only
float64 vectors from the matching feature cache. Missing or changed features
raise `StaleCacheError` on vector access. With a missing cache, saved-run
coverage, budget audit and export still work. The distance audit reports
`geometry_audit_status: unavailable_feature_cache`. Corrupt cached content
fails verification. Older runs remain readable with vector or JSON targets,
JSON feature metadata, or NPZ descriptors.

Feature reuse depends on source content and settings for state, splits,
representations, reproducibility and software. Changing selection settings
reuses compatible features. `execution.resume: false` recomputes them for a
new run.

Resuming a selection also reuses its candidate index when the run fingerprint,
ingestion report, splits and training rows match. The fingerprint covers the
source hash, settings and software. Saved-run audits check the index against
`provenance.json`. A missing or damaged index is recoverable. A new selection
repeats preparation, and a saved audit reads the original frames using verified
splits or repeats preparation if the split manifest fails verification.
Export always reads the selected frames from the original source.

The nearest-selected audit still samples all environments, including selected
records. Each selected sample has a zero distance to itself, so only unselected
samples require a distance search. All descriptor blocks are checked for finite
values.

On the [512-record OMol25 example](../examples/molecular/omol/compression-demo/config.yaml),
the median time for a repeat run fell from 1.546 s at `e21dc90` to 0.875 s
at `56a9bad`. Each revision used a fresh work directory for an initial run
followed by three timed runs with the same configuration, one worker and
one native thread. Timings include constructing `MolecularPipeline` and
calling `run()` through export. Selected IDs, the selected-record manifest,
coverage, ingestion and split reports, and the exported XYZ matched byte
for byte.

### Workers and memory

`MolecularPipeline.prepare()` streams frames and returns a compact ingestion
report. `ingest()` materialises full records. Featurisation rereads eligible
frames in record-ID order, temporarily staging compressed inputs on disk.
Selection and audit retain candidate metadata and incidence in memory. Export
streams indexed plain files and buffers selected frames from compressed sources
to restore selection order.

`execution.workers` controls local featurisation processes and
`execution.threads_per_worker` their native threads (both default to 1).
At most twice the worker count in batches of up to 64 records can be pending.
Workers share a signature table per batch. The parent checks collisions using
a 16-byte digest per token. Explicit `SignatureRegistry` objects retain full
payloads.

Set `execution.memory_budget` in bytes or as a size such as `"64GB"`.
Before featurisation the pipeline adds resident memory to a working-set
estimate allowing 512 MiB for libraries, 1.5 KiB per candidate atom and
4 KiB per queued batch atom. The estimate excludes memory-mapped descriptor
pages. Worker counts, thread limits and the budget are outside the fingerprints.

### Scale measurements

On 512 native OMol25 records, storing signature digests reduced registry
allocations for 21,733 tokens from 9.63 to 4.04 MiB. Eight 64-record worker
batches shrank from 37.27 to 36.34 MiB including descriptors. Files and
selections matched with one and two workers.

The synthetic radial benchmark used 100,000 six-atom records and one native
thread per worker. These peaks measure anonymous memory in the parent.

| Signature handling | Workers | Featurisation peak (MiB) | Peak through selection (MiB) |
|---|---:|---:|---:|
| Full payloads | 1 | 1,793.3 | 1,979.8 |
| Digests and batched signatures | 1 | 1,802.1 | 1,983.2 |
| Full payloads | 2 | 1,968.7 | 2,238.0 |
| Digests and batched signatures | 2 | 1,930.2 | 2,266.9 |

The two-worker digest run provided the baseline for streaming. Rereading
candidates increased featurisation time and reduced peak parent anonymous memory
through selection from 2,266.9 to 1,208.0 MiB.

| Stage | Before (s) | Streamed (s) | Before peak (MiB) | Streamed peak (MiB) |
|---|---:|---:|---:|---:|
| Ingest | 27.9 | 33.3 | 1,411.6 | 286.6 |
| Featurise | 25.3 | 47.5 | 1,930.2 | 618.8 |
| Build targets | 10.7 | 10.2 | 2,266.9 | 994.0 |
| Select and audit | 7.3 | 4.8 | 2,215.5 | 1,208.0 |

Split and ingestion reports, feature caches, targets, selections, audits and
exports matched byte for byte across the streaming change on the 29,696- and
100,000-record synthetic pools and bundled workflows. On the 512-record native
sample, reusing exact identities cut median preparation time from 0.163 to
0.097 s over three warm runs, excluding input I/O. Peak traced allocations fell
from 472 to 325 KiB.

An earlier SOAP benchmark perturbed the bundled 29 OMol records, removed
`omol_metadata` and selected at a 25% atom ceiling with a 10% reserve.
On the 20-core, 7.6 GiB host, peaks include resident and swapped anonymous
memory. Perturbations make nearly every fine token distinct.

| Version | Records | Workers | Peak memory | Targets | Feature metadata | Descriptors |
|---|---:|---:|---:|---:|---:|---:|
| `molecular_v1.5` | 7,424 | 1 | 1,244 MiB | 349 MiB | 129 MiB | 432 MiB |
| `molecular_v1.5` | 29,696 | 4 | 4,569 MiB | 1,272 MiB | 441 MiB | 1,727 MiB |
| `molecular_v1.5` | 100,050 | — | about 15 GiB (extrapolated) | about 4.1 GiB (extrapolated) | at most 1.4 GiB (extrapolated) | 5,817 MiB |
| `molecular_v1.6` | 7,424 | 1 | 750 MiB | 58 MiB | 12 MiB | 432 MiB |
| `molecular_v1.6` | 29,696 | 4 | 1,991 MiB | 222 MiB | 37 MiB | 1,727 MiB |
| `molecular_v1.6` | 100,050 | 6 | 5,376 MiB | 649 MiB | 99 MiB | 5,817 MiB |

Both versions select the same records and write byte-identical coverage
reports. The `molecular_v1.6` float64 prototypes account for 569 MiB of the
100,050-record target files. The 5.8 GiB descriptor file exceeded that machine's
page cache. The select stage took 480 s but used only
91 s of CPU, waiting on disk reads for the rest; target fitting took 410 s, and
how much of that was paging was not measured.

On the 512-record native OMol25 compression sample, a single-worker check of
the record-lifetime change counted 512 original ASE atom objects still reachable
after featurisation before the change and zero afterward. The selected IDs,
selected manifest, coverage report and exported structures matched byte for
byte. Peak process RSS through export was about 490 MiB before and 485 MiB
after in this small run.

A separate `build_targets()` benchmark used prebuilt features for 100,000
synthetic records with one class per record and two orthogonal 680-component
float32 descriptors per class. Both versions fitted 200,000 prototypes. With
row IDs, target files fell from 1,047.1 to 11.0 MiB, peak anonymous memory fell
from 1,650.0 to 525.2 MiB, and target fitting and writing took 5.7 seconds,
down from 6.7 seconds in that run. Reconstructed float64 prototypes and all
other target tables matched byte for byte.
