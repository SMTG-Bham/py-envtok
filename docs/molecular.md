# Experimental finite-molecule profile

Use `molecular_v1` to select whole molecular configurations while keeping
charge, spin multiplicity, electronic state and reference method distinct.
Choose **cover** to seek all required targets without an atom limit, or
**budget** to set a hard ceiling on the number of atoms.

[Try a budget](#read-a-budgeted-run) · [Bring your data](#data-contract) ·
[Choose the threshold](#choose-the-support-threshold) ·
[Use Python](#use-the-python-api) · [Reopen a selection](#reopen-a-saved-selection)

## Run the engineering example

From the repository root, run the [bundled example](../examples/molecular/config.yaml).
Its 22 configurations include distorted molecules and a water-dimer separation
scan. Each comes with a known charge, spin multiplicity, a bond graph and
energy and force labels from a toy function.

```bash
uv run --extra molecular envtok run --config examples/molecular/config.yaml
```

Look for `selection` in the terminal output. Open that directory under
`runs/molecular/` to find **10 configurations and 48 atoms** in
`subset.extxyz`. Open `report.html` to see how they cover all 10 mandatory
targets and all 13 fitted geometry regions.

<details>
<summary>Run with the base installation and a radial descriptor</summary>

In the example YAML, set `geometry.backend: radial` and keep
`chemistry.allow_validated_perception: false`. Then run
`envtok run --config examples/molecular/config.yaml` with the base package
installed. The radial descriptor measures element-resolved distances and
discards angular information, so the selection can change.

</details>

## Read a budgeted run

How much of the [OMol25 sample](../examples/molecular/omol/README.md) can you
cover with a quarter of its atoms? The sample has 29 configurations and
650 training atoms. The 25% budget rounds down to **162 atoms**.

```bash
uv run --extra molecular envtok run --config examples/molecular/omol/config.yaml
```

The selection keeps **10 configurations and 154 atoms**. It covers **15 of 15
mandatory targets** and **80 of 133 geometry regions**. EnvTok marks a run
`complete: true` when the subset represents every required target often
enough. Some geometries can still go unrepresented.

**Check `unmet_constraints` in `coverage.json` even if the command succeeds.**
A deficit tells you which requirements the selector missed at this cost.
Another selection might still satisfy them. To measure model accuracy, evaluate
on held-out data.

<details>
<summary>Read the costs, coverage and distances in coverage.json</summary>

| Question | Fields | Interpretation for this sample |
|---|---|---|
| Did the subset fit? | `achieved_cost`, `budget`, `selected_configurations` | The ten intact configurations cost 154 atoms. Eight atoms of the budget remain unused. |
| Did the subset meet every requirement? | `complete`, `covered_targets`, `mandatory_targets` | Each of the 15 targets appears in the required number of distinct selected configurations. |
| How many fitted geometry regions have a representative? | `covered_refinement_targets`, `refinement_targets` | The selected molecules represent 80 regions. The other 53 do not affect `complete`. |
| How many sites fall outside the fitted regions? | `geometry_overflow_environments` | 481 source environments lie outside the prototype radii. Even a selected molecule can have such sites. |
| How close are the actual selected environments? | `nearest_selected_distances` | All 650 sites have a match in their fitted class. The 95th percentile (`p95`) of descriptor distances is about 0.848. |

The distance audit samples up to 4,096 source environments, including sites
in selected records. Each selected site matches itself at distance zero.
Read `p95` alongside `sample_count` and `missing_class_count`. A site with no
selected representative in its class counts as missing and contributes no
distance to the percentile.

The [512-configuration example](../examples/molecular/omol/compression-demo/README.md)
shows how changing the prototype cap affects coverage with the same source
descriptors.

</details>

<details>
<summary>Choose a fraction, a fixed atom count or unrestricted coverage</summary>

Set one `selection` block in your YAML. For the OMol25 example, the following
settings apply the fraction after grouping, deduplication and training-split
assignment.

```yaml
selection:
  mode: budget
  atom_fraction: 0.25
```

To keep the ceiling fixed as the dataset grows, replace `atom_fraction` with
`atom_budget: 162`. Budget mode accepts exactly one of the two settings.
For unrestricted coverage, use `mode: cover` and omit both.

</details>

## Data contract

### Configure an extended XYZ source

Save this as `molecular.yaml` next to your `molecules.extxyz` file. Replace
`HF/sto-3g` with the method that produced your labels. Source and work
paths resolve relative to the YAML file.

```yaml
profile: molecular_v1
source:
  path: molecules.extxyz
  label_namespace: HF/sto-3g
```

The defaults read `total_charge` and `spin_multiplicity` from each frame and
use ASE calculator energies in eV and forces in eV/Å. Training export requires
both state fields by default. Check the full file before selecting.

```bash
uv run --extra molecular envtok inspect --config molecular.yaml
uv run --extra molecular envtok run --config molecular.yaml
```

Plain and compressed extended XYZ files are supported. For an indexed
`.h5` or `.hdf5` file, use `source.adapter: hdf5` and follow the
[HDF5 setup](../README.md#hdf5-exchange).

<details>
<summary>Map custom charge, multiplicity, energy and force fields</summary>

This example reads energy from frame metadata `E`, forces from the per-atom
array `F`, and charge and spin multiplicity from `charge` and `mult`.
The prefixes `calc:`, `info:` and `arrays:` identify where ASE stores a label.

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

A frame's own `label_namespace` overrides the configured default. EnvTok
normalises mapped energies and forces to eV and eV/Å and records the original
units.

</details>

### Use the Python API

<details>
<summary>Run the file-based pipeline and audit a saved selection</summary>

Pass the directory returned by `run()` to `load_run()`. For the bundled
example, the last line prints `10 48` (configurations and atoms).

```python
from envtok.molecular import MolecularPipeline

pipeline = MolecularPipeline("examples/molecular/config.yaml")
directory = pipeline.run()
saved = MolecularPipeline.load_run(directory)
report = saved.audit()
print(report["selected_configurations"], report["achieved_cost"])
```

</details>

<details>
<summary>Inspect candidates from an ASE iterable before selection</summary>

Pass frames from ASE or your own code to `from_atoms` and `prepare_records`.
The bundled file gives 22 training candidates and zero exclusions.

```python
from ase.io import iread
from envtok.molecular import from_atoms, prepare_records

frames = iread("examples/molecular/molecules.extxyz")
prepared = prepare_records(from_atoms(frames, label_namespace="synthetic-harmonic-v1"))
print(len(prepared.candidates), len(prepared.exclusions))
```

</details>

### State, labels and splits

Only deduplicated training candidates contribute to the species vocabulary,
support counts and geometry prototypes. Review `ingestion.json` for exclusions
and `splits.json` for assignments before using the subset for training.

<details>
<summary>Handle missing state fields and check what survives export</summary>

The protected state combines `label_namespace`, `total_charge`,
`spin_multiplicity` and the optional `electronic_state_id`. Positive total
charge denotes removed electrons. Supply the molecular spin multiplicity
(2S + 1) directly. Partial charges and site magnetic moments cannot supply
these two molecular quantities.

Missing charge or multiplicity stays unknown and distinct from known values.
Set `state.unknown_policy: reject` to exclude these records during ingestion.
To export them with the unknowns intact, use the default ingestion policy
and set `state.strict_training_export: false`.

Validation rejects malformed coordinates, periodic structures and invalid
states or labels. Extended XYZ export preserves source atom order, positions,
supported constraints and arrays, JSON metadata and stored calculator results.
An unrepresentable array, such as a string column containing whitespace or a
reserved `pos` or `species` array, fails before the output is replaced.
HDF5 export rejects ASE constraints.

</details>

<details>
<summary>Keep related structures together and handle conflicting duplicates</summary>

Official splits take precedence. Set `split.validation_fraction` to create a
grouped development split within training. Family, trajectory, scan, reaction
and matched-state links include aliases from deduplication. The reports flag
uncertain groups and cross-split duplicates.

Within each split and method, deduplication compares exact geometry, species,
boundary conditions, state and relevant metadata. If labels or graphs conflict,
both records remain.

</details>

## Supplied graphs and fallback

Supply a bond graph when you have one. For missing, malformed or ambiguous
graphs, EnvTok can use central species, available charge and radical counts,
neighbour composition and distance bins. These fallback tokens can cover
only fallback targets. Check `graph_status` in `coverage.json` to see how the
pipeline treated your records.

<details>
<summary>Supply an atom-mapped graph and preserve stereochemistry</summary>

For water with the oxygen first, put this dictionary in `Atoms.info["graph"]`.
A supplied dictionary defaults to `graph_status: supplied`.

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

By default, the rooted induced subgraph around each atom extends two bonds.
EnvTok checks token digests against canonical signatures and reduces the
radius during coarsening while protecting state and known central charge
and radical counts.

</details>

<details>
<summary>Enable RDKit bond perception for eligible singlets</summary>

With the molecular extra installed, `chemistry.allow_validated_perception: true`
enables RDKit perception for singlets with known integral charge and elements
H, B, C, N, O, F, Si, P, S, Cl, Br or I. Perception uses the supplied total
charge. Unsupported states, inferred radicals or failed perception use fallback.

The order of the atoms in the file does not affect the tokens. When a molecule
has several resonance structures, RDKit returns one of them, and EnvTok always
asks for the same one. Equivalent atoms, such as the two oxygens of a nitro
group, can still have different tokens. Supply a graph to choose the bonds
yourself.

</details>

## Choose the support threshold

A token becomes a class of its own only if at least
`hierarchy.min_source_support` configurations contain it. Otherwise its atoms
move to a coarser token. The coarsest token stays a class however rare it is.
The default is 20. **To let EnvTok choose the threshold**, set it to `auto` and
say how many atoms you can afford.

```yaml
hierarchy:
  min_source_support: auto
selection:
  mode: budget
  atom_fraction: 0.25
```

`select` and `run` also accept `--min-support auto`. To see the choice without
selecting, use `envtok tune`. Its `--atom-budget` and `--atom-fraction` replace
the budget in the file.

```bash
envtok tune --config molecular.yaml --atom-fraction 0.25
```

| Setting | Threshold chosen |
|---|---|
| `mode: budget` | The smallest whose chemical core meets every requirement within the budget, less any background reserve |
| `mode: cover` | The largest `token_coverage - atom_retention` of the chemical core |

With a budget, the core chosen also represents every class of any higher
threshold, as long as `rare_policy` is `protect`. **Set a budget if you can.**
The rule for `cover` is a convention, and neither rule predicts model error.

If no threshold works, the command stops and names the closest one. A class
found in one configuration cannot have two representatives, so
`min_selected_representatives: 2` usually needs `rare_policy: optional`.

<details>
<summary>What is counted, how geometry is affected and what is saved</summary>

EnvTok tries each threshold at which a class or a requirement changes. With a
budget it stops at the first that fits. A pool of 1,500 synthetic molecules with
28,110 atoms needed 7 trials and 1.1 s for a 10% budget. Trying all 94
thresholds in `cover` mode took 13 s. Features are computed once.

`token_coverage` is the share of each distinct token's lineage found in the
core, averaged over the tokens. Counting fine tokens alone would not do. The 650 atoms
of the OMol25 sample have 646 different ones, so that rule would keep the whole
pool.

Trials leave out geometry refinement, which starts once the core is complete.
In `cover` mode it adds further atoms. In `budget` mode it gets what the core
leaves over, so a small threshold leaves it less. This did little harm on three
synthetic pools of about 400 configurations, with budgets of 10% and 25%. The mean
distance to the nearest selected environment was within 0.002 of the best of the
fixed thresholds 5, 20 and 50. To keep atoms for geometry, tune with a smaller
budget and enter the number it gives in the file.

`support_tuning.json` lists every trial. `envtok tune` writes it to the work
directory, and the other commands to the run directory. The saved configuration
keeps `auto`. Reopening a run uses its saved targets and does not choose again.

[Proofs](https://github.com/LouieSlocombe/py-envtok-lean#choosing-hyperparameters)

</details>

## Geometry and safeguards

`hierarchy.min_selected_representatives` sets how many distinct selected
configurations must represent each mandatory target. Rare classes are
mandatory by default. To track them without requiring coverage, set
`hierarchy.rare_policy: optional`.

<details>
<summary>How local descriptors become geometry regions</summary>

DScribe computes one nonperiodic SOAP descriptor per atom with averaging off.
Defaults are a 5 Å cutoff, `n_max=4`, `l_max=4` and `sigma=0.5` Å.
Nonzero vectors are normalised and cached in float32. Specify the species
vocabulary or fit it on training candidates.

Within each fitted class, EnvTok uses a family-balanced reservoir and
chooses prototypes by farthest-point sampling. `selection.reservoir_size`
limits the sample and `selection.prototype_cap` limits the prototype count.
`selection.prototype_region_radius` controls which sites can join a region.
Compare the overflow count with distances to actual selected environments
to see where the fitted regions miss local variation.

</details>

<details>
<summary>Protect fragment separations and torsions beyond local geometry</summary>

Two optional metadata fields protect whole-configuration geometry.

- Supply one string or integer `fragment_ids` entry per atom in `Atoms.info`
  or a per-atom array. Each fragment pair's minimum separation is binned in
  1 Å intervals by default, independently of the local descriptor cutoff.
- Supply `torsions` as, for example,
  `[{"id": "central-bond", "atoms": [0, 1, 2, 3], "symmetry": 1}]`.
  Use a stable `family_id` and torsion ID, remapping equivalent atoms in the
  adapter. Angles wrap at the repeat period set by `symmetry` and use 30°
  bins by default. Undefined torsions raise an error.

</details>

## Commands, restart and outputs

Use `envtok run --config molecular.yaml` to select, audit and export in one
pass. Keep the original source available for future audits and exports.

| File | What to check |
|---|---|
| `coverage.json`, `report.html` | Coverage, deficits, cost and geometry distances. |
| `selected_ids.txt` | Record IDs in export order. |
| `support_tuning.json` | With `min_source_support: auto`, the thresholds tried and the one chosen. |
| `selected_manifest.parquet` | State, source location and selection reason for each record. |
| `subset.extxyz` or `subset.h5` | Selected configurations. Use `output.format: none` to defer export. |
| `provenance.json` | Source digest, stage timings and cache location. |

<details>
<summary>Run individual stages and compare selectors at a common cost ceiling</summary>

| Command | Output or effect |
| --- | --- |
| `ingest`, `split` | Validate, group and deduplicate the full source. Write `ingestion.json` and `splits.json`. Molecular `inspect` does the same even with `--sample`. |
| `featurize` | Compute or reuse checked local descriptor arrays and token signatures. |
| `tune` | Choose `hierarchy.min_source_support`. Write `support_tuning.json`. |
| `build-targets` | Fit the hierarchy and geometry regions and save their incidence. |
| `select` | Select, audit, and write selected IDs and the source manifest. |
| `audit` | Audit existing IDs against saved mandatory targets and the hard budget. |
| `export` | Audit and export the original selected configurations. |
| `run` | Select, audit and optionally export. |
| `benchmark` | Compare target coverage and cost for random, token-only and combined selection. |

By default, `benchmark` compares three selectors at a 25% atom ceiling with
seed 0. It includes the full training pool once as a control and uses the
whole configured pool. The comparison adds mandatory targets for state and
size groups, so its counts can differ from a regular `run`.

To compare two ceilings and two seeds, run the following command and open the
printed `benchmarks.json` file.

```bash
uv run --extra molecular envtok benchmark --config examples/molecular/omol/config.yaml \
  --fractions 0.25 0.5 --seeds 0 1
```

</details>

### Reopen a saved selection

Pass the directory printed by the synthetic example's `run` command to
`report` or `export`. Replace `<fingerprint>` with its actual suffix.

```bash
run_dir="runs/molecular/molecular-<fingerprint>"
uv run --extra molecular envtok report --run "$run_dir"
uv run --extra molecular envtok export --run "$run_dir" --output "$run_dir/subset.extxyz"
```

<details>
<summary>What must stay in place when you move a run</summary>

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

</details>

### Feature cache and target tables

Changing selection settings reuses compatible features. Set
`execution.resume: false` to recompute them for a new run. Keep feature
files immutable while memory-mapped views are open.

<details>
<summary>Find cached descriptors, signatures and prototype rows</summary>

| File | What it stores |
|---|---|
| `candidates.jsonl`, `candidate-index.json` | Training record summaries and source references in record-ID order, with checksums for the rows and ingestion reports. |
| `descriptors.npy` | One memory-mapped float32 array in candidate order. Geometry operations convert bounded chunks to float64. |
| `records.parquet`, `signatures.parquet` | Record metadata and hierarchies as integer token IDs, plus one signature per token. |
| `features.json`, `commit.json` | File digests and the final commit marker. |
| `targets.json`, `targets/` | Digests and tables for vocabulary, hierarchy, incidence, requirements, geometry and overflow. `atom_classes.npy` maps descriptor rows to classes. |

In `molecular_v1.8`, `prototype_rows.npy` stores descriptor row IDs. Reading
one entry in the `prototypes` mapping reconstructs that class's read-only
float64 vectors from the matching feature cache. Missing or changed features
raise `StaleCacheError` on vector access. With a missing cache, saved-run
coverage, budget audit and export still work. The distance audit reports
`geometry_audit_status: unavailable_feature_cache`. Corrupt cached content
fails verification. Older runs remain readable with vector or JSON targets,
JSON feature metadata, or NPZ descriptors.

</details>

<details>
<summary>How resume verifies inputs, recovers an index and reuses selected sites</summary>

Feature reuse depends on source content and settings for state, splits,
representations, reproducibility and software.

Resuming a selection also reuses its candidate index when the run fingerprint,
ingestion report, splits and training rows match. The fingerprint covers the
source hash, settings and software. Saved-run audits check the index against
`provenance.json`. A missing or damaged index is recoverable. A new selection
repeats preparation, and a saved audit reads the original frames using verified
splits or repeats preparation if the split manifest fails verification.
Export always reads the selected frames from the original source.

The nearest-selected audit samples the full pool, including selected records.
Only unselected samples need a distance search. Every descriptor block still
undergoes a check for finite values.

On the [512-record OMol25 example](../examples/molecular/omol/compression-demo/config.yaml),
the median time for a repeat run fell from 1.546 s at `e21dc90` to 0.875 s
at `56a9bad`. Each revision used a fresh work directory for an initial run
followed by three timed runs with the same configuration, one worker and
one native thread. Timings include constructing `MolecularPipeline` and
calling `run()` through export. Selected IDs, the selected-record manifest,
coverage, ingestion and split reports, and the exported XYZ matched byte
for byte.

</details>

### Workers and memory

`execution.workers` controls local featurisation processes and
`execution.threads_per_worker` their native threads. Both default to 1.
Set `execution.memory_budget` in bytes or as a size such as `"64GB"`.
Worker counts, thread limits and the budget stay outside the fingerprints.

<details>
<summary>Plan for memory use, batching and temporary disk space</summary>

`MolecularPipeline.prepare()` streams frames and returns a compact ingestion
report. `ingest()` materialises full records. Featurisation rereads eligible
frames in record-ID order, temporarily staging compressed inputs on disk.
Selection and audit retain candidate metadata and incidence in memory. Export
streams indexed plain files and buffers selected frames from compressed sources
to restore selection order.

At most twice the worker count in batches of up to 64 records can be pending.
Workers share a signature table per batch. The parent checks collisions using
a 16-byte digest per token. Explicit `SignatureRegistry` objects retain full
payloads.

Before featurisation the pipeline adds resident memory to a working-set
estimate allowing 512 MiB for libraries, 1.5 KiB per candidate atom and
4 KiB per queued batch atom. The estimate excludes memory-mapped descriptor
pages.

</details>

### Scale measurements

For 100,000 synthetic six-atom records and two workers, streaming reduced the
parent process's peak anonymous memory through selection from 2,266.9 to
1,208.0 MiB. Featurisation took longer because it reread the candidates.

<details>
<summary>Signature storage and streaming costs across worker counts</summary>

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

</details>

<details>
<summary>SOAP memory, descriptor sizes and time spent waiting for disk reads</summary>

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
page cache. Selection took 480 s, including 91 s of CPU time. The rest went
to waiting for disk reads. Target fitting took 410 s. The benchmark did not
measure how much of that time went to paging.

On the 512-record native OMol25 compression sample, a single-worker check of
the record-lifetime change counted 512 original ASE atom objects still reachable
after featurisation before the change and zero afterward. The selected IDs,
selected manifest, coverage report and exported structures matched byte for
byte. Peak process RSS through export was about 490 MiB before and 485 MiB
after in this small run.

</details>

<details>
<summary>Prototype storage for 100,000 synthetic records</summary>

A separate `build_targets()` benchmark used prebuilt features for 100,000
synthetic records with one class per record and two orthogonal 680-component
float32 descriptors per class. Both versions fitted 200,000 prototypes. With
row IDs, target files fell from 1,047.1 to 11.0 MiB, peak anonymous memory fell
from 1,650.0 to 525.2 MiB, and target fitting and writing took 5.7 seconds,
down from 6.7 seconds in that run. Reconstructed float64 prototypes and all
other target tables matched byte for byte.

</details>
