# EnvTok specification

EnvTok describes each atomic site with a **token**, groups related tokens
into **coverage classes** and selects whole periodic structures to represent
those classes at low atom cost. One structure can cover many classes.

In the [worked example](../examples/quickstart/README.md), 56 of 76 atoms
cover all 26 fitted classes and 32 of 33 distinct tokens. The missing token
illustrates why the audit reports both counts. Evaluate model accuracy
separately on held-out data.

| What do you want to check? | Where to look |
|---|---|
| Which structures can supply a class? | [Records and eligibility](#4-records-adapters-and-eligibility) |
| How much local detail survives? | [Site tokens](#13-token) and [minimum support](#2-coverage-classes) |
| Why did a structure enter the subset? | [Selection rules](#3-selection-mode-cover) and [output files](#6-output-contract) |
| Can I reuse a previous run? | [Cache fingerprints](#5-storage-and-fingerprints) and [execution](#7-execution) |

## 1. Profile `reference-723696d`

The profile follows upstream commit `723696de2c26584b8a907ef900690c0caf3c7b68`.
The package freezes the library defaults in `envtok.profiles.reference` and
checks them against the pinned reference environment. Stable record-ID tie
breaks can change the selected IDs. [Upstream source](https://github.com/em819/omat24-chemenv-subset/tree/723696de2c26584b8a907ef900690c0caf3c7b68) · [Discrepancy log](discrepancies.md) · [Fixture generation](https://github.com/SMTG-Bham/py-envtok/blob/main/build_tools/reference/README.md)

### 1.1 Geometry

EnvTok analyses the original cell and atom order. It compares neighbour
sets at normalised distance cutoffs of 1.4 (default) and 1.7 (extended).
EnvTok selects the extended set
when an added contact has a normalised Voronoi weight of at least 0.45.
Each contact keeps its periodic image. Neighbour composition, geometry,
compression and asymmetry all use the chosen set.

<details>
<summary>ChemEnv settings, contact matching and symmetry reuse</summary>

| Setting | Value |
|---|---|
| Structure refinement | `none` |
| Centring | `centroid`, central site included in the centroid |
| ChemEnv sites | every site (`only_cations=False`) |
| Voronoi | `maximum_distance_factor=2.0`, `minimum_angle_factor=0.05`, normalised distance and angle tolerances 0.05 and 0.03, `optimization=2` |
| Strategy | `SimplestChemenvStrategy` with angle cutoff 0.3, `additional_condition=1`, continuous symmetry measure (CSM) cutoff 10, measure `csm_wcs_ctwcc` |
| Added-contact comparison | Compare multisets of (element, distance rounded to 0.01 Å). Use the largest normalised `VoronoiNN(tol=0)` solid-angle weight of a matching key. |
| Rescue | `CrystalNN` with its default settings when ChemEnv assigns no environment |
| Symmetry reuse | `SpacegroupAnalyzer(symprec=0.01, angle_tolerance=5)` orbits, with all-site fallback |

EnvTok computes ChemEnv environments once per structure and evaluates both cutoffs.
Symmetry-equivalent sites share geometry but retain their individual moments.
If orbit detection fails, EnvTok analyses every site and records the fallback.

</details>

<details>
<summary>How EnvTok limits fitting, seeds permutations and counts warnings</summary>

For each representative, EnvTok matches the two strategy cutoffs to the
Voronoi distance and angle indices and the additional condition. When the
cutoffs identify two distinct eligible sets, the added-contact test runs
on their neighbour sites before fitting. Only the chosen set needs continuous
symmetry measures (CSMs). A shared set is scored once. A missing or out-of-range
set follows the usual post-fit selection and rescue rules. The lookup lasts
for one structure. Invalid cutoffs still reach the strategy's error path and
trigger CrystalNN rescue. Direct calls to `light_environments` without a
selector return both cutoff results.

This restriction has its own SHA-256 checks on pymatgen's neighbour-set
construction, finder updates, strategy lookup and light-environment assembly.
If any checked source is different or unavailable, or if the finder uses
neighbour-set hints, it scores every eligible set.

The batched finder scores all orderings of a separation plane together.
It runs only when the installed pymatgen source matches the verified digest
and a local check reproduces pymatgen's symmetry measures exactly. Otherwise
pymatgen scores the orderings itself.

When no separation plane gives an ordering, EnvTok draws the fallback
permutations from a local NumPy generator. Its seed combines a 32-bit BLAKE2b
hash of the record ID with the site index, coordination number, neighbour-set
index and model symbol. Each fit gets the same draws regardless of evaluation
order or worker count. Renaming a record can change these approximate fits.
A separate source digest checks pymatgen's fallback routine. On a mismatch
or unreadable source, pymatgen handles the fallback and raw CSMs can vary.
The geometry cache fingerprint distinguishes the two modes.

Per-record warning counts exclude `ResourceWarning` and warnings emitted
during cyclic garbage collection. A temporary GC callback discards just the
warnings captured during collections, including finalisers of older records.
It leaves the caller's collection schedule and thresholds unchanged.

</details>

### 1.2 Raw measurements

For each contact, divide the distance by the sum of the two covalent
radii. The smallest ratio is ρ. The asymmetry A measures how much the
weighted contact directions fail to cancel.

<details>
<summary>Equations, radius table and missing values</summary>

For each contact *j* of site *i*, let `r_ij` be the displacement, `d_ij`
the distance and `R_i` and `R_j` the Cordero covalent radii.

```text
q_ij  = d_ij / (R_i + R_j)
rho_i = min_j q_ij
A_i   = | sum_j exp(-(q_ij - 1) / 0.1) * r_ij / d_ij |
```

`A` is not normalised by coordination number. The minimum is taken over
normalised distances. The radius table is frozen from ASE 3.25.0
(`cordero2008/ase-3.25.0`) and covers Z ≤ 96 only. ASE's placeholders for
heavier elements are never used. Contacts without a radius, and zero-length
contacts, are skipped. If no contact remains, ρ and A are undefined.

</details>

### 1.3 Token

The key `Fe_0_Cl-O-O-O_T:4_3_1_2` describes an iron site with a rounded
moment of zero, one chlorine neighbour and three oxygen neighbours.
`T:4` identifies the fitted polyhedron. The last three numbers encode
the fit quality, closest contact and asymmetry.

<details>
<summary>Full token fields, bin boundaries and interchange format</summary>

A full site token is the typed tuple

`(central_element, moment, neighbours, geometry, csm_bin, dmin_bin, asym_bin)`

| Field | Definition |
|---|---|
| `central_element` | chemical symbol of the central atom |
| `moment` | `round(abs(initial_magmom))`, rounding ties to even. Missing initial moments give 0. With `magnetic_policy: disabled`, every site uses `NA`. |
| `neighbours` | sorted (element, count) pairs of the chosen set, or `None` (`INVALID`) when no usable set exists |
| `geometry` | ChemEnv symbol (for example `O:6` or `BO_1:8`), `UNKNOWN:<cn>` for a known set without a fitted polyhedron, or `INVALID` |
| `csm_bin` | 0 for CSM ≤ 1, 1 for (1, 5], 2 for (5, 10), 3 for ≥ 10 or NaN. Undefined when ChemEnv gives no CSM. |
| `dmin_bin` | 0 for ρ below 0.60, 1 for [0.60, 0.70), 2 for [0.70, 0.85), 3 for [0.85, 1.15), 4 at or above 1.15 |
| `asym_bin` | 0 for A below 1, 1 for [1, 3), 2 at or above 3 |

In the interchange key `E_spin_nb_poly_f5_dmin_abin`, undefined bins use
`999` and a disabled moment uses `NA`. The parser anchors the outer fields
to allow underscores inside polyhedron names and requires
sorted neighbours. Moment-aware profiles require collinear scalar moments.
Net charge has its own optional field (§1.7).

</details>

### 1.4 Signature fields

A **signature** uses a subset or a simplified version of the token fields.
For example, a signature can retain which elements surround a site while
discarding the number of neighbours of each element.

<details>
<summary>Geometry reliability, neighbour counts and coordination number</summary>

Rungs and presence families join token fields with `|`. Tests compare
these projections with the upstream SQL in DuckDB.

| Field | Definition |
|---|---|
| `poly_reliable` (G*) | the geometry when `csm_bin ∈ {0, 1}`, otherwise `UNCL` (including an undefined CSM) |
| `nb_binned` (H(L)) | sorted `element:bin` labels, with multiplicity bins `1`, `2`, `34`, `56`, `7p` |
| `nbset` (U(L)) | sorted distinct neighbour elements |
| `cn_sig` | the coordination number, or `NA` for an invalid or empty neighbour set (so a placeholder can never pass as CN = 1) |

</details>

### 1.5 Ladder

When too few structures share a signature, EnvTok tries another projection
of the original token. Each projection is a **rung**. The reference ladder
has 33 rungs. Any tokens still unresolved at the end enter a catchall class
for their central element.

<details>
<summary>All 33 rungs in evaluation order</summary>

Read each rung column from top to bottom before moving to the next.
Rungs 0–10 append `dmin` and `a_bin` to the identity fields, rungs 11–21
append only `a_bin`, and rungs 22–32 use the identity fields alone.
Project each rung from the original full token. For example, after `R5`
drops geometry and coordination, `R6` uses them again.

| Identity fields | Rungs 0–10 | Rungs 11–21 | Rungs 22–32 |
|---|---|---|---|
| elem, spin, nb, poly, f5 | `R0_full` | `R0A` | `R0` |
| elem, spin, nb, poly | `R1dA_drop_f5` | `R1A_drop_f5` | `R1_drop_f5` |
| elem, nb, poly | `R2dA_drop_spin` | `R2A_drop_spin` | `R2_drop_spin` |
| elem, nb, poly_reliable | `R2adA_unrel_poly` | `R2aA_unrel_poly` | `R2a_unrel_poly` |
| elem, nb_binned, poly_reliable, cn_sig | `R2bdA_binned_mult` | `R2bA_binned_mult` | `R2b_binned_mult` |
| elem, nbset, poly_reliable, cn_sig | `R3dA_nbset_poly` | `R3A_nbset_poly` | `R3_nbset_poly` |
| elem, nbset, cn_sig | `R4dA_nbset_cn` | `R4A_nbset_cn` | `R4_nbset_cn` |
| elem, nbset | `R5dA_nbset` | `R5A_nbset` | `R5_nbset` |
| elem, poly_reliable, cn_sig | `R6dA_elem_poly` | `R6A_elem_poly` | `R6_elem_poly` |
| elem, cn_sig | `R7dA_elem_cn` | `R7A_elem_cn` | `R7_elem_cn` |
| elem | `R8dA_elem` | `R8A_elem` | `R8_elem` |

Terminal residues use the signature `__CATCHALL__|<element>` at rung −1.

</details>

### 1.6 Presence families

After pruning, the selector checks four families of signatures in order.
If a signature is missing, the selector adds a structure that supplies it.
These checks apply even to signatures found in a single structure.

| Family | Signature fields |
|---|---|
| `F_elem_poly` | elem \| poly_reliable |
| `F_elem_cn` | elem \| cn_sig |
| `F_elem_cn_dmin` | elem \| cn_sig \| dmin |
| `F_elem_cn_abin` | elem \| cn_sig \| a_bin |

### 1.7 Net-charge extension (opt-in)

To distinguish net charges at the two finest identity levels, set
`tokenizer.charge_policy: net_round`. To require a complete cover within
each charge state regardless of support, use `selection.stratify_by: [charge]`.

<details>
<summary>Charge policies, accepted inputs and missing values</summary>

Set `tokenizer.charge_policy` in YAML or call
`envtok.with_net_charge(profile, policy, key=...)` in Python to enable the
`+net-charge` profile variant.

| Policy | Charge field |
|---|---|
| `disabled` (default) | the reference token has no charge field |
| `net_round` | `round(q)` of the record's net charge q, ties to even, sign kept (−1.5 → −2, 2.5 → 2). A tokenised record without a charge fails with reason `missing_charge` |
| `net_round_zero_if_missing` | as `net_round`, but a record without a charge is treated as neutral and counted as `defaulted` |

The index reads one cell charge from cached scalar metadata under
`tokenizer.charge_key` (default `charge`). Strings, booleans and values
with magnitude ≥ 2⁵³ fail as `invalid_charge`. Metadata ingestion drops
non-finite floats, so they count
as missing. Every site receives the same rounded charge. For example,
`Fe_0_q-1_Cl-O-O-O_T:4_3_1_2` has charge −1. The parser rejects noncanonical
forms such as `q+1`, `q01` and `q-0`.

The index omits records with charge failures from the vocabulary and
incidence. The `failures` table records the stage and reason. Indexed
structures retain `net_charge`, rounded `charge` and `charge_source`
(`supplied`, `defaulted`, `missing`, `invalid` or `disabled`).
Use `envtok inspect` to sample these sources.

</details>

<details>
<summary>How charge changes the ladder from 33 to 36 rungs</summary>

The extended ladder has 12 identity levels in each of three modifier states.

| # | Rung | Signature fields |
|---|---|---|
| 0 | `R0_full` | elem \| spin \| charge \| nb \| poly \| f5 \| dmin \| a_bin |
| 1 | `R1dA_drop_f5` | elem \| spin \| charge \| nb \| poly \| dmin \| a_bin |
| 2 | `R1qdA_drop_charge` | elem \| spin \| nb \| poly \| dmin \| a_bin |
| 3 … 11 | `R2dA_drop_spin` … `R8dA_elem` | as reference rungs 2 … 10 |
| 12 … 23 | `R0A`, `R1A_drop_f5`, `R1qA_drop_charge`, `R2A_drop_spin` … | the same with `a_bin` only |
| 24 … 35 | `R0`, `R1_drop_f5`, `R1q_drop_charge`, `R2_drop_spin` … | the same with no modifier |

Charge drops at `R1q`. The four presence families still use their reference fields.

</details>

## 2. Coverage classes

Set `coverage.min_structure_support` (*T*) to an integer of at least 2.
**Support counts distinct eligible records.** A token appearing ten times
in one record contributes one to its support. At *T* = 2, it needs another record
with the same signature to form a class at that rung.

Compare the actual atom counts in `envtok sweep`. A higher *T* can
increase or decrease the cost because later rungs can reintroduce detail.
Held-out tokens use exact lookup in the fitted mapping. Unseen tokens
count as out of vocabulary.

<details>
<summary>How EnvTok fits classes and switches between NumPy and DuckDB</summary>

Fit on `ok` records in `coverage.split` (default `train`) that pass the
invalid-site policy. For each *T* (upstream `n_coverage + 1` for single
coverage), start again with the distinct full tokens.

1. Project each unresolved token to the current rung's signature.
2. Count the distinct eligible records supplying each signature. Multiple sites
   or unresolved tokens with the same signature in one record count once.
3. Assign signatures with support ≥ T to classes keyed by `(rung, signature)`.
   Remove their tokens before counting support at the next rung.
4. Assign remaining tokens to their terminal per-element classes regardless of
   support. Dense class IDs follow sorted `(rung, signature)` order.

The `memory` backend counts incidence with NumPy. `duckdb` aggregates Parquet
on disk. Both implement the same counting rules. `auto` chooses DuckDB above
50 million incidence edges.

</details>

### 2.1 Automatic threshold

Set `coverage.min_structure_support: auto`, pass `--min-support auto` to
`select` or `run`, or compare thresholds first with `envtok tune`.

| Setting | Threshold chosen |
|---|---|
| `coverage.atom_budget` or `coverage.atom_fraction` | Most distinct full tokens within the budget, then fewest atoms |
| neither | Largest `full_token_coverage - atom_retention`, then most tokens |

Remaining ties go to the lowest *T*, which has the finest classes. No other
threshold keeps more tokens without costing more atoms. If no threshold fits
the budget, the run stops and reports the smallest subset. Try
`selection.prune_after_repair: true`, which can drop redundant structures.

The rule without a budget is a convention: it trades one percent of the tokens
for one percent of the atoms. It usually gives *T* = 2. Set a budget if you need
a smaller subset.

<details>
<summary>Why the search is complete, how to tune large pools and what is saved</summary>

Raising *T* changes nothing until it passes the smallest support of a class
formed on the ladder. EnvTok jumps from one such point to the next, so its trials
include every selection that some *T* gives. A bisection could miss the best,
because the atom count can rise and fall with *T*.

Each trial repeats fitting and selection, but not tokenisation. A synthetic pool
of 5,000 structures needed 303 trials and 43 s. For larger pools, set
`coverage.support_step: 0.1` to raise *T* by at least 10% each time. The same
pool then took 71 trials and 13 s, but the best threshold may lie between two
trials. Follow progress with `envtok -v`.

`support_tuning.json` lists the atoms and tokens of every trial. `envtok tune`
writes it to the work directory. With `auto`, `select` and `run` write it to the
selection directory, whose `config.resolved.yaml` holds the chosen number.
With `selection.stratify_by`, all strata share one threshold.

</details>

<details>
<summary>Choose the threshold by the error of trained models</summary>

Coverage does not predict model error, so compare trained models if you can.
Trials that repeat an earlier subset name it in `same_subset_as` and need no
second model.

1. Note the thresholds you would favour before seeing any loss, such as the
   automatic choice and 100.
2. Export the subsets with `envtok sweep` and `envtok export`, and train on each.
3. Measure each model's mean loss on development data that played no part in
   selection or training. Scale the losses to lie between 0 and 1.
4. Count independent groups. Frames of one parent structure are one group.

```python
from envtok import pick_by_loss

threshold = pick_by_loss({2: 0.21, 10: 0.24, 100: 0.30}, proposals=[2, 100], groups=201)
```

With probability 1 − δ, where δ is `delta` (0.05 by default), the expected loss of
the result is within √(2 ln(2*K*/δ) / *m*) of each of the *K* proposals and
within √(2 ln(2*n*/δ) / *m*) of each of the *n* trained models. Here *m* is the
number of groups. For 201 groups, 4 proposals and 100 models, these margins are
0.225 and 0.287.

</details>

## 3. Selection (`mode: cover`)

The periodic selector favours structures that cover the most new classes
per atom. To see why it chose a particular record, read the `reason`
column in `selected_manifest.parquet`. To keep a specific eligible record,
add its full ID to `selection.required_records`.

Use `selection.stratify_by` to fit and select within each metadata stratum.
EnvTok audits each stratum against its own classes and the union against
the global classes. Periodic `mode: budget` raises `NotImplementedError`.

<details>
<summary>Selection reasons, tie breaks, pruning and presence repair</summary>

Each record costs its original atom count. The selector follows these steps.

1. Include `required_records` (`reason=user`) and the sole suppliers of any
   class (`mandatory`).
2. Add the record with the most newly covered classes per atom (`cover`).
   Break ties by fewer atoms, then lower stable rank.
3. With `prune: true`, visit each record once, largest first, breaking ties by
   rank. Remove a record if its classes remain covered. Keep every user-required
   record.
4. With `presence_constraints: reference`, repair each family in order.
   Add the record supplying the most missing signatures, then break ties by
   fewer atoms and lower rank (`repair:<family>`).
5. Optional `prune_after_repair` removes records only if classes and all
   configured presence signatures remain covered.

Stable rank defaults to sorted record-ID order. Use
`tie_break: natoms_then_native_id` for upstream native-ID ordering.
The transparent selector rescans candidates with exact fractions. The lazy
selector uses a heap of upper bounds, rescoring the leading candidate until
its new key wins. Float64 preserves the exact ordering when
`max_gain × max_atoms² < 2⁵²`. Larger cases use fractions. Both implement the
same greedy heuristic.

Upstream's `n_coverage > 1` counts site multiplicities and is omitted here.

</details>

## 4. Records, adapters and eligibility

Check that the source split matches the intended training pool.
`source.split` defaults to `unsplit`, while `coverage.split` defaults to
`train`. Set `source.split: train` for an all-training file or use
`source.split_key` for a file with per-record splits.

EnvTok records every discovered structure as `ok`, `excluded` or `failed`.
By default, `corpus.invalid_record_policy: quarantine` also keeps structures
with invalid sites out of selection. Close contacts and large forces alone
never disqualify a structure.

<details>
<summary>Record fields, source IDs and supported adapters</summary>

| Field | Contract |
|---|---|
| `record_id` | `dataset@revision:shard:key` by default. `namespaced_native_id` gives `dataset@revision:native_id`, and duplicate native IDs are rejected |
| `source_ref` | dataset, revision, shard, native key or frame, and optional native ID (for example OMat24 `sid`) |
| `atoms` | species, positions, cell and periodicity, unmodified |
| `natoms` | original atom count, which is the selection cost |
| `split` | constant per source, or read from an `info` key |
| `group_id` | from an `info` key when configured |
| `metadata` | JSON-scalar `info` entries (charge, method, temperature and so on) |
| `labels` | energy, forces and stress from stored calculator results, `info` or `arrays`. The periodic workflow preserves the declared units without conversion. |

The Python API accepts in-memory ASE iterables and can spool them to
extended XYZ. The file adapters read extended XYZ (`extxyz`), ASE databases
(`asedb`), [indexed HDF5](../README.md#hdf5-exchange) (`hdf5`) and OMat24
ASE-LMDB shards (`omat24`).

Extended XYZ uses a byte-offset index. Compressed files can be read
sequentially or staged. EnvTok opens OMat24 shards read-only and lock-free
with `ase-db-backends`. Rows go through `_get_row`, then `toatoms`, then
`info.update(row.data)`, as in fairchem's `AseDBDataset`.

</details>

<details>
<summary>How to interpret failures, exclusions and invalid sites</summary>

- **Failed records** include unreadable records, invalid species, non-finite
  positions, degenerate cells and noncollinear moments under a moment-aware
  profile. Charge validation can also fail at index time (§1.7).
- **Excluded records** have unsupported periodicity or match an element
  exclusion before geometry analysis. The `general` preset excludes no
  elements. The `omat24-study` preset excludes exactly La–Lu and Ac–Lr.
  Use `exclude_z_at_least: 89` to exclude every element with Z ≥ 89.
- **Invalid sites** remain in the eligible pool under
  `invalid_record_policy: reference`, represented by sentinel tokens. The
  audit reports eligible counts under both `reference` and `quarantine`.

</details>

## 5. Storage and fingerprints

- A new *T* reuses the token index.
- New bins or a different charge policy rebuild the index from cached
  measurements and metadata.
- Changes to the moment policy, radii or asymmetry decay length require
  fresh geometry.

<details>
<summary>Cache layout, fingerprint inputs and raw measurements</summary>

```text
<workdir>/cache/<cache-key>/cache.json, plan.json
<workdir>/cache/<cache-key>/partitions/part-NNNNNN/{structures,sites,neighbours,failures}.parquet + _COMMITTED.json
<workdir>/cache/<cache-key>/tokens/<token-key>/{structures,tokens,structure_tokens,site_tokens,failures}.parquet + index.json
<workdir>/selection-T<T>-<selection-fingerprint>/
```

| Fingerprint | Covers |
|---|---|
| source | adapter kind, file identities (size, mtime, optional SHA-256), record options |
| geometry | geometry settings, radius table, asymmetry λ, moment policy, backend versions, implementation version |
| corpus | element exclusions applied before geometry |
| token | geometry fingerprint, bins, moment policy, plus charge policy and key when the charge field is enabled |
| classes | index, split, invalid-record policy, stratum, ladder, presence families, T |
| selection | classes plus every selector setting |

The cache key includes source, geometry and corpus fingerprints, batch size
and neighbour retention. Each partition must match that key. With moments
disabled, geometry analysis sees zero moments and accepts vector-moment inputs.

Raw site scalars are always stored. `cache_raw_measurements: true` also saves
image-resolved neighbour vectors. Token IDs follow sorted canonical token keys
over the entire cache, independent of worker order or partitioning.

</details>

## 6. Output contract

Open `report.html` in the selection directory or read `coverage.json`
for the machine-readable audit. Compare retained atoms, fitted classes
and distinct full tokens. The [worked audit](../examples/quickstart/README.md)
shows how to trace each count to the underlying structures.

Keep the selection directory and token cache to reopen a CLI run.
For export, also keep the original source files.

<details>
<summary>Files in the selection directory, audit checks and export guarantees</summary>

| File | Content |
|---|---|
| `selected_ids.txt` | stable record IDs in selection order |
| `selected_manifest.parquet` | source locators, atom counts, split, group, metadata, reason, order |
| `config.resolved.yaml` | the CLI configuration with defaults filled in. A direct Python `result.write_manifest(...)` without a configuration saves the profile, coverage and selector settings |
| `provenance.json` | versions, platform, reference commit, every fingerprint, source description, peak RSS |
| `coverage.json` | the independent audit and distribution diagnostics |
| `report.html` | a readable report |
| `classes/` | frozen token-to-class mapping, classes, presence targets |
| `run.json` | for CLI selections, the resolved configuration, fit threshold and path to the token index used by `report`, `baseline` and `export` |
| `support_tuning.json` | for an automatic threshold, every trial and the rule that chose between them |
| `subset.extxyz`, `subset.db` or `subset.h5` | optional export from the original sources |

DuckDB recomputes coverage from selected IDs, cached incidence and the
full-pool fitted classes independently of the greedy selector. The audit
includes structure and atom retention, distinct and frequency-weighted token
coverage, presence by family, resolution loss per rung and held-out vocabulary
gaps. Diagnostics compare input and selected distributions for composition,
cell size, geometry, bins, labels and (when enabled) charge. Processing counts
include failures, fallbacks, missing labels and eligibility under both policies.

Exports retrieve source frames in selection order and preserve atom order,
cell, periodicity, supported metadata, arrays and stored results. Calculators
are frozen to their stored values. HDF5 export rejects ASE constraints.
When reopening a run, the CLI refits using the recorded index and settings
and uses the IDs and order in the saved manifest.

</details>

## 7. Execution

Start with a serial run on representative structures. Then compare
[worker counts and batch sizes](periodic-plan.md#choosing-workers-and-batch-size).
Changing the worker count lets you resume existing partitions. Changing
the batch size creates a separate cache.

<details>
<summary>Batch commits, SLURM shards, recovery and memory limits</summary>

Tokenisation streams a deterministic batch plan. Workers write independent
partitions under temporary names and commit them atomically.
`--shard-index/--num-shards` splits the plan across SLURM array tasks, and
`index` merges the shards afterwards. A local pool keeps at most
`max_inflight_batches` batches queued and caps native-library threads per
worker. If a worker dies, the pool is recreated and uncommitted batches are
resubmitted.

Selection checks its estimated working state against `execution.memory_budget`
before building incidence. DuckDB receives half that budget by default and
can spill up to `temporary_disk_budget`. Geometry workers allocate additional
memory. With `resume: false`, tokenisation refuses existing committed
partitions. Use a new work directory for a cold run.

</details>

### 7.1 Small acceptance check and historical scale measurements

The default benchmark uses 1,000 synthetic records, 200 possible tokens and T=5.
A separate [native fixture check](https://github.com/SMTG-Bham/py-envtok/blob/main/examples/quickstart/qualification-results.json)
exercises geometry, worker agreement, restart and export on 20 synthetic
structures. Its peak RSS measures the parent process only.

<details>
<summary>Coarsening and selection timings for 200,000 and one million records</summary>

The following earlier runs measured NumPy coarsening and selection on a
20-core WSL2 workstation. The synthetic pool used Zipf-like token frequencies
and 2–30 sites per record.

| Records | Edges | Tokens | T | Classes | Coarsen | Select | Peak RSS |
|---|---|---|---|---|---|---|---|
| 200,000 | 2.1 M | 19,458 | 50 | 3,345 | 0.8 s | 3.0 s | 0.5 GB |
| 1,000,000 | 10.7 M | 49,656 | 100 | 6,658 | 4.0 s | 17.6 s | 1.3 GB |

Geometry is excluded from these timings. Measure ChemEnv separately on a
pilot that reflects the intended cell sizes and distortions.

</details>
