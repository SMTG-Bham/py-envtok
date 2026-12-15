# EnvTok specification

The periodic pipeline tokenises validated records, fits classes on the eligible
training split, selects intact structures by atom cost, audits the subset and
optionally exports the originals. Structure retention, atom retention and
held-out model accuracy are separate measurements.

## 1. Profile `reference-723696d`

The profile follows upstream commit `723696de2c26584b8a907ef900690c0caf3c7b68`.
The package freezes the library defaults in `envtok.profiles.reference` and
checks them against the pinned reference environment. Stable record-ID tie
breaks can change the selected IDs. [Upstream source](https://github.com/em819/omat24-chemenv-subset/tree/723696de2c26584b8a907ef900690c0caf3c7b68) · [Discrepancy log](discrepancies.md) · [Fixture generation](https://github.com/SMTG-Bham/py-envtok/blob/main/build_tools/reference/README.md)

### 1.1 Geometry

| Setting | Value |
|---|---|
| Structure refinement | `none`: the original cell and atom order are analysed |
| Centring | `centroid`, central site included in the centroid |
| ChemEnv sites | every site (`only_cations=False`) |
| Voronoi | `maximum_distance_factor=2.0`, `minimum_angle_factor=0.05`, normalized distance and angle tolerances 0.05 and 0.03, `optimization=2` |
| Strategy | `SimplestChemenvStrategy`: angle cutoff 0.3, `additional_condition=1`, CSM cutoff 10, measure `csm_wcs_ctwcc` |
| Neighbour sets | normalized distance cutoffs 1.4 (default) and 1.7 (extended) |
| Extended set adopted | if a contact it adds has normalized `VoronoiNN(tol=0)` solid-angle weight ≥ 0.45 |
| Added-contact comparison | multiset of (element, distance rounded to 0.01 Å); weight is the largest Voronoi weight of a matching key |
| Rescue | `CrystalNN` with its default settings when ChemEnv assigns no environment |
| Symmetry reuse | `SpacegroupAnalyzer(symprec=0.01, angle_tolerance=5)` orbits, with all-site fallback |

EnvTok computes ChemEnv environments once per structure and evaluates both
cutoffs. Each contact retains its periodic image. Neighbour composition,
geometry, compression and asymmetry all use the chosen contact set.
Symmetry-equivalent sites share geometry but retain their individual moments.
If orbit detection fails, EnvTok analyses every site and records the fallback.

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

### 1.2 Raw measurements

For each contact *j* of site *i*, with displacement `r_ij`, distance `d_ij`
and Cordero covalent radii `R_i` and `R_j`:

```text
q_ij  = d_ij / (R_i + R_j)
rho_i = min_j q_ij
A_i   = | sum_j exp(-(q_ij - 1) / 0.1) * r_ij / d_ij |
```

`A` is not normalised by coordination number. The minimum is taken over
normalized distances. The radius table is frozen from ASE 3.25.0
(`cordero2008/ase-3.25.0`) and covers Z ≤ 96 only. ASE's placeholders for
heavier elements are never used. Contacts without a radius, and zero-length
contacts, are skipped. If no contact remains, ρ and A are undefined.

### 1.3 Token

A full site token is the typed tuple

`(central_element, moment, neighbours, geometry, csm_bin, dmin_bin, asym_bin)`

| Field | Definition |
|---|---|
| `moment` | `round(abs(initial_magmom))`, rounding ties to even; 0 when the record has no initial moments; `NA` for every site when `magnetic_policy: disabled` |
| `neighbours` | sorted (element, count) pairs of the chosen set; `None` (`INVALID`) when no usable set exists |
| `geometry` | ChemEnv symbol (for example `O:6` or `BO_1:8`), `UNKNOWN:<cn>` for a known set without a fitted polyhedron, or `INVALID` |
| `csm_bin` | 0 if CSM ≤ 1; 1 if ≤ 5; 2 if < 10; otherwise 3 (a NaN CSM lands in 3, as in the reference). Undefined when ChemEnv gives no CSM |
| `dmin_bin` | ρ: 0 below 0.60; 1 for [0.60, 0.70); 2 for [0.70, 0.85); 3 for [0.85, 1.15); 4 at or above 1.15 |
| `asym_bin` | A: 0 below 1; 1 for [1, 3); 2 at or above 3 |

In the interchange key `E_spin_nb_poly_f5_dmin_abin`, undefined bins use
`999` and a disabled moment uses `NA`. For example, `Fe_0_Cl-O-O-O_T:4_3_1_2`
has three oxygen neighbours and one chlorine neighbour. The parser anchors
the outer fields to allow underscores inside polyhedron names and requires
sorted neighbours. Moment-aware profiles require collinear scalar moments.
Net charge has its own optional field (§1.7).

### 1.4 Signature fields

Rungs and presence families join token fields with `|`. Tests compare these projections
with the upstream SQL in DuckDB.

| Field | Definition |
|---|---|
| `poly_reliable` (G*) | the geometry when `csm_bin ∈ {0, 1}`, otherwise `UNCL` (including an undefined CSM) |
| `nb_binned` (H(L)) | sorted `element:bin` labels, with multiplicity bins `1`, `2`, `34`, `56`, `7p` |
| `nbset` (U(L)) | sorted distinct neighbour elements |
| `cn_sig` | the coordination number, or `NA` for an invalid or empty neighbour set (so a placeholder can never pass as CN = 1) |

### 1.5 Ladder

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

### 1.6 Presence families

These signatures are repaired after pruning, in this order, with no support
threshold.

| Family | Signature fields |
|---|---|
| `F_elem_poly` | elem \| poly_reliable |
| `F_elem_cn` | elem \| cn_sig |
| `F_elem_cn_dmin` | elem \| cn_sig \| dmin |
| `F_elem_cn_abin` | elem \| cn_sig \| a_bin |

### 1.7 Net-charge extension (opt-in)

Set `tokenizer.charge_policy` in YAML or call
`envtok.with_net_charge(profile, policy, key=...)` in Python to enable the
`+net-charge` profile variant.

| Policy | Charge field |
|---|---|
| `disabled` (default) | none: the reference token |
| `net_round` | `round(q)` of the record's net charge q, ties to even, sign kept (−1.5 → −2, 2.5 → 2). A tokenised record without a charge fails with reason `missing_charge` |
| `net_round_zero_if_missing` | as `net_round`, but a record without a charge is treated as neutral and counted as `defaulted` |

The index reads one cell charge from cached scalar metadata under
`tokenizer.charge_key` (default `charge`). Strings, booleans and values with magnitude ≥ 2⁵³ fail as
`invalid_charge`. Metadata ingestion drops non-finite floats, so they count
as missing. Every site receives the same rounded charge. For example,
`Fe_0_q-1_Cl-O-O-O_T:4_3_1_2` has charge −1. The parser rejects noncanonical
forms such as `q+1`, `q01` and `q-0`.

The extended ladder has 12 identity levels in each of three modifier states.

| # | Rung | Signature fields |
|---|---|---|
| 0 | `R0_full` | elem \| spin \| charge \| nb \| poly \| f5 \| dmin \| a_bin |
| 1 | `R1dA_drop_f5` | elem \| spin \| charge \| nb \| poly \| dmin \| a_bin |
| 2 | `R1qdA_drop_charge` | elem \| spin \| nb \| poly \| dmin \| a_bin |
| 3 … 11 | `R2dA_drop_spin` … `R8dA_elem` | as reference rungs 2 … 10 |
| 12 … 23 | `R0A`, `R1A_drop_f5`, `R1qA_drop_charge`, `R2A_drop_spin` … | the same with `a_bin` only |
| 24 … 35 | `R0`, `R1_drop_f5`, `R1q_drop_charge`, `R2_drop_spin` … | the same with no modifier |

Charge distinguishes classes at the two finest identity levels and drops
at `R1q`. The four presence families still use their reference fields.
Use `selection.stratify_by: [charge]` when each charge state needs its own
complete cover regardless of support.

Charge failures leave the indexed vocabulary and incidence. The `failures`
table records the stage and reason. Indexed structures retain `net_charge`,
rounded `charge` and `charge_source` (`supplied`, `defaulted`, `missing`,
`invalid` or `disabled`). Use `envtok inspect` to sample these sources.

## 2. Coverage classes

Fit on `ok` records in `coverage.split` (default `train`) that pass the
invalid-site policy. Start with their distinct full tokens.

1. Project each unresolved token to the current rung's signature.
2. Count the distinct eligible records supplying each signature. Multiple sites
   or unresolved tokens with the same signature in one record count once.
3. Assign signatures with support ≥ T to classes keyed by `(rung, signature)`.
   Remove their tokens before counting support at the next rung.
4. Assign remaining tokens to their terminal per-element classes regardless of
   support. Dense class IDs follow sorted `(rung, signature)` order.

T is an integer ≥ 2 (upstream `n_coverage + 1` for single coverage). Refit
from full tokens for each T. The ladder can reintroduce detail, so atom cost
can rise or fall across a sweep. Held-out tokens use exact lookup in the fitted
mapping. Unseen tokens count as out of vocabulary.

The `memory` backend counts incidence with NumPy. `duckdb` aggregates Parquet
on disk. Both implement the same counting rules. `auto` chooses DuckDB above
50 million incidence edges.

## 3. Selection (`mode: cover`)

The periodic selector covers fitted classes at low total atom cost. It uses
each record's original atom count and the following default sequence.

1. Include `required_records` (`reason=user`) and the sole suppliers of any
   class (`mandatory`).
2. Add the record with the most newly covered classes per atom (`cover`).
   Break ties by fewer atoms, then lower stable rank.
3. With `prune: true`, visit largest records first, breaking ties by rank.
   Remove a record if its classes remain covered. Repeat until stable and
   keep every user-required record.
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

`stratify_by: [keys]` fits and selects within each metadata stratum. The union
is audited globally and each stratum against its own fitted classes.
Periodic `mode: budget` raises `NotImplementedError`. Upstream's
`n_coverage > 1` counts site multiplicities and is omitted here.

## 4. Records, adapters and eligibility

| Field | Contract |
|---|---|
| `record_id` | `dataset@revision:shard:key` by default. `namespaced_native_id` gives `dataset@revision:native_id`, and duplicate native IDs are rejected |
| `source_ref` | dataset, revision, shard, native key or frame, and optional native ID (for example OMat24 `sid`) |
| `atoms` | species, positions, cell and periodicity, unmodified |
| `natoms` | original atom count, which is the selection cost |
| `split` | constant per source, or read from an `info` key |
| `group_id` | from an `info` key when configured |
| `metadata` | JSON-scalar `info` entries (charge, method, temperature and so on) |
| `labels` | energy, forces and stress from stored calculator results, `info` or `arrays`, with declared units; EnvTok never converts units |

The adapters are an in-memory ASE iterable (spoolable to extxyz), extxyz
(byte-offset index, with compressed files read sequentially or staged), ASE
databases, and OMat24 ASE-LMDB shards. The OMat24 shards are read natively
with `ase-db-backends` and opened read-only and lock-free. Rows go through
`_get_row`, then `toatoms`, then `info.update(row.data)`, as in fairchem's
`AseDBDataset`.

**Accounting.** Every discovered record ends as `ok`, `excluded` or `failed`.
Records are never skipped silently.

- `failed`: unreadable records, invalid species, non-finite positions,
  degenerate cells and noncollinear moments. Under a net-charge profile, a
  record without a usable charge also fails, at index time (§1.7).
- `excluded`: unsupported periodicity, and corpus element exclusions applied
  before geometry. The presets are `general`, with no exclusions, and
  `omat24-study`, which excludes exactly La–Lu and Ac–Lr. `exclude_z_at_least`
  provides a Z ≥ 89 policy.
- `invalid_record_policy`: `quarantine`, the default, makes records with
  INVALID sites ineligible. `reference` keeps them with sentinel tokens. Both
  eligible denominators are reported.

Close contacts and large forces are never filtered.

## 5. Storage and fingerprints

```text
<workdir>/cache/<cache-key>/cache.json, plan.json
<workdir>/cache/<cache-key>/partitions/part-NNNNNN/{structures,sites,neighbours,failures}.parquet + _COMMITTED.json
<workdir>/cache/<cache-key>/tokens/<token-key>/{structures,tokens,structure_tokens,site_tokens,failures}.parquet + index.json
<workdir>/selection-T<T>-<selection-fingerprint>/
```

| Fingerprint | Covers |
|---|---|
| source | adapter kind; file identities (size, mtime, optional SHA-256); record options |
| geometry | geometry settings, radius table, asymmetry λ, moment policy, backend versions, implementation version |
| corpus | element exclusions applied before geometry |
| token | geometry fingerprint, bins, moment policy; the charge policy and key only when the charge field is enabled |
| classes | index, split, invalid-record policy, stratum, ladder, presence families, T |
| selection | classes plus every selector setting |

The cache key includes source, geometry and corpus fingerprints, batch size
and neighbour retention. Each partition must match that key. Changing bins
or the charge field rebuilds the token index from cached measurements and
metadata. A new threshold reuses that index. Changing the moment policy,
radii or asymmetry decay length changes the geometry fingerprint. With moments
disabled, geometry analysis sees zero moments and accepts vector-moment inputs.

Raw site scalars are always stored. `cache_raw_measurements: true` also saves
image-resolved neighbour vectors. Token IDs follow sorted canonical token keys
over the entire cache, independent of worker order or partitioning.

## 6. Output contract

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
| `subset.extxyz` or `.db` | optional export from the original sources |

DuckDB recomputes coverage from selected IDs, cached incidence and the
full-pool fitted classes independently of the greedy selector. The audit
includes structure and atom retention, distinct and frequency-weighted token
coverage, presence by family, resolution loss per rung and held-out vocabulary
gaps. Diagnostics compare input and selected distributions for composition,
cell size, geometry, bins, labels and (when enabled) charge. Processing counts
include failures, fallbacks, missing labels and eligibility under both policies.

Exports retrieve source frames in selection order and preserve atom order,
cell, periodicity, supported metadata, arrays and stored results. Calculators
are frozen to their stored values. To reopen a CLI run, keep the selection
directory and token cache. The CLI refits using the recorded index and settings
and uses the IDs and order in the saved manifest. Export also needs the source.
[Worked audit](../examples/quickstart/README.md)

## 7. Execution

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

### 7.1 Small acceptance check and historical scale measurements

The default benchmark uses 1,000 synthetic records, 200 possible tokens and T=5.
A separate [native fixture check](https://github.com/SMTG-Bham/py-envtok/blob/main/examples/quickstart/qualification-results.json)
exercises geometry, worker agreement, restart and export on 20 synthetic
structures. Its peak RSS measures the parent process only.

The following earlier runs measured NumPy coarsening and selection on a
20-core WSL2 workstation. The synthetic pool used Zipf-like token frequencies
and 2–30 sites per record.

| Records | Edges | Tokens | T | Classes | Coarsen | Select | Peak RSS |
|---|---|---|---|---|---|---|---|
| 200,000 | 2.1 M | 19,458 | 50 | 3,345 | 0.8 s | 3.0 s | 0.5 GB |
| 1,000,000 | 10.7 M | 49,656 | 100 | 6,658 | 4.0 s | 17.6 s | 1.3 GB |

Geometry is excluded from these timings. Measure ChemEnv separately on a
pilot that reflects the intended cell sizes and distortions.
