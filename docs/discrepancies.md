# Discrepancy log

To reproduce a periodic selection, check the **coarsening ladder**, **eligible
records** and **tie breaks** first. EnvTok's `reference-723696d` profile follows
[the reference implementation](https://github.com/em819/omat24-chemenv-subset/tree/723696de2c26584b8a907ef900690c0caf3c7b68).
The paper, the implementation and EnvTok differ in the following ways.
[Periodic specification](specification.md)

## 1. Paper v1 versus the reference code

The paper lists 13 rungs. The implemented ladder uses 33. This can change
the class assigned to a rare token even when both methods start with the
same geometry.

<details>
<summary>Compare the ladder, magnetic rounding, presence checks and element filters</summary>

| Topic | Paper v1 (arXiv:2610.14392v1) | Reference code |
|---|---|---|
| Ladder | Table S1 lists 13 rungs | 33 rungs, with 11 identity levels repeated for each of three modifier states |
| Magnetic field | Integer-rounded moment, tie rule unspecified | `round(abs(initial_magmom))`, ties to even |
| Geometry presence | Element and polyhedron | Element and reliability-adjusted polyhedron, with poor or undefined fits mapped to `UNCL` |
| Presence repair | Lists families | Processes four families in order, maximising new signatures and breaking ties by fewer atoms, then lower internal index |
| Actinide filter | Z ≥ 89 | Ac–Lr inclusive. Both also exclude La–Lu. |

`paper_table_s1_ladder()` exposes the paper's ladder for comparison. One
test fixture maps to `R0A` under the code's ladder and `R8A_elem` under the
paper's. A full `paper-v1` profile is unimplemented. [Coarsening tests](https://github.com/SMTG-Bham/py-envtok/blob/main/tests/test_coarsen.py)

</details>

## 2. Modern stack versus the reference environment

All token keys matched on the 20-structure fixture. Close to a bin boundary,
small differences in the geometry fit can still change a token.

<details>
<summary>Check library versions, numerical tolerances and high-coordination fits</summary>

The recorded comparison used Python 3.10.13, ASE 3.25.0, pymatgen 2025.6.14,
NumPy 2.2.6, SciPy 1.15.3 and spglib 2.6.0 for the reference. The comparison
stack used Python 3.14, ASE 3.29, pymatgen/core 2026.10, NumPy 2.4, SciPy 1.18
and spglib 2.8. [Golden-fixture provenance](https://github.com/SMTG-Bham/py-envtok/blob/main/build_tools/reference/README.md)

| Check on 20 structures / 76 sites | Result |
|---|---|
| Relied-on library defaults, token keys, symmetry representatives and 1.4/1.7 neighbour choices | Matched, with no allowlisted token discrepancies |
| Raw CSM, minimum and maximum distance ratio, and asymmetry | Matched within 1e-9 across stacks, with observed differences around 1e-16. The port and vendored functions on the same modern stack matched bit for bit. |
| Reference SQL on DuckDB 2.0 | Matched DuckDB 1.4.2 results with `SET lambda_syntax = 'ENABLE_SINGLE_ARROW'` |

Fixtures include distorted and mixed-ligand sites, underscore geometry names,
`UNKNOWN:14`, CrystalNN rescue, missing radii, magnetic rounding ties,
self-images and extended-cutoff contacts. Tests cover worker counts, symmetry
reuse, rigid motions, permutations and wrapping. Some high-coordination fits
use a random permutation fallback. EnvTok seeds each such fit on verified
pymatgen versions. A different record ID, an unseeded upstream run or another
stack can change a raw CSM and, near a bin boundary, the token.
[Geometry checks](specification.md#11-geometry)

</details>

## 3. Deliberate differences from the reference implementation

EnvTok defaults to the `general` preset, quarantines invalid sites and breaks
ties by stable record ID. For the reference study's element filters, invalid
site policy and tie order, use these settings in your periodic YAML.

```yaml
corpus:
  preset: omat24-study
  invalid_record_policy: reference
selection:
  tie_break: natoms_then_native_id
```

<details>
<summary>Compare record identity, selection, geometry, caching and token rules</summary>

| Area | Package behaviour and consequence |
|---|---|
| Material identity | IDs include dataset, revision, shard and source key. Upstream groups by `sid`. The alternative native-ID policy rejects duplicates. |
| Tie breaks and scores | Default ties use sorted stable IDs. `natoms_then_native_id` follows upstream native-ID ordering. EnvTok compares gains exactly using bounded float64 keys or fractions, avoiding upstream float32 near-ties. |
| Cost | Original atom count replaces the token-count row sum. They agree when every atom contributes one token. |
| Eligibility | `general` allows all elements and `quarantine` excludes records with invalid sites. For upstream treatment, choose `omat24-study` and `invalid_record_policy: reference`. Reports give both eligibility denominators. |
| Failures | Records carry failure stage, category and message. A ChemEnv setup exception triggers CrystalNN rescue. Upstream could abort the MPI task. |
| Geometry input | A clean structure copy carries numbers, positions, cell, periodicity and the moment site property. Stored labels stay out of geometry. Warnings are captured per record. |
| ChemEnv scoring | On verified pymatgen versions, EnvTok applies the same rounded-distance multiset and Voronoi prominence test before scoring distinct cutoff sets. The discarded fit is skipped. Both cutoffs remain available for comparisons against full scoring. |
| Cached measurements | Always store raw CSM, distance ratios and asymmetry. `cache_raw_measurements` controls neighbour vectors. Re-binning reuses raw scalars. |
| OMat24 reader | Read native ASE-LMDB with `ase-db-backends` using fairchem's row-to-atoms sequence. |
| Token grammar | Require sorted neighbour lists for canonical keys. |
| Coarsening | NumPy and DuckDB both count distinct supporting records and are tested against the upstream SQL. |
| Coverage options | Optional `prune_after_repair` preserves fitted classes and presence signatures. Upstream has no final prune. Its `n_coverage > 1` counts site multiplicities and is omitted here. |
| Moments and charge | Disabling moments changes the geometry fingerprint. Optional net charge extends the token and ladder at indexing time. [Charge extension](specification.md#17-net-charge-extension-opt-in) |

DuckDB 2.0 supplies the Arrow result API used here. The OMat24 extra requires
LMDB 1.7.5 or later for CPython 3.14 wheel support. See the
[project metadata](../pyproject.toml) for dependency bounds.

</details>
