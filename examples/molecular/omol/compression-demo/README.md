# OMol25 compression demonstration

EnvTok kept **146 of 512 configurations** and **3,276 of 10,938 atoms** in
an unrestricted cover. The subset represents all 44 mandatory element and
state targets and all 517 modelled geometry regions.

How much geometry does that leave out? **91.3% of source environments** fall
outside the fitted prototype radii, including some sites in selected
configurations. Increasing the number of prototypes improves the match
at a higher atom cost.

[Recorded results](results.json) · [Reproduce the covers](#reproduce) · [Compare atom budgets](#budget-comparisons) · [MACE comparison after a held-out split](training.md)

## Measured results

![OMol25 compression and the effect of raising the prototype cap from 16 to 64](compression.png)

Both runs cover all 44 mandatory targets. Raising the prototype cap from
16 to 64 increases the cost to **6,122 atoms** and cuts the mean distance
to a compatible selected environment by about half.

<details>
<summary>Compare geometric coverage, distances and atom savings at both caps</summary>

| Prototype cap | Configurations kept | Atoms kept | Atoms saved | Modelled regions covered | Environments outside prototype radii |
|---|---:|---:|---:|---:|---:|
| 16 (default) | 146 | 3,276 | 70.0% | 517 / 517 | 9,983 / 10,938 (91.3%) |
| 64 | 279 | 6,122 | 44.0% | 1,339 / 1,339 | 8,532 / 10,938 (78.0%) |

The two covers used the same source descriptors. On the same sample of
4,096 environments, mean nearest-selected SOAP distance fell from 0.16767
to 0.08557, and the 95th percentile from 0.40978 to 0.29843. Both audits
found a compatible class for every sampled site.

The default cover retained 30.1% of distinct detailed fallback tokens.
All 512 configurations passed ingestion and source comparison. The 146
exported frames matched the source atom order, geometry, metadata, charge,
spin, energy and forces. Saved-run audit, restart and feature-cache checks
also passed.

</details>

<details>
<summary>Compare three random subsets at the default 3,276-atom ceiling</summary>

Each random subset missed at least one mandatory target and at least
86 modelled geometry regions.

| Selection | Atoms kept | Mandatory targets covered | Modelled regions covered |
|---|---:|---:|---:|
| EnvTok cover | 3,276 | 44 / 44 | 517 / 517 |
| Random, seed 0 | 3,274 | 42 / 44 | 426 / 517 |
| Random, seed 1 | 3,272 | 43 / 44 | 423 / 517 |
| Random, seed 2 | 3,276 | 40 / 44 | 431 / 517 |

</details>

## Reproduce

Use a local OMol25 4M archive for these runs. To try the workflow without
an archive, start with the [bundled 29-record sample](../README.md).

<details>
<summary>Extract 512 configurations and run the two prototype settings</summary>

From the repository root, replace the archive path with your local file.
The native sampler uses the ASE-LMDB reader from the `omat24` extra.

```bash
uv run --extra omat24 --extra molecular python build_tools/sample_omol.py \
  --archive /path/to/omol25_4M.tar.gz \
  --count 512 --max-atoms 60 \
  --output-directory runs/omol-compression-demo/data
```

The sampler stages `train_4M/data0009.aselmdb` and records hashes and
accepted rows under `runs/omol-compression-demo/data/`. The configuration
revision `local-4M-shard-95fd3efd85268d39` identifies the sampled shard.
Compare it with the acquisition manifest if using another release.

Run the [default cover](config.yaml) and the [64-prototype cover](config-geometry64.yaml).
Open `coverage.json` and `subset.extxyz` in each printed selection directory.

```bash
uv run --extra molecular envtok run \
  --config examples/molecular/omol/compression-demo/config.yaml

uv run --extra molecular envtok run \
  --config examples/molecular/omol/compression-demo/config-geometry64.yaml
```

</details>

## Budget comparisons

The benchmark adds 20 state and size constraints to the 44 mandatory
targets. With a **25% ceiling**, combined selection covers all 64 mandatory
targets and misses 15 geometry regions. With a **50% ceiling**, it covers
both target sets after 3,283 atoms, well below the 5,469-atom limit.

<details>
<summary>Repeat the six budgeted selections and compare coverage at seed 0</summary>

After extracting the sample, run the benchmark from the repository root.
It also includes a full-pool control.

```bash
uv run --extra molecular envtok benchmark \
  --config examples/molecular/omol/compression-demo/config.yaml \
  --fractions 0.25 0.5 --seeds 0
```

| Atom ceiling | Selector | Configurations | Atoms kept | Mandatory targets covered | Modelled regions covered |
|---|---|---:|---:|---:|---:|
| 25% (2,734 atoms) | Stratified random | 109 | 2,734 | 62 / 64 | 407 / 517 |
| 25% (2,734 atoms) | Token-only | 111 | 2,733 | 64 / 64 | 421 / 517 |
| 25% (2,734 atoms) | Combined | 134 | 2,720 | 64 / 64 | 502 / 517 |
| 50% (5,469 atoms) | Stratified random | 222 | 5,460 | 63 / 64 | 471 / 517 |
| 50% (5,469 atoms) | Token-only | 226 | 5,466 | 64 / 64 | 468 / 517 |
| 50% (5,469 atoms) | Combined | 146 | 3,283 | 64 / 64 | 517 / 517 |

Check `benchmarks.json` and `benchmarks/` in the run directory for actual
costs and unmet constraints. The flag `complete: true` applies to mandatory
targets. Check the region counts separately.

</details>

## Coverage and geometry

Each prototype represents a local geometry. Covering every fitted region
still leaves an open question about sites beyond those regions. The
nearest-selected distance measures how closely a compatible selected site
matches a source site. Smaller distances mean a closer match.

<details>
<summary>Inspect the chemistry, descriptor and prototype settings</summary>

The configuration rejects unknown charge or multiplicity and sets hierarchy
support to 5. The sample has no supplied bond graph and perception is disabled,
so chemistry uses the graph-unknown channel.

The default configuration fits up to 16 prototypes per class from a
reservoir of 256 environments, with an assignment radius of 0.20. The
distance audit compares normalised SOAP vectors for H, C, N and O within
compatible classes.

</details>

## Source and limitations

The ordered sample covers ten charge and multiplicity combinations in one
training shard. Family IDs are unverified, so grouping falls back to
composition. The upstream archive checksum lacks independent verification.
These coverage results alone cannot establish model accuracy.

<details>
<summary>Check the row filters, field mapping and label units</summary>

Of the first 1,818 rows, 1,159 contained elements outside CHNO and 147
exceeded 60 atoms. The sampler kept the remaining 512 configurations.
Native `charge` and `spin` supply total charge and multiplicity. Labels
use eV and eV/Å under the `OMol25:native-4M` namespace. The bundled mirror
sample has separate provenance.

</details>

The source data use CC BY 4.0. Cite Levine et al., *The Open Molecules 2025
Dataset, Evaluations, and Models*. [Paper](https://arxiv.org/abs/2505.08762) · [Official dataset](https://huggingface.co/facebook/OMol25)
