# OMol25 compression demonstration

An unrestricted cover of 512 native OMol25 training configurations kept
**146 configurations and 3,276 of 10,938 atoms**. It covered all 44 mandatory
element/state targets and 517 modelled SOAP regions. **91.3% of source
environments fell outside the fitted prototype radii**, including sites in
selected configurations.

## Measured results

![OMol25 molecular compression and prototype sensitivity](compression.png)

| Prototype cap | Configurations retained | Atoms retained | Atoms removed | Modeled regions covered | Source environments outside prototype radii |
|---|---:|---:|---:|---:|---:|
| 16 (default) | 146 | 3,276 | 70.0% | 517 / 517 | 9,983 / 10,938 (91.3%) |
| 64 | 279 | 6,122 | 44.0% | 1,339 / 1,339 | 8,532 / 10,938 (78.0%) |

The default cover retained 30.1% of distinct detailed fallback tokens.
Raising the prototype cap to 64 used the same source descriptors and covered
all 44 mandatory targets. On the same 4,096-environment sample, mean
nearest-selected SOAP distance fell from 0.16767 to 0.08557, and the 95th
percentile from 0.40978 to 0.29843. Both audits found a compatible class for
every sampled site.

Random sampling at the default cover's 3,276-atom ceiling gave fewer witnesses
for both chemistry and geometry.

| Selection | Atoms retained | Mandatory targets covered | Modeled regions covered |
|---|---:|---:|---:|
| EnvTok cover | 3,276 | 44 / 44 | 517 / 517 |
| Random, seed 0 | 3,274 | 42 / 44 | 426 / 517 |
| Random, seed 1 | 3,272 | 43 / 44 | 423 / 517 |
| Random, seed 2 | 3,276 | 40 / 44 | 431 / 517 |

All 512 configurations passed ingestion and source comparison, and all
146 exported frames matched atom order, geometry, metadata, charge, spin,
energy and forces. Saved-run audit, restart and feature-cache checks passed.
[Recorded results](results.json) · [MACE comparison after a held-out split](training.md)

## Reproduce

From the repository root, extract the sample from a local OMol25 4M archive,
then run the default and finer-prototype covers.

```bash
uv run --extra omat24 --extra molecular python build_tools/sample_omol.py \
  --archive /path/to/omol25_4M.tar.gz \
  --count 512 --max-atoms 60 \
  --output-directory runs/omol-compression-demo/data

uv run --extra molecular envtok run \
  --config examples/molecular/omol/compression-demo/config.yaml
```

```bash
uv run --extra molecular envtok run \
  --config examples/molecular/omol/compression-demo/config-geometry64.yaml
```

The native sampler needs the ASE-LMDB reader in the `omat24` extra. It stages
`train_4M/data0009.aselmdb` and records hashes and accepted rows under
`runs/omol-compression-demo/data/`. The config revision
`local-4M-shard-95fd3efd85268d39` identifies the sampled shard. Compare it
with the acquisition manifest if using another release. Open `coverage.json`
and `subset.extxyz` in the selection directory printed by each run.

## Budget comparisons

```bash
uv run --extra molecular envtok benchmark \
  --config examples/molecular/omol/compression-demo/config.yaml \
  --fractions 0.25 0.5 --seeds 0
```

The benchmark adds 20 state/size strata to the 44 mandatory targets and
includes a separate full-pool control. Seed 0 gave the following results.

| Atom ceiling | Selector | Configurations | Atoms retained | Mandatory targets covered | Modeled regions covered |
|---|---|---:|---:|---:|---:|
| 25% (2,734 atoms) | Stratified random | 109 | 2,734 | 62 / 64 | 407 / 517 |
| 25% (2,734 atoms) | Token-only | 111 | 2,733 | 64 / 64 | 421 / 517 |
| 25% (2,734 atoms) | Combined | 134 | 2,720 | 64 / 64 | 502 / 517 |
| 50% (5,469 atoms) | Stratified random | 222 | 5,460 | 63 / 64 | 471 / 517 |
| 50% (5,469 atoms) | Token-only | 226 | 5,466 | 64 / 64 | 468 / 517 |
| 50% (5,469 atoms) | Combined | 146 | 3,283 | 64 / 64 | 517 / 517 |

At 25%, combined selection covered every mandatory target (`complete: true`)
and missed 15 geometry regions. At 50%, it exhausted both target sets after
3,283 atoms, below the 5,469-atom ceiling. See `benchmarks.json` and
`benchmarks/` in the run directory for achieved costs and unmet constraints.

## Coverage and geometry

The configuration rejects unknown charge or multiplicity. It uses
H/C/N/O SOAP descriptors and hierarchy support 5. No bond graph is supplied
and perception is disabled, so chemistry uses the graph-unknown channel.
Default refinement fits up to 16 prototypes per class from a reservoir of 256
environments, with assignment radius 0.20. Nearest-selected distances compare
normalised SOAP vectors within compatible classes.

## Source and limitations

The ordered scan retained 512 configurations across ten charge/multiplicity
combinations. Of the first 1,818 rows, 1,159 contained elements outside CHNO
and 147 exceeded 60 atoms. Native `charge` and `spin` supply total charge and
multiplicity. Labels use eV and eV/Å under the `OMol25:native-4M` namespace.
The archive's upstream checksum lacks independent verification. Family IDs
are unverified, so grouping falls back to composition. The bundled
[29-record mirror sample](../README.md) has separate provenance.

The source data use CC BY 4.0. Cite Levine et al., *The Open Molecules 2025
Dataset, Evaluations, and Models*. [Paper](https://arxiv.org/abs/2505.08762) · [Official dataset](https://huggingface.co/facebook/OMol25)
