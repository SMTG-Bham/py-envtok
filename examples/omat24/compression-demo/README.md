# OMat24 compression demonstration

At T=100, EnvTok kept **755 of 1,024 structures and 5,077 of 6,705 atoms**
from a native OMat24 training shard. All structures had distinct parent IDs
and passed tokenisation. The subset removed 24.3% of atoms while retaining
76.7% of distinct full tokens.

## Measured results

![OMat24 compression: 755 of 1,024 structures and 5,077 of 6,705 atoms retained, with complete fitted-class and required-presence coverage](compression.png)

| T | Structures retained | Atoms retained | Atoms removed | Distinct full-token coverage |
|---|---:|---:|---:|---:|
| 2 | 855 | 5,628 | 16.1% | 85.7% |
| 10 | 767 | 5,114 | 23.7% | 77.5% |
| 30 | 757 | 5,089 | 24.1% | 76.8% |
| 100 | 755 | 5,077 | 24.3% | 76.7% |

Every row covered all fitted classes and required presence signatures. At
T=100 there were 63 classes and four presence families with 1,159, 751, 1,133
and 1,541 signatures respectively (element paired with polyhedron, coordination,
coordination/compression and coordination/asymmetry). The full-token denominator
was 5,615. All 755 exported frames matched their source geometry, order, metadata
and energy, force and stress labels.

Random subsets at the same atom ceiling kept 5,077, 5,076 and 5,077 atoms for
seeds 0, 1 and 2. Each covered the 63 classes but missed 472, 486 and 452
family-tagged presence signatures respectively. [Recorded comparisons](results.json)

## Reproduce

From the repository root, sample the local archive, run the default cover and
sweep T using the same token cache.

```bash
uv run --extra omat24 python build_tools/sample_omat24.py \
  --archive /path/to/omat24_1M.tar.gz \
  --train 1024 --development 8 --max-atoms 20 \
  --output-directory runs/omat24-compression-demo/data

uv run --extra omat24 envtok run \
  --config examples/omat24/compression-demo/config.yaml

uv run --extra omat24 envtok sweep \
  --config examples/omat24/compression-demo/config.yaml \
  --min-support 2 10 30 100
```

Read `sweep_summary.json` under `runs/omat24-compression-demo/pipeline/`.
Each selection directory holds its audit. The full run also exports
`subset.extxyz`. Use the printed T=100 directory to reproduce the baselines.

```bash
uv run --extra omat24 envtok baseline \
  --run "runs/omat24-compression-demo/pipeline/selection-T100-<fingerprint>" \
  --seeds 0 1 2
```

## Interpret the results

T controls the distinct-record support for retaining detail. This sweep
retained fewer atoms at higher T, but a different pool can yield a different
ordering. The 1,526-row scan excluded 453 La–Lu/Ac–Lr records, 38 cells over
20 atoms and three repeat parents. Eight additional training-partition records
were reserved for development and unused here. These results describe small
cells in one ordered training shard. A separate experiment holds out parents
before fitting new covers and compares MACE force and energy errors.
[Training results](training.md)

The source data use CC BY 4.0. The acquisition manifest records local hashes
and native IDs. [Attribution and archive provenance](../small-sample/README.md)
