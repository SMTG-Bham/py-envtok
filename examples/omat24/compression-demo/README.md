# OMat24 compression demonstration

How much detail survives a smaller training set? At a support threshold of
100, EnvTok kept **755 of 1,024 structures** and **5,077 of 6,705 atoms**.
That saved 24.3% of the atoms while preserving every required class and
presence signature. The subset retained **76.7% of distinct full tokens**.

[Recorded results](results.json) · [Reproduce the sweep](#reproduce) · [Training results](training.md)

## Measured results

![OMat24 compression with complete fitted-class and required-presence coverage at four support thresholds](compression.png)

The threshold *T* controls how many distinct training records must support
a signature before EnvTok keeps that level of detail. Raising *T* from 2 to
10 saved 514 atoms on this sample. Raising it from 10 to 100 saved just 37
more. Other pools can produce a different ordering.

<details>
<summary>Compare atom costs, fitted classes and full tokens at all four thresholds</summary>

| T | Structures kept | Atoms kept | Atoms saved | Fitted classes covered | Distinct full tokens covered |
|---|---:|---:|---:|---:|---:|
| 2 | 855 | 5,628 | 16.1% | 1,798 / 1,798 | 85.7% |
| 10 | 767 | 5,114 | 23.7% | 265 / 265 | 77.5% |
| 30 | 757 | 5,089 | 24.1% | 109 / 109 | 76.8% |
| 100 | 755 | 5,077 | 24.3% | 63 / 63 | 76.7% |

Every row covers all fitted classes and required presence signatures.
Each threshold fits a different set of classes. Full-token coverage always
uses the 5,615 distinct tokens in the original pool as its denominator.
The selection at *T* = 100 contains 4,306 of them.

</details>

At the same atom ceiling, all three random subsets also covered all 63
classes. Each missed **452 to 486 required presence signatures**.

<details>
<summary>See what the random subsets missed at the 5,077-atom ceiling</summary>

| Selection | Structures kept | Atoms kept | Missing signatures |
|---|---:|---:|---:|
| EnvTok, T = 100 | 755 | 5,077 | 0 |
| Random, seed 0 | 779 | 5,077 | 472 |
| Random, seed 1 | 760 | 5,076 | 486 |
| Random, seed 2 | 778 | 5,077 | 452 |

The audit counts signatures separately in each family. At *T* = 100,
the required combinations pair the central element with a polyhedron
(1,159), coordination number (751), coordination and compression (1,133),
or coordination and asymmetry (1,541).

</details>

## Reproduce

Use a local OMat24 1M archive for the full sweep. For a smaller run with
bundled data, try the [periodic sample](../small-sample/README.md).

<details>
<summary>Sample 1,024 structures, reuse the token cache and run the baselines</summary>

Run these commands from the repository root. Replace the archive path with
your local file. The [configuration](config.yaml) sets *T* = 100.

```bash
uv run --extra omat24 python build_tools/sample_omat24.py \
  --archive /path/to/omat24_1M.tar.gz \
  --train 1024 --development 8 --max-atoms 20 \
  --output-directory runs/omat24-compression-demo/data

config=examples/omat24/compression-demo/config.yaml
uv run --extra omat24 envtok run --config "$config"
uv run --extra omat24 envtok sweep --config "$config" --min-support 2 10 30 100
```

Read `sweep_summary.json` in `runs/omat24-compression-demo/pipeline/`.
Each selection directory contains its own audit. The full run also exports
`subset.extxyz`. Set `run_dir` to the path printed as `selection` by
`envtok run` and compare three random samples against that selection.

```bash
uv run --extra omat24 envtok baseline --run "$run_dir" --seeds 0 1 2
```

Open `baselines/summary.json` in the selection directory for the actual
atom costs. The `coverage.json` in each seed’s directory lists examples
of missing signatures.

</details>

## Interpret the results

These results describe **small cells from one ordered training shard**.
All 1,024 structures had distinct parent IDs and passed tokenisation.
All 755 exported frames matched the source atom order, geometry, metadata,
energies, forces and stresses.

<details>
<summary>Check the inclusion rules and development split</summary>

Of 1,526 rows scanned, the sampler excluded 453 with La–Lu or Ac–Lr,
38 with more than 20 atoms and three with repeated parents. It reserved
eight additional training records for development. This sweep left those
eight unused.

</details>

Coverage alone cannot establish predictive accuracy. The separate
[training comparison](training.md) holds out parents before fitting new
covers and compares MACE force and energy errors.

The source data use CC BY 4.0. The acquisition manifest records local hashes
and native IDs. [Attribution and archive provenance](../small-sample/README.md)
