# OMol25 compression with MACE training

With up to 64 geometry prototypes per class, EnvTok kept **2,918 of 6,134
training atoms** and cut median fit time from **246.0 to 112.1 seconds**.
Mean held-out force error rose **1.7%** relative to the full pool. One of
the three initialisations exceeded the 10% error threshold.

[Per-seed results and training traces](training-results.json) · [Reproduce the comparison](#reproduce) · [Compression sweep](README.md)

## Measured training results

![OMol25 training atoms, fit time, held-out force errors and seed-0 training curves](training.png)

The smaller cap of 16 saved **86.6% of atoms**. The root mean squared error
(RMSE) for forces rose **33.2% on average**. For one seed, predicting zero
force would have done better. All three models at cap 64 beat both the
zero-force RMSE of 1.076855 eV/Å and their own initial predictions.

The curves show training errors for seed 0 alongside final holdout metrics.
The experiment varied initial weights on one development split with fixed
subsets. Convergence and simulation accuracy remain untested.

<details>
<summary>Compare fit times, energy and force errors, and paired results by seed</summary>

Each row uses the same 79 held-out configurations. Errors show the mean ±
sample standard deviation across seeds 0, 1 and 2. Fit times cover the
optimiser loop.

| Training selection | Training atoms | Median fit time (s) | Force RMSE (eV/Å) | Energy RMSE (eV/atom) |
|---|---:|---:|---:|---:|
| Full pool | 6,134 | 246.0 | 0.7527 ± 0.0824 | 0.1243 ± 0.0036 |
| EnvTok, cap 16 | 825 | 30.2 | 1.0028 ± 0.2271 | 0.1185 ± 0.0317 |
| EnvTok, cap 64 | 2,918 | 112.1 | 0.7653 ± 0.0679 | 0.1328 ± 0.0088 |
| Stratified random | 822 | 33.3 | 1.0798 ± 0.0341 | 0.2158 ± 0.0089 |

For each seed, divide the subset's force RMSE by the full pool's force RMSE
using the same initial weights. A ratio of 1.10 means 10% higher error.
The headline percentages compare the means across seeds.

| Selection | Seed 0 ratio | Seed 1 ratio | Seed 2 ratio | Seeds at or below 1.10 |
|---|---:|---:|---:|---:|
| EnvTok, cap 16 | 1.251 | 1.810 | 1.007 | 1 / 3 |
| EnvTok, cap 64 | 1.042 | 1.205 | 0.840 | 2 / 3 |
| Stratified random | 1.567 | 1.538 | 1.237 | 0 / 3 |

</details>

## Frozen training and development data

The model uses positions and elements. The experiment therefore focuses on
the **366 neutral singlets** in the [512-configuration sample](README.md).
It uses 287 for training and 79 for development. The partitions share no
compositions or record IDs. Reaction and trajectory families are unverified.

<details>
<summary>Check the composition split, atom counts and element coverage</summary>

The neutral singlets contain 7,640 atoms. The runner groups them by
composition and splits them with seed 20261105 before fitting targets or
selecting covers. Both partitions contain H, C, N and O and come from the
official training source.

| Partition | Configurations | Atoms | Distinct compositions |
|---|---:|---:|---:|
| Training | 287 | 6,134 | 215 |
| Development holdout | 79 | 1,506 | 59 |

</details>

## Training subsets

All four selections cover **all six mandatory targets**. At cap 16, EnvTok
also covers all 66 fitted geometry regions. A stratified random sample with
nearly the same atom count covers just 19. Even at cap 64, **91.0% of source
environments** fall outside every prototype radius.

<details>
<summary>Compare atom costs, fitted regions and sites beyond the prototype radii</summary>

Both covers use hierarchy support 5, region radius 0.20 and a reservoir of
256 environments per class. Only the prototype cap differs. Stratified
random selection uses seed 0, groups by state and size, and uses the cap-16
atom ceiling.

| Selection | Configurations | Training atoms | Atoms removed | Mandatory targets covered | Modelled regions covered |
|---|---:|---:|---:|---:|---:|
| Full pool | 287 | 6,134 | 0.0% | 6 / 6 | 66 / 66 |
| EnvTok, cap 16 | 47 | 825 | 86.6% | 6 / 6 | 66 / 66 |
| EnvTok, cap 64 | 146 | 2,918 | 52.4% | 6 / 6 | 258 / 258 |
| Stratified random | 33 | 822 | 86.6% | 6 / 6 | 19 / 66 |

Full-pool and random coverage use the cap-16 targets. Of 6,134 source
environments, 5,938 (96.8%) at cap 16 and 5,583 (91.0%) at cap 64 lie
outside every prototype radius. These counts include sites in selected
configurations.

</details>

## Matched models and measurements

All 12 models trained for 1,000 full-batch updates. Smaller subsets reduce
the number of atoms processed per update. Fit times exclude setup, selection
and evaluation.

<details>
<summary>Inspect model settings, training workload and checkpoint replay times</summary>

Each fresh MACE model used 1,512 parameters, one interaction, eight scalar
channels, correlation order 2 and a 4.5 Å cutoff. Training used float64,
one CPU thread and full-batch Adam at a learning rate of 0.01. The loss adds
the mean squared errors for energy per atom and Cartesian force components.
Each subset supplied its own fitted elemental reference energies. Workers
saved the final fixed checkpoint before loading held-out structures.

Over 1,000 epochs, training processed 6.134 million atoms for the full pool,
0.825 million for cap 16, 2.918 million for cap 64 and 0.822 million for
stratified random selection.

The original 12 sequential fits plus setup took 21.8 minutes. In the saved
results, `elapsed_seconds` records a 9.1-second replay of verified checkpoints.
Use the individual `fit_seconds` values for the original training times.

</details>

## Reproduce

[Prepare the sample](README.md#reproduce) from the local OMol25 4M archive.
Training requires a separate MACE interpreter.

<details>
<summary>Run the 12 fits and plot a local copy of the results</summary>

From the repository root, replace the interpreter path with your own. The
runner reads `runs/omol-compression-demo/data/sample.extxyz` by default,
uses namespace `OMol25:native-4M` and accepts up to 1,024 source records.

```bash
out=runs/omol-compression-training
uv run --extra molecular python build_tools/benchmark_omol_compression_training.py \
  --mace-python /path/to/mace/python --output "$out/training-results.json"

uv run --with matplotlib python build_tools/plot_omol_compression_training.py \
  --input "$out/training-results.json" --output "$out/training.png"
```

These paths keep your results separate from the tracked files. The runner
saves splits, exports, predictions, checkpoints and software metadata under
`runs/omol-compression-training/`. It verifies the identities of the inputs,
job, worker, results and checkpoint before reuse.

The recorded MACE environment used mace-torch 0.3.14 and torch 2.14.1.
To plot just the [recorded results](training-results.json), omit `--input`
from the plotting command.

</details>

[Source attribution and sampling limits](README.md#source-and-limitations)
