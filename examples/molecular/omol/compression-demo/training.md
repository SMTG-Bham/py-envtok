# OMol25 compression with MACE training

On the neutral-singlet training split, the finer EnvTok cover kept **2,918
of 6,134 atoms** and reduced median fitting time from **246.0 to 112.1 s**.
Its mean held-out force RMSE was 1.7% above the full-pool model. One of
three paired seeds exceeded the 10% regression threshold.

## Measured training results

![OMol25 training compression, runtime and prediction errors](training.png)

Errors are means ± sample standard deviations across model seeds 0, 1 and 2
on the same 79 held-out configurations. Times measure the optimiser loop.

| Training selection | Training atoms | Median fit time (s) | Force RMSE (eV/angstrom) | Energy RMSE (eV/atom) |
|---|---:|---:|---:|---:|
| Full pool | 6,134 | 246.0 | 0.7527 ± 0.0824 | 0.1243 ± 0.0036 |
| EnvTok, cap 16 | 825 | 30.2 | 1.0028 ± 0.2271 | 0.1185 ± 0.0317 |
| EnvTok, cap 64 | 2,918 | 112.1 | 0.7653 ± 0.0679 | 0.1328 ± 0.0088 |
| Stratified random | 822 | 33.3 | 1.0798 ± 0.0341 | 0.2158 ± 0.0089 |

The cap-16 cover cut atom cost by 86.6% but raised mean force RMSE by
33.2%. One seed exceeded the zero-force RMSE of 1.076855 eV/Å. All three
cap-64 models beat both zero and their initial predictions. Paired ratios
divide each subset's force RMSE by full-pool RMSE for the same seed.

| Selection | Seed 0 ratio | Seed 1 ratio | Seed 2 ratio | Seeds at or below 1.10 |
|---|---:|---:|---:|---:|
| EnvTok, cap 16 | 1.251 | 1.810 | 1.007 | 1 / 3 |
| EnvTok, cap 64 | 1.042 | 1.205 | 0.840 | 2 / 3 |
| Stratified random | 1.567 | 1.538 | 1.237 | 0 / 3 |

The variation reflects initial weights on a single development split with
fixed subsets. Convergence and simulation accuracy remain untested. The chart
shows seed-0 training curves alongside final holdout metrics.
[Per-seed results and training traces](training-results.json)

## Frozen training and development data

The model uses positions and elements, so the experiment takes the 366 neutral
singlets (7,640 atoms) from the native 512-record selection example. It splits
by composition with seed 20261105 before fitting targets or selecting covers.

| Partition | Configurations | Atoms | Distinct compositions |
|---|---:|---:|---:|
| Training | 287 | 6,134 | 215 |
| Development holdout | 79 | 1,506 | 59 |

Both partitions contain H, C, N and O. They share neither compositions nor
record IDs. Both come from the official training source. Reaction and trajectory
families are unverified.

## Training subsets

Both covers use hierarchy support 5, region radius 0.20 and a reservoir of 256
environments per class. Only the prototype cap differs. Stratified random
selection uses seed 0, state/size strata and the cap-16 atom ceiling.

| Selection | Configurations | Training atoms | Atoms removed | Mandatory targets covered | Modeled regions covered |
|---|---:|---:|---:|---:|---:|
| Full pool | 287 | 6,134 | 0.0% | 6 / 6 | 66 / 66 |
| EnvTok, cap 16 | 47 | 825 | 86.6% | 6 / 6 | 66 / 66 |
| EnvTok, cap 64 | 146 | 2,918 | 52.4% | 6 / 6 | 258 / 258 |
| Stratified random | 33 | 822 | 86.6% | 6 / 6 | 19 / 66 |

Full-pool and random coverage use the cap-16 targets. Among 6,134 source
environments, 5,938 (96.8%) at cap 16 and 5,583 (91.0%) at cap 64 fall outside
every prototype radius. Overflow includes sites in selected configurations.

## Matched models and measurements

Each of the 12 fresh 1,512-parameter models used one interaction, eight scalar
channels, correlation order 2 and a 4.5 Å cutoff. Training used float64, one
CPU thread and 1,000 full-batch Adam epochs at learning rate 0.01. The loss
sums energy-per-atom and Cartesian force-component mean squared errors.
Elemental reference energies were fitted on each selected training subset.
Workers saved the final fixed checkpoint before loading held-out structures.

Equal update counts processed 6.134 million atoms for the full pool, 0.825
million for cap 16, 2.918 million for cap 64 and 0.822 million for random.
Fit times exclude setup, selection and evaluation. The original 12 sequential
fits plus setup took 21.8 minutes. The aggregate's `elapsed_seconds` records a
9.1-second verified checkpoint replay. Individual `fit_seconds` values retain
the original training times.

## Reproduce

Prepare the documented sample from the local OMol25 4M archive, then run
from the repository root with a separate MACE interpreter.
[Sample preparation](README.md#reproduce)

```bash
uv run --extra molecular python build_tools/benchmark_omol_compression_training.py \
  --mace-python /path/to/mace/python
```

The default input is `runs/omol-compression-demo/data/sample.extxyz` with
namespace `OMol25:native-4M`. The runner accepts up to 1,024 source records.
It saves splits, exports, predictions, checkpoints and software metadata under
`runs/omol-compression-training/`. It verifies input, job, worker, result and
checkpoint identities before reuse. The recorded MACE environment used
mace-torch 0.3.14 and torch 2.14.1.

The default aggregate is the tracked `training-results.json` next to this guide.
Use `--output` to save a separate run. Regenerate `training.png` from the saved
aggregate with the plotting helper.

```bash
uv run --with matplotlib python build_tools/plot_omol_compression_training.py
```

The plotting helper accepts `--input` and `--output`. [Source attribution and sampling limits](README.md#source-and-limitations)
