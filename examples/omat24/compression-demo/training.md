# OMat24 compression with MACE training

At a support threshold of *T* = 100, EnvTok saved **19.9% of training atoms**
and cut median fit time from **153.9 to 121.0 seconds**. The trade-off was a
**39.9% increase in mean force error** on the 201 held-out structures.

Predicting zero force gave a lower root mean squared error (RMSE) than the
mean for **every** training selection, including the full pool. Only the
full-pool model with seed 2 beat both the zero-force baseline of 0.6702 eV/Å
and its own initial predictions.

[Per-seed results](training-results.json) · [Reproduce the comparison](#reproduce) · [Compression sweep](README.md)

## Measured training results

![OMat24 training atoms, fit time, held-out force errors and seed-0 training curves](training.png)

The finer cover at *T* = 2 saved **12.4% of atoms** and took **134.4 seconds**
to fit. Its mean force RMSE was 0.6% above the full pool's, but the gap reached
35.4% for seed 2. With the full pool alone, force RMSE ranged from 0.6037 to
1.4172 eV/Å.

The curves show training errors for seed 0. Three initialisations on one
fixed split measure variation with starting weights. Convergence and
simulation accuracy remain untested.

<details>
<summary>Compare fit times, energy and force errors, and paired results by seed</summary>

Each row uses the same 201 held-out structures. Errors show the mean ± sample
standard deviation across seeds 0, 1 and 2. Fit times cover the optimiser loop.

| Training selection | Training atoms | Median fit time (s) | Force RMSE (eV/Å) | Energy RMSE (eV/atom) |
|---|---:|---:|---:|---:|
| Full pool | 5,373 | 153.9 | 0.9884 ± 0.4086 | 0.6476 ± 0.0093 |
| EnvTok, T = 2 | 4,706 | 134.4 | 0.9939 ± 0.2490 | 0.6934 ± 0.0279 |
| EnvTok, T = 100 | 4,303 | 121.0 | 1.3829 ± 0.9401 | 0.7183 ± 0.0335 |
| Random | 4,302 | 119.8 | 0.9037 ± 0.1471 | 0.7313 ± 0.0266 |

For each seed, divide the subset's force RMSE by the full pool's force RMSE
using the same initial weights. A ratio of 1.10 means 10% higher error.
The headline percentages compare the means across seeds.

| Selection | Seed 0 ratio | Seed 1 ratio | Seed 2 ratio | Seeds at or below 1.10 |
|---|---:|---:|---:|---:|
| EnvTok, T = 2 | 0.902 | 0.938 | 1.354 | 2 / 3 |
| EnvTok, T = 100 | 1.734 | 1.040 | 1.176 | 1 / 3 |
| Random | 0.711 | 1.026 | 1.218 | 2 / 3 |

</details>

## Frozen training and development data

The runner divided the [1,024 sampled structures](README.md#interpret-the-results)
into 823 for training and 201 for development before tokenisation. The two
groups share no parent IDs or record IDs. The force scales differ sharply.
Training force components had an RMS of **7.6346 eV/Å**, compared with
**0.6702 eV/Å** in development.

<details>
<summary>Check the parent split, element coverage and extreme force labels</summary>

Both partitions come from the official training source. The runner assigns
a parent to development when the SHA-256 hash of `20261105:<parent_id>` falls
in the lowest 20% of the hash range. The eight additional records reserved
during acquisition remain unused.

| Partition | Structures | Atoms | Elements |
|---|---:|---:|---:|
| Training | 823 | 5,373 | 63 |
| Development holdout | 201 | 1,332 | 63 |

Training contains every held-out element. Only training data contribute to
token classes, presence signatures and elemental reference energies. Every
selection retains the five training records with the largest forces,
including the 429.93 eV/Å component. The runner uses the labels without
clipping.

</details>

## Coverage and comparison subsets

At almost the same atom cost, random sampling missed **331 required presence
signatures** and still achieved lower mean force RMSE than *T* = 100.
Both EnvTok covers retained every required signature.

<details>
<summary>Compare structures, atoms, classes, tokens and presence signatures</summary>

| Training selection | Structures | Atoms | Atoms removed | Fitted classes covered | Detailed tokens retained | Required presence signatures covered |
|---|---:|---:|---:|---:|---:|---:|
| Full pool | 823 | 5,373 | 0.0% | 63 / 63 | 100.0% | 4,261 / 4,261 |
| EnvTok, T = 2 | 721 | 4,706 | 12.4% | 1,512 / 1,512 | 89.4% | 4,261 / 4,261 |
| EnvTok, T = 100 | 648 | 4,303 | 19.9% | 63 / 63 | 81.3% | 4,261 / 4,261 |
| Random | 660 | 4,302 | 19.9% | 63 / 63 | 80.2% | 3,930 / 4,261 |

The full-pool and random rows use the *T* = 100 class mapping. All four rows
use the same 4,523 detailed training tokens and 4,261 family-tagged presence
signatures. All training structures passed tokenisation with default initial
moments. The random subset used selection seed 0 and the *T* = 100 atom
ceiling. The training subsets stayed fixed across model seeds.

</details>

## Matched periodic models

The median paired speedups of **1.15×** at *T* = 2 and **1.27×** at
*T* = 100 apply to fitting alone. Cold tokenisation took 166.8 seconds.
Include that cost when planning a first run.

<details>
<summary>Inspect the model, loss, export checks and cache timings</summary>

Each of the 12 fresh MACE fits used 10,952 parameters, 63 elements, one
interaction, eight scalar channels, correlation order 2 and a 4.5 Å cutoff.
Periodic graphs include image neighbours. Each fit used float64, four CPU
threads and 1,000 full-batch Adam steps at a learning rate of 0.01. Equal
step counts process different numbers of atoms and edges.

The loss adds the mean squared errors for energy per atom and Cartesian
force components. Each subset supplies a full-rank elemental fit to raw
energies. Exports preserve stress and magnetic metadata, which the model
and loss omit. The worker saves the final fixed checkpoint before loading
holdout geometry. Checks matched 1,024 source identities and 3,053 exported
frame occurrences to their original cells, arrays, metadata and labels.

After tokenisation, selection took 0.29 s at *T* = 2 and 0.38 s at *T* = 100.
The training invocation reused the token cache in 0.014 s.

</details>

## Reproduce

[Prepare the sample](README.md#reproduce) from the local OMat24 archive
using the documented revision and row filters. Training requires a separate
MACE interpreter.

<details>
<summary>Prepare the subsets, run 12 fits and plot a local copy of the results</summary>

From the repository root, replace the interpreter path with your own. The
runner reads `runs/omat24-compression-demo/data/train.extxyz` by default.
Use `--prepare-only` to write just the splits and subsets. Set `--workers` for
tokenisation processes and `--threads` for MACE threads.

```bash
out=runs/omat24-compression-training
uv run --extra omat24 python build_tools/benchmark_omat_compression_training.py \
  --mace-python /path/to/mace/python --output "$out/training-results.json"

uv run python build_tools/plot_omat_compression_training.py \
  --input "$out/training-results.json" --output "$out/training.png"
```

These paths keep your results separate from the tracked files. The runner
saves jobs, checkpoints and predictions under `runs/omat24-compression-training/`
and verifies completed jobs before reuse. To plot just the recorded data,
omit `--input` from the plotting command.

The recorded worker used mace-torch 0.3.14 and torch 2.14.1.
[The saved results](training-results.json) include exact versions, source
hashes, graph counts and original fit times.

</details>

[Acquisition limits and attribution](README.md#interpret-the-results)
