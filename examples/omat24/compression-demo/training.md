# OMat24 compression with MACE training

On the 823-structure training split, EnvTok T=2 removed 12.4% of atoms and
T=100 removed 19.9%. Both covers reduced median optimiser time. **Every
method's mean held-out force RMSE exceeded the 0.6702 eV/Å zero-force
baseline.** Only full-pool seed 2 beat both zero and its initial predictions.

## Measured training results

![OMat24 training compression, runtime and prediction errors](training.png)

Errors are means ± sample standard deviations across initialisation seeds
0, 1 and 2 on the same 201 holdouts. Times cover the optimiser loop.

| Training selection | Training atoms | Median fit time (s) | Force RMSE (eV/angstrom) | Energy RMSE (eV/atom) |
|---|---:|---:|---:|---:|
| Full pool | 5,373 | 153.9 | 0.9884 ± 0.4086 | 0.6476 ± 0.0093 |
| EnvTok, T=2 | 4,706 | 134.4 | 0.9939 ± 0.2490 | 0.6934 ± 0.0279 |
| EnvTok, T=100 | 4,303 | 121.0 | 1.3829 ± 0.9401 | 0.7183 ± 0.0335 |
| Random | 4,302 | 119.8 | 0.9037 ± 0.1471 | 0.7313 ± 0.0266 |

Paired ratios divide a subset's force RMSE by the full-pool model's RMSE
with the same initial weights. T=2 averaged 0.6% higher force error, but seed
2 was 35.4% higher. At T=100, the mean rose 39.9%.

| Selection | Seed 0 ratio | Seed 1 ratio | Seed 2 ratio | Seeds at or below 1.10 |
|---|---:|---:|---:|---:|
| EnvTok, T=2 | 0.902 | 0.938 | 1.354 | 2 / 3 |
| EnvTok, T=100 | 1.734 | 1.040 | 1.176 | 1 / 3 |
| Random | 0.711 | 1.026 | 1.218 | 2 / 3 |

Random sampling missed required presence signatures yet had lower mean force
error than T=100. Full-pool force RMSE itself ranged from 0.6037 to 1.4172
eV/Å. These three initialisations on one split quantify both fit cost and
variability. Convergence and simulation accuracy remain untested. The plotted
curves show seed-0 training errors. [Per-seed errors, timings and provenance](training-results.json)

## Frozen training and development data

Before tokenisation, the runner assigns parents to development if SHA-256 of
`20261105:<parent_id>` is below 20% of the hash range. The development set
comes from the official training source. The acquisition sampler's eight
additional records are unused.

| Partition | Structures | Atoms | Elements |
|---|---:|---:|---:|
| Training | 823 | 5,373 | 63 |
| Development holdout | 201 | 1,332 | 63 |

Parent and record IDs are disjoint. Training contains every held-out
element. Token classes, presence signatures and elemental reference energies
are fitted on training data. The source force distributions differ sharply.
Training component RMS is 7.6346 eV/Å versus 0.6702 in development. All
selections retain the five largest-force training records, including the
429.93 eV/Å component. Labels were used without clipping.

## Coverage and comparison subsets

| Training selection | Structures | Atoms | Atoms removed | Fitted classes covered | Detailed tokens retained | Required presence signatures covered |
|---|---:|---:|---:|---:|---:|---:|
| Full pool | 823 | 5,373 | 0.0% | 63 / 63 | 100.0% | 4,261 / 4,261 |
| EnvTok, T=2 | 721 | 4,706 | 12.4% | 1,512 / 1,512 | 89.4% | 4,261 / 4,261 |
| EnvTok, T=100 | 648 | 4,303 | 19.9% | 63 / 63 | 81.3% | 4,261 / 4,261 |
| Random | 660 | 4,302 | 19.9% | 63 / 63 | 80.2% | 3,930 / 4,261 |

Full-pool and random class counts use the T=100 mapping. All rows share
4,523 detailed training tokens and 4,261 family-tagged presence signatures.
All training structures passed tokenisation with defaulted initial moments.
The random subset used selection seed 0 and the T=100 atom ceiling. Subsets
were fixed across model seeds.

## Matched periodic models

Each of the 12 fresh MACE fits used 10,952 parameters, 63 elements, one
interaction, eight scalar channels, correlation order 2 and a 4.5 Å cutoff.
Periodic graphs include image neighbours. Each fit used float64, four CPU
threads and 1,000 full-batch Adam steps at learning rate 0.01. Equal steps
process different numbers of atoms and edges.

Loss sums energy-per-atom and Cartesian force-component mean squared errors.
Each subset supplies a full-rank elemental fit to raw energies. Stress and
magnetic metadata survive export but are outside the model inputs and loss.
The worker saves the final fixed checkpoint before loading holdout geometry.
Checks matched 1,024 source identities and 3,053 exported frame occurrences
to their original cells, arrays, metadata and labels.

Cold tokenisation took 166.8 s. Selection then took 0.29 s (T=2) or 0.38 s
(T=100). Reusing that cache took 0.014 s in the training invocation. The
reported 1.15× and 1.27× median paired speedups apply to fitting alone.

## Reproduce

Prepare the local sample using the documented revision and row filters, then
pass a separate MACE interpreter. [Sample preparation](README.md#reproduce)

```bash
uv run --extra omat24 python build_tools/benchmark_omat_compression_training.py \
  --mace-python /path/to/mace/python
```

The default input is `runs/omat24-compression-demo/data/train.extxyz`.
`--prepare-only` writes splits and subsets. `--workers` sets tokenisation
processes and `--threads` sets MACE threads. The runner stores jobs, checkpoints
and predictions under `runs/` and verifies completed jobs before reuse.
Use `--output` to keep a new aggregate separate from the tracked
`training-results.json`. Replot the saved aggregate locally.

```bash
uv run python build_tools/plot_omat_compression_training.py
```

The recorded worker used mace-torch 0.3.14 and torch 2.14.1. Exact versions,
source hashes, graph counts and original fit times are in the aggregate.
[Acquisition limits and attribution](README.md#interpret-the-results)
