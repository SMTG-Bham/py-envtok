# Periodic qualification

On 1,024 OMat24 structures, the periodic cover at *T* = 100 saved **24.3%
of the atoms**. In a separate training comparison, every method's mean
force RMSE exceeded the zero-force baseline. Check coverage, cost and
held-out accuracy separately when choosing a subset.

[Compare subsets](../examples/omat24/compression-demo/README.md) · [Read the training results](../examples/omat24/compression-demo/training.md) · [Tune parallel runs](#choosing-workers-and-batch-size)

<details>
<summary>What the November 2026 checks verified, from installation to export</summary>

| Check | Recorded result |
|---|---|
| Generated 20-structure fixture, T=2 | 16 structures, 56/76 atoms and 26/26 classes. Serial, two-worker and interrupted/resumed runs agreed. Exports preserved source labels. [Native fixture check](../examples/quickstart/qualification-results.json) |
| Wheel and source distribution | Each installed into a fresh environment and passed the periodic quick start. Qualify each new candidate separately. [Recorded package check](../examples/quickstart/artifact-qualification-results.json) · [Release procedure](releasing.md) |
| Native OMat24 training shard, T=2 | All 32 structures were needed for 75/75 classes. CI repeats the native reader, restart and export checks. The eight parent-disjoint development records include Ba and Cr, absent from training, so the small accuracy screen stops before fitting. [Sample and provenance](../examples/omat24/small-sample/README.md) |
| Archive sample of 1,024 structures | At T=100 the subset kept 75.7% of atoms. The separate training comparison used 823 training structures and 201 holdouts. Subset training reduced fit time. [Coverage](../examples/omat24/compression-demo/README.md) · [Training](../examples/omat24/compression-demo/training.md) |

Run the [build-tool checks](../build_tools/README.md) from the checkout.
The default selection benchmark uses 1,000 synthetic records, 200 possible
tokens and T=5. The historical million-record measurement covers coarsening
and selection only. [Scale measurements](specification.md#71-small-acceptance-check-and-historical-scale-measurements)

</details>

Full-corpus geometry throughput, held-out learning curves and simulation
accuracy remain open. Periodic hard budgets, repeated witnesses and a
paper-specific profile are outside the implemented reference workflow.

## ChemEnv timing and equivalence

On the 1,024-structure sample, eight-worker tokenisation went from
**25.18 s to 12.57 s** after the [plane search and Voronoi changes](#plane-search-and-voronoi-results).
At a fixed batch size, the structures, sites, neighbours and failures
files matched byte for byte. Each timing comes from a single local run.

The December 2026 checks also used two disjoint OMat24 samples. The first combines
the [32 training and eight development structures](../examples/omat24/small-sample/README.md)
in that order (279 sites). The [additional 128 structures](../tests/fixtures/README.md)
contain 906 sites. All 168 structures completed without a failure. These are
small cells from a single training shard.

### Tokenisation wall time in seconds

On 128 structures, the biggest initial improvement came from scoring
only the two cutoffs. The serial run fell from 125.36 s to 29.77 s.
All 1,185 site tokens across the 40- and 128-structure samples matched
between the original and seeded runs.

<details>
<summary>Compare six revisions and reproduce the 40- and 128-structure runs</summary>

| Cumulative change | 40, serial | 40, four workers | 128, serial | 128, four workers |
|---|---:|---:|---:|---:|
| Original, `957f170` | 36.43 | 12.73 | 127.33 | 34.82 |
| Seed each fallback fit, `15a2c09` | 35.87 | 12.44 | 125.36 | 34.92 |
| Score only the two cutoffs, `adbd688` | 9.28 | 3.95 | 29.77 | 9.50 |
| Isolate finaliser warnings, `2f12b98` | 8.04 | 3.56 | 25.12 | 8.21 |
| Choose the cutoff before fitting, `bea2383` | 7.79 | 3.39 | 23.61 | 7.63 |
| Also isolate warning setup and restore the seed, `91ed33d` | 7.38 | 3.41 | 23.49 | 8.73 |

To reproduce the record IDs and seeds, concatenate `train.extxyz` and
`development.extxyz` into `bundled.extxyz` for the 40 structures. Use
`tests/fixtures/omat24.extxyz` as written for the 128. Load each file with
`Corpus.from_extxyz(path, dataset="omat24", revision="sample", split="train")`.

Each time is one local run of `Tokenizer.tokenize` with a fresh cache,
four records per batch, neighbour output enabled and one native thread per
worker. The times include reading XYZ, starting workers and committing
Parquet partitions. Indexing and selection are separate stages. The machine
used an Intel Core i7-14700KF, Linux, CPython 3.14.10, NumPy 2.4.6,
pymatgen 2026.10.24 and pymatgen-core 2026.10.31. Other tests ran during
some measurements, so small differences in wall time can reflect machine load.

The original serial and four-worker runs disagreed on the raw CSM at one
`SH:13` site in the 40 structures and seven in the 128. From the seeded
full-scoring baseline onward, the structures, sites, neighbours and failures
Parquet files matched byte for byte at every stage and both worker counts.
The [expanded regression check](../tests/fixtures/README.md) also compares
both light environments, including CSM bits, symbols, neighbour indices and
periodic images. The golden tokens and discrepancy list are unchanged.

</details>

### Choosing workers and batch size

**Give each worker several batches.** A batch is one pool task and one
output partition. At the default batch size of 32, a 128-record dataset
can occupy at most four workers. With eight workers on this sample,
reducing the batch size from 32 to 2 cut wall time from 8.22 s to 5.00 s.

1. Time a representative sample with one worker, the default. Worker
   startup can dominate small runs.
2. Set `execution.workers` within your CPU and RAM limits. Try
   `execution.batch_size` of 2 or 4 for a small sample. For a larger
   input, start at 8 and try doubling it.
3. Compare fresh-cache runs. Smaller batches help distribute slow
   structures but cost more time and disk space to commit and index.

Changing workers alone lets you resume existing partitions. Changing
batch size creates a new cache key.

<details>
<summary>Worker and batch timings for 128 and 1,024 records</summary>

The following fresh-cache times used the same Intel Core i7-14700KF at revision
`e21dc90`, before the subsequent geometry changes. The larger input is
`train.extxyz` from the [compression demo](../examples/omat24/compression-demo/README.md#reproduce).
All four logical tables agreed across the tested layouts for each input.

| Records | Workers | Batch size | Seconds |
|---:|---:|---:|---:|
| 128 | 4 | 32 | 8.13 |
| 128 | 4 | 4 | 7.76 |
| 128 | 8 | 32 | 8.22 |
| 128 | 8 | 4 | 5.28 |
| 128 | 8 | 2 | 5.00 |
| 1,024 | 8 | 8 | 25.18 |
| 1,024 | 16 | 8 | 19.24 |

</details>

<details>
<summary>Run a fresh-cache sweep on the bundled 128-structure sample</summary>

To repeat the small sweep, save this as a script and run it from the
repository root. Set native library thread counts such as
`OPENBLAS_NUM_THREADS`, `MKL_NUM_THREADS` and `OMP_NUM_THREADS` to 1
before starting Python. Workers respect existing environment variables.

```python
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

from envtok import Corpus, Tokenizer

if __name__ == "__main__":
    corpus = Corpus.from_extxyz(
        Path("tests/fixtures/omat24.extxyz"),
        dataset="omat24",
        revision="sample",
        split="train",
    )
    for workers, batch in [(1, 4), (4, 32), (4, 4), (8, 32), (8, 4), (8, 2)]:
        with TemporaryDirectory() as workdir:
            start = perf_counter()
            Tokenizer().tokenize(
                corpus, Path(workdir), workers=workers, batch_size=batch, resume=False
            )
            print(workers, batch, perf_counter() - start)
```

</details>

### Garbage collection time per structure in milliseconds

On the 128-structure serial run, the callback reduced time spent in
garbage collection from 36.72 ms to 3.56 ms per structure.

<details>
<summary>Collection timings and the warning-filter check</summary>

| Sample | Full collection, serial | Callback, serial | Full collection, four workers | Callback, four workers |
|---|---:|---:|---:|---:|
| 40 structures | 35.42 | 4.41 | 36.67 | 5.65 |
| 128 structures | 36.72 | 3.56 | 39.69 | 3.80 |

GC callbacks timed every collection during `GeometryEngine.analyse` before
and after #38. The table sums collection time over workers and divides by
record count. Collecting generation 0 or 1 left a deliberately promoted
cycle to warn during the next full collection. The temporary warning filter
excluded that finaliser while preserving both ordinary warnings around it.

</details>

### Choosing before fitting

Choosing the neighbour set first reduced the number of fits from 1,172
to 906 on the 128-structure sample. Site descriptors, selected cutoffs,
warnings and events matched exactly.

<details>
<summary>Paired timings for scoring both cutoffs and choosing early</summary>

Two paired passes timed `GeometryEngine.analyse` in one process, alternating
which method went first for each record and reversing that order on the second
pass. Both methods used the same per-record seed.

| Sample | Fits before → after | Both cutoffs, seconds | Early choice, seconds |
|---|---:|---:|---:|
| 40 structures | 358 → 279 | 7.80, 7.75 | 7.23, 7.27 |
| 128 structures | 1,172 → 906 | 25.14, 25.03 | 22.90, 23.01 |

</details>

### Plane search and Voronoi results

The revised search completed all 6,705 sites in the 1,024-structure
sample without a failure. Tokenisation took 12.57 s with eight workers
and 9.96 s with 16 workers, both at eight records per batch. Each fixed
partition layout produced byte-identical Parquet files across revisions.

<details>
<summary>How plane batching works and why the extended cutoff needs a separate search</summary>

Compared with `e21dc90`, the reference workflow at `c14ac66` reuses the
cross product from the collinearity test, batches consecutive planes within
each model algorithm and retains the first minimum of each block of up to
1,024 orderings. The first algorithm still visits duplicate separations.
Subsequent algorithms reuse the last plane for each separation in insertion
order. The light strategies use the winning symmetry measure directly.
A random fit recovers its original neighbour-set index before drawing
permutations, even when the search omitted other bond conditions.

The Voronoi calculation processes central ridges in their original order.
The extended-cutoff decision still needs its own search. In the
[sparse silicon regression](../tests/test_voronoi.py), eight sites beyond
the 10 Å ChemEnv radius trim the axial faces in the 13 Å search. Reusing
the smaller search's weight (about 0.480) would cross the 0.45 threshold
and select six contacts. The reference weight (about 0.442) keeps four.

</details>

<details>
<summary>Compare all seven layouts before and after the search changes</summary>

The comparison uses `e21dc90` as the baseline and `c14ac66` for the
revised search.

| Structures | Workers | Batch size | Before, seconds | After, seconds |
|---:|---:|---:|---:|---:|
| 40 | 1 | 4 | 7.42 | 3.64 |
| 40 | 4 | 4 | 3.30 | 2.31 |
| 128 | 1 | 4 | 23.15 | 10.80 |
| 128 | 4 | 4 | 7.76 | 4.06 |
| 128 | 8 | 2 | 5.00 | 2.92 |
| 1,024 | 8 | 8 | 25.18 | 12.57 |
| 1,024 | 16 | 8 | 19.24 | 9.96 |

Each entry is one fresh-cache run on the machine and inputs above, with
one native thread per worker. The 1,024 records include the smaller samples.
The full cutoff test also compared both
light environments against unrestricted scoring for all 128 real cells and
the 20 synthetic structures.

</details>
