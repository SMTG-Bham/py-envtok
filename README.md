# py-envtok

**Which structures can you leave out of a training set and still cover its local chemistry?**

EnvTok describes each atom's surroundings, groups similar environments and
selects whole structures that cover those groups. You get the original
geometries and labels, a reason for each selection and a report showing
which details survived.

- **Periodic materials** · Cover the environments in your training split while
  keeping the atom count low. [Try the example](#quick-start)
- **Finite molecules** · Protect charge, spin and electronic state, with an
  optional hard atom budget. [Try the experimental workflow](#molecules-experimental)

## Install

Use CPython 3.11–3.14. The checkout includes the sample data for both workflows.

```bash
git clone https://github.com/SMTG-Bham/py-envtok.git
cd py-envtok
python -m pip install .
envtok --version
```

<details>
<summary>Install optional readers, molecular tools or a development environment</summary>

Run these commands from the checkout. Choose the extras your data needs.

| Task | Install |
|---|---|
| Read native OMat24 ASE-LMDB shards | `python -m pip install '.[omat24]'` |
| Use RDKit and DScribe for molecules | `python -m pip install '.[molecular]'` |
| Read and write indexed HDF5 | `python -m pip install '.[hdf5]'` and [configure your codec](#hdf5-exchange) |
| Use all three | `python -m pip install '.[omat24,molecular,hdf5]'` |

For a published release, use `python -m pip install py-envtok` or pass a
wheel path to pip. The Python import and command are both `envtok`. If you
installed an older distribution named `envtok`, uninstall it first to avoid
a conflict.

For development, run `uv sync --locked` with uv 0.13.6 or newer. The checkout
defaults to Python 3.14. [Conda setup and contributor checks](https://github.com/SMTG-Bham/py-envtok/blob/main/build_tools/README.md#conda-environment)

</details>

## Quick start

Run the bundled 20-structure periodic example from the repository root.
`inspect` checks the input, including labels and splits. `run` selects the
subset, audits it and writes the structures.

```bash
config=examples/quickstart/config.yaml
envtok inspect --config "$config" --sample 20
envtok run --config "$config"
```

Open **`report.html`** in the directory printed as `selection`. You'll find
**`subset.extxyz`** alongside it. EnvTok keeps 56 atoms. How much would a
random sample cover if it could use up to 56 atoms?

| Selection | Structures kept | Atoms kept | Classes covered | Distinct full tokens covered |
|---|---:|---:|---:|---:|
| EnvTok | 16 / 20 | 56 / 76 | **26 / 26** | 32 / 33 |
| Random, seed 0 | 16 / 20 | 56 / 76 | 25 / 26 | 30 / 33 |
| Random, seed 1 | 13 / 20 | 55 / 76 | 22 / 26 | 24 / 33 |
| Random, seed 2 | 16 / 20 | 56 / 76 | 23 / 26 | 30 / 33 |

**Why 26 out of 26 but only 32 out of 33?** A *token* describes a single
site in detail. A *class* can group several tokens when individual ones
occur too rarely. Here the subset covers every class and misses one
detailed token. To measure predictive accuracy, evaluate your trained model
on held-out data.

<details>
<summary>Find out why a structure was kept and reproduce the random comparison</summary>

| File in the selection directory | What to look for |
|---|---|
| `selected_ids.txt` | Record IDs in the same order as the exported frames. |
| `selected_manifest.parquet` | Each record's source, atom count and selection reason. |
| `coverage.json` | Eligible records, class and token counts, required signatures and processing failures. |
| `config.resolved.yaml` and `provenance.json` | The settings and software used for the run. |

Nine structures were the only suppliers of a required class. The selector
added four more to cover the remaining classes and three to restore required
combinations of elements and local geometry.

Replace `<fingerprint>` with the suffix from the printed `selection` path.
Compare three random seeds against the same fitted classes.

```bash
run_dir="runs/quickstart/selection-T2-<fingerprint>"
envtok baseline --run "$run_dir" --seeds 0 1 2
```

Check `baselines/summary.json` for the actual atom counts. Whole structures
can leave a few atoms of the budget unused.
[Read the report and inspect individual records](https://github.com/SMTG-Bham/py-envtok/blob/main/examples/quickstart/README.md)

</details>

## Configure your dataset

For a periodic training file at `data/train.extxyz`, save this as
`dataset.yaml` alongside the `data/` directory. Paths in the configuration
are relative to the YAML file.

**Check the split before running.** The periodic workflow fits classes on
`train` by default. If the file contains multiple splits, use
`source.split_key` to read the split from each structure.

```yaml
schema_version: 1
source:
  adapter: extxyz
  path: data/train.extxyz
  name: my-dataset
  revision: v1
  split: train
coverage:
  min_structure_support: 2
execution:
  workdir: runs/my-dataset
output:
  format: extxyz
```

```bash
envtok inspect --config dataset.yaml
envtok run --config dataset.yaml
```

<details>
<summary>Choose a support threshold and compare subset sizes</summary>

`coverage.min_structure_support` sets the minimum number of distinct eligible
training structures that must share a signature. A structure with ten
identical sites contributes one vote. At the example threshold of 2, a
signature found in only one structure moves to a coarser level. The final
fallback groups sites by element.

The threshold must be at least 2 and defaults to 100 when omitted. **To let
EnvTok choose it**, say how many atoms you can afford.

```yaml
coverage:
  min_structure_support: auto
  atom_fraction: 0.25   # or atom_budget: 50000
```

EnvTok then keeps the most distinct full tokens that fit. It tries every
threshold at which the classes change, so no other value does better. To see
the choice before running, use `envtok tune`. Both write every trial to
`support_tuning.json` and reuse the token cache.

```bash
envtok tune --config dataset.yaml --atom-fraction 0.25
```

Without a budget, `auto` takes the largest token coverage minus atom
retention. This usually gives a threshold of 2, because coarser classes lose
tokens faster than they save atoms. Neither rule predicts model error.
[Tuning rules, large pools and held-out losses](https://github.com/SMTG-Bham/py-envtok/blob/main/docs/specification.md#21-automatic-threshold)

To write a selection and report at thresholds of your choice, run a sweep and
compare `selected_atoms` with `full_token_coverage` in
`runs/my-dataset/sweep_summary.json`. Raising the threshold can increase or
decrease the atom count.

```bash
envtok sweep --config dataset.yaml --min-support 2 10 100
```

</details>

<details>
<summary>Choose formats, handle invalid records and separate charge states</summary>

| Setting | How to use it |
|---|---|
| `source.adapter` | Choose `extxyz` (plain, gzip, bzip2 or xz), `asedb`, `omat24` or [`hdf5`](#hdf5-exchange). |
| `source.name` and `source.revision` | Identify the dataset version. Default record IDs also include the shard and source key. |
| `source.split` and `coverage.split` | The source defaults to `unsplit`. Set both to the split you want to fit when assigning one split to the whole file. |
| `corpus.invalid_record_policy` | The default `quarantine` excludes records with invalid sites. Use `reference` to retain their sentinel tokens. The `general` preset allows all elements. |
| `selection.required_records` | List eligible record IDs that must appear in the subset. |
| `selection.stratify_by` | Use `[charge, method]` to fit and cover each combination separately. |
| `tokenizer.charge_policy` | Use `net_round` to distinguish net charge at finer token levels. Supply numeric charges under `tokenizer.charge_key` (default `charge`). |
| `output.format` | Choose `extxyz`, `asedb` or `hdf5`. Choose `none` to save just the selection and reports. |

The stable periodic profile follows reference commit `723696d`. The selector
starts with required records and sole suppliers, then favours structures
that cover the most new classes per atom. It prunes redundant structures
and restores missing presence signatures.
[Periodic specification](https://github.com/SMTG-Bham/py-envtok/blob/main/docs/specification.md) · [Differences from the paper](https://github.com/SMTG-Bham/py-envtok/blob/main/docs/discrepancies.md)

</details>

## Command-line interface

<details>
<summary>Resume work, run stages separately or use multiple workers</summary>

Use these stages to stop after tokenisation, build an index or write a
selection without exporting structures.

```bash
envtok tokenize --config dataset.yaml
envtok index --config dataset.yaml
envtok select --config dataset.yaml
```

Tokenisation resumes from committed batches by default. For small samples,
try 2–4 records per batch (`execution.batch_size`) and allow several batches
per worker. Set `execution.workers` to control parallelism. Changing the
batch size creates a separate cache. On a cluster, finish every array shard
before indexing the shared work directory.
[Worker tuning](https://github.com/SMTG-Bham/py-envtok/blob/main/docs/periodic-plan.md#choosing-workers-and-batch-size) · [SLURM example](https://github.com/SMTG-Bham/py-envtok/blob/main/examples/slurm/tokenize_array.sbatch)

</details>

<details>
<summary>Reopen a selection, run the audit again or export to an ASE database</summary>

Set `run_dir` to the directory printed as `selection` by `run` or `select`.
Keep the cache for audits and the unchanged source files for export.

```bash
envtok report --run "$run_dir"
envtok export --run "$run_dir" --format asedb --output subset.db
```

Use `envtok -v run --config dataset.yaml` for progress or `envtok export --help`
for export options.

</details>

## Python API

<details>
<summary>Build three aluminium cells with ASE and export a representative subset</summary>

This example needs only the installed package. Each frame is a cubic
aluminium cell with a slightly different lattice constant.

```python
from pathlib import Path

from ase.build import bulk
from envtok import Corpus, CoverageBuilder, Selector, Tokenizer

frames = [bulk("Al", "fcc", a=a, cubic=True) for a in (4.03, 4.05, 4.07)]
corpus = Corpus.from_atoms(frames, name="al-demo", revision="v1", split="train")
workdir = Path("al-demo")

cache = Tokenizer().run(corpus, workdir)
classes = CoverageBuilder(min_structure_support=2).fit(cache, split="train")
selection = Selector(mode="cover", cost="atoms").select(classes)
report = selection.validate()
print(report["structures"], report["classes"])

output = selection.write_manifest(workdir / "selection")
selection.export(output / "subset.extxyz", corpus=corpus)
```

This run selects one of the three structures and covers the single fitted
class. Open `al-demo/selection/subset.extxyz` to see which cell it kept.

To choose the threshold from the data, call
`envtok.tune_support(cache, atom_fraction=0.25)` and pass its
`min_structure_support` to `CoverageBuilder`.

For YAML input, use `Corpus.from_source("dataset.yaml")`. File-based
constructors accept `dataset`, `revision` and `split`. For a one-shot iterator,
pass `spool_to="runs/source.extxyz"` to `Corpus.from_atoms` so export and
restart can retrieve the frames.
[Python example with export checks](https://github.com/SMTG-Bham/py-envtok/blob/main/examples/quickstart/quickstart.py)

</details>

## Molecules (experimental)

For finite molecules, `molecular_v1` protects charge, spin multiplicity,
electronic state and reference method. Try a 25% atom budget on the
bundled OMol25 sample.

```bash
python -m pip install '.[molecular]'
envtok run --config examples/molecular/omol/config.yaml
```

The run keeps **10 of 29 configurations** and uses **154 of 162 allowed
atoms**. It covers all 15 mandatory targets and 80 of 133 modelled geometry
regions. Check `complete` and `unmet_constraints` even when the command
succeeds. A budget can leave mandatory targets uncovered.

<details>
<summary>Set a fixed budget, run without a ceiling or compare selectors</summary>

Set `source.label_namespace` to the method that produced your labels.
For a hard ceiling, choose `selection.mode: budget` with exactly one of
`atom_budget` (an integer) or `atom_fraction` (a fraction of the eligible
training atoms). To run without a ceiling, use `mode: cover` and omit both.
Set `hierarchy.min_source_support: auto` to use the finest environment classes
that the budget allows.
[Choose the threshold](https://github.com/SMTG-Bham/py-envtok/blob/main/docs/molecular.md#choose-the-support-threshold)

```bash
envtok benchmark --config examples/molecular/omol/config.yaml
```

Read `benchmarks.json` alongside `coverage.json`. Check how many sites fall
outside the fitted prototype radii and how close each sampled environment
is to a selected one. A subset can cover every modelled region while many
sites still lie outside those regions.
[Molecular guide and output fields](https://github.com/SMTG-Bham/py-envtok/blob/main/docs/molecular.md)

</details>

## HDF5 exchange

Run `python -m pip install '.[hdf5]'` and make your dataset's reader and
writer available as an importable Python module. Set `ENVTOK_HDF5_CODEC`
to that module's name in the environment that runs EnvTok, including
worker processes. Use the same codec when resuming a run or exporting
from a saved selection. If you change how the files are read, start in
a fresh work directory.

<details>
<summary>Read indexed shards, map reference labels and export a subset</summary>

For example, if your codec lives in `my_lab/io/structures.py`, use the
following setting. Replace the example name with your own module path.

```bash
export ENVTOK_HDF5_CODEC=my_lab.io.structures
```

The module must supply `HDF5Structures(path)`, an indexed sequence of ASE
frames with a `close()` method, and
`write_hdf5(path, frames, allow_empty=True, encode_metadata=True)`.

This periodic configuration reads a directory of shards. The label mappings
apply to files with `REF_energy` in frame metadata and `REF_forces` in the
per-atom arrays. Omit `label_sources` for standard ASE calculator results.

```yaml
schema_version: 1
source:
  adapter: hdf5
  path: data/shards
  revision: v1
  split: train
  label_sources:
    energy: info:REF_energy
    forces: arrays:REF_forces
output:
  format: hdf5
```

Use `Corpus.from_hdf5` for a periodic file or directory. For molecules,
`iter_extxyz("train.h5", label_namespace="orca")` reads a single shard and
`export_records` selects HDF5 from a `.h5` or `.hdf5` filename. To export
a saved selection from either workflow, set `run_dir` to its directory.

```bash
envtok export --run "$run_dir" --format hdf5 --output subset.h5
```

The reader retrieves whole frames in selection order. HDF5 export rejects
ASE constraints. Each frame keeps its per-atom arrays and Fermi metadata,
including `REF_fermi_level`, raw and midpoint values, band edges, gap, units,
reference, threshold, policy and convention. An explicit 0 eV remains
distinct from a missing value when reordering frames or converting to
extended XYZ.

</details>

## Documentation and examples

| Explore | Selection and coverage | Held-out model evaluation |
|---|---|---|
| 1,024 OMat24 structures | [Support thresholds and random subsets](https://github.com/SMTG-Bham/py-envtok/blob/main/examples/omat24/compression-demo/README.md) | [Separate parents across splits](https://github.com/SMTG-Bham/py-envtok/blob/main/examples/omat24/compression-demo/training.md) |
| 512 OMol25 configurations | [Geometry resolution and atom cost](https://github.com/SMTG-Bham/py-envtok/blob/main/examples/molecular/omol/compression-demo/README.md) | [Separate compositions across splits](https://github.com/SMTG-Bham/py-envtok/blob/main/examples/molecular/omol/compression-demo/training.md) |

[Periodic reference](https://github.com/SMTG-Bham/py-envtok/blob/main/docs/specification.md) · [Molecular guide](https://github.com/SMTG-Bham/py-envtok/blob/main/docs/molecular.md) · [Build tools](https://github.com/SMTG-Bham/py-envtok/blob/main/build_tools/README.md) · [Release procedure](https://github.com/SMTG-Bham/py-envtok/blob/main/docs/releasing.md) · [Changelog](https://github.com/SMTG-Bham/py-envtok/blob/main/CHANGELOG.md)

## Citing

Cite E. Moerman, I. Poltavsky, A. Charkin-Gorbulin and A. Tkatchenko,
*Atoms that Matter: Largest Materials Datasets Are 99% Redundant, and Local
Chemistry Can Guide the Required 1%* (2026), and E. Moerman's reference
implementation, *omat24-chemenv-subset* v1.0.0. [Paper](https://arxiv.org/abs/2610.14392) · [Software](https://github.com/em819/omat24-chemenv-subset)

## License

The software uses the MIT License and includes notices for adapted code.
[License](https://github.com/SMTG-Bham/py-envtok/blob/main/LICENSE) · [Upstream notices](https://github.com/SMTG-Bham/py-envtok/tree/main/LICENSES)

The bundled OMat24 and OMol25 data use CC BY 4.0. Each sample records its
source, attribution and transformations. [OMat24](https://github.com/SMTG-Bham/py-envtok/blob/main/examples/omat24/small-sample/README.md) · [OMol25](https://github.com/SMTG-Bham/py-envtok/blob/main/examples/molecular/omol/README.md)
