# py-envtok

EnvTok selects whole structures from atomistic datasets and exports their original
geometries and labels. The periodic workflow fits classes of local chemical
environments to a training pool, then selects structures to cover those classes
at low atom cost. Its audit reports which classes and detailed tokens survived
and how many structures and atoms you kept. Evaluate predictive accuracy on
held-out data when using a subset for training.

The stable periodic profile follows the EnvTok reference implementation at
commit `723696d`. The experimental molecular profile also protects charge and
spin and supports a hard atom budget.

## Install

Use standard CPython 3.11–3.14. The distribution is `py-envtok` and the import
and command are both `envtok`. Install from a source checkout in your Python environment.

```bash
git clone https://github.com/SMTG-Bham/py-envtok.git
cd py-envtok
python -m pip install .
envtok --version
```

For a published wheel, pass its path to pip. For a release available on PyPI,
use `python -m pip install py-envtok`. If upgrading from a wheel distributed
as `envtok`, uninstall that distribution first because both provide the same
module and command.

Install `'.[omat24]'` for native ASE-LMDB input, `'.[molecular]'` for RDKit and
DScribe, or `'.[omat24,molecular]'` for both. For development, run
`uv sync --locked` in the checkout with uv 0.13.6 or newer. The checkout
defaults to Python 3.14. A Conda setup is also available. [Development environments](https://github.com/SMTG-Bham/py-envtok/blob/main/build_tools/README.md#conda-environment)

## Quick start

Run the bundled periodic example from the repository root.

```bash
config=examples/quickstart/config.yaml
envtok inspect --config "$config" --sample 20
envtok run --config "$config"
```

At a minimum support of two structures, the example keeps **16 of 20 structures
and 56 of 76 atoms**. They cover **26 of 26 fitted classes** and **32 of 33
distinct full tokens**. Open `report.html` in the directory printed as
`selection`. It also contains the original selected structures in
`subset.extxyz`, their IDs in export order in `selected_ids.txt`, and the
audit counts in `coverage.json`. [Read the report and compare random subsets](https://github.com/SMTG-Bham/py-envtok/blob/main/examples/quickstart/README.md)

### Python API

With the installed package, this example creates its own input in memory.

```python
from pathlib import Path

from ase.build import bulk
from envtok import Corpus, CoverageBuilder, Selector, Tokenizer

frames = [bulk("Al", "fcc", a=a, cubic=True) for a in (4.03, 4.05, 4.07)]
corpus = Corpus.from_atoms(frames, name="al-demo", revision="v1", split="train")
workdir = Path("al-demo")
cache = Tokenizer(profile="reference-723696d").run(corpus, workdir)
classes = CoverageBuilder(min_structure_support=2).fit(cache, split="train")
selection = Selector(mode="cover", cost="atoms").select(classes)
selection.validate()
output = selection.write_manifest(workdir / "selection")
selection.export(output / "subset.extxyz", format="extxyz", corpus=corpus)
```

Use `Corpus.from_source(config_path)` to load a YAML source. File-based factories
accept `dataset`, `revision` and `split`. For a one-shot iterator, pass
`spool_to="runs/source.extxyz"` to `Corpus.from_atoms` so export and restart can
retrieve the frames.

## Configure your dataset

Save this periodic configuration as `dataset.yaml` next to your `data/`
directory. Source and work paths resolve relative to the YAML file.

```yaml
schema_version: 1
source:
  adapter: extxyz
  path: data/train.extxyz
  name: my-dataset
  revision: v1
  split: train
coverage:
  min_structure_support: 100
execution:
  workdir: runs/my-dataset
output:
  format: extxyz
```

| Setting | Effect |
|---|---|
| `source.adapter` | Read extended XYZ (including gzip, bzip2 and xz), an ASE database (`asedb`), or native OMat24 shards (`omat24`). IDs include the dataset, revision, shard and source key by default. |
| `source.split` / `split_key` | Assign one split or read it per record. Periodic sources default to `unsplit`, while `coverage.split` defaults to `train`. Set these to match the intended training pool. |
| `coverage.min_structure_support` | Threshold *T* ≥ 2. Each distinct eligible training record counts once toward a signature's support. Unresolved tokens move to coarser classes and finally a per-element catchall. |
| `execution.workers` / `execution.batch_size` | Each periodic worker processes a batch at a time. For small samples try 2–4 records per batch and allow several batches per worker. Changing batch size creates a separate cache. [Tuning and measurements](docs/periodic-plan.md#choosing-workers-and-batch-size) |
| `corpus.invalid_record_policy` | The default `quarantine` excludes records with invalid sites from selection. Use `reference` to keep their sentinel tokens. The default `general` preset applies no element exclusions. |
| `selection.stratify_by` | Fit and cover each metadata stratum separately, e.g. `[charge, method]`. To distinguish charge only at finer token levels, set `tokenizer.charge_policy: net_round` and supply numeric net charges under `tokenizer.charge_key` (default `charge`). |
| `output.format` | Choose `extxyz`, `asedb`, or `none` for just the manifest and reports. Keep original sources available for later export. |

The periodic selector adds required records and sole suppliers, then favours
structures that cover the most new classes per atom. It prunes redundant
structures and repairs missing presence signatures. Higher *T* can change which
details survive, so compare actual costs across thresholds. Hard atom budgets
are available in the molecular workflow. [Periodic specification](https://github.com/SMTG-Bham/py-envtok/blob/main/docs/specification.md)

## Command-line interface

```bash
envtok inspect --config dataset.yaml
envtok run --config dataset.yaml
envtok sweep --config dataset.yaml --min-support 2 10 100
```

To run periodic stages separately, use `tokenize`, `index`, then `select`, each
with `--config dataset.yaml`. Tokenisation resumes committed batches by
default. Changing *T* reuses the index. For parallel tokenisation, set
`execution.workers` locally or finish all array shards before indexing a
shared work directory. [SLURM example](https://github.com/SMTG-Bham/py-envtok/blob/main/examples/slurm/tokenize_array.sbatch)

Use the selection directory printed by `run` or `select` as `run_dir` below.
Keep its cache for subsequent audits. Add `-v` before a command for progress
or `--help` after it for options.

```bash
envtok report --run "$run_dir"
envtok export --run "$run_dir" --format asedb --output subset.db
envtok baseline --run "$run_dir" --seeds 0 1 2
```

## Molecules (experimental)

Use `profile: molecular_v1` with an extended XYZ source and a label namespace
identifying its reference method. The profile protects charge, spin multiplicity
and electronic state. It combines chemical tokens with local geometry. Set
`selection.mode: budget` with exactly one of `atom_fraction` or `atom_budget`
to cap selected atoms. For `mode: cover`, omit both.

```bash
uv run --extra molecular envtok run --config examples/molecular/omol/config.yaml
uv run --extra molecular envtok benchmark --config examples/molecular/omol/config.yaml
```

The bundled OMol run keeps 154 atoms within a 162-atom ceiling. Check
`unmet_constraints` for missing mandatory targets even when the run succeeds.
Geometry-region coverage, prototype overflow and nearest-selected distances
measure different aspects of the selection. [Molecular guide and output fields](https://github.com/SMTG-Bham/py-envtok/blob/main/docs/molecular.md)

## Documentation and examples

| To explore | Start here |
|---|---|
| Periodic token grammar, coarsening ladder and differences from the paper | [Specification](https://github.com/SMTG-Bham/py-envtok/blob/main/docs/specification.md) · [Discrepancy log](https://github.com/SMTG-Bham/py-envtok/blob/main/docs/discrepancies.md) |
| Periodic compression on 1,024 OMat24 structures and parent-disjoint model evaluation | [Coverage and random comparisons](https://github.com/SMTG-Bham/py-envtok/blob/main/examples/omat24/compression-demo/README.md) · [MACE training results](https://github.com/SMTG-Bham/py-envtok/blob/main/examples/omat24/compression-demo/training.md) |
| Molecular compression on 512 OMol25 configurations and composition-disjoint model evaluation | [Coverage and geometry resolution](https://github.com/SMTG-Bham/py-envtok/blob/main/examples/molecular/omol/compression-demo/README.md) · [MACE training results](https://github.com/SMTG-Bham/py-envtok/blob/main/examples/molecular/omol/compression-demo/training.md) |
| Development, benchmarks and packaging | [Build tools](https://github.com/SMTG-Bham/py-envtok/blob/main/build_tools/README.md) · [Release procedure](https://github.com/SMTG-Bham/py-envtok/blob/main/docs/releasing.md) · [Changelog](https://github.com/SMTG-Bham/py-envtok/blob/main/CHANGELOG.md) |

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

## MACE-SCF HDF5 exchange

Install `py-envtok[hdf5]` and add a current `mace-scf/src` checkout to
`PYTHONPATH`. Set `source.adapter: hdf5` and `output.format: hdf5` to read
and write `mace_scf.structures` v1. Use `Corpus.from_hdf5` for periodic
data or `iter_extxyz("train.h5", label_namespace="orca")` for molecular
data. Molecular `export_records` selects HDF5 by `.h5` or `.hdf5` suffix.
The indexed adapter retrieves whole configurations in selection order.
Map MACE labels explicitly with `energy: info:REF_energy` and
`forces: arrays:REF_forces` under `label_sources`. ASE constraints are
unsupported by this format and cause export to fail.

Selection preserves the source frame's Fermi metadata. This includes
`REF_fermi_level`, its raw and midpoint columns, band edges, gap, units,
reference, threshold, policy and actual convention. EnvTok leaves the energy
zero unchanged. An explicit 0 eV and an absent target remain distinct in HDF5
and extended XYZ, including after a subset is reordered. Each frame keeps its
own per-atom arrays, so atom and frame metadata stay aligned. Select the
training policy upstream and validate the resulting dataset before training.
