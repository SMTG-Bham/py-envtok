# Build and benchmark tools

Run these checks from the repository root. For a quick test of the complete
workflow, start with the [small acceptance runs](#small-acceptance-runs).
To work on the package, install the locked development environment and run
the checks below. The test suite requires 100% branch coverage.

```bash
uv sync --locked
uv run prek run --all-files
uv run mypy
uv run pytest
```

<details>
<summary>Test molecular descriptors and indexed HDF5 files</summary>

Use `uv run --extra molecular pytest` to exercise RDKit and SOAP. To run the
HDF5 round-trip tests, [configure your codec](../README.md#hdf5-exchange)
in the test environment, then run `uv run --extra hdf5 pytest`. With
`ENVTOK_HDF5_CODEC` unset, the suite runs the adapter checks and skips
the tests that read and write real shards.

</details>

## Conda environment

<details>
<summary>Set up an editable checkout with the OMat24 and molecular extras</summary>

Conda supplies Python from conda-forge. Pip installs the checkout in editable
mode. Run these commands from the repository root so pip can find the
`dev` group in `pyproject.toml`.

```bash
conda env create -f build_tools/environment_dev.yml
conda activate envtok-dev
python -m pip install --group dev
prek run --all-files
mypy
pytest
```

For a runtime-only environment, use `build_tools/environment.yml` and activate
`envtok`. Add an extra with, for example, `python -m pip install -e '.[molecular]'`.
Conda resolves versions within project bounds. The development file caps NumPy
below 2.5 because ASE 3.29 raises deprecation warnings with newer NumPy.
In an activated Conda environment omit `uv run` and its extra flags below.
Building and qualifying distributions still requires uv.

</details>

## Small acceptance runs

```bash
uv run --extra omat24 python build_tools/qualify_periodic.py
uv run --extra molecular python build_tools/qualify_molecular.py
```

The periodic check writes 20 synthetic structures to a native LMDB shard and
compares serial, parallel and resumed runs. The molecular check verifies IDs,
restart and exported labels and state on 29 real OMol configurations. Default
reports are `runs/periodic-check.json` and `runs/molecular-qualification.json`.
Use `--output` to redirect them. [Native OMat24 sample check](../examples/omat24/small-sample/README.md)

## Measure runtime and memory

<details>
<summary>Measure selection alone or include molecular feature calculation</summary>

```bash
uv run python build_tools/benchmark_selection.py
uv run python build_tools/benchmark_molecular.py selection --records 1000 4000
uv run --extra molecular python build_tools/benchmark_molecular.py pipeline \
  --config examples/molecular/omol/config.yaml --workdir runs/omol-timing
```

The first two commands isolate selection on synthetic pools. The third times
the molecular pipeline through selection. Pass `--fresh` for cold feature
timings. [Measured pool sizes and memory use](../docs/molecular.md#scale-measurements)

</details>

## Compare model errors on held-out data

The periodic check stops before fitting when the holdout contains elements
absent from training. The bundled sample demonstrates this case. The
molecular check fits a radial pair model on the same split at each budget.

<details>
<summary>Run the periodic input checks and compare molecular fits at 25% and 50%</summary>

```bash
uv run python build_tools/benchmark_periodic_accuracy.py
uv run --extra molecular python build_tools/benchmark_molecular_accuracy.py
uv run --extra molecular python build_tools/benchmark_molecular_accuracy.py \
  --fraction 0.5 --workdir runs/half-budget --output runs/half-budget/results.json
```

Inspect `runs/periodic-accuracy/results.json` for parent overlap and element
coverage. The default 25% molecular result goes to
`runs/small-accuracy/results.json`. The [small MACE experiment](../examples/molecular/omol/README.md#small-from-scratch-mace-screen)
requires a separate interpreter.

</details>

## Native archive examples

| Local archive | Prepare and select | Train and evaluate MACE |
|---|---|---|
| OMat24 1M | 1,024 distinct-parent training structures, threshold sweep and random baselines. [Sampling and coverage](../examples/omat24/compression-demo/README.md) | Freeze a parent-disjoint holdout, then train full-pool, T=2, T=100 and random models. [Periodic results](../examples/omat24/compression-demo/training.md) |
| OMol25 4M | 512 finite CHNO configurations, two prototype caps and atom-budget comparisons. [Sampling and geometry](../examples/molecular/omol/compression-demo/README.md) | Freeze a composition-disjoint neutral-singlet holdout, then compare the two covers, random and full-pool training. [Molecular results](../examples/molecular/omol/compression-demo/training.md) |

## Qualify built packages

```bash
uv build --no-sources
uv run python build_tools/qualify_artifacts.py
```

Keep exactly the candidate wheel and sdist in `dist/`. Qualification installs
each with its dependencies in a fresh environment. Pass `--uv /path/to/uv`
if needed. Use `--offline` when the required distributions are cached.
[Release procedure](../docs/releasing.md) · [Reference fixtures](reference/README.md)
