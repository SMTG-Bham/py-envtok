# Select molecules on a 25% atom budget

The bundled OMol25 example keeps **10 of 29 configurations** and **154 of
650 atoms**. That fits the 162-atom ceiling and covers all 15 mandatory
targets. The sample is small enough to run without downloading an archive.

Run the [configuration](config.yaml) from the repository root.

```bash
uv run --extra molecular envtok run --config examples/molecular/omol/config.yaml
```

Open `coverage.json` in the directory printed as `selection`. Check
`achieved_cost` against `budget`, then read `complete` and `unmet_constraints`.
Here `complete` is true, yet **481 of 650 source environments** fall outside
the fitted geometry regions. Mandatory coverage alone says little about
how closely the subset represents every local geometry.

[Recorded selection](smoke-results.json) · [Restart and export checks](qualification-results.json) · [Compare geometry settings on 512 configurations](compression-demo/README.md)

<details>
<summary>Check which molecules entered the sample</summary>

The sample contains finite configurations of H, C, N and O from the first
100 rows of the [ColabFit OMol25 train 4M mirror](https://huggingface.co/datasets/colabfit/OMol25_train_4M).
It includes 21 neutral singlets, six +1 singlets, one neutral doublet and
one −1 doublet. The conversion preserves training membership, atom order,
coordinates, energy, forces and electronic metadata.

The sample lacks verified bond graphs and family IDs. The example uses
fallback chemical tokens and groups configurations by composition. This
ordered sample is too small to represent the wider dataset.

</details>

<details>
<summary>Compare four atom budgets and see why the benchmark has 23 targets</summary>

The benchmark adds eight state and size constraints to the 15 mandatory
targets. Its defaults use a 25% ceiling and seed 0, plus a full-pool
control. To run the four fractions and three seeds in the recorded sweep,
use the following command.

```bash
uv run --extra molecular envtok benchmark \
  --config examples/molecular/omol/config.yaml \
  --fractions 0.05 0.10 0.25 1.0 --seeds 0 1 2
```

The seeds control selection. The benchmark compares coverage and costs.
The two experiments below train models on a separate neutral-singlet split.

</details>

## Tiny training/evaluation screen

All three subsets covered **7 of 7 training targets**, yet each increased
the holdout force error by more than 10% compared with full training.
Even at twice the atom budget, the combined selection missed that threshold.

<details>
<summary>Compare force errors and repeat the radial pair fits at 25% and 50%</summary>

A radial pair model with analytic forces used 17 neutral singlets for
training and four for development. No composition appeared in both groups.
The split and model settings stayed fixed across selections. The first
comparison used a 25% ceiling for each subset.

| Training selection | Configurations / atoms | Holdout force RMSE (eV/Å) | Ratio to full |
|---|---:|---:|---:|
| Full pool | 17 / 446 | 1.035 | 1.00 |
| Stratified random | 5 / 102 | 1.580 | 1.53 |
| Token-only | 6 / 111 | 1.596 | 1.54 |
| Combined | 6 / 99 | 1.349 | 1.30 |

At 50%, combined selection reached 1.162 eV/Å, about 12% above the
full-pool value of 1.035 eV/Å. Use a separate output directory for each fit.

```bash
uv run --extra molecular python build_tools/benchmark_molecular_accuracy.py

uv run --extra molecular python build_tools/benchmark_molecular_accuracy.py \
  --fraction 0.5 --workdir runs/accuracy-half --output runs/accuracy-half/results.json
```

[25% result](small-accuracy-results.json) · [50% result](half-budget-accuracy-results.json)

</details>

## Small from-scratch MACE screen

Token-only and combined selection passed the relative error check. **All four
models performed worse than predicting zero force** on the four development
configurations. This short training run cannot establish convergence or
predictive accuracy.

<details>
<summary>Inspect the four fits and rerun them with a separate MACE interpreter</summary>

The models used the same 17/4 split as the radial pair experiment and a 50%
atom ceiling for the subsets. Each model had 1,512 parameters, one interaction
and eight channels. Each trained for 200 full-batch Adam steps on one CPU
thread. The check requires complete mandatory coverage and force RMSE at
most 1.10 times the full-pool result.

| Training selection | Holdout force RMSE (eV/Å) | Relative check |
|---|---:|---|
| Full pool | 0.894 | Reference |
| Stratified random | 1.009 | Fail |
| Token-only | 0.855 | Pass |
| Combined | 0.928 | Pass |

The zero-force baseline had an RMSE of 0.758 eV/Å and the initial model
had an RMSE of 0.756 eV/Å. Replace the interpreter path with one from a
local MACE environment.

```bash
uv run --extra molecular python build_tools/benchmark_mace.py \
  --mace-python /path/to/mace/python --output runs/mace-small/results.json
```

The report includes predictions, training losses, costs, hashes and versions.

</details>

[Recorded small MACE screen](mace-small-results.json) · [Native MACE comparison on a separate sample](compression-demo/training.md)

## Source reproduction

Use `property_metadata.spin` for molecular spin multiplicity. The mirror’s
top-level `multiplicity` counts duplicate occurrences.

<details>
<summary>Regenerate the sample offline and check the field mapping</summary>

From the repository root, regenerate the extended XYZ file and provenance
from the bundled `preview.json.gz`. It contains the entire 100-row response,
including rejected rows. The converter retains CHNO records with at most
60 atoms.

```bash
uv run python build_tools/download_omol_sample.py
```

Add `--download` to fetch a fresh preview and check the mirror revision
and payload digest before writing. The viewer API is unpinned, so the
saved response hash identifies the exact input. [Provenance](provenance.json)

| Package field | ColabFit/OMol source |
|---|---|
| Total charge | `property_metadata.charge` |
| Molecular spin multiplicity | `property_metadata.spin` |
| Energy, eV | `energy` |
| Forces, eV/Å | `atomic_forces` |
| Method and basis | `method` and `property_metadata.basis_set` |
| Original calculation locator | `property_metadata.source` |

Original metadata is in the saved response and in `omol_metadata` and
`colabfit_metadata`. [ColabFit schema](https://materials.colabfit.org/docs/configuration_schema) · [FAIRChem loader](https://github.com/facebookresearch/fairchem/blob/3b0fa63389d1955e78a806078100afb25b5922c9/benchmarks/omol/force_mae.py)

</details>

Data use CC BY 4.0. Cite Levine et al., *The Open Molecules 2025 Dataset,
Evaluations, and Models* (2025) and the ColabFit redistribution, *OMol25
train 4M* (2025). Changes are bounded row extraction, CHNO/size filtering,
field mapping and precision-preserving extended XYZ conversion.
[Licence](https://creativecommons.org/licenses/by/4.0/) · [Original paper](https://arxiv.org/abs/2505.08762) · [Mirror DOI](https://doi.org/10.60732/b6f9382a)
