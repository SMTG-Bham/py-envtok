# OMol25 training smoke sample

These 29 finite CHNO configurations (650 atoms) come from the first 100 rows
of the ColabFit OMol25 train 4M mirror. They include 21 neutral singlets, six
+1 singlets, one neutral doublet and one −1 doublet. The sample preserves
training membership, atom order, coordinates, energy, forces and electronic
metadata. Without verified bond graphs or family IDs, the example uses
fallback chemical tokens and composition grouping. [Mirror](https://huggingface.co/datasets/colabfit/OMol25_train_4M)

From the repository root, select up to 25% of the training atoms.

```bash
uv run --extra molecular envtok run --config examples/molecular/omol/config.yaml
```

The recorded run selected 10 configurations (154 atoms) within the 162-atom
ceiling and covered all 15 mandatory targets. Of the 650 source environments,
481 lay outside the fitted prototype radii. The historical sweep used four
budgets and three seeds. The benchmark defaults to 25% and seed 0, plus a
full-pool control. It adds state/size constraints for 23 mandatory targets.
[Smoke results](smoke-results.json) · [Restart and export checks](qualification-results.json)

## Tiny training/evaluation screen

```bash
uv run --extra molecular python build_tools/benchmark_molecular_accuracy.py
```

A radial pair model with analytic forces used 17 neutral singlets for training
and four composition-disjoint singlets for development. The split and model
settings were fixed across selections.

| Training selection | Configurations / atoms | Holdout force RMSE (eV/angstrom) | Relative to full |
| --- | --- | --- | --- |
| Full pool | 17 / 446 | 1.035 | 1.00 |
| Stratified random | 5 / 102 | 1.580 | 1.53 |
| Token-only | 6 / 111 | 1.596 | 1.54 |
| Combined | 6 / 99 | 1.349 | 1.30 |

All three subsets covered 7/7 training targets. Each exceeded the 10%
force-RMSE regression threshold relative to full training. At a 50% ceiling,
combined selection reached 1.162 eV/Å, still about 12% above the full-pool
1.035. Use `--fraction 0.5` and a separate `--workdir` and `--output` to
repeat the follow-up. [25% result](small-accuracy-results.json) · [50% result](half-budget-accuracy-results.json)

## Small from-scratch MACE screen

```bash
uv run --extra molecular python build_tools/benchmark_mace.py \
  --mace-python /path/to/mace/python --output runs/mace-small/results.json
```

A separate interpreter trained four fresh MACE models on the same 17/4 split.
Each had 1,512 parameters, one interaction, eight channels and 200 full-batch
Adam steps on one CPU thread. Subsets used a 50% atom ceiling.

| Training selection | Holdout force RMSE (eV/angstrom) | Relative screen |
| --- | --- | --- |
| Full pool | 0.894 | Reference |
| Stratified random | 1.009 | Fail |
| Token-only | 0.855 | Pass |
| Combined | 0.928 | Pass |

Token-only and combined selection passed the relative screen. All four
final models exceeded the zero-force RMSE (0.758 eV/Å) and the initial model's
RMSE (0.756 eV/Å). The report includes predictions, training losses, costs,
hashes and versions. The larger native-archive experiment uses a separate
sample. [Recorded small MACE screen](mace-small-results.json) · [Native MACE comparison](compression-demo/training.md)

## Source reproduction

From the repository root, regenerate the XYZ and provenance offline.

```bash
uv run python build_tools/download_omol_sample.py
```

The bundled `preview.json.gz` contains the entire 100-row response, including
rejected rows. The converter retains CHNO records with at most 60 atoms.
`--download` fetches the bounded preview and checks the mirror revision and
payload digest before writing. The viewer API is unpinned, so the saved response
hash identifies the exact input. [Provenance](provenance.json)

| Package field | ColabFit/OMol source |
| --- | --- |
| Total charge | `property_metadata.charge` |
| Molecular spin multiplicity | `property_metadata.spin` |
| Energy, eV | `energy` |
| Forces, eV/angstrom | `atomic_forces` |
| Method and basis | `method` and `property_metadata.basis_set` |
| Original calculation locator | `property_metadata.source` |

Use `property_metadata.spin` for molecular spin multiplicity. The mirror's
top-level `multiplicity` counts duplicate occurrences. Original metadata is
in the saved response and in `omol_metadata` and `colabfit_metadata`.
[ColabFit schema](https://materials.colabfit.org/docs/configuration_schema) · [FAIRChem loader](https://github.com/facebookresearch/fairchem/blob/3b0fa63389d1955e78a806078100afb25b5922c9/benchmarks/omol/force_mae.py)

Data use CC BY 4.0. Cite Levine et al., *The Open Molecules 2025 Dataset,
Evaluations, and Models* (2025) and the ColabFit redistribution, *OMol25
train 4M* (2025). Changes are bounded row extraction, CHNO/size filtering,
field mapping and precision-preserving extended XYZ conversion.
[Licence](https://creativecommons.org/licenses/by/4.0/) · [Original paper](https://arxiv.org/abs/2505.08762) · [Mirror DOI](https://doi.org/10.60732/b6f9382a)
