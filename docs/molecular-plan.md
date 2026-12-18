# Molecular qualification

The [bundled OMol25 example](../examples/molecular/omol/README.md) checks
selection and export on 29 configurations. The training experiments use
neutral singlets from that sample. Even with **all seven training targets
covered**, the radial pair models trained under a 25% budget had 30–54%
higher force error on held-out configurations than the full-pool model.

<details>
<summary>Compare the November 2026 checks and the larger archive experiment</summary>

The workflow protects charge and spin and fits representations only on
training candidates. The comparisons below use different training pools.

| Check | Scope and result |
|---|---|
| Selection, restart and export | Check deterministic IDs, saved-run audits, cache reuse, atom order, state and labels on all 29 records. CI repeats this check. [Recorded qualification](../examples/molecular/omol/qualification-results.json) |
| Selector comparison | One 25% atom ceiling, seed 0, three selectors and a separate full-pool control. Report achieved cost, missing targets and nearest-selected distances. [Molecular guide](molecular.md#read-a-budgeted-run) |
| Radial pair model | On 17 training and four composition-disjoint held-out neutral singlets, all 25% subsets covered 7/7 targets. Force RMSE rose 30–54% versus full training. At 50%, the combined selector was still about 12% above full training. [25% screen](../examples/molecular/omol/small-accuracy-results.json) · [50% follow-up](../examples/molecular/omol/half-budget-accuracy-results.json) |
| MACE on the same holdout | Four CPU models, 50% ceiling, 200 steps. Token-only and combined passed the relative force-error screen. All four models lost to predicting zero forces. [Recorded MACE screen](../examples/molecular/omol/mace-small-results.json) |
| Native archive follow-up | On 366 neutral singlets split by composition before selection, the finer cover kept 2,918/6,134 training atoms. Two of three paired model seeds were within 10% of full-pool force RMSE. [Archive experiment](../examples/molecular/omol/compression-demo/training.md) |

[Build-tool commands](../build_tools/README.md) reproduce the checks. The
pair-model runner accepts up to 128 source records and fixes the development
split across budgets. MACE runs require a separate MACE interpreter.

</details>

Local worker processes, streamed preparation, memory-mapped descriptors,
columnar manifests and memory estimates are implemented. Measurements at
100,000 records use synthetic pools. Real large-pool throughput, cluster
sharding, mixed-state model training and application-level validation remain
open. [Scaling measurements](molecular.md#scale-measurements)
