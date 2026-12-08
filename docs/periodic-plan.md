# Periodic qualification

The November 2026 acceptance checks cover the path from native records to
audited IDs and exported labels. The table distinguishes the generated
fixture from the native OMat24 measurements.

| Check | Recorded result |
|---|---|
| Generated 20-structure fixture, T=2 | 16 structures, 56/76 atoms and 26/26 classes. Serial, two-worker and interrupted/resumed runs agreed. Exports preserved source labels. [Native fixture check](../examples/quickstart/qualification-results.json) |
| Wheel and source distribution | Each installed into a fresh environment and passed the periodic quick start. Qualify each new candidate separately. [Recorded package check](../examples/quickstart/artifact-qualification-results.json) · [Release procedure](releasing.md) |
| Native OMat24 training shard, T=2 | All 32 structures were needed for 75/75 classes. CI repeats the native reader, restart and export checks. The eight parent-disjoint development records include Ba and Cr, absent from training, so the small accuracy screen stops before fitting. [Sample and provenance](../examples/omat24/small-sample/README.md) |
| Archive sample of 1,024 structures | T=100 removed 24.3% of atoms. A separate 823/201 training/holdout split reduced fit time, but every method's mean force RMSE exceeded the zero-force baseline. [Coverage](../examples/omat24/compression-demo/README.md) · [Training](../examples/omat24/compression-demo/training.md) |

Run the [build-tool checks](../build_tools/README.md) from the checkout.
The default selection benchmark uses 1,000 synthetic records, 200 possible
tokens and T=5. The historical million-record measurement covers coarsening
and selection only. [Scale measurements](specification.md#71-small-acceptance-check-and-historical-scale-measurements)

Full-corpus geometry throughput, held-out learning curves and simulation
accuracy remain open. Periodic hard budgets, repeated witnesses and a
paper-specific profile are outside the implemented reference workflow.
