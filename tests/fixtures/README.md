# Periodic geometry fixtures

The 20 synthetic structures in [corpus.extxyz](corpus.extxyz) have
[pinned reference outputs](../../build_tools/reference/README.md).
The independent [OMat24 comparison set](omat24.extxyz) adds 128 structures,
906 atoms and 63 elements. It exercises ChemEnv on real distorted cells of
3–20 atoms, including high-coordination sites that need random permutations.
All 128 parents are distinct and disjoint from the 40 in the
[bundled example](../../examples/omat24/small-sample/README.md).

The default cutoff comparison runs the synthetic corpus and five real cells.
The locked Python 3.14 CI job checks all 128 cells, comparing both cutoffs
against full scoring and early selection against fitting both sets. To run
the same checks locally, use

```bash
ENVTOK_FULL_OMAT24=1 uv run pytest --no-cov tests/test_chemenv.py
```

## Origin and reproduction

Barroso-Luque et al., *Open Materials 2024 (OMat24) Inorganic Materials
Dataset and Models* ([paper](https://arxiv.org/abs/2410.12771),
[dataset](https://huggingface.co/datasets/facebook/OMAT24)).
The OMat24 data are licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
The archive and native shard hashes are in the
[acquisition manifest](../../examples/omat24/small-sample/provenance.json).

These are eligible records 41–168 in order from the rattled-relax training
shard. The fixture retains the XYZ geometry, native row key, structure ID
and parent ID. It omits the calculator labels and other metadata. This
ordered small-cell sample is for regression testing.

Run the [compression demo sampler](../../examples/omat24/compression-demo/README.md#reproduce)
to produce `runs/omat24-compression-demo/data/train.extxyz` and then run

```python
import ase.io

frames = ase.io.read("runs/omat24-compression-demo/data/train.extxyz", index="40:168")
for atoms in frames:
    atoms.calc = None
    atoms.info = {k: atoms.info[k] for k in ("sid", "parent_id", "source_row_key")}
ase.io.write("tests/fixtures/omat24.extxyz", frames, format="extxyz")
```
