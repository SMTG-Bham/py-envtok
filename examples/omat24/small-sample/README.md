# Small real OMat24 sample

Run from the repository root using the bundled native shard.

```bash
uv run --extra omat24 envtok run --config examples/omat24/small-sample/config.yaml
```

At T=2, all **32 training structures and 237 atoms** were needed to cover
75/75 classes and all four presence families. Open `report.html` and
`subset.extxyz` in the printed selection directory. Repeating the command
reuses completed tokenisation. [Larger example with compression](../compression-demo/README.md)

## Source and labels

The sampler took the first 40 eligible native rows from
`train/rattled-relax/train.aselmdb` in a local OMat24 1M archive. Each has a
distinct parent ID, at most 20 atoms and finite energy, forces and stress.
The La–Lu/Ac–Lr exclusion removed 19 of the first 59 rows. The 32 training
and eight development records all come from the official training partition.
Their parents are disjoint. Development includes Ba and Cr, absent from the
52-element training vocabulary.

The ASE-LMDB and XYZ files carry the same structures and labels. Metadata
records native row IDs, `sid`, parent and split. XYZ string encoding preserves
empty strings and numeric-looking identifiers. The acquisition manifest records
local archive, shard and sample hashes, units and exclusions. The upstream
archive checksum lacks independent verification. [Provenance](provenance.json)

Source data use CC BY 4.0. Cite Barroso-Luque et al., *Open Materials 2024
(OMat24) Inorganic Materials Dataset and Models*. [Paper](https://arxiv.org/abs/2410.12771) · [Dataset card](https://huggingface.co/datasets/facebook/OMAT24)

## Reproduce the checks

To regenerate the bundled sample from a local archive, use the sampler.

```bash
uv run --extra omat24 python build_tools/sample_omat24.py --archive /data/omat24_1M.tar.gz
```

To compare serial, parallel and resumed runs against the acquisition manifest,
run the qualification script.

```bash
uv run --extra omat24 python build_tools/qualify_periodic.py \
  --source examples/omat24/small-sample/train.aselmdb \
  --revision local-1M-shard-d7be82771964f041 \
  --source-provenance examples/omat24/small-sample/provenance.json \
  --output runs/omat24-small-demo/qualification-results.json
```

The recorded runs agreed on tokens and selected IDs. All exported frames
passed geometry, metadata and label comparisons. Wall times were 45.60 s
serial, 25.58 s with two workers and 26.27 s after 5.58 s of interrupted work.
Parent peak RSS was 387 MiB. Worker memory was unmeasured. [Qualification report](qualification-results.json) · [Accuracy preflight](accuracy-results.json)
