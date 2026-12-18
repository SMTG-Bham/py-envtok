# Select structures from a native OMat24 shard

Can every structure in a small dataset be essential? At a support threshold
of 2, EnvTok kept **all 32 training structures and 237 atoms** to cover
75 classes and all four presence families. The
[1,024-structure example](../compression-demo/README.md) shows how the
result changes on a larger pool.

Run the bundled sample from the repository root.

```bash
uv run --extra omat24 envtok run --config examples/omat24/small-sample/config.yaml
```

Open `report.html` and `subset.extxyz` in the printed selection directory.
Repeating the command reuses completed tokenisation.

## Source and labels

The eight development records share no parents with the training records.
They include Ba and Cr, which are absent from the training set. The
[accuracy check](accuracy-results.json) therefore stops before fitting.

<details>
<summary>Inspect row filters, label checks and archive provenance</summary>

The sampler took the first 40 eligible native rows from
`train/rattled-relax/train.aselmdb` in a local OMat24 1M archive. Each has a
distinct parent ID, at most 20 atoms and finite energy, forces and stress.
The La–Lu/Ac–Lr exclusion removed 19 of the first 59 rows. The 32 training
and eight development records all come from the official training partition.
The training vocabulary contains 52 elements.

The ASE-LMDB and XYZ files carry the same structures and labels. Metadata
records native row IDs, `sid`, parent and split. XYZ string encoding preserves
empty strings and numeric-looking identifiers. The acquisition manifest records
local archive, shard and sample hashes, units and exclusions. The upstream
archive checksum lacks independent verification. [Provenance](provenance.json)

</details>

Source data use CC BY 4.0. Cite Barroso-Luque et al., *Open Materials 2024
(OMat24) Inorganic Materials Dataset and Models*. [Paper](https://arxiv.org/abs/2410.12771) · [Dataset card](https://huggingface.co/datasets/facebook/OMAT24)

## Reproduce the checks

<details>
<summary>Regenerate the sample and compare serial, parallel and resumed selections</summary>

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
Parent peak RSS was 387 MiB. Worker memory was unmeasured. [Qualification report](qualification-results.json)

</details>
