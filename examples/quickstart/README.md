# Read a periodic selection report

EnvTok keeps **16 of 20 structures** in this synthetic example. The subset
covers **all 26 fitted classes** with just 56 of the original 76 atoms.
One of the 33 distinct site tokens is missing. Here’s how to see why.

Run the [bundled configuration](config.yaml) from the repository root.

```bash
config=examples/quickstart/config.yaml
uv run envtok inspect --config "$config" --sample 20
uv run envtok run --config "$config"
```

Open `report.html` in the directory printed as `selection`. The same
directory contains the audit in `coverage.json` and the selected structures
with their original labels in `subset.extxyz`.

## What did the cover retain?

A full token describes a site in detail. This example sets the minimum
support to two distinct training records. EnvTok groups rarer tokens into
coarser classes. A selected structure can represent a class even if it
contains only one of that class’s detailed tokens.

<details>
<summary>Read the coverage fields and check the geometry fallback</summary>

| Question | Field in `coverage.json` | Result on the fixture |
|---|---|---|
| Which records entered selection? | `processing.records_by_status`, `processing.eligible_by_policy` | All 20 have status `ok` and are eligible under the quarantine policy. |
| How much data was kept? | `structures`, `atoms` | 16/20 structures (80%) and 56/76 atoms (73.7%). |
| Which requirements were met? | `classes`, `presence` | The selection covers 26/26 fitted classes and every signature in all four presence families. |
| How much detail survived? | `full_tokens` | The subset contains 32/33 distinct full tokens. Those 32 types occur at 75/76 eligible sites. |

Frequency-weighted coverage counts every eligible source site whose token
appears in the subset. This explains why 56 selected atoms can represent
token types found at 75 source sites.

ChemEnv failed on one structure. CrystalNN recovered both sites, keeping the
structure eligible. See `processing.failures` for the stage, fallback and
fatal flag.

</details>

## Why was a particular structure kept?

Nine structures were the only suppliers of a class. The greedy selector
added four more, then three more filled gaps in required presence signatures.

<details>
<summary>Look up a record in the manifest or require a specific structure</summary>

From the selection directory, read the reasons in export order.

```python
import pyarrow.parquet as pq

manifest = pq.read_table(
    "selected_manifest.parquet", columns=["record_id", "natoms", "reason"]
)
print(manifest.to_pylist()[0])
```

Look for `mandatory` (sole supplier), `cover` (greedy selection) or
`repair:...` (missing signature). To keep an eligible record explicitly,
add its full ID to `selection.required_records` in the YAML. Its reason
becomes `user`.

The [Python walkthrough](quickstart.py) also checks the exported records
against the input, including IDs, atom order, geometry, arrays and labels.
Run it from the repository root with `uv run python examples/quickstart/quickstart.py`.

</details>

## Compare against random sampling

With the same 56-atom ceiling, random seed 1 keeps 55 atoms and covers
**22 of 26 classes**. EnvTok covers all 26.

<details>
<summary>Repeat the comparison with three seeds and vary the support threshold</summary>

From the repository root, set `run_dir` to the path printed as `selection`
by the first run.

```bash
uv run envtok baseline --run "$run_dir" --seeds 0 1 2
uv run envtok sweep --config examples/quickstart/config.yaml --min-support 2 10 100
```

Check `baselines/summary.json` in the selection directory for each subset’s
actual atom count. Open `baselines/random-seed1/coverage.json` for missing
classes and presence signatures. The sweep writes
`runs/quickstart/sweep_summary.json` and a report directory per threshold.

</details>

[Compare four thresholds on 1,024 OMat24 structures](https://github.com/SMTG-Bham/py-envtok/blob/main/examples/omat24/compression-demo/README.md)
