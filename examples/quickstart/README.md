# Read a periodic selection report

Run the 20-structure synthetic fixture from the repository root. Its minimum
support is two distinct training records. [Configuration](config.yaml)

```bash
config=examples/quickstart/config.yaml
uv run envtok inspect --config "$config" --sample 20
uv run envtok run --config "$config"
```

Open `report.html` or `coverage.json` in the directory printed as `selection`.

## What did the cover retain?

| Question | Field in `coverage.json` | Result on the fixture |
|---|---|---|
| Which records entered selection? | `processing.records_by_status`, `processing.eligible_by_policy` | All 20 have status `ok` and are eligible under the configured quarantine policy. |
| How much data was kept? | `structures`, `atoms` | 16/20 configurations (80%) and 56/76 atoms (73.7%). |
| Which guarantees were met? | `classes`, `presence` | 26/26 fitted classes. All signatures in each of the four presence families have a selected witness. |
| How much fine detail survived? | `full_tokens` | 32/33 distinct full tokens. Those 32 token types occur at 75/76 eligible sites. |

ChemEnv failed on one structure. CrystalNN recovered both sites, keeping the
structure eligible. Check `processing.failures` for the stage, fallback and
fatal flag. Frequency-weighted coverage counts all eligible sites with a
represented token, which explains why 56 retained atoms can cover token types
found at 75 source sites.

## Why was a particular structure kept?

From the selection directory, read the reasons in export order.

```python
import pyarrow.parquet as pq

manifest = pq.read_table(
    "selected_manifest.parquet", columns=["record_id", "natoms", "reason"]
)
print(manifest.to_pylist()[0])
```

Nine records were sole suppliers (`mandatory`), four entered the greedy
cover (`cover`), and three supplied missing presence signatures (`repair:...`).
To retain an eligible record explicitly, add its full ID to
`selection.required_records`. Its reason becomes `user`.

## Compare against random sampling

Set `run_dir` to the printed selection directory.

```bash
uv run envtok baseline --run "$run_dir" --seeds 0 1 2
```

Read `baselines/summary.json` for actual costs. At the 56-atom ceiling,
seed 1 keeps 55 atoms and covers 22/26 classes. Its `baselines/random-seed1/coverage.json`
lists missing classes and presence signatures. For threshold comparisons,
`envtok sweep` writes `sweep_summary.json` with a report directory per threshold.
[OMat24 sweep on 1,024 structures](https://github.com/SMTG-Bham/py-envtok/blob/main/examples/omat24/compression-demo/README.md)
