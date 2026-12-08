# Reference environment and golden fixtures

Generate golden tokens from upstream commit
`723696de2c26584b8a907ef900690c0caf3c7b68` in its pinned Python 3.10.13
environment. Tests compare the package against those saved tokens and defaults.
[Reference implementation](https://github.com/em819/omat24-chemenv-subset/tree/723696de2c26584b8a907ef900690c0caf3c7b68)

| File | Role |
|---|---|
| `requirements.txt` | Pins copied from the reference `envA-chemenv` environment |
| `vendored_tokenizer.py` | Upstream lines 198–517 verbatim, plus `process_single_structure` without MPI/HDF5 (MIT, see `LICENSES/`) |
| `generate_golden.py` | Tokenises `tests/fixtures/corpus.extxyz` and writes the golden JSON |
| `introspect_defaults.py` | Dumps the effective library defaults the profile freezes |

## Regenerating

Run from the repository root with uv.

```bash
uv run python build_tools/make_fixture_corpus.py
uv venv --python 3.10.13 .ref-venv
uv pip install --python .ref-venv/bin/python -r build_tools/reference/requirements.txt
.ref-venv/bin/python build_tools/reference/generate_golden.py tests/fixtures/corpus.extxyz tests/fixtures/reference/tokens-723696d.json
.ref-venv/bin/python build_tools/reference/introspect_defaults.py > tests/fixtures/reference/defaults-723696d.json
```

The token fixture records the generating environment's package versions.
Compare effective defaults on the development stack with the saved defaults.
Freeze any relied-on difference in `envtok.profiles.reference` or document it
in the [discrepancy log](../../docs/discrepancies.md). Ruff excludes the vendored
file so formatting preserves the upstream functions.
