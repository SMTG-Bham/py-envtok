# Releasing py-envtok

Set the version in [pyproject.toml](../pyproject.toml), run `uv lock`, and
move the corresponding [changelog](../CHANGELOG.md) entries from `Unreleased`
under the version and date. The release tag must be `v` followed by the exact
project version.

## Qualify the candidate

From a clean candidate checkout, use standard CPython 3.14 and uv 0.13.6 or
newer. Start with an empty `dist/` so qualification finds exactly one wheel
and one source distribution.

```bash
uv sync --locked
uv run --locked prek run --all-files --show-diff-on-failure
uv run --locked mypy
uv run --locked --no-default-groups --group test pytest
uv run --locked --extra molecular --no-default-groups --group test pytest
uv build --no-sources
uv run --locked python build_tools/qualify_artifacts.py
```

The artifact check installs each distribution in a fresh environment, checks
metadata, dependencies, typing and licence files, and runs the periodic quick
start through export. Keep `runs/artifact-qualification.json` with its hashes.
Run the README's Python example with the installed package outside the checkout
and check access to the links in the release notes.

Require passing CI on the tagged commit. Linux CI tests standard CPython
3.11–3.14 with locked and lowest direct dependencies, the locked molecular extra,
and the bundled native sample checks. [CI workflow](../.github/workflows/ci.yml)

The archived November 5 name check used the former distribution name
`envtok`. Configure publishing under `py-envtok`. [Historical check](../examples/quickstart/publication-readiness.json)

## Configure publishing once

Configure a PyPI trusted publisher for project `py-envtok` with GitHub owner
`SMTG-Bham`, repository `py-envtok`, workflow `release.yml` and environment
`pypi`. Create the matching GitHub environment, allow the intended tags, and
configure reviewers if required. Use a pending publisher for a new project or
add a publisher in the existing project's settings. [New project](https://docs.pypi.org/trusted-publishers/creating-a-project-through-oidc/) · [Existing project](https://docs.pypi.org/trusted-publishers/adding-a-publisher/)

## Publish the qualified commit

1. Read the version with `uv version --short`. Tag the qualified commit, push
   the tag and draft the GitHub release against it using the dated changelog.
2. For a GitHub-only release, include `<!-- skip-pypi -->` in the release body
   before publishing. Qualification still runs.
3. Publish the GitHub release to trigger the workflow. It runs CI, checks the
   tag against the project version, builds and qualifies both distributions,
   then uploads them with attestations after any environment approval.
   Actions retains the distributions and their qualification report. [Release workflow](../.github/workflows/release.yml)
4. For a PyPI release, verify both files on the project page and install the
   exact version in a fresh environment. [PyPI project](https://pypi.org/project/py-envtok/)

```bash
release_version=$(uv version --short)
check_dir=$(mktemp -d)
uv venv --python 3.14 "$check_dir/venv"
uv pip install --python "$check_dir/venv/bin/python" "py-envtok==$release_version"
"$check_dir/venv/bin/envtok" --version
"$check_dir/venv/bin/python" -m envtok --help
```
