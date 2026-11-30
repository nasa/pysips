# Continuous integration and release validation

All validation lives in `.github/workflows/validate.yml` (workflow name
`Validate`). It runs on:

- pull requests targeting `develop` or `main`;
- pushes to `develop` or `main`;
- manual runs (`workflow_dispatch`), for diagnostics;
- `workflow_call`, so release workflows can validate the exact tagged commit.

`Validate` has read-only permissions and never publishes. Branch, PR, and
manual runs only upload GitHub Actions artifacts.

## Check names

Branch protection should require these check names. They are stable job
names: renaming a job renames its check.

| Check name | What it verifies |
| --- | --- |
| `Validation passed` | Aggregate gate: fails unless every job below succeeded. |
| `Tests (Python 3.11)` … `Tests (Python 3.14)` | Full test suite, editable install, latest published dependencies. |
| `Tests (minimum dependencies)` | Full test suite on Python 3.11 with `bingo-nasa==0.6.0rc3` and `smcpy==0.1.17`. |
| `Lint (Python 3.11)` … `Lint (Python 3.14)` | `pylint pysips --fail-under=10`. |
| `CI script tests` | `pytest ci/tests/`: rehearses release-gate acceptance and rejection paths (tag format, lineage, version match) without uploading. |
| `Build distributions` | Builds the sdist and a wheel from that sdist using tracked files only, runs `twine check --strict`, checks resources are included, and uploads the tested distributions. |
| `Installed package (Python 3.11)` … `Installed package (Python 3.14)`, `Installed package (minimum dependencies)` | Installs the built wheel with published dependencies in a fresh virtual environment. Runs the full test suite from outside the checkout, including every advertised built-in Prior configuration in `tests/integration/test_shipped_prior_configurations.py`, then runs the `pysips-fit-zk` CLI. |
| `Documentation` | Sphinx HTML build. |

Requiring only `Validation passed` is enough, and it stays valid when the
Python matrix changes. When another workflow calls `Validate`, its checks
appear with the caller's job prefix, for example
`validate / Validation passed`.

## What fails the pipeline

- The checkout has untracked or modified files before the build.
- A git-tracked file under `pysips/` (a module or a Prebuilt Prior Artifact)
  is missing from the wheel or sdist. An untracked file under `pysips/`, or a
  top-level package other than `pysips` (such as `tests`), ends up in a
  distribution.
- `twine check --strict` reports metadata problems.
- The installed-package tests import `pysips` from the checkout or from an
  editable install.
- **Any** installed-package test is skipped or xfailed. A missing artifact or
  optional dependency fails the check instead of being excused.
- `pip check` reports inconsistent dependencies.

## Tested artifacts

`Build distributions` builds once per run and uploads one artifact named
`pysips-dist-<commit sha>-run<run id>-<run attempt>`. It contains:

- the wheel and sdist;
- `PROVENANCE.txt`: repository, commit, ref, event, workflow, run id, and run
  attempt;
- `SHA256SUMS` for both distributions.

The installed-package jobs test those exact files. Callers get the artifact
name from the `dist-artifact` output of the reusable workflow, so they can
publish the same files without rebuilding (see `.github/workflows/pypi.yml`
and `releasing.md`).
For pull requests, the commit is GitHub's merge commit for the PR.

The `Documentation` job uploads the built HTML as the `documentation`
artifact. `.github/workflows/docs.yml` deploys it to GitHub Pages after a
successful `Validate` run for a push to `main`. GitHub only runs
`workflow_run` workflows from the default branch, so `docs.yml` must exist
there.

## Reproducing locally

Run from a clean checkout of the commit under test. Unset `PYTHONPATH` if it
contains an empty entry or the checkout, because that masks the installed
package (the installed-package check reports this).

```bash
# Tests and lint (editable install)
pip install pytest pytest-mock pylint
pip install -e .
pytest tests/
pylint pysips --fail-under=10

# Build and check distributions (sdist first, then a wheel from the sdist)
pip install build twine
git status --porcelain --untracked-files=all   # must be empty
python -m build --outdir dist/
twine check --strict dist/*
python ci/check_distributions.py dist/

# Installed-package tests in a fresh environment outside the checkout
python -m venv /tmp/pysips-venv
/tmp/pysips-venv/bin/pip install pytest pytest-mock "$(ls dist/pysips-*.whl)[fitting-plots]"
# For the minimum-dependency variant, also pass: "bingo-nasa==0.6.0rc3" "smcpy==0.1.17"
/tmp/pysips-venv/bin/pip check
env -u PYTHONPATH /tmp/pysips-venv/bin/python ci/run_installed_tests.py --checkout . tests/
/tmp/pysips-venv/bin/pysips-fit-zk --help

# Release gate rehearsal tests
pytest ci/tests/

# Documentation
pip install -r docs/requirements.txt
(cd docs && sphinx-build -b html . _build/html)
```

`ci/run_installed_tests.py` copies the tests directory to a temporary
location and runs pytest there. Extra pytest arguments go after the tests
directory, for example `... tests/ -k shipped_prior`.
