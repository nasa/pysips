# Releasing

Publication is handled by `.github/workflows/pypi.yml`. **Pushing an eligible
release tag is the release authorization.** No separate approval step
exists: once every gate passes, the tagged commit's validated distributions
are uploaded to public PyPI automatically. Release candidates are public
PyPI prereleases, not TestPyPI uploads. TestPyPI is no longer used.

## Tags

| Tag | Kind | Must be reachable from | GitHub Release |
| --- | --- | --- | --- |
| `X.Y.Z` | final | `main` | stable, marked latest |
| `X.Y.ZrcN` | release candidate | `develop` or `main` | prerelease |

Components are decimal integers without leading zeros and without a `v`
prefix (matching the existing `0.1.0`, `0.1.1`, `0.2.0` tags). Any other tag
fails `Release eligibility` and publishes nothing. A final release always
needs its own final tag. RC publication or validation never triggers a final
release.

Published versions are immutable. To change a candidate, tag a new `rcN`.
Do not delete and re-push a tag.

## What happens on a tag push

| Job (check name) | Gate |
| --- | --- |
| `Release eligibility` | `ci/release_gate.py tag`: tag format, tag resolves to the pushed commit, and lineage (above). |
| `validate / …` | The full `Validate` pipeline (see `ci.md`) on the exact tagged commit. It builds the wheel and sdist once and tests them. |
| `Release version` | Verifies `SHA256SUMS` and that `PROVENANCE.txt` names the tagged commit. `ci/release_gate.py dist-version` then requires that both distributions' metadata versions equal the tag exactly. |
| `Publish Python 🐍 distribution 📦 to PyPI` | Uploads the validated files (no rebuild) via Trusted Publishing. |
| `Sign … and upload them to GitHub Release` | Signs the same files with Sigstore and creates the GitHub Release (prerelease for RCs). Attaches the distributions, signatures, `PROVENANCE.txt`, and `SHA256SUMS`. |

Each job depends on the ones before it, so a failed gate stops the run before
upload. The workflow has no concurrency group, so no branch or tag run can
cancel an in-progress release. Workflow-level permissions are
`contents: read`. Only the publish job gets `id-token: write`, and only the
GitHub Release job gets `contents: write` and `id-token: write`.

Branch pushes, pull requests, and manual runs cannot publish:
`pypi.yml` only triggers on tag pushes, and `Validate` has no publish steps.

The version comes from setuptools-scm. If one commit carries both an RC tag
and a final tag, setuptools-scm normally picks the final version. If it
doesn't, `Release version` fails and nothing is uploaded. Tag the final on a
new commit, such as the merge commit on `main`, instead.

## Releasing

1. Merge the release content through a reviewed PR so all required checks
   pass on `develop` (candidate) or `main` (final). For a final release, that
   PR also finalizes `CHANGELOG.md`: rename `## [Unreleased]` to
   `## [X.Y.Z] - YYYY-MM-DD` and add a new empty `## [Unreleased]` section
   above it. RCs leave the changelog under `[Unreleased]`.
2. Check out the exact merged commit and confirm it is on the right branch:
   `git fetch origin && git merge-base --is-ancestor HEAD origin/main`
   (use `origin/develop` for an RC).
3. Tag and push: `git tag 1.2.0rc1 && git push origin 1.2.0rc1`.
4. Watch the `Publish Python 🐍 distribution 📦 to PyPI` run. Afterwards,
   edit the GitHub Release notes. Paste in the release's `CHANGELOG.md`
   section (or the current `[Unreleased]` section for an RC).
5. Verify the published release from PyPI in a clean environment outside the
   checkout, against the checksums attached to the GitHub Release:

   ```bash
   git fetch origin --tags
   gh release download 1.2.0rc1 --pattern SHA256SUMS --dir /tmp/rel  # or download it from the release page
   PYTHON=python3.11 ci/verify_published_release.sh 1.2.0rc1 /tmp/rel/SHA256SUMS
   PYTHON=python3.11 MINIMUM=1 ci/verify_published_release.sh 1.2.0rc1 /tmp/rel/SHA256SUMS
   ```

   The script installs the exact version from pypi.org without using the
   pip cache. It runs the tagged commit's full test suite against the
   installed package (no skips, no checkout imports), the README regressor
   example, a size-calibrated Prior fit, and `pysips-fit-zk --help`. It
   writes an `evidence.md` file recording the version, commit, file hashes,
   and environment.

## Partial-publication recovery

- **Failure before `Publish … to PyPI`:** nothing was uploaded. Fix the
  cause on the branch and release under a new tag. If the failure was
  transient, such as a runner or network error, use *Re-run failed jobs* on
  the same run.
- **PyPI upload failed partway** (for example, the wheel uploaded but the
  sdist did not): use *Re-run failed jobs*. A rerun reuses the same
  validated artifact, and `skip-existing` skips files already on PyPI.
- **PyPI succeeded but the GitHub Release job failed:** use *Re-run failed
  jobs*. The job reuses an existing release and overwrites (`--clobber`) its
  assets with new signatures of the same files.
- **A bad version reached PyPI:** do not delete and re-upload, because PyPI
  forbids reusing file names. Yank the release on PyPI if needed and publish
  a new version.
- Never move or recreate a published tag. Repository rules should prevent
  it (see below).

## Maintainer settings (manual, not set by workflow files)

Workflow edits alone do not configure these settings. Each one needs
repository admin or PyPI owner access and must be checked in the live
settings.

1. **Branch rulesets for `develop` and `main`**
   - Require a pull request with at least one approving review. Dismiss
     stale approvals on new commits.
   - Required status check: `Validation passed` (from the `Validate`
     workflow). Optionally list the individual checks from `ci.md`. Require
     branches to be up to date before merging.
   - Block force pushes and deletion.
   - Bypass list: repository admins only, used only for emergency fixes.
     Record each bypass in the PR or an issue.
2. **Tag ruleset** targeting all tags (`**`)
   - Restrict creation to maintainers: add only the maintainer team or
     admins to the bypass list. Everyone else is blocked from creating
     tags.
   - Restrict updates and deletion for everyone (no bypass), so published
     release identities cannot be rewritten.
3. **Actions settings**
   - Workflow permissions: *Read repository contents and packages
     permissions* (read-only default).
   - Do not allow GitHub Actions to create or approve pull requests.
4. **`pypi` environment** (Settings → Environments)
   - No required reviewers and no wait timer: the tag push is the
     authorization.
   - Deployment branches and tags: *Selected branches and tags*, with tag
     rule `*.*.*`. The workflow gate does the exact format check.
5. **PyPI Trusted Publisher** for project `pysips`
   (pypi.org → Manage → Publishing). Owner `nasa`, repository `pysips`,
   workflow `pypi.yml`, environment `pypi`. Remove any TestPyPI publisher
   and any long-lived PyPI API tokens stored as repository secrets.
6. **GitHub Pages** is deployed by `docs.yml` through `workflow_run`.
   GitHub only runs it from the default branch.

## Rehearsal evidence vs. live configuration

`pytest ci/tests/` (the `CI script tests` check) rehearses acceptance and
rejection paths for tag format, lineage, tag target, and version match,
without uploading. A local rehearsal on a throwaway clone with real builds is
described in the issue 07 record (`docs/issues/branch-promotion-readiness/`).
These show that the workflow logic is correct. They do **not** show that the
rulesets, environment, or Trusted Publisher above are configured. Check
those in the GitHub and PyPI settings pages and record the result.
