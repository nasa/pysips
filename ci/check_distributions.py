"""Verify that built distributions ship exactly the tracked package files.

Usage (from the repository root, after ``python -m build``)::

    python ci/check_distributions.py dist/

The source of truth is ``git ls-files pysips``: every tracked file under the
package directory (modules and Prebuilt Prior Artifacts alike) must be present
in both the wheel and the source distribution, and neither may contain
package files that are not tracked. The wheel must not contain any top-level
package other than ``pysips`` (for example ``tests``).
"""

import argparse
import subprocess
import sys
import tarfile
import zipfile
from pathlib import Path

PACKAGE = "pysips"
SDIST_REQUIRED_FILES = {"pyproject.toml", "README.md", "LICENSE", "PKG-INFO"}


def tracked_package_files(repo):
    """Return the git-tracked files under the package directory."""
    output = subprocess.run(
        ["git", "ls-files", "--", PACKAGE],
        cwd=repo,
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    files = set(output.split())
    if not files:
        raise SystemExit(f"No tracked files found under {PACKAGE}/ in {repo}")
    return files


def find_single(dist_dir, pattern):
    """Return the only file in ``dist_dir`` matching ``pattern``."""
    matches = sorted(dist_dir.glob(pattern))
    if len(matches) != 1:
        raise SystemExit(
            f"Expected exactly one {pattern} in {dist_dir}, found "
            f"{[m.name for m in matches]}"
        )
    return matches[0]


def wheel_errors(wheel, tracked):
    """Return content problems with the wheel."""
    with zipfile.ZipFile(wheel) as archive:
        names = {n for n in archive.namelist() if not n.endswith("/")}
    top_levels = {n.split("/", 1)[0] for n in names}
    errors = [
        f"unexpected top-level entry in wheel: {top}"
        for top in sorted(top_levels)
        if top != PACKAGE and not top.endswith(".dist-info")
    ]
    shipped = {n for n in names if n.startswith(f"{PACKAGE}/")}
    errors += [f"missing from wheel: {f}" for f in sorted(tracked - shipped)]
    errors += [f"untracked file in wheel: {f}" for f in sorted(shipped - tracked)]
    return errors


def sdist_errors(sdist, tracked):
    """Return content problems with the source distribution."""
    with tarfile.open(sdist) as archive:
        members = [m.name for m in archive.getmembers() if m.isfile()]
    roots = {m.split("/", 1)[0] for m in members}
    if len(roots) != 1:
        return [f"sdist must have a single root directory, found {sorted(roots)}"]
    names = {m.split("/", 1)[1] for m in members if "/" in m}
    shipped = {
        n
        for n in names
        if n.startswith(f"{PACKAGE}/") and ".egg-info/" not in n
    }
    errors = [
        f"missing from sdist: {f}" for f in sorted(SDIST_REQUIRED_FILES - names)
    ]
    errors += [f"missing from sdist: {f}" for f in sorted(tracked - shipped)]
    errors += [f"untracked file in sdist: {f}" for f in sorted(shipped - tracked)]
    return errors


def distribution_version(path, suffix):
    """Return the version encoded in a distribution file name."""
    stem = path.name[: -len(suffix)]
    return stem.split("-")[1]


def main(argv=None):
    """Check the wheel and sdist in the given directory."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("dist_dir", type=Path)
    parser.add_argument("--repo", type=Path, default=Path.cwd())
    args = parser.parse_args(argv)

    tracked = tracked_package_files(args.repo)
    wheel = find_single(args.dist_dir, f"{PACKAGE}-*.whl")
    sdist = find_single(args.dist_dir, f"{PACKAGE}-*.tar.gz")

    errors = []
    wheel_version = distribution_version(wheel, ".whl")
    sdist_version = distribution_version(sdist, ".tar.gz")
    if wheel_version != sdist_version:
        errors.append(
            f"wheel version {wheel_version} != sdist version {sdist_version}"
        )
    errors += wheel_errors(wheel, tracked)
    errors += sdist_errors(sdist, tracked)

    if errors:
        print("Distribution content check FAILED:", file=sys.stderr)
        for error in errors:
            print(f"  - {error}", file=sys.stderr)
        return 1
    data_files = sorted(f for f in tracked if not f.endswith(".py"))
    print(f"Checked {wheel.name} and {sdist.name} (version {wheel_version}).")
    print(f"Both ship all {len(tracked)} tracked package files, including:")
    for name in data_files:
        print(f"  {name}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
