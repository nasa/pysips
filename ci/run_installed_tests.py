"""Run the test suite against an installed (non-editable) pysips distribution.

Usage, with the interpreter of an environment where the wheel is installed::

    python ci/run_installed_tests.py --checkout . tests/ [pytest args...]

The tests are copied to a temporary directory and run from there, so neither
the checkout nor its source tree can be imported in place of the installed
package. The run fails if:

- ``pysips`` is imported from inside the checkout or from an editable install;
- any test is skipped or xfailed (for example a missing optional dependency or
  artifact silently excusing a check);
- any test fails.
"""

import argparse
import json
import os
import shutil
import sys
import tempfile
from importlib.metadata import distribution
from pathlib import Path

import pytest


class InstalledPackageGuard:
    """Pytest plugin that rejects skips and source-tree imports."""

    def __init__(self, checkout):
        self.checkout = checkout
        self.skipped = []
        self.errors = []

    def pytest_runtest_logreport(self, report):
        """Record skipped or xfailed tests."""
        if report.skipped:
            self.skipped.append(report.nodeid)

    def pytest_collectreport(self, report):
        """Record skipped modules (e.g. ``pytest.importorskip``)."""
        if report.skipped:
            self.skipped.append(report.nodeid)

    def pytest_sessionfinish(self, session):
        """Verify where pysips was imported from and fail on skips."""
        module = sys.modules.get("pysips")
        if module is None:
            self.errors.append("pysips was never imported by the test suite")
        else:
            self.errors += import_location_errors(module, self.checkout)
        if self.skipped:
            self.errors.append(
                "tests were skipped or xfailed; installed-package checks "
                "must not skip:\n    " + "\n    ".join(self.skipped)
            )
        if self.errors and session.exitstatus == 0:
            session.exitstatus = 1


def import_location_errors(module, checkout):
    """Return problems with where ``module`` was imported from."""
    location = Path(module.__file__).resolve()
    errors = []
    if location.is_relative_to(checkout):
        errors.append(
            f"pysips imported from the checkout: {location} "
            "(check PYTHONPATH, which may contain '' or the checkout)"
        )
    direct_url = distribution("pysips").read_text("direct_url.json")
    if direct_url and json.loads(direct_url).get("dir_info", {}).get("editable"):
        errors.append("pysips is installed in editable mode")
    return errors


def main(argv=None):
    """Copy the tests outside the checkout and run them."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--checkout", type=Path, required=True)
    parser.add_argument("tests_dir", type=Path)
    parser.add_argument("pytest_args", nargs=argparse.REMAINDER)
    args = parser.parse_args(argv)
    checkout = args.checkout.resolve()

    with tempfile.TemporaryDirectory(prefix="pysips-installed-") as workdir:
        workdir = Path(workdir)
        tests = workdir / "tests"
        shutil.copytree(
            args.tests_dir, tests, ignore=shutil.ignore_patterns("__pycache__")
        )
        os.chdir(workdir)
        guard = InstalledPackageGuard(checkout)
        status = pytest.main(
            [str(tests), "-p", "no:cacheprovider", "--rootdir", str(workdir)]
            + args.pytest_args,
            plugins=[guard],
        )
        for error in guard.errors:
            print(f"Installed-package check FAILED: {error}", file=sys.stderr)
        if guard.errors:
            return 1
        module = sys.modules["pysips"]
        print(f"Tested installed pysips {distribution('pysips').version} "
              f"from {Path(module.__file__).parent}")
        return int(status)


if __name__ == "__main__":
    sys.exit(main())
