#!/usr/bin/env bash
# Verify a published pysips release from PyPI in a clean environment outside
# the checkout, and record evidence. See docs/releasing.md.
#
# Usage (from a checkout that has fetched the release tag):
#
#   PYTHON=python3.11 ci/verify_published_release.sh 0.3.0rc1 [SHA256SUMS]
#
# SHA256SUMS: optional checksum file attached to the GitHub Release. When
# given, the files on PyPI must match it.
#
# Environment:
#   PYTHON      interpreter for the clean venv (default: python3)
#   MINIMUM=1   also pin the minimum declared dependency versions
#   FIND_LINKS  extra local distribution directory (rehearsal only; never
#               set it when producing release evidence)
#
# Runs, against the installed package:
#   - the full test suite of the tagged commit (ci/run_installed_tests.py:
#     no skips, no import from a checkout), which includes every advertised
#     built-in Prior configuration
#   - the README basic regressor example, verbatim from the tagged commit
#   - a size-calibrated Prior regressor fit
#   - pysips-fit-zk --help
set -euo pipefail

VERSION=${1:?usage: $0 VERSION [SHA256SUMS]}
SUMS=${2:-}
PYTHON=${PYTHON:-python3}
INDEX_URL=https://pypi.org/simple
MIN_PINS=("bingo-nasa==0.6.0rc3" "smcpy==0.1.17")

REPO=$(git rev-parse --show-toplevel)
COMMIT=$(git -C "$REPO" rev-parse --verify "refs/tags/${VERSION}^{commit}")
WORK=$(mktemp -d "${TMPDIR:-/tmp}/pysips-verify-${VERSION}-XXXXXX")
EVIDENCE="$WORK/evidence.md"
unset PYTHONPATH
cd "$WORK"

pip_source=(--no-cache-dir --index-url "$INDEX_URL")
if [ -n "${FIND_LINKS:-}" ]; then
  echo "WARNING: FIND_LINKS=$FIND_LINKS set; this is a rehearsal, not release evidence." >&2
  pip_source+=(--find-links "$FIND_LINKS")
fi

echo "== Tagged source $VERSION -> $COMMIT"
git -C "$REPO" worktree add --quiet --detach "$WORK/src" "$COMMIT"
trap 'git -C "$REPO" worktree remove --force "$WORK/src" >/dev/null 2>&1 || true' EXIT

echo "== Downloading published distributions"
"$PYTHON" -m venv "$WORK/venv"
VPY="$WORK/venv/bin/python"
"$VPY" -m pip install --quiet --upgrade pip
"$VPY" -m pip download --quiet "${pip_source[@]}" --no-deps --only-binary=:all: \
  -d "$WORK/pypi" "pysips==$VERSION"
"$VPY" -m pip download --quiet "${pip_source[@]}" --no-deps --no-binary=:all: \
  -d "$WORK/pypi" "pysips==$VERSION"
(cd "$WORK/pypi" && sha256sum ./* | sed 's| \./| |' > "$WORK/downloaded.sha256")
cat "$WORK/downloaded.sha256"
if [ -n "$SUMS" ]; then
  echo "== Comparing with $SUMS"
  (cd "$WORK/pypi" && sha256sum --check "$(realpath "$SUMS")")
fi

echo "== Installing pysips==$VERSION from the index"
requirements=(pytest pytest-mock "pysips[fitting-plots]==$VERSION")
if [ "${MINIMUM:-0}" = "1" ]; then
  requirements+=("${MIN_PINS[@]}")
fi
"$VPY" -m pip install --quiet "${pip_source[@]}" "${requirements[@]}"
"$VPY" -m pip check
installed=$("$VPY" -c "from importlib.metadata import version; print(version('pysips'))")
[ "$installed" = "$VERSION" ] || { echo "installed $installed != $VERSION" >&2; exit 1; }

echo "== Test suite of the tagged commit against the installed package"
"$VPY" "$WORK/src/ci/run_installed_tests.py" --checkout "$WORK/src" "$WORK/src/tests" -q \
  2>&1 | tee "$WORK/tests.log"

mkdir -p "$WORK/run"
cd "$WORK/run"

echo "== README basic regressor example"
"$VPY" - "$WORK/src/README.md" > "$WORK/readme_example.py" <<'EOF'
import re, sys
text = open(sys.argv[1], encoding="utf-8").read()
print(re.search(r"```python\n(.*?)```", text, re.S).group(1))
EOF
"$VPY" "$WORK/readme_example.py" 2>&1 | tee "$WORK/readme_example.log"

echo "== Size-calibrated Prior regressor example"
"$VPY" - <<'EOF' 2>&1 | tee "$WORK/prior_example.log"
import numpy as np
from pysips import PysipsRegressor

rng = np.random.default_rng(0)
X = rng.uniform(1, 3, size=(60, 3))
y = X[:, 0] * X[:, 1] + np.sqrt(X[:, 2])
regressor = PysipsRegressor(
    operators=["+", "-", "*", "/", "sqrt", "exp", "log", "sin", "cos", "tanh"],
    prior="size_calibrated_katz",
    prior_params={"corpus": "benchmark"},
    num_particles=20,
    num_mcmc_samples=2,
    max_time=60,
    random_state=0,
    show_progress_bar=False,
)
regressor.fit(X, y)
print("Discovered expression:", regressor.get_expression())
EOF

echo "== Installed CLI"
"$WORK/venv/bin/pysips-fit-zk" --help > /dev/null

{
  echo "# pysips $VERSION verification"
  echo
  echo "- Date (UTC): $(date -u +%Y-%m-%dT%H:%M:%SZ)"
  echo "- Tag: $VERSION -> commit $COMMIT"
  echo "- Python: $("$VPY" --version 2>&1)"
  echo "- Dependency pins: $([ "${MINIMUM:-0}" = "1" ] && echo "${MIN_PINS[*]}" || echo "latest published")"
  echo "- Source: $INDEX_URL${FIND_LINKS:+ + FIND_LINKS=$FIND_LINKS (REHEARSAL)}"
  [ -n "$SUMS" ] && echo "- Matches GitHub Release SHA256SUMS: yes"
  echo
  echo "## Published files (sha256)"
  echo '```'; cat "$WORK/downloaded.sha256"; echo '```'
  echo
  echo "## Results"
  echo "- Installed-package test suite: $(grep -E 'passed|failed' "$WORK/tests.log" | tail -1)"
  echo "- README example: $(grep -E '^(Discovered expression|R² score)' "$WORK/readme_example.log" | paste -sd ';' -)"
  echo "- Size-calibrated Katz example: $(grep '^Discovered expression' "$WORK/prior_example.log")"
  echo "- pysips-fit-zk --help: ok"
  echo
  echo "## Environment"
  echo '```'; "$VPY" -m pip freeze; echo '```'
} > "$EVIDENCE"

echo
echo "All checks passed. Evidence: $EVIDENCE"
