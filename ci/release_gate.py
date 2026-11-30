"""Release eligibility gates for tag-triggered publication.

Two subcommands, both run by ``.github/workflows/pypi.yml`` before upload::

    python ci/release_gate.py tag --tag 1.2.0rc1 --commit <sha>
    python ci/release_gate.py dist-version --tag 1.2.0rc1 dist/

``tag`` accepts only ``X.Y.Z`` final tags and ``X.Y.ZrcN`` release-candidate
tags (numeric components without leading zeros). It checks that the tag
resolves to the commit under release, and that the commit is reachable from
``origin/main`` (finals) or from ``origin/develop`` or ``origin/main``
(candidates). When ``GITHUB_OUTPUT`` is set, it writes ``prerelease=true`` or
``prerelease=false`` there.

``dist-version`` checks that the metadata version of every wheel and sdist in
the directory equals the tag exactly.
"""

import argparse
import os
import re
import subprocess
import sys
import tarfile
import zipfile
from email.parser import Parser
from pathlib import Path

NUMBER = r"(?:0|[1-9][0-9]*)"
TAG_PATTERN = re.compile(rf"^{NUMBER}\.{NUMBER}\.{NUMBER}(?P<rc>rc{NUMBER})?$")
FINAL_BRANCHES = ("main",)
CANDIDATE_BRANCHES = ("develop", "main")


class GateError(Exception):
    """A release gate rejected the release."""


def classify_tag(tag):
    """Return True for a release candidate tag, False for a final tag."""
    match = TAG_PATTERN.match(tag)
    if match is None:
        raise GateError(
            f"tag {tag!r} is not an eligible release tag; expected X.Y.Z or "
            "X.Y.ZrcN with numeric components and no leading zeros"
        )
    return match.group("rc") is not None


def git(repo, *args):
    """Run git and return its completed process."""
    return subprocess.run(
        ["git", *args], cwd=repo, capture_output=True, text=True, check=False
    )


def resolve_commit(repo, ref):
    """Return the commit sha that ``ref`` points to, or None."""
    result = git(repo, "rev-parse", "--verify", "--quiet", f"{ref}^{{commit}}")
    return result.stdout.strip() if result.returncode == 0 else None


def check_tag(tag, commit, repo, remote="origin"):
    """Validate tag format, target, and lineage; return whether it is an RC."""
    prerelease = classify_tag(tag)
    tagged = resolve_commit(repo, f"refs/tags/{tag}")
    if tagged is None:
        raise GateError(f"tag {tag!r} does not exist in {repo}")
    expected = resolve_commit(repo, commit)
    if tagged != expected:
        raise GateError(
            f"tag {tag!r} points to {tagged}, not the commit under release "
            f"{commit}"
        )

    branches = CANDIDATE_BRANCHES if prerelease else FINAL_BRANCHES
    for branch in branches:
        ref = f"refs/remotes/{remote}/{branch}"
        if resolve_commit(repo, ref) is None:
            continue
        if git(repo, "merge-base", "--is-ancestor", tagged, ref).returncode == 0:
            return prerelease
    kind = "release candidate" if prerelease else "final release"
    allowed = " or ".join(f"{remote}/{b}" for b in branches)
    raise GateError(
        f"{kind} tag {tag!r} ({tagged}) is not reachable from {allowed}"
    )


def wheel_version(path):
    """Return the Version field from a wheel's METADATA."""
    with zipfile.ZipFile(path) as archive:
        names = [n for n in archive.namelist() if n.endswith(".dist-info/METADATA")]
        if len(names) != 1:
            raise GateError(f"{path.name}: expected one METADATA file, found {names}")
        return Parser().parsestr(archive.read(names[0]).decode())["Version"]


def sdist_version(path):
    """Return the Version field from an sdist's top-level PKG-INFO."""
    with tarfile.open(path) as archive:
        names = [n for n in archive.getnames() if n.count("/") == 1
                 and n.endswith("/PKG-INFO")]
        if len(names) != 1:
            raise GateError(f"{path.name}: expected one PKG-INFO file, found {names}")
        content = archive.extractfile(names[0]).read().decode()
        return Parser().parsestr(content)["Version"]


def check_dist_versions(tag, dist_dir):
    """Require every distribution's metadata version to equal the tag."""
    classify_tag(tag)
    wheels = sorted(dist_dir.glob("*.whl"))
    sdists = sorted(dist_dir.glob("*.tar.gz"))
    if len(wheels) != 1 or len(sdists) != 1:
        raise GateError(
            f"expected one wheel and one sdist in {dist_dir}, found "
            f"{[p.name for p in wheels + sdists]}"
        )
    versions = {wheels[0]: wheel_version(wheels[0]), sdists[0]: sdist_version(sdists[0])}
    mismatched = [f"{p.name}: {v}" for p, v in versions.items() if v != tag]
    if mismatched:
        raise GateError(
            f"distribution versions do not match tag {tag!r}: "
            + "; ".join(mismatched)
        )
    return versions


def main(argv=None):
    """Run a release gate subcommand."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    tag_parser = sub.add_parser("tag", help="check tag format and lineage")
    tag_parser.add_argument("--tag", required=True)
    tag_parser.add_argument("--commit", required=True)
    tag_parser.add_argument("--repo", type=Path, default=Path.cwd())
    dist_parser = sub.add_parser("dist-version", help="check dist versions")
    dist_parser.add_argument("--tag", required=True)
    dist_parser.add_argument("dist_dir", type=Path)
    args = parser.parse_args(argv)

    try:
        if args.command == "tag":
            prerelease = check_tag(args.tag, args.commit, args.repo)
            kind = "release candidate" if prerelease else "final release"
            print(f"Tag {args.tag} is an eligible {kind} for {args.commit}.")
            output = os.environ.get("GITHUB_OUTPUT")
            if output:
                with open(output, "a", encoding="utf-8") as handle:
                    handle.write(f"prerelease={str(prerelease).lower()}\n")
        else:
            for path, version in check_dist_versions(args.tag, args.dist_dir).items():
                print(f"{path.name}: version {version} matches tag")
    except GateError as error:
        print(f"Release gate FAILED: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
