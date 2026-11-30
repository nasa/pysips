"""Rehearse release gate acceptance and rejection paths without uploading."""

import io
import subprocess
import sys
import tarfile
import zipfile
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

# pylint: disable=wrong-import-position
from release_gate import (
    GateError,
    check_dist_versions,
    check_tag,
    classify_tag,
    main,
)


def _git(repo, *args):
    return subprocess.run(
        ["git", *args], cwd=repo, check=True, capture_output=True, text=True
    ).stdout.strip()


def _commit(repo, message):
    _git(repo, "commit", "-q", "--allow-empty", "-m", message)
    return _git(repo, "rev-parse", "HEAD")


@pytest.fixture(name="repo")
def fixture_repo(tmp_path):
    """Repo with origin/main <- origin/develop <- feature commits.

    Returns the repo path and a dict of commit shas.
    """
    repo = tmp_path / "repo"
    repo.mkdir()
    _git(repo, "init", "-q", "-b", "work")
    _git(repo, "config", "user.email", "ci@example.com")
    _git(repo, "config", "user.name", "CI")
    commits = {"main": _commit(repo, "main")}
    commits["develop"] = _commit(repo, "develop")
    commits["feature"] = _commit(repo, "feature")
    _git(repo, "update-ref", "refs/remotes/origin/main", commits["main"])
    _git(repo, "update-ref", "refs/remotes/origin/develop", commits["develop"])
    return repo, commits


@pytest.mark.parametrize(
    "tag, prerelease",
    [("1.2.3", False), ("0.3.0", False), ("10.0.0", False),
     ("1.2.3rc1", True), ("0.3.0rc0", True), ("0.3.0rc12", True)],
)
def test_eligible_tag_formats(tag, prerelease):
    assert classify_tag(tag) is prerelease


@pytest.mark.parametrize(
    "tag",
    ["v1.2.3", "1.2", "1.2.3.4", "1.2.3-rc1", "1.2.3.rc1", "1.2.3a1",
     "1.2.3b1", "1.2.3rc", "1.2.3.dev1", "1.2.3.post1", "01.2.3", "1.02.3",
     "1.2.03", "1.2.3rc01", "1.2.3RC1", "1.2.3+local", " 1.2.3", "latest"],
)
def test_malformed_tags_are_rejected(tag):
    with pytest.raises(GateError, match="not an eligible release tag"):
        classify_tag(tag)


def test_final_tag_on_main_is_accepted(repo):
    path, commits = repo
    _git(path, "tag", "1.0.0", commits["main"])
    assert check_tag("1.0.0", commits["main"], path) is False


def test_annotated_tag_resolves_to_commit(repo):
    path, commits = repo
    _git(path, "tag", "-a", "-m", "release", "1.0.0", commits["main"])
    assert check_tag("1.0.0", commits["main"], path) is False


@pytest.mark.parametrize("branch", ["main", "develop"])
def test_candidate_tag_on_develop_or_main_is_accepted(repo, branch):
    path, commits = repo
    _git(path, "tag", "1.0.0rc1", commits[branch])
    assert check_tag("1.0.0rc1", commits[branch], path) is True


def test_final_tag_only_on_develop_is_rejected(repo):
    path, commits = repo
    _git(path, "tag", "1.0.0", commits["develop"])
    with pytest.raises(GateError, match="not reachable from origin/main"):
        check_tag("1.0.0", commits["develop"], path)


@pytest.mark.parametrize("tag", ["1.0.0", "1.0.0rc1"])
def test_feature_branch_tag_is_rejected(repo, tag):
    path, commits = repo
    _git(path, "tag", tag, commits["feature"])
    with pytest.raises(GateError, match="not reachable"):
        check_tag(tag, commits["feature"], path)


def test_tag_not_pointing_at_release_commit_is_rejected(repo):
    path, commits = repo
    _git(path, "tag", "1.0.0", commits["main"])
    with pytest.raises(GateError, match="not the commit under release"):
        check_tag("1.0.0", commits["develop"], path)


def test_missing_tag_is_rejected(repo):
    path, commits = repo
    with pytest.raises(GateError, match="does not exist"):
        check_tag("1.0.0", commits["main"], path)


def test_malformed_tag_is_rejected_before_lineage(repo):
    path, commits = repo
    _git(path, "tag", "v1.0.0", commits["main"])
    with pytest.raises(GateError, match="not an eligible release tag"):
        check_tag("v1.0.0", commits["main"], path)


def test_tag_command_writes_prerelease_output(repo, tmp_path, monkeypatch):
    path, commits = repo
    _git(path, "tag", "1.0.0rc2", commits["develop"])
    output = tmp_path / "github_output"
    monkeypatch.setenv("GITHUB_OUTPUT", str(output))
    args = ["tag", "--tag", "1.0.0rc2", "--commit", commits["develop"],
            "--repo", str(path)]
    assert main(args) == 0
    assert output.read_text() == "prerelease=true\n"


def test_tag_command_fails_without_output(repo, tmp_path, monkeypatch):
    path, commits = repo
    _git(path, "tag", "1.0.0", commits["feature"])
    output = tmp_path / "github_output"
    monkeypatch.setenv("GITHUB_OUTPUT", str(output))
    args = ["tag", "--tag", "1.0.0", "--commit", commits["feature"],
            "--repo", str(path)]
    assert main(args) == 1
    assert not output.exists()


def _write_dists(dist_dir, wheel_version, sdist_version):
    dist_dir.mkdir()
    with zipfile.ZipFile(dist_dir / f"pysips-{wheel_version}-py3-none-any.whl",
                         "w") as archive:
        archive.writestr(
            f"pysips-{wheel_version}.dist-info/METADATA",
            f"Metadata-Version: 2.4\nName: pysips\nVersion: {wheel_version}\n",
        )
    content = f"Metadata-Version: 2.4\nName: pysips\nVersion: {sdist_version}\n"
    with tarfile.open(dist_dir / f"pysips-{sdist_version}.tar.gz", "w:gz") as tar:
        info = tarfile.TarInfo(f"pysips-{sdist_version}/PKG-INFO")
        info.size = len(content)
        tar.addfile(info, io.BytesIO(content.encode()))


@pytest.mark.parametrize("version", ["1.0.0", "1.0.0rc1"])
def test_matching_dist_versions_are_accepted(tmp_path, version):
    _write_dists(tmp_path / "dist", version, version)
    versions = check_dist_versions(version, tmp_path / "dist")
    assert set(versions.values()) == {version}


@pytest.mark.parametrize(
    "tag, wheel_version, sdist_version",
    [("1.0.0", "1.0.1.dev3", "1.0.1.dev3"),
     ("1.0.0rc1", "1.0.0", "1.0.0"),
     ("1.0.0", "1.0.0", "1.0.1"),
     ("1.0.0", "1.0.1", "1.0.0")],
)
def test_mismatched_dist_versions_are_rejected(
    tmp_path, tag, wheel_version, sdist_version
):
    _write_dists(tmp_path / "dist", wheel_version, sdist_version)
    with pytest.raises(GateError, match="do not match tag"):
        check_dist_versions(tag, tmp_path / "dist")


def test_missing_distribution_is_rejected(tmp_path):
    _write_dists(tmp_path / "dist", "1.0.0", "1.0.0")
    next((tmp_path / "dist").glob("*.whl")).unlink()
    with pytest.raises(GateError, match="expected one wheel and one sdist"):
        check_dist_versions("1.0.0", tmp_path / "dist")
