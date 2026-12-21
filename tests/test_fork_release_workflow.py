"""The fork publishes Linux CLI builds for new tags and fills gaps in existing releases."""
import hashlib
import json
from pathlib import Path
import re
import runpy
import subprocess
import sys
import tarfile
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

ROOT = Path(__file__).resolve().parents[1]
WORKFLOW = ROOT / ".github" / "workflows" / "sync-upstream-cli.yml"
SCRIPTS = ROOT / ".github" / "scripts"
cli = SimpleNamespace(**runpy.run_path(str(SCRIPTS / "linux_cli_release.py")))
VERSION = "1.2.3"
ARCHIVES = [f"freehand-{VERSION}-linux-{target}.tar.gz" for target in ("x64", "arm64", "musl-x64", "musl-arm64")]
MANIFEST = f"SHA256SUMS-linux-{VERSION}.txt"


def job(source, name):
    match = re.search(rf"(?ms)^  {re.escape(name)}:\n(.*?)(?=^  [\w-]+:\n|\Z)", source)
    assert match, f"Missing workflow job: {name}"
    return match.group(1)


def test_fork_workflow_syncs_upstream_main_and_tags_before_detecting_versions():
    source = WORKFLOW.read_text()
    assert 'cron: "17 */6 * * *"' in source and "  workflow_dispatch:" in source
    assert "concurrency:\n  group: sync-upstream-cli-release\n  cancel-in-progress: false" in source
    sync = job(source, "sync")
    assert "Require SYNC_TOKEN" in sync and "token: ${{ secrets.SYNC_TOKEN }}" in sync
    assert "    permissions:\n      contents: write\n" not in sync
    assert "https://github.com/microsoft/FreeHand.git" in sync
    assert "git merge --no-edit" in sync and "git push origin HEAD:main" in sync
    assert "refs/tags/v*:refs/tags/v*" in sync
    detect = job(source, "detect")
    assert "git ls-remote --tags --refs https://github.com/microsoft/FreeHand.git" in detect
    assert "sort -V | tail -n1" in detect
    assert 'python3 .github/scripts/linux_cli_release.py detect "$tag"' in detect
    assert "matrix: ${{ steps.version.outputs.matrix }}" in detect


def test_fork_builds_tagged_sources_with_fork_scripts_and_tests_each_archive_before_upload():
    source = WORKFLOW.read_text()
    build = job(source, "build")
    assert "if: needs.detect.outputs.release == 'true'" in build
    assert "matrix: ${{ fromJSON(needs.detect.outputs.matrix) }}" in build
    assert "runs-on: ${{ matrix.runner }}" in build
    assert "sparse-checkout: .github/scripts" in build
    assert "ref: ${{ needs.detect.outputs.tag }}\n          path: source" in build
    assert build.count("persist-credentials: false") == 2
    assert 'test "$source_version" = "$VERSION"' in build and "source/src/freehand/__init__.py" in build
    for unwanted in ("node-version", "electron-builder", "npm ", "macos-", "windows-", "bundle-cli.sh"):
        assert unwanted not in source
    assert "matrix.digest != ''" in build and 'gh release download "v$VERSION"' in build
    assert 'echo "$DIGEST  dist/$ARCHIVE" | sha256sum -c -' in build
    assert "matrix.digest == '' && !startsWith(matrix.target, 'musl-')" in build
    assert "matrix.digest == '' && startsWith(matrix.target, 'musl-')" in build
    assert re.search(r"ALPINE_IMAGE: alpine:3\.23\.4@sha256:[0-9a-f]{64}", build)
    assert "apk add --no-cache binutils python3 uv" in build
    assert 'readelf -lW' in build and 'interpreter: $LOADER]' in build
    assert 'docker run --rm -i --network none' in build
    assert build.count("smoke_linux_cli.sh") == 2
    assert build.rindex("smoke_linux_cli.sh") < build.index("actions/upload-artifact@")
    assert "path: dist/${{ matrix.archive }}" in build
    package = (SCRIPTS / "build_linux_cli.sh").read_text()
    assert "--managed-python --python 3.12" in package
    assert "--no-managed-python --python /usr/bin/python3" in package
    assert "--locked --no-dev" in package and "--with pyinstaller==6.22.3" in package
    assert "--onedir --name freehand" in package and "desktop/bundle_entry.py" in package
    assert 'tar -czf "$archive" -C dist-cli/freehand freehand _internal' in package
    smoke = (SCRIPTS / "smoke_linux_cli.sh").read_text()
    for command in ("./freehand --version", "./freehand --help", "./freehand web --no-open", "http://127.0.0.1:"):
        assert command in smoke


def test_fork_workflow_publishes_only_after_all_targets_succeed():
    source = WORKFLOW.read_text()
    publish = job(source, "publish")
    assert "needs: [sync, detect, build]" in publish
    assert "if: needs.detect.outputs.release == 'true'" in publish
    assert source.count("contents: write") == 1 and "contents: write" in publish
    assert "continue-on-error" not in source and "always()" not in publish
    assert "persist-credentials: false" in publish
    assert "needs.detect.outputs.tag" in publish and "merge-multiple: true" in publish
    assert 'python3 .github/scripts/linux_cli_release.py publish "$TAG"' in publish


@pytest.mark.parametrize("version,code", [(VERSION, 1), ("0.0.0", 0)])
def test_smoke_rejects_a_failed_or_incorrect_version_before_starting_web(tmp_path, monkeypatch, version, code):
    executable = tmp_path / "freehand"
    executable.write_text(f'#!/bin/sh\necho "$1" >> "$TRACE"\necho "freehand {version}"\nexit {code}\n')
    executable.chmod(0o755)
    archive = tmp_path / ARCHIVES[0]
    with tarfile.open(archive, "w:gz") as package:
        package.add(executable, arcname="freehand")
    trace = tmp_path / "trace"
    monkeypatch.setenv("TRACE", str(trace))
    result = subprocess.run(["sh", SCRIPTS / "smoke_linux_cli.sh", archive, VERSION], timeout=5)
    assert result.returncode != 0
    assert trace.read_text().splitlines() == ["--version"]


def digest(data):
    return "sha256:" + hashlib.sha256(data).hexdigest()


@pytest.fixture
def archives(tmp_path):
    assets = {}
    for name in ARCHIVES:
        data = name.encode()
        (tmp_path / name).write_bytes(data)
        assets[name] = digest(data)
    return assets


def test_new_release_matrix_selects_native_runner_and_loader_for_each_archive():
    release, matrix = cli.plan(VERSION, {})
    assert release
    rows = matrix["include"]
    assert [row["archive"] for row in rows] == ARCHIVES
    assert not any(row["digest"] for row in rows)
    assert [(row["target"], row["runner"], row["loader"]) for row in rows] == [
        ("x64", "ubuntu-22.04", "/lib64/ld-linux-x86-64.so.2"),
        ("arm64", "ubuntu-22.04-arm", "/lib/ld-linux-aarch64.so.1"),
        ("musl-x64", "ubuntu-22.04", "/lib/ld-musl-x86_64.so.1"),
        ("musl-arm64", "ubuntu-22.04-arm", "/lib/ld-musl-aarch64.so.1"),
    ]


def test_create_verifies_tag_and_only_a_complete_release_with_matching_checksums_is_skipped(
        archives, tmp_path, monkeypatch):
    gh = Mock()
    monkeypatch.setattr(subprocess, "run", gh)
    cli.publish(VERSION, None, tmp_path)
    command = gh.call_args.args[0]
    assert command[:4] == ["gh", "release", "create", "v1.2.3"]
    assert "--verify-tag" in command and gh.call_args.kwargs["check"]
    assert [Path(arg).name for arg in command[4:9]] == [*ARCHIVES, MANIFEST]
    sums = (tmp_path / MANIFEST).read_bytes()
    assert sums.decode().splitlines() == [f"{archives[name][7:]}  {name}" for name in ARCHIVES]
    assert cli.plan(VERSION, archives)[0]
    assert cli.plan(VERSION, {**archives, MANIFEST: digest(b"stale")})[0]
    complete = {**archives, MANIFEST: digest(sums), "unrelated.deb": None}
    assert not cli.plan(VERSION, complete)[0]
    gh.reset_mock()
    cli.publish(VERSION, complete, tmp_path)
    gh.assert_not_called()
    for name in ARCHIVES:
        assert cli.plan(VERSION, {k: v for k, v in complete.items() if k != name})[0]


@pytest.mark.parametrize("count", [2, 3, 4])
def test_backfill_preserves_archives_retries_partial_uploads_and_replaces_only_checksums(
        count, archives, tmp_path, monkeypatch):
    assets = {name: archives[name] for name in ARCHIVES[:count]}
    assets[MANIFEST] = digest(b"old")
    release, matrix = cli.plan(VERSION, assets)
    assert release
    assert [row["digest"] for row in matrix["include"]] == [assets.get(name, "")[7:] for name in ARCHIVES]
    gh = Mock()
    monkeypatch.setattr(subprocess, "run", gh)
    cli.publish(VERSION, assets, tmp_path)
    upload = ["gh", "release", "upload", "v1.2.3"]
    commands = [call.args[0] for call in gh.call_args_list]
    assert commands[-1] == [*upload, str(tmp_path / MANIFEST), "--clobber"]
    expected = [str(tmp_path / name) for name in ARCHIVES[count:]]
    assert commands[:-1] == ([[*upload, *expected]] if expected else [])


@pytest.mark.parametrize("problem", ["missing", "empty", "changed"])
def test_incomplete_or_conflicting_artifacts_abort_before_writing(problem, archives, tmp_path, monkeypatch):
    gh = Mock()
    monkeypatch.setattr(subprocess, "run", gh)
    archive = tmp_path / ARCHIVES[-1]
    if problem == "missing":
        archive.unlink()
    else:
        archive.write_bytes(b"" if problem == "empty" else b"changed")
    with pytest.raises(SystemExit):
        cli.publish(VERSION, archives, tmp_path)
    gh.assert_not_called()


def test_failed_archive_upload_leaves_existing_manifest_in_place(archives, tmp_path, monkeypatch):
    gh = Mock(side_effect=subprocess.CalledProcessError(1, "gh"))
    monkeypatch.setattr(subprocess, "run", gh)
    del archives[ARCHIVES[-1]]
    archives[MANIFEST] = digest(b"old")
    with pytest.raises(subprocess.CalledProcessError):
        cli.publish(VERSION, archives, tmp_path)
    gh.assert_called_once_with(["gh", "release", "upload", "v1.2.3", str(tmp_path / ARCHIVES[-1])], check=True)


def test_only_finished_downloads_with_valid_github_digests_can_be_reused(monkeypatch):
    data = {"assets": [
        {"name": ARCHIVES[0], "state": "uploaded", "size": 5, "digest": digest(b"valid")},
        {"name": ARCHIVES[1], "state": "starter", "size": 0},
        {"name": ARCHIVES[2], "state": "uploaded", "size": 1, "digest": None},
    ]}
    gh = Mock(return_value=subprocess.CompletedProcess([], 0, json.dumps(data), ""))
    monkeypatch.setattr(subprocess, "run", gh)
    assets = cli.release_assets("v1.2.3")
    assert assets == {ARCHIVES[0]: digest(b"valid"), ARCHIVES[2]: None}
    with pytest.raises(SystemExit, match="SHA-256"):
        cli.plan(VERSION, assets)


def test_detection_distinguishes_missing_release_from_github_errors(tmp_path, monkeypatch):
    gh = Mock(return_value=subprocess.CompletedProcess([], 1, "", "gh: Not Found (HTTP 404)"))
    monkeypatch.setattr(subprocess, "run", gh)
    monkeypatch.setattr(sys, "argv", ["linux_cli_release.py", "detect", "v1.2.3"])
    output = tmp_path / "output"
    monkeypatch.setenv("GITHUB_OUTPUT", str(output))
    cli.main()
    values = dict(line.split("=", 1) for line in output.read_text().splitlines())
    assert values["tag"] == "v1.2.3" and values["version"] == VERSION and values["release"] == "true"
    assert json.loads(values["matrix"]) == cli.plan(VERSION, {})[1]
    gh.return_value = subprocess.CompletedProcess([], 1, "", "HTTP 503")
    with pytest.raises(SystemExit, match="503"):
        cli.main()
