"""The fork workflow syncs upstream and publishes only Linux CLI builds for new tags."""
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[1]
WORKFLOW = ROOT / ".github" / "workflows" / "sync-upstream-cli.yml"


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
    assert "gh release view" in detect
    assert "freehand-${version}-linux-x64.tar.gz" in detect
    assert "freehand-${version}-linux-arm64.tar.gz" in detect
    assert "release=true" in detect and "release=false" in detect


def test_fork_workflow_builds_only_linux_cli_for_x64_and_arm64_on_ubuntu_22_04():
    source = WORKFLOW.read_text()
    build = job(source, "build")
    assert "if: needs.detect.outputs.release == 'true'" in build
    assert "arch: x64\n            runner: ubuntu-22.04\n" in build
    assert "arch: arm64\n            runner: ubuntu-22.04-arm\n" in build
    assert "ref: ${{ needs.detect.outputs.tag }}" in build
    assert "persist-credentials: false" in build
    for unwanted in ("node-version", "electron-builder", "npm ", "macos-", "windows-", "bundle-cli.sh"):
        assert unwanted not in source
    assert "source_version=$(sed -n" in build
    assert 'test "$source_version" = "$VERSION"' in build
    assert "uv python install 3.12" in build
    assert "uv run --managed-python --python 3.12 --with pyinstaller==6.22.3" in build
    assert "--onedir --name freehand" in build
    assert "desktop/bundle_entry.py" in build
    assert 'FREEHAND_HOME="$(mktemp -d)" dist-cli/freehand/freehand --version' in build
    assert (
        'tar -czf "freehand-${VERSION}-linux-${ARCH}.tar.gz" -C dist-cli/freehand freehand _internal' in build
    )


def test_fork_workflow_publishes_the_same_version_tag_with_both_architectures():
    source = WORKFLOW.read_text()
    publish = job(source, "publish")
    assert "needs: [sync, detect, build]" in publish
    assert "if: needs.detect.outputs.release == 'true'" in publish
    assert "    permissions:\n      contents: write\n" in publish
    assert "needs.detect.outputs.tag" in publish and "needs.detect.outputs.version" in publish
    assert "merge-multiple: true" in publish
    assert 'gh release upload "$TAG"' in publish and "--clobber" in publish
    assert 'gh release create "$TAG"' in publish and "--verify-tag" in publish
    assert "SHA256SUMS-linux-${VERSION}.txt" in publish
    assert "freehand-${VERSION}-linux-x64.tar.gz" in publish
    assert "freehand-${VERSION}-linux-arm64.tar.gz" in publish
