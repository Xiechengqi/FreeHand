"""Plan and publish Linux CLI archives without changing binaries already on a release."""
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys


TARGETS = {
    "x64": ("ubuntu-22.04", "/lib64/ld-linux-x86-64.so.2"),
    "arm64": ("ubuntu-22.04-arm", "/lib/ld-linux-aarch64.so.1"),
    "musl-x64": ("ubuntu-22.04", "/lib/ld-musl-x86_64.so.1"),
    "musl-arm64": ("ubuntu-22.04-arm", "/lib/ld-musl-aarch64.so.1"),
}


def release_assets(tag):
    # The REST API includes digests even on runners whose gh release view omits them.
    result = subprocess.run(["gh", "api", f"repos/{{owner}}/{{repo}}/releases/tags/{tag}"],
                            capture_output=True, text=True)
    if result.returncode:
        if "HTTP 404" in result.stderr:
            return None
        raise SystemExit(result.stderr)
    assets = {}
    for asset in json.loads(result.stdout)["assets"]:
        if asset["state"] == "uploaded" and asset["size"] > 0:
            assets[asset["name"]] = asset.get("digest")
    return assets


def archives(version):
    return {target: f"freehand-{version}-linux-{target}.tar.gz" for target in TARGETS}


def checksum_name(version):
    return f"SHA256SUMS-linux-{version}.txt"


def checksum_bytes(digests):
    return "".join(f"{digest}  {name}\n" for name, digest in digests.items()).encode()


def checksum_current(version, assets, digests):
    expected = "sha256:" + hashlib.sha256(checksum_bytes(digests)).hexdigest()
    return assets.get(checksum_name(version)) == expected


def plan(version, assets):
    rows = []
    digests = {}
    for target, name in archives(version).items():
        runner, loader = TARGETS[target]
        digest = assets.get(name)
        if name in assets:
            if not re.fullmatch(r"sha256:[a-f0-9]{64}", digest or ""):
                raise SystemExit(f"Missing GitHub SHA-256 for {name}")
            digests[name] = digest[7:]
        rows.append(dict(target=target, runner=runner, loader=loader, archive=name, digest=digests.get(name, "")))
    complete = len(digests) == len(rows) and checksum_current(version, assets, digests)
    return not complete, {"include": rows}


def publish(version, assets, directory):
    tag = "v" + version
    digests = {}
    missing = []
    existing = assets or {}
    for name in archives(version).values():
        path = directory / name
        if not path.is_file() or path.is_symlink() or not path.stat().st_size:
            raise SystemExit(f"Missing or empty archive: {name}")
        digests[name] = hashlib.sha256(path.read_bytes()).hexdigest()
        if name not in existing:
            missing.append(str(path))
        elif existing[name] != "sha256:" + digests[name]:
            raise SystemExit(f"Refusing to replace published archive: {name}")

    checksums = directory / checksum_name(version)
    checksums.write_bytes(checksum_bytes(digests))
    if assets is None:
        subprocess.run(["gh", "release", "create", tag, *missing, str(checksums), "--verify-tag",
                        "--title", f"Freehand {tag} Linux CLI",
                        "--notes", "Linux CLI for x64 and arm64. Choose linux-musl for Alpine and linux for glibc. "
                        "Extract freehand and _internal together."], check=True)
    else:
        # Update the manifest last. A partial upload is repaired by the next scheduled run.
        if missing:
            subprocess.run(["gh", "release", "upload", tag, *missing], check=True)
        if not checksum_current(version, existing, digests):
            subprocess.run(["gh", "release", "upload", tag, str(checksums), "--clobber"], check=True)


def main():
    command, tag = sys.argv[1:]
    if not re.fullmatch(r"v[0-9]+\.[0-9]+\.[0-9]+", tag):
        raise SystemExit(f"Invalid version tag: {tag}")
    version = tag[1:]
    assets = release_assets(tag)
    if command == "detect":
        release, matrix = plan(version, assets or {})
        with open(os.environ["GITHUB_OUTPUT"], "a") as output:
            print(f"tag={tag}\nversion={version}\nrelease={str(release).lower()}", file=output)
            print(f"matrix={json.dumps(matrix)}", file=output)
        print(f"Latest upstream tag: {tag}, build release: {release}")
    elif command == "publish":
        publish(version, assets, Path("dist"))
    else:
        raise SystemExit("Usage: linux_cli_release.py detect|publish vX.Y.Z")


if __name__ == "__main__":
    main()
