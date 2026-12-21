#!/bin/sh
# Run against the extracted archive, including on stock Alpine without Python or gcompat.
set -eu
archive=$1
version=$2
work=$(mktemp -d)
pid=
trap '
    if [ -n "$pid" ]; then
        kill "$pid" 2>/dev/null || true
        wait "$pid" 2>/dev/null || true
    fi
    rm -r "$work"
' EXIT
export HOME="$work" FREEHAND_HOME="$work/profile"
tar -xzf "$archive" -C "$work"
cd "$work"
actual=$(./freehand --version)
if [ "$actual" != "freehand $version" ]; then
    echo "Expected freehand $version, got $actual" >&2
    exit 1
fi
./freehand --help >/dev/null

# The startup URL contains a private session token. Check the public landing page on loopback.
./freehand web --no-open --port 18123 >/dev/null &
pid=$!
for _ in $(seq 1 15); do
    kill -0 "$pid"
    if timeout 3 wget -q -T 2 -O index.html http://127.0.0.1:18123/ 2>/dev/null && grep -q Freehand index.html; then
        echo "Freehand $version CLI and web checks passed"
        exit 0
    fi
    sleep 1
done
echo "Freehand web did not serve its landing page" >&2
exit 1
