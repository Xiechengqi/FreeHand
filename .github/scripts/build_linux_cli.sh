#!/bin/sh
# Both runners package the selected upstream tag with its own locked dependencies.
set -eu
archive=$1
if [ -f /etc/alpine-release ]; then
    set -- --no-managed-python --python /usr/bin/python3
else
    uv python install 3.12
    set -- --managed-python --python 3.12
fi

uv run --locked --no-dev "$@" --with pyinstaller==6.22.3 \
    pyinstaller --noconfirm --clean --onedir --name freehand \
    --distpath dist-cli --workpath build-cli --specpath build-cli \
    --collect-all freehand --collect-all anthropic --collect-all prompt_toolkit \
    --collect-all rich --hidden-import freehand.terminal_child \
    --hidden-import freehand.__main__ desktop/bundle_entry.py
tar -czf "$archive" -C dist-cli/freehand freehand _internal
