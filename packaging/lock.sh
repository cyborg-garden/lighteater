#!/bin/sh
# Regenerate packaging/requirements-lock.txt: every package the app, the
# tests and the build need, at one exact version each, for Python 3.12 on
# macOS, Windows and Linux, with the checksum of every file.
#
#   sh packaging/lock.sh
#
# Needs uv (https://docs.astral.sh/uv/). Run it after changing a dependency
# in pyproject.toml or packaging/requirements-build.in, read the diff, and
# commit the result. CI installs from the lock and nothing else.
set -eu
cd "$(dirname "$0")/.."
uv pip compile pyproject.toml packaging/requirements-build.in \
  --extra audio --extra person \
  --python-version 3.12 --universal --generate-hashes \
  --custom-compile-command "sh packaging/lock.sh" \
  -o packaging/requirements-lock.txt
