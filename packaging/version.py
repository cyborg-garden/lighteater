#!/usr/bin/env python3
"""The app's version, read from pyproject.toml: the one place it is written.

    python packaging/version.py        prints it, for build scripts

The spec file, the build scripts and the installer all ask here, so a
release is one edit to pyproject.toml.
"""
from __future__ import annotations

import os
import re
import sys


def read(root=None):
    """The ``version`` under ``[project]`` in `root`/pyproject.toml."""
    if root is None:
        root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    with open(os.path.join(root, "pyproject.toml"), encoding="utf-8") as f:
        text = f.read()
    project = text.split("[project]", 1)[1].split("\n[", 1)[0]
    m = re.search(r'(?m)^version\s*=\s*"([^"]+)"', project)
    if not m:
        raise SystemExit("no version under [project] in pyproject.toml")
    return m.group(1)


def as_four(version):
    """The version as four numbers, for the Windows file properties:
    ``0.1.0`` is ``(0, 1, 0, 0)``. Anything after the numbers is dropped."""
    nums = [int(n) for n in re.findall(r"\d+", version.split("+")[0])[:4]]
    return tuple(nums + [0] * (4 - len(nums)))


if __name__ == "__main__":
    sys.stdout.write(read() + "\n")
