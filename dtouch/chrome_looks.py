"""Export the chrome unit's tables the browser port needs as JSON.

`dtouch/shaders/chrome/chrome.json` is vendored verbatim next to the chrome
shaders; dtouch.chrome (SIM size, CHROME, METALS, LOOKS, FOLDS) is its single
source of truth.

    python -m dtouch.chrome_looks      # rewrite chrome.json

tests/test_chrome.py fails when the file on disk no longer matches
`dumps()`, so a change to those tables must come with a regenerate.
"""
from __future__ import annotations

import json
import os

from . import chrome as C

CHROME_JSON_PATH = os.path.join(os.path.dirname(__file__), "shaders", "chrome",
                                "chrome.json")


def payload():
    return {"chrome": {
        "sim": [C.SIM_W, C.SIM_H],
        "folds": list(C.FOLDS),
        "foldLabels": list(C.FOLD_LABELS),
        "constants": C.CHROME,
        "metals": {k: {kk: list(vv) if isinstance(vv, tuple) else vv
                       for kk, vv in v.items()} for k, v in C.METALS.items()},
        "looks": C.LOOKS,
        "safeLook": C.SAFE_LOOK,
    }}


def dumps():
    return json.dumps(payload(), indent=1) + "\n"


def write(path=CHROME_JSON_PATH):
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(dumps())
    return path


if __name__ == "__main__":
    print("wrote", write())
