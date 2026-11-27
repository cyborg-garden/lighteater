"""Export the frame history's table the browser port needs as JSON.

`dtouch/shaders/history/history.json` is vendored verbatim by
cyborg-garden-site next to the history shaders; dtouch.history.HISTORY is its
single source of truth.

    python -m dtouch.history_looks      # rewrite history.json

tests/test_history.py fails when the file on disk no longer matches
`dumps()`, so a change to HISTORY must come with a regenerate.
"""
from __future__ import annotations

import json
import os

from .history import HISTORY, layout

HISTORY_JSON_PATH = os.path.join(os.path.dirname(__file__), "shaders", "history",
                                 "history.json")


def payload():
    """The JSON-able dict: HISTORY, with each tier's row carrying the numbers
    `layout()` derives (slices, atlas size, bytes) so the page need not
    recompute them."""
    out = {k: v for k, v in HISTORY.items() if k != "tiers"}
    out["tiers"] = {tier: layout(tier) for tier in HISTORY["tiers"]}
    return {"history": json.loads(json.dumps(out))}


def dumps():
    return json.dumps(payload(), indent=1) + "\n"


def write(path=HISTORY_JSON_PATH):
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(dumps())
    return path


if __name__ == "__main__":
    print("wrote", write())
