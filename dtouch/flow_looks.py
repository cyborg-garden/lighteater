"""Export the flow unit's table of constants as JSON for the browser port.

`dtouch/shaders/flow/flow.json` is vendored verbatim by cyborg-garden-site
next to the flow shaders; dtouch.flow.TABLE is its single source of truth.

    python -m dtouch.flow_looks         # rewrite flow.json

tests/test_flow.py fails when the file on disk no longer matches `dumps()`,
so a change to the table must come with a regenerate.
"""
from __future__ import annotations

import json
import os

from .flow import TABLE

FLOW_JSON_PATH = os.path.join(os.path.dirname(__file__), "shaders", "flow", "flow.json")


def payload():
    """The JSON-able dict: the table key for key."""
    return {"flow": json.loads(json.dumps(TABLE))}


def dumps():
    return json.dumps(payload(), indent=1) + "\n"


def write(path=FLOW_JSON_PATH):
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(dumps())
    return path


if __name__ == "__main__":
    print("wrote", write())
