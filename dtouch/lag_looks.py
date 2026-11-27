"""Export Lag's table and looks as JSON for a browser port.

`dtouch/shaders/lag/lag.json` sits next to the shaders so a page can vendor
the unit verbatim; dtouch.lag.LAG and LagMode.BUILTIN are its single source
of truth.

    python -m dtouch.lag_looks      # rewrite lag.json

tests/test_lag.py fails when the file on disk no longer matches `dumps()`,
so a change to the table or the looks must come with a regenerate.
"""
from __future__ import annotations

import json
import os

from .lag import LAG, SHAPES

LAG_JSON_PATH = os.path.join(os.path.dirname(__file__), "shaders", "lag", "lag.json")


def payload():
    from .modes.lag import LagMode
    return {"lag": dict(LAG), "shapes": list(SHAPES),
            "looks": LagMode.BUILTIN, "safeLook": LagMode().safe_look()}


def dumps():
    return json.dumps(payload(), indent=1, sort_keys=True) + "\n"


def write(path=LAG_JSON_PATH):
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(dumps())
    return path


if __name__ == "__main__":
    print(write())
