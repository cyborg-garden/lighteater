"""Export the hands unit's constants as JSON for a browser twin.

`dtouch/shaders/hands/hands.json` sits beside `hands.glsl` and is vendored
with it. The Python modules are its single source of truth:

    python -m dtouch.hands_looks        # rewrite hands.json

tests/test_hands_shared.py fails when the file on disk no longer matches
`payload()`, so a change to a constant comes with a regenerate.
"""
from __future__ import annotations

import json
import os

from . import hands, hands_knobs, hands_track

HANDS_JSON_PATH = os.path.join(os.path.dirname(__file__), "shaders", "hands",
                               "hands.json")


def payload():
    """The JSON-able dict: everything a second host needs to publish the
    same hands (the uniform layout, the landmark indices, the timings)."""
    return {
        "uniforms": {"uHand": [2, 4], "uTip": [2 * len(hands.TIPS), 2]},
        "landmarks": {
            "count": hands.N_POINTS,
            "tips": list(hands.TIPS),
            "palm": list(hands.PALM),
            "bones": [list(b) for b in hands.BONES],
        },
        "tracker": {
            "frame_px": hands_track.FRAME_PX,
            "rate_hz": hands_track.RATE_HZ,
            "max_hands": hands_track.MAX_HANDS,
        },
        "presence": {
            "lost_s": hands.LOST_S,
            "appear_s": hands.APPEAR_S,
            "stale_s": hands.STALE_S,
            "stale_results": hands.STALE_RESULTS,
            "stale_max_s": hands.STALE_MAX_S,
            "extrap_max_s": hands.EXTRAP_MAX_S,
            "extrap_slow_max_s": hands.EXTRAP_SLOW_MAX_S,
        },
        "smoothing": {
            "min_cutoff_hz": hands.MIN_CUTOFF_HZ,
            "beta": hands.BETA,
            "d_cutoff_hz": hands.D_CUTOFF_HZ,
            "vel_cutoff_hz": hands.VEL_CUTOFF_HZ,
            "lead_min": hands.LEAD_MIN,
            "lead_full": hands.LEAD_FULL,
        },
        "pinch": {
            "closed": hands.PINCH_CLOSED,
            "open": hands.PINCH_OPEN,
            "palm_width_gain": hands.PALM_WIDTH_GAIN,
        },
        "facing": {
            "palm_shape": [list(p) for p in hands.PALM_SHAPE],
        },
        "fist": {
            "fingers": [list(f) for f in hands.FREE_FINGERS],
            "open": hands.FIST_OPEN,
            "closed": hands.FIST_CLOSED,
        },
        "match": {
            "min": hands.MATCH_MIN,
            "spans": hands.MATCH_SPANS,
        },
        "knobs": {
            "grab_hold_s": hands_knobs.GRAB_HOLD_S,
            "lag_s": hands_knobs.LAG_S,
            "travel": hands_knobs.TRAVEL,
            "pinch_on": hands_knobs.PINCH_ON,
            "pinch_off": hands_knobs.PINCH_OFF,
            "facing_min": hands_knobs.FACING_MIN,
            "fist_max": hands_knobs.FIST_MAX,
            "arm_speed_max": hands_knobs.ARM_SPEED_MAX,
            "settle": hands_knobs.SETTLE,
        },
    }


def dumps():
    return json.dumps(payload(), indent=1) + "\n"


def write(path=HANDS_JSON_PATH):
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(dumps())
    return path


if __name__ == "__main__":
    print("wrote", write())
