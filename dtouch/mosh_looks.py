"""Export MOSH's table and fixtures the browser port needs as JSON.

`dtouch/shaders/mosh/mosh.json` is vendored verbatim by cyborg-garden-site
next to `mosh.frag`; dtouch/mosh.py is its single source of truth. Every
value is read from the live module, never retyped.

    python -m dtouch.mosh_looks         # rewrite mosh.json

- `mosh`: the constants RackMosh.plan() and RackMosh.stretched() run on
  (the ladder, the styles, the block and streak rules, Melt and Hold, the
  stillness timer, the brightness jump and the dim-room stretch).
- `fixtures`: what the plan's scalar rules give on fixed inputs, so the
  page's port is checked against this code: block sizes, streak lengths,
  bleed weights and offsets, cover crops, the tick count over a run of
  frame times, and the stretch over a short run of rule-built luma planes.

tests/test_mosh.py fails when the file on disk no longer matches `dumps()`,
so a change to a constant here must come with a regenerate. Output is
deterministic: a rerun is a no-op.
"""
from __future__ import annotations

import json
import math
import os

import numpy as np

from . import mosh as M
from .flow import FLOW_H, FLOW_W, clamp_dt

MOSH_JSON_PATH = os.path.join(os.path.dirname(__file__), "shaders", "mosh", "mosh.json")

# Picture heights and frame times the fixtures cover: the page's working
# sizes (Dither's rows, the per-tier caps) and odd ones that round both ways.
FIXTURE_HEIGHTS = (64, 77, 90, 117, 234, 270, 360, 450, 540, 630, 720, 1080)
FIXTURE_DTS = (0.0, 1.0 / 144.0, 1.0 / 60.0, 1.0 / 30.0, 0.05, 0.1)
FIXTURE_SALTS = (0, 1, 2, 3, 255, 256, 1000, 65535)
FIXTURE_CROPS = ((640, 480, 16.0 / 9.0), (1280, 720, 16.0 / 9.0), (1280, 720, 9.0 / 16.0),
                 (1920, 1080, 4.0 / 3.0), (480, 640, 16.0 / 9.0), (1280, 720, 2.39))
# a run of frame times: steady 60 fps, a stall, a 144 Hz burst and a gap
TICK_RUN = ((1.0 / 60.0,) * 7 + (0.25,) + (1.0 / 144.0,) * 9 + (1.0 / 30.0,) * 3
            + (float("inf"),) + (0.02,) * 4)


def stretch_plane(k):
    """Fixture luma plane `k` (FLOW_H x FLOW_W, float32): a dim, flat room
    (a gradient across 0.06 of luma, lifted 0.002 a plane) plus an
    integer-hash noise that grows with k, so the run passes from a gain the
    spread limits to one the noise limits, and then to none. The page
    rebuilds it from this rule, in float32 step by step:
    v = (0.10 + 0.002 k) + 0.06 x / (W - 1) + (h / 255 - 0.5) x 0.004 (1 + 2 k),
    h the top byte of
    (((x * 0x9E3779B1) ^ (y * 0x85EBCA77) ^ (k * 0xC2B2AE3D)) * 0x27D4EB2F)
    in uint32."""
    ys, xs = np.mgrid[0:FLOW_H, 0:FLOW_W]
    salt = np.uint32((k * 0xC2B2AE3D) & 0xFFFFFFFF)
    v = ((xs.astype(np.uint32) * np.uint32(0x9E3779B1))
         ^ (ys.astype(np.uint32) * np.uint32(0x85EBCA77)) ^ salt)
    v = (v * np.uint32(0x27D4EB2F)) >> np.uint32(24)
    g = (np.float32(0.10 + 0.002 * k)
         + np.float32(0.06) * xs.astype(np.float32) / np.float32(FLOW_W - 1))
    n = ((v.astype(np.float32) / np.float32(255.0) - np.float32(0.5))
         * np.float32(0.004 * (1 + 2 * k)))
    return (g + n).astype(np.float32)


STRETCH_RUN = (0, 1, 2, 3, 4, 5)
STRETCH_DT = 1.0 / 30.0


def _constants():
    return {
        "ladder": list(M.LADDER),
        "styles": {k: dict(v) for k, v in M.STYLES.items()},
        "minBlock": M.MIN_BLOCK,
        "dashRows": M.DASH_ROWS,
        "softBleed": M.SOFT_BLEED,
        "softCell": M.SOFT_CELL,
        "smoothBias": M.SMOOTH_BIAS,
        "melt": list(M.MELT),
        "hold": list(M.HOLD),
        "defaultMelt": M.DEFAULT_MELT,
        "defaultHold": M.DEFAULT_HOLD,
        "spreadS": M.SPREAD_S,
        "tickHz": M.TICK_HZ,
        "timerMax": M.TIMER_MAX,
        "jump": list(M.JUMP),
        "stretch": list(M.STRETCH),
        "stretchNoise": M.STRETCH_NOISE,
        "stretchTauS": M.STRETCH_TAU_S,
        "stretchMin": 1.05,
        "flowSize": [FLOW_W, FLOW_H],
    }


def _ticks():
    """The plan's whole ticks for each frame time in TICK_RUN, with the
    fraction carried, as RackMosh.plan counts them."""
    acc, out = 0.0, []
    for dt in TICK_RUN:
        d = clamp_dt(dt)
        acc += d * M.TICK_HZ
        t = int(math.floor(acc + 1e-6))
        acc -= t
        out.append(t)
    return out


def _stretch():
    """RackMosh.stretched over the STRETCH_RUN planes, one a STRETCH_DT
    frame: the gain, eased low, spread and noise after each."""
    m = M.RackMosh()
    out = []
    for k in STRETCH_RUN:
        luma = stretch_plane(k)
        m.stretched(luma, STRETCH_DT)
        m.luma = luma
        out.append({"plane": k, "gain": m.stretch, "lo": m.lo, "spread": m.spread,
                    "noise": m.noise})
    return out


def _fixtures():
    styles = list(M.STYLES)
    return {
        "blockPx": {s: [[h, M.block_px(h, s)] for h in FIXTURE_HEIGHTS] for s in styles},
        "dash": [[h, max(1, int(round(h / float(M.DASH_ROWS))))] for h in FIXTURE_HEIGHTS],
        "softCell": [[b, max(1, b // M.SOFT_CELL)] for b in sorted(
            {M.block_px(h, s) for h in FIXTURE_HEIGHTS for s in styles})],
        "bleedWeight": [[b, dt, M.bleed_weight(b, dt)]
                        for b in sorted({M.SOFT_BLEED, *(v["bleed"] for v in M.STYLES.values())})
                        for dt in FIXTURE_DTS],
        "bleedOffset": [[s, M.bleed_offset(s)] for s in FIXTURE_SALTS],
        "coverCrop": [[w, h, a, *_crop(w, h, a)] for w, h, a in FIXTURE_CROPS],
        "ticks": {"dt": [d if math.isfinite(d) else "inf" for d in TICK_RUN], "ticks": _ticks()},
        "stretch": {"dt": STRETCH_DT, "run": _stretch()},
    }


def _crop(w, h, aspect):
    """cover_crop's rectangle as (x0, y0, cw, ch)."""
    ys, xs = np.mgrid[0:h, 0:w]
    c = M.cover_crop(np.dstack([xs, ys]).astype(np.int32), aspect)
    return [int(c[0, 0, 0]), int(c[0, 0, 1]), int(c.shape[1]), int(c.shape[0])]


def payload():
    """The JSON-able dict: plain lists, ints, floats and strings, stable key
    order."""
    return json.loads(json.dumps({"mosh": _constants(), "fixtures": _fixtures()}))


def dumps():
    return json.dumps(payload(), indent=1) + "\n"


def write(path=MOSH_JSON_PATH):
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(dumps())
    return path


if __name__ == "__main__":
    print("wrote", write())
