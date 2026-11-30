"""Export the physarum tables the browser port needs as JSON.

`dtouch/shaders/physarum/looks.json` is vendored verbatim by
cyborg-garden-site's /physarum page next to the shaders; this module is its
single source of truth. Payload: the behavior POINTS the shaders' uniforms
are fed from, the mode's DEFAULTS and BUILTIN looks (less the desktop-only
air looks and pen keys: AIR_LOOKS, WEB_SKIP_KEYS), every palette as
both its gradient stops and the resolved 256-entry RGB LUT, the relief
light's orbit + bass rake (`depth`), and the fractal veins' tuning table,
host rules and attention-zone schedule (`fractal`). Each look in `builtin` /
`defaults` carries two amounts: `fractal`, what it lands on (0: every look
lands on depth only), and `fractal_on`, its tuned amount for the host's
depth + fractal step (H's third press).

    python -m dtouch.physarum_looks        # rewrite looks.json

tests/test_physarum_gl.py fails when the file on disk no longer matches
`payload()`, so a change to POINTS / BUILTIN / DEFAULTS / palette stops / the
DEPTH_* constants / FRACTAL, FRACTAL_MIX_FULL, FRACTAL_NL, BLOOM must come
with a regenerate.
"""
from __future__ import annotations

import json
import os

from .modes.physarum import (AIR_LOOKS, DEPTH_AZ0, DEPTH_ELEV_HI, DEPTH_ELEV_LO,
                             DEPTH_FEEL_CURVE, DEPTH_ORBIT_S, DEPTH_RAKE,
                             FEEL_CURVE, WEB_SKIP_KEYS,
                             _PALETTE_STOPS, PALETTES_PH, PhysarumMode,
                             _palette_lut)
from .physarum import (BLOOM, FRACTAL, FRACTAL_MIX_FULL, FRACTAL_NL, POINT_NAMES,
                       POINTS, PX_REF)

LOOKS_PATH = os.path.join(os.path.dirname(__file__), "shaders", "physarum", "looks.json")


def payload():
    """The JSON-able dict — plain lists and floats only, stable key order."""
    palettes = {}
    for name in PALETTES_PH:
        if name == "video":
            continue                      # lit by the footage; no LUT
        palettes[name] = {
            "stops": [list(map(int, s)) for s in _PALETTE_STOPS[name]],
            "lut": _palette_lut(name).tolist(),
        }
    return {
        "points": {name: {k: float(v) for k, v in POINTS[name].items()}
                   for name in POINT_NAMES},
        "point_names": list(POINT_NAMES),
        # the desktop-only looks and keys stay out (the air pen: the page
        # has no hands and no pen pass; WEB_SKIP_KEYS)
        "defaults": _web(PhysarumMode.DEFAULTS),
        "builtin": {name: _web(look) for name, look in PhysarumMode.BUILTIN.items()
                    if name not in AIR_LOOKS},
        "palette_names": list(PALETTES_PH),
        "palettes": palettes,
        # the relief light's motion, so the browser vendors the numbers
        # instead of retyping them (each look carries its own `depth` in
        # `builtin` / `defaults`). az0 is radians in SCREEN space (+y up):
        # a host whose row 0 is the screen top passes -y into u_light.
        # light = (cos az * ce, sin az * ce, elev), ce = sqrt(1 - elev^2),
        # az = az0 + 2 pi t / orbit_s, elev = clamp(elev_hi - rake * sens *
        # bass, elev_lo, elev_hi); feel_curve_applies says whether the
        # slider value is raised to the MOLD FEEL_CURVE before it is u_depth.
        "depth": {
            "orbit_s": float(DEPTH_ORBIT_S),
            "elev_hi": float(DEPTH_ELEV_HI),
            "elev_lo": float(DEPTH_ELEV_LO),
            "rake": float(DEPTH_RAKE),
            "az0": float(DEPTH_AZ0),
            "feel_curve_applies": bool(DEPTH_FEEL_CURVE),
            "feel_curve": float(FEEL_CURVE),
        },
        # the fractal veins: `table` is dtouch.physarum.FRACTAL key for key
        # (the browser's own names, so it can stand in for its FRACTAL
        # literal); lengths are grid px at px_ref. mix_full: compose's u_mix
        # = min(1, amount / mix_full). level_norms: the per-level bright-end
        # rule (physarum_gl.level_norms). bloom: the attention zones'
        # schedule (dtouch.physarum.bloom_zones).
        "fractal": {
            "px_ref": int(PX_REF),
            "mix_full": float(FRACTAL_MIX_FULL),
            "table": _plain(FRACTAL),
            "level_norms": _plain(FRACTAL_NL),
            "bloom": _plain(BLOOM),
        },
    }


def _web(look):
    """A look without its desktop-only keys."""
    return {k: v for k, v in look.items() if not k.startswith(WEB_SKIP_KEYS)}


def _plain(d):
    """A constants dict as JSON-able plain data, key order kept (lists stay
    lists, numbers stay the numbers they are)."""
    return json.loads(json.dumps(d))


def dumps():
    """Indented for review, except each 256x3 LUT sits on one line — with
    indent=1 alone the seven LUTs are 75 KB of one-number lines."""
    d = payload()
    luts = {}
    for name, pal in d["palettes"].items():
        luts[name] = pal["lut"]
        pal["lut"] = f"@@LUT:{name}@@"
    text = json.dumps(d, indent=1)
    for name, lut in luts.items():
        text = text.replace(f'"@@LUT:{name}@@"', json.dumps(lut, separators=(",", ":")))
    return text + "\n"


def write(path=LOOKS_PATH):
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(dumps())
    return path


if __name__ == "__main__":
    print("wrote", write())
