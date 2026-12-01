"""Export Sand's tables and fixtures the browser port needs as JSON.

`dtouch/shaders/sand/sand.json` and `sand_fixtures.json` are vendored
verbatim by cyborg-garden-site.
Sand has no shader to share (dtouch/sand.py is numpy), so the page authors
its own GPU passes and holds them to this file: every constant the engine
and the mode run on, the blue noise, and fixtures computed by the live
functions. Every value is read from the modules, never retyped.

    python -m dtouch.sand_looks         # rewrite sand.json

- `sand`: dtouch.sand's constants (SAND, the ladder of figures, the round
  plate's figures with their Bessel zeros and peaks, the canvas and grain
  limits).
- `mode`: dtouch.modes.sand's knobs (tints, paper colours, looks, folds,
  mattes, the card's title, key, blurb and accent).
- `blueNoise`: the static 64x64 tile as integers k, the value k / 4096.
- `sand_fixtures.json` (its own file, which only the page's tests read):
  what the scalar rules give on fixed inputs (substeps,
  canvas sizes, pebble amount, ink_top, the ladder, the pitch range, the
  figure fade, the paper), small figures and the landing density, a short
  flux run and motion_drive on small rule-built fields.

tests/test_sand_unit.py fails when a file on disk no longer matches
`dumps()` or `dumps_fixtures()`, so a change to a constant here must come with a regenerate.
Output is deterministic: a rerun is a no-op.
"""
from __future__ import annotations

import json
import math
import os

import numpy as np

from . import sand as S
from .modes import sand as SM

SAND_DIR = os.path.join(os.path.dirname(__file__), "shaders", "sand")
SAND_JSON_PATH = os.path.join(SAND_DIR, "sand.json")
FIXTURES_JSON_PATH = os.path.join(SAND_DIR, "sand_fixtures.json")

# fixture grids: small, and with the aspect the page runs
FIG_GRID = (16, 9)
FLUX_GRID = (32, 18)
DRIVE_GRID = (26, 15)
FIG_ORIGINS = ((0.0, 0.0), (0.31, -0.17))


def _f(v):
    """A float32 value in the fewest digits that read back as the same
    float32."""
    return float(np.format_float_positional(np.float32(v), unique=True, trim="0"))


def _arr(a):
    return [_f(v) for v in np.asarray(a, np.float32).ravel()]


def _constants():
    sand = {}
    for k, v in S.SAND.items():
        sand[k] = list(v) if isinstance(v, tuple) else v
    rnd = []
    for n, k in S.ROUND:
        rr, jv = S._radial(n, k)
        rnd.append({"n": n, "k": k, "zero": S.bessel_zero(n, k),
                    # float32, like every other number here: the float64
                    # value differs in its last digit between systems' maths
                    # libraries
                    "peak": _f(np.abs(S.bessel_j(
                        n, np.linspace(0.0, 6.0, 3001)[np.linspace(0.0, 6.0, 3001) <= S.ROUND_RIM]
                        * S.bessel_zero(n, k) / S.ROUND_RIM)).max())})
    return {
        "sand": sand,
        "plates": list(S.PLATES),
        "pairs": [list(p) for p in S.PAIRS],
        "forms": [S.FORMS[p] for p in S.PAIRS],
        "round": rnd,
        "roundRim": S.ROUND_RIM,
        "radial": {"max": 6.0, "samples": 3001, "trapezoid": 129},
        "landing": S.LANDING,
        "baseH": S.BASE_H,
        "shadeMax": S.SHADE_MAX,
        "canvasH": S.CANVAS_H,
        "grainMax": S.GRAIN_MAX,
        "slides": S.SLIDES,
        "ladder": {"tau": S.Ladder().tau, "band": S.Ladder().band},
    }


def _mode():
    looks = {}
    for name, cfg in SM.SandMode.BUILTIN.items():
        c = dict(cfg)
        c["tint"] = SM.TINT_NAMES[int(round(c["tint"]))]
        looks[name] = c
    b, g, r = SM.ACCENT
    return {
        "id": SM.SandMode.id,
        "title": SM.SandMode.title,
        "key": SM.SandMode.key,
        "blurb": SM.SandMode.blurb,
        "accent": [r, g, b],
        "tints": {k: {"ink": list(v["ink"]), "ground": list(v["ground"])} for k, v in SM.TINTS.items()},
        "tintNames": list(SM.TINT_NAMES),
        "paperInk": list(SM.PAPER_INK),
        "paperGround": list(SM.PAPER_GROUND),
        "looks": looks,
        "lookOrder": list(SM.SandMode.BUILTIN),
        "safeLook": SM.SandMode.safe_look(None),
        "folds": list(SM.FOLDS),
        "mattes": list(SM.MATTES),
        "matteSize": [SM.MATTE_W, SM.MATTE_H],
        "commandKeys": dict(SM.COMMAND_KEYS),
        "steady": {"band": SM.STEADY_BAND, "fast": SM.STEADY_FAST, "slow": SM.STEADY_SLOW},
        "dark": {"area": SM.DARK_AREA, "lit": SM.LIT_AREA, "move": SM.DARK_MOVE, "hold": SM.DARK_HOLD},
    }


def _noise():
    n = S.blue_noise()
    k = np.rint(n.astype(np.float64) * 4096.0).astype(np.int64)
    assert np.array_equal(k.astype(np.float32) / np.float32(4096.0), n)
    return [[int(v) for v in row] for row in k]


# ----- rule-built fields the page rebuilds the same way ---------------------

def flux_inputs(w, h):
    """The flux fixture's inputs on a w x h grid (float32): the potential is
    the square figure PAIRS[3] times 0.6 plus a slope 0.2 x (x / w); the
    push is a swirl, ux = 0.3 sin(2 pi y / h), uy = 0.2 cos(2 pi x / w)
    (cells a substep); the diffusion 0.01 + 0.04 x (y / h); the density
    starts at the landing (PAIRS[LANDING], square)."""
    xs = np.arange(w, dtype=np.float32)[None, :]
    ys = np.arange(h, dtype=np.float32)[:, None]
    V = S.chladni(*S.PAIRS[3], w, h) * np.float32(0.6) + np.float32(0.2) * xs / np.float32(w)
    V = np.broadcast_to(V, (h, w)).astype(np.float32)
    ux = np.broadcast_to(np.float32(0.3) * np.sin(np.float32(2 * np.pi) * ys / np.float32(h)), (h, w)).astype(np.float32)
    uy = np.broadcast_to(np.float32(0.2) * np.cos(np.float32(2 * np.pi) * xs / np.float32(w)), (h, w)).astype(np.float32)
    diff = np.broadcast_to(np.float32(0.01) + np.float32(0.04) * ys / np.float32(h), (h, w)).astype(np.float32)
    d = S.landing_density(w, h)
    return d, V, ux, uy, diff


FLUX_STEPS = 4


def _flux():
    w, h = FLUX_GRID
    d, V, ux, uy, diff = flux_inputs(w, h)
    faces = S.flux_faces(V, ux, uy, diff)
    out = d
    for _ in range(FLUX_STEPS):
        out = S.flux_apply(out, faces)
    return {"grid": [w, h], "steps": FLUX_STEPS, "start": _arr(d), "end": _arr(out),
            "total": float(d.sum(dtype=np.float64))}


def drive_fields(w, h):
    """motion_drive's fixture fields on a w x h grid: an energy that rises
    to the right, e = 0.4 x / w; a matte disc of radius 0.22 h about
    (0.6 w, 0.45 h), soft over one cell."""
    xs = np.arange(w, dtype=np.float32)[None, :] + np.float32(0.5)
    ys = np.arange(h, dtype=np.float32)[:, None] + np.float32(0.5)
    e = np.broadcast_to(np.float32(0.4) * xs / np.float32(w), (h, w)).astype(np.float32)
    r = np.sqrt((xs - np.float32(0.6 * w)) ** 2 + (ys - np.float32(0.45 * h)) ** 2)
    m = np.clip(np.float32(0.22 * h) - r + np.float32(0.5), 0.0, 1.0).astype(np.float32)
    return e, m


def _drive():
    w, h = DRIVE_GRID
    e, m = drive_fields(w, h)
    lv, mp = S.motion_drive(e, m)
    lv0, _ = S.motion_drive(e, None)
    return {"grid": [w, h], "level": lv, "map": _arr(mp), "levelNoMatte": lv0,
            "emptyLevel": S.motion_drive(e, np.zeros_like(m))[0]}


# runs of the stateful rules: (input, dt) frames
PITCH_RUN = ([(0.5, 0.0, 1 / 30)] * 3 + [(0.42, 0.3, 1 / 30)] * 20
             + [(0.61, 0.5, 1 / 30)] * 30 + [(0.7, 0.02, 1 / 30)] * 5
             + [(0.35, 0.8, 0.1)] * 40 + [(0.55, 0.4, 1 / 60)] * 30)
LADDER_RUN = ([(0.0, 1 / 30)] * 20 + [(1.0, 1 / 30)] * 30 + [(0.43, 1 / 30)] * 30
              + [(0.5, 0.25)] * 8 + [(0.07, 1 / 30)] * 40)
FADE_RUN = ([((2, 5), 1 / 30)] * 10 + [((1, 2), 1 / 30)] * 80 + [((3, 8), 0.1)] * 30
            + [((3, 8), 1 / 30)] * 10)
PAPER_RUN = [(True, 1 / 30)] * 6 + [(False, 0.05)] * 4 + [(True, 0.5)] * 2
KICK_RUN = ([(0.2, 1 / 30)] * 20 + [(0.9, 1 / 30)] * 10 + [(0.9, 0.1)] * 5
            + [(0.3, 1 / 30)] * 10 + [(0.8, 1 / 30)] * 3 + [(0.0, 0.25)] * 4)


def _runs():
    p = S.PitchRange()
    pitch = [p.step(c, l, dt) for c, l, dt in PITCH_RUN]
    lad = S.Ladder()
    ladder = [lad.step(x, dt) for x, dt in LADDER_RUN]
    fade = S.FigureFade()
    fades = []
    for pair, dt in FADE_RUN:
        cur, nxt, t = fade.step(pair, dt)
        fades.append([list(cur), list(nxt), t])
    kick = S.Kick()
    kicks = [kick.step(a, dt) for a, dt in KICK_RUN]
    amt, papers = 0.0, []
    for on, dt in PAPER_RUN:
        amt = S.paper_step(amt, on, dt)
        papers.append(amt)
    return {
        "pitch": {"in": [list(f) for f in PITCH_RUN], "pos": pitch},
        "ladder": {"in": [list(f) for f in LADDER_RUN], "rung": ladder},
        "fade": {"in": [[list(pr), dt] for pr, dt in FADE_RUN], "out": fades},
        "paper": {"in": [list(f) for f in PAPER_RUN], "amount": papers},
        "kick": {"in": [list(f) for f in KICK_RUN], "kick": kicks},
    }


def _figures():
    w, h = FIG_GRID
    out = []
    for plate in S.PLATES:
        for pair in S.PAIRS:
            for o in FIG_ORIGINS:
                out.append({"plate": plate, "pair": list(pair), "origin": list(o),
                            "values": _arr(S.figure(pair, w, h, o, plate))})
    return {"grid": [w, h], "figures": out,
            "landing": {p: _arr(S.landing_density(w, h, plate=p)) for p in S.PLATES}}


def _fixtures():
    heights = (90, 117, 180, 234, 270, 360, 540, 720, 1080)
    grains = (1.0, 1.1, 1.3, 1.5, 2.0, 2.4, 3.0, 4.5, 6.0, 8.0)
    reses = ((1280, 720), (1920, 1080), (3840, 2160), (960, 540), (640, 360), (720, 1280), (1000, 700))
    tints = [dict(SM.TINTS[k]) for k in SM.TINT_NAMES] + [dict(ink=SM.PAPER_INK, ground=SM.PAPER_GROUND)]
    return {
        "substepsFor": [[h, *S.substeps_for(h)] for h in heights],
        "canvasSize": [[w, h, g, *S.canvas_size((w, h), g)] for w, h in reses for g in grains],
        "pebbleAmount": [[w, h, *S.canvas_size((w, h), g), S.pebble_amount((w, h), S.canvas_size((w, h), g))]
                         for w, h in reses for g in grains],
        "inkTop": [[list(t["ink"]), list(t["ground"]), S.ink_top(t["ink"], t["ground"])] for t in tints],
        "centroid": [[b, m, t, S.centroid(b, m, t)] for b, m, t in
                     ((0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1), (0.2, 0.5, 0.3), (0.9, 0.1, 0.4))],
        "ladderPos": [[e, p, S.ladder_pos(e, p)] for e in (0.0, 0.3, 1.0, 1.4)
                      for p in (None, 0.0, 0.5, 1.0)],
        "soundDrive": [[mo, sd, float(S.sound_drive(mo, sd))] for mo in (0.0, 0.4, 1.0)
                       for sd in (None, 0.0, 0.2, 0.9)],
        "soundRing": [[r, a, S.sound_ring(r, a)] for r in (0.0, 0.6, 1.0) for a in (0.0, 0.5, 1.0)],
        "paperGrain": [[g, p, S.paper_grain(g, p)] for g in (1.0, 1.2, 3.0) for p in (0.0, 0.5, 1.0)],
        "runs": _runs(),
        "figures": _figures(),
        "flux": _flux(),
        "drive": _drive(),
    }


def payload():
    """The tables the page runs on (sand.json): plain lists, ints, floats
    and strings, stable key order."""
    return json.loads(json.dumps({"sand": _constants(), "mode": _mode(), "blueNoise": _noise()}))


def fixtures_payload():
    """The fixtures the page's tests read (sand_fixtures.json), kept apart
    so the page never ships them."""
    return json.loads(json.dumps(_fixtures()))


def _dump(obj):
    # one array per line, so a diff reads
    return json.dumps(obj, separators=(",", ":")).replace('],"', '],\n"') + "\n"


def dumps():
    return _dump(payload())


def dumps_fixtures():
    return _dump(fixtures_payload())


def write():
    os.makedirs(SAND_DIR, exist_ok=True)
    for path, text in ((SAND_JSON_PATH, dumps()), (FIXTURES_JSON_PATH, dumps_fixtures())):
        with open(path, "w", encoding="utf-8") as fh:
            fh.write(text)
    return SAND_JSON_PATH, FIXTURES_JSON_PATH


if __name__ == "__main__":
    print("wrote", *write())
