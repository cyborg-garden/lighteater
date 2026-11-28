#!/usr/bin/env python3
"""Draw the LightEater app icon from code and write every file a build needs.

    python packaging/make_icon.py [OUT_DIR]        (default: build/icon)

Writes ``icon.icns`` (macOS), ``icon.ico`` (Windows) and ``icon-<N>.png``
for N in 16..1024 (Linux, and anything else that wants one).

The picture is the instrument's own language: pale ink on the dark ground
the panel is drawn on, and a one-bit ordered dither, which is what the
Dither mode does to a camera. A disc of light with a bite taken out of it;
the bitten edge breaks up into dither cells, as if being eaten.

Small sizes are not the big picture scaled down: below 64 px the dither
would turn to noise, so those draw the plain crescent. Everything is
computed, nothing is loaded, and the same input gives the same bytes.

Needs numpy and Pillow, both already dependencies of the app.
"""
from __future__ import annotations

import os
import sys

import numpy as np
from PIL import Image

GROUND = (30, 32, 34)            # RGB of the panel's ground (dtouch.hud.PLATE)
GROUND_EDGE = (16, 17, 18)       # the ground darkens a little toward the rim
INK = (218, 222, 215)            # RGB of the panel's ink (dtouch.hud.INK)
SIZES = (16, 32, 48, 64, 128, 256, 512, 1024)
SUPER = 4                        # supersampling, for clean edges

# the 8x8 Bayer matrix, as thresholds in (0, 1)
_B2 = np.array([[0, 2], [3, 1]])
_B4 = np.block([[4 * _B2, 4 * _B2 + 2], [4 * _B2 + 3, 4 * _B2 + 1]])
_B8 = np.block([[4 * _B4, 4 * _B4 + 2], [4 * _B4 + 3, 4 * _B4 + 1]])
BAYER = (_B8 + 0.5) / 64.0


def _squircle(x, y, half, power=5.0):
    """Signed distance-like field of a superellipse of half-width `half`:
    below zero inside. The rounded square every macOS icon sits in."""
    return (np.abs(x) ** power + np.abs(y) ** power) ** (1.0 / power) - half


def _smooth(edge, width):
    """0 outside, 1 inside, with a soft step `width` wide at `edge` = 0."""
    return np.clip(0.5 - edge / width, 0.0, 1.0)


def draw(size):
    """The icon at `size` px as an RGBA uint8 array."""
    n = size * SUPER
    ax = (np.arange(n) + 0.5) / n * 2.0 - 1.0          # -1..1 across the tile
    x, y = np.meshgrid(ax, ax)
    px = 2.0 / n                                       # one sample, in units

    # the tile: a rounded square with a margin, as the platforms expect
    tile = _smooth(_squircle(x, y, 0.82), px * 1.5)
    r = np.sqrt(x * x + y * y)
    shade = np.clip(r / 1.15, 0.0, 1.0) ** 2
    ground = (np.array(GROUND)[None, None, :] * (1 - shade[..., None])
              + np.array(GROUND_EDGE)[None, None, :] * shade[..., None])

    # the light: a disc, and the eater: a second disc up and to the right
    light = np.sqrt((x + 0.06) ** 2 + (y - 0.06) ** 2) - 0.50
    eater = np.sqrt((x - 0.20) ** 2 + (y + 0.20) ** 2) - 0.44

    if size >= 64:
        # how much light is left at each point: full well away from the
        # eater, none well inside it, and a wide band between the two that
        # the dither breaks into cells
        band = 0.30
        level = np.clip(eater / band + 0.5, 0.0, 1.0)
        cells = 40 if size >= 256 else 24              # dither cells across
        ci = np.floor((x + 1.0) / 2.0 * cells).astype(int) % 8
        cj = np.floor((y + 1.0) / 2.0 * cells).astype(int) % 8
        lit = (level > BAYER[cj, ci]).astype(float)
        # a cell is drawn smaller than its square where the light thins
        # out, so the ink reads as dots there, and fills its square where
        # the light is whole, so the solid part has no grid in it
        fx = (x + 1.0) / 2.0 * cells % 1.0 - 0.5
        fy = (y + 1.0) / 2.0 * cells % 1.0 - 0.5
        half = 0.36 + 0.16 * level
        dot = _smooth(np.maximum(np.abs(fx), np.abs(fy)) - half,
                      cells * px * 0.75)
        solid = _smooth(-(eater - band * 0.5), px * 1.5)   # beyond the band
        ink = np.maximum(lit * dot, solid)
    else:
        ink = _smooth(-eater, px * 1.5)                # a plain crescent
    ink = ink * _smooth(light, px * 1.5)

    rgb = ground * (1 - ink[..., None]) + np.array(INK)[None, None, :] * ink[..., None]
    rgba = np.dstack([rgb, tile * 255.0])
    # average the supersamples down to the size asked for (alpha-weighted,
    # so the rim does not go grey)
    rgba = rgba.reshape(size, SUPER, size, SUPER, 4)
    a = rgba[..., 3:4]
    alpha = a.mean(axis=(1, 3))
    colour = (rgba[..., :3] * a).sum(axis=(1, 3)) / np.maximum(
        a.sum(axis=(1, 3)), 1e-6)
    out = np.dstack([colour, alpha])
    return np.clip(np.rint(out), 0, 255).astype(np.uint8)


def write_all(out_dir):
    os.makedirs(out_dir, exist_ok=True)
    # four uint8 channels read as RGBA; naming the mode is deprecated
    images = {s: Image.fromarray(draw(s)) for s in SIZES}
    paths = []
    for s, im in images.items():
        p = os.path.join(out_dir, "icon-%d.png" % s)
        im.save(p, optimize=True)
        paths.append(p)
    ico = os.path.join(out_dir, "icon.ico")
    images[256].save(ico, format="ICO", sizes=[(s, s) for s in SIZES if s <= 256],
                     append_images=[images[s] for s in SIZES if s < 256])
    icns = os.path.join(out_dir, "icon.icns")
    images[1024].save(icns, format="ICNS",
                      append_images=[images[s] for s in SIZES if s < 1024])
    return paths + [ico, icns]


if __name__ == "__main__":
    here = os.path.dirname(os.path.abspath(__file__))
    out = sys.argv[1] if len(sys.argv) > 1 else os.path.join(
        os.path.dirname(here), "build", "icon")
    for path in write_all(out):
        print(path)
