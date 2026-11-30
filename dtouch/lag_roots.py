"""Lag's roots: branching lines that grow out from where the body moved.

Part of the lines layer (dtouch.lag_gl draws its contour lines on the late
body; this module draws the roots). Each moving part the web's tracker
follows (dtouch.lag_web.WebTracker, the same parts the web boxes) plants a
root where it is as it moves on. A root is a small tree: a trunk pointing
away from the body's middle, forking two ways at each joint, each fork
shorter, thinner and a little turned, for `depth` generations. It grows
from its seed to its tips over `grow` seconds, holds, then draws back into
its seed and fades. So a moving body leaves a trail of roots that reach
out from its path and wither behind it.

Calm by design:
  - a root is planted only by a part whose box shows (a few frames of
    motion in a row), at most once every `every` seconds per part and only
    once the part has moved `spacing` from its last root;
  - every root grows, holds and draws back smoothly; nothing pops, and at
    most `maxRoots` grow at once (the oldest gives way first);
  - the only motion of a grown root is a slow sway (`swayHz`);
  - no motion, no roots: a still room comes back clean within about
    `grow + hold + fade` seconds.

Python only, drawn with OpenCV on the read-back frame, like the web.
"""
from __future__ import annotations

import math

import cv2
import numpy as np

from .lag_web import _composite

ROOTS = {
    # s: a part plants a root at most this often, and only once it has
    # moved `spacing` (height units) from its last one
    "every": 0.2,
    "spacing": 0.05,
    # at most this many roots at once
    "maxRoots": 9,
    # the trunk's length (height units); each fork is `shrink` of its parent
    "length": 0.12,
    "shrink": 0.7,
    # rad: forks open this far either side of their parent, turned by up to
    # `jitter` more; each branch bends by up to `bend` along its length
    "spread": 0.42,
    "jitter": 0.3,
    "bend": 0.45,
    # generations after the trunk; a joint forks two ways, or one way with
    # chance 1 - `forks`
    "depth": 4,
    "forks": 0.8,
    # the trunk leaves the part this far off straight out from the body's
    # middle, at most (rad)
    "aim": 0.6,
    # s: a root grows from its seed to its tips over `grow`, holds full for
    # `hold`, then draws back into its seed over `fade`
    "grow": 0.9,
    "hold": 0.7,
    "fade": 1.2,
    # the sway: rad at the tips, cycles a second
    "sway": 0.07,
    "swayHz": 0.22,
    # px at a 720-line output: the trunk's width at its seed, at the tips
    "width": 1.8,
    "tip": 0.4,
    # the ink at full strength (0..1); it rises from 0 at the seed to full
    # `emerge` (height units) out, so a root comes out of the body rather
    # than lying across it
    "ink": 0.55,
    "emerge": 0.04,
}


def _smooth(t):
    t = min(max(t, 0.0), 1.0)
    return t * t * (3.0 - 2.0 * t)


class Branch:
    """One branch: its parent's index (-1 for the trunk), its length, its
    turn off the parent's end direction, its bend, its generation, and
    where along the root it starts (s0, height units from the seed)."""
    __slots__ = ("parent", "length", "turn", "bend", "gen", "s0", "phase")

    def __init__(self, parent, length, turn, bend, gen, s0, phase):
        self.parent, self.length, self.turn, self.bend = parent, length, turn, bend
        self.gen, self.s0, self.phase = gen, s0, phase


class Root:
    """A root planted at (x, y) (camera uv) aiming along `angle` (rad, in
    height units: x scaled by the aspect)."""
    __slots__ = ("x", "y", "angle", "age", "branches", "reach")

    def __init__(self, x, y, angle, seed):
        self.x, self.y, self.angle, self.age = x, y, angle, 0.0
        rng = np.random.default_rng(seed)
        self.branches = [Branch(-1, ROOTS["length"], 0.0,
                                ROOTS["bend"] * rng.uniform(-1, 1), 0, 0.0,
                                rng.uniform(0, 2 * math.pi))]
        i = 0
        while i < len(self.branches):
            b = self.branches[i]
            if b.gen < ROOTS["depth"]:
                sides = (-1.0, 1.0) if rng.random() < ROOTS["forks"] else (rng.choice((-1.0, 1.0)),)
                for side in sides:
                    turn = side * ROOTS["spread"] + rng.uniform(-1, 1) * ROOTS["jitter"]
                    self.branches.append(Branch(
                        i, b.length * ROOTS["shrink"] * rng.uniform(0.8, 1.15), turn,
                        ROOTS["bend"] * rng.uniform(-1, 1), b.gen + 1,
                        b.s0 + b.length, rng.uniform(0, 2 * math.pi)))
            i += 1
        self.reach = max(b.s0 + b.length for b in self.branches)

    @property
    def life(self):
        return ROOTS["grow"] + ROOTS["hold"] + ROOTS["fade"]

    def shown(self):
        """(how far from the seed the root shows, height units; its ink
        0..1): growing out, holding, then drawing back as it fades."""
        g, h, f = ROOTS["grow"], ROOTS["hold"], ROOTS["fade"]
        a = self.age
        if a < g:
            return self.reach * _smooth(a / g), min(1.0, a / (0.3 * g))
        if a < g + h:
            return self.reach, 1.0
        k = 1.0 - _smooth((a - g - h) / f)
        return self.reach * k, k

    def paths(self, aspect, t):
        """Each branch as (points (n, 2) in camera uv, the arc length at
        each point from the seed), with the slow sway at time t."""
        out, ends = [], []
        for b in self.branches:
            if b.parent < 0:
                x0, y0, a0 = self.x * aspect, self.y, self.angle
            else:
                x0, y0, a0 = ends[b.parent]
            sway = ROOTS["sway"] * (b.gen + 1) / (ROOTS["depth"] + 1) * math.sin(
                2 * math.pi * ROOTS["swayHz"] * t + b.phase)
            a = a0 + b.turn + sway
            n = 6
            s = np.linspace(0.0, 1.0, n + 1)
            ang = a + b.bend * s
            step = b.length / n
            xs = x0 + np.concatenate(([0.0], np.cumsum(np.cos(ang[:-1]) * step)))
            ys = y0 + np.concatenate(([0.0], np.cumsum(np.sin(ang[:-1]) * step)))
            ends.append((xs[-1], ys[-1], ang[-1]))
            out.append((np.stack([xs / aspect, ys], 1), b.s0 + s * b.length))
        return out


class RootGarden:
    """The roots one frame at a time, planted by a WebTracker's tracks.
    `aspect` is the camera's width over height."""

    def __init__(self, aspect=16 / 9.0, seed=0):
        self.aspect = float(aspect)
        self.roots = []
        self.t = 0.0
        self._last = {}            # track id -> (x, y, t) of its last root
        self._n = int(seed) * 7919

    def reset(self):
        self.roots, self._last, self.t = [], {}, 0.0

    def step(self, tracks, dt):
        dt = max(float(dt), 0.0)
        self.t += dt
        for r in self.roots:
            r.age += dt
        self.roots = [r for r in self.roots if r.age < r.life]
        shown = [k for k in tracks if k.alpha > 0.0 and k.seen and k.id is not None]
        if shown:
            wsum = sum(k.alpha for k in shown)
            mx = sum(k.x * k.alpha for k in shown) / wsum
            my = sum(k.y * k.alpha for k in shown) / wsum
        for k in shown:
            last = self._last.get(k.id)
            if last is not None:
                moved = math.hypot((k.x - last[0]) * self.aspect, k.y - last[1])
                if self.t - last[2] < ROOTS["every"] or moved < ROOTS["spacing"]:
                    continue
            self._plant(k, mx, my)
        alive = {k.id for k in tracks}
        self._last = {i: v for i, v in self._last.items() if i in alive}

    def _plant(self, k, mx, my):
        self._n += 1
        rng = np.random.default_rng(self._n)
        dx, dy = (k.x - mx) * self.aspect, k.y - my
        if math.hypot(dx, dy) < 0.04:
            # the body's middle: out against the way the part moves, or anywhere
            dx, dy = -k.vx * self.aspect, -k.vy
        base = math.atan2(dy, dx) if math.hypot(dx, dy) > 1e-6 else rng.uniform(0, 2 * math.pi)
        angle = base + rng.uniform(-1, 1) * ROOTS["aim"]
        while len(self.roots) >= ROOTS["maxRoots"]:
            # the oldest gives way: it jumps to drawing back, not out
            old = max(self.roots, key=lambda r: r.age)
            if old.age >= ROOTS["grow"] + ROOTS["hold"]:
                self.roots.remove(old)
            else:
                return
        self.roots.append(Root(k.x, k.y, angle, self._n))
        self._last[k.id] = (k.x, k.y, self.t)


def draw(rgb, garden, crop, gain=1.0):
    """Draw the roots onto `rgb` (uint8, h x w x 3, output size) in place,
    tapering from the seed to the tips. `crop` maps output uv to camera uv
    (cam = crop.xy + uv * crop.zw); `gain` (0..1, the layer's strength)
    scales the ink."""
    h, w = rgb.shape[:2]
    if not garden.roots or gain <= 0.0:
        return rgb
    ox, oy, sx, sy = crop
    s = h / 720.0
    wide, thin = ROOTS["width"] * s, ROOTS["tip"] * s
    ink = np.zeros((h, w), np.uint8)
    for r in garden.roots:
        reach, k = r.shown()
        if reach <= 0.0 or k <= 0.0:
            continue
        v = 255.0 * gain * ROOTS["ink"] * k
        for pts, arc in r.paths(garden.aspect, garden.t):
            px = np.stack([(pts[:, 0] - ox) / sx * w, (pts[:, 1] - oy) / sy * h], 1)
            for i in range(len(arc) - 1):
                if arc[i] >= reach:
                    break
                a, b = px[i], px[i + 1]
                if arc[i + 1] > reach:              # the growing tip
                    f = (reach - arc[i]) / (arc[i + 1] - arc[i])
                    b = a + (b - a) * f
                # tapering: width falls from the seed to the reach's end
                frac = arc[i] / r.reach
                wid = thin + (wide - thin) * (1.0 - frac) ** 1.3
                thick = max(1, int(round(wid)))
                rise = min(1.0, arc[i + 1] / ROOTS["emerge"])
                val = int(v * rise * min(1.0, wid / thick + 0.15))
                if val <= 0:
                    continue
                p0 = tuple(int(c) for c in np.round(a * 16))
                p1 = tuple(int(c) for c in np.round(b * 16))
                cv2.line(ink, p0, p1, val, thick, cv2.LINE_AA, 4)
    _composite(rgb, ink, None)
    return rgb
