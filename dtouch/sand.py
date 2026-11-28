"""Sand: grains on a vibrating plate. The numpy core of the Sand mode.

The picture is one density field of sand on a working grid (SAND["grid"]).
Each frame the sand flows downhill in a potential field and is pushed along
the performer's motion. Nothing is created or destroyed: the flux step
moves sand only across the face between two neighbouring cells, taken from
one and given to the other, and the frame's edges pass none; the level step
inside a body gives back exactly what it takes. The total stays what it
started as.

The potential has three parts:

- the plate. A Chladni figure, |cos(n pi x) cos(m pi y) -/+ cos(m pi x)
  cos(n pi y)| on aspect-corrected coordinates centred on the performer
  (the matte's centre, eased), so sand collects on its nodal lines around
  them and the figure follows them. It only rings while something drives it: the sound
  (Sound react) or the performer's own motion. A silent, empty room has no
  plate, so nothing moves. The figure (n, m) follows the bass and treble,
  or with no sound how hard the performer moves, and a new figure fades in
  over SAND["fade_s"] seconds, never a cut.
- the body. Where the performer is (the matte) the plate is damped and
  sinks into a basin with a wide skirt; where they hold still (the flow
  unit's charge) the basin is deepest. The sand around a still body slides
  in, settles level inside it (a conserving level step), and gathers a
  little along the picture's own edges there, so the body appears in sand.
- the hands (optional). A pinch is a small deep well that carries a pile;
  an open palm is a hill that sweeps a clearing.

Motion also stirs: where the flow unit saw movement the sand is pushed the
way the body moved and shaken loose (a little diffusion), so a dancer
scatters their own portrait.

Rendering: a grain is drawn wherever a static blue-noise threshold sits
under the local density. The noise never changes from frame to frame, so a
grain only appears or goes where the sand really moved. A raking light from
the density's slope gives the piles relief.

Clean-room from the physics (Chladni's nodal figures) and public
descriptions of the TouchDesigner technique; no code or tables were copied.
"""
from __future__ import annotations

import math
import os

import cv2
import numpy as np

SAND = {
    # working grid of the density field (cells). The flux step runs here.
    "grid": (320, 180),
    # flux substeps a frame (each moves sand at most about one cell)
    "substeps": 2,
    # potential gain: cells a substep per unit of potential drop per cell
    "gain": 24.0,
    # the most one face may pass in a substep, as a share of a cell
    "cap": 0.9,
    # the most a cell may give away in a substep, all faces together
    "budget": 0.95,
    # diffusion a face, a substep: a slow settle wherever something touches
    # the sand (the plate's drive, a body's basin, motion), and where motion
    # shakes it loose (times the flow unit's energy). Untouched sand lies
    # exactly where it is
    "settle": 0.004,
    "shake": 0.05,
    # how far the flow pushes sand, as a multiple of the body's own motion
    "push": 0.8,
    # the body's basin: depth inside a still body, and the skirt's reach
    # (Gaussian sigma, a share of the grid height) that pulls sand in
    "skirt": 0.11,
    # how deep the body basin is, against the plate at full ring
    "body_depth": 3.0,
    # the softening inside the body (a share of the grid height): the sand
    # runs this far in from the rim
    "core": 0.035,
    # inside a body the sand settles level: the share a frame (at 30 fps)
    # that moves toward the local mean, and how far that mean reaches (a
    # share of the grid height)
    "level": 0.12,
    "level_reach": 0.10,
    # how deep a moving body's basin is, against a still one's (1), and
    # the flow unit's energy that counts as moving fully. A part of the
    # matte that neither moves nor holds still (a flat, empty wall the
    # matte took in, or a matte that only flickers with sensor noise) is
    # no body at all
    "moving_body": 0.5,
    "moving_full": 0.1,
    # inside a still body, how deep the picture's own edges are as grooves
    # (a share of the body's depth)
    "portrait": 0.35,
    # the portrait reads a held copy of the luma: a cell follows the camera
    # (over `portrait_tau` s) only by what it differs past `portrait_band`
    # (luma 0..1). Sensor noise (a few levels in 255) stays inside the
    # band, so under a still body the grooves hold still
    "portrait_tau": 0.5,
    "portrait_band": 0.03,
    # the edge scale's floor: four times the mean slope of a normal frame
    # is about 0.4 to 0.6 (luma 0..1, at the grid); a flat wall's noise is
    # a tenth of that, so it is never scaled up past 1 / edge_floor
    "edge_floor": 0.2,
    # how much of the plate a still body flattens inside itself
    "calm_inside": 1.0,
    # the plate rings this far around the performer (a share of the height):
    # the far side of the frame stays plain sand
    "near": 0.13,
    # the plate's origin eases to the matte's centre over this long (s), so
    # the figure radiates from the performer and follows them; a matte
    # under `follow_min` of the frame leaves it where it was
    "follow_tau": 0.6,
    "follow_min": 0.002,
    # plate drive from motion: mean flow energy in the matte that rings it fully
    "motion_full": 0.30,
    # plate drive easing (s): how fast the plate starts and stops ringing
    "drive_tau": 0.35,
    # a new figure fades in over this many seconds, and then holds at least
    # this long before the next may start
    "fade_s": 1.5,
    "hold_s": 2.0,
    # the sound slides the plate: the drift's phase a second at full sound,
    # and how far it reaches (plate units, the frame is 2 tall)
    "drift": 0.15,
    "drift_reach": 0.5,
    # the landing: the sand starts already gathered on PAIRS[0]'s nodal
    # lines (the plate not ringing), so an empty room shows a quiet figure.
    # The lines' width (in plate amplitude) and the sand left between them
    # (against the lines' peak, before the total is set to one a cell)
    "landing_width": 0.09,
    "landing_floor": 0.06,
    # grain share of a level field (density 1)
    "fill": 0.22,
    # raking light: strength, and direction (x right, y down)
    "rake": 2.4,
    "light": (-0.6, -0.8),
    # paper: a flip fades over `paper_fade` s, at most once per `paper_gap`
    "paper_fade": 0.3,
    "paper_gap": 0.5,
    # hands: a pinch well and an open-palm hill (depth, radius in heights)
    "pinch_depth": 0.8,
    "pinch_r": 0.05,
    "palm_height": 0.6,
    "palm_r": 0.9,
}

# The figures, simplest first. Each is (n, m), n < m; |f(n, m)| is the same
# figure as |f(m, n)|. Chosen by eye from a contact sheet of candidates:
# each reads as a distinct figure at 16:9 and none is a plain grid.
PAIRS = ((2, 3), (1, 4), (3, 4), (2, 5), (3, 5), (4, 5), (2, 7), (4, 7), (5, 6))

# Each figure's form and turn: the sign joins the two cosine products (-1
# the antisymmetric form, +1 the symmetric one) and the turn (degrees)
# turns the figure about its origin. The antisymmetric form alone is zero
# on both diagonals for every (n, m), so every figure carried the same X;
# mixed forms and turns move the strongest lines at each change.
FORMS = {
    (2, 3): (-1, 0.0), (1, 4): (1, 21.0), (3, 4): (1, -13.0),
    (2, 5): (-1, 27.0), (3, 5): (1, 8.0), (4, 5): (-1, -24.0),
    (2, 7): (1, 15.0), (4, 7): (-1, -31.0), (5, 6): (1, 33.0),
}

# The brightest a lit grain gets, as a multiple of its ink colour.
SHADE_MAX = 1.6

# The grain canvas is never taller than this: Grain sets the canvas height
# (CANVAS_H / grain), so a grain is the same share of the frame at any
# output size and the cost is bounded.
CANVAS_H = 720

_BLUE_NOISE_PATH = os.path.join(os.path.dirname(__file__), "assets",
                                "bluenoise64.npy")
_NOISE = None


def blue_noise():
    """The static 64x64 blue-noise tile (float32, 0..1)."""
    global _NOISE
    if _NOISE is None:
        _NOISE = np.load(_BLUE_NOISE_PATH).astype(np.float32)
    return _NOISE


_PLANES = {}


def noise_plane(w, h):
    """The blue-noise tile repeated over a w x h canvas. Static: the same
    canvas always gets the same plane (kept, so it is built once)."""
    key = (int(w), int(h))
    plane = _PLANES.get(key)
    if plane is None:
        t = blue_noise()
        th, tw = t.shape
        reps = (h // th + 1, w // tw + 1)
        plane = np.ascontiguousarray(np.tile(t, reps)[:h, :w])
        plane.setflags(write=False)
        if len(_PLANES) > 8:
            _PLANES.clear()
        _PLANES[key] = plane
    return plane


def wide_blur(a, sigma):
    """A Gaussian blur of float32 `a`; a wide one runs on a smaller copy
    (a quarter of sigma's worth of shrink, at most 8x) and is scaled back,
    which looks the same for a blur this wide and costs far less."""
    sigma = float(sigma)
    k = int(min(8, max(1, sigma // 4)))
    if k <= 1:
        return cv2.GaussianBlur(a, (0, 0), max(sigma, 0.3))
    h, w = a.shape[:2]
    sw, sh = max(1, w // k), max(1, h // k)
    small = cv2.resize(a, (sw, sh), interpolation=cv2.INTER_AREA)
    small = cv2.GaussianBlur(small, (0, 0), sigma * sw / float(w))
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)


# ----- the plate ----------------------------------------------------------

def plate_axes(w, h, offset=(0.0, 0.0)):
    """Centred, aspect-corrected coordinates of the grid's cell centres:
    y runs -1..1 down the grid, x the same scale across (so -aspect..aspect),
    both shifted by `offset`. Two float64 vectors (xs of length w, ys of h)."""
    ys = (np.arange(h, dtype=np.float64) + 0.5) / h * 2.0 - 1.0 + offset[1]
    xs = (np.arange(w, dtype=np.float64) + 0.5) / h * 2.0 - w / h + offset[0]
    return xs, ys


def chladni(n, m, w, h, offset=(0.0, 0.0), origin=(0.0, 0.0)):
    """The Chladni figure (n, m) on a w x h grid, 0 on the nodal lines and
    1 at the strongest antinodes, in its form and turn (FORMS): centred on
    `origin` (plate units, as plate_axes), turned about it and then
    shifted by `offset`. float32 (h, w). An unturned figure is separable,
    so cheap."""
    sign, turn = FORMS.get((n, m), (-1, 0.0))
    xs, ys = plate_axes(w, h, (-origin[0], -origin[1]))
    if turn == 0.0:
        px = np.pi * (xs + offset[0])
        py = np.pi * (ys + offset[1])
        f = (np.outer(np.cos(m * py), np.cos(n * px))
             + sign * np.outer(np.cos(n * py), np.cos(m * px)))
        return (np.abs(f) * 0.5).astype(np.float32)
    c, s = math.cos(math.radians(turn)), math.sin(math.radians(turn))
    x = xs.astype(np.float32)[None, :]
    y = ys.astype(np.float32)[:, None]
    px = np.float32(np.pi) * (x * np.float32(c) + y * np.float32(s)
                              + np.float32(offset[0]))
    py = np.float32(np.pi) * (y * np.float32(c) - x * np.float32(s)
                              + np.float32(offset[1]))
    f = (np.cos(m * py) * np.cos(n * px)
         + np.float32(sign) * np.cos(n * py) * np.cos(m * px))
    return (np.abs(f) * np.float32(0.5)).astype(np.float32)


def drift_offset(phase):
    """Where the sound has slid the plate to after `phase` radians: a slow
    Lissajous path from (0, 0), so the figure never stops while the music
    plays and sits centred on the performer before any has played."""
    a = SAND["drift_reach"]
    return (a * math.sin(phase), a * math.sin(0.618 * phase))


def pick_pair(energy, pitch=0.0):
    """The figure for two drives in 0..1, as on a real plate: more energy
    (the sound's level, or how hard the performer moves) and a higher pitch
    (the treble's share against the bass) ring a finer figure; deep, quiet
    sound rings a simple one."""
    i = int(round(np.clip(energy, 0.0, 1.0) * 3 + np.clip(pitch, 0.0, 1.0) * 5))
    return PAIRS[min(max(i, 0), len(PAIRS) - 1)]


class FigureFade:
    """The plate's figure: the one showing, the one fading in, and how far
    the fade has gone. A new target is taken only once the last fade is
    done and the figure has held for `hold_s` seconds, so it changes at most
    once per `fade_s` + `hold_s` seconds, every change is a crossfade, and
    the sand has time to gather into each figure."""

    def __init__(self, pair=PAIRS[0], fade_s=SAND["fade_s"],
                 hold_s=SAND["hold_s"]):
        self.cur = self.nxt = tuple(pair)
        self.t = 1.0
        self.held = hold_s
        self.fade_s, self.hold_s = fade_s, hold_s

    def step(self, target, dt):
        target = tuple(target)
        dt = max(float(dt), 0.0)
        if self.t >= 1.0:
            self.cur = self.nxt
            self.held += dt
            if target != self.cur and self.held >= self.hold_s:
                self.nxt, self.t, self.held = target, 0.0, 0.0
        if self.t < 1.0:
            self.t = min(1.0, self.t + dt / self.fade_s)
        return self.cur, self.nxt, self._ease(self.t)

    @staticmethod
    def _ease(t):
        return t * t * (3.0 - 2.0 * t)


def landing_density(w, h, pair=PAIRS[0]):
    """The sand at rest before anything has touched it: gathered on the
    figure's nodal lines with a little left between them, centred on the
    frame, mean exactly 1 a cell. float32 (h, w)."""
    a = chladni(pair[0], pair[1], w, h)
    lines = np.exp(-(a / np.float32(SAND["landing_width"])) ** 2)
    d = np.float32(SAND["landing_floor"]) + lines
    return (d * np.float32(w * h / float(d.sum(dtype=np.float64)))).astype(np.float32)


# ----- the flux step ------------------------------------------------------

def flux_step(d, V, ux, uy, diff, gain=SAND["gain"], cap=SAND["cap"],
              budget=SAND["budget"]):
    """One mass-conserving substep of the density `d` (float32 (h, w)).

    Across each face between two neighbours the sand moves downhill in `V`
    (gain x the potential drop) plus the face's share of the push (ux, uy:
    cells a substep, x right, y down), upwind: it is taken from the cell it
    leaves. `diff` (per cell, a share a face) exchanges sand both ways. A
    cell that would give away more than `budget` of itself in one substep
    gives proportionally less on every face, so no cell goes negative. Each
    face's net flux is taken from one cell and added to the other, and the
    frame's edges have no face, so the total is unchanged."""
    dfx = 0.5 * (diff[:, :-1] + diff[:, 1:])
    dfy = 0.5 * (diff[:-1, :] + diff[1:, :])
    wx = gain * (V[:, :-1] - V[:, 1:]) + 0.5 * (ux[:, :-1] + ux[:, 1:])
    wy = gain * (V[:-1, :] - V[1:, :]) + 0.5 * (uy[:-1, :] + uy[1:, :])
    np.clip(wx, -cap, cap, out=wx)
    np.clip(wy, -cap, cap, out=wy)
    ax = np.maximum(wx, 0.0) + dfx         # out of the left cell
    bx = np.maximum(-wx, 0.0) + dfx        # out of the right cell
    ay = np.maximum(wy, 0.0) + dfy         # out of the upper cell
    by = np.maximum(-wy, 0.0) + dfy        # out of the lower cell
    out = np.zeros_like(d)
    out[:, :-1] += ax
    out[:, 1:] += bx
    out[:-1, :] += ay
    out[1:, :] += by
    scale = np.minimum(1.0, budget / np.maximum(out, 1e-6)).astype(np.float32)
    ds = d * scale
    fx = ds[:, :-1] * ax - ds[:, 1:] * bx
    fy = ds[:-1, :] * ay - ds[1:, :] * by
    nd = d.copy()
    nd[:, :-1] -= fx
    nd[:, 1:] += fx
    nd[:-1, :] -= fy
    nd[1:, :] += fy
    return nd


def level_step(d, body, rate, reach):
    """Inside a still body the sand settles level: each cell moves `rate`
    x body of the way toward the body's local mean density (a Gaussian
    neighbourhood of sigma `reach` cells). What is taken is given back
    inside the body in proportion, so the total is unchanged."""
    a = body * np.float32(rate)
    taken = d * a
    tot = float(taken.sum(dtype=np.float64))
    if tot <= 0.0:
        return d
    sigma = max(1.0, float(reach))
    num = wide_blur(d * body, sigma)
    den = wide_blur(body, sigma)
    local = num / np.maximum(den, np.float32(1e-4))
    given = a * local
    gsum = float(given.sum(dtype=np.float64))
    if gsum <= 0.0:
        return d
    return d - taken + given * np.float32(tot / gsum)


# ----- the body and the hands ---------------------------------------------

def body_field(body, w, h, skirt=SAND["skirt"], core=SAND["core"]):
    """Where a body pulls sand: (inside, reach), both float32 (h, w) in
    0..1. `inside` is the body at the grid. `reach` is the basin: inside
    the body it is the body softened by `core` (a share of the grid height),
    so it deepens toward the middle of each limb and the sand runs off the
    rim into the body; outside it is a wide skirt (`skirt`) that slopes down
    into the body, so sand from about two skirt widths away slides in. A
    small speck of body makes a small, shallow skirt."""
    inside = cv2.resize(np.clip(body, 0.0, 1.0).astype(np.float32), (w, h),
                        interpolation=cv2.INTER_LINEAR)
    soft = wide_blur(inside, max(0.5, core * h))
    wide = wide_blur(inside, max(1.0, skirt * h))
    reach = np.maximum(soft, wide * np.float32(0.9))
    return inside, reach


def edge_field(luma, w, h, floor=SAND["edge_floor"]):
    """The picture's edges at the grid, 0..1: the luma's slope, scaled so a
    typical edge reads about 1 whatever the exposure. The scale never goes
    past 1 / `floor`, so a flat, noisy wall (whose slope is all sensor
    noise) stays near 0 instead of being boosted to full-depth grooves.
    float32 (h, w)."""
    g = np.asarray(luma, np.float32)
    if g.shape != (h, w):
        g = cv2.resize(g, (w, h), interpolation=cv2.INTER_LINEAR)
    g = cv2.GaussianBlur(g, (0, 0), 0.8)
    gx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)
    mag = cv2.magnitude(gx, gy)
    scale = 1.0 / max(4.0 * float(mag.mean()), float(floor))
    return np.clip(mag * np.float32(scale), 0.0, 1.0)


def hand_field(hs, w, h):
    """The hands' share of the potential: a pinch sinks a well under the
    pinch point (sand gathers there and follows it), an open palm raises a
    hill (sand slides off it). Zero with no hands. float32 (h, w)."""
    out = np.zeros((h, w), np.float32)
    if hs is None:
        return out
    ys = (np.arange(h, dtype=np.float32) + 0.5) / h
    xs = (np.arange(w, dtype=np.float32) + 0.5) / h       # heights, so round
    for hand in hs:
        if not getattr(hand, "on", False) or hand.span <= 0.0:
            continue
        hx, hy = hand.x * w / h, hand.y
        dx2 = (xs - hx) ** 2
        dy2 = (ys - hy) ** 2
        r2 = dy2[:, None] + dx2[None, :]
        pinch = float(np.clip(hand.pinch, 0.0, 1.0))
        presence = float(np.clip(hand.span / 0.25, 0.0, 1.0))
        if pinch > 0.0:
            rr = SAND["pinch_r"] ** 2
            out -= (SAND["pinch_depth"] * pinch * presence) * np.exp(-r2 / (2 * rr))
        palm = 1.0 - pinch
        if palm > 0.0:
            rr = (SAND["palm_r"] * hand.span) ** 2 + 1e-6
            out += (SAND["palm_height"] * palm * presence) * np.exp(-r2 / (2 * rr))
    return out


def motion_drive(energy, matte=None, near=SAND["near"],
                 full=SAND["motion_full"]):
    """How hard the performer's motion rings the plate: (level, map).

    `level` (0..1) is the flow unit's energy inside the matte (the whole
    frame with no matte), over `full`, on a square-root curve so a gentle
    sway already rings it a little. `map` (float32, the energy's size) is
    that level near the performer, falling off over about `near` of the
    frame height around the matte, so the figure forms around the body
    that drives it."""
    e = np.clip(np.asarray(energy, np.float32), 0.0, 1.0)
    fh, fw = e.shape
    if matte is None:
        level = float(e.mean())
        lv = math.sqrt(min(1.0, level / full))
        return lv, np.full((fh, fw), lv, np.float32)
    m = cv2.resize(np.clip(matte, 0.0, 1.0).astype(np.float32), (fw, fh),
                   interpolation=cv2.INTER_AREA)
    area = float(m.sum())
    if area < 1.0:
        return 0.0, np.zeros((fh, fw), np.float32)
    level = float((e * m).sum()) / area
    lv = math.sqrt(min(1.0, level / full))
    wide = wide_blur(m, max(1.0, near * fh))
    peak = float(wide.max())
    reach = np.clip(wide / (0.5 * peak), 0.0, 1.0) if peak > 1e-6 else wide
    return lv, (reach * np.float32(lv)).astype(np.float32)


# ----- the paper ----------------------------------------------------------

def paper_step(amount, on, dt, fade=SAND["paper_fade"]):
    """What the paper shows (0..1), one frame on: toward `on` at 1 / fade per
    second, so a flip is a fade, never a cut."""
    d = max(float(dt), 0.0) / max(fade, 1e-6)
    return min(amount + d, 1.0) if on else max(amount - d, 0.0)


# ----- the engine ---------------------------------------------------------

class SandField:
    """The sand, its plate and its clocks. Deterministic: the same inputs
    give the same density, frame after frame.

        sand = SandField()
        sand.step(dt, energy=..., charge=..., flow=..., drive=..., pair=...)
        sand.d        # float32 (h, w), mean 1 (landing_density at the start)
    """

    def __init__(self, grid=SAND["grid"]):
        self.w, self.h = int(grid[0]), int(grid[1])
        self.reset()

    def reset(self):
        self.d = landing_density(self.w, self.h)
        self.fade = FigureFade()
        self.drive = np.float32(0.0)
        self.phase = 0.0
        self.V = np.zeros((self.h, self.w), np.float32)
        self.luma_avg = None
        self.origin = (0.0, 0.0)

    def total(self):
        return float(self.d.sum(dtype=np.float64))

    def follow(self, matte, dt):
        """Ease the plate's origin toward the matte's centre (plate units).
        A matte with almost nothing in it leaves the origin where it was."""
        mt = np.asarray(matte, np.float32)
        tot = float(mt.sum(dtype=np.float64))
        mh, mw = mt.shape
        if tot <= SAND["follow_min"] * mw * mh:
            return
        cx = float((mt.sum(axis=0) * (np.arange(mw) + 0.5)).sum()) / (tot * mw)
        cy = float((mt.sum(axis=1) * (np.arange(mh) + 0.5)).sum()) / (tot * mh)
        aspect = self.w / float(self.h)
        tx, ty = (2.0 * cx - 1.0) * aspect, 2.0 * cy - 1.0
        tau = SAND["follow_tau"]
        k = 1.0 - math.exp(-dt / tau) if tau > 0 else 1.0
        ox, oy = self.origin
        self.origin = (ox + (tx - ox) * k, oy + (ty - oy) * k)

    def plate(self):
        """The plate's figure this frame: the fade between the showing figure
        and the next one, 0..1 (before the drive)."""
        cur, nxt, t = self.fade.cur, self.fade.nxt, self.fade._ease(self.fade.t)
        off = drift_offset(self.phase)
        a = chladni(cur[0], cur[1], self.w, self.h, off, self.origin)
        if t <= 0.0 or nxt == cur:
            return a
        b = chladni(nxt[0], nxt[1], self.w, self.h, off, self.origin)
        return a + (b - a) * np.float32(t)

    def step(self, dt, energy=None, charge=None, flow=None, drive=0.0,
             pair=None, ring=0.6, sound=0.0, hands_v=None, matte=None,
             luma=None):
        """Advance one frame.

        energy, charge: the flow unit's fields (any size, 0..1) or None.
        matte: the mode's matte (any size, 0..1) or None. With it, a moving
        body (the energy) holds a shallow basin (SAND["moving_body"]), a
        still one (the charge) a full one, and a part that does neither
        none; without it the charge alone is the body.
        flow: the flow unit's flow (uv per second, (h, w, 2)) or None.
        drive: how hard the plate is driven this frame, 0..1 (sound or
        motion): one number for the whole plate, or a map (any size) when
        it rings harder near the performer; eased by SAND["drive_tau"].
        pair: the figure the drive asks for (None keeps the current one).
        ring: the plate's pull against the body's (0 body only, 1 plate only).
        sound: the sound level, 0..1 (slides the plate slowly).
        hands_v: the hands' potential (hand_field) or None.
        luma: the camera's luma (any size, 0..1) or None. Inside a still
        body the edges of a held copy of it (SAND["portrait_band"]) are
        shallow grooves, so the sand inside draws the body's own features
        (a face, the folds of a sleeve) and sensor noise does not redraw
        them."""
        dt = max(float(dt), 0.0)
        w, h = self.w, self.h
        tau = SAND["drive_tau"]
        k = np.float32(1.0 - math.exp(-dt / tau) if tau > 0 else 1.0)
        want = np.clip(np.asarray(drive, np.float32), 0.0, 1.0)
        if want.ndim == 2 and want.shape != (h, w):
            want = cv2.resize(want, (w, h), interpolation=cv2.INTER_LINEAR)
        self.drive = self.drive + (want - self.drive) * k
        if pair is not None:
            self.fade.step(pair, dt)
        if sound > 0.0:
            self.phase += SAND["drift"] * float(min(sound, 1.0)) * dt
        if matte is not None:
            self.follow(np.clip(matte, 0.0, 1.0), dt)

        ring = float(np.clip(ring, 0.0, 1.0))
        calm = None
        if charge is not None:
            body = np.clip(charge, 0.0, 1.0).astype(np.float32)
            if matte is not None:
                m = cv2.resize(np.clip(matte, 0.0, 1.0).astype(np.float32),
                               (body.shape[1], body.shape[0]),
                               interpolation=cv2.INTER_AREA)
                base = np.float32(SAND["moving_body"])
                if energy is not None:
                    e = cv2.resize(np.asarray(energy, np.float32),
                                   (body.shape[1], body.shape[0]),
                                   interpolation=cv2.INTER_LINEAR)
                    act = np.clip(e * np.float32(1.0 / SAND["moving_full"]),
                                  0.0, 1.0)
                else:
                    act = np.zeros_like(body)
                body = m * np.maximum(base * act, body)
                calm = cv2.resize(m, (w, h), interpolation=cv2.INTER_LINEAR)
            inside, reach = body_field(body, w, h)
            if calm is None:
                calm = inside
        else:
            reach = np.zeros((h, w), np.float32)
        plate = self.plate() * self.drive
        if calm is not None:
            # a body on the plate damps it: no figure forms inside the body
            plate = plate * (np.float32(1.0) - np.float32(SAND["calm_inside"]) * calm)
        V = (np.float32(ring) * plate
             + np.float32((1.0 - ring) * SAND["body_depth"])
             * (np.float32(1.0) - reach))
        if luma is not None:
            g = cv2.resize(np.asarray(luma, np.float32), (w, h),
                           interpolation=cv2.INTER_AREA)
            if self.luma_avg is None:
                self.luma_avg = cv2.GaussianBlur(g, (0, 0), 1.0)
            else:
                pt, band = SAND["portrait_tau"], np.float32(SAND["portrait_band"])
                kl = np.float32(1.0 - math.exp(-dt / pt) if pt > 0 else 1.0)
                diff = g - self.luma_avg
                past = diff - np.clip(diff, -band, band)
                self.luma_avg = self.luma_avg + past * kl
        if self.luma_avg is not None and charge is not None:
            V = V - np.float32((1.0 - ring) * SAND["body_depth"]
                               * SAND["portrait"]) * inside \
                * edge_field(self.luma_avg, w, h)
        if hands_v is not None:
            V = V + hands_v
        self.V = V.astype(np.float32)

        n = max(1, int(SAND["substeps"]))
        if flow is not None:
            f = cv2.resize(flow.astype(np.float32), (w, h),
                           interpolation=cv2.INTER_LINEAR)
            s = np.float32(SAND["push"] * dt / n)
            ux = f[..., 0] * np.float32(w) * s
            uy = f[..., 1] * np.float32(h) * s
        else:
            ux = uy = np.zeros((h, w), np.float32)
        touched = np.maximum(reach, self.drive)
        if energy is not None:
            e = cv2.resize(np.clip(energy, 0.0, 1.0).astype(np.float32), (w, h),
                           interpolation=cv2.INTER_LINEAR)
            touched = np.maximum(touched, e)
        diff = np.float32(SAND["settle"]) * np.clip(touched, 0.0, 1.0)
        if energy is not None:
            diff += np.float32(SAND["shake"]) * e
        for _ in range(n):
            self.d = flux_step(self.d, self.V, ux, uy, diff)
        if charge is not None:
            self.d = level_step(self.d, inside, SAND["level"] * min(dt * 30.0, 1.0),
                                SAND["level_reach"] * h)
        return self.d


# ----- rendering ----------------------------------------------------------

def fold_density(d, fold, side):
    """Mirror the density about the grid's centre: 2 folds left and right,
    4 also top and bottom. `side` (sx, sy) is the source half for each axis
    (-1 the left or top half, +1 the right or bottom), the side the
    performer is on."""
    if fold not in (2, 4):
        return d
    h, w = d.shape
    out = d.copy()
    hw = w // 2
    if side[0] < 0:
        out[:, w - hw:] = out[:, :hw][:, ::-1]
    else:
        out[:, :hw] = out[:, w - hw:][:, ::-1]
    if fold == 4:
        hh = h // 2
        if side[1] < 0:
            out[h - hh:, :] = out[:hh, :][::-1, :]
        else:
            out[:hh, :] = out[h - hh:, :][::-1, :]
    return out


def canvas_size(res, grain):
    """The grain canvas for an output `res` (w, h) and Grain `grain` (grain
    size in pixels at 720 rows): never taller than the output or CANVAS_H."""
    w, h = int(res[0]), int(res[1])
    ch = max(8, int(round(min(h, CANVAS_H) / max(float(grain), 1.0))))
    ch = min(ch, h)
    cw = max(8, int(round(ch * w / h)))
    return cw, ch


def render(d, res, grain=1.5, ink=(236, 232, 222), ground=(6, 6, 8),
           paper=0.0, paper_ink=(22, 20, 24), paper_ground=(236, 230, 214),
           rake=SAND["rake"], fill=SAND["fill"]):
    """The sand as an RGB uint8 picture at `res` (w, h).

    A grain sits wherever the static blue noise is under the density times
    `fill`; the raking light from the density's slope lights one side of a
    pile and shades the other. `paper` (0..1) fades from `ink` on `ground`
    to `paper_ink` on `paper_ground`."""
    w, h = int(res[0]), int(res[1])
    cw, ch = canvas_size(res, grain)
    soft = cv2.GaussianBlur(d, (0, 0), 1.2)
    gx = cv2.Sobel(soft, cv2.CV_32F, 1, 0, ksize=3) * 0.125
    gy = cv2.Sobel(soft, cv2.CV_32F, 0, 1, ksize=3) * 0.125
    lx, ly = SAND["light"]
    lit = 1.0 - np.float32(rake) * (gx * np.float32(lx) + gy * np.float32(ly))
    np.clip(lit, 0.35, 1.5, out=lit)
    # (at the paper end, 2 - lit: 0.5..1.65; SHADE_MAX clips the top)
    dd = cv2.resize(d, (cw, ch), interpolation=cv2.INTER_LINEAR)
    ll = cv2.resize(lit, (cw, ch), interpolation=cv2.INTER_LINEAR)
    grains = (noise_plane(cw, ch) < dd * np.float32(fill)).astype(np.float32)

    p = float(np.clip(paper, 0.0, 1.0))
    ink_c = (1.0 - p) * np.asarray(ink, np.float64) \
        + p * np.asarray(paper_ink, np.float64)
    gnd_c = (1.0 - p) * np.asarray(ground, np.float64) \
        + p * np.asarray(paper_ground, np.float64)
    # on black the light brightens a grain; on paper it darkens the ink
    # where the light falls away (so relief reads both ways), blended
    # through the paper's fade so nothing switches mid-fade
    shade = ll * np.float32(1.0 - 2.0 * p) + np.float32(2.0 * p)
    # each grain's ink amount (0..SHADE_MAX) as one byte, then a colour
    # table: one lookup per pixel instead of float maths on three channels
    q = cv2.convertScaleAbs(grains * shade, alpha=255.0 / SHADE_MAX)
    k = np.arange(256, dtype=np.float64)[:, None] * (SHADE_MAX / 255.0)
    lut = np.clip(gnd_c[None, :] + (ink_c - gnd_c)[None, :] * k, 0.0, 255.0)
    pic = cv2.LUT(cv2.merge([q, q, q]), lut.astype(np.uint8)[:, None, :])
    if (cw, ch) == (w, h):
        return pic
    interp = cv2.INTER_NEAREST if ch < h else cv2.INTER_AREA
    return cv2.resize(pic, (w, h), interpolation=interp)
