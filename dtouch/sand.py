"""Sand: grains on a vibrating plate. The numpy core of the Sand mode.

The picture is one density field of sand on a working grid (SAND["grid"],
640x360). Each frame the sand flows downhill in a potential field and is
pushed along the performer's motion. The constants are tuned at BASE_H
rows; a finer grid takes more, smaller substeps (substeps_for), so the sand
moves as fast and settles into the same shapes at any grid, and a finer one
only draws them crisper. Nothing is created or destroyed: the flux step
moves sand only across the face between two neighbouring cells, taken from
one and given to the other, and the frame's edges pass none; the level step
inside a body gives back exactly what it takes. The total stays what it
started as.

The potential has three parts:

- the plate. A Chladni figure: on the square plate (as wide as the frame)
  |cos(n pi x) cos(m pi y) +/- cos(m pi x) cos(n pi y)|, the classic sand
  figures; on the round plate |J_n(r) cos(n theta)|, rings and spokes. The
  plate is centred on the performer (the matte's centre, eased), so the
  figure is symmetric about them and follows them. It only rings while
  something drives it: the sound (Sound react) or the performer's own
  motion. A silent, empty room has no plate, so nothing moves. Sand runs
  down the figure's slope onto its nodal lines, so it leaves the
  antinodes and rests on the nodes, as it does on a real plate. The figure
  follows the music's pitch (the audio's spectral centroid, against the
  range the music has used lately: PitchRange) and how hard the performer
  moves, or with no sound the motion alone; louder draws sharper lines. A new figure fades in over SAND["fade_s"] seconds, so the
  sand flows from the old lines to the new ones, never a cut.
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
under the local density, on a canvas of Grain output pixels a grain (1 is
a grain a pixel at 720p and 1080p, GRAIN_MAX coarse gravel). The noise
never changes from frame to frame, so a grain only appears or goes where
the sand really moved, except on a ringing plate, where the stray grains
near the lines dance (a moving copy of the noise, the density unchanged).
A raking light from the density's slope gives the piles relief, each grain
has its own static brightness under the brightest the colour can draw, so
a deep pile still shows its grains on its lit side too, and a grain a few
pixels across is drawn as an oval pebble, the rows of them staggered, with
a second layer of pebbles in the gaps where the gravel lies deep.

Clean-room from the physics (Chladni's nodal figures) and public
descriptions of the TouchDesigner technique; no code or tables were copied.
"""
from __future__ import annotations

import math
import os
from collections import OrderedDict

import cv2
import numpy as np

SAND = {
    # working grid of the density field (cells). The flux step runs here.
    # The constants below are tuned at BASE_H rows; a finer grid takes more,
    # smaller substeps (SandField.substeps), so the sand moves the same
    "grid": (640, 360),
    # flux substeps a frame at BASE_H rows (each moves sand at most about
    # one cell)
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
    # is about 0.4 to 0.6 (luma 0..1, per row at BASE_H); a flat wall's noise is
    # a tenth of that, so it is never scaled up past 1 / edge_floor
    "edge_floor": 0.2,
    # how much of the plate a still body flattens inside itself
    "calm_inside": 1.0,
    # motion rings the plate in a disc about the performer: full out to the
    # body's reach plus `near`, fading over a further `fall` (shares of the
    # height) down to `far` of the level, which rings the rest of the
    # plate. So the figure ripples out from the body, and the far side
    # settles on the same figure more slowly instead of keeping soft
    # remnants of earlier ones (below the plate's settle_drive the lines'
    # width does not depend on the drive, only how fast they form)
    "near": 0.1,
    "fall": 0.35,
    "far": 0.15,
    # the plate's origin eases to the matte's centre over this long (s), so
    # the figure radiates from the performer and follows them; a matte
    # under `follow_min` of the frame leaves it where it was
    "follow_tau": 1.0,
    "follow_min": 0.002,
    # plate drive from motion: mean flow energy in the matte that rings it fully
    "motion_full": 0.30,
    # plate drive easing (s): how fast the plate starts ringing, and how
    # long it rings on once the drive stops (a struck plate sustains), so a
    # figure has time to finish forming after a move
    "drive_tau": 0.25,
    "release_tau": 1.0,
    # a ringing plate shakes its sand loose: this much diffusion a face, a
    # substep, wherever it rings (full from `settle_drive` up). The
    # figure's pull goes with the drive and this does not, so a nodal
    # line is about plate_settle / pull wide: louder is sharper
    "plate_settle": 0.15,
    "settle_drive": 0.3,
    # the stray grains still dancing on the antinodes (drawn, not moved):
    # none under `dance_from` of the plate's shake, all over `dance_full`
    "dance_from": 0.02,
    "dance_full": 0.2,
    # a new figure fades in over this many seconds, and then holds at least
    # this long before the next may start
    "fade_s": 1.5,
    "hold_s": 2.0,
    # the music's pitch (the audio's spectral centroid, PitchRange): eased
    # over `pitch_tau` s, then read against the range it has used over
    # about the last `pitch_memory` s, never narrower than `pitch_span`
    # (about two thirds of an octave), so a verse, a chorus and a breakdown
    # land on different figures. It only moves while the sound is over
    # `pitch_gate` loud. With sound, the pitch sets `pitch_share` of the
    # rung and the performer's motion the rest
    "pitch_tau": 0.5,
    "pitch_memory": 10.0,
    "pitch_span": 0.08,
    "pitch_gate": 0.05,
    "pitch_share": 0.7,
    # with sound on, the sound is the plate's drive: the performer's motion
    # rings it at only `sound_motion` of its own strength, so the music,
    # not the dance, draws the figure, and a quiet stretch lets it settle.
    # The louder the sound the more the plate outweighs the body's basin:
    # the ring rises toward 1 by `sound_ring` of the loudness
    "sound_motion": 0.3,
    "sound_ring": 0.8,
    # a beat kicks the sand: a jump in loudness over its own easing (over
    # `kick_slow` s) of `kick_rise` is a full kick, which dies over
    # `kick_decay` s. A kick throws the sand off the lines: the figure's
    # pull turns over by `kick_lift` of the kick (past 1 the lines push sand
    # away), it shakes loose everywhere (`kick_settle` of diffusion a face,
    # a substep) and `kick_dance` of the grains jump, so the figure bursts
    # on the beat and draws itself again between them
    "kick_slow": 0.15,
    "kick_rise": 0.25,
    "kick_decay": 0.25,
    "kick_settle": 0.2,
    "kick_dance": 0.3,
    "kick_lift": 1.5,
    # the landing: the sand starts already gathered on PAIRS[LANDING]'s nodal
    # lines (the plate not ringing), so an empty room shows a quiet figure.
    # The lines' width (in plate amplitude) and the sand left between them
    # (against the lines' peak, before the total is set to one a cell)
    "landing_width": 0.09,
    "landing_floor": 0.3,
    # grain share of a level field (density 1)
    "fill": 0.22,
    # each grain's own brightness: a static spread from its shade down to
    # `sparkle` under it, most grains near the top and a few darker ones
    # among them. It only darkens, so it holds where the colour table clips
    # the brightest sand (the lit side of a deep pile), and a pile deep
    # enough to fill every pixel still reads as grains, never as a flat
    # sheet
    "sparkle": 0.3,
    # gravel: a grain from `pebble_from` output pixels across is drawn as a
    # pebble, lit on the light's side and dark at its rim, fully so from
    # `pebble_full` pixels
    "pebble_from": 1.5,
    "pebble_full": 4.0,
    # each pebble lies loose in its canvas cell: its centre up to
    # `pebble_jitter` of the cell's half-width off the middle, its long
    # radius `pebble_r` of the half-width (never past the cell's edge) and
    # its short one `pebble_squash` of the long, at any angle. Each row of
    # cells slides sideways by its own part of a cell (_layout), so the
    # gravel packs like stones, not in a grid
    "pebble_jitter": 0.3,
    "pebble_r": (0.8, 1.0),
    "pebble_squash": (0.75, 1.0),
    # deep gravel packs: where the sand is over one grain a cell a second
    # layer of pebbles shows in the gaps, with sand between them, up to
    # `pack_fill` of the pile's ink from `pack_full` grains a cell; the
    # sand between the back pebbles carries `pack_floor` of that
    "pack_fill": 1.0,
    "pack_full": 1.5,
    "pack_floor": 0.65,
    # raking light: strength, direction (x right, y down), and how far the
    # density is softened before its slope lights it (cells at BASE_H)
    "rake": 2.4,
    "light": (-0.6, -0.8),
    "rake_soft": 1.2,
    # paper: a flip fades over `paper_fade` s, at most once per `paper_gap`.
    # dark grains on light paper read fainter than light ones on black, so
    # on paper a grain is at least `paper_grain` output pixels across
    # (faded in with the paper): the same share of the page is sand, in
    # dots big enough to read
    "paper_grain": 1.5,
    "paper_fade": 0.3,
    "paper_gap": 0.5,
    # hands: a pinch well and an open-palm hill (depth, radius in heights)
    "pinch_depth": 0.8,
    "pinch_r": 0.05,
    "palm_height": 0.6,
    "palm_r": 0.9,
}

# The plate's shapes. A square plate rings the classic Chladni figures
# (sums of cos(n pi x) cos(m pi y)); a round one rings Bessel modes (rings
# and spokes).
PLATES = ("square", "round")

# The square plate's figures, lowest pitch first: a real plate rings a
# higher mode at a higher frequency, about as n^2 + m^2. Each is (n, m),
# n < m; |f(n, m)| is the same figure as |f(m, n)|. Chosen by eye from a
# contact sheet of the classic figures with a body in the middle: each
# reads as its own figure at 16:9, none is a plain grid or a bulging
# checkerboard (as (5, 6) and (6, 7) are), and none piles sand into a blob.
PAIRS = ((1, 2), (2, 3), (1, 4), (3, 4), (2, 5), (4, 5), (2, 7), (3, 8))

# The rung an untouched plate shows: the sand starts gathered on it, so an
# empty room shows a quiet classic figure. Its lines are fine enough that a
# body standing anywhere draws sand from near it, not from one big line.
LANDING = 4

# Each square figure's form: the sign that joins the two cosine products.
# +1 (the symmetric form) has an antinode at the centre; -1 (the
# antisymmetric form) a nodal X through it. Both keep the square plate's
# full symmetry: mirror left to right, top to bottom, and across both
# diagonals. The forms alternate up the ladder: two neighbours of one form
# share the big diamond's lines, so a change of figure would leave the
# strongest lines where they were.
FORMS = {
    (1, 2): 1, (2, 3): -1, (1, 4): 1, (3, 4): -1, (2, 5): 1,
    (4, 5): -1, (2, 7): 1, (3, 8): -1,
}

# The round plate's figures, lowest pitch first, one for each square one
# (the same rung of the ladder): (n, k) is n nodal diameters and the k-th
# zero of the Bessel function J_n on the plate's rim, so k - 1 nodal
# circles inside it (k with n = 0). Ordered by that zero, which sets the
# frequency.
ROUND = ((2, 1), (0, 2), (3, 1), (4, 1), (2, 2), (3, 2), (4, 2), (2, 3))

# The grid height SAND's constants are tuned at: a substep, a face's
# diffusion and the raking light's slope are all per cell of this grid.
BASE_H = 180

# The brightest a lit grain gets, as a multiple of its ink colour.
SHADE_MAX = 1.6

# Grain is a grain's size in output pixels: the grain canvas is the
# output's height (never more than CANVAS_H) over Grain, so Grain 1 is one
# pixel at 720p and at 1080p, and on a taller output the canvas stops at
# CANVAS_H rows, which bounds the cost. GRAIN_MAX is coarse gravel.
CANVAS_H = 1080
GRAIN_MAX = 8.0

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


def noise_plane(w, h, turned=False, rolled=False):
    """The blue-noise tile repeated over a w x h canvas. Static: the same
    canvas always gets the same plane (kept, so it is built once).
    `turned` uses the tile transposed and `rolled` the tile shifted by half
    its size or so: two more blue noises that do not line up with the
    first or with each other."""
    key = (int(w), int(h), bool(turned), bool(rolled))
    plane = _PLANES.get(key)
    if plane is None:
        t = blue_noise().T if turned else blue_noise()
        if rolled:
            t = np.roll(t, (23, 41), axis=(0, 1))
        th, tw = t.shape
        reps = (h // th + 1, w // tw + 1)
        plane = np.ascontiguousarray(np.tile(t, reps)[:h, :w])
        plane.setflags(write=False)
        if len(_PLANES) > 12:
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


def chladni(n, m, w, h, origin=(0.0, 0.0)):
    """The square plate's figure (n, m) on a w x h grid, 0 on the nodal
    lines and 1 at the strongest antinodes, in its form (FORMS). The plate
    is centred on `origin` (plate units, as plate_axes) and is as wide as
    the frame, so a centred figure fills the frame once, cropped top and
    bottom, never tiled. float32 (h, w). Separable, so cheap."""
    sign = FORMS.get((n, m), 1)
    xs, ys = plate_axes(w, h, (-origin[0], -origin[1]))
    k = np.pi * h / float(w)              # the plate is the frame's width
    px, py = xs * k, ys * k
    c32 = lambda v: np.cos(v).astype(np.float32)
    f = np.outer(c32(m * py), c32(n * px))
    f += np.float32(sign) * np.outer(c32(n * py), c32(m * px))
    np.abs(f, out=f)
    f *= np.float32(0.5)
    return f


def bessel_j(n, x):
    """The Bessel function J_n(x) of a float array, from its integral
    (1/pi) times the integral over 0..pi of cos(n t - x sin t), by the
    trapezoid rule on 129 points: within 1e-6 for x under 40."""
    t = np.linspace(0.0, np.pi, 129)
    x = np.asarray(x, np.float64)
    v = np.cos(n * t[None, :] - x.reshape(-1, 1) * np.sin(t)[None, :])
    wts = np.full(t.shape, t[1] - t[0])
    wts[0] = wts[-1] = 0.5 * (t[1] - t[0])
    return ((v * wts[None, :]).sum(axis=1) / np.pi).reshape(x.shape)


_ZEROS = {}


def bessel_zero(n, k):
    """The k-th positive zero of J_n (k from 1), by bracketing on a fine
    grid and bisection. Kept once found."""
    key = (int(n), int(k))
    z = _ZEROS.get(key)
    if z is None:
        xs = np.linspace(max(0.5, n * 0.9), n + 4.0 * k + 8.0, 4000)
        j = bessel_j(n, xs)
        idx = np.nonzero(np.sign(j[:-1]) * np.sign(j[1:]) < 0)[0]
        a, b = float(xs[idx[k - 1]]), float(xs[idx[k - 1] + 1])
        for _ in range(40):
            mid = 0.5 * (a + b)
            if np.sign(bessel_j(n, np.array([a]))[0]) == np.sign(
                    bessel_j(n, np.array([mid]))[0]):
                a = mid
            else:
                b = mid
        z = _ZEROS[key] = 0.5 * (a + b)
    return z


# The round plate's rim, in plate units (the frame is 2 tall): the k-th
# nodal circle sits here, and the figure's rings carry on outward to the
# frame's corners, fainter, as ripples.
ROUND_RIM = 1.0

_RADIAL = {}


def _radial(n, k):
    """J_n of the radius, sampled out past the frame's corners, scaled so
    its k-th zero sits on the rim and its peak inside the rim is 1. Kept:
    (radii, values) float32."""
    key = (int(n), int(k))
    got = _RADIAL.get(key)
    if got is None:
        z = bessel_zero(n, k)
        rr = np.linspace(0.0, 6.0, 3001)
        j = bessel_j(n, rr * z / ROUND_RIM)
        peak = float(np.abs(j[rr <= ROUND_RIM]).max())
        # past the rim J_n's swing dies as 1 / sqrt(r); lifting it back
        # keeps the outer rings as crisp as the inner ones
        j = j * np.sqrt(np.maximum(rr / ROUND_RIM, 1.0))
        got = _RADIAL[key] = (rr.astype(np.float32),
                              (j / peak).astype(np.float32))
    return got


def round_figure(n, k, w, h, origin=(0.0, 0.0)):
    """The round plate's figure (n, k), J_n(r) cos(n theta) on a w x h grid:
    0 on its n nodal diameters and its nodal circles, near 1 at its
    strongest antinodes, centred on `origin` (plate units). float32 (h, w).
    The rings carry on past the rim to the frame's corners."""
    xs, ys = plate_axes(w, h, (-origin[0], -origin[1]))
    x = xs.astype(np.float32)[None, :]
    y = ys.astype(np.float32)[:, None]
    r = np.sqrt(x * x + y * y)
    rr, jv = _radial(n, k)
    radial = np.interp(r.ravel(), rr, jv).reshape(r.shape).astype(np.float32)
    if n == 0:
        f = radial
    else:
        f = radial * np.cos(np.float32(n) * np.arctan2(y, x))
    return np.minimum(np.abs(f), np.float32(1.0)).astype(np.float32)


def figure(pair, w, h, origin=(0.0, 0.0), plate="square"):
    """The plate's figure for a rung of the ladder: the square figure
    `pair` (one of PAIRS), or on a round plate the round figure on the
    same rung. 0 on the nodal lines, 1 at the antinodes. float32 (h, w)."""
    if plate == "round":
        i = PAIRS.index(tuple(pair)) if tuple(pair) in PAIRS else 0
        n, k = ROUND[i]
        return round_figure(n, k, w, h, origin)
    return chladni(pair[0], pair[1], w, h, origin)


def centroid(bass, mid, treble):
    """Where the sound's weight sits across the three bands, 0 (all bass)
    to 1 (all treble): the spectral centroid, coarse. Silence is 0.5."""
    tot = float(bass) + float(mid) + float(treble)
    if tot <= 1e-6:
        return 0.5
    return float(np.clip((0.5 * float(mid) + float(treble)) / tot, 0.0, 1.0))


class PitchRange:
    """The music's pitch as a place on the ladder, 0..1: the audio's
    spectral centroid, eased over SAND["pitch_tau"] s, against the range it
    has used lately. The range's ends jump out to meet a new low or high
    and relax back toward the pitch over SAND["pitch_memory"] s; it is
    never narrower than SAND["pitch_span"], so one held note sits in the
    middle and does not wander. A quiet moment (under SAND["pitch_gate"])
    holds the last place. Starts in the middle (0.5)."""

    def __init__(self):
        self.c = self.lo = self.hi = None
        self.pos = 0.5

    def step(self, centroid, loud, dt):
        dt = max(float(dt), 0.0)
        if float(loud) < SAND["pitch_gate"]:
            return self.pos
        c = float(np.clip(centroid, 0.0, 1.0))
        if self.c is None:
            self.c = self.lo = self.hi = c
        else:
            k = 1.0 - math.exp(-dt / SAND["pitch_tau"])
            km = 1.0 - math.exp(-dt / SAND["pitch_memory"])
            self.c += (c - self.c) * k
            self.lo = self.c if self.c < self.lo else self.lo + (self.c - self.lo) * km
            self.hi = self.c if self.c > self.hi else self.hi + (self.c - self.hi) * km
        mid = 0.5 * (self.lo + self.hi)
        half = max(0.5 * (self.hi - self.lo), 0.5 * SAND["pitch_span"])
        self.pos = float(np.clip((self.c - mid + half) / (2.0 * half), 0.0, 1.0))
        return self.pos


def ladder_pos(energy, pitch=None, share=SAND["pitch_share"]):
    """Where on the ladder of figures (0 simplest, 1 finest) a drive asks
    to be. `energy` is how hard the performer moves (0..1). With no sound
    (pitch None) it picks the rung; with sound the pitch (0..1) picks
    `share` of it, as on a real plate, and the motion the rest, so a
    dancer still changes the figure while the music plays."""
    e = float(np.clip(energy, 0.0, 1.0))
    if pitch is None:
        return e
    p = float(np.clip(pitch, 0.0, 1.0))
    return float(np.clip(share * p + (1.0 - share) * e, 0.0, 1.0))


def sound_drive(motion, sound, share=SAND["sound_motion"]):
    """The plate's drive with sound on: the sound's drive (0..1), or the
    motion's (a number or a map) at `share` of its strength, whichever is
    more. Without sound (None) the motion drives it alone."""
    m = np.asarray(motion, np.float32)
    if sound is None:
        return m
    return np.maximum(m * np.float32(share), np.float32(sound))


def sound_ring(ring, amp, k=SAND["sound_ring"]):
    """The plate's pull against the body's while the sound is `amp` loud
    (0..1): `ring` in silence, rising toward 1 by `k` of the loudness."""
    r = float(np.clip(ring, 0.0, 1.0))
    a = float(np.clip(amp, 0.0, 1.0))
    return r + (1.0 - r) * k * a


class Kick:
    """A beat from the loudness alone: how far it jumps over its own
    easing, as a share of SAND["kick_rise"], held while it decays over
    SAND["kick_decay"]. 0 in steady sound or silence, 1 on a hard hit."""

    def __init__(self):
        self.slow = 0.0
        self.k = 0.0

    def step(self, amp, dt):
        a = float(np.clip(amp, 0.0, 1.0))
        dt = max(float(dt), 0.0)
        ts, td = SAND["kick_slow"], SAND["kick_decay"]
        hit = float(np.clip((a - self.slow) / SAND["kick_rise"], 0.0, 1.0))
        self.slow += (a - self.slow) * (1.0 - math.exp(-dt / ts) if ts > 0 else 1.0)
        self.k = max(self.k * (math.exp(-dt / td) if td > 0 else 0.0), hit)
        return self.k


def pick_pair(energy, pitch=None):
    """The figure a drive asks for, with no memory (Ladder adds one)."""
    i = int(round(ladder_pos(energy, pitch) * (len(PAIRS) - 1)))
    return PAIRS[min(max(i, 0), len(PAIRS) - 1)]


class Ladder:
    """The rung of the ladder of figures, with memory: the asked position
    eases over `tau` seconds and the rung moves only once the position is
    `band` of a rung past it, so an input wavering on the line between two
    figures keeps one of them."""

    def __init__(self, tau=0.4, band=0.7, rungs=len(PAIRS), start=LANDING):
        self.tau, self.band, self.rungs = tau, band, rungs
        self.i = int(start)
        self.x = self.i / float(max(rungs - 1, 1))

    def step(self, pos, dt):
        k = 1.0 - math.exp(-max(float(dt), 0.0) / self.tau) if self.tau > 0 else 1.0
        self.x += (float(np.clip(pos, 0.0, 1.0)) - self.x) * k
        f = self.x * (self.rungs - 1)
        if abs(f - self.i) > self.band:
            self.i = int(min(max(round(f), 0), self.rungs - 1))
        return self.i


class FigureFade:
    """The plate's figure: the one showing, the one fading in, and how far
    the fade has gone. A new target is taken only once the last fade is
    done and the figure has held for `hold_s` seconds, so it changes at most
    once per `fade_s` + `hold_s` seconds, every change is a crossfade, and
    the sand has time to gather into each figure."""

    def __init__(self, pair=None, fade_s=SAND["fade_s"],
                 hold_s=SAND["hold_s"]):
        self.cur = self.nxt = tuple(PAIRS[LANDING] if pair is None else pair)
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


def landing_density(w, h, pair=None, plate="square"):
    """The sand at rest before anything has touched it: gathered on the
    figure's nodal lines with a little left between them, centred on the
    frame, mean exactly 1 a cell. float32 (h, w)."""
    pair = PAIRS[LANDING] if pair is None else pair
    a = figure(pair, w, h, plate=plate)
    lines = np.exp(-(a / np.float32(SAND["landing_width"])) ** 2)
    d = np.float32(SAND["landing_floor"]) + lines
    return (d * np.float32(w * h / float(d.sum(dtype=np.float64)))).astype(np.float32)


# ----- the flux step ------------------------------------------------------

def flux_faces(V, ux, uy, diff, gain=SAND["gain"], cap=SAND["cap"],
               budget=SAND["budget"]):
    """The share of a cell's sand that crosses each face in one substep:
    (ax, bx, ay, by), what the left, right, upper and lower cell of each
    face gives across it. They depend only on the potential, the push and
    the diffusion, so a frame works them out once for all its substeps.

    Across each face the sand moves downhill in `V` (gain x the potential
    drop) plus the face's share of the push (ux, uy: cells a substep, x
    right, y down), upwind: it is taken from the cell it leaves. `diff`
    (per cell, a share a face) exchanges sand both ways. A cell that would
    give away more than `budget` of itself in one substep gives
    proportionally less on every face, so no cell goes negative."""
    half, zero = np.float32(0.5), np.float32(0.0)
    g, c = np.float32(gain), np.float32(cap)
    dfx = (diff[:, :-1] + diff[:, 1:]) * half
    dfy = (diff[:-1, :] + diff[1:, :]) * half
    wx = (V[:, :-1] - V[:, 1:]) * g + (ux[:, :-1] + ux[:, 1:]) * half
    wy = (V[:-1, :] - V[1:, :]) * g + (uy[:-1, :] + uy[1:, :]) * half
    for a in (wx, wy):
        np.minimum(a, c, out=a)
        np.maximum(a, -c, out=a)
    bx = np.maximum(-wx, zero) + dfx       # out of the right cell
    ax = np.maximum(wx, zero, out=wx)      # out of the left cell
    ax += dfx
    by = np.maximum(-wy, zero) + dfy       # out of the lower cell
    ay = np.maximum(wy, zero, out=wy)      # out of the upper cell
    ay += dfy
    out = np.zeros(V.shape, np.float32)
    out[:, :-1] += ax
    out[:, 1:] += bx
    out[:-1, :] += ay
    out[1:, :] += by
    scale = np.minimum(1.0, budget / np.maximum(out, 1e-6)).astype(np.float32)
    return (ax * scale[:, :-1], bx * scale[:, 1:],
            ay * scale[:-1, :], by * scale[1:, :])


def flux_apply(d, faces, inplace=False):
    """One substep of the density `d` across `faces` (flux_faces), as a new
    array (or into `d` itself when `inplace`). Each face's net flux is
    taken from one cell and added to the other, and the frame's edges have
    no face, so the total is unchanged."""
    ax, bx, ay, by = faces
    fx = d[:, :-1] * ax
    fx -= d[:, 1:] * bx
    fy = d[:-1, :] * ay
    fy -= d[1:, :] * by
    nd = d if inplace else d.copy()
    nd[:, :-1] -= fx
    nd[:, 1:] += fx
    nd[:-1, :] -= fy
    nd[1:, :] += fy
    return nd


def flux_step(d, V, ux, uy, diff, gain=SAND["gain"], cap=SAND["cap"],
              budget=SAND["budget"]):
    """One mass-conserving substep of the density `d` (float32 (h, w)):
    flux_faces, then flux_apply. The total is unchanged and no cell goes
    negative."""
    return flux_apply(d, flux_faces(V, ux, uy, diff, gain, cap, budget))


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
    s = h / float(BASE_H)
    g = cv2.GaussianBlur(g, (0, 0), 0.8 * s)
    gx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)
    # the slope per BASE_H row, so `floor` means the same at any grid
    mag = cv2.magnitude(gx, gy) * np.float32(s)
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


def motion_drive(energy, matte=None, near=SAND["near"], fall=SAND["fall"],
                 full=SAND["motion_full"], far=SAND["far"]):
    """How hard the performer's motion rings the plate: (level, map).

    `level` (0..1) is the flow unit's energy inside the matte (the whole
    frame with no matte), over `full`, on a square-root curve so a gentle
    sway already rings it a little. `map` (float32, the energy's size) is
    that level in a disc about the matte's centre: full out to the body's
    reach (twice its spread) plus `near`, then fading over a further
    `fall` (shares of the frame height) to `far` of the level, which rings
    the rest of the plate. A disc, not the body's outline, so the figure
    ripples out from the performer as one round patch of the plate, and
    the far side follows on the same figure."""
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
    ys = (np.arange(fh, dtype=np.float32) + 0.5) / fh            # heights
    xs = (np.arange(fw, dtype=np.float32) + 0.5) / fh
    px, py = m.sum(axis=0) / area, m.sum(axis=1) / area
    cx, cy = float((px * xs).sum()), float((py * ys).sum())
    spread = math.sqrt(float((px * (xs - cx) ** 2).sum())
                       + float((py * (ys - cy) ** 2).sum()))
    r = np.sqrt((xs[None, :] - cx) ** 2 + (ys[:, None] - cy) ** 2)
    t = np.clip((r - (2.0 * spread + near)) / max(fall, 1e-6), 0.0, 1.0)
    reach = 1.0 - t * t * (3.0 - 2.0 * t)
    reach = np.float32(far) + np.float32(1.0 - far) * reach
    return lv, (reach * np.float32(lv)).astype(np.float32)


# ----- the paper ----------------------------------------------------------

def paper_step(amount, on, dt, fade=SAND["paper_fade"]):
    """What the paper shows (0..1), one frame on: toward `on` at 1 / fade per
    second, so a flip is a fade, never a cut."""
    d = max(float(dt), 0.0) / max(fade, 1e-6)
    return min(amount + d, 1.0) if on else max(amount - d, 0.0)


# ----- the engine ---------------------------------------------------------

def substeps_for(h):
    """(n, k) for a grid `h` rows tall: the flux substeps a frame, and the
    factor on the gain and the diffusion. On a grid s = h / BASE_H times
    finer a cell is 1/s as wide and a potential drops 1/s as much across
    it, so at the same per-face rates sand would cross the frame s^2 times
    slower, by drift and by diffusion alike. The grid takes SAND["substeps"]
    x s^2 substeps (whole ones; k makes up the rounding), so the sand moves
    as fast and settles into the same shapes at any grid. A substep still
    moves sand at most about one cell."""
    want = SAND["substeps"] * (float(h) / BASE_H) ** 2
    n = max(1, int(math.ceil(want - 1e-9)))
    return n, want / n


class SandField:
    """The sand, its plate and its clocks. Deterministic: the same inputs
    give the same density, frame after frame.

        sand = SandField()
        sand.step(dt, energy=..., charge=..., flow=..., drive=..., pair=...)
        sand.d        # float32 (h, w), mean 1 (landing_density at the start)
    """

    def __init__(self, grid=SAND["grid"]):
        self.w, self.h = int(grid[0]), int(grid[1])
        self.substeps, self.rate = substeps_for(self.h)
        self.reset()

    def reset(self):
        self.d = landing_density(self.w, self.h)
        self.fade = FigureFade()
        self.drive = np.float32(0.0)
        self.V = np.zeros((self.h, self.w), np.float32)
        # how hard the plate shakes each cell this frame, 0..1 (the drive
        # times the figure, damped inside a body): where render() draws
        # grains dancing
        self.shake = np.zeros((self.h, self.w), np.float32)
        # the plate's shape, and the one it is fading from (shape_t 0..1)
        self.shape = self.shape_from = PLATES[0]
        self.shape_t = 1.0
        self.steps = 0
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

    def _figure(self, pair):
        """One figure on the plate as it is now: the shape, or the fade
        from the last shape to it."""
        a = figure(pair, self.w, self.h, self.origin, self.shape)
        if self.shape_t >= 1.0 or self.shape_from == self.shape:
            return a
        b = figure(pair, self.w, self.h, self.origin, self.shape_from)
        t = np.float32(FigureFade._ease(self.shape_t))
        return b + (a - b) * t

    def plate(self):
        """The plate's figure this frame: the fade between the showing figure
        and the next one, 0..1 (before the drive)."""
        cur, nxt, t = self.fade.cur, self.fade.nxt, self.fade._ease(self.fade.t)
        a = self._figure(cur)
        if t <= 0.0 or nxt == cur:
            return a
        b = self._figure(nxt)
        return a + (b - a) * np.float32(t)

    def set_shape(self, shape, dt):
        """Turn toward the plate shape `shape` (PLATES): a change fades over
        SAND["fade_s"], as a figure change does."""
        shape = shape if shape in PLATES else PLATES[0]
        if shape != self.shape:
            self.shape_from, self.shape = self.shape, shape
            self.shape_t = 1.0 - self.shape_t if self.shape_t < 1.0 else 0.0
        if self.shape_t < 1.0:
            self.shape_t = min(1.0, self.shape_t + max(float(dt), 0.0)
                               / SAND["fade_s"])

    def step(self, dt, energy=None, charge=None, flow=None, drive=0.0,
             pair=None, ring=0.6, plate=None, hands_v=None, matte=None,
             luma=None, kick=0.0):
        """Advance one frame.

        energy, charge: the flow unit's fields (any size, 0..1) or None.
        matte: the mode's matte (any size, 0..1) or None. With it, a moving
        body (the energy) holds a shallow basin (SAND["moving_body"]), a
        still one (the charge) a full one, and a part that does neither
        none; without it the charge alone is the body.
        flow: the flow unit's flow (uv per second, (h, w, 2)) or None.
        drive: how hard the plate is driven this frame, 0..1 (sound or
        motion): one number for the whole plate, or a map (any size) when
        it rings harder near the performer; it rises over
        SAND["drive_tau"] and dies away over SAND["release_tau"]. The
        harder the drive, the harder the figure pulls the sand onto its
        lines, so a loud sound draws thin, sharp lines and a soft one
        wide, soft ones.
        pair: the figure the drive asks for (None keeps the current one).
        ring: the plate's pull against the body's (0 body only, 1 plate only).
        plate: the plate's shape (PLATES), or None to keep it.
        hands_v: the hands' potential (hand_field) or None.
        luma: the camera's luma (any size, 0..1) or None. Inside a still
        body the edges of a held copy of it (SAND["portrait_band"]) are
        shallow grooves, so the sand inside draws the body's own features
        (a face, the folds of a sleeve) and sensor noise does not redraw
        them.
        kick: a beat (Kick, 0..1): shakes the sand loose everywhere and
        sets grains dancing, so the figure blurs on the beat."""
        dt = max(float(dt), 0.0)
        kick = float(np.clip(kick, 0.0, 1.0))
        w, h = self.w, self.h
        up, down = SAND["drive_tau"], SAND["release_tau"]
        ku = np.float32(1.0 - math.exp(-dt / up) if up > 0 else 1.0)
        kd = np.float32(1.0 - math.exp(-dt / down) if down > 0 else 1.0)
        want = np.clip(np.asarray(drive, np.float32), 0.0, 1.0)
        if want.ndim == 2 and want.shape != (h, w):
            want = cv2.resize(want, (w, h), interpolation=cv2.INTER_LINEAR)
        gap = want - self.drive
        self.drive = self.drive + gap * np.where(gap > 0, ku, kd).astype(np.float32)
        if pair is not None:
            self.fade.step(pair, dt)
        if self.steps == 0 and plate in PLATES and plate != self.shape:
            # the first frame lands on the plate it starts on, no fade
            self.shape = self.shape_from = plate
            self.d = landing_density(w, h, self.fade.cur, plate)
        elif plate is not None or self.shape_t < 1.0:
            self.set_shape(plate if plate is not None else self.shape, dt)
        self.steps += 1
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
        figure_now = self.plate()
        if calm is not None:
            # a body on the plate damps it: no figure forms inside the body
            figure_now = figure_now * (np.float32(1.0)
                                       - np.float32(SAND["calm_inside"]) * calm)
        plate = figure_now * self.drive
        self.shake = np.broadcast_to(plate, (h, w)).astype(np.float32)
        if kick > 0.0:
            self.shake = np.maximum(self.shake, np.float32(kick * SAND["kick_dance"]))
        lift = np.float32(1.0 - SAND["kick_lift"] * kick)
        V = (np.float32(ring) * plate * lift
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

        n, k = self.substeps, np.float32(self.rate)
        if flow is not None:
            f = cv2.resize(flow.astype(np.float32), (w, h),
                           interpolation=cv2.INTER_LINEAR)
            s = np.float32(SAND["push"] * dt / n)
            ux = f[..., 0] * np.float32(w) * s
            uy = f[..., 1] * np.float32(h) * s
        else:
            ux = uy = np.zeros((h, w), np.float32)
        ringing = np.clip(self.drive * np.float32(1.0 / SAND["settle_drive"]),
                          0.0, 1.0)
        touched = reach
        if energy is not None:
            e = cv2.resize(np.clip(energy, 0.0, 1.0).astype(np.float32), (w, h),
                           interpolation=cv2.INTER_LINEAR)
            touched = np.maximum(touched, e)
        diff = (np.float32(SAND["settle"]) * np.clip(touched, 0.0, 1.0)
                + np.float32(SAND["plate_settle"] * ring) * ringing)
        if energy is not None:
            diff += np.float32(SAND["shake"]) * e
        if kick > 0.0:
            diff = diff + np.float32(SAND["kick_settle"] * kick)
        faces = flux_faces(self.V, ux, uy, diff * k, gain=SAND["gain"] * k)
        d = flux_apply(self.d, faces)
        for _ in range(n - 1):
            flux_apply(d, faces, inplace=True)
        self.d = d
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
    """The grain canvas for an output `res` (w, h) and Grain `grain` (a
    grain's size in output pixels, up to CANVAS_H rows): never taller than
    the output or CANVAS_H, so a grain is never finer than a pixel. Grain
    goes in quarter pixels, so a drag of the knob passes few canvas sizes
    (each builds its noise and pebble planes once)."""
    w, h = int(res[0]), int(res[1])
    g = max(round(float(grain) * 4.0) / 4.0, 1.0)
    ch = int(round(min(h, CANVAS_H) / g))
    ch = min(max(8, ch), h)
    cw = max(8, int(round(ch * w / float(h))))
    return cw, ch


_TONES = {}


def tone_plane(w, h, sparkle=SAND["sparkle"]):
    """Each grain's own brightness on a w x h canvas, 1 - sparkle x n^3 for
    static blue noise n (0..1) that lines up with neither the grains'
    threshold nor the dance: 1 - sparkle .. 1, mean 1 - sparkle / 4, most
    grains near 1 and a few darker. It only darkens, so a grain the colour
    table would clip still differs from its neighbours. Kept per canvas."""
    key = (int(w), int(h), float(sparkle))
    plane = _TONES.get(key)
    if plane is None:
        n = noise_plane(w, h, rolled=True)
        plane = np.float32(1.0) - np.float32(sparkle) * n * n * n
        plane = np.ascontiguousarray(plane, np.float32)
        plane.setflags(write=False)
        if len(_TONES) > 4:
            _TONES.clear()
        _TONES[key] = plane
    return plane


def ink_top(ink, ground):
    """The most ink a grain shows before the colour table clips: each
    channel of ground + (ink - ground) x k stops at 255 (or 0, for an ink
    darker than its ground) at its own k, never past SHADE_MAX, and this
    is their mean weighted by how much each channel moves the luma. A white
    ink's channels clip together; an ochre's red clips first and its green,
    which carries most of the luma, goes on brightening toward gold."""
    num = den = 0.0
    for c, (i, g) in enumerate(zip(ink, ground)):
        span = float(i) - float(g)
        if abs(span) < 0.5:
            continue
        stop = (255.0 - float(g)) / span if span > 0 else float(g) / -span
        wt = (0.2126, 0.7152, 0.0722)[c] * abs(span)
        num += wt * min(stop, SHADE_MAX)
        den += wt
    return num / den if den > 0.0 else SHADE_MAX


# A row of canvas cells slides sideways by one of SLIDES equal parts of a
# cell, drawn per row (a static draw), so the pebbles line up in neither
# columns nor diagonals.
SLIDES = 8

_LAYOUTS = {}


def _layout(res, canvas, back=False):
    """How an output `res` (w, h) falls on a `canvas` (cw, ch) whose rows
    of cells each slide sideways by their own static part of a cell (two
    neighbouring rows never by nearly the same, so the cells stagger like
    packed stones): for each output row its canvas row `iy` and where it
    sits in it `fy`; for each canvas row its slide; and for each slide, the
    canvas column of each output column and where it sits in it. A place
    in a cell runs -1 at one edge to 1 at the other; the cells wrap round
    the frame's edges. `back` is the layer behind: its rows sit half a cell
    lower and slide by their own draw, so its pebbles show in the gaps of
    the front's. Kept per size: (iy, fy, rows, ix, fx), where rows[k] are
    the canvas rows with slide k and ix[k], fx[k] its columns."""
    w, h = int(res[0]), int(res[1])
    cw, ch = int(canvas[0]), int(canvas[1])
    key = (w, h, cw, ch, bool(back))
    lay = _LAYOUTS.get(key)
    if lay is None:
        cy = (np.arange(h) + 0.5) * (ch / float(h)) - (0.5 if back else 0.0)
        fl = np.floor(cy)
        fy = ((cy - fl) * 2.0 - 1.0).astype(np.float32)
        iy = fl.astype(np.intp) % ch
        rng = np.random.default_rng(12 if back else 11)
        slide = np.empty(ch, np.intp)
        prev = 0
        lo, hi = SLIDES // 4, SLIDES - SLIDES // 4
        for r in range(ch):
            # a step of at least a quarter cell from the row above
            prev = (prev + int(rng.integers(lo, hi + 1))) % SLIDES
            slide[r] = prev
        rows = [np.flatnonzero(slide == k) for k in range(SLIDES)]
        ix, fx = [], []
        for k in range(SLIDES):
            cx = (np.arange(w) + 0.5) * (cw / float(w)) - k / float(SLIDES)
            fl = np.floor(cx)
            fx.append(((cx - fl) * 2.0 - 1.0).astype(np.float32))
            ix.append(fl.astype(np.intp) % cw)
        lay = (iy, fy, rows, ix, fx)
        if len(_LAYOUTS) > 64:
            _LAYOUTS.clear()
        _LAYOUTS[key] = lay
    return lay


def _spread(a, lay):
    """A canvas array (ch, cw) drawn over the output in a layout (_layout):
    every output pixel takes its cell's value."""
    iy, _, rows, ix, _ = lay
    out = np.empty((a.shape[0], len(ix[0])), a.dtype)
    for k, sel in enumerate(rows):
        out[sel] = a[sel][:, ix[k]]
    return out[iy]


def _spread_rows(vals, lay):
    """One output-wide row per slide (such as the layout's fx) drawn over
    the output: each pixel takes the row of its canvas row's slide."""
    iy, _, rows, _, _ = lay
    ch = sum(len(sel) for sel in rows)
    out = np.empty((ch, len(vals[0])), np.float32)
    for k, sel in enumerate(rows):
        out[sel] = vals[k]
    return out[iy]


def pebble_amount(res, canvas):
    """How much a grain is drawn as a pebble (0..1): none while a canvas
    cell is under SAND["pebble_from"] output pixels across, all of it from
    SAND["pebble_full"], eased between."""
    px = float(res[1]) / float(canvas[1])
    lo, hi = SAND["pebble_from"], SAND["pebble_full"]
    t = min(max((px - lo) / (hi - lo), 0.0), 1.0)
    return t * t * (3.0 - 2.0 * t)


def _build_pebbles(res, canvas, amount, paper, back=False):
    """The pebble shading (pebble_plane) for one size, amount, side and
    layer, and what it shows on average: (plane, cover, shade)."""
    w, h = int(res[0]), int(res[1])
    cw, ch = int(canvas[0]), int(canvas[1])
    lay = _layout(res, canvas, back)
    rng = np.random.default_rng(8 if back else 7)
    j = SAND["pebble_jitter"]
    jx, jy = rng.uniform(-j, j, (2, ch, cw)).astype(np.float32)
    # never past the cell's edge, so no pebble is cut straight
    rad = np.minimum(rng.uniform(*SAND["pebble_r"], size=(ch, cw)),
                     1.0 - np.maximum(np.abs(jx), np.abs(jy)))
    rad = rad.astype(np.float32)
    squash = rng.uniform(*SAND["pebble_squash"], size=(ch, cw))
    squash = squash.astype(np.float32)
    turn = rng.uniform(0.0, np.pi, (ch, cw))
    cs, sn = np.cos(turn).astype(np.float32), np.sin(turn).astype(np.float32)

    fy, fx = lay[1], lay[4]
    ux = _spread_rows(fx, lay) - _spread(jx, lay)
    uy = fy[:, None] - _spread(jy, lay)
    c, s = _spread(cs, lay), _spread(sn, lay)
    r = _spread(rad, lay)
    q = _spread(squash, lay)
    # the pebble's own axes: `along` its long radius, `across` its short
    along = (ux * c + uy * s) / r
    across = (uy * c - ux * s) / (r * q)
    r2 = along * along + across * across
    # its surface's slope, back on the picture's axes, against the light
    nx, ny = along * c - across * s, along * s + across * c
    lx, ly = SAND["light"]
    if paper:
        lx, ly = -lx, -ly
    z = np.sqrt(np.clip(1.0 - r2, 0.0, 1.0))
    dome = np.clip(0.5 + 0.5 * z + 0.45 * (nx * lx + ny * ly), 0.0, 1.0)
    # a soft edge about one output pixel wide (across the short radius)
    px = max(float(h) / ch, 1.0)
    edge = np.clip((1.0 - np.sqrt(r2)) * (0.5 * px * r * q) + 0.5, 0.0, 1.0)
    a = float(amount)
    plane = 1.0 - a * (1.0 - dome * edge)
    cover = 1.0 - a * (1.0 - float(edge.mean()))
    plane = np.clip(plane * 255.0 + 0.5, 0.0, 255.0).astype(np.uint8)
    plane.setflags(write=False)
    return plane, cover, float(plane.mean()) / 255.0 / cover


# Pebble planes, least recently used first. Each is the output's size in
# bytes (2 MB at 1080p) and takes about 20 ms to build, so the cache holds
# up to _PEBBLE_BUDGET bytes: at 1080p every gravel size of Grain (about
# 26, two layers each, about 100 MB) on one side, so a Grain sweep, by
# hand or by the left hand, builds each size once. At 4K it holds about 8
# sizes.
_PEBBLES = OrderedDict()
_PEBBLE_BUDGET = 128 << 20
_PEBBLE_MEANS = {}


def pebble_cache_clear():
    """Forget every pebble plane and its means."""
    _PEBBLES.clear()
    _PEBBLE_MEANS.clear()


def pebble_plane(res, canvas, amount, paper=False, back=False):
    """The pebble shading over the output, as the share of each pixel's
    ink that shows over the ground (0..255 for 0..1): in each canvas cell one
    oval pebble, its centre, size, shape and angle different from cell to
    cell (a static draw), each row of cells slid by its own part of a cell
    (_layout), full where it faces the light (SAND["light"]), less toward
    its rim, and the ground in the gaps between pebbles; then `amount` of
    the way from flat (1) to that. With `paper` the ink is dark, so it is
    full where the pebble faces away from the light, and the side toward
    it catches the paper's light. `back` is the layer behind (_layout),
    whose pebbles show in the front's gaps where the sand lies deep. uint8
    (h, w), kept per size, amount, side and layer."""
    key = (int(res[0]), int(res[1]), int(canvas[0]), int(canvas[1]),
           round(float(amount), 3), bool(paper), bool(back))
    plane = _PEBBLES.get(key)
    if plane is not None:
        _PEBBLES.move_to_end(key)
        return plane
    plane, cover, shade = _build_pebbles(res, canvas, amount, paper, back)
    _PEBBLES[key] = plane
    used = sum(p.nbytes for p in _PEBBLES.values())
    while used > _PEBBLE_BUDGET and len(_PEBBLES) > 1:
        used -= _PEBBLES.popitem(last=False)[1].nbytes
    if len(_PEBBLE_MEANS) > 1024:
        _PEBBLE_MEANS.clear()
    _PEBBLE_MEANS[key] = (cover, shade)
    return plane


def pebble_mean(res, canvas, amount, paper=False):
    """What a grain drawn as a pebble (pebble_plane) shows of its ink on
    average: (cover, shade), the share of its cell the pebble covers and
    the mean shading inside it, both 0..1."""
    key = (int(res[0]), int(res[1]), int(canvas[0]), int(canvas[1]),
           round(float(amount), 3), bool(paper), False)
    if key not in _PEBBLE_MEANS:
        pebble_plane(res, canvas, amount, paper)
    return _PEBBLE_MEANS[key]


def paper_grain(grain, paper, least=SAND["paper_grain"]):
    """The grain size render() draws: `grain`, but on paper (0..1) at least
    1 + (least - 1) x paper output pixels, so dark grains on light paper
    are big enough to read."""
    p = float(np.clip(paper, 0.0, 1.0))
    return max(float(grain), 1.0 + (float(least) - 1.0) * p)


def render(d, res, grain=1.0, ink=(236, 232, 222), ground=(6, 6, 8),
           paper=0.0, paper_ink=(22, 20, 24), paper_ground=(236, 230, 214),
           rake=SAND["rake"], fill=SAND["fill"], dance=None, tick=0):
    """The sand as an RGB uint8 picture at `res` (w, h).

    A grain sits wherever the static blue noise is under the density times
    `fill`, on a canvas of `grain` output pixels a grain (canvas_size). The
    raking light from the density's slope lights one side of a pile and
    shades the other, and each grain has its own static brightness
    (tone_plane) under the brightest the colour table draws (ink_top), so
    a pile deep enough to fill every pixel still shows its grains, on its
    lit side too. A grain a few pixels across or more is drawn as a pebble
    (pebble_plane). `paper` (0..1) fades from `ink` on `ground` to
    `paper_ink` on `paper_ground`.

    `dance` (the plate's shake, SandField.shake, or None) makes the stray
    grains on a shaking plate jump: where it is over SAND["dance_from"], a
    share of the grains (all of them at SAND["dance_full"]) read a copy of
    the noise that moves with `tick` (the frame count), so they land
    somewhere new each frame. The density does not change, so neither does
    the brightness; on a still plate the grains are static."""
    w, h = int(res[0]), int(res[1])
    grain = paper_grain(grain, paper)
    cw, ch = canvas_size(res, grain)
    # the light's slope per BASE_H row, so the relief reads the same at any grid
    s = d.shape[0] / float(BASE_H)
    soft = cv2.GaussianBlur(d, (0, 0), SAND["rake_soft"] * s)
    gx = cv2.Sobel(soft, cv2.CV_32F, 1, 0, ksize=3) * np.float32(0.125 * s)
    gy = cv2.Sobel(soft, cv2.CV_32F, 0, 1, ksize=3) * np.float32(0.125 * s)
    lx, ly = SAND["light"]
    lit = 1.0 - np.float32(rake) * (gx * np.float32(lx) + gy * np.float32(ly))
    np.clip(lit, 0.35, 1.5, out=lit)
    p = float(np.clip(paper, 0.0, 1.0))
    ink_c = (1.0 - p) * np.asarray(ink, np.float64) \
        + p * np.asarray(paper_ink, np.float64)
    gnd_c = (1.0 - p) * np.asarray(ground, np.float64) \
        + p * np.asarray(paper_ground, np.float64)
    # on black the light brightens a grain; on paper it darkens the ink
    # where the light falls away (so relief reads both ways), blended
    # through the paper's fade so nothing switches mid-fade
    # (at the paper end, 2 - lit: 0.5..1.65)
    shade = lit * np.float32(1.0 - 2.0 * p) + np.float32(2.0 * p)
    # each grain's own tone (tone_plane) only darkens it, so the shade is
    # raised by the tone's mean (an unclipped grain keeps its brightness on
    # average) and held under the brightest the colour table draws before
    # the tone goes on: a grain there is still a grain. Done on the grid,
    # before the resize, where it is cheap
    shade *= np.float32(1.0 / (1.0 - 0.25 * SAND["sparkle"]))
    np.minimum(shade, np.float32(ink_top(ink_c, gnd_c)), out=shade)
    # pebbles show less of their ink than a square grain (the gaps between
    # them, and their shading), so more of the canvas holds one
    a = pebble_amount((w, h), (cw, ch)) if (cw, ch) != (w, h) else 0.0
    if a > 0.0:
        cover, inside = pebble_mean((w, h), (cw, ch), a, paper=p >= 1.0)
        fill = fill / max(cover * inside, 0.2)
    # the work at the canvas's size: the grain test and each grain's ink
    # amount (0..SHADE_MAX) as one byte, then a colour table
    # a canvas coarser than the grid averages it, so a line thinner than a
    # grain keeps its sand instead of falling between the samples
    interp = cv2.INTER_AREA if ch < d.shape[0] else cv2.INTER_LINEAR
    dd = cv2.resize(d * np.float32(fill), (cw, ch), interpolation=interp)
    shade = cv2.resize(shade, (cw, ch), interpolation=interp)
    # gravel keeps the untoned shade for the sand between its pebbles
    toned = cv2.multiply(shade, tone_plane(cw, ch, SAND["sparkle"]),
                         dst=None if a > 0.0 else shade)
    plane = noise_plane(cw, ch)
    if dance is not None:
        lo, hi = SAND["dance_from"], SAND["dance_full"]
        share = np.clip((np.asarray(dance, np.float32) - np.float32(lo))
                        * np.float32(1.0 / (hi - lo)), 0.0, 1.0)
        if float(share.max()) > 0.0:
            share = cv2.resize(share, (cw, ch), interpolation=cv2.INTER_LINEAR)
            t = int(tick)
            ox, oy = (t * 29 + 7) % 64, (t * 41 + 3) % 64
            moved = noise_plane(cw + 64, ch + 64)[oy:oy + ch, ox:ox + cw]
            plane = np.where(noise_plane(cw, ch, turned=True) < share,
                             moved, plane)
    grains = cv2.compare(plane, dd, cv2.CMP_LT)          # 255 where a grain sits
    q = cv2.bitwise_and(cv2.convertScaleAbs(toned, alpha=255.0 / SHADE_MAX),
                        grains)
    k = np.arange(256, dtype=np.float64)[:, None] * (SHADE_MAX / 255.0)
    lut = np.clip(gnd_c[None, :] + (ink_c - gnd_c)[None, :] * k, 0.0, 255.0)
    lut = lut.astype(np.uint8)[:, None, :]
    if a <= 0.0:
        if (cw, ch) != (w, h):
            q = cv2.resize(q, (w, h), interpolation=cv2.INTER_NEAREST)
        return cv2.LUT(cv2.merge([q, q, q]), lut)
    lay = _layout((w, h), (cw, ch))

    def pebbles(back):
        if 0.0 < p < 1.0:
            # mid-fade, between the two sides' shading
            return cv2.addWeighted(
                pebble_plane((w, h), (cw, ch), a, False, back), 1.0 - p,
                pebble_plane((w, h), (cw, ch), a, True, back), p, 0.0)
        return pebble_plane((w, h), (cw, ch), a, p >= 1.0, back)

    # each pebble shows its share of its grain's ink
    q = cv2.multiply(_spread(q, lay), pebbles(False), scale=1.0 / 255.0)
    # where the sand is deeper than one layer (more than a grain a cell)
    # the pebbles pack: a layer behind shows in the gaps, carrying the
    # pile's own ink (the shade without the grains' tones, drawn up
    # smooth), up to SAND["pack_fill"] of it from SAND["pack_full"] grains
    # a cell, and the sand between the back pebbles SAND["pack_floor"] of
    # that
    over = np.clip((dd - np.float32(1.0))
                   * np.float32(1.0 / (SAND["pack_full"] - 1.0)), 0.0, 1.0)
    if float(over.max()) > 0.0:
        gap = cv2.convertScaleAbs(shade * over,
                                  alpha=255.0 * SAND["pack_fill"] / SHADE_MAX)
        gap = cv2.resize(gap, (w, h), interpolation=cv2.INTER_LINEAR)
        back = cv2.max(pebbles(True), int(round(255.0 * SAND["pack_floor"])))
        q = cv2.max(q, cv2.multiply(gap, back, scale=1.0 / 255.0))
    return cv2.LUT(cv2.merge([q, q, q]), lut)
