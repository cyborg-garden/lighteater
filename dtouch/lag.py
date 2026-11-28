"""Lag: the table and the arithmetic the mode's shaders share (no GL here).

Every pixel looks a different distance into the past. A still body is live
and sharp; whatever moves arrives late and fans into red, green and blue
ghosts. The GPU half is `dtouch.lag_gl.LagGL`, its shaders are in
`dtouch/shaders/lag/`, and the mode is `dtouch.modes.lag.LagMode`.

Words used throughout:
  delay  how far back one pixel looks, in history slices (dtouch.history):
         0 is now. The delay map D holds one per texel of a small grid.
  field  0..1 per pixel, how much of the full depth a pixel wants; the
         shape decides how it is drawn from the motion energy (the shared
         flow unit's `energy`).
  depth  the delay a field of 1 asks for, in seconds on the panel.
  prism  how far the red and green channels look past the blue one: red at
         D * (1 + 2a), green at D * (1 + a), blue at D, a = PRISM_MAX * prism.

The rules the numbers below keep:
  - no motion, no delay: every shape's field is exactly 0 on a still scene,
    so the picture is the live camera (plus a light grain);
  - time never cuts: each channel's age moves by at most one slice a frame
    (dtouch.history's rule), because D moves by at most `slew(prism)` and
    the effective prism by at most PRISM_SLEW a frame;
  - no flash of its own: the past may change the frame's mean brightness by
    at most `budget`, and that change moves by at most `budget` a frame
    (`keep_step`). Replaying a strobing room faster, or out of step across
    it, would add flashes; the share of the past that shows is cut back
    instead, and comes back slowly.
"""
from __future__ import annotations

import math

import numpy as np

# The four shapes, in the panel's order. Each draws the field differently
# from the same motion energy:
#   smooth  the energy blurred wide: lag follows the moving limb itself
#   tiles   the most motion in each cell of a coarse grid: whole cells lag
#   rows    the most motion in each horizontal band: whole bands lag
#   rings   distance from the middle of the motion, in bands: the further
#           out, the older, so a gesture ripples outward in time
SHAPES = ("smooth", "tiles", "rows", "rings")

LAG = {
    # the delay map, in texels (output uv)
    "delayW": 240, "delayH": 135,
    # the cell grid tiles take the most motion over (and rings read the
    # centre of motion from)
    "cellsW": 16, "cellsH": 9,
    # the horizontal bands rows take the most motion over
    "rows": 18,
    # field = clamp(gain * energy): energy 1 is 3 flow texels a frame, a
    # hand moving at a normal pace reads 0.2 to 0.5, so a slow one still
    # lags most of the way
    "smoothGain": 8.0,
    "cellGain": 4.0,
    "rowGain": 4.0,
    # the whole frame moving (a handheld camera, a pan) is not performance:
    # this percentile of the cell grid is taken off every motion sample, so
    # only motion busier than most of the frame lags. A performer in a still
    # room leaves it at 0 unless they fill more than 70% of the cells.
    "floorPercentile": 30.0,
    # tiles and rows: each cell or band lags by its own fixed share of the
    # depth, 1 - blockSpread * hash(cell), so a moving body breaks into a
    # mosaic (or strips) of different moments. Fixed per cell: nothing moves
    # by itself, and no motion is still no delay.
    "blockSpread": 0.7,
    # the smooth shape's blur, in flow texels (two separable passes)
    "blurSigma": 2.5,
    # rings: distance from the motion's centre (frame heights) that reaches
    # full depth, and how many bands it is cut into
    "ringReach": 0.45,
    "ringBands": 6,
    # how much motion counts as "someone is moving" for rings and flip:
    # activity is smoothstep(lo, hi, the busiest cell's energy)
    "activityLo": 0.03, "activityHi": 0.25,
    "activityTau": 0.25,       # s, its smoothing
    "centreTau": 0.3,          # s, the centre of motion's smoothing
    # D moves toward its target by at most this many slices a frame, over
    # (1 + 2 * PRISM_MAX * prism), so the reddest channel keeps the rule.
    # Rising slower than falling: a limb that starts to move holds still in
    # the past for a moment, then trails; one that stops catches up quickly.
    "rise": 0.6,
    "fall": 0.75,
    # red looks 2a past blue at most: a = prismMax * prism
    "prismMax": 0.5,
    # the effective prism moves by at most this a frame, so a look that
    # changes it cuts no channel: with D at most 31 slices, red's age moves
    # by D's slew x (1 + 2a) plus 31 x 2 x prismMax x prismSlew = 0.19, so
    # under one slice whichever way D goes
    "prismSlew": 0.006,
    # an open palm (Hands on) asks for the full depth inside this many spans
    "handRadius": 1.2,
    # bass nudges depth up by this share at full level and sens 1
    "bassGain": 0.5,
    "bassTau": 0.25,           # s
    # the live frame shows where D is under one slice, mixed out by D
    "liveBelow": 1.0,
    # grain, on the 0..1 scale, over everything (hides the softer history)
    "grain": 0.012,
    "depthMax": 2.0,           # s, the panel's range
    # the brightness budget (keep_step): the past may move the frame's mean
    # luminance (0..1) off the live camera's by at most this, and that
    # offset moves by at most this a frame. A source jump has to be over
    # 0.1 - budget for the output to show a jump over 0.1 the camera lacks.
    "budget": 0.035,
    # s: a share of the past that was cut back returns to full over this
    "keepReturn": 0.5,
    # the probe the budget is measured on: out.frag at this size
    "probeW": 128, "probeH": 72,
    # the frame history Lag reads (dtouch.history): 960 x 540 slices, so a
    # late limb at 720p is scaled up by 1.33, not 2.67
    "historyTier": "sharp",
    # between two stored slices, blend only where the fraction is within
    # this of a half: a fast limb shows one moment, not two see-through ones
    "sliceEdge": 0.2,
    # the live frame's fine detail goes back on the past where the past is
    # within [0] of the newest slice in every channel, fading out by [1]
    "sameLo": 0.03, "sameHi": 0.09,
}

PRISM_MAX = LAG["prismMax"]


def slew(prism, rise=True):
    """Slices a frame D may move: the rule (one slice a frame) for the
    reddest channel, which ages 1 + 2 * PRISM_MAX * prism times as fast."""
    base = LAG["rise"] if rise else LAG["fall"]
    return base / (1.0 + 2.0 * PRISM_MAX * float(prism))


def prism_a(prism):
    """The shader's a: red looks D * (1 + 2a) back, green D * (1 + a)."""
    return PRISM_MAX * float(prism)


def step_prism(current, wanted):
    """The effective prism one frame on: toward the knob by at most
    PRISM_SLEW."""
    d = float(wanted) - float(current)
    s = LAG["prismSlew"]
    return float(current) + max(-s, min(s, d))


def step_delay(d, target, prism):
    """numpy twin of delay.frag's update, for tests and reasoning: D one
    frame on, toward `target`, rising and falling at their slews."""
    d = np.asarray(d, np.float32)
    up, down = slew(prism, True), slew(prism, False)
    return d + np.clip(np.asarray(target, np.float32) - d, -down, up)


def smoothstep(lo, hi, x):
    t = min(max((x - lo) / (hi - lo), 0.0), 1.0)
    return t * t * (3.0 - 2.0 * t)


def ema(current, target, dt, tau):
    """One frame of exponential smoothing with time constant `tau`."""
    if tau <= 0:
        return target
    k = 1.0 - math.exp(-max(float(dt), 0.0) / tau)
    return current + (target - current) * k


def motion_floor(cells):
    """The share of motion the whole frame has: the floorPercentile of the
    cell grid. Taken off every motion sample before the shapes read it."""
    c = np.asarray(cells, np.float32)
    return float(np.percentile(c, LAG["floorPercentile"])) if c.size else 0.0


def activity_and_centre(cells):
    """From the cell grid of motion energy (cellsH x cellsW), with the
    motion floor already taken off: how much someone is moving (0..1,
    before smoothing) and the energy-weighted centre of that motion in uv
    (None when nothing moves)."""
    c = np.asarray(cells, np.float32)
    peak = float(c.max()) if c.size else 0.0
    act = smoothstep(LAG["activityLo"], LAG["activityHi"], peak)
    total = float(c.sum())
    if total <= 1e-6:
        return act, None
    h, w = c.shape
    ys = (np.arange(h, dtype=np.float32) + 0.5) / h
    xs = (np.arange(w, dtype=np.float32) + 0.5) / w
    cx = float((c.sum(axis=0) * xs).sum() / total)
    cy = float((c.sum(axis=1) * ys).sum() / total)
    return act, (cx, cy)


def keep_step(keep, effect, last, dt):
    """How much of the past shows this frame (0..1), and the frame's
    brightness offset that leaves.

    `effect` is the mean luminance the past would add to the live frame at
    full share (the probe); `last` is the offset shown last frame. The share
    is the largest, at most `keep` plus dt / keepReturn and at most 1, that
    keeps the offset within LAG["budget"] of 0 and of `last`. A share of 0
    always does, because `last` is itself within the budget.
    Returns (keep, offset)."""
    b = LAG["budget"]
    top = min(1.0, float(keep) + max(float(dt), 0.0) / LAG["keepReturn"])
    e = float(effect)
    if not math.isfinite(e):
        return 0.0, 0.0
    if abs(e) < 1e-6:
        return top, top * e
    # the offset k * e stays inside [-b, b] and [last - b, last + b]
    room = b - max(0.0, -math.copysign(1.0, e) * float(last))
    k = max(0.0, min(top, room / abs(e)))
    return k, k * e


def cover_crop(src_w, src_h, dst_w, dst_h):
    """(offset_u, offset_v, scale_u, scale_v): the camera uv that output uv
    maps to, cover-fit (the middle of the camera, cropped to the output's
    aspect). cam_uv = offset + uv * scale."""
    src, dst = src_w / float(src_h), dst_w / float(dst_h)
    if src > dst:                      # camera wider: crop its sides
        s = dst / src
        return ((1.0 - s) / 2.0, 0.0, s, 1.0)
    s = src / dst                      # camera taller: crop top and bottom
    return (0.0, (1.0 - s) / 2.0, 1.0, s)
