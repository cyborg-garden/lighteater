"""Lag: the table and the arithmetic the mode's shaders share (no GL here).

Every pixel looks a different distance into the past. A still body is live
and sharp; whatever moves arrives late, and the older a part, the dimmer
and cooler it is drawn (the age grade). The GPU half is `dtouch.lag_gl.LagGL`, its shaders are in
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

# The three shapes, in the panel's order. Each draws the field differently
# from the same motion energy:
#   smooth  the energy blurred wide: lag follows the moving limb itself
#   tiles   the most motion in each cell of a coarse grid: whole cells lag
#   rows    the most motion in each horizontal band: whole bands lag
SHAPES = ("smooth", "tiles", "rows")

# The layers drawn over the picture, each its own toggle (off in the first
# looks). They ride on the lag: at Depth 0 none of them draws.
#   lines  contour lines and draped scan lines over the picture read as a
#          height field (brightness, raised where it lags), reaching out from
#          the parts that move along vein-like paths, then fading
#   web    small brackets on the moving parts with tiny ids, joined by thin
#          curved lines that fade in and out (dtouch.lag_web)
#   chrome the late copies of a body are poured as polished liquid metal:
#          where the past differs from now, the picture turns to chrome
#          that reflects a soft studio, its form from the late body's
#          outline and shading
LAYERS = ("lines", "web", "chrome")

LAG = {
    # the delay map, in texels (output uv)
    "delayW": 240, "delayH": 135,
    # the cell grid tiles take the most motion over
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
    # how much motion counts as "someone is moving" for flip: activity is
    # smoothstep(lo, hi, the busiest cell's energy)
    "activityLo": 0.03, "activityHi": 0.25,
    "activityTau": 0.25,       # s, its smoothing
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
    # the age grade: a part that looks gradeFull slices back or more is
    # mixed this far toward its own luminance times gradeTint (a dim, cool
    # monochrome), so what lags reads as the past even in a still room
    "grade": 0.6,
    "gradeTint": (0.62, 0.68, 0.95),
    "gradeFull": 10.0,
    # s: a layer's toggle eases its strength in or out over this, so a
    # layer switched on or off never cuts
    "layerTau": 0.4,
    # --- lines ---
    # On what lags, the picture read as terrain: contour and draped lines.
    # Out from it, roots: thin lines along the veins (a fixed noise's 0.5
    # isoline) as far as the reach R has grown.
    # R (0..1, at the flow grid, camera uv): fresh motion above the floor
    # times reachGain feeds it; each frame a texel may also take reachGrow
    # times its brightest neighbour, so R spreads about a flow texel a frame
    # and thins as it goes. Off a vein it grows up to reachVein less, so it
    # runs out along the veins and nowhere else, like roots.
    "reachGain": 4.0,
    "reachGrow": 0.9,
    "reachVein": 0.3,
    "reachVeinScale": 6.0,     # vein cells across the frame's height
    # s: R rises from 0 to 1 over reachRise at most, and falls over
    # reachFall; under reachCut it is 0, so a still room comes back clean
    "reachRise": 0.3,
    "reachFall": 1.5,
    "reachCut": 0.03,
    # roots show from R = reachCut and are full width (about 2 px) by
    # rootFull; at the tips they are thin and faint
    "rootFull": 0.45,
    # finer veins, this many times smaller, branch off nearer the mover
    "rootFine": 2.6,
    # the body lines show where D is onLag[0] of the depth, fully by [1]
    "onLag": (0.15, 0.55),
    # the height field: the picture's luminance at lumaW x lumaH, blurred
    # by lumaSigma texels, plus lift times how much of the depth D shows
    "lumaW": 320, "lumaH": 180,
    "lumaSigma": 2.5,
    "lift": 0.25,
    # contour lines: this many per unit of height, drifting by crawl per s
    "contours": 8.0,
    "crawl": 0.15,
    # draped lines: this many across the frame's height, raised by
    # drapeLift line spacings at full height (a terrain seen from the side)
    "drape": 64.0,
    "drapeLift": 9.0,
    # each family's ink at full strength (0..1); a line fades where it
    # bunches tighter than about two pixels
    "contourInk": 0.45,
    "drapeInk": 0.16,
    "rootInk": 0.45,
    # the inks: pale on dark ground, dark on light (RGB 0..1)
    "paleInk": (0.93, 0.89, 0.82),
    "darkInk": (0.11, 0.08, 0.07),
    "inkSwitch": 0.62,
    # --- the late body (lines and chrome) ---
    # out.frag marks where the past is this far from now in some channel
    # (0..1), fully by the second: the late copies of a body, not the
    # unchanged room inside the lag. Drawn small and blurred with the
    # luminance (lumaW x lumaH, lumaSigma), a texel is on the late body
    # from cover[0] of that mark, fully by cover[1]
    "apart": (0.05, 0.16),
    "cover": (0.2, 0.5),
    # --- chrome ---
    # the metal's height: chromeDome times the late body's cover (so it
    # comes up round from its outline) plus chromeRelief times the
    # picture's blurred luminance; chromeSlope turns its slope to a normal
    "chromeDome": 0.6,
    "chromeRelief": 0.35,
    "chromeSlope": 9.0,
    # the studio it reflects: the metal's colour, the thin film's two
    # colours at its rim, and the light's slow drift (cycles a second)
    "chromeTint": (0.86, 0.9, 0.97),
    "chromeFilmA": (1.0, 0.66, 0.4),
    "chromeFilmB": (0.4, 0.6, 1.0),
    "chromeDrift": 0.035,
    # the metal keeps the picture's light: its brightness is scaled this
    # share of the way toward the late body's own (blurred) luminance over
    # chromeMean, the metal's mean on its own, so pouring it in barely
    # moves the frame's brightness
    "chromeKeepLight": 0.75,
    "chromeMean": 0.32,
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


def activity(cells):
    """From the cell grid of motion energy (cellsH x cellsW), with the
    motion floor already taken off: how much someone is moving (0..1,
    before smoothing)."""
    c = np.asarray(cells, np.float32)
    peak = float(c.max()) if c.size else 0.0
    return smoothstep(LAG["activityLo"], LAG["activityHi"], peak)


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
