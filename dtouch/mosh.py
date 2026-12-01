"""MOSH: the SIGNAL rack's tear that follows the performer.

When you move, the picture tears along your motion and stays torn. Hold
still and it comes back block by block. Nobody moving means nothing moves:
an empty room stays the mode's own picture. MOSH runs over every mode,
after the mode draws and before the rest of the rack (drift, chroma,
glitch, crush, dither, scanlines), whether Glitch is on or not.

The split is the rack's own (dtouch.circuit_bent): `RackMosh.plan()` reads
the camera once a frame (the shared flow, dtouch.flow) and owns every value
that changes from frame to frame; the pixel work is a pure function of the
plan. `RackMosh.apply()` is the numpy backend and
`dtouch.rack_gl.SignalRackGL` (dtouch/shaders/mosh/mosh.frag) the GPU one,
and the two agree pixel for pixel (tests/test_mosh.py).

Per block, the flow at the block's centre, times Melt, in whole pixels, is
that block's drag. Each block takes the longest drag within its style's
reach and drags the last torn picture along by it, so the tear reaches past
the moving edge and pulls the room and the picture of you from a moment ago
across each other. A block still for Hold seconds, plus its own share of
SPREAD_S, shows the live picture again. A moving block also shows the live
picture on its style's bleed of its pixels each frame, in short streaks
along each row (DASH_ROWS), a different scatter of them every frame, so you
show through your own smear and the drag pulls the streaks out.

A mode with a soft picture (Physarum's veins) asks for a soft tear
(`MOSH_SOFT` on the mode): each pixel takes the block a hashed offset of
up to a block lands it in, so torn patches have frayed edges instead of
box edges; each pixel is dragged by the block drags blended between the
blocks' centres (smooth_drags), so a thin vein bends along the motion
instead of breaking into a speck per fray cell; and it bleeds whole
blocks instead of pixels (SOFT_BLEED), since live pixels scattered
through thin veins read as grey speckle: a moving block shows the live
picture on a frame of its own, frayed like the rest, so a patch under a
performer who never stops keeps rebuilding instead of dragging itself
flat.
Every pixel is either the live picture or the torn one, never a mix, so a
two-tone mode (Dither) stays two-tone. Whole pixels, whole ticks, integer
weights and an integer hash keep the backends exact.

The camera side: a frame whose brightness jumps (JUMP) starts the flow
again, so a strobe or a pulsing light on clipped highlights is no motion,
and a dim, flat room is read with its contrast stretched (STRETCH), as far
as the camera's noise allows.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional, Tuple

import cv2
import numpy as np

from .flow import FlowField, clamp_dt, fit_brightness, flow_luma

# The rack's MOSH row: off, then the styles. A style is the tear's grain:
# `rows` blocks down the picture (so a tear is the same share of it at any
# output size), `reach` in blocks, `bleed` the share of a moving block's
# pixels that show the live picture in a 1/30 s frame, and `melt` a gain on
# the Melt knob.
LADDER = ("off", "tear", "shatter")
STYLES = {
    "tear": dict(rows=20, reach=1, bleed=0.05, melt=1.0),
    "shatter": dict(rows=40, reach=2, bleed=0.10, melt=1.5),
}
MIN_BLOCK = 4                 # output pixels: the finest a block gets
DASH_ROWS = 30                # a bleed streak is the picture's height / this
# A soft tear's bleed: the share of its moving blocks that show the live
# picture whole in a 1/30 s frame. The frame's turn of the ranks
# (bleed_offset) steps by a near-golden share of 256, so each block's turns
# come round evenly: a moving block rebuilds about every 1 / this frames
# and never waits much past twice that.
SOFT_BLEED = 0.06
SOFT_CELL = 4                 # a soft tear frays in cells of a block / this
# smooth_drags adds this many blocks' worth of drag before its floor
# division, so the division only ever sees a positive number; a drag is
# held to the picture's size first, so it is never near this
SMOOTH_BIAS = 1 << 14
MELT = (0.2, 3.0)             # how far motion drags, times the flow
HOLD = (0.3, 6.0)             # seconds still before blocks return
DEFAULT_MELT = 2.0
DEFAULT_HOLD = 0.8
SPREAD_S = 0.6                # each block waits up to this much longer
TICK_HZ = 30                  # the stillness timer counts these
TIMER_MAX = 255               # ticks: the timer saturates here (8.5 s)
# A frame whose brightness jumps (the flow's fitted gain off 1 by more than
# this share, or its lift off 0 by more than this luma) starts the flow again.
JUMP = (0.08, 0.04)
# A dim, flat room: the flow's input is stretched toward this spread of
# luma (2nd to 98th percentile), by at most this gain, and never so far that
# the camera's own noise (the blurred frame-to-frame change's robust spread)
# passes STRETCH_NOISE, which the flow still ignores. Both are eased over
# STRETCH_TAU_S.
STRETCH = (0.4, 2.5)
STRETCH_NOISE = 0.0035
STRETCH_TAU_S = 1.0
# Hands: a closed pinch (over PINCH) holds the tear; an open palm (pinch and
# fist under OPEN, facing the camera over FACING) wipes a clean patch the
# size of the hand: WIPE[0] of its span, at least WIPE[1] of the frame
# height. Not while the pinch knobs are on: a pinch is a knob then.
PINCH = 0.8
OPEN = 0.25
FACING = 0.6
WIPE = (0.6, 0.08)


def style_of(style):
    """A style by name (STYLES), or a style dict as it is."""
    return STYLES[style] if isinstance(style, str) else style


def block_px(out_h, style):
    """A style's block size in output pixels for an `out_h`-row picture."""
    return max(MIN_BLOCK, int(round(out_h / float(style_of(style)["rows"]))))


def cover_crop(frame, aspect):
    """The centre of `frame` cropped to `aspect` (w / h), cover-fit: the
    part of the camera an output of that aspect shows."""
    h, w = frame.shape[:2]
    if w / h > aspect:
        cw = max(1, int(round(h * aspect)))
        x0 = (w - cw) // 2
        return frame[:, x0:x0 + cw]
    ch = max(1, int(round(w / aspect)))
    y0 = (h - ch) // 2
    return frame[y0:y0 + ch]


def _hash(x, y, z):
    """mosh.frag's hash, in float32."""
    p = np.stack(np.broadcast_arrays(np.float32(x), np.float32(y), np.float32(z)), -1).astype(np.float32)
    p = p * np.array([0.1031, 0.1030, 0.0973], dtype=np.float32)
    p = p - np.floor(p)
    d = (p * (p[..., [1, 0, 2]] + np.float32(33.33))).sum(-1, dtype=np.float32)
    p = p + d[..., None]
    v = (p[..., 0] + p[..., 1]) * p[..., 2]
    return (v - np.floor(v)).astype(np.float32)


def pixel_hash(h, w, dash=1):
    """Each pixel's bleed rank, 0..255 (uint8, h x w): the top byte of an
    integer hash of its streak, as mosh.frag computes it. A streak is a run
    of `dash` pixels along a row, each row's runs shifted by (37 y) mod
    dash, so the streaks do not line up into columns. uint32 arithmetic
    wraps the same way on both backends."""
    dash = max(1, int(dash))
    g = _HASH_CACHE.get((h, w, dash))
    if g is None:
        ys, xs = np.mgrid[0:h, 0:w]
        xs = (xs + (ys * 37) % dash) // dash
        v = ((xs.astype(np.uint32) * np.uint32(0x8DA6B343))
             ^ (ys.astype(np.uint32) * np.uint32(0xD8163841)))
        v ^= v >> np.uint32(16)
        v *= np.uint32(0x7FEB352D)
        v ^= v >> np.uint32(15)
        v *= np.uint32(0x846CA68B)
        v ^= v >> np.uint32(16)
        g = (v >> np.uint32(24)).astype(np.uint8)
        if len(_HASH_CACHE) >= 4:
            _HASH_CACHE.pop(next(iter(_HASH_CACHE)))
        _HASH_CACHE[(h, w, dash)] = g
    return g


def bleed_offset(salt):
    """The frame's turn of the bleed ranks: a pixel shows the live picture
    when (its rank - this) mod 256 is under the bleed weight, so each frame
    (`salt`) lights another scatter of pixels."""
    return (int(salt) * 157) & 255


def ragged_blocks(h, w, block, ragged, cell=1):
    """Each pixel's block (bx, by int32 planes, h x w) with the grid's
    edges frayed: the pixel is moved by an offset of at most `ragged`
    pixels each way, one offset per `cell` x `cell` cell from an integer
    hash (as mosh.frag computes it), clamped inside the picture, and takes
    the block it lands in. `ragged` 0 is the plain grid."""
    cell = max(1, int(cell))
    key = (h, w, block, ragged, cell)
    g = _RAGGED_CACHE.get(key)
    if g is None:
        ys, xs = np.mgrid[0:h, 0:w]
        if ragged > 0:
            v = ((((xs // cell).astype(np.uint32) * np.uint32(0x2C1B3C6D))
                  ^ ((ys // cell).astype(np.uint32) * np.uint32(0x297A2D39)))
                 + np.uint32(0x9E3779B9))
            v ^= v >> np.uint32(16)
            v *= np.uint32(0x7FEB352D)
            v ^= v >> np.uint32(15)
            v *= np.uint32(0x846CA68B)
            v ^= v >> np.uint32(16)
            span = np.uint32(2 * ragged + 1)
            jx = ((((v >> np.uint32(8)) & np.uint32(255)) * span) >> np.uint32(8))
            jy = (((v >> np.uint32(24)) * span) >> np.uint32(8))
            xs = np.clip(xs + jx.astype(np.int32) - ragged, 0, w - 1)
            ys = np.clip(ys + jy.astype(np.int32) - ragged, 0, h - 1)
        g = ((xs // block).astype(np.int32), (ys // block).astype(np.int32))
        if len(_RAGGED_CACHE) >= 4:
            _RAGGED_CACHE.pop(next(iter(_RAGGED_CACHE)))
        _RAGGED_CACHE[key] = g
    return g


def _smooth_axis(n, block, nb):
    """Per pixel along one axis: the block whose centre is at or before
    it (b0), the next one (b1) and how many pixels past b0's centre it
    lies (f, 0..block-1). Before the first centre and from the last one
    on, f is 0: the end block's drag."""
    s = np.arange(n, dtype=np.int32) - block // 2
    b0 = np.where(s < 0, 0, s // block)
    f = np.where(s < 0, 0, s - b0 * block)
    last = b0 >= nb - 1
    b0 = np.where(last, nb - 1, b0).astype(np.intp)
    f = np.where(last, 0, f).astype(np.int32)
    return b0, np.minimum(b0 + 1, nb - 1), f


def smooth_drags(vx, vy, h, w, block):
    """Each pixel's drag (dx, dy int32 planes, h x w) blended from the
    block drags (vx, vy, (bh, bw)) between the blocks' centres: the four
    centres around the pixel, weighted by whole pixels (block - f and f
    on each axis), the sum rounded half up to whole pixels by integer
    division, as mosh.frag computes it. The drags are held to the
    picture's size first (+-w, +-h)."""
    bh, bw = vx.shape
    bx0, bx1, fx = _smooth_axis(w, block, bw)
    by0, by1, fy = _smooth_axis(h, block, bh)
    d = block * block
    out = []
    for v, lim in ((vx, w), (vy, h)):
        v = np.clip(v, -lim, lim).astype(np.int32)
        # along each row of blocks first, then down: the same integer sum
        rows = v[:, bx0] * (block - fx)[None, :] + v[:, bx1] * fx[None, :]
        num = (rows[by0] * (block - fy)[:, None] + rows[by1] * fy[:, None])
        out.append((num + (SMOOTH_BIAS * d + d // 2)) // d - SMOOTH_BIAS)
    return out[0], out[1]


_RAGGED_CACHE = {}
_HASH_CACHE = {}
_GRID_CACHE = {}


def _grid(h, w):
    """The identity map of an h x w picture as int16 (x, y) planes."""
    g = _GRID_CACHE.get((h, w))
    if g is None:
        ys, xs = np.mgrid[0:h, 0:w]
        g = (xs.astype(np.int16), ys.astype(np.int16))
        if len(_GRID_CACHE) >= 4:
            _GRID_CACHE.pop(next(iter(_GRID_CACHE)))
        _GRID_CACHE[(h, w)] = g
    return g


def mosh_blocks(w, h, block):
    """(bw, bh) and each block's centre pixel (cx per column, cy per row):
    the block's middle, held inside the picture for a partial last block."""
    bw, bh = -(-w // block), -(-h // block)
    cx = np.minimum(np.arange(bw) * block + block // 2, w - 1)
    cy = np.minimum(np.arange(bh) * block + block // 2, h - 1)
    return bw, bh, cx, cy


def mosh_vectors(flow, w, h, block, dt, melt):
    """Per block: the whole-pixel drag (vx, vy int32, (bh, bw)) and whether
    the flow under its centre moves at all (bool). The flow texel under a
    centre is picked in integers, ((2 c + 1) F) / (2 W), as mosh.frag does;
    the drag is flow x size x (dt x melt), rounded half up in float32."""
    fh, fw = flow.shape[:2]
    _, _, cx, cy = mosh_blocks(w, h, block)
    tx = ((2 * cx + 1) * fw) // (2 * w)
    ty = ((2 * cy + 1) * fh) // (2 * h)
    f = np.asarray(flow, np.float32)[ty[:, None], tx[None, :]]
    moving = (f[..., 0] != 0) | (f[..., 1] != 0)
    k = np.float32(np.float32(dt) * np.float32(melt))
    half = np.float32(0.5)
    vx = np.floor(f[..., 0] * np.float32(w) * k + half).astype(np.int32)
    vy = np.floor(f[..., 1] * np.float32(h) * k + half).astype(np.int32)
    return vx, vy, moving


def mosh_reach(vx, vy, moving, reach=1):
    """Each block's drag after the reach: the longest drag (squared length,
    in whole pixels) among the block and its neighbours within `reach`
    blocks, and whether any of them moves. On a tie the block keeps its own
    drag, then the first neighbour in rows from the top, left to right, as
    mosh.frag scans them. Returns new (vx, vy, moving)."""
    r = int(reach)
    if r <= 0:
        return vx, vy, moving
    bh, bw = vx.shape
    pad = ((r, r), (r, r))
    planes = (np.pad(vx, pad), np.pad(vy, pad),
              np.pad(vx * vx + vy * vy, pad, constant_values=-1), np.pad(moving, pad))
    # the block itself first, then its neighbours in scan order: argmax
    # takes the first of equal lengths, which is the tie rule
    offs = [(0, 0)] + [(dy, dx) for dy in range(-r, r + 1)
                       for dx in range(-r, r + 1) if (dy, dx) != (0, 0)]
    near = [np.stack([a[r + dy:r + dy + bh, r + dx:r + dx + bw] for dy, dx in offs])
            for a in planes]
    pick = np.argmax(near[2], axis=0)[None]
    return (np.take_along_axis(near[0], pick, 0)[0],
            np.take_along_axis(near[1], pick, 0)[0], near[3].any(axis=0))


def mosh_thresholds(bw, bh, hold):
    """Per block, the ticks it must stay still before it shows the live
    picture again: (hold + SPREAD_S x its own hash) x TICK_HZ, float32."""
    hsh = _hash(np.arange(bw)[None, :], np.arange(bh)[:, None], 41.0)
    return ((np.float32(hold) + np.float32(SPREAD_S) * hsh)
            * np.float32(TICK_HZ)).astype(np.float32)


def mosh_wiped(w, h, block, wipe):
    """Bool (bh, bw): blocks whose centre lies inside `wipe` = (x, y, r):
    uv centre (y down) and radius in frame heights. None wipes nothing."""
    bw, bh, cx, cy = mosh_blocks(w, h, block)
    if wipe is None or wipe[2] <= 0:
        return np.zeros((bh, bw), bool)
    aspect = np.float32(w) / np.float32(h)
    ux = ((cx.astype(np.float32) + np.float32(0.5)) / np.float32(w) - np.float32(wipe[0])) * aspect
    uy = (cy.astype(np.float32) + np.float32(0.5)) / np.float32(h) - np.float32(wipe[1])
    d2 = ux[None, :] * ux[None, :] + uy[:, None] * uy[:, None]
    return d2 < np.float32(wipe[2]) * np.float32(wipe[2])


def bleed_weight(bleed, dt):
    """A bleed for one frame of `dt` seconds as a whole 0..256 weight:
    `bleed` is the share of a moving block's pixels that show the live
    picture in a 1/30 s frame, so a 60 fps loop bleeds the same per second."""
    b = min(max(float(bleed), 0.0), 1.0)
    return int(math.floor(256.0 * (1.0 - (1.0 - b) ** (max(dt, 0.0) * TICK_HZ)) + 0.5))


def mosh(prev, timer, live, flow, dt, ticks, melt, hold, block,
         freeze=False, wipe=None, bleed=0, reach=1, salt=0, dash=1,
         ragged=0, cell=1, smooth=False, block_bleed=False):
    """One frame of MOSH. `prev` is the last torn picture and `live` this
    frame's picture (RGB uint8, h x w); `timer` (uint8, bh x bw) counts each
    block's still ticks; `flow` is the shared flow (uv per second, any grid
    size); `ticks` is how many TICK_HZ ticks this frame closed (an int);
    `bleed` is a whole 0..256 weight (bleed_weight); `salt` picks this
    frame's scatter of bleeding streaks (bleed_offset), each `dash` pixels
    long (pixel_hash). `ragged` and `cell` fray the grid (ragged_blocks):
    each pixel is drawn by the block its offset lands in, while each
    block's timer stays its own. `smooth` drags each pixel by the block
    drags blended between their centres (smooth_drags) instead of by its
    block's own. `block_bleed` ranks whole blocks (pixel_hash of the block
    grid) instead of streaks, so a moving block bleeds all its pixels on
    the same frame.

    Each block takes the longest drag within `reach` blocks (mosh_reach)
    and moves when any of those blocks' centres moves. A moving block starts
    its timer again; a still one counts `ticks` more, up to TIMER_MAX (not
    while `freeze`: a closed pinch holds the tear). Blocks inside `wipe` (an
    open palm) are healed at once. A block whose timer reached its threshold
    shows `live`; the rest show `prev` read back along their drag, clamped
    at the frame's edge, and a moving one shows `live` instead on the
    pixels whose rank (pixel_hash, turned by bleed_offset(salt)) is under
    `bleed`: about bleed / 256 of them, never a blend of the two. Returns
    (out, timer), both new arrays."""
    h, w = live.shape[:2]
    bw, bh, _, _ = mosh_blocks(w, h, block)
    vx, vy, moving = mosh_reach(*mosh_vectors(flow, w, h, block, dt, melt), reach=reach)
    t = timer.astype(np.int32)
    if not freeze:
        t = np.minimum(t + int(ticks), TIMER_MAX)
    t[moving] = 0
    t[mosh_wiped(w, h, block, wipe)] = TIMER_MAX
    healed = t.astype(np.float32) >= mosh_thresholds(bw, bh, hold)
    timer = t.astype(np.uint8)
    if healed.all():
        return live.copy(), timer

    if ragged > 0:
        rbx, rby = ragged_blocks(h, w, block, ragged, cell)

        def px(a):
            return a[rby, rbx]
    else:
        def px(a):
            return np.repeat(np.repeat(a, block, 0), block, 1)[:h, :w]

    if vx.any() or vy.any():
        gx, gy = _grid(h, w)
        if smooth:
            dx, dy = (a.astype(np.int16) for a in smooth_drags(vx, vy, h, w, block))
        else:
            dx = px(np.clip(vx, -w, w).astype(np.int16))
            dy = px(np.clip(vy, -h, h).astype(np.int16))
        # clipped into int16 (a drag is never near that), the edge clamp is
        # the remap's own replicated border
        m = np.dstack([gx - dx, gy - dy])
        out = cv2.remap(prev, m, None, cv2.INTER_NEAREST,
                        borderMode=cv2.BORDER_REPLICATE)
    else:
        out = prev.copy()
    bleeding = moving & ~healed
    if block_bleed and bleed > 0 and bleeding.any():
        if bleed < 256:
            turned = pixel_hash(bh, bw, 1) - np.uint8(bleed_offset(salt))
            bleeding = bleeding & (turned < bleed)
        if bleeding.any():
            cv2.copyTo(live, px(bleeding.astype(np.uint8)), out)
    elif bleed > 0 and bleeding.any():
        # only the rows of blocks that bleed
        rows = np.flatnonzero(bleeding.any(axis=1))
        y0 = max(0, rows[0] * block - ragged)
        y1 = min(h, (rows[-1] + 1) * block + ragged)
        mask = px(bleeding.astype(np.uint8))[y0:y1]
        if bleed < 256:
            # uint8 wraps: (rank - offset) mod 256
            turned = pixel_hash(h, w, dash)[y0:y1] - np.uint8(bleed_offset(salt))
            mask = mask & (turned < bleed).astype(np.uint8)
        cv2.copyTo(live[y0:y1], mask, out[y0:y1])
    if healed.any():
        cv2.copyTo(live, px(healed.astype(np.uint8)), out)
    return out, timer


def jumped(luma, last):
    """Whether the brightness jumps between two flow luma planes: the
    flow's own fit (dtouch.flow.fit_brightness) finds a gain off 1 by more
    than JUMP[0] (either way, as a ratio) or a lift off 0 by more than
    JUMP[1]."""
    gain, lift = fit_brightness(luma, last)
    return (abs(math.log(gain)) > math.log1p(JUMP[0]) or abs(lift) > JUMP[1])


def hand_rules(hands, cam_w, cam_h, out_w, out_h, knobs):
    """MOSH's hands: (freeze, wipe) from the shared hands (dtouch.hands),
    with the palm moved from camera uv into the cover-cropped picture's uv.
    `knobs` is whether the pinch knobs are on (a pinch is a knob then)."""
    if hands is None or not getattr(hands, "count", 0):
        return False, None
    aspect = out_w / out_h
    if cam_w / cam_h > aspect:
        cw, ch = cam_h * aspect, float(cam_h)
    else:
        cw, ch = float(cam_w), cam_w / aspect
    x0, y0 = (cam_w - cw) / 2.0, (cam_h - ch) / 2.0
    freeze, wipe = False, None
    for hand in hands:
        if not hand.on:
            continue
        if not knobs and hand.pinch > PINCH:
            freeze = True
        elif hand.pinch < OPEN and hand.fist < OPEN and hand.facing > FACING:
            r = max(WIPE[1], WIPE[0] * hand.span) * cam_h / ch
            wipe = ((hand.x * cam_w - x0) / cw, (hand.y * cam_h - y0) / ch, r)
    return freeze, wipe


@dataclass
class MoshPlan:
    """One frame's MOSH values, drawn by RackMosh.plan(). Both backends
    consume the same plan. A backend starts clean (every block the live
    picture) on `fresh`, or when the last plan it applied was not the one
    before this (`seq`) and the other backend cannot hand over the torn
    picture it drew for that plan (RackMosh.handoff / adopt), so switching
    backends keeps the tear and never shows a stale one."""
    seq: int
    fresh: bool
    flow: np.ndarray               # float32 (FLOW_H, FLOW_W, 2), uv per second
    dt: float
    ticks: int
    melt: float                    # Melt times the style's gain
    hold: float
    block: int                     # output pixels
    reach: int
    bleed: int                     # 0..256 (bleed_weight)
    freeze: bool = False
    wipe: Optional[Tuple[float, float, float]] = None
    dash: int = 1                  # output pixels: a bleed streak's length
    ragged: int = 0                # output pixels the grid frays (0: crisp)
    cell: int = 1                  # output pixels: one fray offset's cell
    smooth: bool = False           # drags blended between block centres
    block_bleed: bool = False      # the bleed ranks whole blocks, not streaks


class RackMosh:
    """MOSH from frame to frame: the flow over the camera, the tick count,
    and the numpy backend's torn picture and timers.

        m = RackMosh()
        plan = m.plan(camera_bgr, dt, "tear", melt, hold, out_w, out_h)
        out = m.apply(picture_rgb, plan)       # or SignalRackGL.run(..., mosh=plan)

    `off()` forgets everything, so the next plan starts clean.

    In a dim, flat room the flow's deadband hides most motion, so the flow
    reads a contrast-stretched copy of the camera (`stretched`): `stretch`
    is the gain it used on the last frame (1 when it reads the camera as it
    is)."""

    def __init__(self):
        self.flow = FlowField()
        self.seq = 0
        self.off()

    def off(self):
        self.flow.reset()
        self.luma = None          # the last camera frame's luma plane
        self.lo = self.spread = self.noise = None    # eased, for the stretch
        self.stretch = 1.0
        self.ticks = 0.0          # TICK_HZ ticks not yet counted, a fraction
        self.key = None           # (block, reach, size): a change starts clean
        self.prev = None          # the numpy backend's torn picture...
        self.timer = None         # ...its block timers...
        self.last_seq = None      # ...and the plan it applied last
        self.block = None         # that plan's block
        self.donor = None         # (seq, block, read): the GPU's last tear

    def stretched(self, luma, dt):
        """The luma plane the flow reads: `luma` itself, or in a dim, flat
        room its contrast stretched up from the eased 2nd percentile by the
        gain that brings the eased spread to STRETCH[0], held to STRETCH[1]
        and to what keeps the eased noise under STRETCH_NOISE. The noise
        eases up at once and down slowly, so a noisy frame cuts the gain
        straight away. Under a gain of 1.05 the plane is passed through
        untouched."""
        lo, hi = np.percentile(luma[::2, ::2], (2.0, 98.0))
        k = 1.0 - math.exp(-dt / STRETCH_TAU_S)
        if self.lo is None:
            self.lo, self.spread = float(lo), float(hi - lo)
        else:
            self.lo += (float(lo) - self.lo) * k
            self.spread += (float(hi - lo) - self.spread) * k
        if self.luma is not None:
            d = cv2.GaussianBlur(luma - self.luma, (0, 0), 1.2)
            noise = 1.4826 * float(np.median(np.abs(d - np.median(d)))) / math.sqrt(2.0)
            self.noise = noise if self.noise is None else max(noise, self.noise * (1.0 - k))
        if self.noise is None:
            self.stretch = 1.0
            return luma
        target, most = STRETCH
        g = min(most, target / max(self.spread, 1e-3),
                STRETCH_NOISE / max(self.noise, 1e-9))
        if g < 1.05:
            self.stretch = 1.0
            return luma
        self.stretch = g
        lo = np.float32(self.lo)
        return np.clip((luma - lo) * np.float32(g) + lo, 0.0, 1.0)

    def plan(self, camera_bgr, dt, style, melt, hold, out_w, out_h,
             freeze=False, wipe=None, soft=False):
        """Read the camera once (cropped to the output's aspect) and return
        this frame's MoshPlan for an `out_w` x `out_h` picture. `soft` asks
        for a soft tear: frayed edges, smooth drags and whole blocks
        bleeding (SOFT_BLEED) instead of pixels."""
        dt = clamp_dt(dt)
        s = style_of(style)
        luma = flow_luma(cover_crop(camera_bgr, out_w / out_h))
        if self.luma is not None and jumped(luma, self.luma):
            self.flow.reset()
        seen = self.stretched(luma, dt)
        self.luma = luma
        self.flow.step_luma(seen, None, dt)
        block, reach = block_px(out_h, s), int(s["reach"])
        key = (block, reach, int(out_w), int(out_h))
        fresh = key != self.key
        self.key = key
        # whole ticks this frame; the fraction carries over. The small
        # allowance keeps 1/30 s from reading as 0.9999 of a tick.
        self.ticks += dt * TICK_HZ
        ticks = int(math.floor(self.ticks + 1e-6))
        self.ticks -= ticks
        self.seq += 1
        return MoshPlan(seq=self.seq, fresh=fresh,
                        flow=np.ascontiguousarray(self.flow.flow, np.float32),
                        dt=dt, ticks=ticks,
                        melt=float(np.clip(melt, *MELT)) * float(s["melt"]),
                        hold=float(np.clip(hold, *HOLD)), block=block, reach=reach,
                        bleed=bleed_weight(SOFT_BLEED if soft else s["bleed"], dt),
                        freeze=bool(freeze), wipe=wipe,
                        dash=max(1, int(round(out_h / float(DASH_ROWS)))),
                        ragged=block if soft else 0,
                        cell=max(1, block // SOFT_CELL) if soft else 1,
                        smooth=bool(soft), block_bleed=bool(soft))

    def handoff(self, seq, block):
        """The numpy backend's torn picture and block timers, (rgb, timer),
        when the last plan it applied is `seq` with `block`; else None. The
        GPU backend starts from them instead of starting clean."""
        if self.prev is None or self.last_seq != seq or self.block != block:
            return None
        return self.prev, self.timer

    def adopt(self, seq, block, read):
        """The GPU backend applied plan `seq` with `block`; `read()` reads
        its torn picture back as (rgb, timer). The next apply() of the plan
        after `seq` starts from it, so the tear survives a change of
        backend. Read only then: one readback at the change, none a frame."""
        self.donor = (seq, block, read)

    def _take_donor(self, live, plan):
        donor, self.donor = self.donor, None
        if (donor is None or plan.fresh or donor[0] != plan.seq - 1
                or donor[1] != plan.block):
            return
        try:
            rgb, timer = donor[2]()
        except Exception:         # noqa: BLE001 - the GPU went away: start clean
            return
        bw, bh, _, _ = mosh_blocks(live.shape[1], live.shape[0], plan.block)
        if rgb.shape == live.shape and timer.shape == (bh, bw):
            self.prev, self.timer = rgb, timer
            self.last_seq, self.block = donor[0], donor[1]

    def apply(self, live, plan):
        """The numpy backend: tear `live` (RGB uint8) by `plan`; returns the
        torn picture, a new array."""
        if self.last_seq != plan.seq - 1:
            self._take_donor(live, plan)
        self.donor = None
        if (plan.fresh or self.prev is None or self.last_seq != plan.seq - 1
                or self.prev.shape != live.shape):
            bw, bh, _, _ = mosh_blocks(live.shape[1], live.shape[0], plan.block)
            self.prev = live.copy()
            self.timer = np.full((bh, bw), TIMER_MAX, np.uint8)
        out, self.timer = mosh(self.prev, self.timer, live, plan.flow, plan.dt,
                               plan.ticks, plan.melt, plan.hold, plan.block,
                               plan.freeze, plan.wipe, plan.bleed, plan.reach,
                               plan.seq, plan.dash, plan.ragged, plan.cell,
                               plan.smooth, plan.block_bleed)
        self.prev = out
        self.last_seq, self.block = plan.seq, plan.block
        return out

    def step(self, live, camera_bgr, dt, style, melt, hold, freeze=False, wipe=None):
        """plan() then apply() for a picture the size of `live`."""
        h, w = live.shape[:2]
        return self.apply(live, self.plan(camera_bgr, dt, style, melt, hold, w, h,
                                          freeze, wipe))
