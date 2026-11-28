"""Circuit Bender's post effects on the CPU: the pixel sort, COPY and SPLIT,
and the long exposure's running average.

- `sort_runs` is the classic threshold pixel sort (every stretch of a row or
  column whose brightness sits inside a band is sorted dark to light, stably).
  A port of the browser's sort.js, held byte-identical to it by the goldens.
- `post` is `dtouch/shaders/bender/post.frag` (COPY: block runs and echoed
  bands; SPLIT: chromatic aberration) in numpy. The shader is what the
  browser runs on the GPU; this is the same rule for the desktop's headless
  pipeline. The hash is evaluated in float32 like the shader's; on the GPU
  tested (tests/test_bender_shared.py) the two agree pixel for pixel, but a
  GPU may round its last place differently, so the goldens do not cover it.
  The COPY map depends only on the size, amount and seed (which changes a
  few times a second), so it is built once and reused (`_COPY_CACHE`).
- `fold` is `dtouch/shaders/bender/stack.frag`'s running mean, without the
  RGBA8 dither (the desktop stacks in float32).
- `mosh` is `dtouch/shaders/bender/mosh.frag` in numpy: one frame of MOSH,
  the tear that follows the performer's motion (dtouch.bender, MOSH_*).
  Its block vectors are whole pixels and its timer whole ticks, so the
  lookup is exact; only the hash and the heal threshold are float32, as in
  `post`. `Mosh` carries its state from frame to frame and runs the shared
  flow (dtouch.flow) on the camera.

"pixel sort", "copy fx" and "chromatic aberration" are names from the
CyberShot Cam guide's web gallery (@lixofuturista / @cebolander); these are
independent implementations of the general techniques, not that project's
code.
"""
from __future__ import annotations

import math

import cv2
import numpy as np

from . import bender as B
from .flow import FlowField, clamp_dt, fit_brightness, flow_luma


def _luma(rgb):
    """Rec. 601 luma in 0..255, integer maths (x 1024), as sort.js."""
    r = rgb[..., 0].astype(np.int32)
    g = rgb[..., 1].astype(np.int32)
    b = rgb[..., 2].astype(np.int32)
    return (306 * r + 601 * g + 117 * b) >> 10


def sort_runs(px, lo, hi, direction="rows"):
    """Sort RGB uint8 `px` (h, w, 3) in place. `lo`..`hi` (inclusive) is the
    brightness band a run must stay inside; `direction` is 'rows' or
    'columns'. Runs shorter than 2 are left alone; equal brightness keeps its
    order. Returns the number of runs sorted."""
    view = px if direction != "columns" else px.transpose(1, 0, 2)
    lines, length = view.shape[:2]
    flat = view.reshape(lines * length, -1) if view.flags.c_contiguous else None
    work = view.reshape(lines * length, -1) if flat is not None else view.copy().reshape(lines * length, -1)
    y = _luma(work)
    inband = ((y >= lo) & (y <= hi)).reshape(lines, length)
    start = inband.copy()
    start[:, 1:] &= ~inband[:, :-1]
    run_id = np.cumsum(start.reshape(-1))            # unique per run, in order
    idx = np.flatnonzero(inband.reshape(-1))
    if idx.size == 0:
        return 0
    ids = run_id[idx]
    lens = np.bincount(ids)
    runs = int(np.count_nonzero(lens >= 2))
    order = np.argsort(ids.astype(np.int64) * 256 + y[idx], kind="stable")
    work[idx] = work[idx[order]]
    if flat is None:
        view[...] = work.reshape(view.shape)
    return runs


def _hash(x, y, z):
    """post.frag's hash, in float32."""
    p = np.stack(np.broadcast_arrays(np.float32(x), np.float32(y), np.float32(z)), -1).astype(np.float32)
    p = p * np.array([0.1031, 0.1030, 0.0973], dtype=np.float32)
    p = p - np.floor(p)
    d = (p * (p[..., [1, 0, 2]] + np.float32(33.33))).sum(-1, dtype=np.float32)
    p = p + d[..., None]
    v = (p[..., 0] + p[..., 1]) * p[..., 2]
    return (v - np.floor(v)).astype(np.float32)


def _copy_src(h, w, copy, seed, block):
    """post.frag copySrc for every pixel: (sy, sx) index planes."""
    ys, xs = np.mgrid[0:h, 0:w]
    sy, sx = ys.copy(), xs.copy()
    if copy <= 0:
        return sy, sx
    bw, bh = -(-w // block), -(-h // block)
    bx = np.arange(bw)
    by = np.arange(bh)
    start = 0.16 * copy
    starts = _hash(bx[None, :], by[:, None], seed) < start          # (bh, bw)
    run_len = 2 + (_hash(bx[None, :], by[:, None], seed + 7.13) * 9.0).astype(np.int32)
    # per block: the run start it repeats, if any (searching up to 10 left)
    src_bx = bx[None, :].repeat(bh, 0).copy()
    done = starts.copy()                                             # starts never copy
    for k in range(1, 11):
        s = bx - k
        valid = s >= 0
        sc = np.clip(s, 0, None)
        hit = ~done & valid[None, :] & starts[:, sc]
        take = hit & (k <= run_len[:, sc])
        src_bx[take] = sc[None, :].repeat(bh, 0)[take]
        done |= hit | ~valid[None, :]
    echo = _hash(-3.0, by, seed + 1.7) < 0.1 * copy                  # per block row
    up = block * (1 + (_hash(-5.0, by, seed) * 3.0).astype(np.int32))
    bxi = xs // block
    byi = ys // block
    moved = src_bx[byi, bxi] != bxi
    sx = np.where(moved, src_bx[byi, bxi] * block + xs % block, xs)
    echo_px = echo[byi] & ~moved
    sy = np.where(echo_px, np.maximum(0, ys - up[byi]), ys)
    return sy, sx


_COPY_CACHE = {}
_COPY_CACHE_MAX = 4


def _copy_maps(h, w, copy, seed, block):
    """The COPY map as cv2.remap fixed-point maps, cached on everything it
    depends on. The seed changes on each cut (a few times a second), so a
    frame almost always reuses the last map: building it is about 20 ms at
    the working size, a NEAREST remap through it well under 1. The maps are
    whole pixels, so the remap is an exact lookup."""
    key = (h, w, float(copy), float(seed), int(block))
    maps = _COPY_CACHE.get(key)
    if maps is None:
        sy, sx = _copy_src(h, w, copy, seed, block)
        # one CV_16SC2 map of whole-pixel (x, y), no fraction table
        maps = (np.ascontiguousarray(np.dstack([np.clip(sx, 0, w - 1),
                                                np.clip(sy, 0, h - 1)]).astype(np.int16)),
                None)
        if len(_COPY_CACHE) >= _COPY_CACHE_MAX:
            _COPY_CACHE.pop(next(iter(_COPY_CACHE)))
        _COPY_CACHE[key] = maps
    return maps


def post(rgb, split=0.0, copy=0.0, seed=0.5, block=16):
    """COPY then SPLIT on RGB uint8 (h, w, 3); returns new pixels (or `rgb`
    itself when both are off). SPLIT takes red from `split` pixels right and
    blue from as far left of the copied picture, clamped at the frame edge.
    That is post.frag's rule exactly: it clamps the split's sample point
    into the frame, then looks it up through COPY."""
    s = int(np.floor(float(split) + 0.5))
    if s == 0 and copy <= 0:
        return rgb
    h, w = rgb.shape[:2]
    if copy > 0:
        m1, m2 = _copy_maps(h, w, copy, seed, block)
        rgb = cv2.remap(rgb, m1, m2, cv2.INTER_NEAREST)
    if not s:
        return rgb
    xs = np.arange(w)
    out = rgb.copy()
    out[..., 0] = rgb[:, np.clip(xs + s, 0, w - 1), 0]
    out[..., 2] = rgb[:, np.clip(xs - s, 0, w - 1), 2]
    return out


def fold(stack, cur, alpha):
    """stack.frag's running mean: mix(stack, cur, alpha), float32, updated in
    place (cv2.accumulateWeighted) and returned. `stack` None starts a fresh
    exposure. `show` turns it back into display pixels."""
    if stack is None or alpha >= 1.0 or stack.shape != cur.shape:
        return cur.astype(np.float32)
    cv2.accumulateWeighted(cur, stack, float(alpha))
    return stack


def show(stack):
    """A float32 stack as uint8 pixels, rounded and saturated."""
    return cv2.convertScaleAbs(stack)


# ----- MOSH -----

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


def mosh_reach(vx, vy, moving, reach=None):
    """Each block's drag after the reach: the longest drag (squared length,
    in whole pixels) among the block and its neighbours within `reach`
    blocks (B.MOSH_REACH), and whether any of them moves. On a tie the block
    keeps its own drag, then the first neighbour in rows from the top, left
    to right, as mosh.frag scans them. Returns new (vx, vy, moving)."""
    r = B.MOSH_REACH if reach is None else int(reach)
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
    """Per block, the ticks it must stay still before it shows the live bend
    again: (hold + MOSH_SPREAD_S x its own hash) x MOSH_TICK_HZ, float32."""
    hsh = _hash(np.arange(bw)[None, :], np.arange(bh)[:, None], 41.0)
    return ((np.float32(hold) + np.float32(B.MOSH_SPREAD_S) * hsh)
            * np.float32(B.MOSH_TICK_HZ)).astype(np.float32)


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
    """MOSH's bleed for one frame of `dt` seconds as a whole 0..256 weight:
    `bleed` is the share of the live bend a moving block takes in a 1/30 s
    frame, so a 60 fps loop bleeds the same per second."""
    b = min(max(float(bleed), 0.0), 1.0)
    return int(math.floor(256.0 * (1.0 - (1.0 - b) ** (max(dt, 0.0) * B.MOSH_TICK_HZ)) + 0.5))


def mosh(prev, timer, bent, flow, dt, ticks, melt, hold, block,
         freeze=False, wipe=None, bleed=0):
    """One frame of MOSH. `prev` is the last output and `bent` this frame's
    bend (RGB uint8, h x w); `timer` (uint8, bh x bw) counts each block's
    still ticks; `flow` is the shared flow (uv per second, any grid size);
    `ticks` is how many MOSH_TICK_HZ ticks this frame closed (an int);
    `bleed` is a whole 0..256 weight (bleed_weight).

    Each block takes the longest drag within MOSH_REACH blocks (mosh_reach)
    and moves when any of those blocks' centres moves. A moving block starts
    its timer again; a still one counts `ticks` more, up to MOSH_TIMER_MAX
    (not while `freeze`: a closed pinch holds the tear). Blocks inside
    `wipe` (an open palm) are healed at once. A block whose timer reached
    its threshold shows `bent`; the rest show `prev` read back along their
    drag, clamped at the frame's edge, and a moving one takes `bleed` / 256
    of the bend on top, in integers:
    (held x (256 - bleed) + bent x bleed + 128) >> 8. Returns (out, timer),
    both new arrays."""
    h, w = bent.shape[:2]
    bw, bh, _, _ = mosh_blocks(w, h, block)
    vx, vy, moving = mosh_reach(*mosh_vectors(flow, w, h, block, dt, melt))
    t = timer.astype(np.int32)
    if not freeze:
        t = np.minimum(t + int(ticks), B.MOSH_TIMER_MAX)
    t[moving] = 0
    t[mosh_wiped(w, h, block, wipe)] = B.MOSH_TIMER_MAX
    healed = t.astype(np.float32) >= mosh_thresholds(bw, bh, hold)
    timer = t.astype(np.uint8)
    if healed.all():
        return bent.copy(), timer

    def px(a):
        return np.repeat(np.repeat(a, block, 0), block, 1)[:h, :w]

    if vx.any() or vy.any():
        gx, gy = _grid(h, w)
        # clipped into int16 (a drag is never near that), the edge clamp is
        # the remap's own replicated border
        m = np.dstack([gx - px(np.clip(vx, -w, w).astype(np.int16)),
                       gy - px(np.clip(vy, -h, h).astype(np.int16))])
        out = cv2.remap(prev, m, None, cv2.INTER_NEAREST,
                        borderMode=cv2.BORDER_REPLICATE)
    else:
        out = prev.copy()
    bleeding = moving & ~healed
    if bleed > 0 and bleeding.any():
        # only the rows of blocks that bleed; the sum stays under 2^16
        rows = np.flatnonzero(bleeding.any(axis=1))
        y0, y1 = rows[0] * block, min(h, (rows[-1] + 1) * block)
        mixed = cv2.addWeighted(out[y0:y1].astype(np.uint16), 256 - bleed,
                                bent[y0:y1].astype(np.uint16), bleed, 128)
        mixed = (mixed >> 8).astype(np.uint8)
        cv2.copyTo(mixed, px(bleeding.astype(np.uint8))[y0:y1], out[y0:y1])
    if healed.any():
        cv2.copyTo(bent, px(healed.astype(np.uint8)), out)
    return out, timer


def jumped(luma, last):
    """Whether the brightness jumps between two flow luma planes: the
    flow's own fit (dtouch.flow.fit_brightness) finds a gain off 1 by more
    than B.MOSH_JUMP[0] (either way, as a ratio) or a lift off 0 by more
    than B.MOSH_JUMP[1]."""
    gain, lift = fit_brightness(luma, last)
    return (abs(math.log(gain)) > math.log1p(B.MOSH_JUMP[0])
            or abs(lift) > B.MOSH_JUMP[1])


class Mosh:
    """MOSH from frame to frame: the last output, the block timers, the
    shared flow over the camera, and the tick count.

        m = Mosh()
        out = m.step(bent, camera_bgr, dt, melt, hold, block)

    `camera_bgr` is the camera cropped to the bend's aspect. The first frame,
    a new size or a new block size starts clean: every block healed, so
    turning MOSH on never shows a frozen picture.

    A frame whose brightness jumps from the last (`jumped`, B.MOSH_JUMP)
    starts the flow again, so it reads no motion that frame. The flow's
    brightness fit cannot explain a texel that only just clipped, and a
    pulsing light on blown highlights would otherwise read as motion and
    leave a lasting tear on a performer who stands still.

    In a dim, flat room the flow's deadband hides most motion, so the flow
    reads a contrast-stretched copy of the camera (`stretched`): `stretch`
    is the gain it used on the last frame (1 when it reads the camera as
    it is)."""

    def __init__(self):
        self.flow = FlowField()
        self.reset()

    def reset(self):
        self.flow.reset()
        self.luma = None          # the last camera frame's luma plane
        self.lo = self.spread = self.noise = None    # eased, for the stretch
        self.stretch = 1.0
        self.prev = None
        self.timer = None
        self.block = None
        self.ticks = 0.0          # MOSH_TICK_HZ ticks not yet counted, a fraction

    def stretched(self, luma, dt):
        """The luma plane the flow reads: `luma` itself, or in a dim, flat
        room its contrast stretched up from the eased 2nd percentile by
        the gain that brings the eased spread to MOSH_STRETCH[0], held to
        MOSH_STRETCH[1] and to what keeps the eased noise under
        MOSH_STRETCH_NOISE. The noise eases up at once and down slowly, so
        a noisy frame cuts the gain straight away. Under a gain of 1.05 the
        plane is passed through untouched."""
        lo, hi = np.percentile(luma[::2, ::2], (2.0, 98.0))
        k = 1.0 - math.exp(-dt / B.MOSH_STRETCH_TAU_S)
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
        target, most = B.MOSH_STRETCH
        g = min(most, target / max(self.spread, 1e-3),
                B.MOSH_STRETCH_NOISE / max(self.noise, 1e-9))
        if g < 1.05:
            self.stretch = 1.0
            return luma
        self.stretch = g
        lo = np.float32(self.lo)
        return np.clip((luma - lo) * np.float32(g) + lo, 0.0, 1.0)

    def step(self, bent, camera_bgr, dt, melt, hold, block, freeze=False,
             wipe=None, bleed=0.0):
        dt = clamp_dt(dt)
        luma = flow_luma(camera_bgr)
        if self.luma is not None and jumped(luma, self.luma):
            self.flow.reset()
        seen = self.stretched(luma, dt)
        self.luma = luma
        self.flow.step_luma(seen, None, dt)
        h, w = bent.shape[:2]
        if (self.prev is None or self.prev.shape != bent.shape
                or self.block != block):
            bw, bh, _, _ = mosh_blocks(w, h, block)
            self.prev = bent.copy()
            self.timer = np.full((bh, bw), B.MOSH_TIMER_MAX, np.uint8)
            self.block = block
        # whole ticks this frame; the fraction carries over. The small
        # allowance keeps 1/30 s from reading as 0.9999 of a tick.
        self.ticks += dt * B.MOSH_TICK_HZ
        ticks = int(math.floor(self.ticks + 1e-6))
        self.ticks -= ticks
        out, self.timer = mosh(self.prev, self.timer, bent, self.flow.flow, dt,
                               ticks, melt, hold, block, freeze, wipe,
                               bleed_weight(bleed, dt))
        self.prev = out
        return out
