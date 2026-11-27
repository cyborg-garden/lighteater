"""Output flash limiter: a hard floor on the frame that leaves the shell.

WCAG 2.3.1 (three flashes or below threshold): no more than three general
flashes in any one second. A general flash is a pair of opposing changes in
relative luminance of 10% or more of full white, where the darker side is
below 0.80, over more than a small area of the picture.

The key budget in the shell (one full-frame change per half second) covers
what a person's fingers can ask for. This covers what actually reaches the
projector, whoever asked: a mode, the glitch rack, a parameter swung back
and forth by an agent, a cue list. It measures the outgoing frame and it is
always on. Nothing turns it off: there is no flag for it and no setting,
by design.

How it works
------------
The frame is measured on a grid of cells, 16 x 9 at 720p and up (fewer on
a smaller frame, so a cell never shrinks below about 64 pixels a side). Each
cell's relative luminance is the mean, in linear light, of a fixed random
set of its pixels (random so a regular dither pattern cannot alias against
the sampling; fixed so a still picture measures the same every frame). Each
cell tracks its own swings: a rise of 0.10 above its running low, or a fall
of 0.10 below its running high, alternately, with the times of its last
swings.

A cell with six swings inside the last second is at the floor. A frame
passes untouched, as the same array, unless enough of the picture is at the
floor (`AREA`, the share WCAG's small-area allowance leaves) and the frame
would brighten any of those cells into another swing. Then the output is
slewed toward the frame that was sent last, by the largest step that keeps
those cells from registering the swing, and held there until the earlier
swings age out.

Only brightening is ever held back. A frame that gets darker always passes:
a cut to black is the safety move, and the dark is the safe side to wait on.
That leaves at most six swings ending on a rise in any second, three full
flashes, plus one final fall.
"""
from __future__ import annotations

import time

import cv2
import numpy as np

MAX_FLASHES_PER_S = 3
WINDOW_S = 1.0
SWING = 0.10               # a change of 10% of full relative luminance...
DARK_CEILING = 0.80        # ...whose darker side is below this
GRID = (16, 9)             # most cells across, down
CELL_PX = 64               # ...and the smallest a cell's side may get
SAMPLES = 384              # fixed random pixels measured per cell
# The share of the picture that must be over budget before the frame is
# touched: a quarter of a 10-degree field at the usual viewing geometry, the
# area under which WCAG does not call a flash general. 4 cells of 144.
AREA = 0.028
MAX_SWINGS = 2 * MAX_FLASHES_PER_S
# How far toward the new frame a held output may step, tried largest first.
STEPS = (0.5, 0.25, 0.12, 0.06)
_SLOTS = 8                 # swing times remembered per cell (more than MAX_SWINGS)
_EPS = 1e-6                # a swing exactly WINDOW_S old has aged out

# sRGB (0..255) to linear light, and the luminance weights (Rec. 709).
_v = np.arange(256, dtype=np.float64) / 255.0
_LINEAR = np.where(_v <= 0.04045, _v / 12.92,
                   ((_v + 0.055) / 1.055) ** 2.4).astype(np.float32)
_R, _G, _B = (_LINEAR * w for w in (0.2126, 0.7152, 0.0722))
del _v


def relative_luminance(rgb):
    """Relative luminance (0..1) of uint8 RGB pixels, shape (..., 3)."""
    return _R[rgb[..., 0]] + _G[rgb[..., 1]] + _B[rgb[..., 2]]


def grid_for(shape):
    """(cells across, cells down) for a frame of this shape."""
    h, w = shape[:2]
    return (min(max(w // CELL_PX, 2), GRID[0]),
            min(max(h // CELL_PX, 2), GRID[1]))


class FlashLimiter:
    """Limits the outgoing picture to `MAX_FLASHES_PER_S` general flashes.

    `process(frame, now)` returns the frame to send. A frame that does not
    push the picture over the floor is returned as the same object, never
    copied or altered.
    """

    def __init__(self, clock=time.monotonic):
        self._clock = clock
        self._shape = None
        self._ys = self._xs = self._flat = None
        self._grid = GRID
        self._min_cells = 4
        self._reset()
        self.frames = 0            # frames measured
        self.limited_frames = 0    # frames that were slewed or held
        self.active = False        # was the last frame limited?
        self.luminance = 0.0       # mean relative luminance of the last frame sent

    # ----- state -----
    def _reset(self):
        n = self._grid[0] * self._grid[1]
        self._lo = None                           # running low per cell
        self._hi = None                           # running high per cell
        self._dir = np.zeros(n, np.int8)          # +1 last swing was a rise
        self._times = np.full((n, _SLOTS), -np.inf)
        self._slot = np.zeros(n, np.intp)
        self._prev = None                         # the last frame sent (kept
        self._prev_px = None                      # only while near the floor)
        self._bufs = [None, None]
        self._buf_i = 0

    def _bind(self, shape):
        """Pick the fixed sample pixels for this frame size."""
        h, w = shape[:2]
        gx, gy = self._grid = grid_for(shape)
        self._min_cells = max(1, int(round(AREA * gx * gy)))
        rng = np.random.default_rng(20261127)
        ys = np.empty((gx * gy, SAMPLES), np.intp)
        xs = np.empty((gx * gy, SAMPLES), np.intp)
        for cy in range(gy):
            y0, y1 = cy * h // gy, max((cy + 1) * h // gy, cy * h // gy + 1)
            for cx in range(gx):
                x0, x1 = cx * w // gx, max((cx + 1) * w // gx, cx * w // gx + 1)
                i = cy * gx + cx
                ys[i] = np.minimum(rng.integers(y0, y1, SAMPLES), h - 1)
                xs[i] = np.minimum(rng.integers(x0, x1, SAMPLES), w - 1)
        self._ys, self._xs, self._shape = ys, xs, tuple(shape)
        self._flat = ys * w + xs
        self._reset()

    def _sample(self, frame):
        """The measured pixels, (cells, SAMPLES, 3) uint8."""
        if frame.flags.c_contiguous:
            return np.take(frame.reshape(-1, 3), self._flat, axis=0)
        return frame[self._ys, self._xs]

    @staticmethod
    def _cells(px):
        return relative_luminance(px).mean(axis=1)

    def _swings(self, lum):
        """What this luminance would do to each cell: (lo, hi, rise, fall).
        Reads state, changes nothing."""
        if self._lo is None:
            z = np.zeros(lum.shape, bool)
            return lum, lum, z, z
        lo = np.minimum(self._lo, lum)
        hi = np.maximum(self._hi, lum)
        rise = (self._dir <= 0) & (lum - lo >= SWING) & (lo < DARK_CEILING)
        fall = (self._dir >= 0) & (hi - lum >= SWING) & (lum < DARK_CEILING)
        fall &= ~rise
        return lo, hi, rise, fall

    def _at_floor(self, now):
        """The cells that already have MAX_SWINGS inside the last second."""
        return (now - self._times < WINDOW_S - _EPS).sum(axis=1) >= MAX_SWINGS

    def _over(self, lum, floor):
        """Would sending this luminance put the picture over the limit?
        Only when enough of it is at the floor to be a general flash, and
        this frame would brighten one of those cells into another swing.
        Cells flashing out of step with each other still add up: what counts
        is how much of the picture is at the floor, not how many cells rise
        on this one frame."""
        if int(floor.sum()) < self._min_cells:
            return False
        return bool((self._swings(lum)[2] & floor).any())

    def _commit(self, lum, now):
        lo, hi, rise, fall = self._swings(lum)
        swung = rise | fall
        if swung.any():
            idx = np.nonzero(swung)[0]
            self._times[idx, self._slot[idx]] = now
            self._slot[idx] = (self._slot[idx] + 1) % _SLOTS
            self._dir[rise] = 1
            self._dir[fall] = -1
            # a swing starts a fresh run from where it landed
            lo = np.where(swung, lum, lo)
            hi = np.where(swung, lum, hi)
        self._lo, self._hi = lo, hi
        self.luminance = float(lum.mean())

    def _near_floor(self, now):
        return int(self._at_floor(now).sum()) >= self._min_cells

    # ----- the one entry point -----
    def process(self, frame, now=None):
        """The frame to send for `frame` at time `now` (seconds)."""
        if (not isinstance(frame, np.ndarray) or frame.dtype != np.uint8
                or frame.ndim != 3 or frame.shape[2] != 3):
            return frame
        if now is None:
            now = self._clock()
        if frame.shape != self._shape:
            self._bind(frame.shape)
        px = self._sample(frame)
        lum = self._cells(px)
        floor = self._at_floor(now)
        self.frames += 1
        if not self._over(lum, floor):
            out, self.active = frame, False
            self._commit(lum, now)
        else:
            out, px = self._hold(frame, px, floor, now)
            self.active = True
            self.limited_frames += 1
        # Keep a copy of what was sent only while enough cells sit at the
        # floor: that is the only time the next frame can need it, and a
        # picture that is nowhere near flashing pays for no copy at all.
        if self._near_floor(now):
            if out is frame:
                out_copy = self._buffer(frame.shape)
                np.copyto(out_copy, frame)
                self._prev = out_copy
            else:
                self._prev = out
            self._prev_px = px
        else:
            self._prev = self._prev_px = None
        return out

    def _buffer(self, shape):
        """One of two frame buffers this limiter owns, alternately, so the
        frame being built never overwrites the one it is slewing from."""
        self._buf_i ^= 1
        buf = self._bufs[self._buf_i]
        if buf is None or buf.shape != tuple(shape):
            buf = self._bufs[self._buf_i] = np.empty(shape, np.uint8)
        return buf

    def _hold(self, frame, px, floor, now):
        """Slew toward the last frame sent, by the largest step that keeps
        the blocked cells from registering their swing. Returns (out, its
        sampled pixels)."""
        prev, prev_px = self._prev, self._prev_px
        if prev is None or prev.shape != frame.shape:
            # Not reachable while the copy rule in process() holds; if it
            # ever is, the dark is the safe side.
            out = self._buffer(frame.shape)
            out[:] = 0
            opx = self._sample(out)
            self._commit(self._cells(opx), now)
            return out, opx
        a_f = prev_px.astype(np.float32)
        b_f = px.astype(np.float32)
        out = self._buffer(frame.shape)
        if out is prev:                        # never build over the source
            out = self._buffer(frame.shape)
        for step in STEPS:
            guess = np.rint(a_f + (b_f - a_f) * step).astype(np.uint8)
            if self._over(self._cells(guess), floor):
                continue
            cv2.addWeighted(prev, 1.0 - step, frame, step, 0.0, dst=out)
            opx = self._sample(out)             # measure what is really sent
            lum = self._cells(opx)
            if not self._over(lum, floor):
                self._commit(lum, now)
                return out, opx
        # no step is small enough: send the last frame again, unchanged
        self._commit(self._cells(prev_px), now)
        return prev, prev_px

    def info(self):
        """For status: what the floor is and whether it is acting."""
        return {"max_flashes_per_s": MAX_FLASHES_PER_S, "can_disable": False,
                "active": bool(self.active),
                "limited_frames": int(self.limited_frames),
                "frames": int(self.frames)}
