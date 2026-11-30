"""Output flash limiter: a hard floor on the frame that leaves the shell.

WCAG 2.3.1 (three flashes or below threshold): no more than three flashes in
any one second, over more than a small area of the picture. Both kinds of
flash WCAG defines are measured:

- a general flash: a pair of opposing changes in relative luminance of 10%
  or more of full white, where the darker side is below 0.80;
- a red flash: a pair of opposing transitions involving a saturated red
  (R / (R + G + B) of 0.8 or more), where R - G - B changes by 20 / 320 or
  more each way.

The key budget in the shell (one full-frame change per half second) covers
what a person's fingers can ask for. This covers what actually reaches the
projector, whoever asked: a mode, the glitch rack, a parameter swung back
and forth by an agent, a cue list. It measures the outgoing frame and it is
always on. Nothing turns it off: there is no flag for it and no setting,
by design.

How it works
------------
Every pixel of the frame is measured, in linear light, and averaged into
tiles. Tiles overlap their neighbours by half in both directions, so a
pattern cannot hide by straddling a tile boundary: any patch a tile and a
half across holds a whole tile, wherever it sits. Checks that swap light for
dark every frame keep the mean of a large region steady, and the tiles
inside each check still swing.

A tile is the smallest region a measure tells apart, and its size is a
trade. Too large and a pattern of small checks averages out. Too small and
the grain of a dither reads as a flash: a one-bit dither that redraws its
cells every frame keeps a steady coverage over a region, but one cell
turning over moves the mean of a tile only a few cells across by more than
10%. So the picture is measured three times, on three sizes of tile:

- general flashes on tiles a fifteenth of the frame height a side (48 px at
  720p, never under 48 px), at WCAG's 10%. Any patch a tenth of the frame
  height across holds a whole one;
- strong flashes on tiles half that size, counting only swings of
  `STRONG_SWING` or more. A high-contrast pattern is caught down to checks
  a twentieth of the frame height (36 px at 720p), and a tile that reaches
  the floor this way is then held to the ordinary 10%. The grain of the
  default dither look (cells a seventy-second of the frame height) stays
  under `STRONG_SWING`;
- red flashes on tiles twice the general size, because the red threshold is
  lower and the same grain would cross it on a smaller tile.

What this does not resolve: a swing that is both finer than a general tile
and weaker than `STRONG_SWING`, and any pattern finer than half a strong
tile. What it holds that is not a strobe: an error-diffusion dither with
cells coarser than about a sixtieth of the frame height, redrawing over a
moving picture, does swing its tiles and is held.

Each tile tracks its own swings: a rise of the threshold above its running
low, or a fall of the threshold below its running high, alternately, with
the times of its last swings.

A tile with six swings inside the last second is at the floor. A frame
passes untouched, as the same array, unless enough of the picture is at the
floor (`AREA`, the share WCAG's small-area allowance leaves) and the frame
would push any of those tiles into another rise. Then the output is slewed
toward the frame that was sent last, by the largest step that keeps those
tiles from registering the swing, and held there until the earlier swings
age out. The area is counted in whole tiles, so a flashing patch smaller
than a tile that still swings it counts as the tile: the limiter errs
toward holding.

Only a rise is ever held back: brightening, or turning toward saturated
red. A frame that gets darker or less red always passes: a cut to black is
the safety move, and the dark is the safe side to wait on. That leaves at
most six swings ending on a rise in any second, three full flashes, plus
one final fall.

The history belongs to the picture, not to the array shape. When the frame
size changes, every tile's swings carry over to the tile at the same place
in the new frame.
"""
from __future__ import annotations

import time

import cv2
import numpy as np

MAX_FLASHES_PER_S = 3
WINDOW_S = 1.0
SWING = 0.10               # a change of 10% of full relative luminance...
DARK_CEILING = 0.80        # ...whose darker side is below this
RED_SWING = 20.0 / 320.0   # a change of this much in linear R - G - B...
RED_SATURATED = 0.80       # ...where the redder side has R / (R+G+B) of this
STRONG_SWING = 0.30        # what a fine tile counts (see the module docstring)
TILES_DOWN = 30            # fine tiles down the frame, edge to edge...
TILE_PX = 24               # ...and the smallest a fine tile's side may get
GENERAL_COARSER = 2        # a general tile is this many fine tiles a side
RED_COARSER = 4            # ...and a red tile this many
# The share of the picture that must be over budget before the frame is
# touched: a quarter of a 10-degree field at the usual viewing geometry
# (21824 of 786432 pixels), the area under which WCAG does not call a flash
# general.
AREA = 0.02775
MAX_SWINGS = 2 * MAX_FLASHES_PER_S
# How far toward the new frame a held output may step, tried largest first.
STEPS = (0.5, 0.25, 0.12, 0.06)
_SLOTS = 8                 # swing times remembered per tile (more than MAX_SWINGS)
_EPS = 1e-6                # a swing exactly WINDOW_S old has aged out

# sRGB (0..255) to linear light, and the luminance weights (Rec. 709).
_v = np.arange(256, dtype=np.float64) / 255.0
_LINEAR = np.where(_v <= 0.04045, _v / 12.92,
                   ((_v + 0.055) / 1.055) ** 2.4).astype(np.float32)
_WR, _WG, _WB = 0.2126, 0.7152, 0.0722
_R, _G, _B = (_LINEAR * w for w in (_WR, _WG, _WB))
_LUT = np.ascontiguousarray(np.repeat(_LINEAR.reshape(1, 256, 1), 3, axis=2))
del _v


def relative_luminance(rgb):
    """Relative luminance (0..1) of uint8 RGB pixels, shape (..., 3)."""
    return _R[rgb[..., 0]] + _G[rgb[..., 1]] + _B[rgb[..., 2]]


def _half_px(shape):
    """The side of a half-tile of the finest tiles, in pixels."""
    return max(TILE_PX // 2, shape[0] // (2 * TILES_DOWN))


def grid_for(shape):
    """(half-tiles across, half-tiles down) for a frame of this shape, on
    the finest tiles. A tile is two half-tiles a side, and there is one tile
    for every half-tile step. The grid covers the whole frame and both
    counts are multiples of the coarsest tile, so every size of tile is an
    exact block of pixels: where the grid runs past the edge it is filled
    by mirroring the frame."""
    h, w = shape[:2]
    half = _half_px(shape)
    step = max(GENERAL_COARSER, RED_COARSER)
    return (max(-(-w // (half * step)), 2) * step,
            max(-(-h // (half * step)), 2) * step)


def _luminance(rgb):
    """(value, qualifies) per tile for the general flash: relative
    luminance, and whether it is under the dark ceiling."""
    lum = rgb[:, 0] * _WR + rgb[:, 1] * _WG + rgb[:, 2] * _WB
    return lum, lum < DARK_CEILING


def _redness(rgb):
    """(value, qualifies) per tile for the red flash: R - G - B floored at
    zero, and whether the tile is a saturated red."""
    r, total = rgb[:, 0], rgb[:, 0] + rgb[:, 1] + rgb[:, 2]
    return (np.maximum(2.0 * r - total, 0.0),
            r >= RED_SATURATED * np.maximum(total, 1e-6))


class _Layer:
    """One measured quantity on its own grid of overlapping tiles, with
    every tile's swings.

    `gate_low` says which side of a swing must qualify for it to count: the
    low side for luminance (the darker side is under the ceiling), the high
    side for red (the redder side is saturated)."""

    def __init__(self, value, swing, gate_low, coarser=1, hold=None):
        self.value, self.swing, self.gate_low = value, swing, gate_low
        self.coarser = coarser
        # what a tile at the floor is held under. A layer that only counts
        # strong swings still holds its tiles to the ordinary threshold.
        self.hold = swing if hold is None else hold
        self.grid = None                          # half-tiles across, down
        self.min_area = 1                         # half-tiles in a general area
        self.lo = self.hi = None                  # running extremes per tile
        self.lo_ok = self.hi_ok = None            # ...and whether each qualifies
        self.dir = self.times = self.slot = None

    # ----- the grid -----
    def bind(self, base):
        """Lay this layer's tiles over a frame whose base grid is `base`,
        carrying each tile's history to the tile at the same place."""
        nx, ny = base[0] // self.coarser, base[1] // self.coarser
        old, self.grid = self.grid, (nx, ny)
        self.min_area = max(1, int(AREA * nx * ny))
        n = (nx - 1) * (ny - 1)
        if old is None:
            self.dir = np.zeros(n, np.int8)       # +1 last swing was a rise
            self.times = np.full((n, _SLOTS), -np.inf)
            self.slot = np.zeros(n, np.intp)
        elif old != (nx, ny):
            ox, oy = old[0] - 1, old[1] - 1
            iy = np.minimum(np.arange(ny - 1) * oy // (ny - 1), oy - 1)
            ix = np.minimum(np.arange(nx - 1) * ox // (nx - 1), ox - 1)
            index = (iy[:, None] * ox + ix[None, :]).reshape(-1)
            self.dir = self.dir[index]
            self.times = self.times[index]
            self.slot = self.slot[index]
            if self.lo is not None:
                self.lo, self.hi = self.lo[index], self.hi[index]
                self.lo_ok, self.hi_ok = self.lo_ok[index], self.hi_ok[index]

    def measure(self, half):
        """(value, qualifies) per tile from the base half-tile means."""
        nx, ny = self.grid
        if half.shape[:2] != (ny, nx):
            half = cv2.resize(half, (nx, ny), interpolation=cv2.INTER_AREA)
        tiles = (half[:-1, :-1] + half[1:, :-1]
                 + half[:-1, 1:] + half[1:, 1:]).reshape(-1, 3)
        return self.value(tiles * 0.25)

    # ----- swings -----
    def look(self, m):
        """What these values would do: (lo, hi, lo_ok, hi_ok, rise, fall).
        Reads state, changes nothing."""
        v, ok = m
        if self.lo is None:
            z = np.zeros(v.shape, bool)
            return v, v, ok, ok, z, z
        lower, higher = v < self.lo, v > self.hi
        lo = np.where(lower, v, self.lo)
        hi = np.where(higher, v, self.hi)
        lo_ok = np.where(lower, ok, self.lo_ok)
        hi_ok = np.where(higher, ok, self.hi_ok)
        up, down = (lo_ok, ok) if self.gate_low else (ok, hi_ok)
        rise = (self.dir <= 0) & (v - lo >= self.swing) & up
        fall = (self.dir >= 0) & (hi - v >= self.swing) & down & ~rise
        return lo, hi, lo_ok, hi_ok, rise, fall

    def floor(self, now):
        """The tiles that already have MAX_SWINGS inside the last second,
        or None unless they cover enough of the picture to be a general
        area. Tiles flashing out of step with each other still add up."""
        at = (now - self.times < WINDOW_S - _EPS).sum(axis=1) >= MAX_SWINGS
        if not at.any():
            return None
        nx, ny = self.grid
        f = at.reshape(ny - 1, nx - 1)
        cover = np.zeros((ny, nx), bool)          # the half-tiles they hold
        cover[:-1, :-1] |= f
        cover[1:, :-1] |= f
        cover[:-1, 1:] |= f
        cover[1:, 1:] |= f
        return at if int(cover.sum()) >= self.min_area else None

    def over(self, m, floor):
        """Would these values push a tile at the floor into another rise?"""
        if floor is None:
            return False
        lo, _, lo_ok, _, rise, _ = self.look(m)
        if self.hold < self.swing:
            # held tighter than it is counted: any climb of `hold` from the
            # running low, whichever way the last counted swing went
            v, ok = m
            rise = (v - lo >= self.hold) & (lo_ok if self.gate_low else ok)
        return bool((rise & floor).any())

    def commit(self, m, now):
        v, ok = m
        lo, hi, lo_ok, hi_ok, rise, fall = self.look(m)
        swung = rise | fall
        if swung.any():
            idx = np.nonzero(swung)[0]
            self.times[idx, self.slot[idx]] = now
            self.slot[idx] = (self.slot[idx] + 1) % _SLOTS
            self.dir[rise] = 1
            self.dir[fall] = -1
            # a swing starts a fresh run from where it landed
            lo = np.where(swung, v, lo)
            hi = np.where(swung, v, hi)
            lo_ok = np.where(swung, ok, lo_ok)
            hi_ok = np.where(swung, ok, hi_ok)
        self.lo, self.hi, self.lo_ok, self.hi_ok = lo, hi, lo_ok, hi_ok


class FlashLimiter:
    """Limits the outgoing picture to `MAX_FLASHES_PER_S` flashes a second,
    general and red.

    `process(frame, now)` returns the frame to send. A frame that does not
    push the picture over the floor is returned as the same object, never
    copied or altered.
    """

    def __init__(self, clock=time.monotonic):
        self._clock = clock
        self._shape = None
        self._grid = (2, 2)                # finest half-tiles across, down
        self._pad = (0, 0)                 # pixels mirrored on: right, bottom
        self._layers = (_Layer(_luminance, SWING, gate_low=True,
                               coarser=GENERAL_COARSER),
                        _Layer(_luminance, STRONG_SWING, gate_low=True,
                               hold=SWING),
                        _Layer(_redness, RED_SWING, gate_low=False,
                               coarser=RED_COARSER))
        self._prev = None                  # the last frame sent (kept only
        self._prev_m = None                # while near the floor)
        self._bufs = [None, None]
        self._buf_i = 0
        self.frames = 0            # frames measured
        self.limited_frames = 0    # frames that were slewed or held
        self.active = False        # was the last frame limited?
        self.luminance = 0.0       # mean relative luminance of the last frame sent

    # ----- measuring -----
    def _bind(self, shape):
        """Lay the tiles out for this frame size, keeping what is known
        about the picture: a size change does not forget a flash."""
        h, w = shape[:2]
        half = _half_px(shape)
        nx, ny = self._grid = grid_for(shape)
        # what to mirror on at the right and the bottom so that every
        # half-tile is whole (and the averaging divides evenly)
        self._pad = (nx * half - w, ny * half - h)
        for layer in self._layers:
            layer.bind(self._grid)
        self._shape = tuple(shape)
        self._bufs = [None, None]
        if self._prev is not None:
            # the frame a hold slews from, at the new size
            self._prev = cv2.resize(self._prev, (w, h),
                                    interpolation=cv2.INTER_LINEAR)
            self._prev_m = self._measure(self._prev)

    def _measure(self, frame):
        """The frame as each layer sees it, and its mean luminance."""
        right, bottom = self._pad
        if right or bottom:
            frame = cv2.copyMakeBorder(frame, 0, bottom, 0, right,
                                       cv2.BORDER_REFLECT)
        elif not frame.flags.c_contiguous:
            frame = np.ascontiguousarray(frame)
        linear = cv2.LUT(frame, _LUT)                       # every pixel
        half = cv2.resize(linear, self._grid, interpolation=cv2.INTER_AREA)
        r, g, b = half.reshape(-1, 3).mean(axis=0)
        return ([layer.measure(half) for layer in self._layers],
                float(r * _WR + g * _WG + b * _WB))

    def _floors(self, now):
        return [layer.floor(now) for layer in self._layers]

    def _over(self, m, floors):
        """Would sending this put the picture over the limit? Only when
        enough of it is at the floor to be a general flash, and this frame
        would push one of those tiles into another rise."""
        return any(layer.over(v, floor)
                   for layer, v, floor in zip(self._layers, m[0], floors))

    def _commit(self, m, now):
        for layer, v in zip(self._layers, m[0]):
            layer.commit(v, now)
        self.luminance = m[1]

    # ----- the one entry point -----
    def process(self, frame, now=None):
        """The frame to send for `frame` at time `now` (seconds)."""
        if (not isinstance(frame, np.ndarray) or frame.dtype != np.uint8
                or frame.ndim != 3 or frame.shape[2] != 3
                or frame.shape[0] < 1 or frame.shape[1] < 1):
            return frame
        if now is None:
            now = self._clock()
        if frame.shape != self._shape:
            self._bind(frame.shape)
        m = self._measure(frame)
        floors = self._floors(now)
        self.frames += 1
        if not self._over(m, floors):
            out, self.active = frame, False
            self._commit(m, now)
        else:
            out, m = self._hold(frame, floors, now)
            self.active = True
            self.limited_frames += 1
        # Keep a copy of what was sent only while enough tiles sit at the
        # floor: that is the only time the next frame can need it, and a
        # picture that is nowhere near flashing pays for no copy at all.
        if any(f is not None for f in self._floors(now)):
            if out is frame:
                out_copy = self._buffer(frame.shape)
                np.copyto(out_copy, frame)
                self._prev = out_copy
            else:
                self._prev = out
            self._prev_m = m
        else:
            self._prev = self._prev_m = None
        return out

    def _buffer(self, shape):
        """One of two frame buffers this limiter owns, alternately, so the
        frame being built never overwrites the one it is slewing from."""
        self._buf_i ^= 1
        buf = self._bufs[self._buf_i]
        if buf is None or buf.shape != tuple(shape):
            buf = self._bufs[self._buf_i] = np.empty(shape, np.uint8)
        return buf

    def _hold(self, frame, floors, now):
        """Slew toward the last frame sent, by the largest step that keeps
        the blocked tiles from registering their swing. Returns (out, its
        measure)."""
        prev, prev_m = self._prev, self._prev_m
        if prev is None or prev.shape != frame.shape:
            # Not reachable while the copy rule in process() holds; if it
            # ever is, the dark is the safe side.
            out = self._buffer(frame.shape)
            out[:] = 0
            m = self._measure(out)
            self._commit(m, now)
            return out, m
        out = self._buffer(frame.shape)
        if out is prev:                        # never build over the source
            out = self._buffer(frame.shape)
        for step in STEPS:
            cv2.addWeighted(prev, 1.0 - step, frame, step, 0.0, dst=out)
            m = self._measure(out)             # measure what is really sent
            if not self._over(m, floors):
                self._commit(m, now)
                return out, m
        # no step is small enough: send the last frame again, unchanged
        self._commit(prev_m, now)
        return prev, prev_m

    def info(self):
        """For status: what the floor is and whether it is acting."""
        return {"max_flashes_per_s": MAX_FLASHES_PER_S, "can_disable": False,
                "active": bool(self.active),
                "limited_frames": int(self.limited_frames),
                "frames": int(self.frames)}
