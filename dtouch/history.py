"""Frame history: the table and the ring arithmetic (no GL here).

The last couple of seconds of a texture, kept as slices in one atlas so a
shader can show a different moment in each pixel. This module is the single
source of truth for the atlas layout (exported to
`dtouch/shaders/history/history.json` by `python -m dtouch.history_looks`)
and holds the bookkeeping both hosts share: which frames are written, which
tile is the head, how many seconds a slice is worth. The GPU half is
`dtouch.history_gl.HistoryGL`; the GLSL is in `dtouch/shaders/history/`.

Words used throughout:
  slice  one stored frame, in one tile of the atlas;
  head   the tile the NEXT write lands in, so the newest slice is head - 1;
  age    how far back to look, in slices: 0 is the newest slice;
  stride frames per slice: a write happens every stride-th frame.
"""
from __future__ import annotations

import math

# The atlas per tier. `full` is the desktop and any GPU with memory to spare;
# `low` is for the browser's low-memory tier; `sharp` is for a desktop mode
# that shows the past full screen (Afterself), at four times `full`'s memory. Each
# holds slices x stride = 64 frames, so an age in seconds means the same on
# every tier.
HISTORY = {
    "format": "rgba8",
    "bytes_per_texel": 4,
    "tiers": {
        "full": {"cols": 8, "rows": 4, "tile_w": 480, "tile_h": 270, "stride": 2},
        "low": {"cols": 4, "rows": 4, "tile_w": 320, "tile_h": 180, "stride": 4},
        "sharp": {"cols": 8, "rows": 4, "tile_w": 960, "tile_h": 540, "stride": 2},
    },
}

# The frame rate slice_s assumes until the host reports real frame times.
NOMINAL_FPS = 30.0

# How far one measured slice period moves HistoryRing.slice_s toward it.
SLICE_EMA = 0.1

# The most slices one write may move any age by changing slice_s. A fixed
# delay moves 1 / stride slices per frame at a steady frame rate, so with a
# stride of 2 or more a stalled frame or a new frame rate moves it by at most
# one slice in a frame: the unit's rule for consumers, kept by age_of().
SLICE_SLEW = 0.5

# The most averaging taps per axis the write takes (write.frag has four).
WRITE_TAPS_MAX = 4


def layout(tier="full"):
    """The tier's row of HISTORY plus what follows from it: `slices`,
    `atlas_w`, `atlas_h` and `bytes` (the texture's memory). Raises KeyError
    for a tier the table does not have."""
    row = dict(HISTORY["tiers"][tier])
    row["slices"] = row["cols"] * row["rows"]
    row["atlas_w"] = row["cols"] * row["tile_w"]
    row["atlas_h"] = row["rows"] * row["tile_h"]
    row["bytes"] = row["atlas_w"] * row["atlas_h"] * HISTORY["bytes_per_texel"]
    return row


def tile_rect(index, tier="full"):
    """(x, y, w, h) of tile `index` in atlas texels: row-major from the
    atlas origin. This is the viewport a write draws through."""
    lay = layout(tier)
    col, row = index % lay["cols"], index // lay["cols"]
    return (col * lay["tile_w"], row * lay["tile_h"], lay["tile_w"], lay["tile_h"])


def write_taps(src, tile):
    """(taps, step) on one axis for a write of a source `src` texels long
    into a tile `tile` texels long: how many taps write.frag averages and
    the uv between neighbouring ones. Each tap is bilinear, so it covers two
    source texels: one tap per two source texels under a tile texel, at
    least two and at most WRITE_TAPS_MAX, spread evenly over the tile texel.
    A source no larger than the tile takes its one tap at the centre."""
    if src <= tile:
        return 1, 0.0
    taps = min(max(-(-src // (2 * tile)), 2), WRITE_TAPS_MAX)
    return taps, 1.0 / (taps * tile)


def tile_for_age(head, age, slices):
    """The tile holding the slice `age` slices back from the newest: `age`
    held inside 0..slices-1, then rounded to the nearest whole slice, a half
    going to the older one (history.glsl's histSlice picks the same one)."""
    k = int(math.floor(min(max(age, 0), slices - 1) + 0.5))
    return (head - 1 - k) % slices


def span_seconds(tier="full", fps=NOMINAL_FPS):
    """Seconds of history the tier holds at `fps` frames a second."""
    lay = layout(tier)
    return lay["slices"] * lay["stride"] / float(fps)


class HistoryRing:
    """Which frame is written where. Call `tick()` once per frame; when it
    returns True that frame belongs in tile `head` as it was BEFORE the call.
    `due` says the same ahead of the call, so a host can draw into `head`
    first and tick once the draw succeeded (HistoryGL does).

    head      tile the next write lands in
    writes    writes so far
    due       True when the next tick() is a write
    phase     fraction of a slice since the newest write, 0 on a write frame
    slice_s   seconds one slice is worth: stride frames at NOMINAL_FPS until
              tick() is given frame times, then a running average of the
              measured time between writes, moved per write by no more than
              SLICE_SLEW allows
    """

    def __init__(self, tier="full"):
        lay = layout(tier)
        self.tier = tier
        self.slices = lay["slices"]
        self.stride = lay["stride"]
        self.slice_s = self.stride / NOMINAL_FPS
        # one write may scale slice_s by 1 - _hold at most, either way.
        # seconds / slice_s is under `slices` for every age age_of() does
        # not clamp, so that moves it by less than SLICE_SLEW
        self._hold = SLICE_SLEW / self.slices
        self.reset()

    def reset(self):
        """Start again from an empty ring; slice_s keeps its measurement."""
        self.head = 0
        self.writes = 0
        self.phase = 0.0
        self._frame = 0
        self._since = 0.0      # frame time summed since the last write
        self._timed = 0        # frames in that sum

    @property
    def due(self):
        return self._frame % self.stride == 0

    def tick(self, dt=None):
        """Advance one frame; `dt` is that frame's time in seconds, if known
        (anything but a positive finite number counts as not known). True
        when this frame is written."""
        at = self._frame % self.stride
        if dt is not None and math.isfinite(dt) and dt > 0.0:
            self._since += float(dt)
            self._timed += 1
        write = at == 0
        if write:
            # only a period timed on every one of its frames is a measurement
            if self._timed == self.stride:
                want = self.slice_s + SLICE_EMA * (self._since - self.slice_s)
                self.slice_s = min(max(want, self.slice_s * (1.0 - self._hold)),
                                   self.slice_s / (1.0 - self._hold))
            self._since, self._timed = 0.0, 0
            self.head = (self.head + 1) % self.slices
            self.writes += 1
        self._frame += 1
        self.phase = at / float(self.stride)
        return write

    def age_of(self, seconds):
        """The age, in slices, of the moment `seconds` ago: seconds over
        slice_s, less the phase (the newest slice is already that old).
        Held inside 0..slices-1."""
        age = float(seconds) / self.slice_s - self.phase
        return min(max(age, 0.0), float(self.slices - 1))
