"""The output flash limiter: a hard floor on the outgoing frame.

WCAG 2.3.1 allows at most three general flashes in any one second. A flash is
a pair of opposing changes in relative luminance of 10% or more (the darker
side below 0.80). These tests feed synthetic strobes through
`dtouch.flashguard.FlashLimiter` and count the flashes that come out with an
independent meter, and they hold the other half of the contract: a picture
that does not flash leaves as the very same bytes.
"""
import inspect

import numpy as np
import pytest

from dtouch import flashguard
from dtouch.flashguard import FlashLimiter, relative_luminance
from dtouch.shell import Host

H, W = 108, 192
FPS = 30.0


def _flat(v):
    return np.full((H, W, 3), v, np.uint8)


def _mean_lum(frame):
    return float(relative_luminance(frame.reshape(-1, 3)).mean())


def count_flashes(lums, times, window=1.0, threshold=0.10):
    """The most flashes inside any `window` seconds, measured on a luminance
    series with no knowledge of the limiter: an extreme tracker that counts
    opposing swings of `threshold` or more whose darker side is under 0.80,
    two opposing swings making one flash."""
    swings = []                       # (time, +1 | -1)
    lo = hi = lums[0]
    last = 0
    for t, v in zip(times[1:], lums[1:]):
        lo, hi = min(lo, v), max(hi, v)
        if last <= 0 and v - lo >= threshold and lo < 0.80:
            swings.append((t, +1))
            last, hi = +1, v
        elif last >= 0 and hi - v >= threshold and v < 0.80:
            swings.append((t, -1))
            last, lo = -1, v
    worst = 0
    for i, (t0, _) in enumerate(swings):
        n = sum(1 for t, _ in swings[i:] if t - t0 < window)
        worst = max(worst, n // 2)
    return worst


def _run(frames, fps=FPS, limiter=None):
    lim = limiter or FlashLimiter()
    out, times = [], []
    for i, f in enumerate(frames):
        t = i / fps
        o = lim.process(f, t)
        out.append(o.copy())
        times.append(t)
    return lim, out, times


# ---------- the meter itself ----------

def test_the_meter_counts_a_raw_strobe_as_far_over_the_floor():
    frames = [_flat(255 if i % 2 else 0) for i in range(90)]
    lums = [_mean_lum(f) for f in frames]
    times = [i / FPS for i in range(90)]
    assert count_flashes(lums, times) > 3


# ---------- the floor ----------

@pytest.mark.parametrize("half", [1, 2, 3, 4])
def test_a_full_frame_strobe_comes_out_at_three_flashes_a_second_or_fewer(half):
    """`half` frames light then `half` dark at 30 fps: 15, 7.5, 5 and 3.75
    flashes a second going in."""
    frames = [_flat(255 if (i // half) % 2 else 0) for i in range(150)]
    lim, out, times = _run(frames)
    lums = [_mean_lum(f) for f in out]
    assert count_flashes(lums, times) <= 3
    assert lim.limited_frames > 0


def test_a_grey_strobe_is_limited_too():
    """Not only black and white: any swing of a tenth of full luminance."""
    frames = [_flat(200 if i % 2 else 90) for i in range(150)]
    lim, out, times = _run(frames)
    assert count_flashes([_mean_lum(f) for f in out], times) <= 3
    assert lim.limited_frames > 0


def test_a_strobe_over_part_of_the_frame_is_limited():
    """A third of the picture flashing is a general flash. The steady rest
    of the frame is left alone."""
    frames = []
    for i in range(150):
        f = _flat(60)
        f[:, : W // 3] = 255 if i % 2 else 0
        frames.append(f)
    lim, out, times = _run(frames)
    region = [_mean_lum(f[:, : W // 3]) for f in out]
    assert count_flashes(region, times) <= 3
    assert lim.limited_frames > 0
    for f in out:
        assert int(f[:, W // 2:].min()) == 60 and int(f[:, W // 2:].max()) == 60


def test_a_tiny_flashing_area_is_not_a_general_flash():
    """One small corner strobing is under the area floor: untouched."""
    frames = []
    for i in range(120):
        f = _flat(60)
        f[:8, :8] = 255 if i % 2 else 0
        frames.append(f)
    lim, out, _ = _run(frames)
    assert lim.limited_frames == 0
    for a, b in zip(frames, out):
        assert np.array_equal(a, b)


def test_the_floor_holds_at_any_frame_rate():
    for fps in (15.0, 24.0, 60.0, 120.0):
        frames = [_flat(255 if i % 2 else 0) for i in range(int(fps * 4))]
        _, out, times = _run(frames, fps=fps)
        assert count_flashes([_mean_lum(f) for f in out], times) <= 3, fps


def test_a_random_noise_strobe_is_limited():
    rng = np.random.default_rng(3)
    frames = []
    for i in range(150):
        base = 230 if i % 2 else 20
        frames.append(np.clip(rng.normal(base, 12, (H, W, 3)), 0, 255)
                      .astype(np.uint8))
    _, out, times = _run(frames)
    assert count_flashes([_mean_lum(f) for f in out], times) <= 3


# ---------- non-flashing output is bit-identical ----------

def test_a_steady_picture_passes_as_the_same_object():
    lim = FlashLimiter()
    rng = np.random.default_rng(1)
    f = rng.integers(0, 255, (H, W, 3), dtype=np.uint8)
    for i in range(60):
        assert lim.process(f, i / FPS) is f
    assert lim.limited_frames == 0


def test_moving_non_flashing_content_is_bit_identical():
    """A bar sweeping across, a slow fade, film grain: none of it flashes,
    so every frame leaves untouched."""
    rng = np.random.default_rng(2)
    frames = []
    for i in range(180):
        f = np.full((H, W, 3), int(40 + 100 * i / 180), np.uint8)   # slow fade
        x = (i * 5) % W
        f[:, x:x + 12] = 255                                        # a sweeping bar
        f = np.clip(f.astype(np.int16)
                    + rng.integers(-6, 7, f.shape), 0, 255).astype(np.uint8)
        frames.append(f)
    lim = FlashLimiter()
    for i, f in enumerate(frames):
        keep = f.copy()
        out = lim.process(f, i / FPS)
        assert out is f
        assert np.array_equal(out, keep)
    assert lim.limited_frames == 0


def test_three_flashes_a_second_are_allowed_through_untouched():
    """The floor is three a second: a picture at exactly that is legal and
    passes bit-identical."""
    frames = []
    for i in range(240):
        on = (i % 10) < 5                # one flash every 10 frames = 3 Hz
        frames.append(_flat(255 if on else 0))
    lim, out, times = _run(frames)
    assert lim.limited_frames == 0
    for a, b in zip(frames, out):
        assert np.array_equal(a, b)
    assert count_flashes([_mean_lum(f) for f in out], times) <= 3


def test_a_one_bit_dither_that_reshuffles_every_frame_is_not_a_flash():
    """Error-diffusion dither on a live camera redraws its dots every frame.
    The coverage is steady, so the measured luminance is too."""
    rng = np.random.default_rng(5)
    lim = FlashLimiter()
    for i in range(150):
        f = (rng.random((H, W, 1)) < 0.5).astype(np.uint8) * 255
        f = np.repeat(f, 3, axis=2)
        assert lim.process(f, i / FPS) is f
    assert lim.limited_frames == 0


# ---------- darkness always passes ----------

def test_a_cut_to_black_is_never_held_back():
    """Blackout is the safety cut. Even with the budget spent, a black frame
    leaves as black, at once."""
    lim = FlashLimiter()
    t = 0.0
    for i in range(60):                       # spend the budget
        lim.process(_flat(255 if i % 2 else 0), t)
        t += 1 / FPS
    black = _flat(0)
    out = lim.process(black, t)
    assert out is black


def test_after_a_strobe_the_picture_returns_within_a_second():
    """Held frames are not forever: once the swings age out, the candidate
    passes again as itself."""
    lim = FlashLimiter()
    t = 0.0
    for i in range(90):
        lim.process(_flat(255 if i % 2 else 0), t)
        t += 1 / FPS
    steady = _flat(180)
    passed = None
    for i in range(45):
        if lim.process(steady, t) is steady:
            passed = i
            break
        t += 1 / FPS
    assert passed is not None and passed <= 31


# ---------- it cannot be switched off ----------

def test_the_limiter_has_no_off_switch():
    sig = inspect.signature(FlashLimiter.__init__)
    assert not any(n in sig.parameters for n in
                   ("enabled", "enable", "disabled", "off", "bypass"))
    lim = FlashLimiter()
    assert not any(hasattr(lim, n) for n in ("enabled", "disabled", "bypass"))
    assert flashguard.MAX_FLASHES_PER_S == 3
    src = inspect.getsource(flashguard)
    assert "environ" not in src            # no environment switch either


def test_the_host_takes_no_flag_to_drop_the_limiter():
    sig = inspect.signature(Host.__init__)
    assert not any("flash" in n or "limit" in n for n in sig.parameters)


# ---------- size changes and odd input ----------

def test_a_resolution_change_resets_cleanly():
    lim = FlashLimiter()
    lim.process(_flat(10), 0.0)
    big = np.full((216, 384, 3), 200, np.uint8)
    assert lim.process(big, 0.1) is big


def test_a_frame_that_is_not_rgb8_passes_untouched():
    lim = FlashLimiter()
    odd = np.zeros((H, W), np.uint8)
    assert lim.process(odd, 0.0) is odd


# ---------- wired into the shell ----------

class _Strobe:
    """A mode-shaped stand-in whose picture strobes white and black."""
    id, title, accent = "particles", "Particles", (120, 215, 140)
    accepts_still = False
    DEFAULTS = {}
    BUILTIN = {"abstract": {}}

    def __init__(self):
        self.i = 0

    def start(self, host):
        self.host = host

    def stop(self):
        pass

    def panel_spec(self):
        return []

    def commands(self):
        return {}

    def configure_ui(self, ui):
        pass

    def safe_look(self):
        return "abstract"

    def status_tail(self, cam):
        return ""

    def on_resize(self, w, h):
        pass

    def step(self, frame, audio, dt):
        self.i += 1
        return np.full((H, W, 3), 255 if self.i % 2 else 0, np.uint8)


class _Src:
    name = "synthetic"

    def read(self):
        return True, np.zeros((H, W, 3), np.uint8)


def test_the_shell_limits_what_a_strobing_mode_sends_out(tmp_path, monkeypatch):
    host = Host(_Strobe(), source=_Src(), res=(W, H), show=False, preset=None,
                max_frames=120,
                presets_path=str(tmp_path / "presets.json"),
                state_path=str(tmp_path / "state.json"))
    clock = [0.0]
    sent = []
    real = host.limiter.process

    def at_30fps(frame, now=None):
        clock[0] += 1 / FPS
        out = real(frame, clock[0])
        sent.append((clock[0], _mean_lum(out)))
        return out

    monkeypatch.setattr(host.limiter, "process", at_30fps)
    host.run()
    assert len(sent) == 120
    assert count_flashes([v for _, v in sent], [t for t, _ in sent]) <= 3
    assert host.limiter.limited_frames > 0


def test_the_recorder_gets_the_limited_frame(tmp_path, monkeypatch):
    """What is written to a take is what left the limiter, not the raw
    strobe."""
    host = Host(_Strobe(), source=_Src(), res=(W, H), show=False, preset=None,
                max_frames=90,
                presets_path=str(tmp_path / "presets.json"),
                state_path=str(tmp_path / "state.json"))

    class _Writer:
        def __init__(self):
            self.frames = []

        def append_data(self, f):
            self.frames.append(_mean_lum(f))

        def close(self):
            pass

    clock = [0.0]
    real = host.limiter.process

    def at_30fps(frame, now=None):
        clock[0] += 1 / FPS
        return real(frame, clock[0])

    monkeypatch.setattr(host.limiter, "process", at_30fps)
    w = _Writer()
    host.writer = w
    monkeypatch.setattr(Host, "_sync_host_state", lambda self: None)
    host.run()
    times = [i / FPS for i in range(len(w.frames))]
    assert len(w.frames) == 90
    assert count_flashes(w.frames, times) <= 3


# ---------- flashing area: cells out of step, and random pictures ----------

def _cell_frame(values, shape, grid):
    """A frame of flat cells: one grey level per cell of `grid`."""
    h, w = shape
    gx, gy = grid
    f = np.empty((h, w, 3), np.uint8)
    for cy in range(gy):
        y0, y1 = cy * h // gy, (cy + 1) * h // gy
        for cx in range(gx):
            x0, x1 = cx * w // gx, (cx + 1) * w // gx
            f[y0:y1, x0:x1] = values[cy * gx + cx]
    return f


def _cell_lums(frame, grid):
    """Each cell's exact relative luminance, from its own pixels (not the
    limiter's samples)."""
    h, w = frame.shape[:2]
    gx, gy = grid
    out = np.empty(gx * gy)
    for cy in range(gy):
        y0, y1 = cy * h // gy, (cy + 1) * h // gy
        for cx in range(gx):
            x0, x1 = cx * w // gx, (cx + 1) * w // gx
            out[cy * gx + cx] = relative_luminance(
                frame[y0:y1, x0:x1].reshape(-1, 3)).mean()
    return out


class _CellMeter:
    """Independent of the limiter: per cell, the swings of 0.10 or more
    (darker side under 0.80) and how many fall inside the last second."""

    def __init__(self, n):
        self.lo = self.hi = None
        self.last = np.zeros(n, int)
        self.times = [[] for _ in range(n)]

    def feed(self, lums, t, window=0.999):
        if self.lo is None:
            self.lo, self.hi = lums.copy(), lums.copy()
        self.lo = np.minimum(self.lo, lums)
        self.hi = np.maximum(self.hi, lums)
        for i, v in enumerate(lums):
            if self.last[i] <= 0 and v - self.lo[i] >= 0.10 and self.lo[i] < 0.80:
                self.times[i].append(t)
                self.last[i], self.lo[i], self.hi[i] = 1, v, v
            elif self.last[i] >= 0 and self.hi[i] - v >= 0.10 and v < 0.80:
                self.times[i].append(t)
                self.last[i], self.lo[i], self.hi[i] = -1, v, v
        return np.array([sum(1 for s in ts if t - s < window)
                         for ts in self.times])


def test_cells_flashing_out_of_step_still_add_up():
    """Two groups of three cells strobing in antiphase: on any one frame
    only three cells brighten, but six cells of the picture are flashing.
    That is a general flash and it is limited."""
    shape, grid = (720, 1280), (16, 9)
    a, b = [0, 1, 2], [40, 41, 42]
    lim = FlashLimiter()
    meter = _CellMeter(144)
    worst = 0
    for i in range(150):
        vals = np.full(144, 70, np.uint8)
        vals[a] = 255 if i % 2 else 0
        vals[b] = 0 if i % 2 else 255
        t = i / FPS
        out = lim.process(_cell_frame(vals, shape, grid), t)
        counts = meter.feed(_cell_lums(out, grid), t)
        worst = max(worst, int((counts >= 8).sum()))
    assert lim.limited_frames > 0
    assert worst <= 3                    # never four cells past three flashes


@pytest.mark.parametrize("seed", range(12))
def test_random_flicker_never_puts_a_general_area_past_the_floor(seed):
    """Random pictures: some cells steady, some flickering at random rates,
    phases and levels, at a random frame rate. At every frame, fewer cells
    than the general-flash area are past three flashes in the last second,
    and a run with nothing over the floor is returned untouched."""
    rng = np.random.default_rng(seed)
    if seed % 2:
        shape, grid = (720, 1280), (16, 9)
    else:
        shape, grid = (H, W), (3, 2)
    n = grid[0] * grid[1]
    fps = float(rng.choice([24, 30, 60]))
    flick = rng.random(n) < rng.choice([0.05, 0.3, 0.9])
    half = rng.integers(1, 7, n)
    phase = rng.integers(0, 12, n)
    lo = rng.integers(0, 120, n)
    hi = np.minimum(lo + rng.integers(40, 255, n), 255)
    steady = rng.integers(0, 255, n)
    lim = FlashLimiter()
    assert lim.process(_cell_frame(steady.astype(np.uint8), shape, grid),
                       -1.0) is not None
    meter = _CellMeter(n)
    allowed = max(1, int(round(flashguard.AREA * n))) - 1
    worst = 0
    for i in range(int(fps * 4)):
        on = ((i + phase) // half) % 2 == 1
        vals = np.where(flick, np.where(on, hi, lo), steady).astype(np.uint8)
        t = i / fps
        frame = _cell_frame(vals, shape, grid)
        out = lim.process(frame, t)
        if out is not frame:
            assert lim.active
        counts = meter.feed(_cell_lums(out, grid), t)
        worst = max(worst, int((counts >= 8).sum()))
    assert worst <= allowed, (seed, worst, allowed)
