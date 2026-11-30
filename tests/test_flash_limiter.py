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

def test_a_resolution_change_is_taken_in_stride():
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


class _TakeWriter:
    def __init__(self):
        self.frames = []

    def append_data(self, f):
        self.frames.append(_mean_lum(f))

    def close(self):
        pass


@pytest.mark.parametrize("loop_fps", [8.0, 12.0, 30.0, 60.0])
def test_a_take_holds_the_floor_on_its_own_clock(tmp_path, monkeypatch,
                                                 loop_fps):
    """A take is written one frame per loop turn and plays at REC_FPS. A
    loop running at 8 frames a second makes a take that plays three times
    faster than the picture was measured live: three flashes a second on
    the projector were nine in the file."""
    from dtouch import shell
    host = Host(_Strobe(), source=_Src(), res=(W, H), show=False, preset=None,
                max_frames=int(loop_fps * 6),
                presets_path=str(tmp_path / "presets.json"),
                state_path=str(tmp_path / "state.json"))
    clock = [0.0]
    live = []
    real = host.limiter.process

    def at_loop_pace(frame, now=None):
        clock[0] += 1 / loop_fps
        out = real(frame, clock[0])
        live.append((clock[0], _mean_lum(out)))
        return out

    monkeypatch.setattr(host.limiter, "process", at_loop_pace)
    w = _TakeWriter()
    host.writer = w
    monkeypatch.setattr(Host, "_sync_host_state", lambda self: None)
    host.run()
    assert len(w.frames) == len(live) == int(loop_fps * 6)
    # the projector, at the loop's pace
    assert count_flashes([v for _, v in live], [t for t, _ in live]) <= 3
    # the file, at the pace it plays
    take_times = [i / float(shell.REC_FPS) for i in range(len(w.frames))]
    assert count_flashes(w.frames, take_times) <= 3


def test_each_take_starts_its_own_count(tmp_path, monkeypatch):
    """A second take does not inherit the first one's clock or its swings."""
    host = Host(_Strobe(), source=_Src(), res=(W, H), show=False, preset=None,
                max_frames=4,
                presets_path=str(tmp_path / "presets.json"),
                state_path=str(tmp_path / "state.json"))
    monkeypatch.setattr(Host, "_sync_host_state", lambda self: None)
    first, second = _TakeWriter(), _TakeWriter()
    host.writer = first
    host.run()
    one = host._take
    host.writer = second
    host._record(_flat(255))
    assert host._take is not one and host._take[2] == 1
    assert len(first.frames) == 4 and len(second.frames) == 1


def test_the_boot_card_of_a_mode_switch_goes_through_the_take_floor(
        tmp_path, monkeypatch):
    """Everything written to a take goes through `_record`: the card a mode
    switch draws is a full frame in the file too."""
    import inspect as _inspect
    from dtouch import shell
    src = _inspect.getsource(shell.Host)
    assert src.count("append_data(") == 1          # the one inside _record
    assert "_record(card_rgb)" in src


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


# ---------- patterns that keep a region's mean steady ----------

def _checks(shape, size, offset, phase):
    """Black and white checks `size` px a side, shifted by `offset` px."""
    h, w = shape
    yy, xx = np.mgrid[0:h, 0:w]
    on = (((yy + offset) // size) + ((xx + offset) // size) + phase) % 2 == 0
    f = np.zeros((h, w, 3), np.uint8)
    f[on] = 255
    return f


def _one_check(frame, size, offset):
    """One whole check, well inside the frame."""
    y0 = 3 * size - offset
    x0 = 4 * size - offset
    return frame[y0:y0 + size, x0:x0 + size]


@pytest.mark.parametrize("shape,size,offset", [
    ((720, 1280), 80, 40),       # a ninth of the frame height, half a step off
    ((720, 1280), 80, 20),
    ((720, 1280), 72, 31),
    ((720, 1280), 40, 0),
    ((720, 1280), 40, 10),
    ((720, 1280), 36, 7),        # a twentieth of the frame height
    ((1080, 1920), 120, 60),
    ((1080, 1920), 108, 13),
    ((1080, 1920), 60, 15),
    ((1080, 1920), 54, 5),
    ((360, 640), 40, 20),
], ids=lambda v: "x".join(map(str, v)) if isinstance(v, tuple) else str(v))
def test_a_counter_phase_strobe_is_limited_wherever_its_checks_fall(
        shape, size, offset):
    """Checks that swap light for dark every frame keep the mean of any
    region that holds both steady, and every check is still flashing at 15
    a second. Wherever the checks fall on the limiter's own grid, one whole
    check comes out at three flashes a second or fewer."""
    a, b = _checks(shape, size, offset, 0), _checks(shape, size, offset, 1)
    lim = FlashLimiter()
    lums, raw, times = [], [], []
    for i in range(120):
        f = a if i % 2 else b
        t = i / FPS
        out = lim.process(f, t)
        lums.append(_mean_lum(_one_check(out, size, offset)))
        raw.append(_mean_lum(_one_check(f, size, offset)))
        times.append(t)
    assert count_flashes(raw, times) > 3            # the meter sees it go in
    assert count_flashes(lums, times) <= 3
    assert lim.limited_frames > 0


def test_grey_checks_a_tenth_of_the_frame_high_are_limited_at_ten_percent():
    """Not only black and white: at the general tile's scale any swing of a
    tenth of full luminance counts, wherever the checks sit."""
    shape, size = (720, 1280), 72
    for offset in (0, 17, 36):
        a = np.where(_checks(shape, size, offset, 0) > 0, 200, 150).astype(np.uint8)
        b = np.where(_checks(shape, size, offset, 1) > 0, 200, 150).astype(np.uint8)
        lim = FlashLimiter()
        lums, times = [], []
        for i in range(120):
            out = lim.process(a if i % 2 else b, i / FPS)
            lums.append(_mean_lum(_one_check(out, size, offset)))
            times.append(i / FPS)
        assert count_flashes(lums, times) <= 3, offset
        assert lim.limited_frames > 0, offset


def test_the_default_dither_look_is_not_held(tmp_path):
    """The other side of the tile-size trade: Dither's default look
    (Floyd-Steinberg, cells a seventy-second of the frame height) redraws
    its cells as the picture moves, and that grain is not a strobe."""
    from dtouch.framesource import SyntheticSource
    from dtouch.modes.dithergirl import DitherGirlMode
    mode = DitherGirlMode()
    assert mode.BUILTIN["classic"]["algorithm"] == "Floyd-Steinberg"
    host = Host(mode, source=SyntheticSource((1280, 720)), res=(1280, 720),
                show=False, preset="classic", max_frames=45,
                presets_path=str(tmp_path / "presets.json"),
                state_path=str(tmp_path / "state.json"))
    clock = [0.0]
    real = host.limiter.process

    def at_30fps(frame, now=None):
        clock[0] += 1 / FPS
        return real(frame, clock[0])

    host.limiter.process = at_30fps
    try:
        host.run()
    finally:
        mode.stop()
    assert host.limiter.frames == 45
    assert host.limiter.limited_frames == 0


def test_cells_aligned_to_the_grid_and_not_come_out_the_same():
    """The control for the test above: the same checks give the same answer
    aligned to the limiter's grid and half a step off it."""
    shape, size = (720, 1280), 80
    for offset in (0, 40):
        a, b = _checks(shape, size, offset, 0), _checks(shape, size, offset, 1)
        lim = FlashLimiter()
        lums, times = [], []
        for i in range(120):
            out = lim.process(a if i % 2 else b, i / FPS)
            lums.append(_mean_lum(_one_check(out, size, offset)))
            times.append(i / FPS)
        assert count_flashes(lums, times) <= 3, offset


def test_moving_stripes_are_measured_where_they_are():
    """Bars that step half their period every frame: each bar's strip of
    the picture alternates light and dark while the frame mean holds."""
    shape, period = (720, 1280), 100
    xx = np.arange(shape[1])
    frames = []
    for phase in (0, period // 2):
        f = np.zeros(shape + (3,), np.uint8)
        f[:, ((xx + phase) // (period // 2)) % 2 == 0] = 255
        frames.append(f)
    lim = FlashLimiter()
    lums, times = [], []
    for i in range(120):
        out = lim.process(frames[i % 2], i / FPS)
        lums.append(_mean_lum(out[:, 200:250]))
        times.append(i / FPS)
    assert count_flashes(lums, times) <= 3
    assert lim.limited_frames > 0


# ---------- red flashes ----------

RED, GREEN = (255, 0, 0), (0, 148, 0)      # the same relative luminance


def _solid(rgb, shape=(H, W)):
    f = np.empty(shape + (3,), np.uint8)
    f[:] = rgb
    return f


def _redness(frame):
    """(linear R - G - B floored at zero, is it a saturated red) of a frame,
    measured here from its own pixels."""
    lin = flashguard._LINEAR[frame.reshape(-1, 3)].astype(np.float64).mean(axis=0)
    r, total = lin[0], lin.sum()
    return max(2 * r - total, 0.0), r >= 0.8 * max(total, 1e-9)


def count_red_flashes(series, times, window=1.0):
    """The most red flashes inside any `window` seconds: opposing changes of
    20/320 or more in R - G - B where the redder side is a saturated red,
    two of them making one flash. Independent of the limiter."""
    swings = []
    lo = hi = series[0][0]
    hi_sat = series[0][1]
    last = 0
    for t, (v, sat) in zip(times[1:], series[1:]):
        if v < lo:
            lo = v
        if v > hi:
            hi, hi_sat = v, sat
        if last <= 0 and v - lo >= 20 / 320 and sat:
            swings.append(t)
            last, lo, hi, hi_sat = +1, v, v, sat
        elif last >= 0 and hi - v >= 20 / 320 and hi_sat:
            swings.append(t)
            last, lo, hi, hi_sat = -1, v, v, sat
    worst = 0
    for i, t0 in enumerate(swings):
        worst = max(worst, sum(1 for t in swings[i:] if t - t0 < window) // 2)
    return worst


def test_the_two_colours_of_the_red_strobe_have_the_same_luminance():
    assert abs(_mean_lum(_solid(RED)) - _mean_lum(_solid(GREEN))) < 0.005


def test_a_saturated_red_strobe_with_no_luminance_change_is_limited():
    """Red against a green of the same luminance: no general flash at all,
    and fifteen red flashes a second going in."""
    frames = [_solid(RED if i % 2 else GREEN) for i in range(150)]
    times = [i / FPS for i in range(150)]
    assert count_flashes([_mean_lum(f) for f in frames], times) == 0
    assert count_red_flashes([_redness(f) for f in frames], times) > 3
    lim, out, times = _run(frames)
    assert count_red_flashes([_redness(f) for f in out], times) <= 3
    assert lim.limited_frames > 0


def test_a_red_and_black_strobe_is_limited_on_both_measures():
    frames = [_solid(RED if i % 2 else (0, 0, 0)) for i in range(150)]
    lim, out, times = _run(frames)
    assert count_red_flashes([_redness(f) for f in out], times) <= 3
    assert count_flashes([_mean_lum(f) for f in out], times) <= 3


def test_steady_and_slowly_changing_red_passes_as_the_same_object():
    lim = FlashLimiter()
    for i in range(120):
        f = _solid((int(120 + 100 * i / 120), 0, 0))       # a slow red fade
        assert lim.process(f, i / FPS) is f
    assert lim.limited_frames == 0


def test_three_red_flashes_a_second_are_allowed_through_untouched():
    frames = [_solid(RED if (i % 10) < 5 else GREEN) for i in range(240)]
    lim, out, _ = _run(frames)
    assert lim.limited_frames == 0
    for a, b in zip(frames, out):
        assert np.array_equal(a, b)


def test_a_flicker_that_is_not_saturated_red_is_not_a_red_flash():
    """Pink against grey of the same luminance: R - G - B never clears a
    saturated red, so nothing is held."""
    pink, grey = (200, 150, 150), (163, 163, 163)
    frames = [_solid(pink if i % 2 else grey) for i in range(120)]
    lim, out, _ = _run(frames)
    assert lim.limited_frames == 0


# ---------- the history belongs to the picture, not to the array shape ----------

def test_a_strobe_whose_frame_size_keeps_changing_is_still_limited():
    """Two pixels of width on and off every frame used to start the history
    afresh every frame, and the strobe went straight through."""
    lim = FlashLimiter()
    lums, times = [], []
    for i in range(150):
        f = np.full((H, W + 2 * (i % 2), 3), 255 if i % 2 else 0, np.uint8)
        t = i / FPS
        lums.append(_mean_lum(lim.process(f, t)))
        times.append(t)
    assert count_flashes(lums, times) <= 3
    assert lim.limited_frames > 0


def test_a_resolution_switch_in_the_middle_of_a_strobe_does_not_forget_it():
    lim = FlashLimiter()
    lums, times = [], []
    for i in range(150):
        shape = (H, W, 3) if i < 61 else (2 * H, 2 * W, 3)
        f = np.full(shape, 255 if i % 2 else 0, np.uint8)
        t = i / FPS
        lums.append(_mean_lum(lim.process(f, t)))
        times.append(t)
    assert count_flashes(lums, times) <= 3


def test_a_size_change_carries_each_region_to_the_same_place():
    """The left third strobes, then the frame doubles in size: the left
    third is still the part that is held, and the rest is untouched."""
    lim = FlashLimiter()
    region, times = [], []
    for i in range(150):
        h, w = (H, W) if i < 61 else (2 * H, 2 * W)
        f = np.full((h, w, 3), 60, np.uint8)
        f[:, : w // 3] = 255 if i % 2 else 0
        t = i / FPS
        out = lim.process(f, t)
        region.append(_mean_lum(out[:, : w // 3]))
        times.append(t)
        assert int(out[:, w // 2:].min()) == 60 == int(out[:, w // 2:].max())
    assert count_flashes(region, times) <= 3
