"""Lag: every pixel looks a different distance into the past.

The brief's acceptance checks, plus the owner's standing ones:
  1. a static scene equals the live frame within the grain, and every shape
     (with Flip on or off) keeps a zero delay map with no motion;
  2. a moving dot changes the picture above the perceptibility floor at
     Depth 0.3; moving and still input differ clearly, a still one stays calm;
  3. time never cuts: each colour channel's age moves by at most one history
     slice a frame, through shape, depth and prism changes;
  4. the shape and flip keys, held, take the shared flash budget, and the
     effect adds no flashes of its own under a strobing or appearing subject;
  5. the new-mode recipe: registry, switch key, AUTO_RELEASE_KEYS, launcher
     (the perceptibility sweep is in tests/test_perceptibility.py);
  6. the panel copy says how Lag differs from long exposure and Echo.
GPU tests skip where no GL context can be made (CI).
"""
import importlib.util
import os
import sys
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from dtouch import hands as H
from dtouch import oscompat
from dtouch.lag import (LAG, PRISM_MAX, SHAPES, activity, cover_crop, keep_step, motion_floor, prism_a, slew,
                        step_delay, step_prism)
from dtouch.modes import REGISTRY, mode_by_id
from dtouch.modes.lag import COMMAND_KEYS, LAYER_OPTIONS, LagMode
from dtouch.panelspec import Section, walk_spec
from dtouch.shell import AUTO_RELEASE_KEYS, FREE_COMMANDS, Host

W, HH = 320, 180
DT = 1.0 / 30.0
FLOOR = 0.75                       # tests/test_perceptibility.py's floor
FLOOR_JUMPS_PER_S = 2 * 2          # tests/test_flash_guards.py's floor


# ----- scenes ---------------------------------------------------------------

def _backdrop(seed=0, w=W, h=HH):
    """A soft, structured room: low-frequency colour plus a few edges."""
    rng = np.random.default_rng(seed)
    small = rng.random((9, 16, 3)).astype(np.float32)
    img = cv2.resize(small, (w, h), interpolation=cv2.INTER_CUBIC)
    img = 50 + 140 * np.clip(img, 0, 1)
    img[h // 3:h // 3 + 4, :, :] = 30
    img[:, w // 4:w // 4 + 4, :] = 210
    return img.astype(np.uint8)


def _noisy(img, i, amp=2):
    rng = np.random.default_rng(1000 + i)
    n = rng.integers(-amp, amp + 1, img.shape)
    return np.clip(img.astype(np.int16) + n, 0, 255).astype(np.uint8)


def _still(i, w=W, h=HH):
    return _noisy(_backdrop(w=w, h=h), i)


def _disc(img, cx, cy, r, colour):
    out = img.copy()
    cv2.circle(out, (int(cx), int(cy)), int(r), colour, -1, lineType=cv2.LINE_AA)
    return out


def _moving(i, speed=5.0, w=W, h=HH, r=None):
    """A bright disc sweeping left and right across the room."""
    r = r or h // 6
    span = w - 2 * r
    x = (i * speed) % (2 * span)
    x = r + (x if x < span else 2 * span - x)
    return _noisy(_disc(_backdrop(w=w, h=h), x, h * 0.55, r, (60, 230, 250)), i)


def _live(frame_bgr):
    return cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)


# ----- rigs -----------------------------------------------------------------

def _stub_host(res=(W, HH), hands=None):
    host = SimpleNamespace(ui=SimpleNamespace(), res=res, hud=SimpleNamespace(
        toasts=SimpleNamespace(flash=lambda *a, **k: None,
                               hint=lambda *a, **k: None)))
    if hands is not None:
        host.hands = hands
    return host


def _rig(res=(W, HH), hands=None, **ui):
    host = _stub_host(res, hands)
    m = LagMode()
    m.configure_ui(host.ui)
    for k, v in ui.items():
        setattr(host.ui, k, v)
    m.start(host)
    if m.engine != "gl":
        m.stop()
        pytest.skip("no GL context available (CI)")
    return m, host


def _run(m, scene, n, start=0):
    outs = []
    for i in range(start, start + n):
        f = scene(i)
        outs.append((m.step(f, None, DT).astype(np.float32), f))
    return outs


def _mad(a, b):
    return float(np.abs(a.astype(np.float32) - b.astype(np.float32)).mean())


# ----- the table (no GL) ----------------------------------------------------

def test_the_reddest_channel_keeps_the_one_slice_rule():
    """D's slew times the red channel's age factor, plus what the prism slew
    can add at the deepest delay, stays within one slice a frame."""
    deepest = 31.0
    for prism in np.linspace(0, 1, 21):
        factor = 1.0 + 2.0 * prism_a(prism)
        for rise in (True, False):
            worst = slew(prism, rise) * factor + 2.0 * deepest * PRISM_MAX * LAG["prismSlew"]
            assert worst <= 1.0, (prism, rise, worst)


def test_delay_steps_toward_its_target_at_the_slews():
    d = np.zeros(4, np.float32)
    tgt = np.array([0.0, 0.1, 10.0, 10.0], np.float32)
    d1 = step_delay(d, tgt, 0.0)
    assert np.allclose(d1, [0.0, 0.1, slew(0, True), slew(0, True)])
    d2 = step_delay(np.full(2, 10.0, np.float32), np.zeros(2, np.float32), 1.0)
    assert np.allclose(d2, 10.0 - slew(1.0, False))


def test_prism_moves_a_bounded_step():
    assert step_prism(0.0, 1.0) == pytest.approx(LAG["prismSlew"])
    assert step_prism(0.5, 0.5) == 0.5
    assert step_prism(0.5, 0.5 + LAG["prismSlew"] / 2) == pytest.approx(
        0.5 + LAG["prismSlew"] / 2)


def test_the_brightness_budget_holds_whatever_the_probe_says():
    """2000 random probe readings, wild ones included: the offset the past
    leaves stays within the budget of 0 and of last frame's, the share
    stays in 0..1 and returns no faster than keepReturn allows."""
    rng = np.random.default_rng(7)
    b, dt = LAG["budget"], DT
    keep, last = 1.0, 0.0
    for i in range(2000):
        effect = float(rng.normal(0.0, 0.3 if i % 300 < 150 else 0.01))
        k, off = keep_step(keep, effect, last, dt)
        assert 0.0 <= k <= min(1.0, keep + dt / LAG["keepReturn"]) + 1e-9
        assert abs(off) <= b + 1e-9 and abs(off - last) <= b + 1e-9
        assert off == pytest.approx(k * effect)
        keep, last = k, off
    # a quiet probe gives the past back in full, over keepReturn
    keep = 0.0
    for _ in range(int(LAG["keepReturn"] / dt) + 1):
        keep, last = keep_step(keep, 0.001, last, dt)
    assert keep == 1.0
    assert keep_step(0.5, float("nan"), 0.0, dt) == (0.0, 0.0)


def test_no_motion_gives_no_activity():
    assert activity(np.zeros((9, 16), np.float32)) == 0.0
    cells = np.zeros((9, 16), np.float32)
    cells[2, 12] = 0.5
    assert activity(cells) == 1.0


def test_the_motion_floor_ignores_a_performer_and_catches_a_pan():
    cells = np.zeros((9, 16), np.float32)
    cells[2:7, 6:10] = 0.6                      # a body: 20 of 144 cells
    assert motion_floor(cells) == 0.0
    pan = np.full((9, 16), 0.4, np.float32)
    pan[2:7, 6:10] = 0.6
    assert motion_floor(pan) == pytest.approx(0.4)


def test_cover_crop_keeps_the_middle():
    assert cover_crop(1280, 720, 1920, 1080) == (0.0, 0.0, 1.0, 1.0)
    ou, ov, su, sv = cover_crop(640, 480, 1280, 720)      # 4:3 into 16:9
    assert ou == 0.0 and su == 1.0 and sv == pytest.approx(0.75)
    assert ov == pytest.approx(0.125)


# ----- the mode recipe ------------------------------------------------------

def test_registered_on_semicolon_with_keys_that_collide_with_nothing():
    assert LagMode in REGISTRY and mode_by_id("afterself") is LagMode
    keys = [getattr(m, "key", m.id[:1]) for m in REGISTRY]
    assert LagMode.key == ";" and len(keys) == len(set(keys))
    assert ord(";") in AUTO_RELEASE_KEYS
    globals_taken = set("sgariqm`,.-=_+0123456789[]? ")
    for k in COMMAND_KEYS.values():
        assert k not in globals_taken and k not in keys, k
    assert set(LagMode.release_keys) == set(COMMAND_KEYS.values())
    assert not set(COMMAND_KEYS) & FREE_COMMANDS      # both take the budget


def test_looks_land_on_the_default_and_stay_in_range():
    names = list(LagMode.BUILTIN)
    assert 2 <= len(names) <= 7          # the web, four plain, chrome, roots
    assert LagMode().safe_look() == names[0] == "tracking web"
    assert LagMode.DEFAULTS == LagMode.BUILTIN["tracking web"]
    assert LagMode.DEFAULTS["layer"] == "web"
    assert {cfg["shape"] for cfg in LagMode.BUILTIN.values()} <= set(SHAPES)


def test_panel_has_five_knobs_and_says_how_it_differs():
    m = LagMode()
    m.host = _stub_host()
    m.configure_ui(m.host.ui)
    knobs = [w for _s, w in walk_spec(m.panel_spec())
             if getattr(w, "attr", "").startswith("lg_")]
    assert [w.label for w in knobs] == ["Depth", "Spread", "shape", "Flip", "layer"]
    assert [w.hand for w in knobs[:2]] == ["R", "L"]
    # every knob sits inside a section, the five in AFTERSELF
    spec = m.panel_spec()
    assert all(isinstance(sec, Section) for sec in spec)
    lag = next(sec for sec in spec if sec.title == "AFTERSELF")
    assert [w.label for w in lag.widgets] == ["Depth", "Spread", "shape", "Flip", "layer"]
    doc = sys.modules[LagMode.__module__].__doc__
    assert "long exposure" in doc and "Echo" in doc and "BLEND" in doc
    for w in knobs:
        assert w.tip and all(ord(c) < 128 for c in w.tip + w.label)


def test_depth_zero_hides_what_it_makes_dead():
    m = LagMode()
    gated = [w for _s, w in walk_spec(m.panel_spec())
             if getattr(w, "show_when", None) is not None]
    assert {w.attr for w in gated} == {"lg_prism", "lg_shape_idx", "lg_flip",
                                       "lg_layer_idx"}
    for w in gated:
        assert not w.show_when(SimpleNamespace(lg_depth=0.0))
        assert w.show_when(SimpleNamespace(lg_depth=0.3))


RUN_PY = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                      "experiments", "05-live-webcam", "run.py")


def test_the_launcher_boots_lag(monkeypatch):
    spec = importlib.util.spec_from_file_location("dtouch_run_lag", RUN_PY)
    run = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(run)
    made = {}

    class FakeHost:
        def __init__(self, mode, **kw):
            made["mode"] = mode

        def run(self):
            pass

    monkeypatch.setattr(run, "Host", FakeHost)
    monkeypatch.setattr(sys, "argv", ["run.py", "--mode", "lag"])
    run.main()
    assert isinstance(made["mode"], LagMode)
    assert run.MODE_ARG["afterself"] == "afterself"
    assert run.preset_owners("time tiles") == ["afterself"]


# ----- 1. still means live --------------------------------------------------

@pytest.mark.parametrize("flip", [False, True])
@pytest.mark.parametrize("shape", list(SHAPES))
def test_a_still_scene_is_the_live_frame_and_no_delay(shape, flip):
    """300 frames of a still room with sensor noise, at full depth and prism:
    the delay map stays exactly zero and every frame is the live one within
    the grain."""
    m, _ = _rig(lg_depth=2.0, lg_prism=1.0, lg_shape_idx=SHAPES.index(shape),
                lg_flip=flip)
    grain = LAG["grain"] * 255 / 2
    try:
        worst_mean = worst_max = 0.0
        for i in range(300):
            f = _still(i)
            out = m.step(f, None, DT)
            d = np.abs(out.astype(np.float32) - _live(f).astype(np.float32))
            worst_mean = max(worst_mean, float(d.mean()))
            worst_max = max(worst_max, float(d.max()))
            if i % 50 == 49:
                assert float(m.gl.delay().max()) == 0.0, (shape, flip, i)
        assert worst_mean <= grain / 2 + 0.5, worst_mean
        assert worst_max <= grain + 2.0, worst_max
    finally:
        m.stop()


# ----- 2. it answers the performer ------------------------------------------

def _effect(depth, scene, n=60, **ui):
    """Tail frames of a run, and each one's distance from its live frame."""
    m, _ = _rig(lg_depth=depth, **ui)
    try:
        outs = _run(m, scene, n)
    finally:
        m.stop()
    tail = outs[-16:]
    return [o for o, _f in tail], float(np.mean([_mad(o, _live(f)) for o, f in tail]))


def test_a_moving_dot_at_depth_point_three_clears_the_floor():
    small = lambda i: _moving(i, speed=4.0, r=HH // 10)
    lagged, _ = _effect(0.3, small)
    live, _ = _effect(0.0, small)
    d = float(np.mean([_mad(a, b) for a, b in zip(lagged, live)]))
    assert d >= FLOOR, d


def test_moving_and_still_input_differ_clearly():
    """The look's whole point: it is the camera when you hold still and
    visibly not the camera when you move."""
    _, moving = _effect(1.0, _moving)
    _, still = _effect(1.0, _still)
    assert still <= 1.0, still
    assert moving >= 4.0, moving
    assert moving >= 8 * max(still, 0.1), (moving, still)


def test_stillness_brings_the_picture_back_to_now():
    m, _ = _rig(lg_depth=1.0)
    try:
        _run(m, _moving, 45)
        assert float(m.gl.delay().max()) > 3.0
        frozen = _backdrop()
        for i in range(75):                   # 2.5 s of a still room
            m.step(_noisy(frozen, 2000 + i), None, DT)
        assert float(m.gl.delay().max()) < 1.0
    finally:
        m.stop()


def test_lag_follows_the_mover_not_the_whole_room():
    """smooth: delay builds where the disc moves and stays zero far away."""
    r = HH // 6
    m, _ = _rig(lg_depth=1.0)
    try:
        _run(m, lambda i: _noisy(_disc(_backdrop(), 60 + 3 * i, HH * 0.55, r,
                                       (60, 230, 250)), i), 30)
        d = m.gl.delay()
        dh, dw = d.shape
        near = d[int(dh * 0.45):int(dh * 0.65), int(dw * (60 + 90) / W) - 8:
                 int(dw * (60 + 90) / W) + 8]
        far = d[:, int(dw * 0.85):]
        assert float(near.max()) > 2.0
        assert float(far.max()) == 0.0
    finally:
        m.stop()


def test_a_camera_pan_lags_less_than_a_performer():
    """The whole room sliding (a handheld camera) is not performance: the
    motion floor takes it off, so it lags far less than one moving body."""
    room = cv2.resize(_backdrop(), (W + 200, HH), interpolation=cv2.INTER_LINEAR)

    def pan(i):
        x = int(100 + 60 * np.sin(i / 8.0))
        return _noisy(np.ascontiguousarray(room[:, x:x + W]), i)

    def body(i):
        x = W / 2 + 60 * np.sin(i / 8.0)
        return _noisy(_disc(_backdrop(), x, HH * 0.5, HH / 5, (60, 230, 250)), i)

    means = {}
    for name, scene in (("pan", pan), ("body", body)):
        m, _ = _rig(lg_depth=1.0)
        try:
            _run(m, scene, 60)
            means[name] = float(m.gl.delay().mean())
        finally:
            m.stop()
    assert means["pan"] < 0.5 * means["body"], means


def test_an_open_palm_shows_the_past_and_a_pinch_closes_it():
    hs = H.Hands(enabled=True, aspect=W / HH)
    hs.R.on = hs.R.tracked = True
    hs.R.x, hs.R.y, hs.R.span, hs.R.pinch = 0.7, 0.5, 0.3, 0.0
    m, host = _rig(hands=hs, lg_depth=1.0)
    try:
        _run(m, _still, 40)
        d = m.gl.delay()
        dh, dw = d.shape
        assert float(d[int(dh * 0.5), int(dw * 0.7)]) > 5.0
        assert float(d[int(dh * 0.5), int(dw * 0.15)]) == 0.0
        hs.R.pinch = 1.0
        _run(m, _still, 60, start=40)
        assert float(m.gl.delay().max()) < 0.5
    finally:
        m.stop()


@pytest.mark.parametrize("shape", list(SHAPES))
def test_every_shape_answers_motion(shape):
    _, moving = _effect(1.0, _moving, lg_shape_idx=SHAPES.index(shape))
    assert moving >= 2.0, (shape, moving)


def _small_mover(i):
    """A small disc swinging in the middle third of a colourful room."""
    x = W / 2 + 40 * np.sin(i / 5.0)
    return _noisy(_disc(_backdrop(), x, HH * 0.55, HH / 10, (60, 230, 250)), i)


def _saturation(rgb):
    o = rgb.astype(np.float32)
    return float((o.max(axis=-1) - o.min(axis=-1)).mean())


def test_flip_shows_on_a_still_room():
    """A still room's past is the room itself, so lag alone cannot show
    Flip. The age grade does: while a small body moves, the room far from
    it turns visibly dim and grey; held still, it comes back in colour."""
    m, _ = _rig(lg_depth=1.0, lg_flip=True)
    far = (slice(0, HH), slice(0, W // 5))           # the left fifth
    try:
        outs = _run(m, _small_mover, 60)
        o, f = outs[-1]
        live = _live(f).astype(np.float32)
        assert _mad(o[far], live[far]) >= 6.0, _mad(o[far], live[far])
        assert _saturation(o[far]) < 0.75 * _saturation(live[far])
        assert _lum(o[far]) < _lum(live[far])
        frozen = _backdrop()
        for i in range(75):
            out = m.step(_noisy(frozen, 3000 + i), None, DT)
        assert _mad(out[far], _live(frozen)[far]) <= 1.5
    finally:
        m.stop()


def test_a_late_part_is_drawn_dim_and_cool():
    """Without Flip the grade lands only where the picture lags: the room
    far from the mover stays the camera."""
    m, _ = _rig(lg_depth=1.4, lg_prism=0.0)
    far = (slice(0, HH), slice(0, W // 5))
    try:
        outs = _run(m, _small_mover, 60)
        d = m.gl.delay()
    finally:
        m.stop()
    o, f = outs[-1]
    live = _live(f)
    assert _mad(o[far], live[far]) <= 1.5
    dh, dw = d.shape
    ys, xs = np.nonzero(d >= LAG["gradeFull"])
    assert len(ys) > 50
    py, px = (ys * HH) // dh, (xs * W) // dw
    lagged, now = o[py, px].astype(np.float32), live[py, px].astype(np.float32)
    sat = lambda a: float((a.max(-1) - a.min(-1)).mean())
    assert sat(lagged) < 0.6 * sat(now), (sat(lagged), sat(now))


def test_flip_lags_the_still_room_while_you_move():
    m, _ = _rig(lg_depth=1.0, lg_flip=True)
    try:
        _run(m, _moving, 45)
        d = m.gl.delay()
        assert float(np.median(d)) > 5.0        # the room fell into the past
    finally:
        m.stop()


# ----- 3. time never cuts ---------------------------------------------------

def test_no_channel_age_moves_more_than_a_slice_a_frame():
    """Hammer the knobs while a disc moves and then stops: depth 0 <-> 2,
    prism 0 <-> 1, every shape, flip on and off. Red's age is the fastest."""
    m, host = _rig(lg_depth=0.0, lg_prism=0.0)
    ui = host.ui
    try:
        prev_d = m.gl.delay()
        prev_a = prism_a(0.0)
        worst = 0.0
        for i in range(150):
            if i % 10 == 0:
                ui.lg_depth = 2.0 if ui.lg_depth == 0.0 else 0.0
                ui.lg_prism = 1.0 if ui.lg_prism == 0.0 else 0.0
                ui.lg_shape_idx = (ui.lg_shape_idx + 1) % len(SHAPES)
            if i % 25 == 0:
                ui.lg_flip = not ui.lg_flip
            f = _moving(i, speed=8.0) if i < 110 else _still(i)
            m.step(f, None, DT)
            d, a = m.gl.delay(), prism_a(m.prism)
            age_now = np.minimum(d * (1 + 2 * a), 31.0)
            age_was = np.minimum(prev_d * (1 + 2 * prev_a), 31.0)
            worst = max(worst, float(np.abs(age_now - age_was).max()),
                        float(np.abs(d - prev_d).max()))
            prev_d, prev_a = d, a
        assert worst <= 1.0 + 0.02, worst          # half-float rounding
        assert worst > 0.3                          # it really moved
    finally:
        m.stop()


# ----- 4. flash -------------------------------------------------------------

def _lum(rgb):
    o = rgb.astype(np.float32)
    return float((o[..., 0] * 0.2126 + o[..., 1] * 0.7152 + o[..., 2] * 0.0722).mean()) / 255.0


def _jumps(lums):
    return sum(1 for a, b in zip(lums, lums[1:]) if abs(b - a) > 0.1)


class _Kept(LagMode):
    """The shell stops the mode when its run ends; keep the engine alive."""

    def stop(self):
        pass

    def really_stop(self):
        LagMode.stop(self)


class _Source:
    name = "scene"

    def __init__(self, scene):
        self.scene, self.i = scene, 0

    def read(self):
        self.i += 1
        return True, self.scene(self.i)

    def release(self):
        pass


def _big_mover(i):
    """A wide bright body swinging across, fast: the worst case for a
    frame-wide timing change."""
    w, h = 192, 108
    img = _backdrop(w=w, h=h)
    x = int(w * (0.5 + 0.35 * np.sin(i / 6.0)))
    img[10:100, max(0, x - 40):x + 40] = (240, 240, 240)
    return _noisy(img, i)


@pytest.mark.parametrize("key,attr", [("h", "lg_shape_idx"), ("f", "lg_flip")])
def test_held_shape_and_flip_keys_take_the_budget(tmp_path, key, attr):
    host = Host(_Kept(), source=_Source(_big_mover), res=(192, 108), show=False,
                preset=None, max_frames=2,
                presets_path=str(tmp_path / "p.json"),
                state_path=str(tmp_path / "s.json"))
    host.run()
    m = host.mode
    try:
        if m.engine != "gl":
            pytest.skip("no GL context available (CI)")
        host._wire_keys()
        t = [1000.0]
        host.scene_clock = lambda: t[0]
        lums, seen = [], []
        for i in range(150):
            cam = _big_mover(i)
            if i >= 30 and i % 2 == 0:
                host._route_key(ord(key))
            if host.ui.pending_preset:
                host._apply_pending_preset()
            out = m.step(cam, None, 1 / 60).copy()
            lums.append(_lum(cv2.cvtColor(host._compose_frame(out, cam), cv2.COLOR_BGR2RGB)))
            seen.append(getattr(host.ui, attr))
            t[0] += 1 / 60
        changes = sum(1 for a, b in zip(seen[30:], seen[31:]) if a != b)
        assert 2 <= changes <= FLOOR_JUMPS_PER_S * 2, changes
        assert _jumps(lums[30:]) <= FLOOR_JUMPS_PER_S * 2, _jumps(lums[30:])
    finally:
        m.really_stop()


def test_the_effect_adds_no_flash_to_a_strobing_subject():
    """A disc that blinks white and black eight times a second while it
    moves: the output may follow the source's flashes but never add one."""
    def strobe(i):
        img = _backdrop()
        on = (i // 2) % 2 == 0
        x = 60 + 4 * (i % 50)
        return _noisy(_disc(img, x, HH * 0.5, HH * 0.35,
                            (250, 250, 250) if on else (5, 5, 5)), i)

    m, _ = _rig(lg_depth=2.0, lg_prism=1.0)
    try:
        outs = _run(m, strobe, 120)
    finally:
        m.stop()
    out_j = _jumps([_lum(o) for o, _f in outs])
    src_j = _jumps([_lum(_live(f)) for _o, f in outs])
    assert out_j <= src_j, (out_j, src_j)


def test_a_body_arriving_late_does_not_flash():
    """A wide body steps in and swings: the lag may show it late, but the
    picture's brightness never jumps more often than the floor allows."""
    def arrive(i):
        return _still(i, 192, 108) if i < 20 else _big_mover(i)

    m, _ = _rig(res=(192, 108), lg_depth=2.0, lg_prism=1.0)
    try:
        lums = [_lum(m.step(arrive(i), None, DT)) for i in range(90)]
    finally:
        m.stop()
    assert _jumps(lums) <= 1 + FLOOR_JUMPS_PER_S * 3, _jumps(lums)


def _most_jumps_in_a_second(lums, fps=30):
    """Most >10% mean-luminance jumps in any 1 s window."""
    flags = [1 if abs(b - a) > 0.1 else 0 for a, b in zip(lums, lums[1:])]
    return max(sum(flags[i:i + fps]) for i in range(max(1, len(flags) - fps + 1)))


def _strobing_room(i, period=20, w=640, h=360, swing=6.0):
    """A panel over the left 60% of the frame that flicks between near-white
    and near-black every period / 2 frames (1.5 Hz at 20), while a wide
    bright body swings across the whole width in front of it."""
    img = _backdrop(w=w, h=h)
    img[:, :int(w * 0.6)] = 240 if (i // (period // 2)) % 2 == 0 else 20
    x = int(w * (0.5 + 0.38 * np.sin(i / swing)))
    img[h // 9:h - h // 9, max(0, x - w // 9):x + w // 9] = (235, 235, 235)
    return _noisy(img, i)


@pytest.mark.parametrize("period,swing", [(20, 6.0), (40, 6.0), (20, 10.0)])
@pytest.mark.parametrize("look,flip", [(n, False) for n in LagMode.BUILTIN]
                         + [(n, True) for n in LagMode.BUILTIN])
def test_a_strobing_room_gains_no_flash(look, flip, period, swing):
    """A large panel strobing behind a swinging body, in every look, Flip on
    and off: the output never jumps in brightness more often in a second
    than the camera does. The past replayed faster (a falling delay) or out
    of step across the panel must not add a flash."""
    cfg = LagMode.BUILTIN[look]
    m, _ = _rig(res=(640, 360), lg_depth=cfg["depth"], lg_prism=cfg["prism"],
                lg_shape_idx=SHAPES.index(cfg["shape"]), lg_flip=flip,
                lg_layer_idx=LAYER_OPTIONS.index(cfg["layer"]))
    try:
        out, src = [], []
        for i in range(240):
            f = _strobing_room(i, period, swing=swing)
            out.append(_lum(m.step(f, None, DT)))
            src.append(_lum(_live(f)))
    finally:
        m.stop()
    o, s = _most_jumps_in_a_second(out[30:]), _most_jumps_in_a_second(src[30:])
    assert o <= s, (look, flip, o, s)


def _fine(w, h, seed, lo=30, hi=130):
    """Fine texture: noise in three-pixel blocks, finer than a 480 x 270
    history tile can hold at 720p and as fine as a 960 x 540 one can."""
    rng = np.random.default_rng(seed)
    small = rng.integers(lo, hi, (h // 3 + 1, w // 3 + 1, 3)).astype(np.uint8)
    return np.repeat(np.repeat(small, 3, 0), 3, 1)[:h, :w]


def _sharpness(rgb):
    g = cv2.cvtColor(np.ascontiguousarray(rgb), cv2.COLOR_RGB2GRAY)
    return float(cv2.Laplacian(g, cv2.CV_64F).var())


@pytest.mark.parametrize("flip", [False, True])
def test_moving_keeps_the_picture_sharp(flip, monkeypatch):
    """At 720p a finely textured room with a finely textured body swinging
    through it, smooth shape, against Depth 0. The past is stored at 960 x 540; where the
    room has not changed over its delay the live detail is put back on it.
    With Flip the still room lags and keeps 80% of the detail. Without it
    the late body copies cover a third of the frame and are softer than a
    live body: the frame keeps over half (a 480 x 270 history kept 26%).
    The age grade is off here: it dims the past on purpose, which is tone,
    not lost detail."""
    monkeypatch.setitem(LAG, "grade", 0.0)
    w, h = 1280, 720
    room, body = _fine(w, h, 1), _fine(260, 560, 2, 150, 250)

    def scene(i):
        img = room.copy()
        x = int(w * (0.5 + 0.3 * np.sin(i / 7.0))) - 130
        img[80:640, x:x + 260] = body
        return img

    got = {}
    for depth in (0.0, 1.0):
        m, _ = _rig(res=(w, h), lg_depth=depth, lg_flip=flip,
                    lg_shape_idx=SHAPES.index("smooth"))
        try:
            outs = [m.step(scene(i), None, DT) for i in range(60)]
            if depth:
                assert float(m.gl.delay().max()) > 5.0
        finally:
            m.stop()
        got[depth] = np.mean([_sharpness(o) for o in outs[40:]])
    assert got[1.0] >= (0.8 if flip else 0.55) * got[0.0], got


def test_a_fixed_delay_moves_on_every_frame():
    """The history writes every second frame. Each channel's age takes the
    ring's phase off, so a held delay plays the past on every frame instead
    of holding still between writes and stepping on each one."""
    hs = H.Hands(enabled=True, aspect=W / HH)
    hs.R.on = hs.R.tracked = True
    hs.R.x, hs.R.y, hs.R.span, hs.R.pinch = 0.5, 0.5, 0.4, 0.0

    xs = np.arange(W, dtype=np.float32)

    def sweep(i):                      # stripes sliding 3 px a frame
        row = 128 + 100 * np.sin(2 * np.pi * (xs - 3 * i) / 40.0)
        img = np.repeat(np.repeat(row[None, :, None], HH, 0), 3, 2)
        return img.astype(np.uint8)    # no noise: a held frame is identical

    m, _ = _rig(hands=hs, lg_depth=1.0, lg_prism=0.0)
    try:
        outs = [m.step(sweep(i), None, DT).astype(np.float32) for i in range(90)]
        assert float(m.gl.delay()[HH // 2 * 135 // HH, 120]) > 10.0
    finally:
        m.stop()
    win = (slice(HH // 2 - 20, HH // 2 + 20), slice(W // 2 - 40, W // 2 + 40))
    held = [float(np.abs(a[win] - b[win]).mean()) < 1.0
            for a, b in zip(outs[60:], outs[61:])]
    assert not any(held), held


def test_start_and_stop_are_idempotent_and_headless():
    m, host = _rig()
    m.step(_still(0), None, DT)
    m.stop()
    m.stop()
    m.start(host)
    assert m.engine == "gl"
    assert m.step(_still(1), None, DT).shape == (HH, W, 3)
    m.stop()


# ----- the shared unit ------------------------------------------------------

from dtouch import lag_looks                                    # noqa: E402
from dtouch.lag_gl import FILES, LAG_DIR, delay_source, lag_source, out_source  # noqa: E402
from test_physarum_gl import _lint_es300                       # noqa: E402


@pytest.mark.parametrize("name", FILES)
def test_shader_is_marked_and_stays_inside_glsl_es_300(name):
    body = open(os.path.join(LAG_DIR, name), encoding="utf-8").read()
    assert "browser-shared: dtouch/shaders/lag" in body
    assert "#version" not in body and "precision " not in body
    _lint_es300(name, body)
    assert "—" not in body                     # no em dashes


def test_the_unit_holds_only_what_its_readme_lists():
    readme = open(os.path.join(LAG_DIR, "README.md"), encoding="utf-8").read()
    files = sorted(f for f in os.listdir(LAG_DIR) if not f.startswith("."))
    assert files == sorted(list(FILES) + ["README.md", "lag.json"])
    for f in FILES + ("lag.json",):
        assert f"`{f}`" in readme, f


def test_lag_json_matches_its_exporter():
    on_disk = open(lag_looks.LAG_JSON_PATH, encoding="utf-8").read()
    assert on_disk == lag_looks.dumps()


def test_every_program_compiles_under_330_core():
    moderngl = pytest.importorskip("moderngl")
    try:
        ctx = oscompat.create_gl_context(moderngl)
    except Exception as e:                    # noqa: BLE001
        pytest.skip(f"no GL context available (CI): {e}")
    try:
        vs = lag_source("quad.vert")
        for fs in (lag_source("fresh.frag"), lag_source("reduce.frag"),
                   lag_source("blur.frag"), delay_source(), out_source(),
                   lag_source("luma.frag"),
                   lag_source("ink.frag")):
            ctx.program(vertex_shader=vs, fragment_shader=fs).release()
    finally:
        ctx.release()


def test_with_sound_on_the_music_sets_how_late_you_arrive():
    """The owner, 2026-12-01: sound did nothing visible in Afterself. With
    Sound react on, a quiet stretch brings you nearly live and full bass
    trails you furthest; without sound the look's depth holds."""
    from dtouch.lag import LAG, bass_depth
    assert bass_depth(1.0, 0.0, False) == 1.0
    assert bass_depth(1.0, 1.0, False) == 1.0
    assert bass_depth(1.0, 0.0, True) == LAG["soundFloor"] < 0.5
    assert bass_depth(1.0, 1.0, True) == 1.0 + LAG["bassGain"]
    assert bass_depth(1.4, 1.0, True) == LAG["depthMax"]
