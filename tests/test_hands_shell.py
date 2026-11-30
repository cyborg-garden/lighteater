"""Hands in the shell: the brief's acceptance checks, through the real Host.

The Host runs headless (show=False, a synthetic frame source). The tracker
is a stand-in that plays a landmark stream; where the test is about the
thread, the real `Tracker` runs with a fake detector. Nothing here opens a
camera or loads a model.
"""
import threading
import time
import types

import cv2
import numpy as np
import pytest

from dtouch import hands as H
from dtouch import hands_shell as S
from dtouch import hands_track as T
from dtouch.commands import CommandRegistry
from dtouch.hud import OverlayState
from dtouch.matte import make_matte, select_matte
from dtouch.modes import REGISTRY
from dtouch.panelspec import Toggle, visible, walk_spec
from dtouch.shell import Host
from hand_fixture import ASPECT, hand_points, pinch_hold_stream

from conftest import assert_within, best_ms
from test_shell import GlFreeParticles, _paths

RES = (192, 108)
FPS = 30.0


class Source:
    """A drifting gradient, 16:9, one frame per read. Every read advances
    the test clock by 1/30 s and calls `on_read(i)`."""
    name = "synthetic"

    def __init__(self, on_read=None, w=96, h=54):
        self.w, self.h, self.i, self.on_read = w, h, 0, on_read
        self.t = 0.0

    def read(self):
        self.i += 1
        self.t = self.i / FPS
        if self.on_read:
            self.on_read(self.i)
        x = (np.arange(self.w, dtype=np.float32) * 2 + self.i * 3) % 256
        img = np.repeat(x[None, :], self.h, axis=0).astype(np.uint8)
        return True, cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)

    def release(self):
        pass


class Probe(GlFreeParticles):
    """A GL-free mode whose picture is the camera frame, and which writes
    down the hands it was given on every step."""

    def start(self, host):
        self.host = host
        self.seen = []

    def step(self, frame_bgr, audio_levels, dt):
        hands = H.of(self.host)
        self.seen.append((hands, hands.uniforms()))
        w, h = self.host.res
        return cv2.cvtColor(cv2.resize(frame_bgr, (w, h)), cv2.COLOR_BGR2RGB)


class StreamTracker:
    """Stands in for hands_track.Tracker: plays [(t, detections), ...] and
    answers at once, each result stamped with its own time."""

    def __init__(self, stream):
        self.stream = list(stream)
        self.i = 0
        self.ready, self.error = True, None
        self.offers, self.started, self.stopped = [], False, False
        self._out = []

    def start(self):
        self.started = True

    def offer(self, frame, t):
        self.offers.append((frame.shape, t))
        while self.i < len(self.stream) and self.stream[self.i][0] <= t + 1e-9:
            self._out.append(self.stream[self.i])
            self.i += 1
        return True

    def poll(self):
        out, self._out = self._out, []
        return out

    def stop(self, wait=0.0):
        self.stopped = True


def _stream(fn, seconds=4.0, hz=FPS):
    return [(i / hz, fn(i / hz)) for i in range(1, int(seconds * hz) + 1)]


def _host(tmp_path, frames, mode=None, tracker=None, hands_on=True,
          knobs_on=False, on_read=None, **kw):
    """A headless Host whose rig runs on the source's clock. `tracker` is
    what the rig will start when Hands goes on at the first frame."""
    holder = {}

    def read(i):
        ui = holder["host"].ui
        if i == 1:
            ui.hands, ui.hand_knobs = hands_on, knobs_on
        if on_read:
            on_read(i, holder["host"])

    src = Source(on_read=read)
    host = Host(mode or Probe(), source=src, res=RES, show=False,
                max_frames=frames, preset=None, **_paths(tmp_path), **kw)
    holder["host"] = host
    rig = host.hand_rig
    rig.clock = lambda: src.t
    rig.available = lambda: None
    if tracker is not None:
        rig.make_tracker = lambda: tracker
    return host


def _toasts(host):
    return [t.text for t in host.hud.toasts._hints]


def _hints(host):
    """Record every hint the host posts from here on: [(text, args, kw)]."""
    said = []
    hint = host.hud.toasts.hint
    host.hud.toasts.hint = lambda text, *a, **k: (said.append((text, a, k)),
                                                  hint(text, *a, **k))[1]
    return said


# ----- off by default ---------------------------------------------------------------

def test_hands_are_off_at_boot_and_nothing_is_started(tmp_path):
    made = []
    mode = Probe()
    host = Host(mode, source=Source(), res=RES, show=False, max_frames=6,
                preset=None, **_paths(tmp_path))
    host.hand_rig.make_tracker = lambda: made.append(1)
    host.hand_rig.available = lambda: made.append("asked")
    host.run()
    assert made == []
    assert host.ui.hands is False and host.ui.hand_knobs is False
    assert host.hands is H.NO_HANDS and H.latest() is H.NO_HANDS
    assert all(h is H.NO_HANDS for h, _u in mode.seen)


def test_the_panel_has_the_two_switches_ahead_of_record(tmp_path):
    host = Host(Probe(), source=Source(), res=RES, show=False, max_frames=0,
                preset=None, **_paths(tmp_path))
    rows = [w for _s, w in walk_spec(host.compose_spec(host._boot_mode))]
    attrs = [getattr(w, "attr", None) for w in rows]
    i = attrs.index("hands")
    assert attrs[i:i + 3] == ["hands", "hand_knobs", "record"]
    hands_row, knobs_row = rows[i], rows[i + 1]
    assert isinstance(hands_row, Toggle) and isinstance(knobs_row, Toggle)
    assert hands_row.save is False and knobs_row.save is False
    # Pinch knobs is a dead control until Hands is on, so it hides
    off = type("S", (), {"hands": False})()
    on = type("S", (), {"hands": True})()
    assert visible(off, hands_row) and not visible(off, knobs_row)
    assert visible(on, knobs_row)


def test_the_switches_are_named_commands(tmp_path):
    host = Host(Probe(), source=Source(), res=RES, show=False, max_frames=2,
                preset=None, **_paths(tmp_path))
    host.run()
    host.hand_rig.available = lambda: None          # Hands can start here
    reg = CommandRegistry()
    host.hand_rig.register(reg)
    assert reg.get("hands.toggle").key is None      # no free key to bind
    reg.get("hands.toggle").run()
    assert host.ui.hands is True
    reg.get("hands.knobs").run()
    assert host.ui.hand_knobs is True
    reg.get("hands.toggle").run()
    assert host.ui.hands is False
    # and the shell registers them with its own commands
    host._wire_keys()
    assert host.reg.get("hands.toggle") and host.reg.get("hands.knobs")
    host.mode.stop()


# ----- acceptance 1: the stream reaches the mode and the uniforms --------------------

def test_a_landmark_stream_reaches_the_uniforms_within_one_frame(tmp_path):
    """The hand first appears in the tracker's answer for frame 10. The
    mode stepping frame 10 already reads it, in host.hands and in the
    arrays set_uniforms writes."""
    first = 10

    def dets(t):
        return [hand_points(0.3, 0.6)] if t >= first / FPS - 1e-9 else []

    mode = Probe()
    host = _host(tmp_path, 20, mode=mode, tracker=StreamTracker(_stream(dets)))
    host.run()
    assert len(mode.seen) == 20
    for k, (hands, (u_hand, u_tip)) in enumerate(mode.seen, start=1):
        if k < first:
            assert hands.count == 0 and u_hand[0, 2] == 0.0, k
        else:
            assert hands.L.on, k
            assert u_hand[0, :2] == pytest.approx([0.3, 0.6], abs=0.01), k
            assert (u_tip[:5] > 0.0).all(), k
    # frame 10 itself: there, and one frame later its span has begun to grow
    assert mode.seen[first - 1][0].L.tracked
    assert mode.seen[first][1][0][0, 2] > 0.0
    assert all(h.enabled for h, _u in mode.seen)


def test_each_frame_gets_one_offer_of_the_mirrored_frame(tmp_path):
    tr = StreamTracker([])
    host = _host(tmp_path, 8, tracker=tr)
    host.run()
    assert tr.started and tr.stopped
    assert len(tr.offers) == 8
    assert {shape for shape, _t in tr.offers} == {(54, 96, 3)}
    ts = [t for _s, t in tr.offers]
    assert ts == sorted(ts) and ts[1] - ts[0] == pytest.approx(1 / FPS)


# ----- acceptance 2: step() never waits for the tracker ---------------------------------

class StuckDetector:
    def __init__(self, gate):
        self.gate, self.calls = gate, 0

    def detect(self, bgr, t):
        self.calls += 1
        self.gate.wait(5.0)
        return []

    def close(self):
        pass


def test_a_tracker_that_never_answers_does_not_slow_the_frames(tmp_path):
    """The real worker thread with a detector that blocks for 5 s. Sixty
    frames still go by in a fraction of that."""
    gate = threading.Event()
    det = StuckDetector(gate)
    host = _host(tmp_path, 60)
    host.hand_rig.make_tracker = lambda: T.Tracker(lambda: det)
    worst = [0.0]
    real_tick = host.hand_rig.tick

    def timed(frame):
        a = time.perf_counter()
        real_tick(frame)
        worst[0] = max(worst[0], time.perf_counter() - a)

    host.hand_rig.tick = timed
    t0 = time.perf_counter()
    try:
        count, _out = host.run()
    finally:
        gate.set()
    took = time.perf_counter() - t0
    assert count == 60
    assert took < 4.0, "60 frames took %.2f s behind a stuck detector" % took
    assert worst[0] < 0.25, "one tick waited %.3f s" % worst[0]
    assert det.calls <= 1


class SlowDetector:
    def __init__(self, seconds):
        self.seconds, self.calls, self.closed = seconds, 0, False

    def detect(self, bgr, t):
        self.calls += 1
        time.sleep(self.seconds)
        return []

    def close(self):
        self.closed = True


def test_teardown_waits_for_a_detection_in_flight(tmp_path):
    """The run ends while the detector is mid-call. By the time run()
    returns the worker has finished and closed the detector."""
    det = SlowDetector(0.3)
    made = []

    def make():
        made.append(T.Tracker(lambda: det))
        return made[0]

    host = _host(tmp_path, 400)
    host.hand_rig.make_tracker = make

    def stop_once_busy(frame, real=host.hand_rig.tick):
        real(frame)
        if made and made[0].busy:
            host.max_frames = 0                  # end the run mid-detection

    host.hand_rig.tick = stop_once_busy
    host.run()
    assert det.calls == 1, "the run ended before a detection was in flight"
    assert not made[0].alive and det.closed


def test_switching_off_mid_show_does_not_wait_for_the_detector(tmp_path):
    gate = threading.Event()
    det = StuckDetector(gate)
    host = _host(tmp_path, 40,
                 on_read=lambda i, h: i == 30 and setattr(h.ui, "hands", False))
    host.hand_rig.make_tracker = lambda: T.Tracker(lambda: det)
    worst = [0.0]
    real_tick = host.hand_rig.tick

    def timed(frame):
        a = time.perf_counter()
        real_tick(frame)
        worst[0] = max(worst[0], time.perf_counter() - a)

    host.hand_rig.tick = timed
    t0 = time.perf_counter()
    try:
        host.run()
    finally:
        gate.set()
    assert det.calls == 1                        # it was mid-call at frame 30
    assert worst[0] < 0.25 and time.perf_counter() - t0 < 2.0
    assert host.hand_rig.tracker is None and host.ui.hands is False


class _InstantTracker(StreamTracker):
    """Takes a frame on every offer and shrinks it like the real one."""

    def offer(self, frame, t):
        self.small = T.shrink(frame)
        return StreamTracker.offer(self, frame, t)


def test_a_tick_costs_a_small_fraction_of_a_frame(tmp_path, perf_reference):
    """The render thread's whole share of hands, at 1080p with two hands
    tracked, on its most expensive kind of frame: one where the worker takes
    a frame AND a result comes back (shrink, fold the result in, smooth,
    publish, run the knobs). The real tracker makes at most 20 such frames
    a second; here every tick is one.

    Measured 0.24 ms against a 0.365 ms reference pass: 0.66x. A frame with
    nothing to take or fold measured 0.02 ms."""
    two = _stream(lambda t: [hand_points(0.3, 0.5), hand_points(0.7, 0.5)],
                  seconds=4.0, hz=60.0)
    host = _host(tmp_path, 3, tracker=_InstantTracker(two), knobs_on=True)
    host.run()                                   # boots the UI the rig reads
    rig = host.hand_rig
    rig.make_tracker = lambda: _InstantTracker(two)
    host.ui.hands = host.ui.hand_knobs = True
    frame = np.zeros((1080, 1920, 3), np.uint8)
    clock = [0.0]
    rig.clock = lambda: clock[0]

    def tick():
        clock[0] += 1 / 60.0
        rig.tick(frame)

    for _ in range(30):
        tick()                                   # warm: tracker up, hands in
    assert host.hands.count == 2
    seen = rig.tracker.i
    ms = best_ms(tick)
    assert rig.tracker.i == seen + 15            # every timed tick folded one
    rig.stop()
    assert_within(ms, 0.66, perf_reference,
                  "hands tick at 1080p, two hands, a frame taken every tick")


# ----- acceptance 3: dropout glides ------------------------------------------------------

def test_a_dropout_glides_in_the_shell(tmp_path):
    """The hand is there for a second and then gone. What the mode reads
    eases to zero span over LOST_S of frames, with no step bigger than a
    frame's share, and the hand does not move while it fades."""
    gone = 30

    def dets(t):
        return [hand_points(0.7, 0.5)] if t < gone / FPS - 1e-9 else []

    mode = Probe()
    host = _host(tmp_path, 60, mode=mode, tracker=StreamTracker(_stream(dets)))
    host.run()
    spans = [u[0][1, 2] for _h, u in mode.seen]          # uHand[1].z
    full = spans[gone - 2]
    assert full > 0.1
    tail = spans[gone - 1:gone + int(H.LOST_S * FPS) + 2]
    drops = [a - b for a, b in zip(tail, tail[1:])]
    assert all(d >= -1e-6 for d in drops)
    assert max(drops) <= full / (H.LOST_S * FPS) * 1.05
    assert tail[int(0.25 * FPS)] == pytest.approx(full * 0.5, rel=0.12)
    assert tail[-1] == 0.0 and spans[-1] == 0.0
    fading = [h.R for h, _u in mode.seen[gone:gone + 12]]
    assert all(r.on and not r.tracked for r in fading)
    assert max(abs(r.x - 0.7) for r in fading) < 0.01


# ----- acceptance 5: no mediapipe, no model ---------------------------------------------

def _no_downloads(monkeypatch):
    import urllib.request

    def boom(*a, **k):
        raise AssertionError("the show tried to download something")

    monkeypatch.setattr(urllib.request, "urlopen", boom)
    monkeypatch.setattr(urllib.request, "urlretrieve", boom)


@pytest.mark.parametrize("cls", REGISTRY, ids=lambda c: c.id)
def test_without_mediapipe_every_mode_boots_toasts_and_carries_on(
        cls, tmp_path, monkeypatch, capsys):
    """Hands switched on, on an install without the extra: the mode runs
    its frames, one amber toast names the fix, the switch flips back, the
    hands are simply absent, and nothing is raised, printed as a traceback
    or downloaded."""
    _no_downloads(monkeypatch)
    monkeypatch.setattr(T, "_has_mediapipe", lambda: False)
    said = []
    host = _host(tmp_path, 6, mode=cls())
    host.hand_rig.available = T.availability             # the real check
    hint = host.hud.toasts.hint
    host.hud.toasts.hint = lambda text, *a, **k: (said.append((text, a, k)),
                                                  hint(text, *a, **k))[1]
    try:
        count, out = host.run()
    finally:
        stop = getattr(host.mode, "really_stop", None)
        if stop:
            stop()
    assert count == 6 and out is not None and out.shape == (108, 192, 3)
    mine = [s for s in said if "[person]" in s[0]]
    assert len(mine) == 1, said
    assert mine[0][1][0] == S.AMBER
    assert host.ui.hands is False
    assert host.hands is H.NO_HANDS and host.hand_rig.tracker is None
    assert host._err_seen == {}
    printed = capsys.readouterr()
    assert "Traceback" not in printed.out + printed.err
    assert "hands unavailable: " + T.NO_MEDIAPIPE in printed.out


def test_without_the_model_the_toast_names_the_fetch_command(
        tmp_path, monkeypatch):
    _no_downloads(monkeypatch)
    monkeypatch.setattr(T, "_has_mediapipe", lambda: True)
    missing = tmp_path / "assets" / "hand_landmarker.task"
    monkeypatch.setenv(T.MODEL_ENV, str(missing))
    host = _host(tmp_path, 6)
    host.hand_rig.available = T.availability
    host.run()
    assert any("python -m dtouch.hands_model" in t for t in _toasts(host))
    assert host.ui.hands is False and host.hands is H.NO_HANDS
    assert not missing.exists() and not missing.parent.exists()


def test_the_toast_comes_once_per_attempt_not_once_per_frame(tmp_path):
    said = []
    host = _host(tmp_path, 30,
                 on_read=lambda i, h: i == 15 and setattr(h.ui, "hands", True))
    host.hand_rig.available = lambda: "hands need the [person] extra"
    hint = host.hud.toasts.hint
    host.hud.toasts.hint = lambda text, *a, **k: (said.append(text),
                                                  hint(text, *a, **k))[1]
    host.run()
    assert said.count("hands need the [person] extra") == 2   # frames 1 and 15


def test_a_tracker_that_dies_mid_show_switches_hands_off_and_says_so(tmp_path):
    tr = StreamTracker(_stream(lambda t: [hand_points(0.3, 0.5)]))

    def on_read(i, host):
        if i == 10:
            tr.error = "hand tracking stopped: graph died"

    mode = Probe()
    host = _host(tmp_path, 40, mode=mode, tracker=tr, on_read=on_read)
    said = _hints(host)
    count, _ = host.run()
    assert count == 40
    assert mode.seen[5][0].L.on
    assert host.ui.hands is False and tr.stopped
    assert [t for t, _a, _k in said].count(
        "hand tracking stopped: graph died") == 1
    assert host._err_seen == {}
    # from the performer's side the hand was lost: it eases out, in place
    _assert_glides_out(mode.seen, 9)


def test_a_rig_that_breaks_never_takes_the_picture_down(tmp_path):
    class Broken(StreamTracker):
        def poll(self):
            raise RuntimeError("boom")

    mode = Probe()
    host = _host(tmp_path, 10, mode=mode, tracker=Broken([]))
    count, out = host.run()
    assert count == 10 and len(mode.seen) == 10      # every frame was stepped
    assert host._err_seen == {}                      # no frame error
    assert host.ui.hands is False and host.hands is H.NO_HANDS
    assert any(t.startswith("hands stopped") for t in _toasts(host))


def test_a_mark_that_cannot_be_drawn_switches_hands_off_not_the_window(
        tmp_path):
    tr = StreamTracker(_stream(lambda t: [hand_points(0.3, 0.5)]))
    host = _host(tmp_path, 8, tracker=tr)
    host.run()
    host.ui.hands = True
    host.hands = H.Hands(enabled=True)

    def broken(bgr, hands):
        raise RuntimeError("no font")

    host.hand_rig._draw = broken
    canvas = np.zeros((108, 192, 3), np.uint8)
    host.hand_rig.draw_hud(canvas, OverlayState.HUD)        # does not raise
    assert host.ui.hands is False and host.hands is H.NO_HANDS
    assert any(t.startswith("hands stopped") for t in _toasts(host))


def _assert_glides_out(seen, k):
    """`seen[k]` is the first step after the tracker went (switched off or
    died). From there the left hand's span eases to zero over LOST_S in
    frame-sized steps, the hand stays put, the hands read as not enabled,
    and once it is gone the mode is handed NO_HANDS."""
    # a plain float: pytest 9 refuses a numpy float32 as approx's `abs`
    full = float(seen[k - 1][1][0][0, 2])
    x0, y0 = seen[k - 1][0].L.x, seen[k - 1][0].L.y
    assert full > 0.1
    n = int(round(H.LOST_S * FPS))
    spans = [u[0][0, 2] for _h, u in seen[k - 1:k + n + 2]]
    drops = [a - b for a, b in zip(spans, spans[1:])]
    assert all(d >= -1e-6 for d in drops)
    assert max(drops) <= full / n * 1.1, "span fell in a jump: %r" % (spans,)
    # spans[1] is the step the tracker went on: still full, then a line down
    for j in range(1, n + 2):
        assert spans[j] == pytest.approx(full * (1.0 - (j - 1) / n),
                                         abs=0.02 * full), j
    assert spans[-1] == 0.0
    fading = [h for h, _u in seen[k:k + n - 2]]
    assert all(h.L.on and not h.L.tracked and not h.enabled for h in fading)
    assert max(abs(h.L.x - x0) + abs(h.L.y - y0) for h in fading) < 1e-3
    assert all(h is H.NO_HANDS for h, _u in seen[k + n + 1:])
    assert len(seen) > k + n + 2


def test_hands_switched_back_on_mid_fade_do_not_blink(tmp_path):
    """Off at frame 12 and on again at frame 18, while the hand is still
    easing out. The span turns round and grows; it never drops to zero."""
    tr = StreamTracker(_stream(lambda t: [hand_points(0.3, 0.5)]))
    mode = Probe()

    def on_read(i, host):
        if i == 12:
            host.ui.hands = False
        if i == 18:
            host.ui.hands = True

    host = _host(tmp_path, 40, mode=mode, tracker=tr, on_read=on_read)
    host.run()
    spans = [u[0][0, 2] for _h, u in mode.seen]
    full = spans[10]
    assert min(spans[10:]) > 0.5 * full
    assert spans[16] < 0.9 * full                # it had begun to fade
    assert spans[-1] == pytest.approx(full, rel=0.02)
    assert mode.seen[-1][0].enabled and mode.seen[-1][0].L.tracked


class MatteProbe(GlFreeParticles):
    """GL-free Particles that keeps its matte the way ParticlesMode.step
    does, and writes down what the matte holds each frame."""

    def start(self, host):
        self.host = host
        self.matte_kind, self.mat = "auto", make_matte("auto")
        self.peaks, self.kinds = [], []

    def step(self, frame_bgr, audio_levels, dt):
        ui = self.host.ui
        if ui.matte_name != self.matte_kind:
            mat, self.matte_kind = select_matte(
                ui, "matte_idx", ui.mattes, self.matte_kind,
                self.host.hud.toasts)
            if mat is not None:
                self.mat = mat
        self.kinds.append(self.matte_kind)
        self.peaks.append(float(self.mat.compute(frame_bgr).max()))
        return GlFreeParticles.step(self, frame_bgr, audio_levels, dt)


def _flashes(host):
    said = []
    flash = host.hud.toasts.flash
    host.hud.toasts.flash = lambda text, *a, **k: (said.append((text, a)),
                                                   flash(text, *a, **k))[1]
    return said


def _matte_run(tmp_path, off_how, frames=75):
    """Particles goes onto the hands matte at frame 10 (from luma); Hands
    goes away at frame 40, switched off or with a dead tracker."""
    tr = StreamTracker(_stream(lambda t: [hand_points(0.3, 0.5, size=0.4)]))
    mode = MatteProbe()

    def on_read(i, host):
        ui = host.ui
        if i == 5:
            ui.matte_idx = ui.mattes.index("luma")
        if i == 10:
            ui.matte_idx = ui.mattes.index("hands")
        if i == 40:
            if off_how == "switch":
                ui.hands = False
            else:
                tr.error = "hand tracking stopped: graph died"

    host = _host(tmp_path, frames, mode=mode, tracker=tr, on_read=on_read)
    said = _flashes(host)
    host.run()
    return host, mode, said


@pytest.mark.parametrize("off_how", ["switch", "dead tracker"])
def test_when_hands_go_a_mode_on_the_hands_matte_goes_back_and_is_told(
        tmp_path, off_how):
    """The matte follows the hands while they are there, fades with them
    over LOST_S, and then the cycle steps back to the matte it was on
    before, with the amber toast a refused matte gets. The mode is never
    left on an empty matte."""
    from dtouch.matte import HANDS_OFF_HINT
    host, mode, said = _matte_run(tmp_path, off_how)
    assert mode.kinds[20] == "hands" and mode.peaks[20] > 0.9
    n = int(round(H.LOST_S * FPS))
    fade = mode.peaks[39:39 + n]
    assert all(a >= b - 1e-6 for a, b in zip(fade, fade[1:]))
    assert 0.2 < fade[n // 2] < 0.8
    # back on luma (the matte before hands), and it stays there
    assert host.ui.matte_name == "luma"
    assert set(mode.kinds[39 + n + 2:]) == {"luma"}
    assert all(k == "hands" for k in mode.kinds[10:39 + n - 2])
    assert [s for s in said if s[0] == HANDS_OFF_HINT] == [
        (HANDS_OFF_HINT, (S.AMBER,))]


def test_a_look_that_names_the_hands_matte_with_hands_off_steps_back(
        tmp_path):
    """Hands is never saved and the matte choice is, so a look can ask for
    the hands matte in a session where Hands is off. The cycle steps back
    with the toast instead of holding an empty matte."""
    from dtouch.matte import HANDS_OFF_HINT
    mode = MatteProbe()

    def on_read(i, host):
        if i == 5:
            host.ui.matte_idx = host.ui.mattes.index("edges")
        if i == 10:
            host.ui.matte_idx = host.ui.mattes.index("hands")

    host = _host(tmp_path, 20, mode=mode, hands_on=False, on_read=on_read)
    said = _flashes(host)
    host.run()
    assert host.ui.matte_name == "edges"
    assert "hands" not in mode.kinds
    assert [s[0] for s in said].count(HANDS_OFF_HINT) == 1


# ----- the toggle command tells the truth -------------------------------------------

def test_the_toggle_command_does_not_say_on_when_hands_cannot_start(tmp_path):
    """With the extra missing, running hands.toggle posts the amber fix and
    nothing that says ON."""
    host = _host(tmp_path, 4, hands_on=False)
    host.run()
    host.hand_rig.available = lambda: T.NO_MEDIAPIPE
    flashes, hints = _flashes(host), _hints(host)
    reg = CommandRegistry()
    host.hand_rig.register(reg)
    reg.get("hands.toggle").run()
    assert host.ui.hands is False
    assert flashes == []
    assert [(t, a[0]) for t, a, _k in hints] == [(T.NO_MEDIAPIPE, S.AMBER)]
    host.hand_rig.tick(np.zeros((54, 96, 3), np.uint8))      # and not twice
    assert len(hints) == 1


def test_the_toggle_command_says_on_when_hands_can_start(tmp_path):
    host = _host(tmp_path, 4, hands_on=False)
    host.run()
    flashes = _flashes(host)
    reg = CommandRegistry()
    host.hand_rig.register(reg)
    reg.get("hands.toggle").run()
    assert host.ui.hands is True and [f[0] for f in flashes] == ["Hands ON"]
    reg.get("hands.toggle").run()
    assert host.ui.hands is False and flashes[-1][0] == "hands off"


def test_a_ui_state_gets_its_two_attrs_with_the_rows():
    """compose_spec runs before the first frame; the panel must be able to
    read both switches as soon as it has the rows."""
    ui = types.SimpleNamespace()
    host = types.SimpleNamespace(ui=ui)
    rig = S.HandsRig(host)
    rows = rig.panel_rows([Toggle("Record (R)", "record")])
    assert [r.attr for r in rows] == ["hands", "hand_knobs", "record"]
    assert ui.hands is False and ui.hand_knobs is False
    ui.hands = True                              # already set: left alone
    rig.panel_rows([])
    assert ui.hands is True


def test_switching_hands_off_stops_the_tracker_and_clears_the_hands(tmp_path):
    tr = StreamTracker(_stream(lambda t: [hand_points(0.3, 0.5)]))
    mode = Probe()
    stopped_at = []
    host = _host(tmp_path, 40, mode=mode, tracker=tr,
                 on_read=lambda i, h: (i == 12 and setattr(h.ui, "hands", False),
                                       i == 13 and stopped_at.append(tr.stopped)))
    host.run()
    assert mode.seen[10][0].L.on
    assert stopped_at == [True]                  # the tracker ends at once
    assert tr.stopped and host.hand_rig.tracker is None
    # the hand does not: it eases out where it was, then there are no hands
    _assert_glides_out(mode.seen, 11)
    assert H.latest() is H.NO_HANDS


# ----- acceptance 6: marks never reach the output or the recorder --------------------------

class _Writer:
    def __init__(self):
        self.frames = []

    def append_data(self, f):
        self.frames.append(f.copy())

    def close(self):
        pass


def _recorded(tmp_path, monkeypatch, hands_on):
    """Run 20 frames with the recorder on. Returns (host, recorded frames,
    the last output frame, the last camera frame)."""
    wr = _Writer()

    def fake_start(self):
        self.writer, self.rec_path = wr, "fake"

    monkeypatch.setattr(Host, "_start_recording", fake_start)
    two = _stream(lambda t: [hand_points(0.3, 0.5, pinch=1.0),
                             hand_points(0.7, 0.5)])
    home = tmp_path / ("on" if hands_on else "off")
    home.mkdir()
    host = _host(home, 20, tracker=StreamTracker(two), hands_on=hands_on,
                 knobs_on=hands_on,
                 on_read=lambda i, h: i == 1 and setattr(h.ui, "record", True))
    _count, out = host.run()
    return host, wr.frames, out


def test_hud_marks_never_reach_the_output_or_the_recorder(tmp_path,
                                                          monkeypatch):
    on, rec_on, out_on = _recorded(tmp_path, monkeypatch, True)
    _off, rec_off, out_off = _recorded(tmp_path, monkeypatch, False)
    # the take and the output are the same pictures with or without hands
    assert len(rec_on) == len(rec_off) == 20
    for a, b in zip(rec_on, rec_off):
        assert np.array_equal(a, b)
    assert np.array_equal(out_on, out_off)

    # ...and the marks do exist: the window image carries them in HUD state
    # (the rig keeps its last hands only while Hands is on, so put them back)
    sm = H.Smoother(aspect=ASPECT)
    for i in range(12):
        sm.observe([hand_points(0.3, 0.5, pinch=1.0), hand_points(0.7, 0.5)],
                   i / 15.0)
    on.hands = sm.sample(11 / 15.0)
    on.hud.toasts._hints, on.hud.toasts._center = [], None
    on.hud.osd._show = None
    plain = cv2.cvtColor(out_on, cv2.COLOR_RGB2BGR)
    before = out_on.copy()
    frame = np.zeros((54, 96, 3), np.uint8)

    on.overlay, on.panel = OverlayState.HUD, False
    shown = on._compose_frame(out_on, frame)
    hands, on.hands = on.hands, H.NO_HANDS
    bare = on._compose_frame(out_on, frame)        # the HUD without hands
    on.hands = hands
    assert on._err_seen == {}
    changed = np.argwhere((shown != bare).any(axis=2))
    assert len(changed) > 50, "no marks were drawn at all"
    # marks sit on the hands: both halves of the frame have some
    assert (changed[:, 1] < RES[0] // 2).any() and (changed[:, 1] > RES[0] // 2).any()
    assert np.array_equal(out_on, before), "composing drew into the output"

    on.overlay = OverlayState.HIDDEN
    clean = on._compose_frame(out_on, frame)
    assert np.array_equal(clean, plain), "HIDDEN is not clean"
    assert np.array_equal(out_on, before)


def test_no_marks_once_hands_is_switched_off(tmp_path):
    """Hands were on and tracked, then switched off mid-run, with the
    window in HUD state the whole time. The frame drawn straight after the
    switch carries no marks: nothing stale is left to draw."""
    tr = StreamTracker(_stream(lambda t: [hand_points(0.3, 0.5),
                                          hand_points(0.7, 0.5)]))
    marks = {}

    def on_read(i, host):
        if i in (10, 14):
            # what the present half would draw over frame i - 1
            canvas = np.zeros((108, 192, 3), np.uint8)
            host.hand_rig.draw_hud(canvas, OverlayState.HUD)
            marks[i] = int(canvas.any(axis=2).sum())
        if i == 12:
            host.ui.hands = False

    host = _host(tmp_path, 16, tracker=tr, on_read=on_read)
    host.run()
    assert marks[10] > 50                       # on: the marks are there
    assert marks[14] == 0                       # off: none


def _marks(tmp_path, at_frame, stream, knobs_on=True):
    """The marks the rig would draw over frame `at_frame`, on black."""
    got = {}

    def on_read(i, host):
        if i == at_frame + 1:
            canvas = np.zeros((720, 1280, 3), np.uint8)
            host.hand_rig.draw_hud(canvas, OverlayState.HUD)
            got["img"], got["host"] = canvas, host

    tmp_path.mkdir()
    host = _host(tmp_path, at_frame + 2, tracker=StreamTracker(stream),
                 knobs_on=knobs_on, on_read=on_read)
    host.run()
    return got["img"], host


def _has(img, bgr):
    """At least a few pixels of this colour (the lines are anti-aliased, so
    near it rather than exactly it)."""
    near = (np.abs(img.astype(np.int32) - np.array(bgr)) <= 16).all(axis=2)
    return int(near.sum()) >= 12


def test_the_marks_say_what_each_hand_is_doing(tmp_path):
    """Open hand: a plain ring. Pinch closing: a dot at the pinch and an
    amber arc while it arms. Held: the ring in the mode's accent."""
    stream, at = pinch_hold_stream(cx=0.7, hold_s=1.5)
    accent = tuple(int(c) for c in Probe.accent)
    assert accent not in (S.INK, S.AMBER)

    early, _ = _marks(tmp_path / "a", 3, stream)                  # still open
    assert _has(early, S.INK) and not _has(early, S.AMBER)
    assert not _has(early, accent)

    arming_at = int((at["closed"] + 0.2) * FPS)
    arming, host = _marks(tmp_path / "b", arming_at, stream)
    assert _has(arming, S.AMBER), "no arc while the pinch arms"
    assert not _has(arming, accent)

    held_at = int((at["closed"] + 1.0) * FPS)
    held, host = _marks(tmp_path / "c", held_at, stream)
    assert _has(held, accent), "a held knob does not show"
    assert not _has(held, S.AMBER)
    # more ink while pinched than open: the dot at the pinch point
    assert (held.any(axis=2).sum() > early.any(axis=2).sum())

    # with Pinch knobs off there is nothing to arm or hold
    plain, _ = _marks(tmp_path / "d", held_at, stream, knobs_on=False)
    assert _has(plain, S.INK)
    assert not _has(plain, S.AMBER) and not _has(plain, accent)


# ----- pinch knobs through the shell ------------------------------------------------------

def _knob_run(tmp_path, knobs_on, auto=False, overlay=OverlayState.HUD):
    """The right hand pinches, holds, sinks 0.1 frame heights, opens."""
    stream, at = pinch_hold_stream(cx=0.7, cy0=0.5, cy1=0.6)
    frames = int(at["end"] * FPS) + 10
    seen = {}

    def on_read(i, host):
        if i == 2:
            seen["fade"], seen["curl"] = host.ui.fade, host.ui.curl
            if auto:
                host.auto.set(True)
        if i == int(at["lifted"] * FPS):
            seen["osd"] = host.hud.osd._show
            seen["auto"] = host.auto.on

    host = _host(tmp_path, frames, tracker=StreamTracker(stream),
                 knobs_on=knobs_on, on_read=on_read)
    host.overlay = overlay
    host.run()
    return host, seen


def test_a_held_pinch_moves_the_modes_slider(tmp_path):
    """Right hand, Particles: Trails. Sinking 0.1 frame heights is a quarter
    of the travel, so the slider drops a quarter of its range, and stays."""
    host, seen = _knob_run(tmp_path, knobs_on=True)
    knob = host.hand_rig.knobs.knob("R")
    assert knob.attr == "fade" and knob.label == "Trails"
    want = seen["fade"] - 0.25 * (knob.hi - knob.lo)
    assert want > knob.lo
    assert host.ui.fade == pytest.approx(want, abs=0.02)
    assert host.ui.curl == seen["curl"]            # the left hand's knob: untouched
    # the operator saw it: the OSD named the knob while it was held
    assert seen["osd"] is not None and seen["osd"][0] == "Trails"
    assert host.hand_rig.knobs.held("R") is None   # let go at the end


def test_pinch_knobs_default_off_and_then_a_pinch_does_nothing(tmp_path):
    host, seen = _knob_run(tmp_path, knobs_on=False)
    assert host.ui.hand_knobs is False
    assert host.ui.fade == seen["fade"]
    assert seen["osd"] is None


def test_a_grab_releases_the_autopilot(tmp_path):
    host, seen = _knob_run(tmp_path, knobs_on=True, auto=True)
    assert seen["auto"] is False
    assert host.auto.last_reason == "you took over"


def _slow_run(tmp_path, every, knobs_on=True, frames=150):
    stream = [(i * every, [hand_points(0.7, 0.5)])
              for i in range(1, int(frames / FPS / every) + 2)]
    host = _host(tmp_path, frames, tracker=StreamTracker(stream),
                 knobs_on=knobs_on)
    said = _hints(host)
    host.run()
    return host, [s for s in said if s[0] == S.SLOW_HINT]


def test_a_slow_tracker_is_said_once_when_pinch_knobs_are_on(tmp_path):
    """One result every 0.2 s for five seconds: fewer than two fall inside
    a pinch's hold. One amber hint says so, once."""
    host, slow = _slow_run(tmp_path, 0.2)
    assert len(slow) == 1
    assert slow[0][1][0] == S.AMBER
    assert host.ui.hands is True and host.ui.hand_knobs is True   # still on
    assert host.hand_rig.smoother.result_interval > S.SLOW_RESULT_S


def test_a_tracker_at_its_normal_pace_gets_no_slow_hint(tmp_path):
    _host_, slow = _slow_run(tmp_path, 1 / 15.0)
    assert slow == []


def test_without_pinch_knobs_a_slow_tracker_is_not_mentioned(tmp_path):
    _host_, slow = _slow_run(tmp_path, 0.2, knobs_on=False)
    assert slow == []


def test_a_slow_start_alone_is_not_a_slow_tracker(tmp_path):
    """The first results come slowly (the model is warming up), then the
    tracker settles at 15 Hz. No hint."""
    stream = [(0.4, [hand_points(0.7, 0.5)]), (0.8, [hand_points(0.7, 0.5)])]
    stream += [(0.8 + i / 15.0, [hand_points(0.7, 0.5)]) for i in range(1, 70)]
    host = _host(tmp_path, 150, tracker=StreamTracker(stream), knobs_on=True)
    said = _hints(host)
    host.run()
    assert [s for s in said if s[0] == S.SLOW_HINT] == []


def test_switching_hands_off_lets_go_of_a_held_slider_at_once(tmp_path):
    """Hands goes off while the right hand is holding Trails and rising.
    The slider is let go on that frame and keeps its value, though the hand
    is still easing out."""
    stream, at = pinch_hold_stream(cx=0.7, cy0=0.6, cy1=0.3, lift_s=2.0)
    off = int((at["lifted_from"] + 0.6) * FPS)
    seen = {}

    def on_read(i, host):
        if i == off - 1:
            seen["held"] = host.hand_rig.knobs.held("R")
        if i == off:
            host.ui.hands = False
        if i == off + 2:
            seen["after"] = (host.hand_rig.knobs.held("R"), host.ui.fade,
                             host.hands.R.on)
        if i == off + 12:
            seen["later"] = host.ui.fade

    host = _host(tmp_path, off + 14, tracker=StreamTracker(stream),
                 knobs_on=True, on_read=on_read)
    host.run()
    assert seen["held"] is not None and seen["held"].attr == "fade"
    held, fade, still_fading = seen["after"]
    assert held is None and still_fading
    assert seen["later"] == fade


def test_in_hidden_a_grab_still_works_but_shows_nothing(tmp_path):
    host, seen = _knob_run(tmp_path, knobs_on=True,
                           overlay=OverlayState.HIDDEN)
    assert host.ui.fade < seen["fade"] - 0.05
    assert seen["osd"] is None
