"""Pinch knobs: a pinch held 0.3 s grabs that hand's slider; the hand's
height moves it; opening lets go and the value stays.

The gestures are synthetic landmark streams (tests/hand_fixture.py) played
through the real smoother at 60 fps with the tracker 35 ms behind, the way
the shell plays them.
"""
import dataclasses
import math
from types import SimpleNamespace

import numpy as np
import pytest

from dtouch import hands as H
from dtouch import hands_knobs as K
from dtouch.modes import REGISTRY
from dtouch.overlay_ui import OverlayUI, build_particles_spec
from dtouch.panelspec import Cycle, Slider, Toggle, walk_spec
from hand_fixture import ASPECT, dance_stream, hand_points, pinch_hold_stream

FPS = 60.0
LATE = 0.035


def _spec(**kw):
    return [Slider("Left", "left", 0.0, 1.0, hand="L"),
            Slider("Right", "right", 0.0, 10.0, hand="R"),
            Slider("Plain", "plain", 0.0, 1.0)]


def _ui(**kw):
    base = dict(left=0.5, right=5.0, plain=0.5)
    base.update(kw)
    return SimpleNamespace(**base)


def play(stream, knobs, ui, until=None, on_frame=None):
    """Run a landmark stream through smoother + knobs. Returns
    (events, trace): events as (t, kind, side, attr, value); trace as
    (t, hands) per rendered frame."""
    sm = H.Smoother(aspect=ASPECT)
    end = stream[-1][0] + 0.8 if until is None else until
    i, events, trace = 0, [], []
    for f in range(int(end * FPS) + 1):
        now = f / FPS
        while i < len(stream) and stream[i][0] <= now - LATE:
            sm.observe(stream[i][1], stream[i][0])
            i += 1
        hands = sm.sample(now)
        if on_frame is not None:
            on_frame(now, hands)
        for kind, side, w, value in knobs.update(hands, ui):
            events.append((now, kind, side, w.attr, value))
        trace.append((now, hands))
    return events, trace


def _bound(spec=None, **kw):
    knobs = K.PinchKnobs(**kw)
    knobs.bind(spec if spec is not None else _spec())
    return knobs


def _kinds(events):
    return [e[1] for e in events]


# ----- grab, move, let go -------------------------------------------------------

def test_a_pinch_held_for_the_hold_time_grabs():
    stream, at = pinch_hold_stream(cx=0.7)
    ui = _ui()
    events, _ = play(stream, _bound(), ui, until=at["lifted_from"])
    assert _kinds(events) == ["grab"]
    t, _kind, side, attr, value = events[0]
    assert (side, attr) == ("R", "right") and value == 5.0
    # no sooner than the hold after the pinch closed, and not long after
    assert at["closed"] * 0.7 + K.GRAB_HOLD_S <= t <= at["closed"] + K.GRAB_HOLD_S + 0.3


def test_a_pinch_shorter_than_the_hold_grabs_nothing():
    stream, _at = pinch_hold_stream(cx=0.7, close_s=0.15, hold_s=0.1,
                                    lift_s=0.01, open_s=0.15)
    ui = _ui()
    events, _ = play(stream, _bound(), ui)
    assert events == []
    assert ui.right == 5.0


def test_lifting_the_hand_raises_the_slider_and_opening_keeps_it():
    stream, at = pinch_hold_stream(cx=0.7, cy0=0.6, cy1=0.4)
    ui = _ui()
    values = []
    events, _ = play(stream, _bound(), ui,
                     on_frame=lambda now, h: values.append((now, ui.right)))
    assert _kinds(events) == ["grab", "release"]
    # 0.2 frame heights of lift is half of TRAVEL: half the range, upward
    want = 5.0 + (0.2 / K.TRAVEL) * 10.0
    assert ui.right == pytest.approx(want, abs=0.35)
    assert events[1][4] == ui.right
    # after the release nothing moves it, though the hand is still there
    t_rel = events[1][0]
    after = [v for t, v in values if t > t_rel + 1 / FPS]
    assert len(after) > 10 and len(set(after)) == 1
    # and it never jumped: the lag spreads the move over frames
    steps = np.abs(np.diff([v for _t, v in values]))
    assert steps.max() < 0.5                 # 5% of the range in one frame


def test_lowering_the_hand_lowers_it_and_the_range_clamps():
    stream, _at = pinch_hold_stream(cx=0.7, cy0=0.2, cy1=0.9)
    ui = _ui()
    play(stream, _bound(), ui)
    assert ui.right == 0.0               # 0.7 down is more than the range


def _still_right_hand(t, y, pinch=1.0):
    """Hands as the smoother would publish them: one right hand, facing the
    camera, not moving, at height y."""
    r = H.Hand("R")
    r.on = r.tracked = True
    r.x, r.y, r.span, r.pinch, r.facing, r.presence = 0.7, y, 0.2, pinch, 1.0, 1.0
    return H.Hands(None, r, t=t, enabled=True)


def test_the_value_trails_the_hand_by_the_lag():
    """The held hand steps up by half the travel in one frame. The slider
    covers 63% of the way in LAG_S and is there after a few more."""
    knobs, ui = _bound(), _ui()
    t = 0.0
    while knobs.held("R") is None:
        knobs.update(_still_right_hand(t, 0.6), ui)
        t += 1 / FPS
        assert t < 1.0
    t_step, values = t, []
    while t < t_step + 1.5:
        knobs.update(_still_right_hand(t, 0.6 - K.TRAVEL / 2), ui)
        values.append((t - t_step, ui.right))
        t += 1 / FPS

    # frame k has had k + 1 updates since the step: a first-order lag
    for k, (_age, v) in enumerate(values[:30]):
        want = 5.0 + 5.0 * (1.0 - math.exp(-(k + 1) / FPS / K.LAG_S))
        assert v == pytest.approx(want, abs=0.02), k
    assert values[0][1] < 5.6                  # one frame in: barely begun
    k63 = int(round(K.LAG_S * FPS)) - 1        # LAG_S after the step
    assert values[k63][1] == pytest.approx(5.0 + 5.0 * 0.632, abs=0.05)
    assert values[-1][1] == 10.0


def test_each_hand_moves_only_its_own_slider():
    hz = 15.0
    stream = []
    for i in range(int(2.5 * hz)):
        t = i / hz
        up = min(max((t - 1.0) / 1.0, 0.0), 1.0) * 0.1
        stream.append((t, [hand_points(0.25, 0.6 - up, pinch=1.0),
                           hand_points(0.75, 0.6, pinch=0.0)]))
    ui = _ui()
    events, _ = play(stream, _bound(), ui, until=2.4)
    assert [(e[1], e[2]) for e in events] == [("grab", "L")]
    assert ui.left > 0.6 and ui.right == 5.0 and ui.plain == 0.5


def test_a_hand_with_no_slider_grabs_nothing():
    stream, _at = pinch_hold_stream(cx=0.25)            # the LEFT hand
    spec = [Slider("Right", "right", 0.0, 10.0, hand="R")]
    ui = _ui()
    events, _ = play(stream, _bound(spec), ui)
    assert events == [] and ui.right == 5.0


def test_a_slider_the_panel_hides_is_not_grabbed():
    stream, _at = pinch_hold_stream(cx=0.7)
    spec = [Slider("Right", "right", 0.0, 10.0, hand="R",
                   show_when=lambda s: bool(getattr(s, "gate", False)))]
    ui = _ui(gate=False)
    events, _ = play(stream, _bound(spec), ui)
    assert events == [] and ui.right == 5.0
    ui = _ui(gate=True)
    events, _ = play(stream, _bound(spec), ui)
    assert _kinds(events) == ["grab", "release"]


def test_losing_the_hand_lets_go_and_keeps_the_value():
    stream, at = pinch_hold_stream(cx=0.7, cy0=0.6, cy1=0.4)
    cut = [(t, dets if t < at["lifted"] - 0.3 else []) for t, dets in stream]
    ui = _ui()
    events, _ = play(cut, _bound(), ui)
    assert _kinds(events) == ["grab", "release"]
    assert 5.0 < ui.right < 10.0
    assert events[1][4] == ui.right


def test_another_writer_wins_the_slider():
    """A look applied mid-hold writes the slider. The hand lets go and the
    look's value stands."""
    stream, at = pinch_hold_stream(cx=0.7, cy0=0.6, cy1=0.4)
    ui = _ui()
    done = []

    def on_frame(now, hands):
        if not done and now > at["lifted_from"] + 0.4:
            ui.right = 1.25
            done.append(now)

    events, _ = play(stream, _bound(), ui, on_frame=on_frame)
    # one grab only: the pinch is still closed after the look lands, and a
    # closed pinch does not snatch the slider back
    assert _kinds(events) == ["grab", "release"]
    assert ui.right == 1.25


def test_after_losing_a_slider_the_hand_must_open_to_grab_again():
    hz = 15.0
    stream = []
    for i in range(int(4.0 * hz)):
        t = i / hz
        pinch = 0.0 if 2.2 < t < 2.6 else 1.0          # opens once, briefly
        stream.append((t, [hand_points(0.7, 0.5, size=0.26, pinch=pinch)]))
    ui = _ui()
    wrote = []

    def on_frame(now, hands):
        if not wrote and now > 1.0:
            ui.right = 2.0
            wrote.append(now)

    events, _ = play(stream, _bound(), ui, until=3.9, on_frame=on_frame)
    kinds = [(round(t, 1), k) for t, k, *_ in events]
    assert _kinds(events) == ["grab", "release", "grab"], kinds
    assert events[1][0] < 1.2                # let go when the look landed
    assert events[2][0] > 2.6 + K.GRAB_HOLD_S * 0.7   # only after reopening


def test_a_stepped_slider_lands_on_its_steps():
    stream, _at = pinch_hold_stream(cx=0.7, cy0=0.6, cy1=0.45)
    spec = [Slider("Scale", "right", 0.0, 10.0, hand="R", step=1.0)]
    ui = _ui()
    seen = set()
    play(stream, _bound(spec), ui, on_frame=lambda now, h: seen.add(ui.right))
    assert all(float(v).is_integer() for v in seen)
    assert len(seen) >= 3 and ui.right > 5.0


def test_every_write_goes_through_the_one_seam():
    stream, _at = pinch_hold_stream(cx=0.7, cy0=0.6, cy1=0.4)
    ui = _ui()
    calls = []

    def write(state, widget, value):
        calls.append((widget.attr, value))
        setattr(state, widget.attr, value)

    play(stream, _bound(write=write), ui)
    assert calls and {a for a, _v in calls} == {"right"}
    assert calls[-1][1] == ui.right


def test_release_all_lets_go_of_everything():
    stream, at = pinch_hold_stream(cx=0.7)
    ui = _ui()
    knobs = _bound()
    play(stream, knobs, ui, until=at["lifted_from"])
    assert knobs.held("R") is not None
    events = knobs.release_all(ui)
    assert [(k, s) for k, s, _w, _v in events] == [("release", "R")]
    assert knobs.held("R") is None


def test_a_new_panel_lets_go():
    stream, at = pinch_hold_stream(cx=0.7)
    ui = _ui()
    knobs = _bound()
    play(stream, knobs, ui, until=at["lifted_from"])
    assert knobs.held("R") is not None
    knobs.bind([Slider("Other", "plain", 0.0, 1.0, hand="R")])
    assert knobs.held("R") is None


def test_arming_reports_its_progress():
    stream, at = pinch_hold_stream(cx=0.7)
    ui = _ui()
    knobs = _bound()
    seen = []
    play(stream, knobs, ui, until=at["lifted_from"],
         on_frame=lambda now, h: seen.append(knobs.arming("R")))
    assert seen[0] == 0.0
    assert any(0.2 < p < 0.8 for p in seen)
    assert max(seen) <= 1.0


# ----- the dancer -------------------------------------------------------------------

DANCES = [1, 2, 3, 5, 8, 10, 20, 21]
# Clips where a loose stillness guard alone lets a grab through (measured
# over seeds 1-24). Without the facing guard every clip grabs.
NEED_STILLNESS = [10, 20, 21]


@pytest.mark.parametrize("seed", DANCES)
def test_a_dance_with_open_hands_grabs_nothing(seed):
    """Brief acceptance 4, on a synthetic clip (there is no recorded one and
    the tests may not open a camera): twenty seconds of two open hands that
    sweep, turn edge-on, point at the camera, drop out, and suffer one- and
    two-frame thumb glitches."""
    stream = dance_stream(seed=seed)
    ui = _ui()
    closed = total = 0

    def count(now, hands):
        nonlocal closed, total
        for h in hands:
            if h.on:
                total += 1
                closed += h.pinch >= K.PINCH_ON

    events, _ = play(stream, _bound(), ui, on_frame=count)
    # the clip is not an easy one: the raw pinch reads closed a lot of it
    assert closed / total > 0.10
    assert events == []
    assert (ui.left, ui.right) == (0.5, 5.0)


@pytest.mark.parametrize("seed", DANCES)
def test_the_dance_grabs_without_the_facing_guard(seed):
    """The same clip with facing ignored: a grab happens, in every clip.
    The guard, not the fixture, keeps a hand that points at the camera off
    the knobs."""
    events, _ = play(dance_stream(seed=seed), _bound(facing_min=0.0), _ui())
    assert _kinds(events).count("grab") >= 1


@pytest.mark.parametrize("seed", NEED_STILLNESS)
def test_the_dance_grabs_without_the_stillness_guard(seed):
    """These clips have a moment where a moving hand reads as a closed,
    facing pinch for the whole hold. Only stillness rules it out."""
    events, _ = play(dance_stream(seed=seed),
                     _bound(arm_speed_max=math.inf), _ui())
    assert _kinds(events).count("grab") >= 1


# ----- the spec ----------------------------------------------------------------------

def test_only_a_slider_can_be_a_hand_knob():
    """Flash rule: a pinch moves a continuous slider, never a cycle or a
    toggle (those swap the whole picture)."""
    assert "hand" in {f.name for f in dataclasses.fields(Slider)}
    for cls in (Cycle, Toggle):
        assert "hand" not in {f.name for f in dataclasses.fields(cls)}
    assert Slider("x", "x", 0.0, 1.0).hand is None


def test_one_slider_per_hand_at_most():
    two = [Slider("A", "a", 0.0, 1.0, hand="L"),
           Slider("B", "b", 0.0, 1.0, hand="L")]
    with pytest.raises(ValueError):
        K.hand_sliders(two)
    with pytest.raises(ValueError):
        K.hand_sliders([Slider("A", "a", 0.0, 1.0, hand="left")])
    got = K.hand_sliders(_spec())
    assert {k: w.attr for k, w in got.items()} == {"L": "left", "R": "right"}


def test_tag_hands_marks_sliders_by_attr():
    spec = [Slider("A", "a", 0.0, 1.0), Slider("B", "b", 0.0, 1.0),
            Cycle("C", "c", ["x", "y"])]
    assert K.tag_hands(spec, L="a", R="b") is spec
    assert spec[0].hand == "L" and spec[1].hand == "R"
    with pytest.raises(ValueError):
        K.tag_hands(spec, L="c")                    # a cycle
    with pytest.raises(ValueError):
        K.tag_hands(spec, L="missing")


@pytest.mark.parametrize("cls", REGISTRY, ids=lambda c: c.id)
def test_every_mode_offers_a_knob_and_at_most_one_per_hand(cls):
    spec = cls().panel_spec()
    got = K.hand_sliders(spec)                       # raises on a duplicate
    assert got, "%s has no hand knob" % cls.id
    assert set(got) <= {"L", "R"}
    for w in got.values():
        assert isinstance(w, Slider)
        assert w.hi > w.lo


def test_the_shared_particles_spec_is_left_untagged():
    """The panel goldens draw build_particles_spec; the hand tags are put on
    by ParticlesMode.panel_spec, not on the shared builder."""
    spec = build_particles_spec([], ["ice"], ["auto"])
    assert all(getattr(w, "hand", None) is None for _s, w in walk_spec(spec))


def test_a_real_panel_takes_the_writes():
    """Through the real OverlayUI, whose setattr snaps stepped sliders."""
    from dtouch.modes.dithergirl import DitherGirlMode
    mode = DitherGirlMode()
    ui = OverlayUI(320, 180, ["menu"], ["mono"], ["off"])
    ui.set_spec(mode.panel_spec())
    mode.configure_ui(ui)
    knobs = K.PinchKnobs()
    knobs.bind(ui.spec)
    w = knobs.knob("R")
    before = float(getattr(ui, w.attr))
    stream, _at = pinch_hold_stream(cx=0.7, cy0=0.7, cy1=0.4)
    events, _ = play(stream, knobs, ui)
    assert _kinds(events) == ["grab", "release"]
    after = float(getattr(ui, w.attr))
    assert after > before and w.lo <= after <= w.hi
