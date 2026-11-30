"""dtouch.hands: landmark maths, smoothing, left/right slots, the glide.

Everything here runs on synthetic landmarks (tests/hand_fixture.py). No
camera, no model, no thread: `Smoother.observe` takes what a detector would
return and `Smoother.sample` is asked for the hands at a frame time.
"""
from types import SimpleNamespace

import numpy as np
import pytest

from dtouch import hands as H
from hand_fixture import ASPECT, hand_points

HZ = 15.0          # tracker rate in these tests
FPS = 60.0         # render rate
LATE = 0.035       # how far behind the frame a tracker result arrives


def _smoother():
    return H.Smoother(aspect=ASPECT)


def _feed(sm, stream):
    for t, dets in stream:
        sm.observe(dets, t)


def _settled(cx, cy, n=12, **kw):
    """A smoother that has watched one still hand for n observations."""
    sm = _smoother()
    for i in range(n):
        sm.observe([hand_points(cx, cy, **kw)], i / HZ)
    return sm, (n - 1) / HZ


# ----- one pose ------------------------------------------------------------

def test_an_open_hand_reads_open_and_a_pinched_one_closed():
    f_open = H.features(H.to_heights(hand_points(0.5, 0.5, pinch=0.0), ASPECT))
    f_shut = H.features(H.to_heights(hand_points(0.5, 0.5, pinch=1.0), ASPECT))
    assert f_open.pinch == 0.0
    assert f_shut.pinch == 1.0
    assert f_open.gap > 3.0 * f_shut.gap


def test_the_palm_centre_and_span_land_where_the_hand_is():
    sm, t = _settled(0.3, 0.6, size=0.25)
    h = sm.sample(t).L
    assert h.on and h.tracked
    assert abs(h.x - 0.3) < 0.01 and abs(h.y - 0.6) < 0.01
    # the landmark box of an open hand 0.25 frame heights long
    assert 0.20 < h.span < 0.27


def test_a_pinch_reads_the_same_near_and_far():
    near = H.features(H.to_heights(hand_points(0.5, 0.5, size=0.36, pinch=0.6),
                                   ASPECT))
    far = H.features(H.to_heights(hand_points(0.5, 0.5, size=0.12, pinch=0.6),
                                  ASPECT))
    assert abs(near.gap - far.gap) < 1e-3
    assert abs(near.pinch - far.pinch) < 1e-3


def test_a_hand_turned_edge_on_is_not_facing_the_camera():
    flat = H.features(H.to_heights(hand_points(0.5, 0.5), ASPECT))
    edge = H.features(H.to_heights(hand_points(0.5, 0.5, yaw=1.4), ASPECT))
    assert flat.facing > 0.9
    assert edge.facing < 0.5


def _features(**pose):
    return H.features(H.to_heights(hand_points(0.5, 0.5, **pose), ASPECT))


def test_facing_is_the_cosine_of_the_tilt_whichever_way_the_hand_tilts():
    """Tilted on one axis or on two, facing is how far the palm is turned
    from the camera. Roll (a spin in the picture plane) and size do not
    change it."""
    for yaw, pitch in ((0.0, 0.0), (0.7, 0.0), (0.0, 0.9), (0.8, 0.8),
                       (-1.5, -1.05), (1.35, 1.0), (-1.2, 0.6)):
        want = abs(np.cos(yaw) * np.cos(pitch))
        for roll, size in ((0.0, 0.25), (0.9, 0.25), (-2.0, 0.12)):
            got = _features(yaw=yaw, pitch=pitch, roll=roll, size=size).facing
            assert got == pytest.approx(want, abs=0.01), (yaw, pitch, roll)


def test_a_hand_tilted_on_two_axes_is_not_facing_the_camera():
    """Turned nearly edge-on AND tipped toward the camera, the palm's length
    and width shrink together on screen. It still reads as turned away."""
    for pose in (dict(yaw=1.5, pitch=-1.05), dict(yaw=-1.5, pitch=1.05),
                 dict(yaw=-1.5, pitch=-1.05, mirror=True)):
        f = _features(**pose)
        assert f.pinch == 1.0                   # the tips do overlap on screen
        assert f.facing < 0.1


def test_no_open_pose_reads_as_a_closed_pinch_facing_the_camera():
    """Every way of holding an open hand (loose curl at most), swept over
    yaw, pitch and roll: none reads closed, facing and not a fist at once,
    which is what arming a pinch knob takes."""
    from dtouch import hands_knobs as K
    seen = closed = 0
    for yaw in np.arange(-1.5, 1.51, 0.075):
        for pitch in np.arange(-1.5, 1.51, 0.075):
            for roll in (0.0, 0.5, -0.9):
                for curl in (0.0, 0.12, 0.22):
                    f = _features(pinch=curl, yaw=yaw, pitch=pitch, roll=roll)
                    seen += 1
                    closed += f.pinch >= K.PINCH_ON
                    assert not (f.pinch >= K.PINCH_ON
                                and f.facing >= K.FACING_MIN
                                and f.fist <= K.FIST_MAX), (yaw, pitch, roll,
                                                            curl)
    # the sweep is not an easy one: plenty of these poses read closed
    assert closed > 0.05 * seen


@pytest.mark.parametrize("wide", [0.85, 1.0, 1.15])
def test_a_broad_or_narrow_palm_still_reads_as_facing(wide):
    flat = _features(wide=wide)
    assert flat.facing > 0.84
    assert _features(wide=wide, pinch=1.0).facing == pytest.approx(
        flat.facing, abs=1e-6)                  # a pinch does not move the palm
    assert _features(wide=wide, yaw=1.5, pitch=-1.05).facing < 0.2


def test_a_fist_reads_as_a_fist_and_an_open_or_pinching_hand_does_not():
    assert _features().fist == 0.0
    assert _features(pinch=1.0).fist < 0.1
    assert _features(fist=1.0).fist > 0.9
    # the reason it is measured: a fist's thumb lies on its index finger
    assert _features(fist=1.0).pinch == 1.0
    # near or far, spun in the picture, mirrored: the same
    for pose in (dict(size=0.12), dict(size=0.4), dict(roll=1.2),
                 dict(mirror=True)):
        assert _features(fist=1.0, **pose).fist > 0.9, pose
        assert _features(**pose).fist == 0.0, pose


def test_a_tilted_fist_is_still_a_fist_while_it_faces_the_camera():
    """Seen from above or below, a fist's fingers look like short straight
    lines. They still point back at the wrist."""
    from dtouch import hands_knobs as K
    checked = 0
    for yaw in np.arange(-1.2, 1.21, 0.1):
        for pitch in np.arange(-1.2, 1.21, 0.1):
            for roll in (0.0, 0.7):
                f = _features(fist=1.0, yaw=yaw, pitch=pitch, roll=roll)
                if f.facing >= K.FACING_MIN:
                    checked += 1
                    assert f.fist > 0.8, (yaw, pitch, f.fist)
    assert checked > 200


def test_straight_fingers_are_no_fist_however_the_hand_tilts():
    checked = 0
    for yaw in np.arange(-1.4, 1.41, 0.1):
        for pitch in np.arange(-1.4, 1.41, 0.1):
            f = _features(yaw=yaw, pitch=pitch)
            if f.facing >= 0.3:
                checked += 1
                assert f.fist == 0.0, (yaw, pitch)
    assert checked > 300


def test_the_published_hand_carries_fist():
    sm = _smoother()
    for i in range(12):
        sm.observe([hand_points(0.3, 0.5, fist=1.0)], i / HZ)
    h = sm.sample(11 / HZ).L
    assert h.fist > 0.9 and h.as_dict()["fist"] == h.fist
    assert H.Hand("L").fist == 0.0


def test_landmarks_that_are_not_a_hand_are_ignored():
    sm = _smoother()
    bad = [np.full((21, 2), np.nan, np.float32),
           np.zeros((5, 2), np.float32),
           "not an array"]
    sm.observe(bad, 0.0)
    hands = sm.sample(0.0)
    assert hands.count == 0


def test_more_than_two_hands_keeps_the_two_largest():
    sm = _smoother()
    sm.observe([hand_points(0.5, 0.2, size=0.10),          # a far, small hand
                hand_points(0.2, 0.6, size=0.30),
                hand_points(0.8, 0.6, size=0.28)], 0.0)
    hands = sm.sample(0.05)
    assert hands.count == 2
    assert abs(hands.L.x - 0.2) < 0.02 and abs(hands.R.x - 0.8) < 0.02
    with pytest.raises(KeyError):
        hands["middle"]


# ----- which hand is which ---------------------------------------------------

def test_left_and_right_go_by_screen_side():
    sm = _smoother()
    # handed over right-first: the order a detector returns them in is not
    # the order they are published in
    sm.observe([hand_points(0.75, 0.5), hand_points(0.2, 0.5)], 0.0)
    hands = sm.sample(0.0)
    assert hands.L.x < 0.5 < hands.R.x
    assert hands["L"] is hands.L and hands[1] is hands.R


def test_two_hands_on_one_half_are_still_left_and_right():
    sm = _smoother()
    sm.observe([hand_points(0.9, 0.5), hand_points(0.62, 0.5)], 0.0)
    hands = sm.sample(0.0)
    assert hands.count == 2
    assert abs(hands.L.x - 0.62) < 0.02 and abs(hands.R.x - 0.9) < 0.02


def test_one_hand_alone_takes_the_side_of_the_screen_it_is_on():
    sm = _smoother()
    sm.observe([hand_points(0.8, 0.4)], 0.0)
    hands = sm.sample(0.0)
    assert hands.R.on and not hands.L.on


def test_ids_stay_with_the_hand_when_hands_cross():
    """The left hand sweeps to the right of the right hand. It is still L."""
    sm = _smoother()
    n = 45
    for i in range(n):
        k = i / (n - 1)
        a = hand_points(0.25 + 0.5 * k, 0.35)      # starts left, ends right
        b = hand_points(0.75 - 0.5 * k, 0.65)      # starts right, ends left
        sm.observe([b, a], i / HZ)
    hands = sm.sample((n - 1) / HZ)
    assert abs(hands.L.x - 0.75) < 0.03 and abs(hands.L.y - 0.35) < 0.03
    assert abs(hands.R.x - 0.25) < 0.03 and abs(hands.R.y - 0.65) < 0.03


def test_a_hand_keeps_its_id_while_the_other_comes_and_goes():
    sm = _smoother()
    for i in range(10):
        sm.observe([hand_points(0.3, 0.5)], i / HZ)
    # a second hand appears further LEFT: the first one is still L
    for i in range(10, 20):
        sm.observe([hand_points(0.3, 0.5), hand_points(0.1, 0.5)], i / HZ)
    hands = sm.sample(19 / HZ)
    assert abs(hands.L.x - 0.3) < 0.02
    assert abs(hands.R.x - 0.1) < 0.02


# ----- smoothing and frame-time extrapolation ---------------------------------

def test_smoothing_calms_a_resting_hand():
    rng = np.random.default_rng(3)
    sm = _smoother()
    raw, out = [], []
    for i in range(90):
        t = i / HZ
        pts = hand_points(0.5, 0.5, jitter=0.004, rng=rng)
        sm.observe([pts], t)
        raw.append(H.features(H.to_heights(pts, ASPECT)).centre[1])
        out.append(sm.sample(t).R.y if sm.sample(t).R.on else sm.sample(t).L.y)
    assert np.std(out[20:]) < 0.6 * np.std(raw[20:])


def test_a_moving_hand_is_extrapolated_to_the_frame_time():
    """Tracking at 15 Hz with the detector two frames late, drawing at 60:
    the published hand moves on every frame, and sits nearer the truth than
    the last observation does."""
    v = 0.45                                   # uv per second, rightward
    sm = _smoother()

    def truth(t):
        return 0.1 + v * t

    xs, err, err_held = [], [], []
    last_obs_x = None
    late = 2                                   # frames the detector takes
    for f in range(int(1.6 * FPS)):
        now = f / FPS
        if f >= late and (f - late) % int(FPS / HZ) == 0:
            taken = (f - late) / FPS           # stamped when the frame was taken
            sm.observe([hand_points(truth(taken), 0.5)], taken)
            last_obs_x = truth(taken)
        h = sm.sample(now).L
        if now > 0.6:                          # filter has caught the motion
            xs.append(h.x)
            err.append(abs(h.x - truth(now)))
            err_held.append(abs(last_obs_x - truth(now)))
    assert all(b > a for a, b in zip(xs, xs[1:])), "stair-stepped, not glided"
    assert np.mean(err) < 0.5 * np.mean(err_held)
    assert max(err) < 0.015


def _swing_error(freq, amp_w, hz=HZ, late=LATE, seconds=6.0, jitter=0.0):
    """A hand swinging side to side: x = 0.5 +- amp_w frame widths at
    `freq` Hz. Returns the error of the published palm x against where the
    hand truly is at each frame, in frame heights, as (mean, max), and the
    same for simply showing the last detection: (mean, max)."""
    rng = np.random.default_rng(4)

    def truth(t):
        return 0.5 + amp_w * np.sin(2.0 * np.pi * freq * t)

    stream = [(i / hz, [hand_points(truth(i / hz), 0.5, jitter=jitter,
                                    rng=rng)])
              for i in range(int(seconds * hz))]
    err, held = [], []
    for now, hands in _replay(stream, late=late, until=seconds - 0.2):
        if now < 1.5:
            continue                           # the filter has settled
        hand = hands.R if hands.R.on else hands.L
        last = max(t for t, _d in stream if t <= now - late)
        err.append(abs(hand.x - truth(now)) * ASPECT)
        held.append(abs(truth(last) - truth(now)) * ASPECT)
    return (float(np.mean(err)), float(np.max(err)),
            float(np.mean(held)), float(np.max(held)))


@pytest.mark.parametrize("hz,late,budget", [(15.0, 0.035, 0.08),
                                            (20.0, 0.030, 0.04)])
def test_a_swinging_hand_is_nearer_the_truth_than_its_last_detection(
        hz, late, budget):
    """A hand swinging once a second across 0.6 of the frame width (it
    peaks at 3.4 frame heights a second and reverses twice a second). The
    published hand is on average less than half as far from the truth as
    the last detection is, and never further than the detection's worst."""
    for jitter in (0.0, 0.004):
        mean, worst, held_mean, held_worst = _swing_error(1.0, 0.3, hz, late,
                                                          jitter=jitter)
        assert mean < budget, (jitter, mean)
        assert mean < 0.5 * held_mean, (jitter, mean, held_mean)
        assert worst < 0.85 * held_worst, (jitter, worst, held_worst)
    # the figures the module docstring gives, at 15 Hz / 35 ms
    if hz == 15.0:
        mean, worst, held_mean, held_worst = _swing_error(1.0, 0.3, hz, late)
        assert mean == pytest.approx(0.065, abs=0.003)
        assert worst == pytest.approx(0.25, abs=0.008)
        assert held_mean == pytest.approx(0.16, abs=0.005)
        assert held_worst == pytest.approx(0.33, abs=0.005)


def test_a_slow_swing_is_followed_closely():
    mean, worst, held_mean, _ = _swing_error(0.25, 0.3)
    assert mean < 0.015 and worst < 0.03 and mean < 0.35 * held_mean


def test_a_fast_shake_is_no_better_than_the_last_detection():
    """The limit, measured so the docstring can state it: a hand that
    reverses four or more times a second (a 2 Hz shake) is published about
    as far from the truth as its last detection. Carrying a velocity
    forward does not help once the hand has turned round within the
    tracker's delay. It does not make things much worse either."""
    figures = {}
    for freq, amp in ((2.0, 0.1), (3.0, 0.05)):
        mean, worst, held_mean, held_worst = _swing_error(freq, amp)
        assert 0.8 * held_mean < mean < 1.3 * held_mean, (freq, mean)
        assert worst < 1.5 * held_worst, (freq, worst, held_worst)
        figures[freq] = (mean, held_mean)
    # as the module docstring gives them
    assert figures[2.0] == pytest.approx((0.11, 0.10), abs=0.006)
    assert figures[3.0] == pytest.approx((0.09, 0.07), abs=0.006)


def test_one_jump_is_not_carried_past_the_hand():
    """A hand that jumps (a hard stop, a misread frame) lands where it was
    seen. Its one-step velocity is not extrapolated into an overshoot."""
    sm = _smoother()
    ys = []
    for i in range(40):
        t = i / HZ
        sm.observe([hand_points(0.3, 0.6 if i < 20 else 0.4)], t)
        for k in range(4):
            ys.append(sm.sample(t + LATE + k / FPS).L.y)
    assert min(ys) > 0.4 - 0.01
    assert ys[-1] == pytest.approx(0.4, abs=1e-3)


def test_a_hand_that_stops_is_not_carried_on():
    v = 0.6                                    # uv per second, downward
    sm = _smoother()
    worst = 0.0
    for i in range(40):
        t = i / HZ
        y = 0.2 + v * min(t, 1.0)              # moves for a second, then stops
        sm.observe([hand_points(0.3, y)], t)
        if t > 1.0:
            for k in range(4):
                worst = max(worst, sm.sample(t + LATE + k / FPS).L.y - 0.8)
    assert worst < 0.01


def test_extrapolation_is_capped_when_the_tracker_falls_behind():
    """Results stop coming while the hand is moving. It is carried on for
    the limit and no further. At 15 Hz with results 35 ms old the limit is
    what it takes to reach the next result, a little over the default."""
    sm = _smoother()
    stream = [(i / HZ, [hand_points(0.1 + 0.03 * i, 0.5)]) for i in range(12)]
    _replay(stream, sm=sm)
    t = 11 / HZ
    assert H.EXTRAP_MAX_S <= sm.extrap_s < 0.125
    x_at = sm.sample(t + sm.extrap_s).L.x
    x_late = sm.sample(t + sm.extrap_s + 0.1).L.x
    assert x_at > sm.sample(t + 0.05).L.x + 0.01          # it was moving
    assert x_late == pytest.approx(x_at, abs=1e-6)


# ----- a slower tracker ----------------------------------------------------------

def _steady(v=1.0, seconds=4.0, hz=HZ, x0=0.1):
    """One hand sweeping right at v frame heights a second."""
    return [(i / hz, [hand_points(x0 + (v / ASPECT) * i / hz, 0.5)])
            for i in range(int(seconds * hz))]


@pytest.mark.parametrize("hz,late", [(15.0, 0.035), (15.0, 0.060),
                                     (12.0, 0.050), (10.0, 0.080)])
def test_a_steady_hand_moves_on_every_frame_with_a_slower_tracker(hz, late):
    """Results that come less often, or older, are still carried to every
    frame: the limit on how far a hand is moved along its velocity follows
    the tracker's measured pace. At 60 fps no frame shows the hand
    standing still, and none makes up for one with a double step."""
    v = 1.0
    stream = _steady(v, seconds=3.0, hz=hz)
    xs = [h.L.x * ASPECT for now, h in _replay(stream, late=late)
          if 1.5 < now < stream[-1][0]]
    steps = np.diff(xs)
    assert steps.min() > 0.5 * v / FPS, "a frame stood still: %.4f" % steps.min()
    assert steps.max() < 2.0 * v / FPS, "a frame jumped: %.4f" % steps.max()


def test_a_steady_hand_is_published_close_to_where_it_is():
    """1 frame height a second, 15 Hz results 35 ms old: the figure the
    module docstring gives."""
    stream = _steady(1.0, seconds=3.0)
    err = [abs(h.L.x - (0.1 + now / ASPECT)) * ASPECT
           for now, h in _replay(stream) if 1.5 < now < stream[-1][0]]
    assert max(err) < 0.02


def test_a_fast_tracker_keeps_the_default_limits():
    sm = _smoother()
    _replay(_steady(hz=20.0), sm=sm, late=0.03)
    assert sm.result_interval == pytest.approx(0.05, abs=0.002)
    assert sm.stale_s == H.STALE_S and sm.extrap_s == H.EXTRAP_MAX_S
    assert _smoother().stale_s == H.STALE_S          # before any result, too
    assert _smoother().extrap_s == H.EXTRAP_MAX_S
    assert _smoother().result_interval is None


@pytest.mark.parametrize("every", [0.15, 0.20, 0.26, 0.40])
def test_a_slow_detector_does_not_make_the_hand_flicker(every):
    """One result every `every` seconds, each as old as the detection took.
    A still hand stays tracked on every frame and its span holds."""
    stream = [(i * every, [hand_points(0.7, 0.5)])
              for i in range(int(6.0 / every))]
    sm = _smoother()
    after = [h.R for now, h in _replay(stream, sm=sm, late=every)
             if 2.5 < now < stream[-1][0]]
    full = H.features(H.to_heights(hand_points(0.7, 0.5), ASPECT)).box
    assert len(after) > 100
    assert all(h.tracked for h in after)
    assert min(h.span for h in after) == pytest.approx(full, rel=0.01)
    assert sm.result_interval == pytest.approx(every, rel=0.05)


def test_a_slow_tracker_that_stops_is_still_noticed():
    """The longer patience has a ceiling. With a result every 0.5 s, a hand
    whose results stop is lost within STALE_MAX_S and then fades."""
    stream = [(i * 0.5, [hand_points(0.7, 0.5)]) for i in range(8)]
    sm = _smoother()
    _replay(stream, sm=sm, late=0.5)
    assert sm.stale_s == H.STALE_MAX_S
    last = stream[-1][0]
    assert sm.sample(last + H.STALE_MAX_S - 0.02).R.tracked
    assert not sm.sample(last + H.STALE_MAX_S + 0.02).R.tracked
    assert not sm.sample(last + H.STALE_MAX_S + H.LOST_S + 0.02).R.on


def test_the_carry_limit_has_a_ceiling_however_slow_the_tracker():
    sm = _smoother()
    _replay(_steady(v=0.5, seconds=6.0, hz=3.0), sm=sm, late=0.3)
    assert sm.extrap_s == H.EXTRAP_SLOW_MAX_S
    t = sm._slots[0].t_obs
    x_at = sm.sample(t + H.EXTRAP_SLOW_MAX_S).L.x
    assert sm.sample(t + H.EXTRAP_SLOW_MAX_S + 0.1).L.x == pytest.approx(
        x_at, abs=1e-6)


def test_one_long_gap_does_not_change_the_pace():
    """A pause in the results (the window was dragged, the tracker
    restarted) is not the tracker's pace."""
    sm = _smoother()
    stream = _steady(hz=20.0, seconds=2.0)
    late_part = [(t + 5.0, d) for t, d in _steady(hz=20.0, seconds=1.0)]
    _replay(stream + late_part, sm=sm, late=0.03)
    assert sm.result_interval == pytest.approx(0.05, abs=0.005)


# ----- dropout ---------------------------------------------------------------

def _glide(sm, t_lost, frames=40):
    out = []
    for f in range(frames + 1):
        now = t_lost + f / FPS
        out.append((now - t_lost, sm.sample(now)))
    return out


def test_dropout_glides_to_zero_over_half_a_second():
    """Brief acceptance 3. The hand vanishes from the detector: its span
    eases to zero over LOST_S, in small steps, and it stays where it was."""
    sm, t = _settled(0.6, 0.5)
    before = sm.sample(t).R
    t_lost = t + 1 / HZ
    sm.observe([], t_lost)
    spans = []
    for age, hands in _glide(sm, t_lost):
        h = hands.R
        spans.append(h.span)
        if age < H.LOST_S - 1e-6:
            assert h.on and not h.tracked
            assert h.span > 0.0
            assert abs(h.x - before.x) < 0.01 and abs(h.y - before.y) < 0.01
    step = before.span / (H.LOST_S * FPS)
    drops = [a - b for a, b in zip(spans, spans[1:])]
    assert all(d >= -1e-9 for d in drops), "span grew while lost"
    assert max(drops) <= step * 1.05, "span dropped in a jump"
    assert spans[int(0.25 * FPS)] == pytest.approx(before.span * 0.5, rel=0.1)
    gone = sm.sample(t_lost + H.LOST_S + 0.05).R
    assert not gone.on and gone.span == 0.0


def _replay(stream, sm=None, fps=FPS, late=LATE, until=None, aspect=None):
    """Play [(t, detections), ...] the way the shell does: each result is
    folded in `late` seconds after its frame was taken, and the hands are
    sampled at every rendered frame. Returns [(now, hands), ...]."""
    sm = sm or _smoother()
    end = stream[-1][0] + late + 1 / fps if until is None else until
    i, out = 0, []
    for f in range(int(round(end * fps)) + 1):
        now = f / fps
        while i < len(stream) and stream[i][0] <= now - late:
            t, dets = stream[i]
            sm.observe(dets, t, aspect=aspect(t) if aspect else None)
            i += 1
        out.append((now, sm.sample(now)))
    return out


@pytest.mark.parametrize("v", [0.5, 1.5, 3.0])
def test_a_moving_hand_that_is_lost_stops_where_it_was_last_shown(v):
    """A hand sweeping right at v frame heights a second, 15 Hz results
    35 ms late, drawn at 60 fps. The tracker's empty result is stamped
    earlier than the frames already drawn; the hand does not step back to
    that time. It stops where it was last shown and fades there."""
    t_gone = 1.0

    def dets(t):
        x = 0.15 + (v / ASPECT) * (t - 0.8)
        return [hand_points(x, 0.5)] if 0.8 <= t < t_gone - 1e-9 else []

    stream = [(i / HZ, dets(i / HZ)) for i in range(int(1.6 * HZ))]
    frames = [(now, h.L) for now, h in _replay(stream) if h.L.on]
    xs = [h.x for _now, h in frames]
    steps = np.diff(xs)
    assert (steps >= -1e-6).all(), "stepped back by %.4f" % -steps.min()
    lost = [h for _now, h in frames if not h.tracked]
    assert len(lost) > 20                               # it did glide
    assert max(h.x for h in lost) - min(h.x for h in lost) < 1e-6
    spans = [h.span for h in lost]
    assert all(a >= b for a, b in zip(spans, spans[1:])) and spans[-1] < 0.02


@pytest.mark.parametrize("old,new", [(16 / 9, 4 / 3), (4 / 3, 16 / 9),
                                     (16 / 9, 9 / 16)])
def test_a_camera_that_changes_shape_does_not_move_a_still_hand(old, new):
    """The frame goes from one aspect to another mid-run (a camera swap)
    while a hand is held still at the same place in the picture. The hand
    stays put and does not read as moving."""
    sm = H.Smoother(aspect=old)
    t_swap = 1.0
    stream = [(i / HZ, [hand_points(0.7, 0.5, size=0.2,
                                    aspect=old if i / HZ < t_swap else new)])
              for i in range(int(2.0 * HZ))]
    trace = _replay(stream, sm=sm,
                    aspect=lambda t: old if t < t_swap else new)
    after = [h.R for now, h in trace if now > t_swap - 0.1]
    assert len(after) > 50 and all(h.on for h in after)
    assert max(abs(h.x - 0.7) for h in after) < 0.002
    assert max(abs(h.y - 0.5) for h in after) < 0.002
    assert max(h.speed for h in after) < 0.02
    assert all(h.tracked for h in after)
    assert trace[-1][1].aspect == pytest.approx(new)
    assert trace[-1][1].R.span == pytest.approx(
        H.features(H.to_heights(hand_points(0.7, 0.5, size=0.2, aspect=new),
                                new)).box, rel=0.02)


def test_a_tracker_that_stops_answering_also_glides():
    sm, t = _settled(0.6, 0.5)
    full = sm.sample(t).R.span
    assert sm.sample(t + H.STALE_S - 0.01).R.span == pytest.approx(full)
    mid = sm.sample(t + H.STALE_S + H.LOST_S / 2).R
    assert mid.on and mid.span == pytest.approx(full / 2, rel=0.05)
    assert not sm.sample(t + H.STALE_S + H.LOST_S + 0.01).R.on


def test_a_hand_that_comes_straight_back_never_blinks():
    sm, t = _settled(0.6, 0.5)
    full = sm.sample(t).R.span
    t1 = t + 1 / HZ
    sm.observe([], t1)                                   # one missed frame
    low = sm.sample(t1 + 1 / HZ - 1e-3).R.span
    assert 0.5 * full < low < full
    t2 = t1 + 1 / HZ
    sm.observe([hand_points(0.6, 0.5)], t2)              # and back
    assert sm.sample(t2).R.span == pytest.approx(low, rel=0.01)
    assert sm.sample(t2 + 1 / FPS).R.span > sm.sample(t2).R.span
    assert sm.sample(t2 + H.APPEAR_S + 0.01).R.span == pytest.approx(full,
                                                                     rel=0.02)


def test_a_new_hand_fades_in_instead_of_popping():
    sm = _smoother()
    sm.observe([hand_points(0.6, 0.5)], 0.0)
    at_once = sm.sample(0.0).R
    assert at_once.on and at_once.span == 0.0 and abs(at_once.x - 0.6) < 0.01
    first = sm.sample(1 / FPS).R
    assert first.on and 0.0 < first.span
    full = sm.sample(H.APPEAR_S + 0.01).R.span
    assert first.span < 0.5 * full


# ----- what consumers read -----------------------------------------------------

def test_uniform_packing_matches_the_glsl_layout():
    sm, t = _settled(0.3, 0.6, pinch=1.0)
    hands = sm.sample(t)
    u_hand, u_tip = hands.uniforms()
    assert u_hand.shape == (2, 4) and u_hand.dtype == np.float32
    assert u_tip.shape == (10, 2) and u_tip.dtype == np.float32
    L = hands.L
    assert u_hand[0] == pytest.approx([L.x, L.y, L.span, L.pinch])
    assert u_hand[0, 3] == 1.0
    # tips: hand * 5 + finger, thumb first; pinched means thumb meets index
    assert np.allclose(u_tip[0:5], L.tips)
    assert np.abs(u_tip[0] - u_tip[1]).max() < 0.02
    # the absent right hand: span 0 gates it, and it sits off the frame
    assert u_hand[1, 2] == 0.0
    assert (u_hand[1, :2] == -1.0).all() and (u_tip[5:] == -1.0).all()


def test_no_hands_is_all_zero_span():
    u_hand, u_tip = H.NO_HANDS.uniforms()
    assert (u_hand[:, 2] == 0.0).all()
    assert H.NO_HANDS.count == 0 and not H.NO_HANDS.enabled


def test_hands_as_a_dict_beside_the_audio_levels():
    sm, t = _settled(0.3, 0.6)
    d = sm.sample(t).as_dict()
    assert set(d) == {"L", "R"}
    assert set(d["L"]) >= {"on", "x", "y", "span", "pinch", "speed"}
    assert d["L"]["on"] is True and d["R"]["on"] is False


def test_of_reads_a_host_and_tolerates_one_without_hands():
    sm, t = _settled(0.3, 0.6)
    hands = sm.sample(t)
    assert H.of(SimpleNamespace(hands=hands)) is hands
    assert H.of(SimpleNamespace()) is H.NO_HANDS
    assert H.of(None) is H.NO_HANDS


def test_the_bus_holds_the_last_published_hands():
    sm, t = _settled(0.3, 0.6)
    hands = sm.sample(t)
    try:
        H.publish(hands)
        assert H.latest() is hands
    finally:
        H.publish(H.NO_HANDS)
    assert H.latest() is H.NO_HANDS


def test_speed_is_in_frame_heights_per_second():
    v = 0.45                                             # uv per second in x
    sm = _smoother()
    for i in range(30):
        sm.observe([hand_points(0.1 + v * i / HZ, 0.5)], i / HZ)
    h = sm.sample(29 / HZ).L if sm.sample(29 / HZ).L.on else sm.sample(29 / HZ).R
    assert h.speed == pytest.approx(v * ASPECT, rel=0.15)
    assert h.vx > 0 and abs(h.vy) < 0.05
