"""Synthetic hand landmarks for the hands tests. No camera, no model.

A small 3D hand (21 points, MediaPipe's landmark order) is posed, rotated and
projected onto the frame, so the things that confuse a real tracker are in
the fixture for a physical reason: a hand turned edge-on really does bring
the thumb and index tips together on screen.

`hand_points` is one pose; `dance_stream` is a seeded clip of two open hands
moving the way a dancer's do; `pinch_hold_stream` is the deliberate gesture;
`fist_stream` is a hand that closes into a fist and is raised.

The hand is a model, drawn by hand from rough anatomy. It is not a recording
of anyone's hand.
"""
import math

import numpy as np

ASPECT = 16.0 / 9.0

# Hand space, centimetres: palm in the XY plane, fingers along +Y, the palm
# facing +Z (toward the camera), thumb on the -X side.
_OPEN = np.array([
    (0.0, 0.0, 0.0),                                             # 0 wrist
    (-2.5, 2.0, 0.0), (-4.5, 4.0, 0.0), (-5.5, 6.0, 0.0), (-6.5, 8.0, 0.0),
    (-2.5, 9.0, 0.0), (-2.7, 12.5, 0.0), (-2.8, 14.8, 0.0), (-2.9, 16.8, 0.0),
    (0.0, 9.5, 0.0), (0.0, 13.5, 0.0), (0.0, 16.0, 0.0), (0.0, 18.0, 0.0),
    (2.0, 9.0, 0.0), (2.2, 12.5, 0.0), (2.3, 14.8, 0.0), (2.4, 16.6, 0.0),
    (3.8, 8.0, 0.0), (4.2, 10.5, 0.0), (4.4, 12.2, 0.0), (4.6, 13.8, 0.0),
], np.float64)

# The same hand with thumb and index tips touching in front of the palm.
_PINCH = _OPEN.copy()
_PINCH[2:5] = [(-4.2, 4.5, 1.0), (-4.6, 7.2, 2.2), (-4.3, 9.6, 3.0)]
_PINCH[6:9] = [(-3.2, 12.0, 2.0), (-3.9, 11.6, 3.4), (-4.2, 10.4, 3.4)]

# The same hand as a fist: every finger folded onto the palm, the thumb laid
# across the index and middle fingers. Each finger leaves its knuckle toward
# the camera (+Z) and its tip comes back down to the palm.
_FIST = _OPEN.copy()
_FIST[2:5] = [(-4.0, 4.5, 1.5), (-3.4, 6.6, 3.6), (-1.6, 7.6, 4.6)]
_FIST[6:9] = [(-2.6, 10.0, 3.2), (-2.7, 8.2, 4.4), (-2.7, 6.6, 2.6)]
_FIST[10:13] = [(0.0, 10.6, 3.6), (0.0, 8.6, 4.8), (0.0, 6.8, 2.8)]
_FIST[14:17] = [(2.1, 10.0, 3.3), (2.2, 8.2, 4.4), (2.2, 6.6, 2.6)]
_FIST[18:21] = [(4.0, 8.8, 2.6), (4.1, 7.4, 3.5), (4.0, 6.2, 2.0)]

_PALM = (0, 5, 9, 13, 17)
_LENGTH_CM = 18.0            # wrist to middle fingertip


def _rot(yaw, pitch, roll):
    cy, sy = math.cos(yaw), math.sin(yaw)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cr, sr = math.cos(roll), math.sin(roll)
    ry = np.array([(cy, 0, sy), (0, 1, 0), (-sy, 0, cy)])
    rx = np.array([(1, 0, 0), (0, cp, -sp), (0, sp, cp)])
    rz = np.array([(cr, -sr, 0), (sr, cr, 0), (0, 0, 1)])
    return rz @ rx @ ry


def hand_points(cx, cy, size=0.25, pinch=0.0, yaw=0.0, pitch=0.0, roll=0.0,
                mirror=False, aspect=ASPECT, jitter=0.0, rng=None, fist=0.0,
                wide=1.0):
    """One hand as (21, 2) float32 landmarks in uv (x right, y down, 0..1).

    (cx, cy) is where the palm centre lands in uv. `size` is the wrist to
    middle-fingertip length in frame heights. `pinch` runs 0 (open) to 1
    (thumb and index tips touching). `yaw` turns the hand about its long
    axis (pi/2 is edge-on), `pitch` tips the fingers toward the camera,
    `roll` spins it in the picture plane. `jitter` is landmark noise in
    frame heights, drawn from `rng`. `fist` runs 0 (open) to 1 (every finger
    folded onto the palm). `wide` stretches the hand across its width: 1.15
    is a broad palm, 0.85 a narrow one."""
    p = min(max(float(pinch), 0.0), 1.0)
    f = min(max(float(fist), 0.0), 1.0)
    pts = _OPEN + (_PINCH - _OPEN) * p + (_FIST - _OPEN) * f
    if wide != 1.0:
        pts = pts * np.array([wide, 1.0, 1.0])
    if mirror:
        pts = pts * np.array([-1.0, 1.0, 1.0])
    pts = pts - pts[list(_PALM)].mean(axis=0)
    pts = pts @ _rot(yaw, pitch, roll).T
    fh = pts[:, :2] * (size / _LENGTH_CM)
    fh[:, 1] *= -1.0                       # hand +Y is up; image y is down
    if jitter:
        fh = fh + rng.normal(0.0, jitter, fh.shape)
    uv = np.empty((21, 2), np.float32)
    uv[:, 0] = cx + fh[:, 0] / aspect
    uv[:, 1] = cy + fh[:, 1]
    return uv


def dance_stream(seconds=20.0, hz=15.0, seed=11, aspect=ASPECT, speed=1.0):
    """A dancer's two open hands: [(t, [points, ...]), ...] at `hz`.

    `speed` plays the same movement slower or faster (0.5 is half speed);
    the tracker rate and how often it misses or glitches stay per result.
    Pass `seconds=20 / speed` to see the same poses.

    The hands sweep wide loops, turn through edge-on, point at the camera,
    swing in the picture plane, come nearer and further, tremble, and drop
    out for single frames and for a few longer gaps. Fingers stay open (a
    loose curl at most). Now and then the detector misplaces the thumb tip
    onto the index tip for a frame or two, as a real one does on a blurred
    hand."""
    rng = np.random.default_rng(seed)
    out = []
    n = int(seconds * hz)
    gaps = {int(n * f): int(hz * 0.3) for f in (0.22, 0.47, 0.81)}
    gap_left = [0, 0]
    glitch = [0, 0]
    for i in range(n):
        t = i / hz
        hands = []
        for k in (0, 1):
            if i in gaps and k == (i % 2):
                gap_left[k] = gaps[i]
            if gap_left[k] > 0:
                gap_left[k] -= 1
                continue
            if rng.random() < 0.05:
                continue                    # a one-frame miss
            s = -1.0 if k == 0 else 1.0
            ph = 1.7 * k
            m = t * speed                                # time in the movement
            cx = 0.5 + s * 0.22 + 0.20 * math.sin(1.9 * m + ph)
            cy = 0.5 + 0.28 * math.sin(2.7 * m + 0.6 + ph)
            yaw = 1.45 * math.sin(1.3 * m + ph)          # through edge-on
            pitch = 1.35 * math.sin(0.9 * m + 2.0 * ph)  # points at camera
            roll = 0.9 * math.sin(1.1 * m + ph)
            size = 0.24 + 0.07 * math.sin(0.7 * m + ph)
            curl = 0.12 + 0.10 * math.sin(2.3 * m + ph)  # loose, never closed
            pts = hand_points(cx, cy, size=size, pinch=curl, yaw=yaw,
                              pitch=pitch, roll=roll, mirror=(k == 0),
                              aspect=aspect, jitter=0.004, rng=rng)
            if glitch[k] == 0 and rng.random() < 0.04:
                glitch[k] = int(rng.integers(1, 3))      # 1 or 2 frames
            if glitch[k] > 0:
                glitch[k] -= 1
                pts[4] = pts[8] + rng.normal(0.0, 0.003, 2)
            hands.append(pts)
        out.append((t, hands))
    return out


def pinch_hold_stream(cx=0.7, cy0=0.6, cy1=0.3, hz=15.0, aspect=ASPECT,
                      seed=5, close_s=0.4, hold_s=0.8, lift_s=1.0,
                      open_s=0.4, tail_s=0.5):
    """The deliberate gesture, one hand: close the pinch, hold still, lift
    from cy0 to cy1 with the pinch held, open, rest. Returns the stream and
    the times each phase ends: (stream, dict(closed, lifted_from, lifted,
    opened, end))."""
    rng = np.random.default_rng(seed)
    t_closed = close_s
    t_lift0 = close_s + hold_s
    t_lift1 = t_lift0 + lift_s
    t_open = t_lift1 + open_s
    t_end = t_open + tail_s
    out = []
    for i in range(int(t_end * hz) + 1):
        t = i / hz
        pinch = min(1.0, t / close_s)
        if t > t_lift1:
            pinch = max(0.0, 1.0 - (t - t_lift1) / open_s)
        k = min(max((t - t_lift0) / lift_s, 0.0), 1.0)
        cy = cy0 + (cy1 - cy0) * k
        out.append((t, [hand_points(cx, cy, size=0.26, pinch=pinch,
                                    aspect=aspect, jitter=0.002, rng=rng)]))
    return out, dict(closed=t_closed, lifted_from=t_lift0, lifted=t_lift1,
                     opened=t_open, end=t_end)


def fist_stream(cx=0.7, cy0=0.6, cy1=0.4, hz=15.0, aspect=ASPECT, seed=7,
                open_s=0.5, close_s=0.4, hold_s=0.8, lift_s=1.0, tail_s=0.5,
                **pose):
    """One hand, open and facing the camera, closes into a fist, holds it
    still, raises it from cy0 to cy1, and keeps it there. `pose` goes to
    `hand_points` (yaw, pitch, roll, size). Returns the stream and the times
    each phase ends: (stream, dict(closed, lifted_from, lifted, end))."""
    rng = np.random.default_rng(seed)
    t_closed = open_s + close_s
    t_lift0 = t_closed + hold_s
    t_lift1 = t_lift0 + lift_s
    t_end = t_lift1 + tail_s
    out = []
    for i in range(int(t_end * hz) + 1):
        t = i / hz
        fist = min(max((t - open_s) / close_s, 0.0), 1.0)
        k = min(max((t - t_lift0) / lift_s, 0.0), 1.0)
        cy = cy0 + (cy1 - cy0) * k
        out.append((t, [hand_points(cx, cy, fist=fist, aspect=aspect,
                                    jitter=0.002, rng=rng,
                                    **dict(dict(size=0.26), **pose))]))
    return out, dict(closed=t_closed, lifted_from=t_lift0, lifted=t_lift1,
                     end=t_end)
