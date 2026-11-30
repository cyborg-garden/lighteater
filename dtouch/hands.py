"""Hands: where the performer's hands are, and how tightly each one pinches.

This module is the maths and the published shape. It has no camera, no
thread and no model in it: `Smoother.observe()` takes hand landmarks the way
a detector returns them, and `Smoother.sample(now)` answers "where are the
hands at this frame time". The tracker thread lives in `dtouch.hands_track`,
the shell wiring in `dtouch.hands_shell`.

What a mode reads
-----------------
`hands.of(host)` is a `Hands`: two slots, `L` and `R`, by screen side of the
mirrored picture. Each is a `Hand`:

    on        the hand is present (tracked, or gliding out after a loss)
    tracked   the detector saw it in its latest result
    x, y      palm centre in uv: x right, y DOWN, 0..1 (the frame's rows)
    span      size of the landmark box, in frame heights; eases to 0 when lost
    pinch     0 (open) .. 1 (thumb and index tips touching)
    gap       thumb-to-index tip distance, in palm lengths (what pinch is from)
    facing    1 palm (or back of the hand) flat to the camera .. 0 edge-on:
              the cosine of the palm's tilt, whichever way it tilts
    fist      0 middle, ring and little fingers straight .. 1 folded
    speed     palm speed, frame heights per second (vx, vy are its parts)
    tips      (5, 2) fingertip uv: thumb, index, middle, ring, pinky
    points    (21, 2) all landmarks in uv, MediaPipe's order

An absent hand has span 0 and sits at (-1, -1), off the frame.

Shaders get the same thing as `uniform vec4 uHand[2]` (x, y, span, pinch)
and `uniform vec2 uTip[10]`; see `dtouch/shaders/hands/` and `set_uniforms`.

How the numbers are made
------------------------
Landmarks arrive at the tracker's rate (15-20 Hz) with a little jitter. Each
slot smooths its 21 points with a One-Euro filter (Casiez, Roussel and Vogel,
CHI 2012: a low-pass whose cutoff rises with speed, so a resting hand is calm
and a moving one is smoothed less), then `sample` moves the hand along its
measured velocity to the frame time, so a 60 fps picture does not see 15 Hz
steps. Only motion that two tracker results in a row agree on is carried
forward, so one jump (a hard stop, a misread frame) is not continued past
the hand.

How late the published hand is depends on how the hand moves. Measured on
synthetic motion (tests/test_hands.py), 15 Hz results 35 ms old, drawn at
60 fps, errors in frame heights:

- moving steadily at 1 frame height a second: within 0.02 of the truth;
- swinging once a second across 0.6 of the frame width: 0.065 on average,
  where showing the last detection is 0.16 off, and up to 0.25 about a
  fifth of a second after each turn, where the last detection is up to
  0.33 off;
- shaken at 2 Hz: 0.11, against 0.10 for the last detection; at 3 Hz:
  0.09 against 0.07. No better than the last detection, and a little
  worse: a velocity carried forward cannot help once the hand has turned
  round inside the tracker's delay.

The timings follow the tracker. `Smoother` measures how far apart results
come and how old they are when shown; behind a slow tracker a hand is
carried further along its velocity (up to `EXTRAP_SLOW_MAX_S`) and is given
longer before it counts as lost (`STALE_RESULTS` intervals, up to
`STALE_MAX_S`).

Left and right are the screen sides of the mirrored frame, and ids are
sticky: a hand keeps its slot while it is tracked, wherever it goes.

Pinch is the thumb-index tip distance over the PALM size, not over the
landmark box, because the box changes with every finger that curls.

Facing compares the five palm landmarks with a palm seen flat
(`PALM_SHAPE`). A flat shape seen at a tilt is squeezed along one direction
by the cosine of the tilt and keeps its size along the other, whichever way
it is turned, so the squeeze of the best-fitting map is the tilt. A ratio
of the palm's length to its width cannot see a hand tilted on both axes at
once: both shrink together.

A fist also brings the thumb onto the index finger, so pinch alone reads it
as closed. `fist` is how folded the other three fingers are: how far each
tip reaches past its knuckle along the line from the wrist through that
knuckle, in wrist-to-knuckle lengths. A straight finger reaches the same
at any tilt; a folded one comes back over the palm and reaches less than
nothing.

`PALM_SHAPE` and the fist thresholds are set on the hand model in
tests/hand_fixture.py, not on a recorded hand.
"""
from __future__ import annotations

import math
import os

import numpy as np

GLSL_PATH = os.path.join(os.path.dirname(__file__), "shaders", "hands",
                         "hands.glsl")

# ----- landmark layout (MediaPipe hand landmarks) ------------------------------

N_POINTS = 21
WRIST, THUMB_TIP, INDEX_MCP, INDEX_TIP = 0, 4, 5, 8
MIDDLE_MCP, PINKY_MCP = 9, 17
TIPS = (4, 8, 12, 16, 20)            # thumb, index, middle, ring, pinky
PALM = (0, 5, 9, 13, 17)             # wrist and the four finger knuckles
FREE_FINGERS = ((9, 10, 11, 12), (13, 14, 15, 16), (17, 18, 19, 20))
BONES = ((0, 1), (1, 2), (2, 3), (3, 4),
         (0, 5), (5, 6), (6, 7), (7, 8),
         (5, 9), (9, 10), (10, 11), (11, 12),
         (9, 13), (13, 14), (14, 15), (15, 16),
         (13, 17), (17, 18), (18, 19), (19, 20), (0, 17))
SIDES = ("L", "R")

# ----- tuning (exported to shaders/hands/hands.json by dtouch.hands_looks) ----

LOST_S = 0.5          # a lost hand's span eases to zero over this long
APPEAR_S = 0.1        # a new hand's span eases in over this long
STALE_S = 0.25        # no tracker result for this long counts as lost...
STALE_RESULTS = 3.0   # ...or for this many of the tracker's own result
                      # intervals, when that is longer...
STALE_MAX_S = 1.0     # ...and never for longer than this
EXTRAP_MAX_S = 0.1    # a hand is moved this far along its velocity at most...
EXTRAP_SLOW_MAX_S = 0.2   # ...or, behind a slower tracker, as far as its
                          # results are apart and old, up to this

MIN_CUTOFF_HZ = 1.0   # One-Euro: smoothing of a resting hand
BETA = 8.0            # One-Euro: how fast the cutoff opens with speed
D_CUTOFF_HZ = 1.0     # One-Euro: smoothing of the speed estimate itself
VEL_CUTOFF_HZ = 4.0   # smoothing of the published speed
LEAD_MIN = 0.05       # below this speed (frame heights/s) nothing is carried
LEAD_FULL = 0.15      # ...and from this speed up, all of it is

PINCH_CLOSED = 0.2    # gap (in palm lengths) at and under which pinch is 1
PINCH_OPEN = 0.7      # gap at and over which pinch is 0
PALM_WIDTH_GAIN = 1.45   # knuckle width times this is one palm length

# The PALM landmarks of a hand seen flat, in palm lengths (wrist to middle
# knuckle is 1): wrist, then the index, middle, ring and little knuckles.
PALM_SHAPE = ((0.0, 0.0), (-0.26, 0.95), (0.0, 1.0), (0.21, 0.95),
              (0.40, 0.84))

FIST_OPEN = 0.55      # free fingers reaching this far past their knuckles
                      # (in wrist-to-knuckle lengths) or further: fist 0
FIST_CLOSED = 0.15    # ...and this far or less: fist 1

MATCH_MIN = 0.3       # a detection this near a slot (frame heights) is that hand
MATCH_SPANS = 2.0     # ...or within this many of the hand's own spans

_OFF_XY = -1.0
_PACE_ALPHA = 0.25    # how fast the measured tracker pace follows a change


# ----- one pose ----------------------------------------------------------------

class Features:
    """What one set of landmarks says. Lengths are in frame heights."""
    __slots__ = ("centre", "box", "gap", "pinch", "facing", "fist")

    def __init__(self, centre, box, gap, pinch, facing, fist=0.0):
        self.centre, self.box, self.gap = centre, box, gap
        self.pinch, self.facing, self.fist = pinch, facing, fist


def to_heights(uv, aspect):
    """uv landmarks -> the same points in frame heights (x times aspect), so
    a distance means the same thing in every direction."""
    p = np.array(uv, np.float64)[:, :2]
    p[:, 0] *= aspect
    return p


def pinch_from_gap(gap):
    """0 (open) .. 1 (closed) from the thumb-index gap in palm lengths."""
    return min(max((PINCH_OPEN - gap) / (PINCH_OPEN - PINCH_CLOSED), 0.0), 1.0)


_PALM_IDX = list(PALM)
_FREE_MCP = [f[0] for f in FREE_FINGERS]
_FREE_TIP = [f[-1] for f in FREE_FINGERS]
_shape = np.array(PALM_SHAPE, np.float64)
# least squares: (palm landmarks about their mean) = (_shape about its mean) @ A
_PALM_FIT = np.linalg.pinv(_shape - _shape.mean(axis=0))
del _shape


def facing_of(palm, centre):
    """1 flat to the camera .. 0 edge-on, from the five PALM points and
    their mean: the ratio of the two singular values of the map that carries
    `PALM_SHAPE` onto them (see the module docstring)."""
    (a, b), (c, d) = _PALM_FIT @ (palm - centre)
    total = a * a + b * b + c * c + d * d
    if total <= 1e-18:
        return 0.0
    # singular values s1 >= s2: s1^2 + s2^2 = total, s1 * s2 = |det|
    q = min(abs(a * d - b * c) / total, 0.5)
    if q <= 1e-9:
        return 0.0
    return float((1.0 - math.sqrt(max(1.0 - 4.0 * q * q, 0.0))) / (2.0 * q))


def fist_of(pts):
    """0 (middle, ring and little fingers straight) .. 1 (folded onto the
    palm), from how far each tip reaches past its knuckle along the line
    from the wrist through that knuckle."""
    palm = pts[_FREE_MCP] - pts[WRIST]                   # (3, 2)
    reach = (((pts[_FREE_TIP] - pts[_FREE_MCP]) * palm).sum(axis=-1)
             / np.maximum((palm * palm).sum(axis=-1), 1e-12))
    return min(max((FIST_OPEN - float(reach.mean()))
                   / (FIST_OPEN - FIST_CLOSED), 0.0), 1.0)


def features(pts):
    """Palm centre, box size, pinch, facing and fist of (21, 2) points given
    in frame heights (`to_heights`)."""
    palm_pts = pts[_PALM_IDX]
    centre = palm_pts.mean(axis=0)
    box = float((pts.max(axis=0) - pts.min(axis=0)).max())
    length = float(np.linalg.norm(pts[MIDDLE_MCP] - pts[WRIST]))
    width = PALM_WIDTH_GAIN * float(np.linalg.norm(pts[PINKY_MCP]
                                                   - pts[INDEX_MCP]))
    palm = max(length, width, 1e-6)
    gap = float(np.linalg.norm(pts[THUMB_TIP] - pts[INDEX_TIP])) / palm
    return Features(centre, box, gap, pinch_from_gap(gap),
                    facing_of(palm_pts, centre), fist_of(pts))


# ----- smoothing -----------------------------------------------------------------

def _alpha(cutoff_hz, dt):
    tau = 1.0 / (2.0 * math.pi * cutoff_hz)
    return 1.0 / (1.0 + tau / dt)


class OneEuro:
    """One-Euro filter over an (N, 2) array of points. The cutoff of each
    point rises with that point's own speed. The speed is smoothed as a
    magnitude, not per axis: a point that reverses is still fast, and a
    signed estimate passing through zero would close the cutoff just as the
    point sets off the other way."""

    def __init__(self, min_cutoff=MIN_CUTOFF_HZ, beta=BETA,
                 d_cutoff=D_CUTOFF_HZ):
        self.min_cutoff, self.beta, self.d_cutoff = min_cutoff, beta, d_cutoff
        self.reset()

    def reset(self):
        self._x = self._speed = self._t = None

    def scale_x(self, k):
        """The x unit changed by a factor k: carry the points over."""
        if self._x is not None:
            self._x[:, 0] *= k

    def __call__(self, x, t):
        x = np.asarray(x, np.float64)
        if self._x is None:
            self._x, self._t = x.copy(), t
            self._speed = np.zeros((x.shape[0], 1))
            return self._x
        dt = t - self._t
        if dt <= 0.0:
            return self._x                 # a repeated or late sample
        d = x - self._x
        speed = np.sqrt((d * d).sum(axis=-1, keepdims=True)) / dt
        self._speed += _alpha(self.d_cutoff, dt) * (speed - self._speed)
        tau = 1.0 / (2.0 * math.pi * (self.min_cutoff
                                      + self.beta * self._speed))
        self._x += d / (1.0 + tau / dt)
        self._t = t
        return self._x


# ----- the published shape ---------------------------------------------------------

class Hand:
    """One hand at one frame time. See the module docstring for the fields."""
    __slots__ = ("side", "on", "tracked", "x", "y", "span", "pinch", "gap",
                 "facing", "fist", "speed", "vx", "vy", "presence", "age",
                 "tips", "points")

    def __init__(self, side):
        self.side = side
        self.on = self.tracked = False
        self.x = self.y = _OFF_XY
        self.span = self.pinch = self.facing = self.fist = 0.0
        self.gap = PINCH_OPEN
        self.speed = self.vx = self.vy = 0.0
        self.presence = self.age = 0.0
        self.tips = np.full((len(TIPS), 2), _OFF_XY, np.float32)
        self.points = np.full((N_POINTS, 2), _OFF_XY, np.float32)

    def as_dict(self):
        return {"on": self.on, "tracked": self.tracked, "x": self.x,
                "y": self.y, "span": self.span, "pinch": self.pinch,
                "gap": self.gap, "facing": self.facing, "fist": self.fist,
                "speed": self.speed,
                "vx": self.vx, "vy": self.vy,
                "tips": self.tips.tolist()}


class Hands:
    """Both hands at one frame time: `.L`, `.R`, or index 0 / 1 / "L" / "R".

    `enabled` says the Hands switch is on and a tracker is running. With it
    off both hands are absent, after easing out for LOST_S if they were
    there when it went off."""
    __slots__ = ("L", "R", "t", "enabled", "aspect")

    def __init__(self, left=None, right=None, t=0.0, enabled=False,
                 aspect=16.0 / 9.0):
        self.L = left if left is not None else Hand("L")
        self.R = right if right is not None else Hand("R")
        self.t, self.enabled, self.aspect = t, enabled, aspect

    def __iter__(self):
        return iter((self.L, self.R))

    def __getitem__(self, key):
        if key in (0, "L"):
            return self.L
        if key in (1, "R"):
            return self.R
        raise KeyError(key)

    @property
    def count(self):
        return int(self.L.on) + int(self.R.on)

    def as_dict(self):
        return {"L": self.L.as_dict(), "R": self.R.as_dict()}

    def uniforms(self):
        """(uHand, uTip) as float32 arrays shaped (2, 4) and (10, 2): the
        layout `dtouch/shaders/hands/hands.glsl` declares."""
        u_hand = np.zeros((2, 4), np.float32)
        u_tip = np.empty((2 * len(TIPS), 2), np.float32)
        for i, h in enumerate((self.L, self.R)):
            u_hand[i] = (h.x, h.y, h.span, h.pinch)
            u_tip[i * len(TIPS):(i + 1) * len(TIPS)] = h.tips
        return u_hand, u_tip


NO_HANDS = Hands()


def of(host):
    """The hands a mode should read this frame: `host.hands`, or no hands
    when the host has none (a test stub, a host without the rig)."""
    return getattr(host, "hands", None) or NO_HANDS


def glsl():
    """The text of the shared include, `dtouch/shaders/hands/hands.glsl`:
    the two uniform declarations and the helper functions."""
    with open(GLSL_PATH, "r", encoding="utf-8") as fh:
        return fh.read()


def fragment_source(body, version_line="#version 330 core\n"):
    """A fragment shader that can read hands: the version line, the include,
    then `body`, each part under its own `#line 1` so a compile error keeps
    a file-true line number. `body` carries no #version line."""
    return version_line + "#line 1\n" + glsl() + "#line 1\n" + body


def set_uniforms(prog, hands):
    """Write `uHand` and `uTip` into a moderngl program that includes
    hands.glsl. The GLSL compiler keeps only what the shader reads: a
    uniform it never uses is gone (skipped here), and an array read only
    below its last element may be kept shorter than declared (the leading
    elements it kept are written)."""
    for name, arr in zip(("uHand", "uTip"), hands.uniforms()):
        try:
            uniform = prog[name]
        except KeyError:
            continue
        uniform.write(arr[:uniform.array_length].tobytes())


# The last published hands, for consumers built with no host to ask (a matte
# is constructed by name). The shell publishes once per frame.
_latest = NO_HANDS


def publish(hands):
    global _latest
    _latest = hands if hands is not None else NO_HANDS


def latest():
    return _latest


# ----- slots -----------------------------------------------------------------------

class _Slot:
    def __init__(self, side):
        self.side = side
        self.filt = OneEuro()
        self.clear()

    def clear(self):
        self.filt.reset()
        self.pts = None            # (21, 2) smoothed, frame heights
        self.vel = np.zeros(2)     # palm velocity, frame heights per second
        self.lead = np.zeros(2)    # the motion two results in a row agree on
        self._step = np.zeros(2)   # the last result's own step, per second
        self.shown = 0.0           # seconds of lead in the last sample while seen
        self._seen_at = None       # where the detector last put the palm
        self.t_obs = 0.0           # time of the last observation
        self.t_lost = 0.0
        self.t_first = 0.0
        self.seen = False          # in the tracker's latest result
        self.feat = None
        self._p0, self._pt, self._rising = 0.0, 0.0, False

    def presence(self, t):
        """0..1, a pure function of time: rises over APPEAR_S while seen,
        falls over LOST_S once lost."""
        if self.pts is None:
            return 0.0
        age = max(t - self._pt, 0.0)
        if self._rising:
            return min(1.0, self._p0 + age / APPEAR_S)
        return max(0.0, self._p0 - age / LOST_S)

    def active(self, t):
        """Holding a hand: seen, or still gliding out."""
        return self.pts is not None and (self.seen or self.presence(t) > 0.0)

    def _turn(self, rising, t):
        self._p0, self._pt, self._rising = self.presence(t), t, rising

    def centre_at(self, t, limit=EXTRAP_MAX_S):
        """Palm centre predicted at time t (frame heights), carried along
        its velocity for `limit` seconds at most."""
        lead = min(max(t - self.t_obs, 0.0), limit)
        return self.feat.centre + self.lead * lead

    def see(self, pts, centre, t, fresh):
        """One observation of this slot's hand: its points and their palm
        centre as detected. `fresh` restarts the smoothing at the new
        position (a different hand took the slot)."""
        if self.pts is None:
            fresh = True
        if fresh:
            self.filt.reset()
            self.vel[:] = 0.0
            self.lead[:] = 0.0
            self._step[:] = 0.0
            self.shown = 0.0
            self._seen_at = None
            self.t_first = t
            prev = None
        else:
            prev = self.feat.centre
        dt = t - self.t_obs
        self.pts = self.filt(pts, t)
        self.feat = features(self.pts)
        if prev is not None and dt > 0.0:
            raw = (self.feat.centre - prev) / dt
            self.vel += _alpha(VEL_CUTOFF_HZ, dt) * (raw - self.vel)
        if self._seen_at is not None and dt > 0.0:
            # What to carry forward to the frame time, from the detector's
            # own palm positions (the smoother's tail after a jump is not
            # motion). Per axis, nothing unless the last two steps agree in
            # direction. When they do: the latest step plus half its change
            # from the one before (a step is the speed half a result ago;
            # this is the speed at the result), held between zero and twice
            # the smaller of the two, so one large step is not carried on.
            # Then a deadband, so a resting hand's jitter is not turned
            # into movement.
            step = (centre - self._seen_at) / dt
            agree = step * self._step > 0.0
            a, b = np.abs(step), np.abs(self._step)
            fast = np.clip(a + 0.5 * (a - b), 0.0, 2.0 * np.minimum(a, b))
            lead = np.where(agree, np.sign(step) * fast, 0.0)
            speed = float(np.hypot(lead[0], lead[1]))
            k = min(max((speed - LEAD_MIN) / (LEAD_FULL - LEAD_MIN), 0.0), 1.0)
            self.lead = lead * (k * k * (3.0 - 2.0 * k))
            self._step = step
        self._seen_at = centre
        self.t_obs = t
        if not self.seen:
            self._turn(True, t)
            self.seen = True

    def lose(self, t):
        if self.seen:
            self._turn(False, t)
            self.seen, self.t_lost = False, t

    def scale_x(self, k):
        """A frame height is now 1/k of the old one along x (the camera's
        aspect changed): the hand keeps its place in the picture."""
        if self.pts is None:
            return
        self.filt.scale_x(k)               # self.pts is the filter's state
        self.feat = features(self.pts)
        for v in (self.vel, self.lead, self._step):
            v[0] *= k
        if self._seen_at is not None:
            self._seen_at = self._seen_at * (k, 1.0)


class Smoother:
    """Detector results in, hands at a frame time out.

    `observe(detections, t)` is called once per tracker result with the
    time the frame was TAKEN; `sample(now)` once per rendered frame.

    The smoother measures the tracker's pace as it goes: how far apart the
    results are (`result_interval`) and how old one is when it is first
    shown. Behind a slow tracker it waits longer before calling a hand lost
    (`stale_s`) and carries a hand further along its velocity
    (`extrap_s`), each up to a ceiling; behind a fast one both stay at
    their defaults."""

    def __init__(self, aspect=16.0 / 9.0):
        self.aspect = float(aspect)
        self._slots = (_Slot("L"), _Slot("R"))
        self._clear_pace()

    def reset(self):
        for s in self._slots:
            s.clear()
        self._clear_pace()

    # -- the tracker's pace --
    def _clear_pace(self):
        self._t_result = None      # time of the latest result
        self._interval = None      # seconds between results, smoothed
        self._age = 0.0            # a result's age when first shown
        self._unshown = False      # the latest result has not been sampled

    @property
    def result_interval(self):
        """Seconds between tracker results, smoothed; None until two have
        come. A gap longer than STALE_MAX_S (a pause) is not counted."""
        return self._interval

    @property
    def stale_s(self):
        """How long without a result before a tracked hand counts as lost."""
        if self._interval is None:
            return STALE_S
        return min(max(STALE_S, STALE_RESULTS * self._interval), STALE_MAX_S)

    @property
    def extrap_s(self):
        """The longest a hand is carried along its velocity: long enough to
        reach the next result at the measured pace, within the limits."""
        if self._interval is None:
            return EXTRAP_MAX_S
        return min(max(EXTRAP_MAX_S, self._interval + self._age),
                   EXTRAP_SLOW_MAX_S)

    def _note_result(self, t):
        if self._t_result is not None:
            dt = t - self._t_result
            if 0.0 < dt <= STALE_MAX_S:
                self._interval = dt if self._interval is None else (
                    self._interval + _PACE_ALPHA * (dt - self._interval))
        self._t_result = t
        self._unshown = True

    def _note_shown(self, now):
        if not self._unshown:
            return
        self._unshown = False
        age = now - self._t_result
        if 0.0 <= age <= STALE_MAX_S:
            # up at once, down slowly: the limit must cover an old result
            self._age = max(age, self._age + _PACE_ALPHA * (age - self._age))

    # -- in --
    def observe(self, detections, t, aspect=None):
        """`detections`: a list of (21, 2+) landmark arrays in uv (x right,
        y down, 0..1) of the mirrored frame. Anything that is not a hand is
        dropped; more than two hands keeps the two largest."""
        if aspect and float(aspect) != self.aspect:
            # stored points are in frame heights: x is uv times the aspect
            k = float(aspect) / self.aspect
            for s in self._slots:
                s.scale_x(k)
            self.aspect = float(aspect)
        dets = []
        for d in detections:
            try:
                p = to_heights(d, self.aspect)
            except (TypeError, ValueError, IndexError):
                continue
            if p.shape != (N_POINTS, 2) or not np.isfinite(p).all():
                continue
            dets.append((p, features(p)))
        dets.sort(key=lambda pf: -pf[1].box)
        dets = dets[:2]
        self._note_result(t)
        self._expire(t)
        taken = self._match(dets, t)
        for j, (p, f) in enumerate(dets):
            slot, fresh = taken[j]
            self._slots[slot].see(p, f.centre, t, fresh)
        used = {slot for slot, _fresh in taken.values()}
        for i, s in enumerate(self._slots):
            if i not in used:
                s.lose(t)

    def release(self, now):
        """The tracker is gone (switched off, or it died): every hand is
        lost as of `now`. `sample` then eases them out like any lost hand."""
        for s in self._slots:
            s.lose(now)

    def _match(self, dets, t):
        """{detection index: (slot index, fresh)}. Nearest hand first keeps
        ids sticky; a detection no slot claims is a new hand and goes by
        screen side."""
        taken, pairs = {}, []
        limit = self.extrap_s
        for i, s in enumerate(self._slots):
            if not s.active(t):
                continue
            c = s.centre_at(t, limit)
            gate = max(MATCH_MIN, MATCH_SPANS * s.feat.box)
            for j, (_p, f) in enumerate(dets):
                d = float(np.linalg.norm(f.centre - c))
                if d <= gate:
                    pairs.append((d, j, i))
        used = set()
        for _d, j, i in sorted(pairs):
            if j in taken or i in used:
                continue
            taken[j] = (i, False)
            used.add(i)
        new = sorted((j for j in range(len(dets)) if j not in taken),
                     key=lambda j: dets[j][1].centre[0])
        if len(new) == 2:
            taken[new[0]], taken[new[1]] = (0, True), (1, True)
        elif len(new) == 1:
            j = new[0]
            side = 0 if dets[j][1].centre[0] < 0.5 * self.aspect else 1
            taken[j] = ((1 - side) if side in used else side, True)
        return taken

    def _expire(self, t):
        stale = self.stale_s
        for s in self._slots:
            if s.seen and t - s.t_obs > stale:
                s.lose(s.t_obs + stale)
            if s.pts is not None and not s.active(t):
                s.clear()

    # -- out --
    def sample(self, now):
        """The hands at frame time `now`."""
        self._note_shown(now)
        self._expire(now)
        limit = self.extrap_s
        return Hands(self._hand(self._slots[0], now, limit),
                     self._hand(self._slots[1], now, limit),
                     t=now, enabled=True, aspect=self.aspect)

    def _hand(self, s, now, limit):
        h = Hand(s.side)
        if not s.active(now):
            return h
        p = s.presence(now)
        if s.seen:
            s.shown = min(max(now - s.t_obs, 0.0), limit)
        # a lost hand stays where it was last shown: the empty result that
        # lost it is stamped earlier than frames already drawn
        shift = s.lead * s.shown
        f = s.feat
        pts = (s.pts + shift).astype(np.float32)
        pts[:, 0] /= self.aspect
        h.on, h.tracked, h.presence = True, s.seen, p
        h.points = pts
        h.tips = pts[list(TIPS)]
        h.x = float((f.centre[0] + shift[0]) / self.aspect)
        h.y = float(f.centre[1] + shift[1])
        h.span = f.box * p
        h.gap, h.pinch, h.facing, h.fist = f.gap, f.pinch, f.facing, f.fist
        h.vx, h.vy = float(s.vel[0]), float(s.vel[1])
        h.speed = float(math.hypot(h.vx, h.vy))
        h.age = max(now - s.t_first, 0.0)
        return h
