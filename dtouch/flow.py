"""Flow and stillness: the shared input every mode can read.

Three fields at 208x117, whatever the camera or the output size:

- ``flow``    which way each part of the picture moves, in uv per second
              (x right, y down the picture);
- ``energy``  a decaying 0..1 map of where motion was;
- ``charge``  0..1, how long each part of the matte has held still.

This module is the numpy host (``FlowField``) and the unit's one table of
constants. The GLSL host is ``dtouch.flow_gl.FlowGL``; both run the passes
in ``dtouch/shaders/flow/`` (README there) step for step, and
tests/test_flow_gl.py holds them together. A numpy mode (Dither, Circuit
Bender) uses ``FlowField``; a GL mode builds ``FlowGL`` in its own context.

The method is two-scale gradient flow (Lucas and Kanade's least-squares
form over a 5x5 window, written from the textbook equations):

1. luma at 208x117 and the last frame's luma fitted to this frame's
   brightness (below); both blurred, and a half-size copy of each blurred
   much wider;
2. per scale: the change between the two, the Sobel gradient of their
   average, and an evidence weight that is zero wherever the change is
   under the deadband (which rises toward the border, where the blur
   averages less noise away);
3. per scale: the weighted 5x5 least-squares flow, regularised by LAMBDA;
4. the wide scale where it reads more than about one fine texel or where
   the fine scale has no evidence, else the fine scale; a 5-tap blur; a
   temporal mix; exactly zero under the speed floor;
5. energy and charge from the result.

A still scene gives exactly zero flow: sensor noise stays under the
deadband, so no texel has evidence and every sum is zero. tests/test_flow.py
holds that for 300 frames at 3% per-pixel noise on a 640x360 camera frame,
and at 2% noise put straight onto the 208x117 plane.

The brightness fit. Auto-exposure and mains flicker multiply the picture
(a gain); a lift adds to it. Each frame the unit fits one gain and one lift
that take the last frame's luma to this one's (``fit_brightness``): the
ratio of the two planes' spreads and the difference of their means, over
the texels that changed by less than FIT_BAND and are not saturated in
either frame, so a mover or a blown-out window does not bend the fit. The
last frame is then predicted texel by texel: gain and lift, held inside
0..1 the way the sensor clips, and a saturated texel is never predicted
darker than it was (what is behind a blown-out window is brighter than the
sensor can say). The change is this frame minus that prediction. What the
model cannot know: a texel that was only just clipped, when the picture
darkens.

The twin works in float32 throughout. The GPU publishes half-float
textures, and GPUs differ in how they round into one (the development Mac
truncates), so the parity tolerances in tests/test_flow_gl.py cover one
half-float rounding a frame.
"""
from __future__ import annotations

import math

import cv2
import numpy as np

# ---- the table (dtouch/shaders/flow/flow.json is this, by flow_looks) ----

FLOW_W, FLOW_H = 208, 117          # the fine grid, and the size of all three fields
COARSE_W, COARSE_H = 104, 58       # the wide scale: fine rows 0..115, halved

TAU = 1.5                 # s: a still part charges from 0 to 1 in this long
DEADBAND = 0.04           # luma: a change under this is not evidence of motion
LAMBDA = 0.0025           # the least-squares floor (sum of squared gradients)
SPEED_FLOOR = 0.04        # fine texels a frame: flow under this is exactly zero

# the brightness fit between the last frame and this one (module docstring)
FIT_BAND = (0.15, 0.30)   # luma: a texel that changed by more is left out of the fit
SATURATED = 0.97          # luma: at or over this a texel counts as clipped
GAIN_LIMIT = (0.5, 2.0)   # the fitted gain is held inside this
FIT_MIN = 64.0            # texels: with fewer left to fit, gain 1 and lift 0
FIT_FLOOR = 1e-6          # added to both variances: a flat picture fits gain 1

BLUR_SIGMA, BLUR_RADIUS = 1.2, 3          # fine scale, in fine texels
COARSE_SIGMA, COARSE_RADIUS = 3.0, 8      # wide scale, in coarse texels
# White sensor noise reaches the wide scale's change image at this fraction
# of its level in the fine scale's (the 2x2 box halves it, the blur ratio
# 1.2 / 3.0 does the rest), so the wide scale's deadband is the fine one
# times this and its LAMBDA the fine one times this squared: one noise
# margin for both.
COARSE_GAIN = 0.2

WINDOW = 2                # least-squares window radius: 5x5
MAX_STEP = 2.0            # fine estimate clamp, fine texels a frame
COARSE_MAX_STEP = 6.0     # wide estimate clamp, coarse texels a frame
SELECT_LO, SELECT_HI = 0.75, 1.5   # fine texels: the wide scale takes over across this
MIX = 0.6                 # temporal mix: this much of the new estimate each frame

COLLAPSE = 1.0            # charge *= exp(-COLLAPSE * fine texels moved this frame)
ENERGY_FULL = 3.0         # fine texels per 1/30 s that read as energy 1
ENERGY_DECAY = 0.975      # energy kept per 1/30 s (Physarum's motion-map decay)
ENERGY_REF_FPS = 30.0
ENERGY_FLOOR = 1.0 / 255.0    # energy under this is exactly zero

DT_MIN, DT_MAX = 1e-3, 0.25   # the shell never hands a mode more than 0.25 s

TABLE = {
    "size": [FLOW_W, FLOW_H],
    "coarse": [COARSE_W, COARSE_H],
    "tau": TAU,
    "deadband": DEADBAND,
    "lambda": LAMBDA,
    "speedFloor": SPEED_FLOOR,
    "fitBand": list(FIT_BAND),
    "saturated": SATURATED,
    "gainLimit": list(GAIN_LIMIT),
    "fitMin": FIT_MIN,
    "fitFloor": FIT_FLOOR,
    "blur": [BLUR_SIGMA, BLUR_RADIUS],
    "coarseBlur": [COARSE_SIGMA, COARSE_RADIUS],
    "coarseGain": COARSE_GAIN,
    "window": WINDOW,
    "maxStep": MAX_STEP,
    "coarseMaxStep": COARSE_MAX_STEP,
    "select": [SELECT_LO, SELECT_HI],
    "mix": MIX,
    "collapse": COLLAPSE,
    "energyFull": ENERGY_FULL,
    "energyDecay": ENERGY_DECAY,
    "energyRefFps": ENERGY_REF_FPS,
    "energyFloor": ENERGY_FLOOR,
    "dt": [DT_MIN, DT_MAX],
}

_SIZE = np.array([FLOW_W, FLOW_H], np.float32)
_CROSS = np.array([[0, 1, 0], [1, 4, 1], [0, 1, 0]], np.float32) / np.float32(8)


# ---- what a consumer calls ----

def flow_luma(frame_bgr):
    """The unit's input plane: Rec. 601 luma of a uint8 BGR (or grey) frame,
    averaged down to the flow grid. Float32 (FLOW_H, FLOW_W) in 0..1.

    A bilinear resize to 1, 2 or 4 times the grid, then an exact box
    average: measured on an M4 Max from 720p, 0.2 ms against 5 ms for one
    direct cv2 INTER_AREA resize."""
    g = (frame_bgr if frame_bgr.ndim == 2
         else cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY))
    h, w = g.shape
    if (w, h) != (FLOW_W, FLOW_H):
        k = 4 if w >= 4 * FLOW_W else 2 if w >= 2 * FLOW_W else 1
        if (w, h) != (FLOW_W * k, FLOW_H * k):
            g = cv2.resize(g, (FLOW_W * k, FLOW_H * k),
                           interpolation=cv2.INTER_LINEAR)
        if k > 1:
            g = cv2.resize(g, (FLOW_W, FLOW_H), interpolation=cv2.INTER_AREA)
    return g.astype(np.float32) * np.float32(1.0 / 255.0)


def fit_brightness(luma, last):
    """The gain and the lift that take the last frame's luma plane to this
    one's (module docstring): (gain, lift), plain floats. Two equal planes
    give exactly (1.0, 0.0)."""
    w = _F1 - _smoothstep(FIT_BAND[0], FIT_BAND[1], cv2.absdiff(luma, last))
    w[cv2.max(luma, last) >= np.float32(SATURATED)] = 0.0
    n = float(cv2.sumElems(w)[0])
    if n < FIT_MIN:
        return 1.0, 0.0
    # centred on mid grey, as fit.frag sums them (float32 there)
    cur, old = luma - np.float32(0.5), last - np.float32(0.5)
    wc, wo = w * cur, w * old
    mc, mo = cv2.sumElems(wc)[0] / n, cv2.sumElems(wo)[0] / n
    vc = max(float(cv2.sumElems(wc * cur)[0]) / n - mc * mc, 0.0)
    vo = max(float(cv2.sumElems(wo * old)[0]) / n - mo * mo, 0.0)
    gain = math.sqrt((vc + FIT_FLOOR) / (vo + FIT_FLOOR))
    gain = min(max(gain, GAIN_LIMIT[0]), GAIN_LIMIT[1])
    return gain, (mc + 0.5) - gain * (mo + 0.5)


def predict_luma(last, gain, lift):
    """The last frame's luma plane as this frame's brightness would show it
    (blur.frag's raw read): gain and lift, held inside 0..1, and a saturated
    texel never darker than it was."""
    pred = last * np.float32(gain) + np.float32(lift)
    np.maximum(pred, np.where(last >= np.float32(SATURATED), last, _F0), out=pred)
    np.minimum(pred, _F1, out=pred)
    return pred


def flow_plane(luma):
    """A luma plane as the unit reads it: contiguous float32, held inside
    0..1 (the brightness fit clips its prediction there)."""
    src = np.ascontiguousarray(luma, np.float32)
    if src.shape != (FLOW_H, FLOW_W):
        raise ValueError(f"the luma plane must be {FLOW_H}x{FLOW_W}, got {src.shape}")
    return cv2.min(cv2.max(src, 0.0), 1.0)


def flow_mask(matte):
    """A matte (float 0..1, any size, or None for "everywhere") as the
    unit's on/off mask: uint8 (FLOW_H, FLOW_W), 1 where the matte is over
    one half."""
    if matte is None:
        return np.ones((FLOW_H, FLOW_W), np.uint8)
    m = np.asarray(matte, np.float32)
    if m.shape != (FLOW_H, FLOW_W):
        m = cv2.resize(m, (FLOW_W, FLOW_H), interpolation=cv2.INTER_LINEAR)
    return (m > 0.5).astype(np.uint8)


def flow_pixels(flow, dt, w, h):
    """This frame's displacement in the pixels of a w x h picture: flow (uv
    per second) times dt times the picture size. Same shape as `flow`."""
    return flow * (np.array([w, h], np.float32) * np.float32(dt))


def flow_speed(flow):
    """Speed in fine texels per second (the grid's texels are square, uv is
    not): length of flow times the grid size."""
    f = np.asarray(flow, np.float32) * _SIZE
    return np.sqrt(f[..., 0] * f[..., 0] + f[..., 1] * f[..., 1])


# ---- the passes, in numpy ----

_F0, _F1, _F2, _F3 = (np.float32(v) for v in (0.0, 1.0, 2.0, 3.0))


def _kernel(sigma, radius):
    x = np.arange(-radius, radius + 1, dtype=np.float32)
    k = np.exp(-(x * x) / np.float32(2.0 * sigma * sigma)).astype(np.float32)
    return k / k.sum(dtype=np.float32)


_K_FINE = _kernel(BLUR_SIGMA, BLUR_RADIUS)
_K_COARSE = _kernel(COARSE_SIGMA, COARSE_RADIUS)


def _blur(a, k):
    """blur.frag twice (rows, then columns), mirrored at the border."""
    return cv2.sepFilter2D(a, cv2.CV_32F, k, k,
                           borderType=cv2.BORDER_REFLECT_101)


def _ramp(t):
    """The smoothstep curve of an already scaled 0..1 ramp, in place."""
    np.maximum(t, _F0, out=t)
    np.minimum(t, _F1, out=t)
    return t * t * (_F3 - _F2 * t)


def _smoothstep(lo, hi, x):
    return _ramp((x - np.float32(lo)) * np.float32(1.0 / (hi - lo)))


def _edge_gain(w, h, sigma):
    """The deadband's rise toward the border (grad.frag): sqrt(1 + exp(-d^2
    / sigma^2)) per axis, d texels from the border; 1.41 on an edge, 2 in a
    corner. The mirrored blur lets that much more sensor noise through there
    with a wide kernel, and somewhat less with a narrow one, so it is never
    too low."""
    def axis(n):
        d = np.minimum(np.arange(n), n - 1 - np.arange(n)).astype(np.float32) / np.float32(sigma)
        return np.sqrt(np.float32(1.0) + np.exp(-d * d))
    return np.outer(axis(h), axis(w)).astype(np.float32)


# 1 / deadband per texel and scale: the deadband rises toward the border by
# the blur's noise gain there (grad.frag)
_INV_DEADBAND = 1.0 / (DEADBAND * _edge_gain(FLOW_W, FLOW_H, BLUR_SIGMA))
_INV_DEADBAND_COARSE = 1.0 / (DEADBAND * COARSE_GAIN
                              * _edge_gain(COARSE_W, COARSE_H, COARSE_SIGMA))


def _box(a):
    n = 2 * WINDOW + 1
    return cv2.boxFilter(a, cv2.CV_32F, (n, n), normalize=False,
                         borderType=cv2.BORDER_REPLICATE)


def _scales(src):
    """blur.frag for one luma plane: the fine scale and the wide one."""
    return (_blur(src, _K_FINE),
            _blur(cv2.resize(src[:2 * COARSE_H], (COARSE_W, COARSE_H),
                             interpolation=cv2.INTER_AREA), _K_COARSE))


def _estimate(cur, prev, inv_deadband, lam, max_step):
    """grad.frag then solve.frag for one scale, from this frame's blurred
    luma and the last frame's fitted to it: the weighted least-squares flow
    over the window, in this scale's texels a frame, plus the window's
    evidence (0..1)."""
    it = cur - prev
    avg = (cur + prev) * np.float32(0.5)
    gx = cv2.Sobel(avg, cv2.CV_32F, 1, 0, ksize=3, scale=0.125,
                   borderType=cv2.BORDER_REPLICATE)
    gy = cv2.Sobel(avg, cv2.CV_32F, 0, 1, ksize=3, scale=0.125,
                   borderType=cv2.BORDER_REPLICATE)
    w = _ramp(np.abs(it) * inv_deadband - _F1)      # smoothstep(db, 2 db, |it|)
    wgx, wgy = w * gx, w * gy
    sums = _box(cv2.merge([wgx * gx, wgx * gy, wgy * gy, wgx * it]))
    sxx, sxy, syy, sxt = cv2.split(sums)
    more = _box(cv2.merge([wgy * it, w]))
    syt, sw = cv2.split(more)
    a, c = sxx + np.float32(lam), syy + np.float32(lam)
    det = a * c - sxy * sxy
    fx = (sxy * syt - c * sxt) / det
    fy = (sxy * sxt - a * syt) / det
    k = np.float32(max_step) / np.maximum(cv2.magnitude(fx, fy), np.float32(1e-6))
    np.minimum(k, _F1, out=k)
    fx *= k
    fy *= k
    np.minimum(sw, _F1, out=sw)
    return fx, fy, sw


class FlowField:
    """The flow unit on numpy.

        flow = FlowField()
        flow.step(frame_bgr, matte, dt)      # once a frame
        flow.flow, flow.energy, flow.charge  # float32 arrays, see module doc

    `matte` is any float 0..1 plane (the mode's own matte) or None for
    "the whole frame is the subject". Charge only builds where it is on.
    """

    def __init__(self):
        self.reset()

    def reset(self):
        """Forget the last frame and zero every field."""
        self._fx = np.zeros((FLOW_H, FLOW_W), np.float32)
        self._fy = np.zeros((FLOW_H, FLOW_W), np.float32)
        self.energy = np.zeros((FLOW_H, FLOW_W), np.float32)
        self.charge = np.zeros((FLOW_H, FLOW_W), np.float32)
        self._prev = None

    def release(self):
        """Nothing to free; here so both hosts close the same way."""

    @property
    def flow(self):
        """Float32 (FLOW_H, FLOW_W, 2): uv per second, x right, y down."""
        return cv2.merge([self._fx, self._fy])

    def fields(self):
        """The three fields as numpy arrays (the debug view reads this)."""
        return {"flow": self.flow, "energy": self.energy, "charge": self.charge}

    def step(self, frame_bgr, matte, dt):
        """Advance one frame from a uint8 BGR camera frame."""
        return self.step_luma(flow_luma(frame_bgr), flow_mask(matte), dt)

    def step_luma(self, luma, mask, dt):
        """Advance one frame from a luma plane and an on/off mask already at
        the flow grid (flow_luma / flow_mask)."""
        dt = min(max(float(dt), DT_MIN), DT_MAX)
        src = flow_plane(luma)

        # 1. the last frame fitted to this frame's brightness, and the two
        # blurred scales of each
        last = src if self._prev is None else self._prev
        self._prev = src
        fine, coarse = _scales(src)
        pfine, pcoarse = _scales(predict_luma(last, *fit_brightness(src, last)))

        # 2-3. evidence and least-squares flow, per scale
        gain = COARSE_GAIN
        fx, fy, ev = _estimate(fine, pfine, _INV_DEADBAND, LAMBDA, MAX_STEP)
        cx, cy, _ = _estimate(coarse, pcoarse, _INV_DEADBAND_COARSE,
                              LAMBDA * gain * gain, COARSE_MAX_STEP)

        # 4. merge: the wide scale in fine texels, bilinear onto the fine
        # grid (its last row repeats down to the fine grid's last row)
        up = cv2.resize(cv2.merge([cx, cy]), (FLOW_W, 2 * COARSE_H),
                        interpolation=cv2.INTER_LINEAR)
        up = cv2.copyMakeBorder(up, 0, FLOW_H - 2 * COARSE_H, 0, 0,
                                cv2.BORDER_REPLICATE)
        ux, uy = cv2.split(up)
        ux *= _F2
        uy *= _F2
        wide = _smoothstep(SELECT_LO, SELECT_HI, cv2.magnitude(ux, uy))
        np.maximum(wide, _F1 - ev, out=wide)
        sel = cv2.filter2D(cv2.merge([fx + (ux - fx) * wide,
                                      fy + (uy - fy) * wide]),
                           cv2.CV_32F, _CROSS, borderType=cv2.BORDER_REPLICATE)
        sx, sy = cv2.split(sel)
        fresh = cv2.magnitude(sx, sy)                     # fine texels, this frame
        keep, take = np.float32(1.0 - MIX), np.float32(MIX)
        mx = self._fx * keep + sx * np.float32(take / (FLOW_W * dt))
        my = self._fy * keep + sy * np.float32(take / (FLOW_H * dt))
        moved = cv2.magnitude(mx * np.float32(FLOW_W * dt),
                              my * np.float32(FLOW_H * dt))
        gate = _smoothstep(SPEED_FLOOR, 2.0 * SPEED_FLOOR,
                           np.maximum(moved, fresh))
        self._fx, self._fy = mx * gate, my * gate

        # 5. energy and charge, from the flow just written
        moved = cv2.magnitude(self._fx * np.float32(FLOW_W * dt),
                              self._fy * np.float32(FLOW_H * dt))
        e = moved * np.float32(1.0 / (dt * ENERGY_REF_FPS * ENERGY_FULL))
        np.minimum(e, _F1, out=e)
        np.maximum(e, self.energy * np.float32(
            math.pow(ENERGY_DECAY, dt * ENERGY_REF_FPS)), out=e)
        e[e < np.float32(ENERGY_FLOOR)] = 0.0
        self.energy = e

        still = _F1 - _smoothstep(0.0, 2.0 * SPEED_FLOOR, moved)
        rate = np.where(mask > 0, np.float32(dt / TAU), np.float32(-dt / TAU))
        c = self.charge * np.exp(moved * np.float32(-COLLAPSE)) + rate * still
        np.maximum(c, _F0, out=c)
        np.minimum(c, _F1, out=c)
        self.charge = c
        return self
