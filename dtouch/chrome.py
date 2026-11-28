"""Chrome: the performer poured as liquid metal. The tables and the host maths.

The picture is a height field kept at a fixed working size (SIM_W x SIM_H):
the body's height comes from the blurred camera luma inside the matte, it
pours in at a limited rate, it drags along the flow and runs off the body as
it fades, and motion pushes a wave field that ripples through it. The height
is mirror-folded about the performer's centroid (off, 2 or 4 ways) and shaded
as dark chrome with a thin-film fringe. Nothing moves where there is no body:
an empty room is black.

This module holds what both hosts share: the constants (`CHROME`), the metal
palettes (`METALS`), the built-in looks (`LOOKS`) and the small pieces of
per-frame maths the host runs on the CPU (the knob curves, the body source,
the seam, the fold fade, the exposure). The GLSL passes live in
`dtouch/shaders/chrome/` (README there); `dtouch.chrome_gl` runs them;
`python -m dtouch.chrome_looks` writes `chrome.json` for the browser.
"""
from __future__ import annotations

import math

import cv2
import numpy as np

# the working size of the height field, whatever the camera or output size
SIM_W, SIM_H = 480, 270

FOLDS = (0, 2, 4)                        # the Fold knob's ladder
FOLD_LABELS = ("off", "2", "4")

CHROME = {
    # pouring: the body's height rises at most this much a second (0..1), so
    # a limb that moves comes up within a few frames. While more than
    # `pour_area` of height (the frame's mean) is still to come, a big body
    # stepping in at once, the rate falls in proportion, down to
    # `rise_min_per_s`: the bigger the entrance, the slower it pours
    "rise_per_s": 2.0, "pour_area": 0.04, "rise_min_per_s": 0.5,
    # the source: the body's height is a floor, a pillow (a dome over the
    # matte's distance to its edge, reaching full height `pillow_reach` sim
    # texels in, so a limb or a whole torso comes up round like poured
    # metal) and the luma's relief
    "body_floor": 0.3, "body_pillow": 0.4, "body_luma": 0.3, "pillow_reach": 45.0,
    # Melt 0 (tight skin) .. 1 (runny metal): what stays off the body a
    # second later, how far the metal slides along its own slope (texels a
    # frame per unit of slope), how much the flow drags it, the pre-blur
    "keep_tight": 0.02, "keep_runny": 0.55,
    "slide_tight": 0.0, "slide_runny": 9.0,
    "drag_tight": 0.35, "drag_runny": 1.0,
    "blur_tight": 3.5, "blur_runny": 6.0,
    # and a short time constant (s) on the source, against sensor flicker;
    # the matte's own time constant (s) where it is sure and where it is not
    "src_tau": 0.05, "matte_tau_sure": 0.02, "matte_tau_unsure": 0.3,
    # the camera mattes (auto, motion): saliency counts only where something
    # has moved in the last few seconds (`presence_s`, the memory's time
    # constant), so a lamp or a caption that never moves stays black; and a
    # frame where more than `room_change` of the picture moves at once is
    # the light changing, not a performer, so the motion matte starts over
    "presence_s": 4.0, "room_change": 0.6,
    "crease_tight": 0.9, "crease_runny": 1.8,
    # waves: c^2 of the explicit scheme (stable under 0.5), what a ripple
    # keeps a second, and how hard motion (uv per second) pushes the metal
    "wave_c2": 0.42, "wave_keep": 0.45, "wave_push": 0.9, "wave_spring": 0.03,
    # motion slower than this (flow texels a second) pushes nothing: sensor
    # noise the flow lets through does not visibly ripple a still body
    "wave_deadband": 6.0,
    "substep_s": 1.0 / 90.0, "substeps_max": 6,
    # shading: slope to normal, and the slow drift of the light and the film
    # (cycles a second): the only things that move on a still body
    "relief": 12.0, "drift_hz": 0.035, "film_hz": 0.02,
    # bass loosens the metal, treble drifts the film
    "bass_melt": 0.35, "treble_film": 0.25,
    # the seam follows the matte's centroid with this time constant (s)
    "seam_tau": 0.6,
    # a Fold change cross-fades over this long (s): never a cut
    "fold_fade_s": 0.45,
    # exposure: the lit pixels' mean is held near `expo_target` by a slow
    # gain (time constant `expo_tau` s) inside these bounds
    "expo_target": 0.36, "expo_tau": 1.6, "expo_lo": 0.7, "expo_hi": 1.5,
    # Void 0..1 to the height below which the metal is black, and the width
    # of the edge above it
    "void_lo": 0.05, "void_hi": 0.55, "void_soft": 0.2,
}

# Metal palettes: chrome tint, the two film colours, how far the film is a
# rainbow instead of the two-colour fringe (0..1), and how much of the room
# the metal shows head on (`room`: low is black chrome, high a polished
# mirror). Linear RGB, 0..1.
METALS = {
    "ember":  dict(tint=(0.92, 0.94, 1.00), film_a=(1.00, 0.45, 0.10),
                   film_b=(0.10, 0.38, 1.00), rainbow=0.0, room=0.03),
    "silver": dict(tint=(1.00, 1.00, 1.00), film_a=(0.75, 0.90, 1.00),
                   film_b=(0.85, 0.75, 1.00), rainbow=0.0, room=0.09),
    "slick":  dict(tint=(0.80, 0.78, 0.95), film_a=(1.00, 0.25, 0.70),
                   film_b=(0.15, 0.70, 1.00), rainbow=1.0, room=0.03),
    "gold":   dict(tint=(1.00, 0.76, 0.40), film_a=(0.10, 0.75, 0.70),
                   film_b=(0.80, 0.20, 0.55), rainbow=0.0, room=0.10),
}
METAL_NAMES = tuple(METALS)

# The built-in looks, most playable first. The first is where the mode lands.
LOOKS = {
    "moth":    dict(melt=0.4, sheen=0.35, fold="2", void=0.25, metal="ember"),
    "mercury": dict(melt=0.2, sheen=0.1, fold="off", void=0.2, metal="silver"),
    "slick":   dict(melt=0.65, sheen=0.8, fold="4", void=0.3, metal="slick"),
    "gilt":    dict(melt=0.5, sheen=0.3, fold="off", void=0.35, metal="gold"),
}
SAFE_LOOK = "moth"


def lerp(a, b, t):
    return a + (b - a) * t


def melt_params(melt, bass=0.0, table=None):
    """The Melt knob (0 tight skin .. 1 runny metal), loosened by the bass,
    as the sim's numbers. A perceptual curve: the bottom third already runs."""
    t = CHROME if table is None else table
    m = min(max(float(melt) + t["bass_melt"] * max(float(bass), 0.0), 0.0), 1.0)
    m = math.sqrt(m)
    return dict(
        melt=m,
        keep=lerp(t["keep_tight"], t["keep_runny"], m),
        slide=lerp(t["slide_tight"], t["slide_runny"], m * m),
        drag=lerp(t["drag_tight"], t["drag_runny"], m),
        blur=lerp(t["blur_tight"], t["blur_runny"], m),
        crease=lerp(t["crease_tight"], t["crease_runny"], m),
    )


def per_step(keep_per_s, step_s):
    """A per-second retention as the factor for one step of `step_s`."""
    return float(keep_per_s) ** float(step_s)


def substeps(dt, table=None):
    """How many sim steps this frame takes, and each one's length (s)."""
    t = CHROME if table is None else table
    n = int(min(max(round(float(dt) / t["substep_s"]), 1), t["substeps_max"]))
    return n, float(dt) / n


def body_source(luma, matte, blur, table=None):
    """The body's height, SIM_W x SIM_H float32 0..1: the matte, lifted by
    the blurred luma inside it. `luma` and `matte` are float 0..1 planes of
    any one size; `blur` is the pre-blur sigma in sim texels, which is also
    what keeps a noisy webcam from crumbling the metal into foil."""
    t = CHROME if table is None else table
    size = (SIM_W, SIM_H)
    lu = cv2.resize(np.asarray(luma, np.float32), size, interpolation=cv2.INTER_AREA)
    ma = cv2.resize(np.asarray(matte, np.float32), size, interpolation=cv2.INTER_AREA)
    lu = cv2.GaussianBlur(lu, (0, 0), float(blur))
    ma = cv2.GaussianBlur(ma, (0, 0), max(float(blur) * 0.6, 1.0))
    inside = (ma > 0.5).astype(np.uint8)
    dist = cv2.distanceTransform(inside, cv2.DIST_L2, 3)
    pillow = np.sqrt(np.clip(dist / t["pillow_reach"], 0.0, 1.0))
    pillow = cv2.GaussianBlur(pillow, (0, 0), 2.0)
    src = np.clip(ma, 0.0, 1.0) * (t["body_floor"]
                                   + t["body_pillow"] * np.clip(pillow, 0.0, 1.0)
                                   + t["body_luma"] * np.clip(lu, 0.0, 1.0))
    return src.astype(np.float32)


def steady_matte(prev, matte, dt, table=None):
    """The matte eased per pixel by how sure it is: a pixel near 0 or 1
    follows within a frame (`matte_tau_sure`), one near 0.5 settles over
    `matte_tau_unsure`. A busy room leaves a band of the person matte near
    0.5 that flips every frame; eased, it no longer shimmers the metal of a
    performer who holds still, and a moving edge, which is sure on both
    sides, is not held back."""
    t = CHROME if table is None else table
    m = np.asarray(matte, np.float32)
    if prev is None or prev.shape != m.shape:
        return m
    unsure = 1.0 - np.abs(2.0 * m - 1.0)
    tau = t["matte_tau_sure"] + (t["matte_tau_unsure"] - t["matte_tau_sure"]) * unsure * unsure
    a = 1.0 - np.exp(-max(float(dt), 0.0) / tau)
    return (prev + (m - prev) * a).astype(np.float32)


def presence_step(seen, motion, dt, table=None):
    """Where something has moved lately, one frame on: the motion matte
    widened a little, held and fading with time constant `presence_s`.
    `seen` None starts from nothing."""
    t = CHROME if table is None else table
    m = cv2.dilate(np.asarray(motion, np.float32), np.ones((15, 15), np.uint8))
    if seen is None or seen.shape != m.shape:
        return m
    fade = math.exp(-max(float(dt), 0.0) / t["presence_s"])
    return np.maximum(seen * fade, m).astype(np.float32)


def auto_matte(motion, saliency, seen):
    """dtouch.matte's auto (motion, and saliency at 0.6) with the saliency
    kept only where `seen` says something has moved lately."""
    near = np.clip(np.asarray(seen, np.float32) * 2.0, 0.0, 1.0)
    return np.clip(np.maximum(motion, 0.6 * saliency * near), 0.0, 1.0).astype(np.float32)


def smooth_source(prev, src, dt, table=None):
    """The body source eased over `src_tau` seconds: a webcam's fresh noise
    each frame averages out before it can shimmer in the highlights."""
    t = CHROME if table is None else table
    if prev is None or prev.shape != src.shape:
        return src
    a = 1.0 - math.exp(-max(float(dt), 0.0) / t["src_tau"])
    return (prev + (src - prev) * a).astype(np.float32)


def pour_rate(deficit, table=None):
    """The rise rate (height a second) for a frame whose mean height still
    to come is `deficit`: full up to `pour_area`, then slower in proportion,
    never under `rise_min_per_s`."""
    t = CHROME if table is None else table
    d = max(float(deficit), 0.0)
    if d <= t["pour_area"]:
        return t["rise_per_s"]
    return max(t["rise_per_s"] * t["pour_area"] / d, t["rise_min_per_s"])


def pour_step(arrived, src, keep, dt, table=None):
    """One frame of the host's estimate of the metal that has arrived:
    height.frag's pour rule without the run and the drag. `arrived` None
    starts from no metal; `keep` is what metal off the body keeps this
    frame. Returns (arrived, rate): the rate (height a second) this frame
    pours at, from what was still to come before it."""
    if arrived is None or arrived.shape != src.shape:
        arrived = np.zeros_like(src, dtype=np.float32)
    rate = pour_rate(float(np.maximum(src - arrived, 0.0).mean()), table)
    arrived = np.maximum(arrived * keep, np.minimum(src, arrived + rate * max(float(dt), 0.0)))
    return arrived.astype(np.float32), rate


def matte_centroid(matte):
    """The matte's lit centroid (cx, cy) in uv (x right, y down) and its
    mean, or None for an empty matte."""
    m = np.asarray(matte, np.float32)
    s = float(m.sum())
    if s <= 1e-6 * m.size:
        return None
    h, w = m.shape
    cx = float((m.sum(axis=0) * (np.arange(w) + 0.5)).sum()) / (s * w)
    cy = float((m.sum(axis=1) * (np.arange(h) + 0.5)).sum()) / (s * h)
    return cx, cy, s / m.size


def seam_step(seam, centroid, dt, table=None):
    """The fold seam, one frame on: toward the matte's centroid with time
    constant `seam_tau`; it stays where it was while the matte is empty."""
    t = CHROME if table is None else table
    if centroid is None:
        return seam
    a = 1.0 - math.exp(-max(float(dt), 0.0) / t["seam_tau"])
    return (seam[0] + (centroid[0] - seam[0]) * a,
            seam[1] + (centroid[1] - seam[1]) * a)


def fold_weights_step(weights, fold, dt, table=None):
    """The three fold states' weights (off, 2, 4), one frame on: toward the
    chosen fold at 1 / fold_fade_s a second, summing to 1. A Fold change is
    a cross-fade of the metal, never a cut."""
    t = CHROME if table is None else table
    target = FOLDS.index(int(fold))
    step = max(float(dt), 0.0) / t["fold_fade_s"]
    w = [float(x) for x in weights]
    if w[target] >= 1.0 - 1e-9:
        return tuple(1.0 if i == target else 0.0 for i in range(3))
    # the chosen weight rises by `step`; the others give way in proportion
    a = min(1.0, step / (1.0 - w[target]))
    return tuple(x + ((1.0 if i == target else 0.0) - x) * a
                 for i, x in enumerate(w))


def expo_step(expo, lit_mean, dt, table=None):
    """The exposure gain, one frame on: holds the lit pixels' mean near
    `expo_target`, slowly, inside [expo_lo, expo_hi]. `lit_mean` None (no
    lit pixels) leaves it where it is."""
    t = CHROME if table is None else table
    if lit_mean is None or lit_mean <= 1e-4:
        return expo
    want = min(max(expo * t["expo_target"] / lit_mean, t["expo_lo"]), t["expo_hi"])
    a = 1.0 - math.exp(-max(float(dt), 0.0) / t["expo_tau"])
    return expo + (want - expo) * a


def lit_mean(rgb, every=4, floor=8):
    """Mean luminance (0..1) of the pixels above `floor` (uint8) on a
    subsample of an RGB uint8 frame, or None when none are lit."""
    s = rgb[::every, ::every].astype(np.float32)
    y = s[..., 0] * 0.2126 + s[..., 1] * 0.7152 + s[..., 2] * 0.0722
    lit = y[y > floor]
    if lit.size < 16:
        return None
    return float(lit.mean()) / 255.0
