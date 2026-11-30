"""The air pen (Physarum's "air sigil" looks): a fingertip writes a tapering
brush line in the air, the ink's mirror fold makes it a sigil, and the slime
grows along it and eats it.

Holds:
  1. pen_step, the pure stroke logic the hosts mirror: pinch hysteresis, a
     line that joins up frame to frame, slow is fat and fast is a hairline,
     a tapered start and a flicked end, a jump breaks the line, an absent
     hand never writes;
  2. pen off is the shipped ink pixel for pixel (against frozen copies of
     the pre-pen ink.frag and update.frag), and so is the pen on with no
     hands;
  3. a scripted pinch path leaves a visible line, four-fold symmetric under
     fold 4; on paper the line keeps the accent while it lives, a dancer's
     fast gesture included; the slime's trail near the line rises within
     2 s; the line is gone after Dry;
  4. the performer: a moving hand writes far more than a still one, and a
     still scene stays calm;
  5. flash: fast scribbles, a flickering pinch, a hand that comes and goes
     and the Pen knob cycled fast never jump the frame's mean luminance by
     10%, on the paper and on the molten ground (fold 6), whose glow stays
     round the line and whose six-fold pen line holds the fold's symmetry;
  6. the mode: the looks, the knobs (GPU only, shown with Hands on), the
     toast when Hands is off, the existing looks and the landing untouched.

GPU tests skip where no standalone GL context can be made (CI).
"""
import math
import os
import statistics
import time

import numpy as np
import pytest

from dtouch.alive import ALIVE, PEN_MODES, PEN_UP, pen_dry, pen_step, pen_weight
from dtouch.hands import Hand, Hands
from dtouch.modes.physarum import (AIR_LOOKS, INK_LOOKS, LOOK_FRACTAL, PALETTES_PH,
                                   PhysarumMode, _lut_rows)
from dtouch.panelspec import visible, walk_spec
from dtouch.physarum_alive import GLSL_VERSION_LINE, alive_source

from conftest import skip_if_software_gl
from test_physarum_ink import VIOLET, _booted, _field, _keep_the_ink, _scene

FIX = os.path.join(os.path.dirname(__file__), "fixtures", "alive")
P = ALIVE["pen"]
ASPECT = 16.0 / 9.0
ROWS = _lut_rows(tuple(PALETTES_PH))
ROW = (VIOLET + 0.5) / len(PALETTES_PH)


def _hand(x, y, pinch=1.0, on=True, tracked=True, side="R"):
    """A stand-in hand at (x, y) uv: thumb and index tips there (a pinch),
    or the index tip there and the thumb well away (open)."""
    h = Hand(side)
    if not on:
        return h
    h.on, h.tracked = True, tracked
    h.x, h.y, h.span, h.pinch = x, y, 0.3, pinch
    tips = np.zeros((5, 2), np.float32)
    tips[:] = (x, y + 0.08)
    tips[1] = (x, y)
    tips[0] = (x, y) if pinch >= 0.99 else (x - 0.06, y + 0.04)
    h.tips = tips
    return h


def _run_pen(path, mode="pinch", dt=1 / 60, weight=0.5):
    """pen_step over a list of hands: (states, segments)."""
    st, segs, states = PEN_UP, [], []
    for h in path:
        st, seg = pen_step(st, h, mode, dt, ASPECT, weight)
        states.append(st)
        segs.append(seg)
    return states, segs


# ---------- 1. pen_step: the stroke logic ----------

def test_the_pen_modes_and_its_table():
    assert PEN_MODES == ("off", "pinch", "finger")
    assert P["down"] > P["up"]
    assert 0.0 < P["rMin"] < P["rMax"] < 0.02         # frame heights: a line, not a blob
    assert pen_weight(0.5) == pytest.approx(1.0)
    assert pen_weight(0.0) == pytest.approx(0.5) and pen_weight(1.0) == pytest.approx(2.0)
    assert pen_dry(6.0, 1 / 60) == pytest.approx(0.5 / 360)


def test_pinch_lifts_and_drops_the_pen_with_a_hysteresis():
    seq = [0.2, 0.6, P["down"], 0.6, P["up"] + 0.01, P["up"] - 0.01, 0.6, P["down"] + 0.05]
    states, _ = _run_pen([_hand(0.3 + 0.01 * i, 0.4, p) for i, p in enumerate(seq)])
    assert [s[0] for s in states] == [False, False, True, True, True, False, False, True]


def test_the_first_down_frame_draws_nothing_and_the_line_joins_up():
    path = [_hand(0.2 + 0.004 * i, 0.3 + 0.002 * i) for i in range(40)]
    _, segs = _run_pen(path)
    assert segs[0] is None
    drawn = [s for s in segs if s is not None]
    assert len(drawn) == 39
    for a, b in zip(drawn, drawn[1:]):
        assert (a[2], a[3]) == pytest.approx((b[0], b[1]))   # end of one is the start of the next
        assert a[5] == pytest.approx(b[4])                  # and the radius carries over


def test_slow_is_fat_fast_is_a_hairline():
    def settled(step):
        path = [_hand(0.1 + step * i, 0.5) for i in range(60)]
        _, segs = _run_pen(path)
        return segs[-1][5]
    slow, fast = settled(0.0008), settled(0.02)        # 0.08 and 2.1 frame heights a second
    assert slow == pytest.approx(P["rMax"], rel=0.05)
    assert fast < 0.4 * slow and fast >= P["rMin"] - 1e-9
    held = settled(0.0)
    assert held <= P["rMax"] + 1e-9                     # a held pen is a dot, never a blob


def test_a_dancers_fast_gesture_still_draws_a_line_the_ink_can_show():
    """A big gesture (3.5 frame heights a second) at the slightest Weight
    is a hairline, but one at least P["rFloor"] wide: over 1.5 texels of
    radius on the smallest sim grid (736 rows), so the ink can draw it."""
    path = [_hand(0.1 + 0.033 * i, 0.5) for i in range(25)]      # 60 fps
    _, segs = _run_pen(path, weight=0.0)
    r = segs[-1][5]
    assert r == pytest.approx(P["rFloor"], rel=0.01)
    assert r * 736 > 1.5
    _, segs = _run_pen(path, weight=0.5)
    assert segs[-1][5] >= P["rFloor"] and segs[-1][5] < 0.5 * P["rMax"]


def test_weight_scales_the_line():
    path = [_hand(0.1 + 0.006 * i, 0.5) for i in range(60)]
    thin = _run_pen(path, weight=0.0)[1][-1][5]
    thick = _run_pen(path, weight=1.0)[1][-1][5]
    assert thick == pytest.approx(4.0 * thin, rel=0.02)


def test_the_line_starts_tapered_and_ends_in_a_flick():
    path = [_hand(0.1 + 0.005 * i, 0.5) for i in range(40)]
    path.append(_hand(0.1 + 0.005 * 40, 0.5, pinch=0.0))
    _, segs = _run_pen(path)
    assert segs[1][4] == 0.0 and segs[1][5] < 0.3 * segs[30][5]
    flick = segs[-1]
    assert flick is not None and flick[5] == 0.0 and flick[4] > 0.0
    # it carries on the way the hand was going, a short way
    assert flick[2] > flick[0] and abs(flick[3] - flick[1]) < 1e-6
    assert (flick[2] - flick[0]) * ASPECT <= P["flickMax"] + 1e-9


def test_a_jump_breaks_the_line():
    path = [_hand(0.1 + 0.003 * i, 0.5) for i in range(10)] + [_hand(0.8, 0.8)]
    _, segs = _run_pen(path)
    assert segs[-1] is None


def test_an_absent_or_lost_hand_never_writes():
    _, segs = _run_pen([_hand(0.5, 0.5, on=False)] * 10, mode="finger")
    assert segs == [None] * 10
    _, segs = _run_pen([_hand(0.5, 0.5, tracked=False)] * 10, mode="finger")
    assert segs == [None] * 10
    _, segs = _run_pen([_hand(0.3 + 0.01 * i, 0.5, pinch=1.0) for i in range(10)], mode="off")
    assert segs == [None] * 10


def test_finger_writes_while_the_hand_is_in_view_whatever_the_pinch():
    path = [_hand(0.2 + 0.004 * i, 0.5, pinch=0.0) for i in range(20)]
    _, segs = _run_pen(path, mode="finger")
    assert segs[0] is None and all(s is not None for s in segs[1:])
    # the index tip writes, not the pinch point
    assert segs[5][2] == pytest.approx(path[5].tips[1][0])


# ---------- the GPU field ----------

def _swap(f, key, frag_src, vert="quad"):
    A = f._alive
    ctx = f.ctx
    from dtouch.physarum_gl import load_shader
    vs = load_shader("fullscreen.vert") if vert == "fs" else alive_source("quad.vert")
    with ctx:
        p = ctx.program(vertex_shader=vs, fragment_shader=frag_src)
        attrs = [(f.tri_vbo, "2f", "in_vert")] if vert == "fs" else []
        A.prog[key].release()
        A.vao[key].release()
        A.prog[key], A.vao[key] = p, ctx.vertex_array(p, attrs)
        if key == "update":
            f._update_consts(p)          # the constants the field sets once, at build


def _frozen(name):
    with open(os.path.join(FIX, name), encoding="utf-8") as fh:
        return fh.read()


def _video_glsl():
    with open(os.path.join(os.path.dirname(alive_source.__code__.co_filename),
                           "shaders", "alive", "video.glsl"), encoding="utf-8") as fh:
        return fh.read()


def _paper_field(seed=5, fold=4):
    f = _field(seed=seed)
    f.fractal, f.out_size, f.alive = 1.0, (256, 144), True
    f.ink_style = {"paper": 1.0, "fold": fold, "side": (-1.0, -1.0), "angle": -math.pi / 2}
    return f


def _molten_field(seed=5, fold=6):
    """molten sigil's ground: the molten ink, no paper, folded six ways."""
    f = _field(seed=seed)
    f.fractal, f.out_size, f.alive = 1.0, (256, 144), True
    f.ink_style = {"paper": 0.0, "fold": fold, "side": (-1.0, -1.0), "angle": -math.pi / 2}
    return f


GROUNDS = {"paper": _paper_field, "molten": _molten_field}


def _pen(segs, dry=6.0, feed=0.5, fold=4):
    return {"segs": segs, "dry": dry, "feed": feed, "fold": fold,
            "angle": -math.pi / 2, "aspect": ASPECT}


def _stroke_path(n=45, x0=0.12, y0=0.18):
    """A pinch writing an S curve inside the top-left quadrant, 60 fps."""
    out = []
    for i in range(n):
        t = i / (n - 1)
        out.append(_hand(x0 + 0.28 * t, y0 + 0.1 * math.sin(t * 2 * math.pi) + 0.15 * t))
    return out


def _drive(f, hands_path, frames, dry=6.0, feed=0.5, fold=4, mode="pinch", pen_on=True):
    """Step the field `frames` frames; while the path lasts the pen writes."""
    matte, gray = _scene(f)
    st, img = PEN_UP, None
    for i in range(frames):
        segs = []
        if i < len(hands_path):
            st, seg = pen_step(st, hands_path[i], mode, 1 / 60, ASPECT, 0.6)
            if seg is not None:
                segs.append(seg)
        elif st[0]:
            st, seg = pen_step(st, _hand(0, 0, on=False), mode, 1 / 60, ASPECT, 0.6)
            if seg is not None:
                segs.append(seg)
        f.alive_dt = 1 / 60
        f.pen = _pen(segs, dry, feed, fold) if pen_on else None
        f.update(matte, gray)
        img = f.ink_frame(ROWS, ROW)
    return img


def _pen_buffer(f):
    A = f._alive
    with f.ctx:
        t = A.tex("pen")
        w, h = t.size
        return np.frombuffer(t.read(), np.float16).reshape(h, w, 4).astype(np.float32)


def test_pen_off_is_the_shipped_ink_pixel_for_pixel():
    """The favourite (paper, fold 4) with the pen off, and with the pen on
    but no hand: the same frames as the pre-pen shaders, byte for byte."""
    runs = []
    for variant in ("frozen", "off", "no-hands"):
        f = _paper_field(seed=11)
        try:
            _drive(f, [], 1, pen_on=False)          # builds the alive passes
            if variant == "frozen":
                _swap(f, "ink", GLSL_VERSION_LINE + "#line 1\n" + _video_glsl()
                      + "#line 1\n" + _frozen("ink_pre_pen.frag"))
                _swap(f, "update", GLSL_VERSION_LINE + "#line 1\n"
                      + _frozen("update_pre_pen.frag"), vert="fs")
            img = _drive(f, [], 30, pen_on=(variant == "no-hands"))
            assert f.alive_error is None
            runs.append(img)
        finally:
            f.release()
    assert np.array_equal(runs[0], runs[1]), "pen off moved a pixel"
    assert np.array_equal(runs[0], runs[2]), "the pen with no hand moved a pixel"


def test_a_pinch_path_leaves_a_visible_four_fold_line():
    base, pen = _paper_field(seed=3), _paper_field(seed=3)
    try:
        a = _drive(base, [], 50, pen_on=False).astype(np.float32)
        # Feed 0: the slime does not eat, so the line is the pen's alone
        b = _drive(pen, _stroke_path(), 50, feed=0.0).astype(np.float32)
        buf = _pen_buffer(pen)[..., 0]
    finally:
        base.release()
        pen.release()
    assert float(np.abs(a - b).mean()) > 0.75            # the perceptibility floor
    # the line itself, in the pen buffer (no slime chaos in it): drawn, and a
    # mirror across both centre lines
    line = buf > 0.5
    assert line.mean() > 0.004
    assert np.abs(buf - buf[:, ::-1]).max() < 0.05
    assert np.abs(buf - buf[::-1, :]).max() < 0.05
    # and it shows in all four quarters of the picture: wet ink in the
    # paper's accent, setting to black, on a clean margin
    dark = np.abs(b - a).max(2) > 80
    h, w = dark.shape
    for qy in (slice(0, h // 2), slice(h // 2, h)):
        for qx in (slice(0, w // 2), slice(w // 2, w)):
            assert dark[qy, qx].mean() > 0.002


def _d3_maps(w, h, angle, aspect=ASPECT):
    """For every texel centre of a w x h buffer, where it lands under the
    six-fold's turns of 120 and 240 degrees and its mirror across the
    source wedge's edge (pen.frag image(), ink.frag foldUv): pixel maps
    for cv2.remap, and whether each lands inside the frame."""
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float64)
    px = ((xx + 0.5) / w - 0.5) * aspect
    py = (yy + 0.5) / h - 0.5
    r, th = np.hypot(px, py), np.arctan2(py, px)
    edge = angle + math.pi / 6
    out = []
    for a in (th + 2 * math.pi / 3, th + 4 * math.pi / 3, 2 * edge - th):
        u = r * np.cos(a) / aspect + 0.5
        v = r * np.sin(a) + 0.5
        inside = (u > 0.02) & (u < 0.98) & (v > 0.02) & (v < 0.98)
        out.append(((u * w - 0.5).astype(np.float32), (v * h - 0.5).astype(np.float32), inside))
    return out


def test_a_six_fold_pen_line_is_the_same_in_every_wedge():
    """molten sigil's fold: the pen buffer under fold 6 holds the D3
    symmetry of the ink's kaleidoscope, so each of the six images of a
    stroke is where the ink's fold reads it."""
    import cv2
    f = _field(seed=3, gw=320, gh=180)
    try:
        f.fractal, f.out_size, f.alive = 1.0, (320, 180), True
        f.ink_style = {"paper": 0.0, "fold": 6, "side": (-1.0, -1.0), "angle": -math.pi / 2}
        # a slow stroke in the wedge above the centre
        path = [_hand(0.44 + 0.12 * i / 39, 0.22 + 0.04 * math.sin(i / 6)) for i in range(40)]
        _drive(f, path, 40, fold=6, feed=0.0)
        buf = _pen_buffer(f)[..., 0]
    finally:
        f.release()
    h, w = buf.shape
    assert (buf > 0.5).mean() > 0.004
    soft = cv2.GaussianBlur(buf, (0, 0), 1.5)
    for mx, my, inside in _d3_maps(w, h, -math.pi / 2):
        moved = cv2.remap(soft, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT,
                          borderValue=0.0)
        both = inside & ((soft > 0.05) | (moved > 0.05))
        assert both.mean() > 0.004
        err = float(np.abs(soft - moved)[both].sum() / max(soft[both].sum(), 1e-6))
        assert err < 0.25, err


def test_the_slime_follows_the_line_within_two_seconds():
    """Trail mass in a band round the line, 2 s after it was written, is
    well above the same band in a run without the pen."""
    base, pen = _paper_field(seed=4), _paper_field(seed=4)
    try:
        _drive(base, [], 120, pen_on=False)
        _drive(pen, _stroke_path(), 120)
        band = _pen_buffer(pen)[..., 1] > 0.3            # the line's skirt
        tb = base.trail.sum(-1) if base.trail.ndim == 3 else base.trail
        tp = pen.trail.sum(-1) if pen.trail.ndim == 3 else pen.trail
    finally:
        base.release()
        pen.release()
    assert band.mean() > 0.01
    assert float(tp[band].mean()) > 1.3 * float(tb[band].mean())


def test_the_line_is_gone_after_dry():
    f = _paper_field(seed=6)
    try:
        dry = 1.5
        _drive(f, _stroke_path(n=20), 20, dry=dry, feed=0.0)
        assert (_pen_buffer(f)[..., 0] > 0.5).mean() > 0.002
        _drive(f, [], int(dry * 0.4 * 60), dry=dry, feed=0.0)
        assert (_pen_buffer(f)[..., 0] > 0.5).mean() > 0.0005   # still there, drying
        _drive(f, [], int(dry * 0.7 * 60), dry=dry, feed=0.0)
        assert _pen_buffer(f)[..., 0].max() <= 0.5              # gone: past the edge everywhere
    finally:
        f.release()


@pytest.mark.parametrize("ground", sorted(GROUNDS))
def test_feed_makes_the_slime_eat_the_line_faster(ground):
    fold = 4 if ground == "paper" else 6
    fed, unfed = GROUNDS[ground](seed=8), GROUNDS[ground](seed=8)
    try:
        _drive(fed, _stroke_path(), 150, dry=20.0, feed=1.0, fold=fold)
        _drive(unfed, _stroke_path(), 150, dry=20.0, feed=0.0, fold=fold)
        left_fed = (_pen_buffer(fed)[..., 0] > 0.5).mean()
        left = (_pen_buffer(unfed)[..., 0] > 0.5).mean()
    finally:
        fed.release()
        unfed.release()
    assert left_fed < 0.8 * left


def test_the_pen_stops_when_its_line_has_dried():
    f = _paper_field(seed=6)
    try:
        _drive(f, _stroke_path(n=10), 10, dry=1.0, feed=0.0)
        assert f._alive.pen_live
        _drive(f, [], 2 * 60 + 10, dry=1.0, feed=0.0, pen_on=False)
        assert not f._alive.pen_live and "pen" not in f._alive.pairs
    finally:
        f.release()


def test_the_alive_step_stays_inside_its_governor_with_the_pen():
    """At the perform tier's grid and pool, the alive step with the pen
    writing every frame costs well under GOV_BUDGET_MS (12 ms)."""
    from dtouch.modes.physarum import GOV_BUDGET_MS
    f = _field(n=500_000, gw=1280, gh=736, seed=2)
    try:
        skip_if_software_gl(f.ctx)
        f.fractal, f.out_size, f.alive = 1.0, (1280, 720), True
        f.ink_style = {"paper": 1.0, "fold": 4, "side": (-1.0, -1.0), "angle": -math.pi / 2}
        path = [_hand(0.2 + 0.25 * math.cos(i / 9), 0.5 + 0.2 * math.sin(i / 7)) for i in range(90)]
        _drive(f, path[:30], 30)
        ms = []
        st = PEN_UP
        matte, gray = _scene(f)
        for h in path[30:]:
            st, seg = pen_step(st, h, "pinch", 1 / 60, ASPECT, 1.0)
            f.pen = _pen([seg] if seg else [])
            f.update(matte, gray)
            f.ink_frame(ROWS, ROW)
            ms.append(f.alive_ms)
    finally:
        f.release()
    assert statistics.median(ms) < GOV_BUDGET_MS, statistics.median(ms)


# ---------- 4. the performer ----------

def _accent(img):
    """The paper's accent (violet's hot end, a magenta) in an RGB frame."""
    o = img.astype(np.int16)
    return (o[..., 0] - o[..., 1] > 50) & (o[..., 2] - o[..., 1] > 30)


def test_the_paper_line_keeps_its_accent_while_it_lives():
    """On paper the pen's line is the accent, not one more black vein: it
    still shows in the accent most of the way to Dry, fast strokes too
    (a big, quick figure eight at the perform grid)."""
    f = _field(n=60_000, gw=1280, gh=736, seed=4)
    try:
        f.fractal, f.out_size, f.alive = 1.0, (640, 360), True
        f.ink_style = {"paper": 1.0, "fold": 4, "side": (-1.0, -1.0), "angle": -math.pi / 2}
        a0 = _accent(_drive(f, [], 30, pen_on=False)).mean()
        # 3.5 frame heights a second round a figure eight, 1 s at 60 fps
        fig8 = [_hand(0.5 + 0.22 * math.sin(8.0 * i / 60), 0.5 + 0.16 * math.sin(16.0 * i / 60))
                for i in range(60)]
        fresh = _accent(_drive(f, fig8, 60, dry=6.0, feed=0.0)).mean()
        later = _accent(_drive(f, [], 3 * 60, dry=6.0, feed=0.0)).mean()
        line = (_pen_buffer(f)[..., 0] > 0.5).mean()
    finally:
        f.release()
    assert line > 0.004                                 # the line is there, 3 s on
    assert fresh > a0 + 0.004, (a0, fresh)
    assert later > a0 + 0.5 * (fresh - a0), (a0, fresh, later)


def test_a_moving_hand_writes_far_more_than_a_still_one():
    moving = [_hand(0.15 + 0.005 * i, 0.3 + 0.002 * i, pinch=0.0) for i in range(60)]
    still = [_hand(0.3, 0.35, pinch=0.0)] * 60
    out = {}
    for name, path in (("moving", moving), ("still", still)):
        f = _paper_field(seed=9)
        try:
            img = _drive(f, path, 60, mode="finger")
            out[name] = ((_pen_buffer(f)[..., 0] > 0.5).mean(), img.astype(np.float32))
        finally:
            f.release()
    assert out["moving"][0] > 5.0 * out["still"][0]
    assert out["still"][0] > 0.0                     # a held pen is a small dot


def _lum(img):
    o = img.astype(np.float32)
    return float((o[..., 0] * 0.2126 + o[..., 1] * 0.7152 + o[..., 2] * 0.0722).mean()) / 255.0


def _lums(f, hand_at, frames, mode="finger", weight=1.0, mode_at=None):
    matte, gray = _scene(f)
    fold = (f.ink_style or {}).get("fold", 4)
    st, lums = PEN_UP, []
    for i in range(frames):
        m = mode_at(i) if mode_at else mode
        st, seg = pen_step(st, hand_at(i), m, 1 / 60, ASPECT, weight)
        f.pen = _pen([seg] if seg else [], fold=fold)
        f.update(matte, gray)
        lums.append(_lum(f.ink_frame(ROWS, ROW)))
    return lums


def _jumps(lums, step=0.1):
    return sum(1 for a, b in zip(lums, lums[1:]) if abs(b - a) > step)


def test_a_still_scene_stays_calm():
    f = _paper_field(seed=12)
    try:
        _drive(f, [], 30, pen_on=False)
        lums = _lums(f, lambda i: _hand(0.3, 0.3), 180)
        assert _jumps(lums, 0.02) == 0
    finally:
        f.release()


# ---------- 5. flash: the 3 a second floor, by design ----------

@pytest.mark.parametrize("ground", sorted(GROUNDS))
@pytest.mark.parametrize("case", ["scribble", "flicker", "come-and-go", "knob"])
def test_the_pen_cannot_flash_the_frame(case, ground):
    fold = 4 if ground == "paper" else 6
    f = GROUNDS[ground](seed=13)
    try:
        _drive(f, [], 30, pen_on=False, fold=fold)
        if case == "scribble":
            # a fast zigzag at 3 Hz across most of the frame, weight full
            def at(i):
                t = i / 60.0
                return _hand(0.5 + 0.4 * math.sin(2 * math.pi * 3 * t), 0.5 + 0.35 * math.sin(2 * math.pi * 1.3 * t))
            lums = _lums(f, at, 180)
        elif case == "flicker":
            lums = _lums(f, lambda i: _hand(0.2 + 0.003 * i, 0.4, pinch=1.0 if i % 4 < 2 else 0.0), 180,
                         mode="pinch")
        elif case == "come-and-go":
            lums = _lums(f, lambda i: _hand(0.2 + 0.003 * i, 0.4, on=(i % 6) < 3), 180)
        else:
            lums = _lums(f, lambda i: _hand(0.2 + 0.003 * i, 0.4), 180,
                         mode_at=lambda i: PEN_MODES[(i // 2) % 3])
        assert _jumps(lums) == 0, case
        assert max(abs(b - a) for a, b in zip(lums, lums[1:])) < 0.03, case
    finally:
        f.release()


# ---------- 6. the mode ----------

def test_the_air_looks_are_ink_looks_and_the_old_ones_are_untouched():
    names = list(PhysarumMode.BUILTIN)
    assert names[:6] == ["veinwork", "amoeba", "ghost", "lightning", "breath", "inkblot"]
    assert set(AIR_LOOKS) <= set(names) and 2 <= len(AIR_LOOKS) <= 4
    # the look that answers anyone in view leads: key 7
    assert AIR_LOOKS[0] == "molten sigil" and names[6:9] == list(AIR_LOOKS)
    ink = PhysarumMode.BUILTIN["inkblot"]
    assert ink == dict(point_bg="veins", point_fg="fingers", palette="violet",
                       matte="auto", food=0.35, gain=1.0, decay=0.94, exposure=3.5,
                       weave=0.7, evolve=0.5, react=0.7, depth=0.9,
                       fractal=1.0, fractal_on=1.0,
                       video_bg=True, ink_paper=True, ink_fold=4)
    for name in names[:6]:
        assert "pen" not in PhysarumMode.BUILTIN[name]
    assert PhysarumMode.DEFAULTS["pen"] == "off"
    for name in AIR_LOOKS:
        cfg = PhysarumMode.BUILTIN[name]
        assert name in INK_LOOKS and cfg["pen"] in ("pinch", "finger")
        assert cfg["fractal"] == cfg["fractal_on"] == LOOK_FRACTAL[name] > 0
    sigil = PhysarumMode.BUILTIN["air sigil"]
    assert {k: v for k, v in sigil.items()
            if not k.startswith("pen") and k != "calm"} == ink
    assert all(PhysarumMode.BUILTIN[n]["calm"] is True for n in AIR_LOOKS)
    assert not any("calm" in PhysarumMode.BUILTIN[n] for n in names[:6])
    assert sigil["pen"] == "pinch" and sigil["pen_dry"] == 6.0
    assert PhysarumMode().safe_look() == "veinwork"


def _pen_rows(m):
    return {w.attr: w for _s, w in walk_spec(m.panel_spec())
            if getattr(w, "attr", "").startswith("ph_pen")}


def test_the_pen_knobs_show_on_the_gpu_with_hands_on():
    from types import SimpleNamespace
    m = PhysarumMode()
    rows = _pen_rows(m)
    assert set(rows) == {"ph_pen_idx", "ph_pen_weight", "ph_pen_dry", "ph_pen_feed"}
    assert rows["ph_pen_dry"].lo == 1.0 and rows["ph_pen_dry"].hi == 20.0
    off = SimpleNamespace(ph_fractal_ok=True, hands=False, ph_pen_idx=1)
    cpu = SimpleNamespace(ph_fractal_ok=False, hands=True, ph_pen_idx=1)
    on = SimpleNamespace(ph_fractal_ok=True, hands=True, ph_pen_idx=1)
    pen_off = SimpleNamespace(ph_fractal_ok=True, hands=True, ph_pen_idx=0)
    for attr, w in rows.items():
        assert not visible(off, w) and not visible(cpu, w), attr
        assert visible(on, w), attr
        assert visible(pen_off, w) is (attr == "ph_pen_idx"), attr


def test_the_air_look_toasts_once_when_hands_are_off(tmp_path):
    host, _ = _booted(tmp_path)
    m = host.mode
    said = []
    host.hud.toasts.flash = lambda msg, *a, **k: said.append(msg)
    try:
        if m.engine != "gl":
            pytest.skip("no GL context available (CI)")
        host.ui.hands = False
        assert host._apply_look("air sigil", PhysarumMode.BUILTIN["air sigil"])
        frame = np.zeros((108, 192, 3), np.uint8)
        for _ in range(5):
            m.step(frame, None, 1 / 30)
        assert host._apply_look("air sigil", PhysarumMode.BUILTIN["air sigil"])
        for _ in range(5):
            m.step(frame, None, 1 / 30)
        hints = [s for s in said if "Hands" in s]
        assert len(hints) == 1, said
        assert m.pf.pen is None or not m.pf.pen["segs"]
    finally:
        m.really_stop()


def test_the_running_mode_writes_with_a_hand(tmp_path):
    host, _ = _booted(tmp_path)
    m = host.mode
    try:
        if m.engine != "gl":
            pytest.skip("no GL context available (CI)")
        host.ui.hands = True
        assert host._apply_look("air sigil", PhysarumMode.BUILTIN["air sigil"])
        frame = np.zeros((108, 192, 3), np.uint8)
        wrote = 0
        for i in range(30):
            host.hands = Hands(right=_hand(0.2 + 0.01 * i, 0.3), enabled=True)
            m.step(frame, None, 1 / 30)
            wrote += len((m.pf.pen or {}).get("segs", []))
        assert wrote >= 25
        assert m.pf._alive.pen_live
        # another look puts the pen away; the wet line dries out by itself
        assert host._apply_look("amoeba", PhysarumMode.BUILTIN["amoeba"])
        m.step(frame, None, 1 / 30)
        assert m.pf.pen is None
    finally:
        m.really_stop()


def test_the_cpu_engine_ignores_the_pen(tmp_path):
    host, _ = _booted(tmp_path, engine="cpu")
    m = host.mode
    try:
        host.ui.hands = True
        host._apply_look("air sigil", PhysarumMode.BUILTIN["air sigil"])
        frame = np.zeros((108, 192, 3), np.uint8)
        for i in range(5):
            host.hands = Hands(right=_hand(0.2 + 0.02 * i, 0.3), enabled=True)
            m.step(frame, None, 1 / 30)
        assert getattr(m.pf, "pen", None) is None
        assert not any(visible(host.ui, w) for w in _pen_rows(m).values())
    finally:
        m.really_stop()


# ---------- 7. desktop only: the web and the autopilot ----------

def test_the_air_looks_stay_off_the_web():
    """The site vendors looks.json, and its page has no hands and no pen
    pass: the air looks and the pen's keys stay out of it, so the page's
    number keys and its autopilot are the ones it had."""
    from dtouch.physarum_looks import payload
    d = payload()
    assert set(d["builtin"]) == set(PhysarumMode.BUILTIN) - set(AIR_LOOKS)
    assert d["defaults"] == {k: v for k, v in PhysarumMode.DEFAULTS.items()
                             if not k.startswith("pen")}
    for look in d["builtin"].values():
        assert not [k for k in look if k.startswith("pen") or k == "calm"]


def _auto_posts(host, clock, n):
    posted = []
    for _ in range(n):
        host.ui.pending_preset = None
        host._auto_tick(0.5)
        clock[0] += 0.5
        if host.ui.pending_preset:
            posted.append(host.ui.pending_preset)
    return posted


def test_the_autopilot_skips_the_air_looks_while_they_cannot_write(tmp_path):
    """With Hands off (or on the CPU engine) an air look is its ink look
    with nothing to write: the autopilot leaves them out. With Hands on
    the GPU engine it may pick them."""
    host, _ = _booted(tmp_path)
    m = host.mode
    try:
        host.auto.on = True
        clock = [1000.0]
        host.scene_clock = lambda: clock[0]
        host.ui.hands = False
        off = _auto_posts(host, clock, 3000)
        host.ui.hands = True
        on = _auto_posts(host, clock, 3000)
        gl = m.engine == "gl"
    finally:
        m.really_stop()
    assert len(set(off)) >= 3 and not set(off) & set(AIR_LOOKS), sorted(set(off))
    if gl:
        assert set(on) & set(AIR_LOOKS), sorted(set(on))
    else:
        assert not set(on) & set(AIR_LOOKS)


def test_the_pen_shows_on_the_molten_ground_and_glows_only_round_its_line():
    """molten sigil: the pen's line reads on the molten pool (the
    perceptibility floor), folded six ways, and its glow stays a glow
    round the line: what it lifts is a narrower band than its skirt, never
    a pool across the frame (ALIVE pen `glow`)."""
    base, pen = _molten_field(seed=3), _molten_field(seed=3)
    try:
        a = _drive(base, [], 50, pen_on=False, fold=6).astype(np.float32)
        b = _drive(pen, _stroke_path(x0=0.42, y0=0.14), 50, feed=0.0, fold=6).astype(np.float32)
        skirt = float((_pen_buffer(pen)[..., 1] > 0.3).mean())
    finally:
        base.release()
        pen.release()
    assert float(np.abs(a - b).mean()) > 0.75
    w = np.array([0.2126, 0.7152, 0.0722], np.float32)
    lift = ((b - a) * w).sum(-1) / 255.0
    assert skirt > 0.02
    assert float((lift > 0.15).mean()) < 0.8 * skirt


# ---------- 8. a strobing room, through each air look's own ground ----------

def _transitions(lums, step=0.1):
    """Frames where the mean luminance has moved `step` against the way it
    went last (WCAG 2.3.1: a flash is a pair of opposing changes of 10%)."""
    out, lo, hi, d = [], lums[0], lums[0], 0
    for i, v in enumerate(lums):
        lo, hi = min(lo, v), max(hi, v)
        if d >= 0 and hi - v >= step:
            out.append(i)
            d, lo, hi = -1, v, v
        elif d <= 0 and v - lo >= step:
            out.append(i)
            d, lo, hi = 1, v, v
    return out


def _strobe_room(tmp_path, look, period=3, frames=180):
    """The running mode on `look` with Hands on and a hand writing, while
    the camera cuts black / white every `period` frames at 30 fps (5 a
    second at 3). Mean luminance of each output frame (no limiter)."""
    host, _ = _booted(tmp_path)
    m = host.mode
    try:
        if m.engine != "gl":
            pytest.skip("no GL context available (CI)")
        host.ui.hands = True
        _keep_the_ink(m)
        assert host._apply_look(look, PhysarumMode.BUILTIN[look])
        grey = np.full((108, 192, 3), 128, np.uint8)
        for _ in range(45):                     # the paper fades in, the mold grows
            m.step(grey, None, 1 / 30)
        lums = []
        for i in range(frames):
            t = i / 30.0
            host.hands = Hands(right=_hand(0.5 + 0.3 * math.sin(2.1 * t),
                                           0.5 + 0.25 * math.sin(4.2 * t)), enabled=True)
            cam = np.full((108, 192, 3), 255 if (i // period) % 2 else 0, np.uint8)
            o = m.step(cam, None, 1 / 30)
            lums.append(_lum(o[..., ::-1]))
        return lums
    finally:
        m.really_stop()


@pytest.mark.parametrize("look", AIR_LOOKS)
def test_a_strobing_room_does_not_strobe_an_air_look(tmp_path, look):
    """Calm by design, not by the shell's limiter: a camera that strobes 5
    times a second moves no air look's frame by 10% in a frame, and makes
    at most 2 flashes in any second (under the 3 a second floor)."""
    lums = _strobe_room(tmp_path, look)
    steps = [abs(b - a) for a, b in zip(lums, lums[1:])]
    assert max(steps) < 0.1, (look, max(steps))
    tr = _transitions(lums)
    worst = max((sum(1 for k in tr if s <= k < s + 30) for s in range(len(lums))), default=0)
    assert worst <= 4, (look, worst, tr)


@pytest.mark.parametrize("look", AIR_LOOKS)
def test_a_fold_that_follows_the_performer_dissolves(tmp_path, look):
    """The fold's source follows the performer (fold_side): when it moves,
    the whole picture refolds. On an air look that is a short dissolve,
    never a cut: the performer crossing the frame moves no frame's mean
    luminance by 5%."""
    host, _ = _booted(tmp_path)
    m = host.mode
    try:
        if m.engine != "gl":
            pytest.skip("no GL context available (CI)")
        host.ui.hands = True
        assert host._apply_look(look, PhysarumMode.BUILTIN[look])
        lit = {}
        for side, xs in (("left", slice(0, 64)), ("right", slice(128, 192))):
            f = np.zeros((108, 192, 3), np.uint8)
            f[:, xs] = 255
            lit[side] = f
        for _ in range(90):                     # 3 s on the left: settled, the hold over
            m.step(lit["left"], None, 1 / 30)
        seen, lums = [m._fold[:3]], []
        for i in range(120):                    # then crosses to the right
            lums.append(_lum(m.step(lit["right"], None, 1 / 30)[..., ::-1]))
            seen.append(m._fold[:3])
    finally:
        m.really_stop()
    assert len(set(seen)) > 1, "the fold never moved"
    steps = [abs(b - a) for a, b in zip(lums, lums[1:])]
    assert max(steps) < 0.05, (look, max(steps))
