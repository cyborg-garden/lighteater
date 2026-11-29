"""Lag's layers: lines, web and chrome, drawn over the time-delay picture.

One Layer cycle picks at most one (none in the four first looks). The
owner's checks:
  1. each layer answers motion: a moving body changes the picture above the
     perceptibility floor with the layer on, against the same look off;
  2. calm when still: a still room with sensor noise and every layer on is
     the live frame within the grain, and the web tracks nothing;
  3. an empty room stays calm, and a mover that stops lets every layer
     fade back to the plain picture;
  4. no flash: a strobing room or a body arriving gains no brightness jumps
     with the layers on (the strobing-room sweep in tests/test_lag.py runs
     every look, the layer looks included);
  5. the web's boxes keep one id per mover, move smoothly, and its lines
     fade in and out instead of popping;
  6. lines branch outward: they reach past the part that moves, then fade;
  7. the body layers (the lines' contours, the chrome) stay on the late
     copies of a body, not on the unchanged room the lag also covers.
GPU tests skip where no GL context can be made (CI).
"""
import math
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from dtouch.lag import LAG, LAYERS, SHAPES
from dtouch.lag_roots import ROOTS, Root, RootGarden
from dtouch.lag_roots import draw as draw_roots
from dtouch.lag_web import WEB, WebTracker
from dtouch.modes.lag import LAYER_OPTIONS, LagMode

from test_lag import (DT, FLOOR, HH, W, _backdrop, _big_mover, _jumps, _live, _lum,
                      _mad, _moving, _noisy, _rig, _still, _disc)

FW, FH = 208, 117                  # the flow grid the web reads


def _blob(cx, cy, amp=0.4, sigma=3.0, w=FW, h=FH):
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    return amp * np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * sigma ** 2))


def _layers(**on):
    """The Layer cycle's state for at most one layer switched on."""
    picked = [k for k in LAYERS if on.get(k)]
    assert len(picked) <= 1, picked
    return {"lg_layer_idx": LAYER_OPTIONS.index(picked[0] if picked else "none")}


# ----- the web's tracker (no GL) --------------------------------------------

def test_a_steady_mover_keeps_one_id_and_moves_smoothly():
    t = WebTracker()
    ids, xs = set(), []
    for i in range(90):
        e = _blob(40 + 1.2 * i, 60 + 8 * np.sin(i / 15.0))
        t.step(e, 0.0, DT)
        shown = [k for k in t.tracks if k.alpha > 0.0]
        ids |= {k.id for k in shown}
        if i > 20:
            assert len(shown) == 1, (i, len(shown))
            xs.append(shown[0].x)
    assert len(ids) == 1, ids
    # smooth: the box's step changes by under a texel a frame
    steps = np.diff(np.array(xs) * FW)
    assert np.abs(np.diff(steps)).max() < 1.0, np.abs(np.diff(steps)).max()


def test_two_movers_get_two_ids_and_a_line_that_fades_in():
    t = WebTracker()
    lives = []
    for i in range(60):
        e = np.maximum(_blob(60 + 0.8 * i, 50), _blob(120 - 0.8 * i, 70))
        t.step(e, 0.0, DT)
        lives.append(max([ed.alpha for ed in t.edges] or [0.0]))
    shown = {k.id for k in t.tracks if k.alpha > 0.5}
    assert len(shown) == 2, shown
    assert lives[-1] > 0.5
    step = max(abs(b - a) for a, b in zip(lives, lives[1:]))
    assert step <= DT / WEB["edgeRise"] + 1e-6, step


def test_the_web_lets_go_when_motion_stops():
    t = WebTracker()
    for i in range(40):
        t.step(_blob(50 + i, 60), 0.0, DT)
    assert any(k.alpha > 0.5 for k in t.tracks)
    alphas = []
    for i in range(60):
        t.step(np.zeros((FH, FW), np.float32), 0.0, DT)
        alphas.append(max([k.alpha for k in t.tracks] or [0.0]))
    assert all(b <= a + 1e-9 for a, b in zip(alphas, alphas[1:]))
    assert alphas[-1] == 0.0 and not t.tracks and not t.edges


def test_faint_motion_and_the_floor_track_nothing():
    t = WebTracker()
    rng = np.random.default_rng(3)
    for i in range(60):
        noise = rng.random((FH, FW)).astype(np.float32) * WEB["threshold"] * 0.5
        t.step(noise, 0.0, DT)
        # a pan: everything moves, and the floor takes it all off
        t.step(np.full((FH, FW), 0.3, np.float32), 0.3, DT)
    assert not [k for k in t.tracks if k.alpha > 0.0]


def test_a_flicker_of_motion_never_shows_a_box():
    """A burst of motion three frames long (a tenth of a second at 30 fps)
    is noise, not a body: no box shows. The burst is fixed here, not read
    from WEB, so lowering birthFrames under 4 fails this test."""
    t = WebTracker()
    for i in range(200):
        e = _blob(100, 60) if i % 20 < 3 else np.zeros((FH, FW), np.float32)
        t.step(e, 0.0, DT)
        assert not [k for k in t.tracks if k.alpha > 0.0], i
    # and the same blob held still on screen does show, so the scene is real
    for _ in range(10):
        t.step(_blob(100, 60), 0.0, DT)
    assert [k for k in t.tracks if k.alpha > 0.0]


def _iou(a, b):
    ax0, ay0, ax1, ay1 = a.x - a.w / 2, a.y - a.h / 2, a.x + a.w / 2, a.y + a.h / 2
    bx0, by0, bx1, by1 = b.x - b.w / 2, b.y - b.h / 2, b.x + b.w / 2, b.y + b.h / 2
    iw = max(0.0, min(ax1, bx1) - max(ax0, bx0))
    ih = max(0.0, min(ay1, by1) - max(ay0, by0))
    inter = iw * ih
    return inter / (a.w * a.h + b.w * b.h - inter)


def _inside(a, b):
    """a's centre lies inside b's box."""
    return abs(a.x - b.x) <= b.w / 2 and abs(a.y - b.y) <= b.h / 2


def test_boxes_on_one_body_never_stack():
    """A body is a cluster of moving parts close together that shift every
    frame (a dancer turning): the boxes it gets must not sit on each other,
    and no box's centre may fall inside another box."""
    t = WebTracker()
    rng = np.random.default_rng(5)
    offs = rng.uniform(-9, 9, (6, 2))
    for i in range(120):
        cx, cy = 70 + 0.6 * i, 60 + 6 * np.sin(i / 11.0)
        e = np.zeros((FH, FW), np.float32)
        for k, (ox, oy) in enumerate(offs):
            wob = 4 * np.sin(i / (5.0 + k) + k)
            e = np.maximum(e, _blob(cx + ox + wob, cy + oy - wob, amp=0.25 + 0.05 * k, sigma=2.5))
        t.step(e, 0.0, DT)
        shown = [k for k in t.tracks if k.alpha > 0.3]
        for a in shown:
            for b in shown:
                if a is b:
                    continue
                assert _iou(a, b) < 0.2, (i, a.id, b.id, _iou(a, b))
                assert not _inside(a, b), (i, a.id, b.id)


def test_at_most_seven_boxes_show():
    """Many movers at once (a crowd, or a busy picture) still give a calm
    web: at most seven boxes, and the ones that show keep showing."""
    t = WebTracker()
    worst = 0
    for i in range(90):
        e = np.zeros((FH, FW), np.float32)
        for k in range(16):
            x = 16 + (k % 8) * 24 + 3 * np.sin(i / 7.0 + k)
            y = 30 + (k // 8) * 55 + 3 * np.cos(i / 9.0 + k)
            e = np.maximum(e, _blob(x, y, amp=0.3 + 0.01 * k))
        t.step(e, 0.0, DT)
        worst = max(worst, sum(1 for k in t.tracks if k.alpha > 0.0))
    assert 1 <= worst <= 7, worst


def test_a_box_sits_on_the_fast_leading_part_not_its_trail():
    """Fresh motion lingers over the trail a body leaves; the flow is fast
    only at its head (here twice as fast). Every box goes on the head, none
    on the trail."""
    from dtouch.lag_web import detect, motion_map
    fresh = np.zeros((FH, FW), np.float32)
    fresh[50:70, 30:92] = 0.9                       # the trail and the head
    flow = np.zeros((FH, FW, 2), np.float32)
    texel = WEB["speedFull"] / (DT * FW)            # uv a second for speedFull
    flow[50:70, 30:80, 0] = 0.8 * texel             # the trail, slower
    flow[50:70, 80:92, 0] = 1.6 * texel             # the head, fast
    dets = detect(motion_map(fresh, 0.0, flow, DT, FW), 0.0)
    assert dets
    for x, _y, w, _h, _s in dets:
        assert (x - w / 2) * FW >= 74, ((x - w / 2) * FW, x * FW)


# ----- the roots (no GL) ----------------------------------------------------

def _part(tid, x, y, vx=0.3, vy=0.0, alpha=1.0):
    return SimpleNamespace(id=tid, x=x, y=y, vx=vx, vy=vy, alpha=alpha, seen=True)


def _children(r, i):
    return [c for c in r.branches if c.parent == i]


def test_a_root_is_a_tapering_tree():
    """A root forks outward: a trunk, then shorter forks for at least three
    generations, never a closed net; drawn thick at its seed, thin at its
    tips."""
    r = Root(0.5, 0.5, 0.0, seed=3)
    tips = [i for i in range(len(r.branches)) if not _children(r, i)]
    assert max(b.gen for b in r.branches) >= 3 and len(tips) >= 6
    for b in r.branches[1:]:
        assert b.length < r.branches[b.parent].length
        assert b.s0 == pytest.approx(r.branches[b.parent].s0 + r.branches[b.parent].length)
    g = RootGarden(1.0)
    g.roots = [r]
    r.age = ROOTS["grow"] + 0.1                      # full grown, holding
    img = np.zeros((720, 720, 3), np.uint8)
    draw_roots(img, g, (0.0, 0.0, 1.0, 1.0))
    ink = img[..., 0].astype(np.float32)
    paths = r.paths(g.aspect, g.t)

    def around(p, rad=6):
        x, y = int(p[0] * 720), int(p[1] * 720)
        return float(ink[y - rad:y + rad + 1, x - rad:x + rad + 1].sum())

    seed = around(paths[0][0][2])                    # a third of the way up the trunk
    tip = np.median([around(paths[i][0][-2]) for i in tips])
    assert seed > 2.0 * tip > 0, (seed, tip)


def test_a_root_grows_out_holds_then_draws_back():
    """Grown from the seed over `grow`, held, drawn back over `fade`:
    the ink rises, then falls to nothing, and never jumps."""
    g = RootGarden(16 / 9.0)
    g.step([_part(1, 0.4, 0.5)], DT)
    assert len(g.roots) == 1
    inks = []
    for _ in range(int((ROOTS["grow"] + ROOTS["hold"] + ROOTS["fade"]) / DT) + 5):
        img = np.zeros((360, 640, 3), np.uint8)
        draw_roots(img, g, (0.0, 0.0, 1.0, 1.0))
        inks.append(float(img.sum()))
        g.step([], DT)
    top = max(inks)
    peak = inks.index(top)
    assert top > 0 and inks[-1] == 0.0 and not g.roots
    assert peak >= int(0.8 * ROOTS["grow"] / DT)
    steps = np.abs(np.diff(inks)) / top
    assert steps.max() < 0.12, steps.max()


def test_roots_reach_away_from_the_body():
    """Two parts either side of a body: each one's roots point out, away
    from the body's middle, not back across it."""
    g = RootGarden(16 / 9.0)
    for i in range(40):
        g.step([_part(1, 0.3 - 0.003 * i, 0.5, vx=-0.1), _part(2, 0.7 + 0.003 * i, 0.5, vx=0.1)], DT)
    assert len(g.roots) >= 4
    for r in g.roots:
        out = -1.0 if r.x < 0.5 else 1.0
        assert math.cos(r.angle) * out > 0.5, (r.x, r.angle)


def test_roots_are_few_and_need_a_shown_part():
    """No root without a shown box; and however many parts move, at most
    ten roots grow at once (a fixed bound, not read from ROOTS, so raising
    maxRoots past it fails here)."""
    g = RootGarden(16 / 9.0)
    for i in range(60):                              # parts not shown yet
        g.step([_part(k, 0.1 + 0.05 * k, 0.5, alpha=0.0) for k in range(1, 12)], DT)
    assert not g.roots
    for i in range(200):                             # many parts, all moving
        g.step([_part(k, 0.1 + 0.07 * k + 0.004 * i, 0.3 + 0.02 * k) for k in range(1, 12)], DT)
        assert len(g.roots) <= 10, len(g.roots)
    assert g.roots


# ----- the mode (GPU) -------------------------------------------------------

def test_the_web_leads_then_the_plain_looks_then_the_other_layers():
    """The mode lands on the tracking web; the four plain looks follow as
    they were, with no layer; then chrome and roots. One look a layer, and
    no look that stacks them."""
    b = LagMode.BUILTIN
    assert list(b)[0] == "tracking web" and b["tracking web"]["layer"] == "web"
    old = {"time tiles": (1.4, 0.2, "tiles", False), "late self": (1.4, 0.15, "smooth", False),
           "only now": (1.0, 0.15, "smooth", True), "slit rows": (1.2, 0.5, "rows", False)}
    for name, (depth, prism, shape, flip) in old.items():
        cfg = b[name]
        assert (cfg["depth"], cfg["prism"], cfg["shape"], cfg["flip"]) == (depth, prism, shape, flip)
        assert cfg["layer"] == "none", name
    assert list(b)[1:5] == list(old)
    assert LAYER_OPTIONS[0] == "none" and set(LAYER_OPTIONS[1:]) == set(LAYERS)
    layered = [c["layer"] for c in b.values() if c["layer"] != "none"]
    assert sorted(layered) == sorted(LAYERS)
    assert len(b) <= 7


@pytest.mark.parametrize("layer", LAYERS)
def test_a_still_room_with_every_layer_is_the_live_frame(layer):
    m, _ = _rig(lg_depth=2.0, lg_prism=1.0, **_layers(**{layer: True}))
    grain = LAG["grain"] * 255 / 2
    try:
        worst_mean = worst_max = 0.0
        for i in range(200):
            f = _still(i)
            out = m.step(f, None, DT)
            d = np.abs(out.astype(np.float32) - _live(f).astype(np.float32))
            worst_mean = max(worst_mean, float(d.mean()))
            worst_max = max(worst_max, float(d.max()))
        assert m.gl.web is None or not [k for k in m.gl.web.tracks if k.alpha > 0.0]
        assert m.gl.garden is None or not m.gl.garden.roots
    finally:
        m.stop()
    assert worst_mean <= grain / 2 + 0.5, worst_mean
    assert worst_max <= grain + 2.0, worst_max


def _tail(n=60, scene=_moving, res=(W, HH), **ui):
    m, _ = _rig(res=res, **ui)
    try:
        outs = [m.step(scene(i), None, DT).astype(np.float32) for i in range(n)]
    finally:
        m.stop()
    return outs[-16:]


@pytest.mark.parametrize("layer", LAYERS)
def test_each_layer_answers_motion(layer):
    """At the perceptibility sweep's 160 x 90: the web and the lines are
    thin lines, so their share of a frame shrinks as the frame grows (the
    web moves a 720p frame by about a tenth of this)."""
    base = dict(lg_depth=1.4, lg_prism=0.15, lg_shape_idx=0, res=(160, 90))
    off = _tail(**base, **_layers())
    on = _tail(**base, **_layers(**{layer: True}))
    d = float(np.mean([_mad(a, b) for a, b in zip(on, off)]))
    assert d >= FLOOR, (layer, d)


@pytest.mark.parametrize("layer", LAYERS)
def test_depth_zero_turns_each_layer_off(layer):
    """The layers ride on the lag: at Depth 0 the panel hides them, and
    they draw nothing."""
    off = _tail(lg_depth=0.0, **_layers())
    on = _tail(lg_depth=0.0, **_layers(**{layer: True}))
    assert max(_mad(a, b) for a, b in zip(on, off)) < 0.05, layer


def _small_mover(i, stop=None):
    """A small disc swinging in the left fifth of the room; it stops at
    frame `stop`."""
    j = i if stop is None or i < stop else stop
    x = W * (0.12 + 0.06 * np.sin(j / 4.0))
    return _noisy(_disc(_backdrop(), x, HH * 0.5, HH * 0.08, (60, 230, 250)), i)


@pytest.mark.parametrize("layer", ["lines", "chrome"])
def test_a_body_layer_stays_on_the_late_body(layer, monkeypatch):
    """Where the lag covers the room but the room has not changed (the
    tiles shape lags whole cells around a mover), the layer draws nothing;
    on the late copies of the mover it draws plainly: thin lines over part
    of the body, metal over all of it."""
    monkeypatch.setitem(ROOTS, "ink", 0.0)          # the roots reach out by design
    depth = 1.4
    base = dict(lg_depth=depth, lg_prism=0.0, lg_shape_idx=SHAPES.index("tiles"))
    frames = [_small_mover(i) for i in range(60)]
    outs = {}
    for on in (False, True):
        m, _ = _rig(**base, **_layers(**{layer: on}))
        try:
            for f in frames:
                outs[on] = m.step(f, None, DT).astype(np.float32)
            late = m.gl.delay() * m.gl.hist.slice_s       # seconds
        finally:
            m.stop()
    lagging = cv2.resize(late, (W, HH), interpolation=cv2.INTER_NEAREST) > 0.5 * depth
    now = frames[-1].astype(np.int16)
    back = frames[-int(np.ceil(depth / DT)):]
    changed = np.max([np.abs(f.astype(np.int16) - now).max(axis=2) for f in back], axis=0) > 8
    near = cv2.dilate(changed.astype(np.uint8), np.ones((25, 25), np.uint8)) > 0
    room = lagging & ~near
    body = lagging & (np.abs(outs[False] - _live(frames[-1])).max(axis=2) > 40)
    diff = np.abs(outs[True] - outs[False]).max(axis=2)
    assert room.sum() > 200 and body.sum() > 100, (room.sum(), body.sum())
    assert diff[room].mean() < 1.0, diff[room].mean()
    assert diff[body].mean() > {"lines": 2.0, "chrome": 8.0}[layer], diff[body].mean()


def test_lines_reach_past_the_mover_then_fade():
    """The roots grow out past the part that moves, where nothing lags,
    and are gone a few seconds after it stops (grow + hold + fade)."""
    base = dict(lg_depth=1.4, lg_prism=0.15, lg_shape_idx=0)
    got = {}
    for lines in (False, True):
        m, _ = _rig(**base, **_layers(lines=lines))
        try:
            outs = []
            for i in range(60 + 150):
                outs.append(m.step(_small_mover(i, stop=60), None, DT).astype(np.float32))
                if i == 59:
                    late = m.gl.delay()
                    # under a tenth of the depth: nothing there lags
                    body = 0.1 * 1.4 / m.gl.hist.slice_s
        finally:
            m.stop()
        got[lines] = outs
    # at 2 s: the disc never leaves x < 0.23 W; from 0.3 W to 0.45 W
    # nothing lags, and the roots are there
    lo, hi = int(W * 0.3), int(W * 0.45)
    dlo, dhi = int(late.shape[1] * 0.3), int(late.shape[1] * 0.45)
    assert float(late[:, dlo:dhi].max()) < body
    inked = int((np.abs(got[True][59] - got[False][59])[:, lo:hi].max(axis=2) > 8).sum())
    assert inked >= 40, inked
    # 5 s after it stopped: back to the plain picture
    assert _mad(got[True][-1], got[False][-1]) < 0.05


@pytest.mark.parametrize("layer", LAYERS)
def test_the_layers_add_no_flash_to_a_body_arriving(layer):
    def arrive(i):
        return _still(i, 192, 108) if i < 20 else _big_mover(i)

    m, _ = _rig(res=(192, 108), lg_depth=2.0, lg_prism=1.0,
                **_layers(**{layer: True}))
    try:
        lums = [_lum(m.step(arrive(i), None, DT)) for i in range(120)]
    finally:
        m.stop()
    assert _jumps(lums) <= 1 + 4 * 3, _jumps(lums)


@pytest.mark.parametrize("layer", LAYERS)
def test_the_layers_add_no_flash_to_a_strobing_subject(layer):
    def strobe(i):
        on = (i // 2) % 2 == 0
        x = 60 + 4 * (i % 50)
        return _noisy(_disc(_backdrop(), x, HH * 0.5, HH * 0.35,
                            (250, 250, 250) if on else (5, 5, 5)), i)

    m, _ = _rig(lg_depth=2.0, lg_prism=1.0, **_layers(**{layer: True}))
    try:
        outs = [(m.step(strobe(i), None, DT), strobe(i)) for i in range(120)]
    finally:
        m.stop()
    out_j = _jumps([_lum(o) for o, _f in outs])
    src_j = _jumps([_lum(_live(f)) for _o, f in outs])
    assert out_j <= src_j, (out_j, src_j)


def test_switching_layers_crossfades_without_a_flash():
    """Stepping the Layer cycle mid-move (none, then each layer in turn,
    every half second) eases one layer out as the next eases in: the
    picture never jumps in brightness."""
    m, host = _rig(res=(192, 108), lg_depth=1.4, lg_prism=0.15, lg_shape_idx=0)
    try:
        lums = []
        for i in range(150):
            host.ui.lg_layer_idx = (i // 15) % len(LAYER_OPTIONS)
            lums.append(_lum(m.step(_big_mover(i), None, DT)))
    finally:
        m.stop()
    src = [_lum(_live(_big_mover(i))) for i in range(150)]
    assert _jumps(lums) <= _jumps(src), (_jumps(lums), _jumps(src))


# ----- chrome drips ---------------------------------------------------------

def test_chrome_drips_fall_below_a_moving_body_then_dry():
    """Liquid metal leaves the late body's lower edge, runs down below it in
    thin runners, and is gone within dripAge[1] seconds of the late body
    catching up with a body that holds still. A still room never drips (the
    still-room test above)."""
    m, _ = _rig(lg_depth=1.4, lg_prism=0.0, lg_shape_idx=0, **_layers(chrome=True))
    try:
        for i in range(60):
            m.step(_moving(i), None, DT)
        wet = m.gl.drips()[..., 0]
        held = _moving(59)
        caught = None
        for i in range(int(6.0 / DT)):
            m.step(_noisy(held, 1000 + i), None, DT)
            if caught is None and m.gl.delay().max() == 0.0:
                caught = i
            if caught is not None and (i - caught) * DT > LAG["dripAge"][1] + 0.1:
                break
        assert caught is not None, "the late body never caught up"
        dry = m.gl.drips()[..., 0]
    finally:
        m.stop()
    lh = wet.shape[0]
    disc_bottom = int(lh * (0.55 + 1.0 / 6.0)) + 2      # _moving's disc, in drip rows
    assert wet[disc_bottom:].max() > LAG["dripShow"][1], wet[disc_bottom:].max()
    # thin runners, not a sheet: most columns below the disc stay dry
    cols = (wet[disc_bottom:] > LAG["dripShow"][0]).any(axis=0)
    assert 0 < cols.mean() < 0.6, cols.mean()
    assert dry.max() == 0.0, dry.max()



def _runner_weight(w):
    """drip.frag's runner weight for each of w columns, in numpy: which
    columns metal is laid down in. 0 is a column no runner touches."""
    def col_hash(p):
        p = np.float32(p) * np.float32(0.1031) % np.float32(1.0)
        p = p * (p + np.float32(33.33))
        p = p * (p + p)
        return p % np.float32(1.0)

    def smooth(e0, e1, x):
        t = np.clip((x - e0) / (e1 - e0), 0.0, 1.0)
        return t * t * (3.0 - 2.0 * t)

    across = (np.arange(w, dtype=np.float32) + 0.5) / np.float32(LAG["dripRunners"])
    col = np.floor(across)
    return (smooth(0.45, 0.75, col_hash(col + 7.0))
            * (1.0 - smooth(0.12, 0.42, np.abs(across % 1.0 - 0.5))))


def test_an_old_drip_spreads_sideways_into_a_pool():
    """A drip that has stopped falling shares its metal with the dry texels
    beside it, so metal reaches columns no runner lays it down in. Without
    the spread every wet texel stays in its runner's own column."""
    m, _ = _rig(lg_depth=1.4, lg_prism=0.0, lg_shape_idx=0, **_layers(chrome=True))
    try:
        widest = 0
        for i in range(90):
            m.step(_moving(i), None, DT)
            if i >= 30:
                wet = m.gl.drips()[..., 0] > LAG["dripShow"][0]
                widest = max(widest, int(wet[:, _runner_weight(wet.shape[1]) == 0.0].sum()))
    finally:
        m.stop()
    assert widest > 40, widest

def test_switching_the_chrome_off_takes_its_drips_away():
    m, host = _rig(lg_depth=1.4, lg_prism=0.0, lg_shape_idx=0, **_layers(chrome=True))
    try:
        for i in range(45):
            m.step(_moving(i), None, DT)
        assert m.gl.drips()[..., 0].max() > 0.0
        host.ui.lg_layer_idx = LAYER_OPTIONS.index("none")
        for i in range(45, 45 + int(LAG["layerTau"] / DT) + 2):
            m.step(_moving(i), None, DT)
        assert m.gl.drips()[..., 0].max() == 0.0
    finally:
        m.stop()
