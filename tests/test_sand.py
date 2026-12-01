"""Sand: grains on a vibrating plate (dtouch.sand, dtouch.modes.sand).

The brief's acceptance checks, in order:
1. total sand constant within 0.1% over 2000 frames;
2. silence plus a still matte: the silhouette is legible within 3 s;
3. a moving dot changes the picture above the perceptibility floor;
4. with audio on the picture never settles;
5. mean luma moves under 0.1 a frame during a bass and treble sweep;
6. the new-mode recipe (registry, key, launcher).
Plus: a still or empty scene stays calm, the paper and fold flips are
flash safe, the figure only crossfades, the hands carry and clear sand, and
the looks read as different pictures.

All headless and deterministic: the mode is stepped directly with a stub
host, a fixed matte or the MOG2 motion matte, and dt exactly 1/30.
"""
import itertools
import math
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
from conftest import assert_within, best_ms

from dtouch import sand as S
from dtouch.hands import Hand, Hands
from dtouch.modes import REGISTRY, mode_by_id
from dtouch.modes.sand import FOLDS, MATTES, SandMode, tint_index
from dtouch.shell import AUTO_RELEASE_KEYS

FLOOR = 0.75          # tests/test_perceptibility.py: mean-abs-diff, uint8 scale
DT = 1.0 / 30.0
RES = (320, 180)


# ----- rig ------------------------------------------------------------------

class _FixedMatte:
    """A matte that never changes: the 'still matte' of the brief."""

    def __init__(self, mask):
        self.mask = mask.astype(np.float32)

    def compute(self, frame_bgr):
        return self.mask


def _toasts():
    return SimpleNamespace(flash=lambda *a, **k: None, hint=lambda *a, **k: None)


def _mode(matte="motion", res=RES, **ui):
    host = SimpleNamespace(ui=SimpleNamespace(**ui), res=res,
                           hud=SimpleNamespace(toasts=_toasts()))
    m = SandMode(matte=matte)
    m.start(host)
    m.configure_ui(host.ui)
    return m


def _figure_mask(w=416, h=234):
    """A standing figure: a body and a head, 1 inside."""
    mask = np.zeros((h, w), np.uint8)
    cv2.ellipse(mask, (w // 2, int(h * 0.62)), (int(w * 0.09), int(h * 0.30)),
                0, 0, 360, 1, -1)
    cv2.circle(mask, (w // 2, int(h * 0.22)), int(h * 0.09), 1, -1)
    return mask.astype(np.float32)


def _still_frame(w=416, h=234):
    f = np.full((h, w, 3), 30, np.uint8)
    f[_figure_mask(w, h) > 0] = 200
    return f


def _dot_frame(i, moving=True, w=416, h=234):
    f = np.full((h, w, 3), 24, np.uint8)
    k = i if moving else 0
    x = int(w * 0.15 + k * 4) % w
    y = int(h * 0.2 + k * 2) % h
    cv2.circle(f, (x, y), 14, (230, 230, 230), -1)
    return f


def _lum(rgb):
    o = rgb.astype(np.float32)
    return float((o[..., 0] * 0.2126 + o[..., 1] * 0.7152
                  + o[..., 2] * 0.0722).mean()) / 255.0


def _run(m, frames, scene, audio=None, every=None):
    out = []
    for i in range(frames):
        a = audio(i) if callable(audio) else audio
        pic = m.step(scene(i), a, DT)
        if every is None or i % every == 0:
            out.append(pic.astype(np.float32))
    return out


def _mad(a, b):
    return float(np.abs(a - b).mean())


# ----- 1. the sand is conserved --------------------------------------------

def test_flux_step_conserves_and_never_goes_negative():
    rng = np.random.default_rng(3)
    for _ in range(20):
        d = rng.random((40, 60)).astype(np.float32) * 3
        V = (rng.random((40, 60)) * rng.choice([0.1, 5.0, 50.0])).astype(np.float32)
        ux = (rng.standard_normal((40, 60)) * 2).astype(np.float32)
        uy = (rng.standard_normal((40, 60)) * 2).astype(np.float32)
        diff = (rng.random((40, 60)) * 0.2).astype(np.float32)
        nd = S.flux_step(d, V, ux, uy, diff)
        assert nd.min() >= 0.0
        assert abs(float(nd.sum(dtype=np.float64)) - float(d.sum(dtype=np.float64))) \
            < 1e-4 * float(d.sum())


def test_total_sand_is_constant_within_a_tenth_of_a_percent_over_2000_frames():
    """Every input at once: a body that moves and holds still, a ringing
    plate whose figure and shape change, and both hands."""
    f = S.SandField()
    t0 = f.total()
    fh, fw = 117, 208
    yy, xx = np.mgrid[0:fh, 0:fw].astype(np.float32)
    hs = Hands()
    for i in range(2000):
        cx = fw * (0.5 + 0.3 * np.sin(i / 40.0))
        blob = np.exp(-((xx - cx) ** 2 + (yy - fh / 2) ** 2) / (2 * 14.0 ** 2))
        moving = (i // 150) % 2 == 0
        energy = blob if moving else blob * 0.0
        flow = np.zeros((fh, fw, 2), np.float32)
        flow[..., 0] = blob * (0.4 if moving else 0.0)
        charge = blob * (0.0 if moving else 1.0)
        hs.R.on, hs.R.x, hs.R.y, hs.R.span = True, 0.3, 0.5, 0.3
        hs.R.pinch = 1.0 if (i // 200) % 2 else 0.0
        f.step(DT, energy=energy, charge=charge, flow=flow,
               drive=0.5 + 0.5 * np.sin(i / 25.0),
               pair=S.PAIRS[(i // 60) % len(S.PAIRS)], ring=0.6,
               plate=S.PLATES[(i // 500) % len(S.PLATES)],
               hands_v=S.hand_field(hs, f.w, f.h), matte=blob)
        assert f.d.min() >= 0.0
    assert abs(f.total() - t0) / t0 < 1e-3


# ----- 2. a still body appears in sand -------------------------------------

def _corr(pic, mask):
    lum = cv2.GaussianBlur(cv2.cvtColor(pic.astype(np.uint8), cv2.COLOR_RGB2GRAY)
                           .astype(np.float32), (0, 0), 3.0)
    mk = cv2.resize(mask, (pic.shape[1], pic.shape[0]), interpolation=cv2.INTER_AREA)
    return float(np.corrcoef(lum.ravel(), mk.ravel())[0, 1])


def test_silence_and_a_still_matte_make_a_legible_silhouette_within_3_s():
    m = _mode()
    mask = _figure_mask()
    m.mat = _FixedMatte(mask)
    frames = _run(m, 90, lambda i: _still_frame())
    assert abs(_corr(frames[0], mask)) < 0.2, "not there from the start"
    c = _corr(frames[-1], mask)
    assert c > 0.5, c
    mk = cv2.resize(mask, RES, interpolation=cv2.INTER_AREA) > 0.5
    lum = frames[-1].mean(axis=2)
    assert lum[mk].mean() > 2.0 * lum[~mk].mean()


# ----- 3. the effect answers motion ----------------------------------------

def test_a_moving_dot_moves_the_picture_well_above_the_floor():
    moving = _run(_mode(), 75, lambda i: _dot_frame(i, True))
    still = _run(_mode(), 75, lambda i: _dot_frame(i, False))
    d = np.mean([_mad(a, b) for a, b in zip(moving[-15:], still[-15:])])
    assert d > 6 * FLOOR, d
    # and it keeps answering while the dot keeps moving
    live = np.mean([_mad(a, b) for a, b in zip(moving[-15:], moving[-30:-15])])
    assert live > FLOOR, live


def test_an_empty_silent_room_does_not_move_at_all():
    """The rejected 'moves by itself in an empty room': with nothing in
    view and no sound the picture is exactly the same frame after frame."""
    m = _mode()
    room = np.full((234, 416, 3), 90, np.uint8)
    frames = _run(m, 60, lambda i: room)
    assert all(np.array_equal(frames[0], f) for f in frames[1:])


def test_an_empty_room_shows_a_quiet_sand_figure_not_static():
    """Switching to Sand with nobody in view showed flat 'no signal' snow.
    The sand starts already gathered on the landing figure's lines (the
    plate not ringing), and that figure holds still."""
    m = _mode()
    room = np.full((234, 416, 3), 90, np.uint8)
    frames = _run(m, 30, lambda i: room)
    lum = cv2.GaussianBlur(frames[0].mean(axis=2), (0, 0), 2.0)
    land = S.PAIRS[S.LANDING]
    lines = S.chladni(land[0], land[1], RES[0], RES[1]) < 0.06
    c = float(np.corrcoef(lum.ravel(), lines.ravel().astype(np.float32))[0, 1])
    assert c > 0.3, c
    assert np.array_equal(frames[0], frames[-1])
    f = S.SandField()
    assert f.total() == pytest.approx(f.w * f.h, rel=1e-4)


def test_a_still_scene_settles_and_stays_calm():
    m = _mode()
    m.mat = _FixedMatte(_figure_mask())
    frames = _run(m, 180, lambda i: _still_frame())
    tail = frames[-30:]
    step = max(_mad(a, b) for a, b in zip(tail, tail[1:]))
    assert step < 0.25, step
    lums = [_lum(f) for f in frames]
    assert max(abs(b - a) for a, b in zip(lums, lums[1:])) < 0.02


def _noisy(base, sigma, rng):
    """`base` with Gaussian sensor noise of `sigma` (uint8 levels)."""
    n = rng.normal(0.0, sigma, base.shape)
    return np.clip(base.astype(np.float32) + n, 0, 255).astype(np.uint8)


def _noisy_mode(matte):
    try:
        return _mode(matte=matte)
    except Exception as e:                # no [person] extra on this machine
        pytest.skip(f"{matte} matte unavailable: {e}")


@pytest.mark.parametrize("matte", ["person", "luma", "motion", "auto"])
def test_an_empty_silent_room_with_sensor_noise_stays_calm(matte):
    """A real camera is never noiseless. On a flat wall the noise must not
    carve grooves that change every frame (the luma matte boiled at about
    eight levels a frame, ten times the perceptibility floor)."""
    rng = np.random.default_rng(0)
    m = _noisy_mode(matte)
    if matte == "person" and m.matte_kind != "person":
        pytest.skip("person matte unavailable")
    room = np.full((234, 416, 3), 90, np.uint8)
    frames = _run(m, 180, lambda i: _noisy(room, 2.0, rng))
    tail = frames[60:]
    steps = [_mad(a, b) for a, b in zip(tail, tail[1:])]
    assert np.mean(steps) < 0.25, np.mean(steps)
    assert max(steps) < FLOOR, max(steps)


def _as_person(m):
    """Run `m` as if on the person matte, with a stub in its place."""
    m.matte_kind = "person"
    m.host.ui.sd_matte_idx = MATTES.index("person")


def test_too_dark_for_the_person_matte_falls_back_to_motion_and_returns():
    """In very dim light the person matte loses the performer while they
    still move: the plate rang with no sand body. Sand then follows motion,
    says so once, and goes back to the person matte when it sees them."""
    said = []
    m = _mode()
    m.host.hud.toasts.flash = lambda text, *a, **k: said.append(text)
    _as_person(m)
    m.mat = _FixedMatte(np.zeros((234, 416), np.float32))
    _run(m, 75, lambda i: _dot_frame(i, True))
    assert m.dark
    assert m.matte_area > 0.002, m.matte_area
    assert sum("dark" in t for t in said) == 1, said
    m.mat = _FixedMatte(_figure_mask())
    _run(m, 45, lambda i: _still_frame())
    assert not m.dark
    # a lit, empty room is not 'too dark': nothing moves, so no fallback
    e = _mode()
    _as_person(e)
    e.mat = _FixedMatte(np.zeros((234, 416), np.float32))
    _run(e, 60, lambda i: np.full((234, 416, 3), 90, np.uint8))
    assert not e.dark


def test_a_still_body_in_sensor_noise_settles_and_stays_calm():
    """A person standing still in front of a noisy camera: the portrait
    grooves must hold still, not redraw themselves from the noise."""
    rng = np.random.default_rng(1)
    m = _mode()
    m.mat = _FixedMatte(_figure_mask())
    still = _still_frame()
    frames = _run(m, 240, lambda i: _noisy(still, 3.0, rng))
    tail = frames[-60:]
    steps = [_mad(a, b) for a, b in zip(tail, tail[1:])]
    assert np.mean(steps) < 0.25, np.mean(steps)


class _FlickerMatte:
    """A person matte on a noisy camera: the body is steady, but along its
    edge the confidence jumps by up to 0.35 either way every frame (what
    the selfie segmenter does under sensor noise)."""

    def __init__(self, mask, seed=2):
        self.soft = cv2.GaussianBlur(mask, (0, 0), 3.0)
        self.edge = (self.soft > 0.05) & (self.soft < 0.95)
        self.rng = np.random.default_rng(seed)

    def compute(self, frame_bgr):
        j = self.rng.uniform(-0.35, 0.35, self.soft.shape).astype(np.float32)
        return np.clip(self.soft + j * self.edge, 0.0, 1.0)[..., None]


def test_a_still_body_holds_still_while_the_person_matte_flickers():
    rng = np.random.default_rng(1)
    m = _mode()
    _as_person(m)
    m.mat = _FlickerMatte(_figure_mask())
    still = _still_frame()
    frames = _run(m, 240, lambda i: _noisy(still, 3.0, rng))
    tail = frames[-60:]
    steps = [_mad(a, b) for a, b in zip(tail, tail[1:])]
    assert np.mean(steps) < 0.25, np.mean(steps)
    # and it is still a sand body, not a matte eased away to nothing (the
    # stub's edge is soft, so the bar is under the crisp matte's 0.5). The
    # fine 640x360 grid draws the body in thinner lines: 0.38 here, against
    # 0.53 on the 320x180 grid; a matte eased to half or less scores
    # under 0.05
    assert _corr(frames[-1], _figure_mask()) > 0.33


# ----- 4. with sound it never settles --------------------------------------

STEADY = {"amp": 0.5, "bass": 0.5, "mid": 0.4, "treble": 0.3}


def test_with_audio_on_the_picture_never_settles():
    """Even a steady tone: the sound slides the plate, so the sand keeps
    running to the new nodal lines, second after second."""
    m = _mode()
    room = np.full((234, 416, 3), 90, np.uint8)
    frames = _run(m, 30 * 12, lambda i: room, audio=STEADY, every=30)
    gaps = [_mad(a, b) for a, b in zip(frames[2:], frames[3:])]
    assert min(gaps) > FLOOR, gaps


def test_silence_after_sound_lets_the_figure_rest():
    m = _mode()
    room = np.full((234, 416, 3), 90, np.uint8)
    _run(m, 120, lambda i: room, audio=STEADY)
    frames = _run(m, 120, lambda i: room, audio=None)
    tail = frames[-20:]
    assert max(_mad(a, b) for a, b in zip(tail, tail[1:])) < 0.25


# ----- 5. no flashes -------------------------------------------------------

def _sweep(i, n=180):
    t = (i % n) / float(n)
    return {"amp": 0.8, "bass": t, "mid": 0.5, "treble": 1.0 - t}


@pytest.mark.parametrize("paper", [False, True])
def test_a_bass_and_treble_sweep_moves_mean_luma_under_a_tenth_a_frame(paper):
    m = _mode(sd_paper=paper)
    m.paper_on, m.paper_amt = paper, 1.0 if paper else 0.0
    frames = _run(m, 360, lambda i: _dot_frame(i, True), audio=_sweep)
    lums = [_lum(f) for f in frames]
    jumps = [abs(b - a) for a, b in zip(lums, lums[1:])]
    assert max(jumps) < 0.1, max(jumps)
    # the sweep really changed the figure (not a vacuous pass)
    assert _mad(frames[60], frames[300]) > FLOOR


def test_the_paper_flips_at_most_twice_a_second_and_fades():
    """K held or spammed: the shown paper follows at most once per half
    second, and every flip is a fade, so mean luma never jumps 0.1."""
    m = _mode()
    room = _still_frame()
    shown, lums = [], []
    for i in range(90):
        m.host.ui.sd_paper = (i % 2 == 0)
        lums.append(_lum(m.step(room, None, DT)))
        shown.append(m.paper_on)
    flips = sum(1 for a, b in zip(shown, shown[1:]) if a != b)
    assert 2 <= flips <= 7, flips            # 3 s, at most one per 0.5 s
    assert max(abs(b - a) for a, b in zip(lums, lums[1:])) < 0.1


def test_paper_turns_white_sand_into_black_sand_on_paper():
    a = _mode()
    b = _mode(sd_paper=True)
    pa = _run(a, 20, lambda i: _still_frame())[-1]
    pb = _run(b, 20, lambda i: _still_frame())[-1]
    assert _lum(pa) < 0.3 < 0.6 < _lum(pb)


def test_the_figure_changes_at_most_once_per_fade_and_only_crossfades():
    fade = S.FigureFade()
    shown, blends = [], []
    for i in range(30 * 6):
        cur, nxt, t = fade.step(S.PAIRS[i % len(S.PAIRS)], DT)
        shown.append(cur)
        blends.append(t if nxt != cur else 0.0)
    changes = sum(1 for a, b in zip(shown, shown[1:]) if a != b)
    # the brief: 1.5 s crossfades; then each figure holds 2 s to gather
    assert 1 <= changes <= 6 / (1.5 + 2.0) + 1
    assert max(abs(b - a) for a, b in zip(blends, blends[1:])
               if a > 0 and b > 0) < 0.05


def test_deep_quiet_sound_rings_a_simple_figure_and_loud_treble_a_fine_one():
    assert S.pick_pair(0.1, 0.0) == S.PAIRS[0]
    assert S.pick_pair(1.0, 1.0) == S.PAIRS[-1]
    assert S.PAIRS.index(S.pick_pair(0.5, 0.2)) < S.PAIRS.index(S.pick_pair(0.5, 0.8))


def _blob(cx, cy, area=0.05, w=208, h=117):
    """A round matte of `area` of the frame, centred at (cx, cy) in 0..1."""
    r = int(round(math.sqrt(area * w * h / math.pi)))
    m = np.zeros((h, w), np.uint8)
    cv2.circle(m, (int(cx * w), int(cy * h)), r, 1, -1)
    return m.astype(np.float32)


def test_motion_rings_the_plate_around_the_body_not_the_whole_frame():
    """A body that covers 5% of the frame rang 54% of the frame at full
    strength: the figure was wallpaper. Now the plate rings fully only
    near the body; the far side rings only at SAND["far"] of the level,
    enough to settle it on the same figure, slowly."""
    m = _blob(0.25, 0.5)
    level, ring = S.motion_drive(m, m)
    far = S.SAND["far"]
    assert level == 1.0
    assert (ring >= 0.99).mean() < 0.25, (ring >= 0.99).mean()
    assert (ring > far + 0.05).mean() < 0.6, (ring > far + 0.05).mean()
    assert ring[:, -40:].max() == pytest.approx(far)
    assert ring.min() == pytest.approx(far)


def test_the_figure_radiates_from_the_performer_and_follows_them():
    """The plate's origin eases to the matte's centre, so the figure is
    centred on the body and moves with it."""
    f = S.SandField()
    for cx in (0.25, 0.75):
        m = _blob(cx, 0.4)
        for _ in range(120):
            f.step(DT, energy=m, charge=m * 0.0, matte=m, drive=1.0,
                   pair=S.PAIRS[0])
        aspect = f.w / float(f.h)
        assert f.origin[0] == pytest.approx((2 * cx - 1) * aspect, abs=0.08)
        assert f.origin[1] == pytest.approx(2 * 0.4 - 1, abs=0.08)
        # and the plate's figure is centred there: the figure mirrors about
        # the performer
        p = f.plate()
        assert np.allclose(p, S.figure(f.fade.cur, f.w, f.h, origin=f.origin),
                           atol=1e-5)


def test_an_empty_matte_leaves_the_figure_where_it_was():
    f = S.SandField()
    m = _blob(0.3, 0.5)
    for _ in range(60):
        f.step(DT, energy=m, charge=m * 0.0, matte=m, drive=1.0, pair=S.PAIRS[0])
    held = tuple(f.origin)
    for _ in range(30):
        f.step(DT, matte=m * 0.0, charge=m * 0.0, drive=0.0)
    assert tuple(f.origin) == held


def _nodal(pair, w=320, h=180):
    return S.chladni(pair[0], pair[1], w, h) < 0.04


def test_no_line_is_shared_by_every_figure():
    """The plain antisymmetric form is zero on both diagonals for every
    (n, m), so all nine figures carried the same big X and a figure change
    left the strongest lines where they were."""
    masks = [_nodal(p) for p in S.PAIRS]
    every = np.logical_and.reduce(masks)
    assert every.mean() < 0.001, every.mean()
    # and the figures a change can step between share few of their lines
    for a, b in zip(masks, masks[1:]):
        iou = (a & b).sum() / float((a | b).sum())
        assert iou < 0.15, iou


def test_grains_are_static_blue_noise():
    """A grain only appears or goes where the sand moved: the threshold
    plane is the same every frame."""
    assert np.array_equal(S.noise_plane(100, 60), S.noise_plane(100, 60))
    d = np.full((180, 320), 1.0, np.float32)
    assert np.array_equal(S.render(d, RES), S.render(d, RES))


# ----- fold and hands ------------------------------------------------------

def test_fold_density_mirrors_the_source_half():
    d = np.random.default_rng(1).random((18, 32)).astype(np.float32)
    two = S.fold_density(d, 2, (1.0, 1.0))
    assert np.array_equal(two[:, :16], two[:, 16:][:, ::-1])
    assert np.array_equal(two[:, 16:], d[:, 16:])
    four = S.fold_density(d, 4, (-1.0, -1.0))
    assert np.array_equal(four[:9], four[9:][::-1])
    assert np.array_equal(four[:9, :16], d[:9, :16])
    assert S.fold_density(d, 0, (1.0, 1.0)) is d


def test_the_fold_shows_the_half_the_performer_stands_in():
    m = _mode(sd_fold_idx=FOLDS.index("2"))
    mask = np.zeros((234, 416), np.float32)
    mask[60:200, 300:360] = 1.0                    # on the right
    m.mat = _FixedMatte(mask)
    m.step(_still_frame(), None, DT)
    assert m.fold_state[0] == 1.0


def _hands_at(x, y, pinch):
    hs = Hands()
    h = Hand("R")
    h.on, h.x, h.y, h.span, h.pinch = True, x, y, 0.3, pinch
    hs.R = h
    return hs


def _near(d, x, y, r=8):
    h, w = d.shape
    cx, cy = int(x * w), int(y * h)
    return float(d[cy - r:cy + r, cx - r:cx + r].mean())


def test_a_pinch_gathers_a_pile_and_an_open_palm_clears():
    f = S.SandField()
    pinch = S.hand_field(_hands_at(0.3, 0.5, 1.0), f.w, f.h)
    for _ in range(45):
        f.step(DT, hands_v=pinch)
    assert _near(f.d, 0.3, 0.5, 4) > 2.0
    g = S.SandField()
    palm = S.hand_field(_hands_at(0.7, 0.5, 0.0), g.w, g.h)
    for _ in range(45):
        g.step(DT, hands_v=palm)
    assert _near(g.d, 0.7, 0.5, 4) < 0.5


def test_no_hands_is_exactly_no_hand_field():
    assert not S.hand_field(Hands(), 32, 18).any()


# ----- the looks -----------------------------------------------------------

def test_every_look_is_its_own_picture():
    pics = {}
    for name, look in SandMode.BUILTIN.items():
        m = _mode(sd_ring=look["ring"], sd_grain=look["grain"],
                  sd_paper=look["paper"], sd_fold_idx=FOLDS.index(look["fold"]),
                  sd_tint=look["tint"],
                  sd_plate_idx=S.PLATES.index(look["plate"]))
        pics[name] = _run(m, 45, lambda i: _dot_frame(i, True))[-1]
    for a, b in itertools.combinations(pics, 2):
        assert _mad(pics[a], pics[b]) > 4 * FLOOR, (a, b)


def test_the_default_look_is_white_sand_on_black():
    assert SandMode().safe_look() == "white sand"
    assert SandMode.DEFAULTS == SandMode.BUILTIN["white sand"]
    assert SandMode.BUILTIN["white sand"]["ring"] == 0.6
    assert SandMode.BUILTIN["white sand"]["fold"] == "off"
    assert SandMode.BUILTIN["white sand"]["plate"] == "square"


# ----- 6. the new-mode recipe ----------------------------------------------

def test_registered_with_its_own_key():
    assert SandMode in REGISTRY
    assert mode_by_id("sand") is SandMode
    keys = [getattr(m, "key", m.id[:1]) for m in REGISTRY]
    assert len(set(keys)) == len(keys), keys
    assert SandMode.key == "n"
    assert ord("n") in AUTO_RELEASE_KEYS
    assert SandMode().safe_look() in SandMode.BUILTIN


def test_local_keys_avoid_every_switch_key():
    switch = {getattr(m, "key", m.id[:1]) for m in REGISTRY}
    m = _mode()
    assert not switch & {c.key for c in m.commands().values()}
    assert set(SandMode.release_keys) == {c.key for c in m.commands().values()}


def test_start_and_stop_are_idempotent_and_headless():
    m = _mode()
    out = m.step(_still_frame(), None, DT)
    assert out.shape == (RES[1], RES[0], 3) and out.dtype == np.uint8
    m.stop()
    m.stop()
    m.start(m.host)
    m.configure_ui(m.host.ui)
    assert m.step(_still_frame(), None, DT).shape == (RES[1], RES[0], 3)
    m.stop()


def test_any_output_size_and_grain():
    for res in ((160, 90), (1280, 720), (1920, 1080)):
        for grain in (1.0, 4.0):
            m = _mode(res=res, sd_grain=grain)
            assert m.step(_still_frame(), None, DT).shape == (res[1], res[0], 3)
    assert S.canvas_size((3840, 2160), 1.0)[1] == S.CANVAS_H


def test_a_matte_with_a_channel_axis_works_with_every_fold():
    """The person matte returns (h, w, 1); the fold's centroid read it as
    a 2-D plane and the frame failed."""
    for fold in FOLDS:
        m = _mode(sd_fold_idx=FOLDS.index(fold))
        m.mat = _FixedMatte(_figure_mask()[..., None])
        out = m.step(_still_frame(), None, DT)
        assert out.shape == (RES[1], RES[0], 3)


def test_booting_on_paper_starts_on_paper_and_later_flips_fade(tmp_path):
    """A look that lands before the first frame is the starting state, not
    a flip: booting on `paper` shows paper from the first frame. Once the
    mode has drawn, a look with the other paper fades as usual."""
    from dtouch.shell import Host
    from test_shell import SyntheticSource
    host = Host(SandMode(matte="motion"), source=SyntheticSource(), res=(192, 108),
                show=False, preset="paper", max_frames=1,
                presets_path=str(tmp_path / "p.json"),
                state_path=str(tmp_path / "s.json"))
    _, out = host.run()
    m = host.mode
    assert m.paper_on is True
    assert m.paper_amt == 1.0
    m.start(host)
    m.step(_still_frame(), None, DT)
    host._apply_look("white sand", SandMode.BUILTIN["white sand"])
    lums = [_lum(m.step(_still_frame(), None, DT)) for _ in range(12)]
    assert max(abs(b - a) for a, b in zip(lums, lums[1:])) < 0.1
    assert lums[-1] < 0.3
    m.stop()


# ----- 7. a real Chladni plate ---------------------------------------------
#
# Round 2: the owner asked for the outer pattern to read as the music sand
# figures it comes from. The plate is now a real Chladni plate: classic
# square-plate (or round-plate Bessel) standing waves, sand that leaves
# the antinodes and comes to rest on the nodal lines, a figure chosen by
# the music's pitch and drawn sharper the louder it is.

def _share_on_lines(d, a, width=0.08):
    """The share of all the sand that lies on the figure's nodal lines."""
    return float(d[a < width].sum(dtype=np.float64) / d.sum(dtype=np.float64))


def _ring(f, frames, pair, drive=1.0, plate="square"):
    for _ in range(frames):
        f.step(DT, drive=drive, pair=pair, plate=plate)


@pytest.mark.parametrize("plate", S.PLATES)
def test_a_ringing_plate_gathers_the_sand_onto_its_nodal_lines(plate):
    f = S.SandField()
    pair = S.PAIRS[3]
    a = S.figure(pair, f.w, f.h, plate=plate)
    before = _share_on_lines(f.d, a)
    _ring(f, 150, pair, plate=plate)
    after = _share_on_lines(f.d, a)
    area = float((a < 0.08).mean())
    assert after > 0.6, (before, after, area)
    assert after > 3 * area, (after, area)
    assert after > before + 0.2


@pytest.mark.parametrize("plate", S.PLATES)
def test_the_figure_is_symmetric_about_the_plate_centre(plate):
    f = S.SandField()
    _ring(f, 150, S.PAIRS[4], plate=plate)
    d = cv2.GaussianBlur(f.d, (0, 0), 1.0)
    for flipped in (d[:, ::-1], d[::-1, :]):
        c = float(np.corrcoef(d.ravel(), flipped.ravel())[0, 1])
        assert c > 0.95, c


def test_louder_sound_draws_sharper_lines():
    """Sharpness follows loudness: the same figure, rung harder, holds its
    sand in thinner lines."""
    pair = S.PAIRS[3]
    shares = []
    for drive in (0.35, 1.0):
        f = S.SandField()
        _ring(f, 180, pair, drive=drive)
        a = S.figure(pair, f.w, f.h)
        shares.append(_share_on_lines(f.d, a, width=0.03))
    assert shares[1] > shares[0] * 1.15, shares


def test_the_figure_follows_pitch():
    """The pitch picks most of the figure and the performer's motion the
    rest: a deep tone rings a simple figure, a bright one a finer one, and
    dancing moves it finer still. (S.centroid is the coarse pitch for a
    source that reports only the three bands.)"""
    assert S.centroid(1.0, 0.0, 0.0) == 0.0
    assert S.centroid(0.0, 0.0, 1.0) == 1.0
    assert 0.3 < S.centroid(0.5, 0.5, 0.5) < 0.7
    assert S.centroid(0.0, 0.0, 0.0) == 0.5
    rung = lambda e, p: S.PAIRS.index(S.pick_pair(e, p))
    assert rung(0.0, 1.0) - rung(0.0, 0.0) >= 4       # pitch alone
    assert rung(1.0, 0.5) - rung(0.0, 0.5) >= 2       # motion alone
    assert rung(0.0, 0.0) == 0 and rung(1.0, 1.0) == len(S.PAIRS) - 1


def _tone(bass, mid, treble, amp=0.8):
    return {"amp": amp, "bass": bass, "mid": mid, "treble": treble}


def test_a_deep_tone_and_a_bright_tone_ring_different_figures_in_the_mode():
    room = np.full((234, 416, 3), 90, np.uint8)
    deep, bright = _mode(), _mode()
    _run(deep, 120, lambda i: room, audio=_tone(1.0, 0.1, 0.0))
    _run(bright, 120, lambda i: room, audio=_tone(0.0, 0.2, 1.0))
    i_deep = S.PAIRS.index(deep.sand.fade.nxt)
    i_bright = S.PAIRS.index(bright.sand.fade.nxt)
    # nobody moves, so the bright tone reaches the pitch's share of the
    # ladder (SAND["pitch_share"]); dancing would take it the rest of the way
    assert i_deep <= 1 and i_bright >= 4, (i_deep, i_bright)


def test_the_figure_does_not_chatter_on_a_boundary():
    """An input that wavers on the line between two figures keeps one."""
    lad = S.Ladder()
    edge = 3.5 / (len(S.PAIRS) - 1)
    for i in range(60):
        lad.step(edge, DT)
    picks = [lad.step(edge + 0.03 * math.sin(i * 0.9), DT) for i in range(300)]
    assert len(set(picks)) == 1, set(picks)
    # and a real change still lands
    for i in range(60):
        lad.step(1.0, DT)
    assert lad.i == len(S.PAIRS) - 1


def test_a_steady_tone_holds_one_figure_while_the_grains_dance():
    """A real plate under one tone keeps its figure; only the stray grains
    on the antinodes keep jumping. The sand's figure holds still, the
    picture does not freeze."""
    m = _mode()
    room = np.full((234, 416, 3), 90, np.uint8)
    # from the landing figure the ladder takes two steps down to this
    # tone's figure, each a fade and a hold: give it time to arrive
    _run(m, 30 * 9, lambda i: room, audio=STEADY)
    d0 = m.sand.d.copy()
    frames = _run(m, 30 * 2, lambda i: room, audio=STEADY)
    c = float(np.corrcoef(cv2.GaussianBlur(d0, (0, 0), 2.0).ravel(),
                          cv2.GaussianBlur(m.sand.d, (0, 0), 2.0).ravel())[0, 1])
    assert c > 0.97, c
    assert _mad(frames[0], frames[-1]) > FLOOR


def test_a_change_of_figure_reforms_the_sand_without_a_flash():
    """Deep then bright: the sand leaves the old lines and gathers on the
    new ones, and mean luma never jumps."""
    m = _mode()
    room = np.full((234, 416, 3), 90, np.uint8)
    frames = _run(m, 30 * 4, lambda i: room, audio=_tone(1.0, 0.1, 0.0))
    old = m.sand.fade.nxt
    frames += _run(m, 30 * 6, lambda i: room, audio=_tone(0.0, 0.2, 1.0))
    new = m.sand.fade.nxt
    assert new != old
    lums = [_lum(f) for f in frames]
    assert max(abs(b - a) for a, b in zip(lums, lums[1:])) < 0.02
    a_new = S.figure(new, m.sand.w, m.sand.h, origin=m.sand.origin)
    assert _share_on_lines(m.sand.d, a_new) > 0.5


def test_the_round_plate_is_a_look_and_a_knob():
    spec_attrs = [getattr(w, "attr", None) for s in SandMode().panel_spec()
                  for w in getattr(s, "widgets", getattr(s, "items", []))]
    assert "sd_plate_idx" in spec_attrs, spec_attrs
    assert SandMode.DEFAULTS["plate"] == "square"
    assert any(look.get("plate") == "round" for look in SandMode.BUILTIN.values())
    assert "gold fold" not in SandMode.BUILTIN


# ----- round 3: live music, the far field, the round plate -----------------
#
# The review fed a real song through the real mic code: the three bands are
# each auto-gained against their own peak, so a full mix sat at one coarse
# centroid and the figure never moved. The audio now reports a real
# spectral centroid, and Sand reads it against the range the music has used.

def _song(seconds, melody, sr=44100, seed=3):
    """A small synthetic song: kick on the beat, snare on two and four,
    noise hats on the off-beat, a two-note bass line and a melody (a
    harmonic tone) at `melody(t)` Hz."""
    rng = np.random.default_rng(seed)
    n = int(seconds * sr)
    t = np.arange(n) / sr
    sig = np.zeros(n)
    beat = 0.5
    for k in range(int(seconds / beat) + 1):
        t0 = k * beat
        on = t >= t0
        sig += 0.8 * np.exp(-np.maximum(t - t0, 0) * 18) * on * np.sin(2 * np.pi * 55 * t)
        h0 = t0 + beat / 2
        sig += (0.15 * np.exp(-np.maximum(t - h0, 0) * 60) * (t >= h0)
                * rng.standard_normal(n))
        if k % 2:
            sig += 0.3 * np.exp(-np.maximum(t - t0, 0) * 25) * on * rng.standard_normal(n)
    ph = 2 * np.pi * np.cumsum(melody(t)) / sr
    sig += 0.35 * (np.sin(ph) + 0.4 * np.sin(2 * ph) + 0.2 * np.sin(3 * ph))
    bass = np.where((t % 2) < 1, 82.4, 110.0)
    sig += 0.3 * np.sin(2 * np.pi * np.cumsum(bass) / sr)
    return (sig / np.abs(sig).max() * 0.8).astype(np.float32), sr


def _play_through_the_mic(m, sig, sr, scene, block=1024):
    """Step the mode at 30 fps on the levels of a real LiveMic fed `sig`
    through its own callback (no device): what the shell hands a mode.
    Returns the figure asked for each frame."""
    from dtouch.audio import LiveMic
    mic = LiveMic(sr=sr, block=block)
    fed, asked = 0, []
    for i in range(int(len(sig) / sr * 30)):
        upto = int((i + 1) * sr / 30)
        while fed + block <= upto:
            mic._callback(sig[fed:fed + block].reshape(-1, 1), block, None, None)
            fed += block
        m.step(scene(i), mic.levels(), DT)
        asked.append(m.sand.fade.nxt)
    return asked


def test_a_rising_melody_over_drums_walks_the_figures_through_the_real_mic():
    """A melody climbing three octaves over a steady beat, through the
    real mic's levels, with nobody moving: the figure follows the pitch
    through at least three figures in 20 s, finer as it climbs."""
    sig, sr = _song(20.0, lambda t: 220.0 * 2.0 ** (3.0 * t / 20.0))
    m = _mode()
    room = np.full((234, 416, 3), 90, np.uint8)
    asked = _play_through_the_mic(m, sig, sr, lambda i: room)
    rungs = [S.PAIRS.index(p) for p in asked]
    assert len(set(rungs)) >= 3, sorted(set(rungs))
    assert np.mean(rungs[-150:]) > np.mean(rungs[90:240]) + 1, rungs[::30]


def test_with_sound_on_the_performer_still_changes_the_figure():
    """One steady song: standing still and dancing hard ring different
    figures, so turning Sound react on does not take the figure away from
    the body."""
    sig, sr = _song(8.0, lambda t: 440.0 + 0.0 * t)
    still, dancing = _mode(), _mode()
    room = np.full((234, 416, 3), 90, np.uint8)
    a = _play_through_the_mic(still, sig, sr, lambda i: room)
    b = _play_through_the_mic(dancing, sig, sr, lambda i: _dot_frame(i, True))
    ra = np.mean([S.PAIRS.index(p) for p in a[-60:]])
    rb = np.mean([S.PAIRS.index(p) for p in b[-60:]])
    assert rb >= ra + 2, (ra, rb)


def test_the_pitch_range_spreads_a_narrow_song_and_holds_one_note():
    """Real mixes move their centroid only a little between sections: the
    range spreads that over the ladder. One held note sits in the middle,
    and a quiet moment holds the place. A long section drifts back toward
    the middle over about SAND["pitch_memory"] s, so the next change still
    has somewhere to go."""
    pr = S.PitchRange()
    for _ in range(30 * 8):
        held = pr.step(0.40, 0.5, DT)
    assert abs(held - 0.5) < 0.05
    chorus = [pr.step(0.46, 0.5, DT) for _ in range(30 * 6)]   # brighter
    breakdown = [pr.step(0.36, 0.5, DT) for _ in range(30 * 4)]  # darker
    assert max(chorus) > 0.75 and np.mean(chorus) > 0.65, (max(chorus), np.mean(chorus))
    assert max(breakdown[30:]) < 0.2, breakdown[30:][:5]
    assert chorus[-1] < max(chorus)           # it drifts back, slowly
    assert pr.step(0.9, 0.0, DT) == breakdown[-1]   # silence holds


def test_far_from_the_performer_the_sand_moves_on_to_the_new_figure():
    """The plate used to ring only in a disc about the performer, so the
    far side kept soft, half-formed remnants of earlier figures. Now the
    whole plate rings weakly whenever any of it rings: change the figure
    while a small body moves at one side, and within 6 s the sand on the
    far side lies on the new figure's lines, not the old one's."""
    old, new = S.PAIRS[2], S.PAIRS[5]
    f = S.SandField()
    m = _blob(0.75, 0.5, area=0.03)
    level, drive = S.motion_drive(m * 0.1, m)
    assert 0.3 < level < 1.0                  # a moderate dance, not a storm
    for _ in range(30 * 4):
        f.step(DT, drive=drive, pair=old, matte=m)
    for _ in range(30 * 6):
        f.step(DT, drive=drive, pair=new, matte=m)
    far = np.zeros((f.h, f.w), bool)
    far[:, : f.w // 3] = True                 # the third of the frame away
    d = cv2.GaussianBlur(f.d, (0, 0), 1.0)[far]
    on_old = -np.corrcoef(d, S.figure(old, f.w, f.h, f.origin)[far])[0, 1]
    on_new = -np.corrcoef(d, S.figure(new, f.w, f.h, f.origin)[far])[0, 1]
    assert on_new > 0.4 and on_new > on_old + 0.2, (on_old, on_new)


def test_the_round_plate_rings_its_own_figures():
    """Rung on the round plate, the sand lies on the round figure's nodal
    rings and spokes, clearly more than on the square figure of the same
    rung."""
    for rung in range(len(S.PAIRS)):
        f = S.SandField()
        pair = S.PAIRS[rung]
        _ring(f, 150, pair, plate="round")
        d = cv2.GaussianBlur(f.d, (0, 0), 1.0).ravel()
        n, k = S.ROUND[rung]
        on_round = -np.corrcoef(d, S.round_figure(n, k, f.w, f.h).ravel())[0, 1]
        on_square = -np.corrcoef(d, S.chladni(pair[0], pair[1], f.w, f.h).ravel())[0, 1]
        assert on_round > 0.3 and on_round > on_square + 0.2, (rung, on_round, on_square)


def test_every_rung_has_a_form_and_a_round_figure_and_the_forms_alternate():
    """The ladder's tables agree: each square figure has its form, each
    rung its round figure, and neighbours alternate form so a change of
    figure moves the strongest lines."""
    assert set(S.FORMS) == set(S.PAIRS)
    assert len(S.ROUND) == len(S.PAIRS)
    forms = [S.FORMS[p] for p in S.PAIRS]
    assert all(a == -b for a, b in zip(forms, forms[1:])), forms


# ----- round 3: fine sand ----------------------------------------------------
#
# The owner asked for sand of a higher fidelity: finer grains. The density
# now runs on a finer grid with the same physics (the constants are tuned at
# BASE_H rows; a finer grid takes more, smaller substeps), each grain is
# one pixel at 1080p by default, a dense pile still shows its grains, and
# the Grain knob runs from that fine sand to coarse gravel.

def _sand_inside(f, mask):
    m = cv2.resize(mask, (f.w, f.h), interpolation=cv2.INTER_AREA) > 0.5
    return float(f.d[m].sum(dtype=np.float64) / f.d.sum(dtype=np.float64))


def _coarse(d, size=(320, 180)):
    return cv2.resize(d, size, interpolation=cv2.INTER_AREA)


def test_the_sand_moves_the_same_on_a_finer_grid():
    """The same still body, the same ringing plate, the same pinch: on a
    grid twice as fine the sand gathers as fast and in the same places."""
    mask = _figure_mask(208, 117)
    got = {}
    for grid in ((320, 180), (640, 360)):
        body, plate, pinch = S.SandField(grid), S.SandField(grid), S.SandField(grid)
        hv = S.hand_field(_hands_at(0.3, 0.5, 1.0), pinch.w, pinch.h)
        for _ in range(60):
            body.step(DT, charge=mask, matte=mask, energy=mask * 0.0)
            plate.step(DT, drive=1.0, pair=S.PAIRS[3])
            pinch.step(DT, hands_v=hv)
        got[grid] = (body, plate, pinch)
    (b1, p1, h1), (b2, p2, h2) = got[(320, 180)], got[(640, 360)]
    inside1, inside2 = _sand_inside(b1, mask), _sand_inside(b2, mask)
    assert abs(inside2 - inside1) < 0.15 * inside1, (inside1, inside2)
    for a, b in ((b1, b2), (p1, p2), (h1, h2)):
        c = float(np.corrcoef(cv2.GaussianBlur(a.d, (0, 0), 2.0).ravel(),
                              cv2.GaussianBlur(_coarse(b.d), (0, 0), 2.0).ravel())[0, 1])
        assert c > 0.9, c
    fig = S.figure(S.PAIRS[3], 320, 180)
    on1 = _share_on_lines(p1.d, fig)
    on2 = _share_on_lines(_coarse(p2.d), fig)
    assert on2 > 0.6 and on2 > on1 - 0.1, (on1, on2)
    assert abs(b2.total() - 640 * 360) / (640 * 360) < 1e-3


def test_fine_sand_is_the_default():
    """The density runs at 640x360 or finer, and the landing look draws a
    grain per pixel at 720p and at 1080p."""
    assert S.SAND["grid"][1] >= 360
    assert SandMode().grid == tuple(S.SAND["grid"])
    assert SandMode.BUILTIN["white sand"]["grain"] == 1.0
    for res in ((1280, 720), (1920, 1080)):
        assert S.canvas_size(res, 1.0) == res
    # Grain is in output pixels; past 1080 rows the canvas stops growing
    assert S.canvas_size((1920, 1080), 4.0) == (480, 270)
    assert S.canvas_size((1280, 720), 4.0) == (320, 180)
    assert S.canvas_size((3840, 2160), 4.0) == (480, 270)


def _grain_spec():
    for s in SandMode().panel_spec():
        for w in getattr(s, "widgets", getattr(s, "items", [])):
            if getattr(w, "attr", None) == "sd_grain":
                return w
    raise AssertionError("no Grain slider")


def _mean_grain_area(pic, ground):
    lit = (np.abs(pic.astype(np.int16) - np.array(ground, np.int16)).max(axis=2)
           > 40).astype(np.uint8)
    n, _, stats, _ = cv2.connectedComponentsWithStats(lit, connectivity=4)
    return float(stats[1:, cv2.CC_STAT_AREA].mean())


def test_the_grain_knob_runs_from_fine_sand_to_gravel():
    """At 1080p the finest grain is a single pixel and the coarsest is a
    pebble of about 8 pixels across; the size grows all the way."""
    spec = _grain_spec()
    assert spec.lo == 1.0 and spec.hi >= 8.0
    d = np.full((360, 640), 1.0, np.float32)
    ground = (6, 6, 8)
    sizes = [_mean_grain_area(S.render(d, (1920, 1080), grain=g, ground=ground),
                              ground) for g in (1.0, 2.0, 4.0, spec.hi)]
    assert sizes[0] < 3.0, sizes
    assert all(b > a for a, b in zip(sizes, sizes[1:])), sizes
    assert sizes[-1] > 25.0, sizes


def test_a_slow_grain_drag_passes_few_canvas_sizes():
    """Each new canvas size builds its planes once: a drag of the knob from
    fine sand to gravel passes one size a quarter pixel, not one a frame."""
    drag = np.linspace(1.0, 8.0, 600)
    sizes = {S.canvas_size((1920, 1080), g) for g in drag}
    assert len(sizes) <= 29, len(sizes)


def test_a_dense_pile_still_shows_its_grains():
    """Where the sand is so deep every pixel holds a grain, the pile is
    still sand, not a flat sheet: the grains differ in brightness, and
    deep gravel shows darker gaps between its front pebbles (the layer
    behind, and the sand between)."""
    d = np.full((360, 640), 40.0, np.float32)
    ground = (6, 6, 8)
    fine = S.render(d, (1920, 1080), grain=1.0, ground=ground)
    lum = cv2.cvtColor(fine, cv2.COLOR_RGB2GRAY)[300:700, 600:1300].astype(np.float32)
    assert lum.std() > 12.0, lum.std()
    gravel = S.render(d, (1920, 1080), grain=8.0, ground=ground)
    glum = cv2.cvtColor(gravel, cv2.COLOR_RGB2GRAY)[300:700, 600:1300]
    gaps = (glum < 0.75 * float(glum.max())).mean()
    assert gaps > 0.1 and glum.std() > 20.0, (gaps, glum.std())


def test_turning_the_grain_knob_never_flashes():
    """Grain is a slider: a step of a quarter of its range never moves mean
    luma by more than a few hundredths, on black or on paper."""
    spec = _grain_spec()
    rng = np.random.default_rng(5)
    d = cv2.GaussianBlur(rng.random((360, 640)).astype(np.float32) * 3.0, (0, 0), 6.0)
    for paper in (0.0, 1.0):
        lums = [_lum(S.render(d, (1920, 1080), grain=g, paper=paper))
                for g in np.linspace(spec.lo, spec.hi, 29)]
        steps = [abs(b - a) for a, b in zip(lums, lums[1:])]
        assert max(steps) < 0.02, (paper, max(steps))
        assert max(lums) - min(lums) < 0.08, (paper, lums)


# The frame's cost, in units of the suite's reference pass (conftest). On a
# quiet machine the reference took 0.35 ms; a step of the default 640x360
# grid took 7.9 ms (22.6x: the flux work is about half of it) and a fine
# grain render at 1080p 2.0 ms (5.6x). The 320x180 grid and its 1.5 grain
# took 2.7 ms and 1.4 ms.
STEP_RATIO = 23.0
RENDER_RATIO = 6.0


def test_a_frame_of_fine_sand_within_budget(perf_reference):
    f = S.SandField()
    mask = _figure_mask(208, 117)
    flow = np.zeros((117, 208, 2), np.float32)
    flow[..., 0] = mask * 0.3
    luma = cv2.resize(_still_frame()[..., 0], (416, 234)).astype(np.float32) / 255.0

    def step():
        f.step(DT, energy=mask * 0.3, charge=mask * 0.5, flow=flow,
               drive=0.6, pair=S.PAIRS[3], ring=0.6, matte=mask, luma=luma)

    for _ in range(3):
        step()
    assert_within(best_ms(step), STEP_RATIO, perf_reference, "sand step 640x360")

    def render():
        S.render(f.d, (1920, 1080), grain=1.0, dance=f.shake, tick=3)

    render()
    # a wider margin: the render is OpenCV work spread over threads, which
    # slows more than the single-threaded reference on a busy machine
    # (11.7x measured at a load average of 15 on 14 cores)
    assert_within(best_ms(render), RENDER_RATIO, perf_reference,
                  "sand render 1080p, grain 1", margin=3.0)


# ----- round 3, second pass: sparkle on the lit side, gravel, cost ----------

def _ridge():
    """A deep pile with sloped flanks: a ridge down the middle of the grid,
    so its left flank faces the light (from the upper left) and its right
    flank faces away."""
    w, h = S.SAND["grid"]
    xx = np.arange(w, dtype=np.float32)[None, :].repeat(h, axis=0)
    return (40.0 + 40.0 * np.exp(-((xx - w / 2.0) / (w / 10.0)) ** 2)).astype(np.float32)


def test_the_lit_flank_of_a_deep_pile_still_shows_its_grains():
    """The side of a deep pile with the most ink (on black the side facing
    the light, on paper the side facing away) is where the colour table
    clips, and it still reads as grains: they differ in brightness and
    under half sit at the clip (full white on black, black on paper)."""
    d = _ridge()
    res = (1920, 1080)
    cx, off = res[0] // 2, res[0] // 10
    for paper, x0, end in ((0.0, cx - off, 254.0), (1.0, cx + off, 1.0)):
        pic = S.render(d, res, grain=1.0, paper=paper)
        lum = cv2.cvtColor(pic, cv2.COLOR_RGB2GRAY).astype(np.float32)
        flank = lum[300:780, x0 - 60:x0 + 60]
        at_end = float((np.abs(flank - end) <= 1.0).mean())
        assert flank.std() > 12.0, (paper, flank.std())
        assert at_end < 0.5, (paper, at_end)


def _cell_rhythm(lum, cells, axis):
    """How strongly the picture repeats once a canvas cell along `axis`
    (0 down the columns, so across x; 1 along the rows, so down y): the
    amplitude of that frequency in the mean profile, against the picture's
    own spread."""
    prof = lum.mean(axis=axis)
    amp = np.abs(np.fft.rfft(prof - prof.mean())) * 2.0 / len(prof)
    return float(amp[cells - 1:cells + 2].max()) / float(lum.std())


def _lattice_peak(lum, cell):
    """How sharply the picture repeats on any lattice, square or diagonal:
    the strongest frequency past half a cell's in its 2D spectrum, against
    the spectrum's 99.9th percentile there."""
    sq = lum[:1024, :1024]
    f = np.fft.fftshift(np.abs(np.fft.fft2(sq - sq.mean())))
    yy, xx = np.mgrid[-512:512, -512:512]
    v = f[np.hypot(yy, xx) > 0.5 * 1024 / cell]
    return float(v.max() / np.percentile(v, 99.9))


@pytest.mark.parametrize("grain", [4.5, 6.25, 8.0])
def test_gravel_does_not_sit_on_a_grid(grain):
    """A pebble is drawn in each canvas cell, but each row of cells slides
    sideways by its own amount and each pebble lies loose in its cell, so
    the gravel lines up in neither columns nor diagonals like a
    dot-matrix. A square lattice with little jitter scores about 0.75 for
    columns and 90 to 150 for its sharpest repeat."""
    res = (1920, 1080)
    cw, ch = S.canvas_size(res, grain)
    for dval in (3.0, 40.0):
        pic = S.render(np.full((360, 640), dval, np.float32), res, grain=grain)
        lum = cv2.cvtColor(pic, cv2.COLOR_RGB2GRAY).astype(np.float32)
        assert _cell_rhythm(lum, cw, 0) < 0.2, (dval, _cell_rhythm(lum, cw, 0))
        assert _cell_rhythm(lum, ch, 1) < 0.5, (dval, _cell_rhythm(lum, ch, 1))
        peak = _lattice_peak(lum, res[1] / float(ch))
        assert peak < 40.0, (dval, peak)


def _gathered_field():
    f = S.SandField()
    mask = _figure_mask()
    for _ in range(90):
        f.step(DT, charge=mask * 0.6, matte=mask, energy=mask * 0.05,
               drive=0.7, pair=S.PAIRS[3], ring=0.6)
    return f.d


def test_gravel_draws_as_much_light_as_fine_sand():
    """The same sand drawn as gravel is about as bright as drawn as fine
    sand, in every tint, so the dune look and a turn of Grain keep their
    light."""
    from dtouch.modes.sand import TINTS
    d = _gathered_field()
    res = (1920, 1080)
    for name, t in TINTS.items():
        fine = _lum(S.render(d, res, grain=1.0, **t))
        for g in (SandMode.BUILTIN["dune"]["grain"], 6.0, S.GRAIN_MAX):
            gravel = _lum(S.render(d, res, grain=g, **t))
            assert 0.95 < gravel / fine < 1.2, (name, g, fine, gravel)


def test_a_grain_drag_builds_each_pebble_plane_once(monkeypatch):
    """Dragging Grain back and forth through the gravel sizes (by hand or
    with the left hand) builds each canvas size's pebble shading once, not
    again on every pass."""
    built = []
    real = S._build_pebbles

    def counting(res, canvas, amount, paper, back=False):
        built.append((tuple(canvas), paper, back))
        return real(res, canvas, amount, paper, back)

    monkeypatch.setattr(S, "_build_pebbles", counting)
    S.pebble_cache_clear()
    res = (1920, 1080)
    d = np.full((360, 640), 2.0, np.float32)
    sweep = list(np.linspace(1.5, S.GRAIN_MAX, 40))
    grains = sweep + sweep[::-1] + sweep
    sizes = {S.canvas_size(res, g) for g in grains
             if S.pebble_amount(res, S.canvas_size(res, g)) > 0.0}
    for g in grains:
        S.render(d, res, grain=g)
    assert len(built) == len(set(built)), len(built) - len(set(built))
    assert {b[0] for b in built if not b[2]} == sizes


# Gravel at 1080p with its pebble shading already built: 0.75 to 1.05 of
# the fine render's time, measured side by side (no colour pass per
# channel), so a little over the fine render's ratio. A rebuild every frame
# (40 ms, two layers) is over 100x.
GRAVEL_RENDER_RATIO = 7.0


@pytest.mark.parametrize("grain", [6.0, S.GRAIN_MAX])
def test_a_frame_of_gravel_within_budget(perf_reference, grain):
    f = S.SandField()
    mask = _figure_mask(208, 117)
    for _ in range(3):
        f.step(DT, energy=mask * 0.3, charge=mask * 0.5, drive=0.6,
               pair=S.PAIRS[3], ring=0.6, matte=mask)

    def render():
        S.render(f.d, (1920, 1080), grain=grain, dance=f.shake, tick=3)

    render()
    # the same wider margin as the fine render, for the same reason
    assert_within(best_ms(render), GRAVEL_RENDER_RATIO, perf_reference,
                  "sand render 1080p, grain %g" % grain, margin=3.0)


# ----- sound leads the plate (the owner, 2026-12-01: "sound should be the
# defining feature of the sand one") -------------------------------------

def test_with_sound_on_the_sound_not_the_dance_drives_the_plate():
    motion = np.array([[1.0, 0.2]], np.float32)
    assert np.allclose(S.sound_drive(motion, None), motion)
    got = S.sound_drive(motion, 0.1)
    assert np.allclose(got, [[S.SAND["sound_motion"], 0.1]])
    assert np.allclose(S.sound_drive(motion, 0.9), [[0.9, 0.9]])


def test_loud_sound_outweighs_the_body():
    assert S.sound_ring(0.6, 0.0) == pytest.approx(0.6)
    assert S.sound_ring(0.6, 1.0) == pytest.approx(0.6 + 0.4 * S.SAND["sound_ring"])
    assert S.sound_ring(0.6, 0.5) < S.sound_ring(0.6, 1.0)


def test_a_beat_kicks_and_steady_sound_does_not():
    k = S.Kick()
    steady = [k.step(0.5, DT) for _ in range(90)]
    assert steady[-1] < 0.01, steady[-1]
    hit = k.step(0.95, DT)
    assert hit > 0.99, hit
    after = [k.step(0.95, DT) for _ in range(int(0.6 / DT))]
    assert after[-1] < 0.15, after[-1]
    assert all(b <= a + 1e-9 for a, b in zip(after, after[1:]))
    quiet = S.Kick()
    assert max(quiet.step(0.0, DT) for _ in range(30)) == 0.0


def test_a_kick_shakes_the_figure_loose_and_sets_grains_dancing():
    def run(kick):
        f = S.SandField(grid=(160, 90))
        for _ in range(60):
            f.step(DT, drive=1.0, ring=1.0)
        before = f.d.std()
        f.step(DT, drive=1.0, ring=1.0, kick=kick)
        return before, f.d.std(), float(f.shake.min())
    b0, a0, s0 = run(0.0)
    b1, a1, s1 = run(1.0)
    assert b0 == pytest.approx(b1)
    assert a1 < a0 - 0.02 * b0, (a0, a1)
    assert s1 >= S.SAND["kick_dance"] - 1e-6 and s0 < s1


def test_with_sound_on_a_beat_reaches_the_sand_in_the_mode():
    room = np.full((234, 416, 3), 90, np.uint8)
    m = _mode()
    _run(m, 60, lambda i: room, audio={"amp": 0.2, "bass": 0.2, "mid": 0.2, "treble": 0.2})
    _run(m, 1, lambda i: room, audio={"amp": 0.95, "bass": 0.9, "mid": 0.5, "treble": 0.3})
    assert m.kick.k > 0.9
    _run(m, 1, lambda i: room, audio=None)
    assert m.kick.k == 0.0


def test_on_paper_the_grains_are_big_enough_to_read():
    assert S.paper_grain(1.0, 0.0) == 1.0
    assert S.paper_grain(1.0, 1.0) == S.SAND["paper_grain"] > 1.0
    assert S.paper_grain(1.0, 0.5) == pytest.approx(1.0 + 0.5 * (S.SAND["paper_grain"] - 1.0))
    assert S.paper_grain(3.0, 1.0) == 3.0


def test_a_hard_kick_turns_the_figure_over_for_a_moment():
    f = S.SandField(grid=(160, 90))
    f.step(DT, drive=1.0, ring=1.0)
    calm = f.V.copy()
    f.step(DT, drive=1.0, ring=1.0, kick=1.0)
    # past kick_lift 1 the lines push the sand away instead of gathering it
    assert S.SAND["kick_lift"] > 1.0
    assert np.corrcoef(calm.ravel(), f.V.ravel())[0, 1] < -0.5


@pytest.mark.parametrize("paper", [False, True])
def test_a_driving_beat_never_flashes(paper):
    """Hard hits twice a second over a quiet bed: the sand bursts off its
    lines on every beat, and mean luma still moves under 0.1 a frame."""
    m = _mode(sd_paper=paper)
    m.paper_on, m.paper_amt = paper, 1.0 if paper else 0.0

    def beat(i):
        hit = i % 15 < 3
        return {"amp": 0.95 if hit else 0.25, "bass": 0.9 if hit else 0.2, "mid": 0.4, "treble": 0.3}
    frames = _run(m, 180, lambda i: _dot_frame(i, True), audio=beat)
    lums = [_lum(f) for f in frames]
    assert max(abs(b - a) for a, b in zip(lums, lums[1:])) < 0.1
    # the beats really move the picture
    assert _mad(frames[-15], frames[-12]) > FLOOR
