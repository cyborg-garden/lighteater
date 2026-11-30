"""Chrome: the performer poured as liquid metal (dtouch/modes/chrome.py).

The brief's acceptance checks, each against the real GLSL unit stepped by
the mode (GPU tests skip where no GL context can be made):

1. legibility: the lit picture follows the performer (correlation with the
   body above 0.6 at the default look);
2. motion is perceptible at Melt 0.3, and moving input differs clearly from
   still input;
3. the picture never settles on a still performer (the light drifts), but it
   stays calm (tiny frame-to-frame change), and an empty room is black;
4. the pre-blur holds on a noisy webcam (no foil crumble, no flicker);
5. flash: a performer stepping in, a camera exposure jump, a Fold change, a
   look change and a fast dance never change mean luminance by 10% in a
   frame, and a held Y takes the shared budget.

Plus the CPU maths (dtouch.chrome), the tables, the shared-unit lint and the
mode's wiring.
"""
import json
import math
import os
import re
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from dtouch import chrome as C
from dtouch import chrome_looks
from dtouch.chrome_gl import CHROME_DIR, ChromeGLUnavailable
from dtouch.menu import registry_cards
from dtouch.modes import REGISTRY, mode_by_id
from dtouch.modes.chrome import MATTES, ChromeMode
from dtouch.shell import AUTO_RELEASE_KEYS, Host

from test_physarum_gl import _lint_es300
from test_shell import SyntheticSource

RES = (192, 108)
FLOOR = 0.75          # tests/test_perceptibility.py's floor, uint8 mean-abs-diff
FPS = 30
DT = 1.0 / FPS
SHADERS = ("quad.vert", "height.frag", "grow.frag", "fold.frag", "shade.frag")


# ----- the synthetic performer ----------------------------------------------

def body(w=320, h=180, cx=0.5, arm=0.0, lift=0.0, bright=200, bg=18):
    """A bright figure on a dark room: head, torso, two arms and two legs.
    `arm` swings the right arm (radians), `cx` moves the whole body, `lift`
    raises it. Returns (frame_bgr, mask float 0..1)."""
    m = np.zeros((h, w), np.uint8)
    x0, y0 = int(cx * w), int((0.5 - lift) * h)
    s = h / 180.0
    cv2.circle(m, (x0, y0 - int(52 * s)), int(13 * s), 255, -1)
    cv2.ellipse(m, (x0, y0), (int(20 * s), int(36 * s)), 0, 0, 360, 255, -1)
    sh_l, sh_r = (x0 - int(18 * s), y0 - int(28 * s)), (x0 + int(18 * s), y0 - int(28 * s))
    cv2.line(m, sh_l, (sh_l[0] - int(30 * s), sh_l[1] + int(30 * s)), 255, int(9 * s))
    a = -0.8 + arm
    end = (int(sh_r[0] + 40 * s * math.cos(a)), int(sh_r[1] + 40 * s * math.sin(a)))
    cv2.line(m, sh_r, end, 255, int(9 * s))
    for dx in (-10, 10):
        cv2.line(m, (x0 + int(dx * s), y0 + int(30 * s)),
                 (x0 + int(dx * 2 * s), y0 + int(80 * s)), 255, int(11 * s))
    mask = m.astype(np.float32) / 255.0
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    shade = 0.8 + 0.2 * np.sin(xx / 9.0) * np.cos(yy / 11.0)
    img = bg + (bright * shade - bg) * mask
    frame = cv2.cvtColor(np.clip(img, 0, 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)
    return frame, mask


def _host(res=RES):
    toasts = SimpleNamespace(flash=lambda *a, **k: None, hint=lambda *a, **k: None)
    return SimpleNamespace(ui=SimpleNamespace(), res=res, hud=SimpleNamespace(toasts=toasts))


def _mode(look=C.SAFE_LOOK, res=RES, **ui):
    """A started chrome mode on the luma matte (deterministic: the
    synthetic room is dark and the body bright), its UI on `look`."""
    host = _host(res)
    m = ChromeMode(matte="luma")
    try:
        m.start(host)
    except RuntimeError as e:
        pytest.skip("no GL context available (CI): %s" % e)
    m.configure_ui(host.ui)
    cfg = C.LOOKS[look]
    host.ui.cr_melt, host.ui.cr_sheen, host.ui.cr_void = cfg["melt"], cfg["sheen"], cfg["void"]
    host.ui.cr_fold_idx = C.FOLD_LABELS.index(cfg["fold"])
    host.ui.cr_metal_idx = C.METAL_NAMES.index(cfg["metal"])
    host.ui.cr_grow = cfg["grow"]
    for k, v in ui.items():
        setattr(host.ui, k, v)
    return m


def _run(m, frames):
    """Step the mode over an iterable of BGR frames; float32 outputs."""
    try:
        return [m.step(f, None, DT).astype(np.float32) for f in frames]
    finally:
        pass


def _lum(rgb):
    return (rgb[..., 0] * 0.2126 + rgb[..., 1] * 0.7152 + rgb[..., 2] * 0.0722) / 255.0


def _mad(a, b):
    return float(np.abs(a - b).mean())


GROW_LOOKS = sorted(k for k, v in C.LOOKS.items() if v["grow"] > 0)


def _still(n, **kw):
    f, _ = body(**kw)
    return [f] * n


def _waving(n, speed=6.0, **kw):
    return [body(arm=0.9 * math.sin(speed * i * DT), **kw)[0] for i in range(n)]


# ----- the CPU maths ---------------------------------------------------------

def test_melt_curve_is_perceptual_and_bass_loosens():
    tight, low, runny = C.melt_params(0.0), C.melt_params(0.3), C.melt_params(1.0)
    # the bottom third of the slider already does more than half the work
    assert (low["keep"] - tight["keep"]) > 0.5 * (runny["keep"] - tight["keep"])
    assert tight["slide"] == 0.0 < low["slide"] < runny["slide"]
    assert C.melt_params(0.3, bass=1.0)["keep"] > low["keep"]
    assert C.melt_params(5.0) == C.melt_params(1.0)


def test_fold_change_is_a_fade_never_a_cut():
    w = (0.0, 1.0, 0.0)
    seen = [w]
    for _ in range(40):
        w = C.fold_weights_step(w, 4, DT)
        seen.append(w)
        assert abs(sum(w) - 1.0) < 1e-9
    steps = [abs(b[2] - a[2]) for a, b in zip(seen, seen[1:])]
    # at least a third of a second from one fold to the next
    assert max(steps) <= DT / 0.3 + 1e-9
    assert seen[-1] == (0.0, 0.0, 1.0)


def test_seam_follows_the_performer_slowly_and_holds_on_an_empty_room():
    seam = (0.5, 0.5)
    seam = C.seam_step(seam, (0.9, 0.5, 0.2), DT)
    assert 0.5 < seam[0] < 0.55
    for _ in range(int(3 / DT)):
        seam = C.seam_step(seam, (0.9, 0.5, 0.2), DT)
    assert abs(seam[0] - 0.9) < 0.01
    assert C.seam_step(seam, None, DT) == seam


def test_centroid_of_a_matte():
    m = np.zeros((20, 40), np.float32)
    m[:, 30:] = 1.0
    cx, cy, mass = C.matte_centroid(m)
    assert abs(cx - 35 / 40) < 1e-6 and abs(cy - 0.5) < 1e-6 and mass == 0.25
    assert C.matte_centroid(np.zeros((8, 8), np.float32)) is None


def test_exposure_is_slow_and_bounded():
    e = 1.0
    e1 = C.expo_step(e, 0.05, DT)
    assert 1.0 < e1 < 1.05
    for _ in range(600):
        e = C.expo_step(e, 0.01, DT)
    assert e <= C.CHROME["expo_hi"] + 1e-9
    assert C.expo_step(1.2, None, DT) == 1.2


def test_body_source_is_zero_off_the_body_and_follows_the_matte():
    f, mask = body()
    luma = cv2.cvtColor(f, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
    src = C.body_source(luma, mask, 2.0)
    assert src.shape == (C.SIM_H, C.SIM_W)
    small = cv2.resize(mask, (C.SIM_W, C.SIM_H))
    assert src[small > 0.9].mean() > 0.5
    assert src[cv2.dilate(small, np.ones((15, 15))) < 0.01].max() < 1e-3


# ----- tables, the shared unit, wiring --------------------------------------

def test_looks_sit_inside_the_knobs_and_land_on_the_safe_look():
    assert ChromeMode().safe_look() == C.SAFE_LOOK in ChromeMode.BUILTIN
    assert 2 <= len(C.LOOKS) <= 6
    for name, look in C.LOOKS.items():
        for k in ("melt", "sheen", "void", "grow"):
            assert 0.0 <= look[k] <= 1.0, (name, k)
        assert look["fold"] in C.FOLD_LABELS and look["metal"] in C.METALS
    # the first round's looks keep their values, and grow nothing
    assert C.LOOKS["moth"] == dict(melt=0.4, sheen=0.35, fold="2", void=0.25,
                                   metal="ember", grow=0.0)
    assert C.LOOKS["mercury"] == dict(melt=0.2, sheen=0.1, fold="off", void=0.2,
                                      metal="silver", grow=0.0)
    assert C.LOOKS["slick"] == dict(melt=0.65, sheen=0.8, fold="4", void=0.3,
                                    metal="slick", grow=0.0)
    assert C.LOOKS["gilt"] == dict(melt=0.5, sheen=0.3, fold="off", void=0.35,
                                   metal="gold", grow=0.0)
    assert GROW_LOOKS, "at least one look grows"


def test_chrome_lands_on_thorn_and_keeps_the_other_looks():
    """Thorn, the grown spines, is where Chrome lands: first in the looks
    (bank slot 1 and the autopilot's list), the safe look, and the knobs a
    fresh mode starts on. Moth and the rest stay one pick away."""
    assert C.SAFE_LOOK == "thorn" == next(iter(C.LOOKS))
    assert ChromeMode().safe_look() == "thorn" == next(iter(ChromeMode.BUILTIN))
    assert ChromeMode.DEFAULTS == C.LOOKS["thorn"]
    ui = ChromeMode._UI_DEFAULTS
    assert ui["cr_grow"] == C.LOOKS["thorn"]["grow"] > 0
    assert ui["cr_melt"] == C.LOOKS["thorn"]["melt"]
    assert {"moth", "mercury", "slick", "gilt", "tendril"} <= set(ChromeMode.BUILTIN)
    assert C.LOOKS["thorn"] == dict(melt=0.2, sheen=0.35, fold="2", void=0.25,
                                    metal="ember", grow=0.8)


def test_the_stage_tile_shows_the_look_chrome_lands_on():
    words = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                         "dtouch", "gui_static", "skins", "stage", "words.js")
    with open(words, encoding="utf-8") as fh:
        src = fh.read()
    still = re.search(r"chrome:\s*\{[^}]*still:\s*'([^']+)'", src)
    assert still and still.group(1) == C.SAFE_LOOK


def test_chrome_json_matches_the_tables():
    with open(chrome_looks.CHROME_JSON_PATH, encoding="utf-8") as fh:
        assert fh.read() == chrome_looks.dumps(), \
            "run: python -m dtouch.chrome_looks"
    assert json.loads(chrome_looks.dumps())["chrome"]["safeLook"] == C.SAFE_LOOK


@pytest.mark.parametrize("name", SHADERS)
def test_shaders_stay_inside_the_shared_subset(name):
    with open("%s/%s" % (CHROME_DIR, name), encoding="utf-8") as fh:
        body_src = fh.read()
    assert "browser-shared: dtouch/shaders/chrome" in body_src
    assert "#version" not in body_src and "precision " not in body_src
    assert "—" not in body_src
    code = _lint_es300(name, body_src)
    # smoothstep with edge0 >= edge1 is undefined in GLSL 3.30 and ES 3.00:
    # write a falling ramp as 1.0 - smoothstep(lo, hi, x)
    for m in re.finditer(r"smoothstep\(\s*(-?[\d.]+)\s*,\s*(-?[\d.]+)\s*,", code):
        assert float(m.group(1)) < float(m.group(2)), \
            "%s: %s has reversed edges" % (name, m.group(0))


def test_shader_readme_lists_every_uniform():
    """The README's uniform lists are the browser page's contract: each one
    names every uniform its file declares."""
    with open("%s/README.md" % CHROME_DIR, encoding="utf-8") as fh:
        readme = fh.read()
    for name in ("height.frag", "grow.frag", "fold.frag", "shade.frag"):
        with open("%s/%s" % (CHROME_DIR, name), encoding="utf-8") as fh:
            declared = set(re.findall(r"^uniform \w+ (u_\w+);", fh.read(), re.M))
        line = re.search(r"`%s`: (.*?)\n\n" % re.escape(name), readme, re.S).group(1)
        listed = set(re.findall(r"`(u_\w+)`", line))
        assert declared <= listed, (name, sorted(declared - listed))


def test_registered_on_a_free_key():
    assert ChromeMode in REGISTRY and mode_by_id("chrome") is ChromeMode
    assert ChromeMode.key == "u"
    keys = [getattr(m, "key", m.id[:1]) for m in REGISTRY]
    assert len(keys) == len(set(keys))
    assert ord("u") in AUTO_RELEASE_KEYS
    assert any(c.id == "chrome" and c.key == "u" for c in registry_cards())


def test_start_stop_idempotent_and_headless():
    m = _mode()
    out = m.step(body()[0], None, DT)
    assert out.shape == (RES[1], RES[0], 3) and out.dtype == np.uint8
    m.stop()
    m.stop()
    m.start(m.host)
    m.step(body()[0], None, DT)
    m.stop()


def test_boots_through_the_shell_and_y_steps_the_fold(tmp_path):
    host = Host(ChromeMode(matte="luma"), source=SyntheticSource(), res=RES,
                show=False, preset=None, max_frames=3,
                presets_path=str(tmp_path / "p.json"), state_path=str(tmp_path / "s.json"))
    host.run()
    try:
        if host.mode.gl is None and host.mode.host is None:
            pytest.skip("no GL context available (CI)")
        host._wire_keys()
        cmd = host.reg.get("chrome.fold")
        assert cmd is not None and cmd.key == "y"
        assert getattr(cmd.run, "_scene_gated", False)
        # Chrome's keys are free of every key the shell itself binds
        shell_keys = {c.key for c in host.reg.commands() if c.key
                      and not c.name.startswith(("mode.", "chrome."))}
        assert shell_keys, "the shell bound no keys"
        assert not {ChromeMode.key, "y"} & shell_keys, shell_keys
        assert host.reg.get("mode.chrome").key == ChromeMode.key
    finally:
        host.mode.stop()


# ----- the acceptance checks (GPU) ------------------------------------------

def test_legibility_the_metal_is_the_performer():
    """Acceptance 1: at the default look the lit picture correlates with the
    body above 0.6. The body stands at the frame's centre (a 2-fold mirror of
    a centred body is the body)."""
    m = _mode()
    try:
        frames = _run(m, _still(45))
    finally:
        m.stop()
    _, mask = body()
    mask = cv2.resize(mask, RES)
    lit = (_lum(frames[-1]) > 3.0 / 255).astype(np.float32)
    r = np.corrcoef(lit.ravel(), mask.ravel())[0, 1]
    assert r > 0.6, r


def test_legibility_with_the_fold_off_off_centre():
    m = _mode(cr_fold_idx=0)
    try:
        frames = _run(m, _still(45, cx=0.3, arm=0.6))
    finally:
        m.stop()
    _, mask = body(cx=0.3, arm=0.6)
    lit = (_lum(frames[-1]) > 3.0 / 255).astype(np.float32)
    r = np.corrcoef(lit.ravel(), cv2.resize(mask, RES).ravel())[0, 1]
    assert r > 0.6, r


def test_an_empty_room_is_black():
    """No performer, nothing moves: the owner's 'moves by itself in an empty
    room' rejection."""
    rng = np.random.default_rng(3)
    room = [np.clip(18 + rng.normal(0, 3, (180, 320, 3)), 0, 255).astype(np.uint8)
            for _ in range(60)]
    m = _mode()
    try:
        frames = _run(m, room)
    finally:
        m.stop()
    assert max(float(f.max()) for f in frames[-30:]) <= 2.0
    assert max(_mad(a, b) for a, b in zip(frames[-30:], frames[-29:])) < 0.05


def _room(rng, bright=1.0):
    """An empty room with something in it for a camera matte to mistake
    for a performer: a textured wall, a lamp and a caption, with sensor
    noise. `bright` scales it (the lights coming on)."""
    yy, xx = np.mgrid[0:180, 0:320].astype(np.float32)
    wall = 40 + 18 * np.sin(xx / 7.0) * np.cos(yy / 5.0) + 10 * np.sin(xx / 23.0)
    cv2.circle(wall, (250, 50), 18, 235, -1)
    cv2.putText(wall, "LIGHT EATER", (30, 150), cv2.FONT_HERSHEY_SIMPLEX, 1.0, 200, 2)
    f = wall[..., None] * bright + rng.normal(0, 4, (180, 320, 3))
    return np.clip(f, 0, 255).astype(np.uint8)


def _camera_mode(kind, **ui):
    """_mode on a camera matte (auto or motion) instead of luma."""
    m = _mode(**ui)
    m.host.ui.cr_matte_idx = MATTES.index(kind)
    m._sync_matte()
    assert m.matte_kind == kind
    return m


@pytest.mark.parametrize("kind", ["auto", "motion"])
def test_an_empty_textured_room_stays_black_on_a_camera_matte(kind):
    """A lamp and a caption are salient but never move: with the auto
    matte they used to stand in the room as small blobs of metal."""
    rng = np.random.default_rng(2)
    m = _camera_mode(kind)
    try:
        frames = _run(m, [_room(rng) for _ in range(90)])
    finally:
        m.stop()
    assert max(float(f.max()) for f in frames[-30:]) <= 2.0


@pytest.mark.parametrize("kind", ["auto", "motion"])
def test_the_lights_coming_on_do_not_fill_the_room_with_metal(kind):
    """The whole picture changing at once is the light, not a performer:
    the motion matte learns the room again instead of pouring metal over
    four fifths of the frame."""
    rng = np.random.default_rng(2)
    m = _camera_mode(kind)
    try:
        frames = _run(m, [_room(rng) for _ in range(60)]
                      + [_room(rng, bright=1.7) for _ in range(60)])
    finally:
        m.stop()
    lit = max(float((_lum(f) > 8 / 255).mean()) for f in frames[60:])
    assert lit < 0.02, lit


@pytest.mark.parametrize("kind", ["auto", "motion"])
def test_a_camera_matte_still_finds_a_performer_who_moves(kind):
    m = _camera_mode(kind)
    try:
        frames = _run(m, [_room(np.random.default_rng(4))] * 20
                      + [body(cx=0.3 + 0.006 * i, arm=0.8 * math.sin(i / 4))[0]
                         for i in range(60)])
    finally:
        m.stop()
    lit = float((_lum(frames[-1]) > 8 / 255).mean())
    assert lit > 0.02, lit


def _tile_flash_rate(frames, n=8, thresh=0.1):
    """The worst n x n tile's WCAG flash pairs a second."""
    lums = np.array([cv2.resize(_lum(f), (n, n), interpolation=cv2.INTER_AREA)
                     for f in frames])
    worst = 0
    for i in range(n):
        for j in range(n):
            v, signs = lums[:, i, j], []
            last = v[0]
            for x in v[1:]:
                if abs(x - last) > thresh:
                    signs.append(np.sign(x - last))
                    last = x
            worst = max(worst, sum(1 for a, b in zip(signs, signs[1:]) if a != b))
    return worst / (len(frames) * DT)


def test_a_fast_dance_on_the_motion_matte_stays_under_the_local_flash_bar():
    """The motion matte churns more than the person matte; no eighth of the
    picture may flash three times a second during a fast dance."""
    n = int(5 / DT)
    m = _camera_mode("motion", res=(320, 180))
    try:
        frames = _run(m, [body(arm=1.2 * math.sin(14 * i * DT),
                               cx=0.5 + 0.15 * math.sin(5 * i * DT),
                               lift=0.08 * math.sin(9 * i * DT))[0] for i in range(n)])
    finally:
        m.stop()
    assert _tile_flash_rate(frames[FPS:]) < 3.0


def test_a_missing_person_model_is_said_out_loud(monkeypatch):
    """Without the person model on disk Chrome lands on auto, and says so
    with the way back, rather than switching quietly."""
    import dtouch.modes.chrome as chrome_mode
    monkeypatch.setattr(chrome_mode, "person_ready", lambda: False)
    said = []
    host = _host()
    host.hud.toasts.flash = lambda msg, *a, **k: said.append(msg)
    m = ChromeMode()
    assert m.matte_kind == "auto"
    try:
        m.start(host)
    except RuntimeError as e:
        pytest.skip("no GL context available (CI): %s" % e)
    finally:
        m.stop()
    assert any("person" in s_ and "matte" in s_ for s_ in said), said


def test_a_still_performer_is_calm_but_never_frozen():
    """Acceptance 3 and the calm rule: a held pose settles into a cast whose
    frame-to-frame change is tiny, while the light keeps drifting over it.
    On moth, the bare metal: the spines' own calm is
    test_growth_breathes_calmly_on_a_still_performer."""
    m = _mode(look="moth")
    try:
        frames = _run(m, _still(int(6 / DT)))
    finally:
        m.stop()
    tail = frames[int(2 / DT):]
    calm = max(_mad(a, b) for a, b in zip(tail, tail[1:]))
    assert calm < 0.3, calm
    assert _mad(tail[0], tail[-1]) > FLOOR, "the cast froze"


def test_moving_differs_clearly_from_still():
    """The perceptibility check the task asks for: the same performer moving
    and holding still give clearly different pictures, and the moving one
    changes much more frame to frame. On moth, the bare metal: the
    spines breathe on a still body, which test_motion_surges_the_growth
    and the breathing test measure for the looks that grow."""
    n = int(2 / DT)
    m = _mode(look="moth")
    try:
        still = _run(m, _still(n))
    finally:
        m.stop()
    m = _mode(look="moth")
    try:
        moving = _run(m, _waving(n))
    finally:
        m.stop()
    between = np.mean([_mad(a, b) for a, b in zip(still[-20:], moving[-20:])])
    assert between > 4 * FLOOR, between
    d_still = np.mean([_mad(a, b) for a, b in zip(still[-20:], still[-19:])])
    d_moving = np.mean([_mad(a, b) for a, b in zip(moving[-20:], moving[-19:])])
    assert d_moving > 10 * max(d_still, 0.02), (d_moving, d_still)


def _dot_frames(n, moving):
    out = []
    for i in range(n):
        t = i / (n - 1) if moving else 0.0
        f = np.full((180, 320, 3), 18, np.uint8)
        cv2.circle(f, (int(60 + 200 * t), int(40 + 100 * t)), 16, (220, 220, 220), -1)
        out.append(f)
    return out


def test_a_moving_dot_carves_at_melt_0_3():
    """Acceptance 2: a bright dot sweeping a diagonal at Melt 0.3 is above
    the perceptibility floor against the dot held still, and Melt 0.3 is
    already distinct from Melt 0 (the metal it leaves runs)."""
    n = int(3 / DT)
    runs = {}
    for key, melt, moving in (("still", 0.3, False), ("move", 0.3, True),
                              ("tight", 0.0, True)):
        m = _mode(cr_melt=melt, cr_fold_idx=0)
        try:
            runs[key] = _run(m, _dot_frames(n, moving))
        finally:
            m.stop()
    tail = slice(-8, None)

    def d(a, b):
        return np.mean([_mad(x, y) for x, y in zip(runs[a][tail], runs[b][tail])])

    assert d("still", "move") > FLOOR
    assert d("tight", "move") > FLOOR


@pytest.mark.parametrize("fold_idx", [0, 1, 2])
def test_metal_cut_by_the_frame_ends_round_not_straight(fold_idx):
    """A performer whose head and shoulders run off the top of the frame:
    the metal fades out toward the picture's edge rather than ending in a
    hard straight line along it, with the fold off and on."""
    big = cv2.resize(_big_body(lift=0.3)[0], (320, 180))
    m = _mode(res=(384, 216), cr_fold_idx=fold_idx)
    try:
        out = _run(m, [big] * 45)[-1]
    finally:
        m.stop()
    lum = _lum(out)
    cols = lum[:, :].max(axis=0) > 0.02          # columns the body crosses
    edge = float(lum[0:2, cols].mean())
    inside = float(lum[12:30, cols].mean())
    assert inside > 0.02, "the body did reach the top"
    assert edge < 0.25 * inside, (edge, inside)


def test_motion_makes_ripples_and_stillness_makes_none():
    m = _mode()
    try:
        _run(m, _still(40))
        quiet = np.abs(m.gl.fields()["wave"]).max()
        _run(m, _waving(20, speed=10.0))
        loud = np.abs(m.gl.fields()["wave"]).max()
    finally:
        m.stop()
    assert quiet < 1e-3
    assert loud > 0.02


def test_sensor_noise_never_ripples_a_still_body():
    """The motion deadband: heavy sensor noise (sigma 20 of 255, fresh each
    frame) on a still body gets small, random motion past the flow's own
    floor; the deadband keeps it from rippling the metal (a wave of 0.006
    without it, under 0.002 with it, against 0.02 and up for a moving arm)."""
    rng = np.random.default_rng(13)
    f, _ = body()
    noisy = [np.clip(f + rng.normal(0, 20, f.shape), 0, 255).astype(np.uint8)
             for _ in range(60)]
    m = _mode()
    try:
        _run(m, noisy[:10])
        wave = 0.0
        for g in noisy[10:]:
            m.step(g, None, DT)
            wave = max(wave, float(np.abs(m.gl.fields()["wave"]).max()))
    finally:
        m.stop()
    assert wave < 0.003, wave


def test_the_pinch_knobs_are_melt_and_sheen():
    """Left hand pinches Melt, right hand Sheen."""
    from dtouch.hands_knobs import hand_sliders
    host = _host()
    m = ChromeMode(matte="luma")
    m.host = host
    m.configure_ui(host.ui)
    hands = hand_sliders(m.panel_spec())
    assert hands["L"].attr == "cr_melt" and hands["R"].attr == "cr_sheen"


def test_pre_blur_holds_on_a_noisy_webcam():
    """Acceptance 4: sensor noise (sigma 10 of 255, fresh each frame) on a
    still body adds no crumbled foil detail and no flicker."""
    rng = np.random.default_rng(7)
    clean_f, _ = body()
    noisy = [np.clip(clean_f + rng.normal(0, 10, clean_f.shape), 0, 255).astype(np.uint8)
             for _ in range(60)]
    m = _mode()
    try:
        clean = _run(m, [clean_f] * 60)
    finally:
        m.stop()
    m = _mode()
    try:
        noise = _run(m, noisy)
    finally:
        m.stop()

    def detail(f):
        return float(np.abs(cv2.Laplacian(_lum(f).astype(np.float32), cv2.CV_32F)).mean())

    assert detail(noise[-1]) < 1.5 * detail(clean[-1]) + 1e-4
    flicker = np.mean([_mad(a, b) for a, b in zip(noise[-20:], noise[-19:])])
    assert flicker < 1.5, flicker


def test_steady_matte_calms_unsure_pixels_and_follows_sure_ones():
    """Where the matte is unsure (near 0.5) it settles slowly, so its noise
    averages out; where it is sure (near 0 or 1) it follows at once, so a
    performer who moves is not held back."""
    rng = np.random.default_rng(5)
    prev, changes = None, []
    for _ in range(60):
        m = np.clip(0.5 + rng.normal(0, 0.12, (20, 20)), 0, 1).astype(np.float32)
        cur = C.steady_matte(prev, m, DT)
        if prev is not None:
            changes.append(float(np.abs(cur - prev).mean()))
        prev = cur
    assert np.mean(changes[10:]) < 0.25 * 0.12
    sure = C.steady_matte(np.zeros((4, 4), np.float32), np.ones((4, 4), np.float32), DT)
    assert sure.min() > 0.75
    assert C.steady_matte(None, np.full((2, 2), 0.5, np.float32), DT).min() == 0.5


class _BusyMatte:
    """The synthetic body as a soft, noisy person matte: a fifth of the body
    sits near 0.5 with fresh noise every frame, as on a busy room."""

    def __init__(self, seed=11):
        self.rng = np.random.default_rng(seed)
        _, mask = body()
        self.mask = mask
        self.unsure = (np.indices(mask.shape)[0] % 10 < 2) & (mask > 0.5)

    def compute(self, frame_bgr):
        m = self.mask.copy()
        m[self.unsure] = 0.5 + self.rng.normal(0, 0.12, int(self.unsure.sum()))
        m = cv2.resize(np.clip(m, 0, 1).astype(np.float32),
                       (frame_bgr.shape[1], frame_bgr.shape[0]))
        return m


def test_a_still_performer_on_a_busy_matte_does_not_shimmer():
    # the bare metal; the spines breathe, so a growing look is never this still
    m = _mode(look="moth")
    m.mat = _BusyMatte()
    try:
        frames = _run(m, _still(int(3 / DT)))
    finally:
        m.stop()
    shimmer = np.mean([_mad(a, b) for a, b in zip(frames[-30:], frames[-29:])])
    assert shimmer < 0.3, shimmer


# ----- flash -----------------------------------------------------------------

def _jumps(frames):
    lums = [float(_lum(f).mean()) for f in frames]
    return [abs(b - a) for a, b in zip(lums, lums[1:])]


def _flashes(frames, thresh=0.1):
    """WCAG pairs: opposing luminance changes over `thresh`."""
    lums = [float(_lum(f).mean()) for f in frames]
    signs, last = [], lums[0]
    for v in lums[1:]:
        if abs(v - last) > thresh:
            signs.append(np.sign(v - last))
            last = v
    return sum(1 for a, b in zip(signs, signs[1:]) if a != b)


def _big_body(**kw):
    """A performer filling most of the frame: the worst case for a cut."""
    return body(w=320, h=180, bright=245, **kw)


def test_a_performer_stepping_in_pours_rather_than_cuts():
    """A body that appears from one frame to the next pours in: its metal
    rises no faster than half a second from nothing to full, and the
    picture never jumps."""
    empty = np.full((180, 320, 3), 18, np.uint8)
    big = cv2.resize(_big_body()[0], (160, 90))
    big = cv2.resize(cv2.dilate(big, np.ones((25, 25), np.uint8)), (320, 180))
    m = _mode(look="mercury", cr_void=0.0)
    frames, rises, last = [], [], None
    try:
        for f in [empty] * 10 + [big] * 50 + [empty] * 40:
            frames.append(m.step(f, None, DT).astype(np.float32))
            h = m.gl.fields()["height"]
            if last is not None:
                rises.append(float((h - last).max()))
            last = h
    finally:
        m.stop()
    assert max(rises) <= 2.0 * DT + 0.01, max(rises)
    assert max(_jumps(frames)) < 0.1, max(_jumps(frames))
    assert float(_lum(frames[59]).mean()) > 0.02, "the performer did appear"


def _quads(rgb):
    lum = _lum(rgb)
    h, w = lum.shape
    return [float(q.mean()) for q in (lum[:h // 2, :w // 2], lum[:h // 2, w // 2:],
                                      lum[h // 2:, :w // 2], lum[h // 2:, w // 2:])]


@pytest.mark.parametrize("look", sorted(C.LOOKS))
def test_every_look_steps_in_without_a_colour_wash(look):
    """A big performer stepping in at each look's own Void: no frame moves
    the mean or any quadrant's mean by more than 0.07. While the metal pours
    in it is level, and the whole body sat inside the oil-slick edge band at
    once, so it washed over with the film's colour for a few frames."""
    empty = np.full((180, 320, 3), 18, np.uint8)
    big = cv2.resize(_big_body()[0], (160, 90))
    big = cv2.resize(cv2.dilate(big, np.ones((25, 25), np.uint8)), (320, 180))
    m = _mode(look=look, res=(384, 216))
    try:
        frames = _run(m, [empty] * 10 + [big] * 40)
    finally:
        m.stop()
    quads = [_quads(f) for f in frames]
    quad_jump = max(max(abs(x - y) for x, y in zip(a, b)) for a, b in zip(quads, quads[1:]))
    assert max(_jumps(frames)) < 0.07, max(_jumps(frames))
    assert quad_jump < 0.07, quad_jump
    assert float(_lum(frames[-1]).mean()) > 0.03, "the performer did appear"


def test_pour_rate_slows_only_for_a_big_entrance():
    """The rise rate is full while little metal is still to come (a limb
    that moves) and slows when a big body steps in at once."""
    T = C.CHROME
    assert C.pour_rate(0.0) == C.pour_rate(T["pour_area"]) == T["rise_per_s"]
    assert T["rise_min_per_s"] <= C.pour_rate(0.2) < 0.5 * T["rise_per_s"]
    assert C.pour_rate(5.0) == T["rise_min_per_s"]
    src = np.zeros((4, 4), np.float32)
    src[:2] = 0.8                       # half the frame, 0.4 of height to come
    arrived, rate = C.pour_step(None, src, keep=0.5, dt=0.1)
    assert rate == C.pour_rate(0.4)
    assert np.allclose(arrived[:2], 0.1 * rate) and np.allclose(arrived[2:], 0.0)
    small = np.zeros((4, 4), np.float32)
    small[0, 0] = 0.5                   # a limb: little to come, full rate
    assert C.pour_step(None, small, keep=0.5, dt=0.1)[1] == T["rise_per_s"]
    left, _ = C.pour_step(arrived, np.zeros_like(src), keep=0.5, dt=0.1)
    assert np.allclose(left[:2], 0.05 * rate)


def _big_entrance(look):
    """Mean luminance per frame as a body filling much of the frame steps
    into an empty room on `look`."""
    empty = np.full((180, 320, 3), 18, np.uint8)
    big = cv2.resize(_big_body()[0], (160, 90))
    big = cv2.resize(cv2.dilate(big, np.ones((25, 25), np.uint8)), (320, 180))
    m = _mode(look=look, res=(384, 216))
    try:
        frames = _run(m, [empty] * 10 + [big] * 40)
    finally:
        m.stop()
    return [float(_lum(f).mean()) for f in frames]


def test_a_body_filling_the_frame_pours_in_over_many_frames():
    """A body that fills much of the frame comes up gradually: no frame adds
    more than a fifth of the brightness it has a second later, so the pour
    spreads over at least five frames instead of landing in two. On moth,
    the bare metal; the spines on the landing look are the next test."""
    lums = _big_entrance("moth")
    settled = lums[10 + FPS]
    assert settled > 0.03
    step = max(b - a for a, b in zip(lums, lums[1:]))
    assert step < 0.2 * settled, [round(v, 3) for v in lums[9:30]]


def test_the_landing_look_steps_in_well_under_the_flash_bar():
    """Thorn's spines surge out with the stir of a big entrance, so its
    rise is steeper than the bare metal's (about a quarter of the settled
    brightness in one frame), but no frame moves the mean by half the 10%
    flash bar, and the picture only ever brightens on the way in. The rise
    is also held against its own size: no frame adds 30% of the settled
    brightness, and the climb from 10% to 90% of it takes at least five
    frames (thorn measures 25% and six frames; a pour twice as fast
    measures 33% and four), so a faster pour fails here as well as on moth."""
    lums = _big_entrance(C.SAFE_LOOK)
    settled = lums[10 + FPS]
    assert settled > 0.03
    shown = [round(v, 3) for v in lums[9:30]]
    steps = [b - a for a, b in zip(lums, lums[1:])]
    assert max(abs(d) for d in steps) < 0.05, shown
    assert max(steps) < 0.3 * settled, shown
    first = next(i for i, v in enumerate(lums) if v >= 0.1 * settled)
    most = next(i for i, v in enumerate(lums) if v >= 0.9 * settled)
    assert most - first >= 5, shown
    assert min(steps[:20]) > -0.005, shown


def test_a_flat_chest_held_through_a_drift_cycle_stays_smooth():
    """A broad, evenly lit torso held still with fresh sensor noise, for
    longer than one cycle of the light's drift: at every phase its inside
    stays a smooth cast. The sharp horizon used to cross the flat metal
    once a cycle and print the surface's grain on it as white speckle."""
    assert 1.0 / C.CHROME["drift_hz"] < 30.0
    res = (384, 216)
    frame = np.full((180, 320, 3), 18, np.uint8)
    cv2.ellipse(frame, (160, 95), (70, 80), 0, 0, 360, (150, 150, 150), -1)
    inner = np.zeros((res[1], res[0]), np.uint8)
    cv2.ellipse(inner, (res[0] // 2, res[1] * 95 // 180), (res[0] // 8, res[1] // 4),
                0, 0, 360, 1, -1)
    rng = np.random.default_rng(3)
    m = _mode(res=res, cr_fold_idx=0)
    detail, mean = [], []
    try:
        for i in range(int(31 / DT)):
            f = np.clip(frame + rng.normal(0, 3, frame.shape), 0, 255).astype(np.uint8)
            out = m.step(f, None, DT)
            if i >= int(3 / DT) and i % 10 == 0:
                lum = _lum(out.astype(np.float32)).astype(np.float32)
                detail.append(float(np.abs(cv2.Laplacian(lum, cv2.CV_32F))[inner > 0].mean()))
                mean.append(float(lum[inner > 0].mean()))
    finally:
        m.stop()
    assert max(detail) < 0.02, max(detail)
    assert max(mean) < 0.45, max(mean)


def test_a_camera_exposure_jump_is_not_a_flash():
    f, _ = body()
    bright = np.clip(f.astype(np.float32) * 1.8, 0, 255).astype(np.uint8)
    m = _mode()
    try:
        frames = _run(m, [f] * 40 + [bright, f] * 30)
    finally:
        m.stop()
    assert max(_jumps(frames)) < 0.1
    assert _flashes(frames) == 0


@pytest.mark.parametrize("look", sorted(C.LOOKS))
def test_a_fast_dance_never_flashes(look):
    n = int(4 / DT)
    m = _mode(look=look)
    try:
        frames = _run(m, [body(arm=1.2 * math.sin(14 * i * DT),
                               cx=0.5 + 0.15 * math.sin(5 * i * DT),
                               lift=0.08 * math.sin(9 * i * DT))[0] for i in range(n)])
    finally:
        m.stop()
    assert max(_jumps(frames)) < 0.1
    assert _flashes(frames) == 0


def test_a_fold_change_is_spread_over_frames():
    """The picture moves from one fold to the next over several frames: no
    single frame carries more than a third of the change."""
    f, _ = body(cx=0.35, arm=0.8)
    m = _mode(cr_fold_idx=0)
    try:
        before = _run(m, [f] * 40)
        m.host.ui.cr_fold_idx = 2
        during = _run(m, [f] * 30)
    finally:
        m.stop()
    total = _mad(before[-1], during[-1])
    steps = [_mad(a, b) for a, b in zip([before[-1]] + during, during)]
    assert total > 2 * FLOOR
    assert max(steps) < total / 3.0, (max(steps), total)


def test_fold_and_look_changes_fade():
    m = _mode()
    f, _ = body(cx=0.4, arm=0.8)
    try:
        frames = _run(m, [f] * 30)
        ui = m.host.ui
        for fold_idx in (2, 0, 1):
            ui.cr_fold_idx = fold_idx
            frames += _run(m, [f] * 20)
        for look in ("slick", "thorn", "gilt", "tendril", "mercury", "moth"):
            cfg = C.LOOKS[look]
            ui.cr_melt, ui.cr_sheen, ui.cr_void = cfg["melt"], cfg["sheen"], cfg["void"]
            ui.cr_fold_idx = C.FOLD_LABELS.index(cfg["fold"])
            ui.cr_metal_idx = C.METAL_NAMES.index(cfg["metal"])
            ui.cr_grow = cfg["grow"]
            frames += _run(m, [f] * 20)
    finally:
        m.stop()
    assert max(_jumps(frames)) < 0.1, max(_jumps(frames))


# ----- growth: metal that reaches out of the body ---------------------------

def _off_body(rgb, pad=4, **kw):
    """The share of the picture lit more than a whisker away from the body
    (the body's mask grown by `pad` output pixels)."""
    _, mask = body(**kw)
    near = cv2.dilate(cv2.resize(mask, RES), np.ones((2 * pad + 1, 2 * pad + 1), np.uint8))
    lit = _lum(rgb) > 8.0 / 255
    return float((lit & (near < 0.5)).mean())


def _grown(m, thresh=0.3):
    """The share of the sim the growth field covers."""
    return float((m.gl.fields()["grow"] > thresh).mean())


def test_growth_ramp_reaches_further_over_time_and_recedes_when_alone():
    g = 0.0
    for _ in range(int(2 / DT)):
        g = C.grown_step(g, True, DT)
    early = g
    for _ in range(int(10 / DT)):
        g = C.grown_step(g, True, DT)
    assert 0.1 < early < 0.6 < g <= 1.0, (early, g)
    for _ in range(int(4 / DT)):
        g = C.grown_step(g, False, DT)
    assert g < 0.2, g
    assert C.grow_reach(0.0, 1.0) == 0.0
    assert 0.0 < C.grow_reach(1.0, 0.0) < C.grow_reach(1.0, 1.0)
    assert C.grow_reach(1.0, 1.0, bass=1.0) > C.grow_reach(1.0, 1.0)
    assert C.grow_reach(1.0, 1.0, stir=1.0) > C.grow_reach(1.0, 1.0)
    # moving reaches out faster
    assert C.grown_step(0.0, True, 1.0, stir=1.0) > C.grown_step(0.0, True, 1.0)


def test_stir_is_zero_when_still_and_rises_with_motion():
    _, a = body()
    _, b = body(arm=0.6)
    s = 0.0
    for _ in range(20):
        s = C.stir_step(s, a, a, DT)
    assert s == 0.0
    for i in range(20):
        s = C.stir_step(s, a if i % 2 else b, b if i % 2 else a, DT)
    assert 0.0 < s <= 1.0
    assert C.stir_step(0.0, None, a, DT) == 0.0


def test_signed_distance_is_negative_inside_and_capped_on_an_empty_room():
    _, mask = body()
    sd = C.signed_distance(mask)
    assert sd.shape == (C.SD_H, C.SD_W) and sd.dtype == np.float32
    small = cv2.resize(mask, (C.SD_W, C.SD_H))
    assert sd[small > 0.99].max() < 0.0 < sd[small < 0.01].min()
    assert sd.min() >= -1.0 and sd.max() <= 1.0
    assert (C.signed_distance(np.zeros((90, 160), np.float32)) == 1.0).all()


@pytest.mark.parametrize("look", ["moth", "mercury", "slick", "gilt"])
def test_the_first_looks_grow_nothing(look):
    m = _mode(look=look)
    try:
        _run(m, _waving(60))
        grow = m.gl.fields()["grow"]
    finally:
        m.stop()
    assert float(np.abs(grow).max()) == 0.0


@pytest.mark.parametrize("look", GROW_LOOKS)
def test_growth_reaches_out_of_a_still_body_and_further_over_time(look):
    """A performer holding still: metal grows out past their outline, and
    after ten seconds it reaches clearly further than after one."""
    m = _mode(look=look, cr_fold_idx=0)
    try:
        frames = _run(m, _still(int(10 / DT)))
    finally:
        m.stop()
    early, late = _off_body(frames[int(1 / DT)]), _off_body(frames[-1])
    assert late > 0.01, late
    assert late > 1.5 * early, (early, late)


@pytest.mark.parametrize("look", GROW_LOOKS)
def test_growth_breathes_calmly_on_a_still_performer(look):
    """Still: slow breathing growth. The spines creep, so the picture is
    never frozen, but it changes far less than when the performer moves,
    and no part of it flashes."""
    n = int(8 / DT)
    m = _mode(look=look)
    try:
        still = _run(m, _still(n))
    finally:
        m.stop()
    m = _mode(look=look)
    try:
        moving = _run(m, _waving(n))
    finally:
        m.stop()
    tail, busy = still[int(4 / DT):], moving[int(4 / DT):]
    d_still = np.mean([_mad(a, b) for a, b in zip(tail, tail[1:])])
    d_moving = np.mean([_mad(a, b) for a, b in zip(busy, busy[1:])])
    assert d_still < 0.35 * d_moving, (d_still, d_moving)
    assert _tile_flash_rate(tail) == 0.0


def _grow_drift(look, a_s=4.0, b_s=8.0):
    """How much the growth field changes between `a_s` and `b_s` seconds
    of a performer holding still."""
    m = _mode(look=look, cr_fold_idx=0)
    try:
        _run(m, _still(int(a_s / DT)))
        a = m.gl.fields()["grow"]
        _run(m, _still(int((b_s - a_s) / DT)))
        b = m.gl.fields()["grow"]
    finally:
        m.stop()
    return float(np.abs(a - b).mean())


@pytest.mark.parametrize("look", GROW_LOOKS)
def test_growth_keeps_moving_on_a_still_performer(look, monkeypatch):
    """Alive when still: the spines creep and breathe on their own clocks.
    The growth also reaches further while the performer stays, so a still
    picture changes even with the clocks stopped; the clocks must add
    clearly more change than that on top."""
    live = _grow_drift(look)
    monkeypatch.setitem(C.CHROME, "grow_breath_hz", 0.0)
    monkeypatch.setitem(C.CHROME, "grow_crawl_hz", 0.0)
    frozen = _grow_drift(look)
    assert live > 2.0 * frozen + 0.004, (live, frozen)


@pytest.mark.parametrize("look", GROW_LOOKS)
def test_motion_surges_the_growth(look):
    """The same performer swaying grows further than holding still."""
    n = int(3 / DT)
    sway = [body(cx=0.5 + 0.06 * math.sin(4 * i * DT), arm=0.9 * math.sin(8 * i * DT))[0]
            for i in range(n)]
    m = _mode(look=look, cr_fold_idx=0)
    try:
        _run(m, _still(n))
        still = _grown(m)
    finally:
        m.stop()
    m = _mode(look=look, cr_fold_idx=0)
    try:
        _run(m, sway)
        moving = _grown(m)
    finally:
        m.stop()
    assert moving > 1.3 * still, (still, moving)


@pytest.mark.parametrize("look", GROW_LOOKS)
def test_growth_recedes_and_the_empty_room_goes_black(look):
    empty = np.full((180, 320, 3), 18, np.uint8)
    m = _mode(look=look)
    try:
        frames = _run(m, _still(int(5 / DT)) + [empty] * int(4 / DT))
        grow = m.gl.fields()["grow"]
    finally:
        m.stop()
    assert max(float(f.max()) for f in frames[-15:]) <= 2.0
    assert float(grow.max()) < 0.05
    assert max(_jumps(frames)) < 0.1, max(_jumps(frames))


@pytest.mark.parametrize("look", GROW_LOOKS)
def test_an_empty_room_is_black_with_growth(look):
    rng = np.random.default_rng(5)
    room = [np.clip(18 + rng.normal(0, 3, (180, 320, 3)), 0, 255).astype(np.uint8)
            for _ in range(90)]
    m = _mode(look=look)
    try:
        frames = _run(m, room)
    finally:
        m.stop()
    assert max(float(f.max()) for f in frames) <= 2.0


def _with_thread(frame):
    """The performer and, off to one side, a loose thread 2 pixels wide: in
    the matte, but too thin to show as metal."""
    f = frame.copy()
    cv2.line(f, (250, 30), (290, 130), (200, 200, 200), 2)
    return f


@pytest.mark.parametrize("look", GROW_LOOKS)
def test_growth_roots_only_in_metal_that_shows(look):
    """A thread the matte sees but the metal does not show grows nothing:
    no spines float around something the viewer cannot see."""
    f, _ = body(cx=0.3)
    m = _mode(look=look, res=(384, 216), cr_fold_idx=0)
    try:
        _run(m, [_with_thread(f)] * int(5 / DT))
        grow = m.gl.fields()["grow"]
    finally:
        m.stop()
    # the sim's right quarter: the thread, and out of the performer's reach
    near = grow[:230, 360:]
    assert int((near > 0.3).sum()) < 20, int((near > 0.3).sum())


def _loose_bits(m, rgb):
    """Lit pixels in small pieces (under `grow_loose_area`) of the picture
    that touch no body: rings, dashes and broken-off tips floating free."""
    lit = (_lum(rgb) > 0.04).astype(np.uint8)
    h, w = lit.shape
    sd = cv2.resize(C.signed_distance(m.arrived, 0.15), (w, h))
    body_ = sd * C.CHROME["grow_sd_max"] < 3.0
    n, lab, stats, _ = cv2.connectedComponentsWithStats(lit, connectivity=8)
    free = np.ones(n, bool)
    free[np.unique(lab[body_ & (lit > 0)])] = False
    free &= stats[:, cv2.CC_STAT_AREA] < C.CHROME["grow_loose_area"]
    free[0] = False
    return int(((lit > 0) & free[lab]).sum())


@pytest.mark.parametrize("look", GROW_LOOKS)
def test_growth_leaves_few_loose_bits(look):
    """Rings, dashes and broken-off tips floating free of the waving
    performer stay rare: on average under 300 lit pixels of 130 000 a
    frame (the growth before this rule left 500 and more). Big outer
    shapes may stand off the body: they read as the creature's wings."""
    m = _mode(look=look, res=(C.SIM_W, C.SIM_H), cr_fold_idx=0)
    bits, grown = [], 0.0
    try:
        for i, f in enumerate(_waving(int(8 / DT), speed=8.0)):
            out = m.step(f, None, DT).astype(np.float32)
            if i >= FPS and i % 3 == 0:
                bits.append(_loose_bits(m, out))
                grown = max(grown, _grown(m))
    finally:
        m.stop()
    assert grown > 0.01, "the growth did grow"
    assert float(np.mean(bits)) < 300.0, float(np.mean(bits))


def _low_arm():
    """A forearm across the lower picture, its underside a little above the
    bottom edge, and a fist: the usual webcam framing of a raised arm."""
    m = np.zeros((180, 320), np.float32)
    cv2.rectangle(m, (0, 112), (230, 156), 1.0, -1)
    cv2.circle(m, (225, 100), 30, 1.0, -1)
    img = 18 + (200 - 18) * m
    return cv2.cvtColor(img.astype(np.uint8), cv2.COLOR_GRAY2BGR)


def _tip_widths(lit, top):
    """How wide each piece of metal is at its lowest row, below row `top`:
    a spine ends in a point (a pixel or three), a stub cut flat ends as
    wide as the spine."""
    n, lab = cv2.connectedComponents(lit[top:].astype(np.uint8), connectivity=8)
    widths = []
    for i in range(1, n):
        ys = np.where(lab == i)[0]
        widths.append(int((ys == ys.max()).sum()))
    return widths


@pytest.mark.parametrize("look", GROW_LOOKS)
@pytest.mark.parametrize("fold_idx", [0, 1])
def test_spines_taper_before_the_picture_edge(look, fold_idx):
    """Spines that grow toward the bottom edge narrow to a point before it,
    so the frame never slices them into flat-ended stubs."""
    m = _mode(look=look, res=(384, 216), cr_fold_idx=fold_idx)
    try:
        out = _run(m, [_low_arm()] * int(4 / DT))[-1]
        grow = m.gl.fields()["grow"]
    finally:
        m.stop()
    assert float(grow[235:255].max()) > 0.5, "spines did grow down toward the edge"
    assert float(grow[-8:].max()) < 0.3, float(grow[-8:].max())
    widths = _tip_widths(_lum(out) > 0.03, int(0.91 * out.shape[0]))
    assert widths, "spines did reach the bottom band"
    assert max(widths) <= 4, widths


def _fast_dance(n):
    return [body(arm=1.2 * math.sin(14 * i * DT),
                 cx=0.5 + 0.15 * math.sin(5 * i * DT),
                 lift=0.08 * math.sin(9 * i * DT))[0] for i in range(n)]


@pytest.mark.parametrize("look", GROW_LOOKS)
def test_a_fast_dance_with_growth_stays_under_the_local_flash_bar(look):
    """The motion matte's fast dance (the bar the first looks meet): no
    eighth of the picture flashes three times a second with the growth."""
    n = int(5 / DT)
    m = _camera_mode("motion", look=look, res=(320, 180))
    try:
        frames = _run(m, _fast_dance(n))
    finally:
        m.stop()
    assert _tile_flash_rate(frames[FPS:]) < 3.0


@pytest.mark.parametrize("look", GROW_LOOKS)
def test_growth_adds_no_local_flashes_to_a_fast_dance(look):
    """On the luma matte the fast dance's bright body crossing the tiles
    already sits at the bar; the spines it grows add no flash to it."""
    n = int(5 / DT)
    rates = []
    for grow in (0.0, C.LOOKS[look]["grow"]):
        m = _mode(look=look, res=(320, 180), cr_grow=grow)
        try:
            rates.append(_tile_flash_rate(_run(m, _fast_dance(n))[FPS:]))
        finally:
            m.stop()
    assert rates[1] <= rates[0], rates


@pytest.mark.parametrize("look", GROW_LOOKS)
def test_turning_grow_to_zero_draws_the_spines_back(look):
    """Grow to 0 mid-performance: the spines draw back over several frames,
    never vanish in one, and then the pass stops and leaves nothing."""
    f, _ = body()
    m = _mode(look=look)
    try:
        before = _run(m, [f] * int(4 / DT))
        m.host.ui.cr_grow = 0.0
        after = _run(m, [f] * int(2 / DT))
        grow = m.gl.fields()["grow"]
        stopped = not m.gl._growing
    finally:
        m.stop()
    total = _mad(before[-1], after[-1])
    steps = [_mad(a, b) for a, b in zip([before[-1]] + after, after)]
    assert total > 2 * FLOOR
    assert max(steps) < total / 3.0, (max(steps), total)
    assert max(_jumps(before[-1:] + after)) < 0.1
    assert stopped and float(grow.max()) == 0.0
