"""dtouch/shaders/history/: the frame history, a browser-shared unit.

The last couple of seconds of a texture (the camera, or a mode's output) kept
in one RGBA8 atlas of tiles, so a shader can show a different moment in each
pixel with `hist(uv, age)`. Holds:
  1. the table: tile grid, tile size and stride per tier, the memory each
     costs, and history.json equal to it;
  2. the ring: which frames are written, where the head is, how old a slice
     is in seconds;
  3. the unit's files: marked, inside GLSL 3.30 and ES 3.00, the helper
     prepended byte for byte by the loader;
  4. on a GL context: every age returns the frame written that long ago,
     neighbouring tiles never bleed, a fractional age is the exact mix, the
     atlas is the size the table says, and what a blit costs.
"""
import json
import os
import re

import numpy as np
import pytest

from dtouch import history as H
from dtouch import oscompat
from dtouch.history import HISTORY, HistoryRing, layout, tile_for_age, tile_rect
from dtouch.history_looks import HISTORY_JSON_PATH, dumps

from test_physarum_gl import _lint_es300

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
UNIT_DIR = os.path.join(ROOT, "dtouch", "shaders", "history")
MARK = "browser-shared: dtouch/shaders/history"
SHADERS = ("history.glsl", "quad.vert", "write.frag")


def _read(path):
    with open(path, "r", encoding="utf-8") as fh:
        return fh.read()


# ---------- 1. the table ----------------------------------------------------

def test_the_full_tier_is_two_seconds_in_one_atlas():
    lay = layout("full")
    assert (lay["cols"], lay["rows"]) == (8, 4)
    assert (lay["tile_w"], lay["tile_h"]) == (480, 270)
    assert lay["stride"] == 2 and lay["slices"] == 32
    assert (lay["atlas_w"], lay["atlas_h"]) == (3840, 1080)
    assert lay["bytes"] == 3840 * 1080 * 4 == 16_588_800


def test_the_low_tier_costs_less_and_spans_the_same_time():
    full, low = layout("full"), layout("low")
    assert (low["cols"], low["rows"]) == (4, 4)
    assert (low["tile_w"], low["tile_h"]) == (320, 180)
    assert low["bytes"] == 1280 * 720 * 4 == 3_686_400
    assert low["bytes"] < full["bytes"]
    # frames of history = slices x stride: the same on both tiers
    assert low["slices"] * low["stride"] == full["slices"] * full["stride"] == 64
    assert H.span_seconds("low", fps=30.0) == pytest.approx(64 / 30.0)
    assert H.span_seconds("full", fps=30.0) == pytest.approx(64 / 30.0)


def test_layout_is_the_default_tier_and_refuses_an_unknown_one():
    assert layout() == layout("full")
    with pytest.raises(KeyError):
        layout("ultra")


@pytest.mark.parametrize("tier", sorted(HISTORY["tiers"]))
def test_tile_rects_tile_the_atlas_exactly(tier):
    lay = layout(tier)
    seen = np.zeros((lay["atlas_h"], lay["atlas_w"]), np.int32)
    for i in range(lay["slices"]):
        x, y, w, h = tile_rect(i, tier)
        assert (w, h) == (lay["tile_w"], lay["tile_h"])
        seen[y:y + h, x:x + w] += 1
    assert seen.min() == 1 and seen.max() == 1
    assert tile_rect(0, tier)[:2] == (0, 0)
    assert tile_rect(lay["cols"], tier)[:2] == (0, lay["tile_h"])   # row-major


def test_tile_for_age_counts_back_from_the_head_and_wraps():
    # head is where the NEXT write lands, so the newest slice is head - 1
    assert tile_for_age(5, 0, 32) == 4
    assert tile_for_age(5, 4, 32) == 0
    assert tile_for_age(5, 5, 32) == 31
    assert tile_for_age(0, 0, 32) == 31
    assert tile_for_age(0, 31, 32) == 0
    # past the oldest slice it stays on the oldest; below zero on the newest
    assert tile_for_age(5, 99, 32) == tile_for_age(5, 31, 32) == 5
    assert tile_for_age(5, -3, 32) == 4
    # between two whole ages it is the nearer slice, a half going to the older
    assert tile_for_age(5, 1.4, 32) == tile_for_age(5, 1, 32) == 3
    assert tile_for_age(5, 1.5, 32) == tile_for_age(5, 1.6, 32) == 2
    assert tile_for_age(5, float("inf"), 32) == 5
    assert tile_for_age(5, -float("inf"), 32) == 4
    for head in range(32):
        assert sorted(tile_for_age(head, a, 32) for a in range(32)) == list(range(32))


def test_history_json_matches_the_python_source():
    assert _read(HISTORY_JSON_PATH) == dumps(), (
        "dtouch/shaders/history/history.json is stale: python -m dtouch.history_looks")
    on_disk = json.loads(_read(HISTORY_JSON_PATH))["history"]
    assert on_disk["format"] == "rgba8"
    assert set(on_disk["tiers"]) == set(HISTORY["tiers"])
    for tier, row in on_disk["tiers"].items():
        assert row == layout(tier)          # the derived numbers ride along


def test_the_exporter_rerun_is_a_no_op():
    assert dumps() == dumps()


# ---------- 2. the ring -----------------------------------------------------

def test_the_ring_writes_every_stride_th_frame_starting_with_the_first():
    r = HistoryRing("full")
    assert [r.tick() for _ in range(6)] == [True, False, True, False, True, False]
    low = HistoryRing("low")
    assert [low.tick() for _ in range(9)] == [True, False, False, False,
                                              True, False, False, False, True]


def test_due_says_whether_the_next_tick_writes():
    for tier in ("full", "low"):
        r = HistoryRing(tier)
        for _ in range(11):
            due = r.due
            assert r.tick() is due
        r.reset()
        assert r.due


def test_the_ring_head_is_the_next_tile_and_wraps():
    r = HistoryRing("full")
    assert r.head == 0 and r.writes == 0
    heads = []
    for _ in range(2 * 40):
        if r.tick():
            heads.append(r.head)
    assert heads[:3] == [1, 2, 3]
    assert heads[31] == 0 and heads[32] == 1      # 32 slices, then round again
    assert r.writes == 40


def test_the_ring_phase_is_the_fraction_of_a_slice_since_the_last_write():
    r = HistoryRing("full")
    seen = []
    for _ in range(4):
        r.tick()
        seen.append(r.phase)
    assert seen == [0.0, 0.5, 0.0, 0.5]
    low = HistoryRing("low")
    seen = []
    for _ in range(5):
        low.tick()
        seen.append(low.phase)
    assert seen == [0.0, 0.25, 0.5, 0.75, 0.0]


def test_slice_seconds_starts_nominal_and_follows_the_measured_frame_time():
    r = HistoryRing("full")
    assert r.slice_s == pytest.approx(2 / 30.0)          # stride frames at 30 fps
    for _ in range(40):
        r.tick()                                         # no dt: stays nominal
    assert r.slice_s == pytest.approx(2 / 30.0)
    for _ in range(400):
        r.tick(1 / 60.0)                                 # a 60 fps camera
    assert r.slice_s == pytest.approx(2 / 60.0, rel=0.01)
    steady = HistoryRing("full")
    for _ in range(50):
        steady.tick(1 / 30.0)
    assert steady.slice_s == pytest.approx(2 / 30.0, rel=1e-6)


def test_one_long_frame_barely_moves_slice_seconds():
    r = HistoryRing("full")
    for _ in range(20):
        r.tick(1 / 30.0)
    assert r.tick(0.25) is True                          # the shell's dt ceiling
    # that slice took 0.283 s; slice_s rises by the most one write may move it
    assert r.slice_s == pytest.approx(2 / 30.0 / (1.0 - H.SLICE_SLEW / 32.0))
    assert 2 / 30.0 < r.slice_s < 2 / 30.0 * 1.02


def _shown(ring, seconds):
    """The slice a delay of `seconds` shows, counted in slices written since
    the ring started. A fixed delay at a steady frame rate moves this by
    1 / stride per frame: the picture plays at the speed it was filmed."""
    return ring.writes - ring.age_of(seconds)


def _moves(ring, seconds, dts):
    """How far _shown() moves on each frame of `dts`."""
    out, before = [], _shown(ring, seconds)
    for dt in dts:
        ring.tick(dt)
        now = _shown(ring, seconds)
        out.append(now - before)
        before = now
    return out


@pytest.mark.parametrize("tier", sorted(HISTORY["tiers"]))
@pytest.mark.parametrize("seconds", [0.5, 1.0, 2.0])
@pytest.mark.parametrize("long_frame", [0.1, 0.25])      # 0.25: the shell's DT_MAX
def test_one_long_frame_moves_a_delay_at_most_one_slice(tier, seconds, long_frame):
    """The unit's rule for consumers, kept by its own age_of(): a stalled
    frame must not make a fixed delay jump (time never cuts). The long frame
    is tried at every position in the stride."""
    stride = layout(tier)["stride"]
    for at in range(stride):
        r = HistoryRing(tier)
        for _ in range(40 + at):
            r.tick(1 / 30.0)
        steady = _moves(r, seconds, [1 / 30.0] * stride)
        assert steady == pytest.approx([1.0 / stride] * stride)
        moves = _moves(r, seconds, [long_frame] + [1 / 30.0] * (4 * stride))
        assert max(abs(m) for m in moves) <= 1.0 + 1e-9, (at, moves)


@pytest.mark.parametrize("tier", sorted(HISTORY["tiers"]))
@pytest.mark.parametrize("fps", [(60.0, 30.0), (30.0, 60.0), (30.0, 5.0)])
def test_a_change_of_frame_rate_moves_a_delay_at_most_one_slice(tier, fps):
    for seconds in (0.5, 1.0, 2.0):
        r = HistoryRing(tier)
        for _ in range(200):
            r.tick(1 / fps[0])
        moves = _moves(r, seconds, [1 / fps[1]] * 400)
        assert max(abs(m) for m in moves) <= 1.0 + 1e-9, (seconds, max(moves), min(moves))


@pytest.mark.parametrize("tier", sorted(HISTORY["tiers"]))
def test_no_run_of_frame_times_moves_a_delay_more_than_one_slice(tier):
    """Any frame times at all, any delay: one frame moves what a delay shows
    by at most one slice. A delay inside the ring moves its steady 1 / stride
    plus at most SLICE_SLEW; one shorter than a slice shows the newest slice,
    which steps one slice on a write frame."""
    lay = layout(tier)
    rng = np.random.default_rng(11)
    assert 1.0 / lay["stride"] + H.SLICE_SLEW <= 1.0
    bound = 1.0
    for seconds in (0.0, 0.01, 0.1, 0.7, 1.0, 1.6, 2.0, 2.13, 9.0):
        r = HistoryRing(tier)
        dts = np.where(rng.random(3000) < 0.05, 0.25,
                       rng.choice([1 / 120.0, 1 / 60.0, 1 / 30.0, 1 / 12.0, 0.2], 3000)
                       * rng.uniform(0.6, 1.6, 3000))
        moves = _moves(r, seconds, dts.tolist())
        assert max(abs(m) for m in moves) <= bound + 1e-9, (seconds, max(moves), min(moves))


@pytest.mark.parametrize("tier", sorted(HISTORY["tiers"]))
@pytest.mark.parametrize("fps", [(30.0, 60.0), (60.0, 30.0)])
def test_slice_seconds_follows_a_doubled_or_halved_frame_rate_in_240_frames(tier, fps):
    r = HistoryRing(tier)
    for _ in range(300):
        r.tick(1 / fps[0])
    assert r.slice_s == pytest.approx(r.stride / fps[0], rel=0.01)
    for _ in range(240):
        r.tick(1 / fps[1])
    assert r.slice_s == pytest.approx(r.stride / fps[1], rel=0.01)


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), -float("inf"), -0.01, 0.0])
def test_a_frame_time_that_is_not_a_positive_number_is_not_a_measurement(bad):
    r = HistoryRing("full")
    for _ in range(10):
        r.tick(1 / 30.0)
    before = r.slice_s
    writes = [r.tick(bad) for _ in range(40)]
    assert writes == [True, False] * 20          # the cadence carries on
    assert r.slice_s == before
    for _ in range(400):
        r.tick(1 / 60.0)                         # and real frame times still count
    assert r.slice_s == pytest.approx(2 / 60.0, rel=0.01)
    assert 0.0 <= r.age_of(1.0) <= 31.0


def test_age_of_turns_seconds_into_slices_and_stays_inside_the_ring():
    r = HistoryRing("full")
    r.tick(1 / 30.0)                                     # a write: phase 0
    assert r.age_of(0.0) == 0.0
    assert r.age_of(1.0) == pytest.approx(15.0)
    assert r.age_of(99.0) == 31.0
    r.tick(1 / 30.0)                                     # half a slice later
    assert r.phase == 0.5
    # the newest slice is already half a slice old, so the same moment sits
    # half a slice nearer the head
    assert r.age_of(1.0) == pytest.approx(14.5)
    assert r.age_of(0.0) == 0.0                          # never negative


def _readme_ring(tier, dts):
    """The README's section "The ring", step for step, as a page would write
    it from that text alone. Yields (write, head, phase, slice_s) per frame."""
    lay = layout(tier)
    slices, stride = lay["slices"], lay["stride"]
    head = frame = timed = 0
    slice_s, period = stride / 30.0, 0.0
    for dt in dts:
        if dt is not None and np.isfinite(dt) and dt > 0.0:
            period += dt
            timed += 1
        write = frame % stride == 0
        if write:
            if timed == stride:
                want = slice_s + 0.1 * (period - slice_s)
                hold = 0.5 / slices
                slice_s = min(max(want, slice_s * (1.0 - hold)), slice_s / (1.0 - hold))
            period, timed = 0.0, 0
            head = (head + 1) % slices
        phase = (frame % stride) / float(stride)
        frame += 1
        yield write, head, phase, slice_s


@pytest.mark.parametrize("tier", sorted(HISTORY["tiers"]))
def test_the_readme_s_ring_is_the_python_ring(tier):
    """The browser page has no HistoryRing: it follows the README. That
    recipe, run beside the real ring over frame times that include stalls,
    untimed frames and garbage, must agree on every frame, and its delay in
    seconds must be age_of()."""
    rng = np.random.default_rng(7)
    dts = (rng.choice([1 / 120.0, 1 / 60.0, 1 / 30.0, 0.1, 0.25], 4000)
           * rng.uniform(0.7, 1.4, 4000)).tolist()
    for i in rng.integers(0, 4000, 200):
        dts[i] = [None, float("nan"), float("inf"), 0.0, -1.0][i % 5]
    r = HistoryRing(tier)
    for dt, (write, head, phase, slice_s) in zip(dts, _readme_ring(tier, dts)):
        assert r.tick(dt) is write
        assert (r.head, r.phase, r.slice_s) == (head, phase, slice_s)
        for seconds in (0.0, 0.3, 1.0, 2.0, 50.0):
            age = min(max(seconds / slice_s - phase, 0.0), r.slices - 1.0)
            assert r.age_of(seconds) == age


def test_the_readme_states_the_ring_s_numbers():
    readme = _read(os.path.join(UNIT_DIR, "README.md"))
    for text in ("age = seconds / slice_s - phase",
                 f"stride / {H.NOMINAL_FPS:g}",
                 f"{H.SLICE_EMA:g} x (period - slice_s)",
                 f"{H.SLICE_SLEW:g} / slices",
                 "(frame mod stride) / stride"):
        assert text in readme, text


def test_reset_starts_the_ring_again():
    r = HistoryRing("full")
    for _ in range(7):
        r.tick(1 / 60.0)
    r.reset()
    assert (r.head, r.writes, r.phase) == (0, 0, 0.0)
    assert r.tick() is True


# ---------- 3. the unit's files ---------------------------------------------

def test_the_unit_holds_only_what_the_readme_lists():
    names = sorted(n for n in os.listdir(UNIT_DIR) if not n.startswith("."))
    assert names == sorted(["README.md", "history.json", *SHADERS])
    readme = _read(os.path.join(UNIT_DIR, "README.md"))
    rows = re.findall(r"^\| `(\w+\.\w+)` \|", readme, re.M)
    assert sorted(rows) == sorted(["history.json", *SHADERS]), "the README's file table"


@pytest.mark.parametrize("name", SHADERS)
def test_shader_is_marked_and_carries_no_host_lines(name):
    src = _read(os.path.join(UNIT_DIR, name))
    assert MARK in src
    assert "#version" not in src and "precision " not in src
    assert "—" not in src


@pytest.mark.parametrize("name", SHADERS)
def test_shader_stays_inside_glsl_es_300(name):
    code = _lint_es300(name, _read(os.path.join(UNIT_DIR, name)))
    assert "sampler3D" not in code


def test_the_loader_prepends_the_helper_byte_for_byte():
    """A consumer never copies hist(): the loader puts history.glsl in front
    of its fragment body. What it compiles is exactly version line, the
    file's bytes, the body, each under its own `#line 1`."""
    from dtouch.history_gl import GLSL_VERSION_LINE, history_glsl, with_history
    snippet = _read(os.path.join(UNIT_DIR, "history.glsl"))
    assert history_glsl() == snippet
    body = "layout(location = 0) out vec4 o;\nvoid main() { o = hist(vec2(0.5), 1.0); }\n"
    assert with_history(body) == (
        GLSL_VERSION_LINE + "#line 1\n" + snippet + "#line 1\n" + body)
    assert GLSL_VERSION_LINE == "#version 330 core\n"
    es = "#version 300 es\nprecision highp float;\n"
    assert with_history(body, version_line=es).startswith(es + "#line 1\n")


def test_the_helper_declares_exactly_the_documented_uniforms():
    from dtouch.history_gl import UNIFORMS
    snippet = _read(os.path.join(UNIT_DIR, "history.glsl"))
    declared = re.findall(r"^uniform (\w+) (u_\w+);", snippet, re.M)
    assert declared == [("sampler2D", "u_hist"), ("vec2", "u_histGrid"),
                        ("vec2", "u_histTile"), ("float", "u_histHead")]
    assert tuple(n for _, n in declared) == UNIFORMS
    readme = _read(os.path.join(UNIT_DIR, "README.md"))
    for _, name in declared:
        assert f"`{name}`" in readme


def test_the_unit_ships_in_the_package():
    assert '"shaders/history/*"' in _read(os.path.join(ROOT, "pyproject.toml"))


# ---------- 4. on a GL context ----------------------------------------------

@pytest.fixture
def ctx():
    try:
        import moderngl
        c = oscompat.create_gl_context(moderngl)
    except Exception as e:                    # noqa: BLE001
        pytest.skip(f"no GL context available (CI): {e}")
    yield c
    c.release()


# What a consumer writes: its own body, with hist() in front of it. u_lo/u_hi
# stretch v_uv so a draw can also ask for uv outside 0..1; u_perPixel makes
# the age grow by one slice per output column (a different moment per pixel).
READ_FRAG = """
uniform vec2 u_lo;
uniform vec2 u_hi;
uniform float u_age;
uniform float u_perPixel;
uniform float u_whole;
in vec2 v_uv;
layout(location = 0) out vec4 o;
void main() {
  float age = u_age + u_perPixel * floor(gl_FragCoord.x);
  vec2 uv = mix(u_lo, u_hi, v_uv);
  o = u_whole > 0.5 ? histSlice(uv, age) : hist(uv, age);
}
"""


class _Reader:
    """A consumer program plus a float target to read what hist() returns."""

    def __init__(self, ctx, hist, frag=None):
        import moderngl
        from dtouch.history_gl import history_source, with_history
        self.gl, self.ctx, self.hist = moderngl, ctx, hist
        self.prog = ctx.program(vertex_shader=history_source("quad.vert"),
                                fragment_shader=frag or with_history(READ_FRAG))
        self.vao = ctx.vertex_array(self.prog, [])
        self._fbo = {}

    def read(self, size, age=0.0, per_pixel=0.0, lo=(0.0, 0.0), hi=(1.0, 1.0),
             whole=False, bind=True):
        """hist() over a `size` target as float32 (h, w, 4), row 0 = v 0;
        histSlice() instead when `whole`. `bind=False` leaves the history's
        uniforms and texture unit as the caller set them."""
        if size not in self._fbo:
            tex = self.ctx.texture(size, 4, dtype="f4")
            self._fbo[size] = self.ctx.framebuffer(color_attachments=[tex])
        fbo = self._fbo[size]
        if bind:
            self.hist.bind(self.prog, 3)
        for name, v in (("u_age", float(age)), ("u_perPixel", float(per_pixel)),
                        ("u_lo", lo), ("u_hi", hi), ("u_whole", float(whole))):
            if name in self.prog:
                self.prog[name].value = v
        fbo.use()
        self.ctx.viewport = (0, 0, size[0], size[1])
        self.vao.render(self.gl.TRIANGLES, vertices=3)
        return np.frombuffer(fbo.read(components=4, dtype="f4"),
                             np.float32).reshape(size[1], size[0], 4)


def _stamp(j):
    """A flat colour that names frame j (distinct for j < 256)."""
    return (j % 256, (j * 7 + 3) % 256, 255 - j % 256, 255)


def _flat(ctx, rgba, size=(64, 36)):
    px = np.empty((size[1], size[0], 4), np.uint8)
    px[:] = rgba
    return ctx.texture(size, 4, px.tobytes())


def _tex(ctx, px):
    """An RGBA uint8 (h, w, 4) array as a LINEAR, clamped texture."""
    import moderngl
    t = ctx.texture((px.shape[1], px.shape[0]), 4, np.ascontiguousarray(px).tobytes())
    t.filter = (moderngl.LINEAR, moderngl.LINEAR)
    t.repeat_x = t.repeat_y = False
    return t


def _atlas(hist):
    """The whole atlas as uint8 (h, w, 4), row 0 = atlas y 0."""
    w, h = hist.size
    return np.frombuffer(hist.fbo.read(components=4), np.uint8).reshape(h, w, 4)


def _tile(hist, i):
    x, y, w, h = tile_rect(i, hist.tier)
    return _atlas(hist)[y:y + h, x:x + w]


@pytest.mark.parametrize("tier", ["full", "low"])
def test_every_age_returns_the_frame_written_that_long_ago(ctx, tier):
    """Acceptance 1. Frames stamped with their index go in one per frame; at
    every written frame, one draw reads every age (one per output column) and
    each must be the stamp of the frame written that many slices earlier.
    Runs past three full turns of the ring, so the wrap is covered."""
    from dtouch.history_gl import HistoryGL
    hist = HistoryGL(ctx, tier)
    rd = _Reader(ctx, hist)
    n, stride = hist.slices, hist.stride
    frames = n * stride * 3 + 5
    for j in range(frames):
        src = _flat(ctx, _stamp(j))
        wrote = hist.push(src)
        src.release()
        assert wrote == (j % stride == 0)
        if not wrote:
            continue
        got = np.rint(rd.read((n, 1), per_pixel=1.0)[0] * 255).astype(int)
        # before the ring has turned once, older ages hold the first frame
        want = [_stamp(max(0, j - a * stride)) for a in range(n)]
        assert got.tolist() == [list(s) for s in want], f"frame {j}"
    hist.release()


def test_an_age_past_the_ring_stays_on_the_oldest_slice(ctx):
    from dtouch.history_gl import HistoryGL
    hist = HistoryGL(ctx, "full")
    rd = _Reader(ctx, hist)
    for j in range(hist.slices * hist.stride):
        src = _flat(ctx, _stamp(j))
        hist.push(src)
        src.release()
    newest = (hist.slices - 1) * hist.stride
    for age, want in ((-4.0, newest), (-0.5, newest), (0.0, newest), (31.0, 0),
                      (31.6, 0), (32.0, 0), (500.0, 0)):
        for whole in (False, True):          # hist() and histSlice() alike
            got = np.rint(rd.read((2, 2), age=age, whole=whole)[0, 0] * 255).astype(int)
            assert got.tolist() == list(_stamp(want)), (age, whole)
    hist.release()


def test_a_slice_is_sampled_bilinearly(ctx):
    """Columns alternate black and white in a tile-sized frame. At a texel's
    centre hist() returns that texel; a quarter texel off the centre, three
    parts that texel and one part its neighbour."""
    from dtouch.history_gl import HistoryGL
    hist = HistoryGL(ctx, "low")
    rd = _Reader(ctx, hist)
    w, h = hist.tile
    px = np.zeros((h, w, 4), np.uint8)
    px[..., 3] = 255
    px[:, 1::2, :3] = 255
    hist.push(_tex(ctx, px))
    on = rd.read((w, h))[..., 0]                # one sample per texel centre
    assert (on == (px[..., 0] / 255.0)).all()
    # twice as wide: samples fall a quarter texel either side of each centre
    between = rd.read((2 * w, h))[h // 2, 2:-2, 0]
    assert np.abs(between[0::2] - np.where(px[0, 1:-1, 0] > 0, 0.75, 0.25)).max() < 0.01
    hist.release()


ODD = {"cols": 5, "rows": 3, "tile_w": 48, "tile_h": 28, "stride": 1}


def _odd_grid_round_trip(ctx, frag=None, uniforms=()):
    """Stamps through a 5 x 3 ring for four turns, every age checked after
    every write. Returns the first mismatch as (frame, got, want), or None."""
    from dtouch.history_gl import HistoryGL
    hist = HistoryGL(ctx, "odd")
    rd = _Reader(ctx, hist, frag)
    for name, v in uniforms:
        rd.prog[name].value = v
    assert hist.slices == 15
    bad = None
    for j in range(15 * 4 + 3):
        src = _flat(ctx, _stamp(j))
        hist.push(src)
        src.release()
        got = np.rint(rd.read((15, 1), per_pixel=1.0)[0] * 255).astype(int).tolist()
        want = [list(_stamp(max(0, j - a))) for a in range(15)]
        if got != want and bad is None:
            bad = (j, got, want)
    hist.release()
    return bad


def test_a_grid_that_is_not_a_power_of_two_indexes_right(ctx, monkeypatch):
    """The tile index is float maths in the shader (the shared units keep
    off integer %); 5 x 3 tiles has no power of two in it."""
    monkeypatch.setitem(HISTORY["tiers"], "odd", ODD)
    assert _odd_grid_round_trip(ctx) is None


@pytest.mark.parametrize("slop", [1.0 - 4e-7, 1.0 + 4e-7])
def test_the_tile_index_survives_a_divide_that_is_slightly_off(ctx, monkeypatch, slop):
    """A GPU's divide need not be correctly rounded, and this Mac's is too
    good to show it. So the reader's two divides are made wrong here, a few
    float32 steps low and then high, and every age must still find its tile.
    This is what the half added before each divide in histSlice is for."""
    from dtouch.history_gl import GLSL_VERSION_LINE, history_glsl
    sloppy, count = re.subn(r"floor\(([^;]*?) / ([\w.]+)\)",
                            r"floor(\1 / \2 * u_slop)", history_glsl())
    assert count == 2, "histSlice has two floored divides"
    assert np.float32(slop) != np.float32(1.0)
    frag = (GLSL_VERSION_LINE + "uniform float u_slop;\n" + sloppy
            + "#line 1\n" + READ_FRAG)
    monkeypatch.setitem(HISTORY["tiers"], "odd", ODD)
    assert _odd_grid_round_trip(ctx, frag, [("u_slop", slop)]) is None


def _checker_colour(i, cols):
    """Red and blue so that every tile differs from the one beside it and
    the one above it."""
    return (255, 0, 0, 255) if (i % cols + i // cols) % 2 == 0 else (0, 0, 255, 255)


@pytest.mark.parametrize("tier", ["full", "low"])
def test_neighbouring_tiles_never_bleed(ctx, tier):
    """Acceptance 2. Tiles alternate pure red and pure blue like a chess
    board. Every whole age, read over a dense grid of uv that runs past the
    0..1 edge on every side, must come back pure red or pure blue: any other
    value is a neighbour leaking through the bilinear tap."""
    from dtouch.history_gl import HistoryGL
    hist = HistoryGL(ctx, tier)
    rd = _Reader(ctx, hist)
    n, cols = hist.slices, layout(tier)["cols"]
    red, blue = _flat(ctx, (255, 0, 0, 255)), _flat(ctx, (0, 0, 255, 255))
    for i in range(n):
        src = red if _checker_colour(i, cols)[0] else blue
        for _ in range(hist.stride):
            hist.push(src)
    assert hist.head == 0                      # tile i holds colour i
    for i in range(n):
        assert _tile(hist, i)[0, 0].tolist() == list(_checker_colour(i, cols))
    # an odd-sized target, so samples land between texel centres as well
    size = (hist.tile[0] * 2 + 1, hist.tile[1] * 2 + 1)
    for age in range(n):
        got = rd.read(size, age=age, lo=(-0.25, -0.25), hi=(1.25, 1.25))
        r, g, b = got[..., 0], got[..., 1], got[..., 2]
        pure = ((r == 1.0) & (b == 0.0)) | ((r == 0.0) & (b == 1.0))
        assert pure.all() and (g == 0.0).all(), (
            f"age {age}: {int((~pure).sum())} purple samples")
        want = _checker_colour(tile_for_age(hist.head, age, n), cols)
        assert (r == (1.0 if want[0] else 0.0)).all(), f"age {age} read another tile"
    hist.release()


def test_hist_slice_rounds_a_fractional_k_to_one_whole_tile(ctx):
    """On the red and blue chess board: histSlice() with a k between two
    whole numbers must still return one pure tile, the nearest slice's, and
    the whole frame of it (a fractional tile index would shift the picture
    sideways into the next tile)."""
    from dtouch.history_gl import HistoryGL
    hist = HistoryGL(ctx, "low")
    rd = _Reader(ctx, hist)
    n, cols = hist.slices, layout("low")["cols"]
    red, blue = _flat(ctx, (255, 0, 0, 255)), _flat(ctx, (0, 0, 255, 255))
    for i in range(n):
        src = red if _checker_colour(i, cols)[0] else blue
        for _ in range(hist.stride):
            hist.push(src)
    size = (hist.tile[0] + 1, hist.tile[1] + 1)
    nearest = {0.5: 1, 3.5: 4, 2.4: 2, 2.6: 3, 6.999: 7, 7.001: 7, 14.5: 15,
               14.9: 15, -0.4: 0, 15.4: 15}
    for k, whole in nearest.items():
        got = rd.read(size, age=k, whole=True, lo=(-0.25, -0.25), hi=(1.25, 1.25))
        r, g, b = got[..., 0], got[..., 1], got[..., 2]
        pure = ((r == 1.0) & (b == 0.0)) | ((r == 0.0) & (b == 1.0))
        assert pure.all() and (g == 0.0).all(), f"k {k}: {int((~pure).sum())} impure samples"
        assert tile_for_age(hist.head, k, n) == tile_for_age(hist.head, whole, n)
        want = _checker_colour(tile_for_age(hist.head, k, n), cols)
        assert (r == (1.0 if want[0] else 0.0)).all(), f"k {k} read another tile"
    hist.release()


def test_an_infinite_age_stays_on_the_nearest_end(ctx):
    """inf - floor(inf) is NaN: an age that is not finite must be held to the
    ring before its fraction is taken, or the NaN lands in a consumer's
    float feedback buffer and stays there."""
    from dtouch.history_gl import HistoryGL
    hist = HistoryGL(ctx, "full")
    rd = _Reader(ctx, hist)
    for j in range(hist.slices * hist.stride):
        src = _flat(ctx, _stamp(j))
        hist.push(src)
        src.release()
    newest = (hist.slices - 1) * hist.stride
    for age, want in ((float("inf"), 0), (-float("inf"), newest), (1e30, 0), (-1e30, newest)):
        for whole in (False, True):
            got = rd.read((2, 2), age=age, whole=whole)
            assert np.isfinite(got).all(), (age, whole)
            assert np.rint(got[0, 0] * 255).astype(int).tolist() == list(_stamp(want)), (age, whole)
    hist.release()


def test_a_fractional_age_is_the_exact_mix_of_two_slices(ctx):
    """Acceptance 3."""
    from dtouch.history_gl import HistoryGL
    hist = HistoryGL(ctx, "full")
    rd = _Reader(ctx, hist)
    cols = [(200, 10, 30, 255), (20, 250, 90, 255), (5, 60, 240, 128)]
    for c in cols:                              # oldest first
        src = _flat(ctx, c)
        for _ in range(hist.stride):
            hist.push(src)
        src.release()
    slices = [np.array(c, np.float32) / np.float32(255) for c in reversed(cols)]
    for k in (0, 1):
        for f in (0.0, 0.125, 0.25, 0.5, 0.75, 0.9375):
            f32 = np.float32(f)
            want = slices[k] * (np.float32(1) - f32) + slices[k + 1] * f32
            got = rd.read((3, 3), age=k + f)
            assert np.abs(got - want).max() <= 1e-6, (k, f, got[0, 0], want)
    # a whole age is the stored slice itself: bit for bit on a GPU, and
    # to 1e-6 on llvmpipe (the Linux and Windows CI), which turns a byte
    # into a float as k * (1/255), one float32 step off k / 255; the next
    # slice is 1/255 away
    for k in (0, 1, 2):
        assert np.abs(rd.read((3, 3), age=float(k)) - slices[k]).max() <= 1e-6
    hist.release()


@pytest.mark.parametrize("tier", ["full", "low"])
def test_the_atlas_is_the_size_and_memory_the_table_says(ctx, tier):
    """Acceptance 4: one RGBA8 texture, tiles x tile size, LINEAR filtered,
    clamped, no mip chain."""
    import moderngl
    from dtouch.history_gl import HistoryGL
    hist = HistoryGL(ctx, tier)
    lay = layout(tier)
    assert hist.tex.filter == (moderngl.LINEAR, moderngl.LINEAR)
    assert hist.tex.repeat_x is False and hist.tex.repeat_y is False
    assert hist.tex.size == hist.size == (lay["atlas_w"], lay["atlas_h"])
    assert hist.tex.components == 4 and hist.tex.dtype == "f1"
    assert hist.nbytes == lay["bytes"]
    assert hist.nbytes == hist.tex.width * hist.tex.height * hist.tex.components
    assert len(hist.fbo.read(components=4)) == lay["bytes"]
    hist.release()


def test_the_low_tier_atlas_is_smaller_on_the_gpu_too(ctx):
    from dtouch.history_gl import HistoryGL
    full, low = HistoryGL(ctx, "full"), HistoryGL(ctx, "low")
    assert full.nbytes == 16_588_800 and low.nbytes == 3_686_400
    assert low.tex.width * low.tex.height < full.tex.width * full.tex.height
    low.release()
    full.release()


def test_the_first_frame_fills_every_slice(ctx):
    """No age ever reads a tile nobody wrote: the first frame goes into all
    of them, so an old age shows that frame instead of black."""
    from dtouch.history_gl import HistoryGL
    hist = HistoryGL(ctx, "full")
    src = _flat(ctx, (9, 99, 199, 255))
    assert hist.push(src) is True
    assert (_atlas(hist) == np.array([9, 99, 199, 255], np.uint8)).all()
    assert hist.head == 1
    hist.release()


def test_a_new_atlas_is_transparent_black(ctx):
    """Before the first push, hist() reads transparent black at every age.
    GL leaves a new texture's contents undefined and HistoryGL clears the
    atlas at build; the driver on the Mac this was written on hands out
    zeroed textures anyway, so this holds the result and cannot show the
    clear is what gives it."""
    from dtouch.history_gl import HistoryGL
    hist = HistoryGL(ctx, "low")
    assert (_atlas(hist) == 0).all()
    rd = _Reader(ctx, hist)
    assert (rd.read((16, 1), per_pixel=1.0) == 0.0).all()
    hist.release()


def test_a_first_push_that_raises_still_leaves_the_fill_to_the_next(ctx):
    """A source that cannot be drawn raises out of push(). The ring must not
    have moved: the next push is still the first write and fills every tile."""
    from dtouch.history_gl import HistoryGL
    hist = HistoryGL(ctx, "full")
    with pytest.raises(AttributeError):
        hist.push(object())
    assert (hist.ring.writes, hist.head, hist.phase) == (0, 0, 0.0)
    src = _flat(ctx, (9, 99, 199, 255))
    assert hist.push(src) is True
    assert (_atlas(hist) == np.array([9, 99, 199, 255], np.uint8)).all()
    assert hist.head == 1
    for _ in range(3):
        hist.push(src)
    rd = _Reader(ctx, hist)
    got = np.rint(rd.read((hist.slices, 1), per_pixel=1.0)[0] * 255).astype(int)
    assert (got == [9, 99, 199, 255]).all()
    hist.release()


def test_a_later_push_that_raises_is_retried_into_the_same_tile(ctx):
    from dtouch.history_gl import HistoryGL
    hist = HistoryGL(ctx, "full")
    a, b = _flat(ctx, (10, 20, 30, 255)), _flat(ctx, (200, 150, 100, 255))
    for _ in range(hist.stride * 3):
        hist.push(a)
    assert hist.head == 3 and hist.ring.due
    with pytest.raises(AttributeError):
        hist.push(None)
    assert hist.head == 3 and hist.ring.writes == 3 and hist.ring.due
    assert hist.push(b) is True                 # the write the failed push owed
    assert hist.head == 4
    assert _tile(hist, 3)[0, 0].tolist() == [200, 150, 100, 255]
    assert _tile(hist, 4)[0, 0].tolist() == [10, 20, 30, 255]
    hist.release()


def test_reset_refills_from_the_next_frame(ctx):
    from dtouch.history_gl import HistoryGL
    hist = HistoryGL(ctx, "full")
    old, new = _flat(ctx, (255, 255, 255, 255)), _flat(ctx, (1, 2, 3, 255))
    for _ in range(9):
        hist.push(old)
    hist.reset()
    assert hist.push(new) is True
    assert (_atlas(hist) == np.array([1, 2, 3, 255], np.uint8)).all()
    hist.release()


def test_a_source_the_size_of_a_tile_is_stored_byte_for_byte(ctx):
    from dtouch.history_gl import HistoryGL
    hist = HistoryGL(ctx, "low")
    w, h = hist.tile
    rng = np.random.default_rng(3)
    px = rng.integers(0, 256, (h, w, 4), dtype=np.uint8)
    hist.push(_tex(ctx, px))
    assert (_tile(hist, 0) == px).all()
    assert (_tile(hist, 7) == px).all()
    hist.release()


def _lines(size, period, offset, axis, on=(0,)):
    """Opaque black (h, w, 4) with white lines one texel thick across `axis`
    (0: columns, 1: rows) at offset + each of `on`, every `period` texels."""
    px = np.zeros((size[1], size[0], 4), np.uint8)
    px[..., 3] = 255
    for o in on:
        if axis == 0:
            px[:, (offset + o) % period::period, :3] = 255
        else:
            px[(offset + o) % period::period, :, :3] = 255
    return px


@pytest.mark.parametrize("axis", [0, 1])
def test_a_larger_source_is_averaged_down_not_point_sampled(ctx, axis):
    """A source four times the tile: each stored texel covers 4 x 4 source
    texels. Lines repeat black, white, white, black across each axis in
    turn, so the true average is mid grey, while one bilinear tap at the
    texel's centre reads white."""
    from dtouch.history_gl import HistoryGL
    hist = HistoryGL(ctx, "low")
    w, h = hist.tile
    hist.push(_tex(ctx, _lines((w * 4, h * 4), 4, 1, axis, on=(0, 1))))
    got = _tile(hist, 0)[..., :3].astype(int)
    assert np.abs(got - 127.5).max() <= 1.0, (got.min(), got.max())
    hist.release()


@pytest.mark.parametrize("size", [(320, 720), (1280, 180)])
def test_a_source_larger_on_one_axis_is_averaged_on_that_axis_alone(ctx, size):
    """Noise four times the tile on one axis and the tile's size on the
    other: each stored texel is the mean of the four source texels along the
    long axis, and nothing is mixed along the other."""
    from dtouch.history_gl import HistoryGL
    hist = HistoryGL(ctx, "low")
    w, h = hist.tile
    px = np.random.default_rng(5).integers(0, 256, (size[1], size[0], 4), dtype=np.uint8)
    hist.push(_tex(ctx, px))
    want = px.reshape(h, size[1] // h, w, size[0] // w, 4).mean(axis=(1, 3))
    got = _tile(hist, 0).astype(float)
    assert np.abs(got - want).max() <= 1.0, np.abs(got - want).max()
    hist.release()


@pytest.mark.parametrize("axis", [0, 1])
@pytest.mark.parametrize("ratio", [2, 4, 6, 8])
def test_a_source_up_to_eight_times_the_tile_is_a_true_average(ctx, ratio, axis):
    """One white line every `ratio` source texels, so every stored texel
    covers exactly one and the true mean is 255 / ratio wherever the line
    falls inside it. A tap pattern that skips source texels stores 0 for
    some offsets and too much for others. 6x is a 1920 x 1080 source into
    the low tier; 8x is 3840 x 2160 into the full one."""
    from dtouch.history_gl import HistoryGL
    hist = HistoryGL(ctx, "low")
    w, h = hist.tile
    size = (w * ratio, h) if axis == 0 else (w, h * ratio)
    for offset in range(ratio):
        hist.reset()
        src = _tex(ctx, _lines(size, ratio, offset, axis))
        hist.push(src)
        src.release()
        got = _tile(hist, 0)[..., :3].astype(float)
        assert np.abs(got - 255.0 / ratio).max() <= 1.0, (offset, got.min(), got.max())
    hist.release()


@pytest.mark.parametrize("axis", [0, 1])
def test_a_ratio_between_the_even_ones_still_reads_every_source_texel(ctx, axis):
    """Five times the tile: the taps do not sit where a plain mean needs them,
    so the weights are uneven, but a line at any offset still shows."""
    from dtouch.history_gl import HistoryGL
    hist = HistoryGL(ctx, "low")
    w, h = hist.tile
    size = (w * 5, h) if axis == 0 else (w, h * 5)
    for offset in range(5):
        hist.reset()
        src = _tex(ctx, _lines(size, 5, offset, axis))
        hist.push(src)
        src.release()
        got = _tile(hist, 0)[..., :3].astype(float)
        assert got.min() >= 0.5 * 51.0 and got.max() <= 1.7 * 51.0, (offset, got.min(), got.max())
    hist.release()


def test_past_eight_times_the_tile_fine_detail_aliases(ctx):
    """The limit the README states: four taps per axis are the most, so at
    twelve times the tile a one-texel line falls between them at some
    offsets and is stored as black."""
    from dtouch.history_gl import HistoryGL
    hist = HistoryGL(ctx, "low")
    w, h = hist.tile
    lows = []
    for offset in range(12):
        hist.reset()
        src = _tex(ctx, _lines((w * 12, h), 12, offset, 0))
        hist.push(src)
        src.release()
        lows.append(int(_tile(hist, 0)[..., 0].min()))
    assert min(lows) == 0 and max(lows) > 0, lows
    hist.release()


def test_the_write_reads_a_mipmapped_source_at_full_size(ctx):
    """A consumer's texture may carry a mip chain and a mipmap filter. The
    taps are placed for the full-size level, so that is the one read: here
    it is red and every smaller level is green."""
    import moderngl
    from dtouch.history_gl import HistoryGL
    hist = HistoryGL(ctx, "low")
    w, h = hist.tile[0] * 4, hist.tile[1] * 4
    src = _flat(ctx, (255, 0, 0, 255), (w, h))
    src.build_mipmaps()
    level = 1
    while max(w >> level, h >> level) >= 1:
        lw, lh = max(w >> level, 1), max(h >> level, 1)
        src.write(bytes([0, 255, 0, 255]) * (lw * lh), level=level)
        level += 1
    src.filter = (moderngl.LINEAR_MIPMAP_LINEAR, moderngl.LINEAR)
    hist.push(src)
    assert (_tile(hist, 0) == np.array([255, 0, 0, 255], np.uint8)).all()
    hist.release()


def test_write_taps_is_the_table_the_readme_gives():
    """(taps, uv step) per axis: one tap for a source no larger than the
    tile, else ceil(src / (2 x tile)) held to 2..4, spread evenly over one
    tile texel."""
    from dtouch.history import WRITE_TAPS_MAX, write_taps
    assert WRITE_TAPS_MAX == 4
    assert write_taps(320, 320) == (1, 0.0)
    assert write_taps(64, 320) == (1, 0.0)
    for src, n in ((321, 2), (640, 2), (1280, 2), (1281, 3), (1600, 3), (1920, 3),
                   (1921, 4), (2560, 4), (3840, 4), (10 ** 6, 4)):
        assert write_taps(src, 320) == (n, 1.0 / (n * 320)), src
    assert write_taps(1280, 480) == (2, 0.5 / 480)
    assert write_taps(3840, 480) == (4, 0.25 / 480)


def test_a_write_replaces_the_tile_even_with_blending_left_on(ctx):
    """A consumer that draws additively and leaves blending enabled must
    still get a tile equal to the frame, not the sum of two frames."""
    import moderngl
    from dtouch.history_gl import HistoryGL
    hist = HistoryGL(ctx, "low")
    a, b = _flat(ctx, (100, 100, 100, 255)), _flat(ctx, (60, 20, 90, 255))
    hist.push(a)                                # fills every tile with a
    ctx.enable(moderngl.BLEND)
    ctx.blend_func = moderngl.ONE, moderngl.ONE
    for _ in range(hist.stride):
        hist.push(b)                            # the second write: tile 1
    assert _tile(hist, 1)[0, 0].tolist() == [60, 20, 90, 255]
    assert _tile(hist, 2)[0, 0].tolist() == [100, 100, 100, 255]
    hist.release()


def test_a_write_leaves_blending_off_and_the_atlas_bound(ctx):
    """What push() does to GL state, so a consumer knows what to set again."""
    import moderngl
    from dtouch.history_gl import HistoryGL
    hist = HistoryGL(ctx, "low")
    rd = _Reader(ctx, hist)
    rd.read((2, 2))                             # builds the reader's target
    src = _flat(ctx, (60, 20, 90, 255))
    ctx.enable(moderngl.BLEND)
    ctx.blend_func = moderngl.ONE, moderngl.ONE
    assert hist.push(src) is True
    assert ctx.fbo.glo == hist.fbo.glo
    # a draw over a grey target: additive blending, still on, would add to it
    rd._fbo[(2, 2)].clear(0.25, 0.25, 0.25, 0.25)
    got = np.rint(rd.read((2, 2))[0, 0] * 255).astype(int)
    assert got.tolist() == [60, 20, 90, 255]
    hist.release()


def test_a_write_leaves_its_source_on_texture_unit_0(ctx):
    """More of what push() does to GL state. A texture the consumer bound on
    unit 0 before push() is replaced by the pushed source, so textures are
    bound after push(); hist.bind() after push() may use unit 0."""
    import moderngl
    from dtouch.history_gl import HistoryGL, history_source
    hist = HistoryGL(ctx, "low")
    rd = _Reader(ctx, hist)
    own = _flat(ctx, (0, 255, 0, 255))
    a, b = _flat(ctx, (10, 20, 30, 255)), _flat(ctx, (200, 150, 100, 255))
    prog = ctx.program(
        vertex_shader=history_source("quad.vert"),
        fragment_shader="#version 330 core\nuniform sampler2D u_tex;\nin vec2 v_uv;\n"
                        "layout(location = 0) out vec4 o;\n"
                        "void main() { o = texture(u_tex, v_uv); }\n")
    vao = ctx.vertex_array(prog, [])
    out = ctx.framebuffer(color_attachments=[ctx.texture((2, 2), 4)])

    def unit0():
        prog["u_tex"].value = 0
        out.use()
        vao.render(moderngl.TRIANGLES, vertices=3)
        return np.frombuffer(out.read(components=4), np.uint8)[:4].tolist()

    hist.push(a)                                # the first write
    own.use(0)
    assert unit0() == [0, 255, 0, 255]
    for _ in range(hist.stride - 1):
        assert hist.push(b) is False            # no write: unit 0 untouched
        assert unit0() == [0, 255, 0, 255]
    assert hist.push(b) is True
    assert unit0() == [200, 150, 100, 255]      # the pushed source, not `own`
    hist.bind(rd.prog, 0)                       # after push: the atlas on unit 0
    got = np.rint(rd.read((2, 1), per_pixel=1.0, bind=False)[0] * 255).astype(int)
    assert got.tolist() == [[200, 150, 100, 255], [10, 20, 30, 255]]
    hist.release()


def test_a_write_lands_with_back_face_culling_on(ctx):
    import moderngl
    from dtouch.history_gl import HistoryGL
    hist = HistoryGL(ctx, "low")
    a, b = _flat(ctx, (10, 20, 30, 255)), _flat(ctx, (200, 150, 100, 255))
    ctx.enable(moderngl.CULL_FACE)
    ctx.cull_face = "back"
    try:
        hist.push(a)
        for _ in range(hist.stride):
            hist.push(b)
    finally:
        ctx.disable(moderngl.CULL_FACE)
    assert (_tile(hist, 0) == np.array([10, 20, 30, 255], np.uint8)).all()
    assert (_tile(hist, 1) == np.array([200, 150, 100, 255], np.uint8)).all()
    hist.release()


@pytest.mark.parametrize("state", ["cull front", "wireframe", "rasterizer discard"])
def test_the_states_the_docs_say_lose_a_write_do(ctx, state):
    """The other half of push()'s docstring: under these the triangle is not
    rasterized, the tile keeps the older frame and push() still says True."""
    import moderngl
    from dtouch.history_gl import HistoryGL
    hist = HistoryGL(ctx, "low")
    a, b = _flat(ctx, (10, 20, 30, 255)), _flat(ctx, (200, 150, 100, 255))
    for _ in range(hist.stride):
        hist.push(a)
    try:
        if state == "cull front":
            ctx.enable(moderngl.CULL_FACE)
            ctx.cull_face = "front"
        elif state == "wireframe":
            ctx.wireframe = True
        else:
            ctx.enable(moderngl.RASTERIZER_DISCARD)
        assert hist.push(b) is True
    finally:
        ctx.cull_face = "back"
        ctx.wireframe = False
        ctx.disable(moderngl.CULL_FACE | moderngl.RASTERIZER_DISCARD)
    assert hist.head == 2
    assert (_tile(hist, 1) == np.array([10, 20, 30, 255], np.uint8)).all()
    hist.release()


def test_a_scissor_set_while_the_atlas_is_bound_does_not_clip_later_writes(ctx):
    """push() leaves the atlas's framebuffer bound, and moderngl keeps the
    scissor per framebuffer: a consumer that sets ctx.scissor before binding
    its own target has set it on the atlas."""
    from dtouch.history_gl import HistoryGL
    hist = HistoryGL(ctx, "low")
    a, b = _flat(ctx, (10, 20, 30, 255)), _flat(ctx, (200, 150, 100, 255))
    hist.push(a)
    ctx.scissor = (0, 0, 1, 1)
    for _ in range(hist.stride):
        hist.push(b)
    assert (_tile(hist, 1) == np.array([200, 150, 100, 255], np.uint8)).all()
    hist.reset()
    ctx.scissor = (0, 0, 1, 1)
    hist.push(b)                                # the fill of every tile
    assert (_atlas(hist) == np.array([200, 150, 100, 255], np.uint8)).all()
    hist.release()


def test_bind_sets_every_helper_uniform(ctx):
    from dtouch.history_gl import HistoryGL, UNIFORMS
    hist = HistoryGL(ctx, "low")
    rd = _Reader(ctx, hist)
    src = _flat(ctx, (1, 1, 1, 255))
    for _ in range(hist.stride * 3):
        hist.push(src)
    for name in UNIFORMS:
        assert name in rd.prog, f"{name} is live in a shader that calls hist()"
    hist.bind(rd.prog, 5)
    assert rd.prog["u_hist"].value == 5
    assert tuple(rd.prog["u_histGrid"].value) == (4.0, 4.0)
    assert tuple(rd.prog["u_histTile"].value) == (320.0, 180.0)
    assert rd.prog["u_histHead"].value == float(hist.head) == 3.0
    hist.release()


def test_bind_skips_a_program_that_never_reads_history(ctx):
    from dtouch.history_gl import HistoryGL, history_source
    hist = HistoryGL(ctx, "low")
    prog = ctx.program(
        vertex_shader=history_source("quad.vert"),
        fragment_shader="#version 330 core\nlayout(location = 0) out vec4 o;\n"
                        "void main() { o = vec4(1.0); }\n")
    hist.bind(prog, 0)                          # no uniform to set: no error
    hist.release()


def test_the_unit_compiles_under_330_core(ctx):
    from dtouch.history_gl import history_source, with_history
    assert history_source("write.frag").startswith("#version 330 core\n#line 1\n")
    ctx.program(vertex_shader=history_source("quad.vert"),
                fragment_shader=history_source("write.frag")).release()
    ctx.program(vertex_shader=history_source("quad.vert"),
                fragment_shader=with_history(READ_FRAG)).release()


def test_history_survives_a_foreign_context(ctx):
    """Another moderngl context made later becomes the current one. push()
    and bind() must still land in the history's own context."""
    import moderngl
    from dtouch.history_gl import HistoryGL
    hist = HistoryGL(ctx, "low")
    rd = _Reader(ctx, hist)
    a, b = _flat(ctx, (10, 20, 30, 255)), _flat(ctx, (200, 150, 100, 255))
    other = oscompat.create_gl_context(moderngl)
    try:
        junk = other.framebuffer(color_attachments=[other.texture((1280, 720), 4)])
        junk.use()
        other.clear(0.0, 1.0, 0.0, 1.0)
        hist.push(a)
        for _ in range(hist.stride):
            hist.push(b)
        seen = np.frombuffer(junk.read(components=4), np.uint8)
        assert (seen.reshape(-1, 4) == (0, 255, 0, 255)).all(), (
            "the history drew into the foreign context")
        hist.bind(rd.prog, 6)                   # the foreign one is current
        with ctx:
            assert _tile(hist, 0)[5, 5].tolist() == [10, 20, 30, 255]
            assert _tile(hist, 1)[5, 5].tolist() == [200, 150, 100, 255]
            got = np.rint(rd.read((2, 1), per_pixel=1.0, bind=False)[0] * 255).astype(int)
        assert got.tolist() == [[200, 150, 100, 255], [10, 20, 30, 255]], (
            "bind() put the atlas on the foreign context's texture unit")
    finally:
        other.release()
    hist.release()


def test_push_feeds_the_ring_its_frame_time(ctx):
    from dtouch.history_gl import HistoryGL
    hist = HistoryGL(ctx, "full")
    src = _flat(ctx, (1, 2, 3, 255))
    for _ in range(400):
        hist.push(src, 1 / 60.0)
    assert hist.slice_s == pytest.approx(2 / 60.0, rel=0.01)
    assert hist.age_of(0.5) == pytest.approx(0.5 / hist.slice_s - hist.phase)
    assert hist.phase in (0.0, 0.5)
    hist.release()


def test_a_delay_in_seconds_is_the_same_moment_on_every_frame(ctx):
    """The recipe AGENTS.md gives a mode: push(tex, dt) then age_of(seconds).
    Frame j is a flat grey of value j, so a mix of two slices reads as a
    frame number. One second back must read j - 30 on write frames and on
    the frames between them alike (the phase is what makes those agree)."""
    from dtouch.history_gl import HistoryGL
    hist = HistoryGL(ctx, "full")
    rd = _Reader(ctx, hist)
    for j in range(140):
        src = _flat(ctx, (j, j, j, 255))
        hist.push(src, 1 / 30.0)
        src.release()
        if j < 64:
            continue
        got = rd.read((2, 2), age=hist.age_of(1.0))[0, 0, 0] * 255.0
        assert got == pytest.approx(j - 30, abs=1e-3), (j, hist.phase)
    hist.release()


def test_release_is_idempotent(ctx):
    from dtouch.history_gl import HistoryGL
    hist = HistoryGL(ctx, "low")
    hist.release()
    hist.release()
    assert hist.tex is None and hist.fbo is None


def test_release_frees_all_four_gl_objects(ctx):
    import moderngl
    from dtouch.history_gl import HistoryGL
    hist = HistoryGL(ctx, "low")
    held = {n: getattr(hist, n) for n in ("vao", "prog", "fbo", "tex")}
    hist.release()
    for name, obj in held.items():
        assert getattr(hist, name) is None, name
        assert isinstance(obj.mglo, moderngl.InvalidObject), f"{name} was not released"


def test_release_after_the_context_is_gone_does_not_raise():
    try:
        import moderngl
        own = oscompat.create_gl_context(moderngl)
    except Exception as e:                    # noqa: BLE001
        pytest.skip(f"no GL context available (CI): {e}")
    from dtouch.history_gl import HistoryGL
    hist = HistoryGL(own, "low")
    own.release()
    hist.release()
    assert hist.tex is None


def test_release_frees_its_own_objects_not_a_foreign_contexts(ctx):
    """GL names are per context: deleting the atlas while another context is
    current would delete that context's texture of the same name."""
    import moderngl
    from dtouch.history_gl import HistoryGL
    hist = HistoryGL(ctx, "low")
    other = oscompat.create_gl_context(moderngl)
    try:
        texs = [other.texture((8, 8), 4, bytes([200]) * 256) for _ in range(6)]
        fbos = [other.framebuffer(color_attachments=[t]) for t in texs]
        assert other.error == "GL_NO_ERROR"
        hist.release()
        for i, (t, f) in enumerate(zip(texs, fbos)):
            t.write(bytes([77]) * 256)
            px = np.frombuffer(f.read(components=4), np.uint8)
            assert other.error == "GL_NO_ERROR", f"foreign object {i} was deleted"
            assert (px == 77).all(), f"foreign texture {i} was damaged"
    finally:
        other.release()


def test_an_unknown_tier_is_refused(ctx):
    from dtouch.history_gl import HistoryGL
    with pytest.raises(KeyError):
        HistoryGL(ctx, "ultra")


# One push that writes (the blit into one tile, then glFinish), best of 100,
# as a multiple of the suite's reference pass (tests/conftest.py). Measured
# on an M4 Max over six runs at load average 8 to 10 on 14 cores: 0.43x to
# 0.59x (0.15 to 0.20 ms against a 0.31 to 0.37 ms reference; the GL timer
# query put the blit itself at 0.08 to 0.14 ms). The budget is PERF_MARGIN x
# this.
PUSH_RATIO = 0.55


def test_a_write_costs_a_fraction_of_a_frame(ctx, perf_reference, capsys):
    """Acceptance 5. The blit of a 1280 x 720 source into one 480 x 270
    tile, measured with a GL timer query and by the clock, against the
    suite's reference pass."""
    from conftest import assert_within, skip_if_contended, skip_if_software_gl
    from dtouch.history_gl import HistoryGL
    skip_if_contended()
    skip_if_software_gl(ctx)
    import time
    hist = HistoryGL(ctx, "full")
    rng = np.random.default_rng(0)
    src = _tex(ctx, rng.integers(0, 256, (720, 1280, 4), dtype=np.uint8))
    hist.push(src)
    ctx.finish()
    q = ctx.query(time=True)
    gpu, wall = [], []
    for i in range(240):
        t0 = time.perf_counter()
        with q:
            wrote = hist.push(src)
        ctx.finish()
        dt = (time.perf_counter() - t0) * 1000.0
        if wrote and i >= 40:
            gpu.append(q.elapsed / 1e6)
            wall.append(dt)
    hist.release()
    best = float(np.min(wall))
    with capsys.disabled():
        print(f"\n[history] write 1280x720 -> one 480x270 tile: GPU {np.median(gpu):.3f} ms "
              f"(timer query, median of {len(gpu)}), wall with glFinish best {best:.3f} "
              f"median {np.median(wall):.3f} ms; reference pass {perf_reference:.3f} ms")
    assert_within(best, PUSH_RATIO, perf_reference, "history write")
