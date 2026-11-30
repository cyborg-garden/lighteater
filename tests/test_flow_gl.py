"""dtouch/shaders/flow/: the flow unit's browser-shared files and GLSL host.

Holds:
  1. the numpy twin and the GLSL passes agree within tolerance, frame by
     frame, over a noisy sweep and a long hold (the brief's check 5);
  2. every file is marked browser-shared, carries no host lines, stays
     inside GLSL 3.30 and ES 3.00 (check 6) and compiles under 330 core;
     the directory holds exactly what its README lists; every uniform a
     pass declares is set by dtouch/flow_gl.py;
  3. luma.frag and fit.frag (the host-has-a-texture entry) match flow_luma
     and the twin's brightness fit;
  4. a consumer shader that prepends flow.glsl reads the three fields;
  5. the unit keeps to its own context;
  6. what a frame costs (check 7), as a ratio to the suite's reference pass.

The behaviour checks (1-4 of the brief) run on both hosts in
tests/test_flow.py.
"""
import os
import re
import time

import numpy as np
import pytest

from dtouch import flow as F
from dtouch import oscompat
from dtouch.flow import FLOW_H, FLOW_W, FlowField, flow_luma, flow_mask

from conftest import assert_within, skip_if_contended, skip_if_software_gl
from flow_scenes import (CAM, DT, BodyScene, DotScene, backdrop, disc,
                         texels_per_frame, to_bgr, window_room)
from test_physarum_gl import _lint_es300

moderngl = pytest.importorskip("moderngl")
from dtouch import flow_gl                                       # noqa: E402
from dtouch.flow_gl import (FLOW_DIR, INCLUDE, PASSES, FlowGL,   # noqa: E402
                            FlowGLUnavailable, flow_include, flow_source)

MARK = "browser-shared: dtouch/shaders/flow"
SHADERS = sorted(n for n in os.listdir(FLOW_DIR)
                 if n.endswith((".frag", ".vert", ".glsl")))
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _read(name):
    with open(os.path.join(FLOW_DIR, name), "r", encoding="utf-8") as fh:
        return fh.read()


@pytest.fixture
def gl():
    """A unit on its own context. Skips only where no GL context can be made
    at all; with one to be had, a unit that fails to build fails the test."""
    try:
        oscompat.create_gl_context(moderngl).release()
    except Exception as e:                    # noqa: BLE001
        pytest.skip(f"no GL context available (CI): {e}")
    unit = FlowGL()
    yield unit
    unit.release()


# ---------- 1. the two hosts agree ----------

# The twin is float32 throughout; the GPU publishes half floats, and how a
# GPU rounds into one is its own business (the development Mac truncates).
# So the two hosts differ by one half-float rounding a frame, on top of
# float32 summation order. Measured worst gaps on that Mac: flow 0.003
# texels a frame (0.011 at 10 texels a frame), energy 0.005 (its floor is
# a 0.004 step), charge 0.006 (a rounding a frame through a 1.5 s fill).
# A wrong tap, weight or sign moves the flow by tenths of a texel.
FLOW_TOL = 0.01       # fine texels a frame, per texel
HALF_STEP = 2.0 ** -12  # half a half-float step below 1.0
FAST_FLOW_TOL = 0.03  # the same, in a sweep of 8 texels a frame
ENERGY_TOL = 0.01     # 0..1
CHARGE_TOL = 0.015    # 0..1


def _both(gl, frames, mattes, check_every=1):
    """Run both hosts over the same frames. Returns the twin, the worst
    per-texel gap per field, and the largest value each field reached (so a
    test can show its scene exercised that field)."""
    twin = FlowField()
    worst = {"flow": 0.0, "energy": 0.0, "charge": 0.0}
    peak = dict(worst)
    for k, (frame, matte) in enumerate(zip(frames, mattes)):
        luma, mask = flow_luma(frame), flow_mask(matte)
        twin.step_luma(luma, mask, DT)
        gl.step_luma(luma, mask, DT)
        if k % check_every:
            continue
        a, b = twin.fields(), gl.fields()
        worst["flow"] = max(worst["flow"], float(np.abs(
            texels_per_frame(a["flow"]) - texels_per_frame(b["flow"])).max()))
        peak["flow"] = max(peak["flow"], float(np.abs(texels_per_frame(a["flow"])).max()))
        for name in ("energy", "charge"):
            worst[name] = max(worst[name], float(np.abs(a[name] - b[name]).max()))
            peak[name] = max(peak[name], float(a[name].max()))
    return twin, worst, peak


def test_the_numpy_twin_and_the_glsl_passes_agree_on_a_noisy_sweep(gl):
    """A dot holds, then accelerates across a noisy room, slow to fast (both
    scales and the hand-over between them), under a matte that follows it."""
    scene = DotScene(r=7.0)
    rng = np.random.default_rng(9)
    frames, mattes, x = [], [], 20.0
    for i in range(60):
        x += 0.25 * max(0, (i - 10) // 5)        # hold, then up to 2.25 texels a frame
        y = 58.0 + 0.4 * max(0, i - 15)
        frames.append(scene.frame(x, y, 0.01, rng))
        mattes.append(scene.matte(x, y))
    _, worst, peak = _both(gl, frames, mattes)
    assert peak["flow"] > 1.5 and peak["energy"] > 0.5 and peak["charge"] > 0.2, peak
    assert worst["flow"] <= FLOW_TOL, worst
    assert worst["energy"] <= ENERGY_TOL and worst["charge"] <= CHARGE_TOL, worst


def test_the_two_hosts_agree_through_a_fast_sweep(gl):
    scene = DotScene(r=12.0)
    frames = [scene.frame(20.0 + 8.0 * i, 58.0) for i in range(18)]
    _, worst, peak = _both(gl, frames, [None] * len(frames))
    assert peak["flow"] > 6.0, peak
    assert worst["flow"] <= FAST_FLOW_TOL, worst
    assert worst["energy"] <= ENERGY_TOL and worst["charge"] <= CHARGE_TOL, worst


def test_the_two_hosts_do_not_drift_apart_over_a_long_hold(gl):
    """Ten seconds: a held pose charges, moves, and holds again."""
    scene = DotScene(r=7.0)
    frames, mattes = [], []
    for i in range(300):
        x = 60.0 + (min(max(i - 120, 0), 30) * 1.5)       # still, 1 s of motion, still
        frames.append(scene.frame(x, 58.0))
        mattes.append(scene.matte(x, 58.0))
    _, worst, peak = _both(gl, frames, mattes, check_every=3)
    assert peak["charge"] > 0.99 and peak["flow"] > 1.0, peak
    assert worst["flow"] <= FLOW_TOL, worst
    assert worst["energy"] <= ENERGY_TOL and worst["charge"] <= CHARGE_TOL, worst


def test_the_two_hosts_agree_on_a_big_flat_body_under_its_matte(gl):
    """The fill: a torso-sized flat body holds, slides and stops under its
    own matte, in sensor noise, so tensor.frag, spread.frag and merge.frag's
    read of them carry its edge's motion inside on both hosts alike."""
    scene = BodyScene(r=30.0, shade=0.08, wall=0.60)
    rng = np.random.default_rng(17)
    frames, mattes, x = [], [], 50.0
    for i in range(50):
        x += 0.0 if i < 10 or i >= 40 else 1.0 + 0.1 * (i - 10)
        frames.append(scene.frame(x, 58.0, 0.01, rng))
        mattes.append(scene.matte(x, 58.0))
    twin, worst, peak = _both(gl, frames, mattes)
    assert peak["flow"] > 3.0 and peak["charge"] > 0.1, peak
    assert worst["flow"] <= FAST_FLOW_TOL, worst
    assert worst["energy"] <= ENERGY_TOL and worst["charge"] <= CHARGE_TOL, worst
    # and the inside really was filled: the body's centre was moving
    twin.reset()
    for frame, matte in zip(frames[:30], mattes[:30]):
        twin.step(frame, matte, DT)
    assert texels_per_frame(twin.flow)[58, int(round(50.0 + sum(
        1.0 + 0.1 * (i - 10) for i in range(10, 30)))), 0] > 1.5


def test_the_two_hosts_agree_through_exposure_pumping_on_a_scene_that_clips(gl):
    """A dot sweeps past a blown-out window while the exposure pumps 6% up
    and down: the row blur's clipped, fitted last frame is the twin's."""
    light, _ = window_room(*CAM)
    k = CAM[0] / float(FLOW_W)
    frames = []
    for i in range(40):
        a = disc(*CAM, (30.0 + 2.5 * i) * k, 90.0 * k, 7.0 * k)
        gain = 1.0 + 0.06 * np.sin(i * 1.3)
        frames.append(to_bgr((light * (1.0 - a) + 0.9 * a) * gain))
    assert (frames[0] == 255).mean() > 0.1 and (frames[0] < 250).mean() > 0.5
    _, worst, peak = _both(gl, frames, [None] * len(frames))
    assert peak["flow"] > 1.5, peak
    assert worst["flow"] <= FLOW_TOL, worst
    assert worst["energy"] <= ENERGY_TOL and worst["charge"] <= CHARGE_TOL, worst


# ---------- 2. the shared-shader contract ----------

def test_the_unit_holds_exactly_what_its_readme_lists():
    have = set(os.listdir(FLOW_DIR))
    assert have == {"README.md", "flow.json", "flow.vert", INCLUDE} | {
        p + ".frag" for p in PASSES}
    readme = _read("README.md")
    for name in have - {"README.md"}:
        assert f"`{name}`" in readme, f"{name} is listed in the README"
    for key in F.TABLE:
        assert f"`{key}`" in readme, f"flow.json's {key} is named in the README"
    for name in SHADERS:
        for uname in re.findall(r"^uniform \w+ (u_\w+);", _read(name), re.M):
            assert f"`{uname}`" in readme, f"{name}: {uname} is in the README"


@pytest.mark.parametrize("name", SHADERS)
def test_shader_is_marked_and_stays_inside_glsl_es_300(name):
    src = _read(name)
    assert MARK in src, f"{name} is marked as browser-shared"
    assert "#version" not in src and "precision " not in src, name
    code = _lint_es300(name, src)
    assert "sampler3D" not in code


def test_every_pass_compiles_under_330_core(gl):
    assert set(gl.prog) == set(PASSES)
    for name in PASSES:
        assert flow_source(name + ".frag").startswith("#version 330 core\n#line 1\n")


def test_every_uniform_a_pass_declares_is_set_by_the_host():
    py = open(os.path.join(ROOT, "dtouch", "flow_gl.py"), encoding="utf-8").read()
    for key in PASSES:
        for uname in re.findall(r"^uniform \w+ (u_\w+);", _read(key + ".frag"), re.M):
            assert f'"{uname}"' in py, f"{key}.frag: {uname} is set by flow_gl.py"


def test_the_include_declares_the_three_samplers_and_nothing_host_specific():
    src = _read(INCLUDE)
    assert re.findall(r"^uniform sampler2D (u_\w+);", src, re.M) == [
        "u_flow", "u_energy", "u_charge"]
    for fn in ("flowAt", "flowSpeed", "flowEnergy", "flowCharge"):
        assert re.search(rf"\b{fn}\(vec2 uv\)", src), fn
    assert "void main" not in src


def test_no_em_dashes_in_the_unit():
    for name in os.listdir(FLOW_DIR):
        assert "—" not in _read(name), name
    for f in ("flow.py", "flow_gl.py", "flow_looks.py"):
        with open(os.path.join(ROOT, "dtouch", f), encoding="utf-8") as fh:
            assert "—" not in fh.read(), f


def test_a_frame_is_ten_draws_and_thirteen_with_a_matte(gl, monkeypatch):
    """The README's pass order, once a last frame exists."""
    frame = to_bgr(backdrop(416, 234))
    matte = np.ones((234, 416), np.float32)
    gl.step(frame, None, DT)                  # the first frame primes both slots
    drawn = []
    real = gl._draw
    monkeypatch.setattr(gl, "_draw", lambda key, *a: (drawn.append(key), real(key, *a)))
    gl.step(frame, None, DT)
    head = ["blur", "blur", "blur", "blur", "grad", "solve", "grad", "solve", "pick"]
    assert drawn == head + ["merge"]
    del drawn[:]
    gl.step(frame, matte, DT)
    assert drawn == head + ["tensor", "spread", "spread", "merge"]


# ---------- 3. luma.frag: the host-has-a-texture entry ----------

def test_luma_frag_matches_flow_luma_on_a_camera_texture(gl):
    """A tinted 720p picture uploaded as a texture, its brightness pumping
    while a dot sweeps: luma.frag's plane lands within 2 levels of
    flow_luma's, fit.frag's gain and lift are the twin's fit of the same two
    planes, and the flow that follows reads the dot the same way."""
    scene = DotScene(cam=(1280, 720), r=7.0)
    tint = np.array([0.35, 1.0, 0.7], np.float32)          # B, G, R
    with gl.ctx:
        cam = gl.ctx.texture((1280, 720), 3, dtype="f1")
        cam.filter = (moderngl.LINEAR, moderngl.LINEAR)
        cam.repeat_x = cam.repeat_y = False
    twin = FlowField()

    def plane(slot):
        with gl.ctx:
            return np.frombuffer(gl.src[slot][1].read(components=1, dtype="f4"),
                                 np.float32).reshape(FLOW_H, FLOW_W).copy()
    try:
        for i in range(12):
            pump = 1.0 - 0.04 * (i % 3)                     # 1, 0.96, 0.92, 1, ...
            frame = (scene.frame(40.0 + 2.0 * i, 58.0) * tint * pump).astype(np.uint8)
            with gl.ctx:
                cam.write(np.ascontiguousarray(frame[..., ::-1]).tobytes())   # RGB
            gl.step_texture(cam, None, DT)
            twin.step(frame, None, DT)
            drawn, last = plane(1 - gl._i), plane(gl._i)    # _i has flipped
            assert np.abs(drawn - flow_luma(frame)).max() < 2.0 / 255.0
            with gl.ctx:
                fit = np.frombuffer(gl.f_fit.read(components=2, dtype="f4"), np.float32)
            want = F.fit_brightness(drawn, last if i else drawn)
            assert np.abs(fit - want).max() < 2e-4, (i, fit, want)
            if i % 3:
                assert abs(float(fit[0]) - (0.96 if i % 3 == 1 else 0.92 / 0.96)) < 0.02
        a, b = texels_per_frame(twin.flow), texels_per_frame(gl.fields()["flow"])
        foot = scene.footprint(40.0 + 2.0 * 11, 58.0)
        assert a[foot, 0].mean() > 1.5
        assert abs(a[foot, 0].mean() - b[foot, 0].mean()) < 0.1
    finally:
        with gl.ctx:
            cam.release()


def test_the_two_entries_can_be_mixed_without_losing_the_last_frame(gl):
    """A frame by step_texture, then one by step: the fit for the second is
    drawn on the GPU, where the last luma plane is."""
    frame = to_bgr(backdrop(*CAM, contrast=0.5, level=0.4))
    with gl.ctx:
        cam = gl.ctx.texture(CAM, 3, dtype="f1")
        cam.filter = (moderngl.LINEAR, moderngl.LINEAR)
        cam.repeat_x = cam.repeat_y = False
        cam.write(np.ascontiguousarray(frame[..., ::-1]).tobytes())
    try:
        gl.step_texture(cam, None, DT)
        brighter = np.clip(frame.astype(np.float32) * 1.08, 0, 255).astype(np.uint8)
        f = gl.step(brighter, None, DT).fields()
        assert not np.abs(f["flow"]).any(), "an 8% gain step is not motion"
        with gl.ctx:
            gain = np.frombuffer(gl.f_fit.read(components=2, dtype="f4"), np.float32)[0]
        # luma.frag's taps smooth a little more than flow_luma's box, which
        # the fit reads as about a percent of gain on top of the step
        assert abs(float(gain) - 1.08) < 0.03
    finally:
        with gl.ctx:
            cam.release()


# ---------- 4. a consumer shader ----------

_CONSUMER = """
in vec2 v_uv;
layout(location = 0) out vec4 o;
void main() {
  o = vec4(flowAt(v_uv), flowEnergy(v_uv), flowCharge(v_uv));
}
"""

_SPEED = """
in vec2 v_uv;
layout(location = 0) out vec4 o;
void main() { o = vec4(flowSpeed(v_uv), 0.0, 0.0, 1.0); }
"""


def _consume(gl, body, first_unit):
    """Draw a consumer (flow.glsl + body) at the flow grid; RGBA float32."""
    with gl.ctx:
        prog = gl.ctx.program(
            vertex_shader=flow_source("flow.vert"),
            fragment_shader=flow_gl.GLSL_VERSION_LINE + flow_include() + body)
        vao = gl.ctx.vertex_array(prog, [])
        tex = gl.ctx.texture((FLOW_W, FLOW_H), 4, dtype="f4")
        fbo = gl.ctx.framebuffer(color_attachments=[tex])
        try:
            nxt = gl.bind(prog, first_unit)
            fbo.use()
            vao.render(moderngl.TRIANGLES, vertices=3)
            out = np.frombuffer(fbo.read(components=4, dtype="f4"),
                                np.float32).reshape(FLOW_H, FLOW_W, 4).copy()
        finally:
            for obj in (fbo, tex, vao, prog):
                obj.release()
    return out, nxt


def _lit_unit(gl):
    """Step the unit until all three fields are lit at once: one dot holds
    still (charge) while another sweeps (flow, energy)."""
    still, mover = DotScene(r=7.0), DotScene(r=7.0)
    hold = disc(*CAM, 150.0 * still.k, 30.0 * still.k, 7.0 * still.k)
    for i in range(30):
        x = 40.0 + 2.0 * max(0, i - 18)
        frame = mover.frame(x, 80.0).astype(np.float32)
        frame = to_bgr((frame[..., 0] / 255.0) * (1.0 - hold) + 0.85 * hold)
        gl.step(frame, np.maximum(still.matte(150.0, 30.0), mover.matte(x, 80.0)), DT)
    f = gl.fields()
    assert np.abs(f["flow"]).max() > 0 and f["energy"].max() > 0
    assert f["charge"].max() > 0.5
    return f


def test_a_consumer_that_prepends_flow_glsl_reads_the_three_fields(gl):
    f = _lit_unit(gl)
    out, nxt = _consume(gl, _CONSUMER, first_unit=2)
    assert nxt == 5
    # the stored texels, to within half a half-float step: a GPU filters a
    # LINEAR texture at a texel centre exactly, Mesa's llvmpipe (the Linux
    # and Windows CI) to within 2e-5; a wrong texture or channel is off by
    # tenths
    tol = dict(rtol=0.0, atol=HALF_STEP)
    assert np.allclose(out[..., :2], f["flow"], **tol)
    assert np.allclose(out[..., 2], f["energy"], **tol)
    assert np.allclose(out[..., 3], f["charge"], **tol)
    speed, _ = _consume(gl, _SPEED, first_unit=0)
    assert np.allclose(speed[..., 0], F.flow_speed(f["flow"]), rtol=1e-4, atol=1e-4)


def test_the_published_textures_are_the_documented_formats(gl):
    _lit_unit(gl)
    for tex, comps in ((gl.tex_flow, 2), (gl.tex_energy, 1), (gl.tex_charge, 1)):
        assert tex.size == (FLOW_W, FLOW_H)
        assert tex.components == comps and tex.dtype == "f2"       # RG16F / R16F
        assert tex.filter == (moderngl.LINEAR, moderngl.LINEAR)
        assert not tex.repeat_x and not tex.repeat_y


# ---------- 5. context discipline ----------

def test_a_foreign_context_created_later_does_not_take_the_units_calls(gl):
    """moderngl issues GL calls on the context created last; the unit binds
    its own on every entry, so a second live context changes nothing."""
    scene = DotScene(r=7.0)
    frames = [scene.frame(30.0 + 2.0 * i, 58.0) for i in range(12)]
    other = oscompat.create_gl_context(moderngl)
    try:
        junk = other.texture((64, 64), 4, dtype="f1")
        _, worst, peak = _both(gl, frames, [None] * len(frames))
        junk.write(bytes(64 * 64 * 4))
        assert peak["flow"] > 1.0, peak
        assert worst["flow"] <= FLOW_TOL, worst
    finally:
        other.release()


def test_a_unit_built_inside_a_hosts_context_leaves_that_context_alive():
    """FlowGL(ctx) is how a GL mode hosts the unit: release frees the unit's
    objects and not the host's context."""
    try:
        ctx = oscompat.create_gl_context(moderngl)
    except Exception as e:                    # noqa: BLE001
        pytest.skip(f"no GL context available (CI): {e}")
    try:
        for _ in range(3):                    # build, run, free, again
            unit = FlowGL(ctx)
            unit.step(to_bgr(backdrop(416, 234)), None, DT)
            assert unit.fields()["flow"].shape == (FLOW_H, FLOW_W, 2)
            unit.release()
            unit.release()                    # twice is fine
        with ctx:
            probe = ctx.texture((4, 4), 1, dtype="f1")     # the context still works
            probe.release()
    finally:
        ctx.release()


@pytest.mark.parametrize("state", ["additive blend", "default blend", "scissor"])
def test_the_hosts_gl_state_does_not_reach_the_units_passes(state):
    """A GL mode steps the unit inside its own drawing, where blending may
    be on (physarum_gl and glow.py draw additive passes with ONE, ONE) or a
    scissor may be set. The unit's passes ignore that state, and the host's
    framebuffer and its viewport are bound again after step()."""
    try:
        ctx = oscompat.create_gl_context(moderngl)
    except Exception as e:                    # noqa: BLE001
        pytest.skip(f"no GL context available (CI): {e}")
    try:
        unit = FlowGL(ctx)
        with ctx:
            host = ctx.simple_framebuffer((320, 200))
            host.use()
            ctx.viewport = (0, 0, 320, 200)
            if state == "scissor":
                ctx.scissor = (0, 0, 64, 64)
            else:
                ctx.enable(moderngl.BLEND)
                if state == "additive blend":
                    ctx.blend_func = moderngl.ONE, moderngl.ONE
        scene = DotScene(r=7.0)
        frames = [scene.frame(30.0 + 2.0 * i, 58.0) for i in range(12)]
        mattes = [scene.matte(30.0 + 2.0 * i, 58.0) for i in range(12)]
        _, worst, peak = _both(unit, frames, mattes)
        assert peak["flow"] > 1.0, peak
        assert worst["flow"] <= FLOW_TOL, worst
        assert worst["energy"] <= ENERGY_TOL and worst["charge"] <= CHARGE_TOL, worst
        with ctx:
            assert ctx.fbo is host
            assert tuple(ctx.viewport) == (0, 0, 320, 200)
        unit.release()
    finally:
        ctx.release()


def test_the_host_may_free_its_context_before_the_unit():
    """A mode whose stop() frees its context first: release() still returns
    quietly, and any later use says the unit is gone."""
    try:
        ctx = oscompat.create_gl_context(moderngl)
    except Exception as e:                    # noqa: BLE001
        pytest.skip(f"no GL context available (CI): {e}")
    unit = FlowGL(ctx)
    unit.step(to_bgr(backdrop(416, 234)), None, DT)
    ctx.release()
    unit.release()
    unit.release()
    frame = to_bgr(backdrop(416, 234))
    for call in (lambda: unit.step(frame, None, DT), unit.fields, unit.reset,
                 lambda: unit.bind(None)):
        with pytest.raises(FlowGLUnavailable, match="released"):
            call()


def test_use_after_release_says_the_unit_is_gone(gl):
    gl.release()
    with pytest.raises(FlowGLUnavailable, match="released"):
        gl.fields()


def test_no_gl_raises_the_units_own_error(monkeypatch):
    def boom(*a, **k):
        raise RuntimeError("no display")
    monkeypatch.setattr(moderngl, "create_standalone_context", boom)
    with pytest.raises(FlowGLUnavailable, match="no display"):
        FlowGL()


# ---------- 6. cost ----------

def _timed(fn, runs):
    """Best and median wall-clock ms over *runs* calls."""
    ts = []
    for _ in range(runs):
        t0 = time.perf_counter()
        fn()
        ts.append(time.perf_counter() - t0)
    return 1000.0 * min(ts), 1000.0 * float(np.median(ts))


# measured on an M4 Max at load average 5, as (best, median) ms and the
# best's ratio to the reference pass
GL_COST = {"matte": (1.24, 1.32, 3.5), "none": (0.82, 0.86, 2.3)}
TWIN_COST = {"matte": (1.02, 1.08, 2.9), "none": (0.80, 0.86, 2.3)}


@pytest.mark.parametrize("with_matte", [True, False], ids=["matte", "none"])
def test_a_frame_of_flow_stays_inside_its_budget(gl, perf_reference, with_matte):
    """The whole unit for one frame from a 416x234 camera frame (the size
    modes already hold): luma, uploads, every pass, and a finish so the GPU
    work is inside the timing. The budget is on the best run; the median
    sits a few percent over it (GL_COST). The time is mostly the wait for
    ten (thirteen with a matte) small dependent draws, which tracks the
    GPU's clock rather than the reference pass, so this one declines to
    measure on a busy box."""
    skip_if_contended()
    skip_if_software_gl(gl.ctx)
    frames = [to_bgr(backdrop(416, 234, seed=s)) for s in range(4)]
    matte = np.ones((234, 416), np.float32) if with_matte else None
    k = [0]

    def frame():
        k[0] += 1
        gl.step(frames[k[0] % 4], matte, DT)
        gl.ctx.finish()

    for _ in range(30):
        frame()
    best, median = _timed(frame, 100)
    print(f"\n[flow] one frame of the GLSL unit: best {best:.3f} ms, median "
          f"{median:.3f} ms ({best / perf_reference:.2f}x the reference pass)")
    ratio = GL_COST["matte" if with_matte else "none"][2]
    assert_within(best, ratio, perf_reference, "flow unit, one frame")


@pytest.mark.parametrize("with_matte", [True, False], ids=["matte", "none"])
def test_a_frame_of_the_numpy_twin_stays_inside_its_budget(perf_reference, with_matte):
    """The budget is on the best run; the median is in TWIN_COST."""
    twin = FlowField()
    frames = [to_bgr(backdrop(416, 234, seed=s)) for s in range(4)]
    matte = np.ones((234, 416), np.float32) if with_matte else None
    k = [0]

    def frame():
        k[0] += 1
        twin.step(frames[k[0] % 4], matte, DT)

    for _ in range(10):
        frame()
    best, median = _timed(frame, 60)
    print(f"\n[flow] one frame of the numpy twin: best {best:.3f} ms, median "
          f"{median:.3f} ms ({best / perf_reference:.2f}x the reference pass)")
    ratio = TWIN_COST["matte" if with_matte else "none"][2]
    assert_within(best, ratio, perf_reference, "flow twin, one frame")
