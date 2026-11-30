"""The shared flow input: flow, energy and charge (dtouch/flow.py, flow_gl.py).

The acceptance checks, each run on BOTH hosts of the unit (the numpy twin
and the GLSL passes) through one fixture:

  1. a still frame with sensor noise gives exactly zero flow for 300 frames;
  2. a dot sweeping right at 1 and at 8 fine texels a frame reads as motion
     to the right, magnitude within 30%;
  3. a global brightness change gives exactly zero flow: a lift, an
     exposure gain ramp, mains flicker, and a step on a scene that clips;
  4. charge reaches 0.9 in 1.5 s +/- 0.2 and falls under 0.1 within 0.2 s of
     movement.

Checks 2 and 4 are also held off the bright dot: on a torso-sized flat body,
on low-contrast bodies, and at the ends of the working range (section 5).

The twin-against-GLSL parity, the shader lint and the cost live in
tests/test_flow_gl.py.
"""
import cv2
import numpy as np
import pytest

from dtouch import flow as F
from dtouch import oscompat
from dtouch.flow import (FLOW_H, FLOW_W, FlowField, flow_luma, flow_pixels,
                         flow_speed)

from flow_scenes import (CAM, DT, BodyScene, DotScene, backdrop, disc,
                         figure_on_wall, texels_per_frame, to_bgr, window_room)


def _gl_unit():
    """The GLSL host, or a skip where no GL context can be made at all. With
    a context to be had, a unit that fails to build is a failure, not a
    skip: a shader that stops compiling must turn this suite red."""
    try:
        import moderngl
        oscompat.create_gl_context(moderngl).release()
    except Exception as e:                    # noqa: BLE001
        pytest.skip(f"no GL context available (CI): {e}")
    from dtouch.flow_gl import FlowGL
    return FlowGL()


@pytest.fixture(params=["numpy", "glsl"])
def unit(request):
    """A fresh flow unit on one host. Both answer step() and fields()."""
    u = FlowField() if request.param == "numpy" else _gl_unit()
    yield u
    u.release()


def _nonzero(flow):
    return np.abs(flow).sum(axis=-1) > 0


# ---------- 1. sensor noise never moves the frame ----------

NOISE_CAM = (640, 360)     # a third of the way from the flow grid to 1080p
NOISE_SIGMA = 0.03         # of full scale, per camera pixel, fresh each frame


def test_a_still_scene_with_sensor_noise_gives_exactly_zero_flow(unit):
    """300 frames of a still room under per-pixel sensor noise: not one
    texel of flow, energy or (with no matte) charge, on any frame."""
    w, h = NOISE_CAM
    room = backdrop(w, h, contrast=0.5, level=0.4)
    rng = np.random.default_rng(11)
    for i in range(300):
        noisy = room + rng.standard_normal(room.shape, dtype=np.float32) * NOISE_SIGMA
        f = unit.step(to_bgr(noisy), np.zeros((h, w), np.float32), DT).fields()
        assert not _nonzero(f["flow"]).any(), f"flow leaked on frame {i}"
        assert not f["energy"].any(), f"energy leaked on frame {i}"
        assert not f["charge"].any(), f"charge leaked on frame {i}"


def test_noise_put_straight_onto_the_flow_grid_gives_zero_flow_up_to_2_percent(unit):
    """The harder case: 2% noise per texel of the 208x117 plane itself, so
    the downsample averages none of it away."""
    room = backdrop(FLOW_W, FLOW_H, contrast=0.5, level=0.4)
    rng = np.random.default_rng(12)
    mask = np.zeros((FLOW_H, FLOW_W), np.uint8)
    for i in range(300):
        luma = room + rng.standard_normal(room.shape, dtype=np.float32) * 0.02
        f = unit.step_luma(luma, mask, DT).fields()
        assert not _nonzero(f["flow"]).any(), f"flow leaked on frame {i}"


@pytest.mark.parametrize("block,sigma", [(4, 0.02), (8, 0.01)])
def test_noise_shared_by_blocks_of_pixels_gives_zero_flow_up_to_the_stated_limit(
        unit, block, sigma):
    """A denoised or compressed webcam's noise is shared by neighbouring
    pixels, which the downsample does not average away. The stated limit:
    2% shared over 4x4 camera pixels, 1% over 8x8 (on a 640x360 frame)."""
    w, h = NOISE_CAM
    room = backdrop(w, h, contrast=0.5, level=0.4)
    rng = np.random.default_rng(15)
    zero = np.zeros((h, w), np.float32)
    for i in range(300):
        z = rng.standard_normal((h // block + 1, w // block + 1)).astype(np.float32)
        z = np.repeat(np.repeat(z, block, 0), block, 1)[:h, :w]
        f = unit.step(to_bgr(room + z * sigma), zero, DT).fields()
        assert not _nonzero(f["flow"]).any(), f"flow leaked on frame {i}"


def test_past_the_stated_limit_shared_noise_does_move_the_frame():
    """The other side of the limit, held so tuning cannot move it unseen:
    2% shared over 8x8 pixels leaks on most frames."""
    w, h = NOISE_CAM
    room = backdrop(w, h, contrast=0.5, level=0.4)
    rng = np.random.default_rng(15)
    unit, leaked = FlowField(), 0
    for _ in range(60):
        z = rng.standard_normal((h // 8 + 1, w // 8 + 1)).astype(np.float32)
        z = np.repeat(np.repeat(z, 8, 0), 8, 1)[:h, :w]
        leaked += bool(_nonzero(unit.step(to_bgr(room + z * 0.02), None, DT).flow).any())
    assert leaked > 30, leaked


def test_white_noise_reaches_the_wide_scale_at_a_fifth_of_the_fine_scales_level():
    """COARSE_GAIN's derivation, measured: the wide scale's deadband and
    LAMBDA are scaled by it so both scales keep one noise margin."""
    rng = np.random.default_rng(13)
    noise = rng.standard_normal((FLOW_H, FLOW_W)).astype(np.float32)
    fine = F._blur(noise, F._K_FINE)
    half = cv2.resize(noise[:2 * F.COARSE_H], (F.COARSE_W, F.COARSE_H),
                      interpolation=cv2.INTER_AREA)
    coarse = F._blur(half, F._K_COARSE)
    inner = (slice(12, -12), slice(12, -12))          # clear of the mirrored border
    ratio = float(coarse[inner].std() / fine[inner].std())
    assert abs(ratio - F.COARSE_GAIN) <= 0.2 * F.COARSE_GAIN, ratio


def test_the_deadbands_border_rise_covers_the_blurs_noise_gain():
    """Measured over many noise planes: blurred white noise is louder at the
    border, and the deadband is raised there by at least that factor and by
    no more than 1.35 times it."""
    rng = np.random.default_rng(14)
    for (w, h), k, sigma in (((FLOW_W, FLOW_H), F._K_FINE, F.BLUR_SIGMA),
                             ((F.COARSE_W, F.COARSE_H), F._K_COARSE, F.COARSE_SIGMA)):
        var = np.zeros((h, w))
        for _ in range(400):
            var += F._blur(rng.standard_normal((h, w)).astype(np.float32), k) ** 2
        mid = slice(w // 4, 3 * w // 4)
        inner = var[h // 4:3 * h // 4, mid].mean()
        want = F._edge_gain(w, h, sigma)
        assert want[0, 0] > 1.99 and abs(want[0, w // 2] - 2 ** 0.5) < 0.01
        assert abs(want[h // 2, w // 2] - 1.0) < 1e-3
        # rows 0..7 from the top edge, averaged along the edge
        for d in range(8):
            loud = float(np.sqrt(var[d, mid].mean() / inner))
            rise = float(want[d, w // 2])
            assert loud <= rise * 1.02, ((w, h), d, loud, rise)
            assert rise <= loud * 1.35, ((w, h), d, loud, rise)
        corner = float(np.sqrt((var[0, 0] + var[0, -1] + var[-1, 0] + var[-1, -1])
                               / 4.0 / inner))
        assert corner > 1.4, "a corner really is louder"
        assert corner <= want[0, 0] * 1.05 and want[0, 0] <= corner * 1.35, corner


def test_a_clean_still_scene_gives_exactly_zero_flow(unit):
    frame = to_bgr(backdrop(*CAM, contrast=0.6, level=0.5))
    for _ in range(40):
        f = unit.step(frame, None, DT).fields()
        assert not _nonzero(f["flow"]).any()
        assert not f["energy"].any()


# ---------- 2. a sweeping dot ----------

def _sweep(unit, speed, r, frames=14, measure_from=8, noise=0.0):
    """Sweep a dot right at `speed` fine texels a frame; over the last
    frames return the mean flow (texels a frame) on the dot's own footprint
    where the unit reports motion, and how much of the footprint that is."""
    scene = DotScene(r=r)
    rng = np.random.default_rng(5)
    x0, y = FLOW_W * 0.15, FLOW_H * 0.5
    vx, vy, cover = [], [], []
    for i in range(frames):
        x = x0 + speed * i
        f = unit.step(scene.frame(x, y, noise, rng), scene.matte(x, y), DT).fields()
        if i < measure_from:
            continue
        tp = texels_per_frame(f["flow"])
        foot = scene.footprint(x, y)
        seen = foot & _nonzero(tp)
        cover.append(seen.sum() / float(foot.sum()))
        vx.append(tp[seen, 0].mean() if seen.any() else 0.0)
        vy.append(np.abs(tp[seen, 1]).mean() if seen.any() else 0.0)
    return float(np.mean(vx)), float(np.mean(vy)), float(np.mean(cover))


@pytest.mark.parametrize("r", [4.0, 7.0, 12.0])
@pytest.mark.parametrize("speed", [1.0, 8.0])
def test_a_dot_sweeping_right_reads_right_within_30_percent(unit, speed, r):
    vx, vy, cover = _sweep(unit, speed, r)
    assert cover >= 0.9, f"only {cover:.0%} of the dot reads as moving"
    assert vx > 0, "the dot moves right"
    assert abs(vx - speed) <= 0.30 * speed, (
        f"{speed} texels a frame read as {vx:.2f}")
    assert vy <= 0.30 * speed, f"sideways leak {vy:.2f} at {speed}"


def test_the_sweep_holds_under_sensor_noise(unit):
    vx, _, cover = _sweep(unit, 2.0, 7.0, noise=0.02)
    assert cover >= 0.9 and abs(vx - 2.0) <= 0.6


def test_a_dot_sweeping_left_and_down_carries_its_signs(unit):
    """+x is right and +y is down the picture (image rows)."""
    scene = DotScene(r=7.0)
    for i in range(12):
        x, y = FLOW_W * 0.8 - 2.0 * i, FLOW_H * 0.3 + 1.5 * i
        f = unit.step(scene.frame(x, y), None, DT).fields()
    tp = texels_per_frame(f["flow"])
    seen = scene.footprint(x, y) & _nonzero(tp)
    assert tp[seen, 0].mean() < -1.4
    assert tp[seen, 1].mean() > 1.0


def test_flow_is_a_rate_so_the_frame_rate_does_not_change_it(unit):
    """The same sweep sampled at 30 and at 60 frames a second gives the same
    flow in uv per second."""
    def rate(fps, step):
        scene, u = DotScene(r=7.0), unit
        u.reset()
        for i in range(int(14 * fps / 30)):
            x = FLOW_W * 0.15 + step * i
            f = u.step(scene.frame(x, FLOW_H * 0.5), None, 1.0 / fps).fields()
        seen = scene.footprint(x, FLOW_H * 0.5) & _nonzero(f["flow"])
        return float(f["flow"][seen, 0].mean())
    slow, fast = rate(30.0, 2.0), rate(60.0, 1.0)
    assert slow > 0 and abs(fast - slow) <= 0.2 * slow, (slow, fast)
    # 2 texels a frame at 30 fps is 60 texels a second, in uv
    assert abs(slow - 60.0 / FLOW_W) <= 0.3 * 60.0 / FLOW_W


# ---------- 3. auto-exposure pumping ----------

def test_a_global_brightness_ramp_gives_exactly_zero_flow(unit):
    """The whole frame brightens 2 levels a frame for 40 frames, then steps
    25 levels at once (twice the deadband), never clipping: no flow, because
    the last frame is fitted to this frame's brightness first."""
    room = backdrop(*CAM, contrast=0.4, level=0.3)
    lift = 0.0
    for i in range(50):
        lift += (2.0 if i < 40 else 25.0 if i == 40 else 0.0) / 255.0
        frame = to_bgr(room + lift)
        assert frame.max() < 255, "the scene must not clip"
        f = unit.step(frame, None, DT).fields()
        assert not _nonzero(f["flow"]).any(), f"flow on frame {i}"
    assert 25.0 / 255.0 > 2.0 * F.DEADBAND


def _pumped(unit, light, matte, gains, lifts=None, noise=0.01, seed=21):
    """Step the unit over one still scene under a brightness change per
    frame (the light times gains[i], plus lifts[i]) and fresh sensor noise.
    Asserts zero flow on every frame; returns the last fields."""
    rng = np.random.default_rng(seed)
    f = None
    for i, gain in enumerate(gains):
        frame = light * gain + (lifts[i] if lifts is not None else 0.0)
        frame = frame + rng.standard_normal(light.shape) * noise
        f = unit.step(to_bgr(frame), matte, DT).fields()
        assert not _nonzero(f["flow"]).any(), (
            f"{int(_nonzero(f['flow']).sum())} texels of flow on frame {i}")
        assert not f["energy"].any(), f"energy on frame {i}"
    return f


def _body(matte):
    """The matte's solid inside, at the flow grid."""
    return cv2.resize(matte, (FLOW_W, FLOW_H), interpolation=cv2.INTER_AREA) > 0.95


@pytest.mark.parametrize("swing", [0.01, 0.03, 0.05])
def test_light_flicker_on_a_high_contrast_scene_gives_exactly_zero_flow(unit, swing):
    """Mains flicker is a gain, not an offset: every other frame the whole
    picture is `swing` brighter, then as much darker. A dark figure on a
    bright wall stays still, and charges as a still figure does."""
    light, matte = figure_on_wall(*NOISE_CAM)
    gains = [1.0 + (swing if i % 2 else -swing) for i in range(90)]
    f = _pumped(unit, light, matte, gains)
    assert f["charge"][_body(matte)].min() > 0.99, "the still figure holds its charge"


@pytest.mark.parametrize("per_frame", [1.02, 1.03])
def test_an_exposure_gain_ramp_gives_exactly_zero_flow(unit, per_frame):
    """Auto-exposure opens up by 2% or 3% a frame for eight frames, holds,
    and closes again, never clipping."""
    light, matte = figure_on_wall(*NOISE_CAM)
    up = [per_frame ** min(i, 8) for i in range(20)]
    gains = [1.0] * 5 + up + up[::-1] + [1.0] * 5
    assert light.max() * max(gains) < 0.97, "the scene must not clip"
    f = _pumped(unit, light, matte, gains)
    assert f["charge"][_body(matte)].min() > 0.9


@pytest.mark.parametrize("gain,lift", [(1.1, 0.0), (0.9, 0.0), (1.0, 25.0 / 255.0)])
def test_a_brightness_step_on_a_scene_that_clips_gives_exactly_zero_flow(unit, gain, lift):
    """A window brighter than the sensor's range sits in the picture, so
    part of the frame is clipped before and after the step and does not
    follow it. A 10% gain step either way and a 25 level lift: no flow."""
    light, matte = window_room(*NOISE_CAM)
    assert (light > 1.0).mean() > 0.1, "a tenth of the frame is blown out"
    n = 40
    gains = [1.0] * 15 + [gain] * (n - 15)
    lifts = [0.0] * 15 + [lift] * (n - 15)
    _pumped(unit, light, matte, gains, lifts)


def test_a_gain_ramp_with_a_blown_out_window_gives_exactly_zero_flow(unit):
    light, matte = window_room(*NOISE_CAM)
    up = [1.03 ** min(i, 10) for i in range(20)]
    _pumped(unit, light, matte, [1.0] * 5 + up + up[::-1])


# ---------- 4. charge: how long each part has held still ----------

def _hold(unit, scene, x, y, seconds):
    out = []
    for _ in range(int(round(seconds / DT))):
        f = unit.step(scene.frame(x, y), scene.matte(x, y), DT).fields()
        out.append(float(f["charge"][scene.footprint(x, y)].mean()))
    return out


def test_charge_reaches_0_9_in_one_and_a_half_seconds(unit):
    scene = DotScene(r=7.0)
    trace = _hold(unit, scene, 60.0, 58.0, 2.0)
    t90 = (next(i for i, c in enumerate(trace) if c >= 0.9) + 1) * DT
    assert 1.3 <= t90 <= 1.7, f"charge reached 0.9 after {t90:.2f} s"
    assert abs(trace[-1] - 1.0) < 1e-3, "a held pose saturates at 1"


@pytest.mark.parametrize("speed", [1.0, 8.0])
def test_charge_falls_under_0_1_within_0_2_s_of_movement(unit, speed):
    scene = DotScene(r=7.0)
    x, y = 60.0, 58.0
    assert _hold(unit, scene, x, y, 2.0)[-1] > 0.99
    held = scene.footprint(x, y)
    for i in range(1, 7):                      # 6 frames = 0.2 s
        xi = x + speed * i
        f = unit.step(scene.frame(xi, y), scene.matte(xi, y), DT).fields()
    assert float(f["charge"][held].mean()) < 0.1, (
        f"charge {float(f['charge'][held].mean()):.2f} after 0.2 s at {speed}")


def test_charge_only_builds_inside_the_matte_and_drains_outside_it(unit):
    scene = DotScene(r=7.0)
    x, y = 60.0, 58.0
    _hold(unit, scene, x, y, 2.0)
    f = unit.fields()
    foot = scene.footprint(x, y)
    assert f["charge"][foot].min() > 0.99
    assert not f["charge"][~foot].any(), "no charge off the matte"
    # the matte goes dark with nothing moving: charge drains at the fill rate
    frame = scene.frame(x, y)
    off = np.zeros((FLOW_H, FLOW_W), np.float32)
    for _ in range(15):                        # 0.5 s
        f = unit.step(frame, off, DT).fields()
    assert abs(float(f["charge"][foot].mean()) - (1.0 - 0.5 / F.TAU)) < 0.03
    for _ in range(40):
        f = unit.step(frame, off, DT).fields()
    assert not f["charge"].any()


# ---------- 5. off the dot: big bodies, low contrast, the range's ends ----------

def _hold_then_move(unit, scene, speed, x0=70.0, y=58.0, noise=0.0, moves=12,
                    measure_from=6, matte=True):
    """Hold a body still for 2 s under its own matte, then slide it right
    at `speed` fine texels a frame. Returns the mean flow over the body's
    WHOLE footprint (texels a frame, x), the share of the footprint that
    reports motion, and the charge left where it stood 0.2 s after it
    started to move."""
    rng = np.random.default_rng(31)

    def step(x):
        m = scene.matte(x, y) if matte else None
        return unit.step(scene.frame(x, y, noise, rng), m, DT).fields()

    for _ in range(60):
        f = step(x0)
    held = scene.footprint(x0, y)
    assert not matte or f["charge"][held].min() > 0.99
    vx, cover, left = [], [], None
    for i in range(1, moves + 1):
        x = x0 + speed * i
        f = step(x)
        if i == 6:
            left = float(f["charge"][held].mean())
        if i >= measure_from:
            tp, foot = texels_per_frame(f["flow"]), scene.footprint(x, y)
            vx.append(float(tp[foot, 0].mean()))
            cover.append(float(_nonzero(tp)[foot].mean()))
    return float(np.mean(vx)), float(np.mean(cover)), left


@pytest.mark.parametrize("speed", [1.0, 2.0, 8.0])
def test_a_torso_sized_flat_body_moves_as_one_and_loses_its_charge(unit, speed):
    """A dark shirt on a bright wall, 60 texels across: only its edge shows
    the motion, and the matte carries that into the flat inside."""
    scene = BodyScene(r=30.0, shade=0.08, wall=0.60)
    vx, cover, left = _hold_then_move(unit, scene, speed, x0=45.0, noise=0.01)
    assert cover >= 0.95, f"only {cover:.0%} of the body reads as moving"
    assert abs(vx - speed) <= 0.30 * speed, f"{speed} texels a frame read as {vx:.2f}"
    assert left < 0.1, f"charge {left:.2f} after 0.2 s at {speed}"


@pytest.mark.parametrize("r,contrast,speed", [
    (30.0, 0.15, 2.0), (7.0, 0.15, 2.0), (30.0, 0.30, 1.0), (7.0, 0.30, 1.0),
    (30.0, -0.30, 1.0)])
def test_a_low_contrast_body_reads_once_contrast_times_speed_reaches_0_3(
        unit, r, contrast, speed):
    """The change a moving edge makes grows with its contrast and with how
    far it moves in a frame. From contrast x texels a frame = 0.3 up, a
    hand-sized and a torso-sized body both read within 30% and discharge."""
    scene = BodyScene(r=r, shade=0.60 + contrast, wall=0.60)
    vx, cover, left = _hold_then_move(unit, scene, speed, noise=0.01)
    assert cover >= 0.95, f"only {cover:.0%} of the body reads as moving"
    assert abs(vx - speed) <= 0.30 * speed, f"{speed} texels a frame read as {vx:.2f}"
    assert left < 0.1, f"charge {left:.2f} after 0.2 s"


@pytest.mark.parametrize("r", [7.0, 30.0])
def test_at_contrast_times_speed_0_2_a_body_is_seen_and_reads_low(unit, r):
    """The soft end of the range: seen on most of the body, read up to half
    short, and most of the charge gone in 0.2 s."""
    scene = BodyScene(r=r, shade=0.80, wall=0.60)
    vx, cover, left = _hold_then_move(unit, scene, 1.0, noise=0.01)
    assert cover >= 0.6 and 0.45 <= vx <= 1.1, (vx, cover)
    assert left < 0.4, left


@pytest.mark.parametrize("contrast,speed", [(0.15, 1.0), (0.30, 0.5), (0.60, 0.25)])
def test_under_contrast_times_speed_0_15_a_hand_is_not_seen(unit, contrast, speed):
    """The floor of the range, held here so tuning cannot move it unseen: the
    change stays under the deadband that keeps sensor noise out, so the
    hand reads still and keeps charging while it creeps."""
    scene = BodyScene(r=7.0, shade=0.60 + contrast, wall=0.60)
    vx, cover, left = _hold_then_move(unit, scene, speed)
    assert cover < 0.25 and abs(vx) < 0.05, (vx, cover)
    assert left > 0.8, left


def test_without_a_matte_the_flat_inside_of_a_big_body_is_left_alone(unit):
    """The fill follows the matte. With none, flow stays where the picture
    changed: the body's edge."""
    scene = BodyScene(r=30.0, shade=0.08, wall=0.60)
    _, cover, _ = _hold_then_move(unit, scene, 1.0, x0=45.0, matte=False)
    assert 0.3 < cover < 0.9, cover


def _dot_speed(unit, speed):
    """A hand-sized bright dot sliding right at `speed` fine texels a frame:
    the mean flow over its footprint once the mix has settled."""
    scene, x, vals = DotScene(r=7.0), 30.0, []
    for i in range(int(min(40, 140 / speed))):
        x += speed
        if x > 190:
            break
        f = unit.step(scene.frame(x, 58.0), None, DT).fields()
        if i >= 6:
            vals.append(float(texels_per_frame(f["flow"])[scene.footprint(x, 58.0), 0].mean()))
    return float(np.mean(vals))


@pytest.mark.parametrize("speed", [0.5, 10.0])
def test_the_speed_range_reads_true_from_half_a_texel_to_ten_a_frame(unit, speed):
    """The ends of the speed range, held so tuning cannot move them unseen.
    Inside them a mover reads within 20%."""
    v = _dot_speed(unit, speed)
    assert abs(v - speed) <= 0.2 * speed, f"{speed} texels a frame read as {v:.2f}"


def test_past_the_speed_range_a_fast_mover_reads_short_but_the_right_way(unit):
    """At 20 texels a frame both windows are outrun: it reads far short of
    the truth (measured under a tenth of it), still to the right."""
    v = _dot_speed(unit, 20.0)
    assert 0.0 < v < 0.3 * 20.0, v


def _pass_by(unit, clear, speed=2.0):
    """A small mover slides past a still, fully charged body, `clear`
    texels from its rim, both inside one matte. Returns the lowest charge
    and the largest flow (texels a frame) the still body shows."""
    w, h = CAM
    k = w / float(FLOW_W)
    room = backdrop(w, h)
    sx, sy, rs, rm = 104.0, 62.0, 12.0, 5.0
    still = disc(w, h, sx * k, sy * k, rs * k)
    body = disc(FLOW_W, FLOW_H, sx, sy, rs, edge=0.01) > 0.5
    my = sy - rs - clear - rm

    def step(mx):
        mover = disc(w, h, mx * k, my * k, rm * k)
        img = room * (1.0 - still) + 0.85 * still
        img = img * (1.0 - mover) + 0.85 * mover
        matte = body | (disc(FLOW_W, FLOW_H, mx, my, rm, edge=0.01) > 0.5)
        return unit.step(to_bgr(img), matte.astype(np.float32), DT).fields()

    for _ in range(60):
        f = step(40.0)
    assert f["charge"][body].min() > 0.99
    low, moved = 1.0, 0.0
    for i in range(1, 65):
        f = step(40.0 + speed * i)
        low = min(low, float(f["charge"][body].min()))
        moved = max(moved, float(np.abs(texels_per_frame(f["flow"]))[body].max()))
    return low, moved


@pytest.mark.parametrize("clear,speed", [(12.0, 2.0), (14.0, 6.0)])
def test_a_mover_well_clear_leaves_a_still_body_alone(unit, clear, speed):
    low, moved = _pass_by(unit, clear, speed)
    assert moved == 0.0, f"the still body shows {moved:.2f} texels a frame"
    assert low > 0.99, f"its charge fell to {low:.2f}"


def test_a_mover_three_texels_clear_reaches_a_still_body(unit):
    """The reach, held so tuning cannot move it unseen: flow is solved over
    windows a few texels wide, so a mover this close moves the still body's
    near rim and discharges it there. (Measured: it reaches across about 10
    texels, 12 at 6 texels a frame.)"""
    low, moved = _pass_by(unit, clear=3.0)
    assert moved > 0.5 and low < 0.1, (low, moved)


def test_an_arm_crossing_a_flat_still_torso_moves_only_the_part_near_it(unit):
    """A flat torso has nothing inside to say it is still, so the part of
    it within about 15 texels of a crossing arm goes with the arm. The rest
    holds still and keeps its charge."""
    w, h = CAM
    k = w / float(FLOW_W)
    torso = disc(w, h, 104.0 * k, 58.0 * k, 30.0 * k)
    body = disc(FLOW_W, FLOW_H, 104.0, 58.0, 30.0, edge=0.01) > 0.5
    ay = 66.0                                   # the arm covers rows 60..72

    def step(ax):
        arm = disc(w, h, ax * k, ay * k, 6.0 * k)
        img = 0.6 * (1.0 - torso) + 0.1 * torso
        img = img * (1.0 - arm) + 0.35 * arm
        matte = body | (disc(FLOW_W, FLOW_H, ax, ay, 6.0, edge=0.01) > 0.5)
        return unit.step(to_bgr(img), matte.astype(np.float32), DT).fields()

    for _ in range(60):
        step(59.0)
    for i in range(1, 31):
        f = step(59.0 + 1.5 * i)
    tp = texels_per_frame(f["flow"])
    arm = disc(FLOW_W, FLOW_H, 104.0, ay, 6.0, edge=0.01) > 0.5
    assert abs(float(tp[arm, 0].mean()) - 1.5) < 0.3
    far = body & (np.mgrid[0:FLOW_H, 0:FLOW_W][0] < 44)
    assert far.sum() > 400
    assert not _nonzero(tp)[far].any(), "the torso 16 texels from the arm is still"
    assert f["charge"][far].min() > 0.99
    assert 0.15 < _nonzero(tp)[body].mean() < 0.5, "the part near the arm goes with it"


# ---------- uneven frame times ----------

def _moved_per_frame(unit, dts, speed=2.0, warm=20):
    """A dot moving a steady `speed` fine texels per camera frame, with the
    frame times `dts` after `warm` even frames. Returns what a consumer
    moves on each of those frames (flow * dt, fine texels, x) at the dot."""
    scene = DotScene()
    x, out = 40.0, []
    for i in range(warm + len(dts)):
        x += speed
        dt = DT if i < warm else dts[i - warm]
        f = unit.step(scene.frame(x, 58.0), None, dt).fields()
        if i >= warm:
            tp = f["flow"][..., 0] * FLOW_W * dt
            out.append(float(tp[scene.footprint(x, 58.0)].mean()))
    return out


def test_a_stall_and_two_buffered_frames_move_a_consumer_the_true_distance(unit):
    """A 120 ms stall, then two frames 8 ms apart, then even frames: the dot
    still moved 2 texels every camera frame, and that is what flow * dt
    says on every one of them."""
    moved = _moved_per_frame(unit, [0.12, 0.008, 0.008] + [DT] * 4)
    assert all(abs(m - 2.0) < 0.3 for m in moved), [round(m, 2) for m in moved]


def test_one_frame_at_the_shortest_dt_does_not_carry_into_the_next(unit):
    moved = _moved_per_frame(unit, [F.DT_MIN] + [DT] * 4)
    assert all(abs(m - 2.0) < 0.3 for m in moved), [round(m, 2) for m in moved]


def test_jittered_frame_times_move_a_consumer_the_true_distance(unit):
    rng = np.random.default_rng(5)
    moved = _moved_per_frame(unit, list(DT * rng.uniform(0.7, 1.3, 20)))
    assert all(abs(m - 2.0) < 0.3 for m in moved), [round(m, 2) for m in moved]


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), -1.0, 0.0])
def test_a_bad_frame_time_never_poisons_the_unit(unit, bad):
    """A frame time that is not a number, endless, zero or negative is held
    to the table's range; nothing turns NaN and a still scene that follows
    settles to zero flow."""
    scene = DotScene()
    for i in range(5):
        unit.step(scene.frame(40.0 + 2 * i, 58.0), None, DT)
    f = unit.step(scene.frame(50.0, 58.0), None, bad).fields()
    for name, a in f.items():
        assert np.isfinite(a).all(), name
    for _ in range(30):
        f = unit.step(scene.frame(50.0, 58.0), None, DT).fields()
    for name, a in f.items():
        assert np.isfinite(a).all(), name
    assert not _nonzero(f["flow"]).any()


def test_clamp_dt_holds_any_frame_time_to_the_table():
    assert F.clamp_dt(float("nan")) == F.DT_MAX
    assert F.clamp_dt(float("inf")) == F.DT_MAX
    assert F.clamp_dt(float("-inf")) == F.DT_MIN
    assert F.clamp_dt(0.0) == F.DT_MIN
    assert F.clamp_dt(DT) == pytest.approx(DT)


# ---------- energy: the decaying motion map ----------

def test_energy_marks_where_motion_was_then_returns_to_exactly_zero(unit):
    scene = DotScene(r=7.0)
    y = FLOW_H * 0.5
    for i in range(10):
        x = 40.0 + 4.0 * i
        f = unit.step(scene.frame(x, y), None, DT).fields()
    swept = scene.footprint(60.0, y)           # the dot passed here
    assert f["energy"][swept].mean() > 0.5
    assert f["energy"].max() <= 1.0
    assert f["energy"][:20].max() == 0.0, "nothing moved at the top"
    still = scene.frame(x, y)
    trace = []
    for _ in range(330):
        f = unit.step(still, None, DT).fields()
        trace.append(float(f["energy"].max()))
    assert trace[29] > 0.3, "energy lingers a second after the motion"
    assert all(b <= a for a, b in zip(trace, trace[1:])), "it only decays"
    assert trace[-1] == 0.0, "and reaches exactly zero"


# ---------- the unit's small API ----------

def test_fields_have_the_documented_shapes_and_start_at_zero(unit):
    f = unit.fields()
    assert f["flow"].shape == (FLOW_H, FLOW_W, 2) and f["flow"].dtype == np.float32
    assert f["energy"].shape == (FLOW_H, FLOW_W) and f["energy"].dtype == np.float32
    assert f["charge"].shape == (FLOW_H, FLOW_W) and f["charge"].dtype == np.float32
    assert not f["flow"].any() and not f["energy"].any() and not f["charge"].any()


def test_reset_forgets_the_last_frame_and_every_field(unit):
    scene = DotScene(r=7.0)
    for i in range(8):
        unit.step(scene.frame(40.0 + 3.0 * i, 58.0), scene.matte(40.0, 58.0), DT)
    assert _nonzero(unit.fields()["flow"]).any()
    unit.reset()
    f = unit.fields()
    assert not f["flow"].any() and not f["energy"].any() and not f["charge"].any()
    # the first frame after a reset has nothing to difference against
    f = unit.step(scene.frame(150.0, 30.0), None, DT).fields()
    assert not _nonzero(f["flow"]).any()


def test_any_camera_size_lands_on_the_same_grid(unit):
    for cam in ((96, 54), (208, 117), (1280, 720)):
        unit.reset()
        frame = to_bgr(backdrop(*cam, contrast=0.5, level=0.4))
        f = unit.step(frame, np.ones(cam[::-1], np.float32), DT).fields()
        assert f["flow"].shape == (FLOW_H, FLOW_W, 2)
        assert abs(float(f["charge"].mean()) - DT / F.TAU) < 1e-3


def test_no_matte_means_no_mask_and_charge_everywhere(unit):
    from dtouch.flow import flow_mask
    assert flow_mask(None) is None
    on = flow_mask(np.pad(np.ones((10, 10), np.float32), 20))
    assert on.shape == (FLOW_H, FLOW_W) and on.dtype == np.uint8 and 0 < on.mean() < 1
    luma = flow_luma(to_bgr(backdrop(*CAM, contrast=0.5, level=0.4)))
    f = unit.step_luma(luma, None, DT).fields()
    assert np.allclose(f["charge"], DT / F.TAU, atol=1e-3)


def test_flow_luma_is_rec601_at_the_flow_grid():
    bgr = np.zeros((234, 416, 3), np.uint8)
    bgr[..., 0], bgr[..., 1], bgr[..., 2] = 30, 120, 220          # B, G, R
    luma = flow_luma(bgr)
    assert luma.shape == (FLOW_H, FLOW_W) and luma.dtype == np.float32
    want = (0.114 * 30 + 0.587 * 120 + 0.299 * 220) / 255.0
    assert np.allclose(luma, want, atol=0.5 / 255.0)     # luma is taken in 8 bits


def test_flow_pixels_gives_whole_frame_displacements():
    """A consumer at any picture size turns the rate into this frame's
    displacement in its own pixels."""
    flow = np.zeros((FLOW_H, FLOW_W, 2), np.float32)
    flow[..., 0] = 0.5                         # half the width a second
    flow[..., 1] = -0.25
    px = flow_pixels(flow, 0.1, 1280, 720)
    assert np.allclose(px[..., 0], 64.0) and np.allclose(px[..., 1], -18.0)


def test_flow_speed_is_in_fine_texels_a_second():
    flow = np.zeros((2, 2, 2), np.float32)
    flow[0, 0] = (3.0 / FLOW_W, 4.0 / FLOW_H)
    assert np.allclose(flow_speed(flow)[0, 0], 5.0)
    assert flow_speed(flow)[1, 1] == 0.0


def test_the_table_the_browser_reads_matches_the_python_source():
    """dtouch/shaders/flow/flow.json is vendored by the site; it must equal
    what `python -m dtouch.flow_looks` writes."""
    from dtouch.flow_looks import FLOW_JSON_PATH, dumps
    with open(FLOW_JSON_PATH, encoding="utf-8") as fh:
        assert fh.read() == dumps(), (
            "flow.json is stale: run `python -m dtouch.flow_looks`")
    assert F.TABLE["tau"] == 1.5 and F.TABLE["deadband"] == 0.04
    assert F.TABLE["size"] == [208, 117] and F.TABLE["coarse"] == [104, 58]
