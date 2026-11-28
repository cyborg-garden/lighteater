"""MOSH, Circuit Bender's tear that follows the performer (dtouch.bender_post
mosh / Mosh, dtouch/shaders/bender/mosh.frag, the MOSH rows of the mode).

The brief's acceptance checks, in order:
  1. a still scene equals the bent frame once Hold has passed;
  2. zero flow moves no pixel, over 600 frames (the rejected "slip" test);
  3. a moving dot leaves a trail in its direction;
  4. the shader and numpy agree exactly (tests/test_bender_shared.py, GPU);
  5. the flash counter passes under a strobing subject;
  6. Bender is in the perceptibility sweep (tests/test_perceptibility.py);
  7. the post step is cheap at 720p (a ratio budget, tests/conftest.py).
Plus: the mode answers motion (moving and still input differ clearly) and
stays calm on a still scene, and its looks and keys hold the mode's rules.
"""
import math

import cv2
import numpy as np
import pytest

from dtouch import bender as B
from dtouch.bender_post import (Mosh, bleed_weight, mosh, mosh_blocks,
                                mosh_reach, mosh_thresholds, mosh_vectors)
from dtouch.flow import FLOW_H, FLOW_W
from dtouch.modes import bender as M
from dtouch.modes.bender import BenderMode

from conftest import assert_within, best_ms
from flow_scenes import DancerScene, DotScene, backdrop, to_bgr, window_room

DT = 1.0 / 30.0
W, H = 320, 180                     # the working size these tests bend at
CAM = (416, 234)                    # the camera: 2x the flow grid, same aspect


def _bent(cam_bgr):
    """The camera as the bend's working picture (RGB, W x H): MOSH's input
    when the bend is off. Tests read the tear, not the bend."""
    return cv2.cvtColor(cv2.resize(cam_bgr, (W, H), interpolation=cv2.INTER_AREA),
                        cv2.COLOR_BGR2RGB)


def _run(frames, melt=1.2, hold=1.5, block=16):
    """MOSH over a list of camera frames; the outputs and bents."""
    m = Mosh()
    outs, bents = [], []
    for cam in frames:
        b = _bent(cam)
        outs.append(m.step(b, cam, DT, melt, hold, block))
        bents.append(b)
    return outs, bents, m


def _sweep(x0, x1, frames, y=58.0, scene=None):
    scene = scene or DotScene(cam=CAM, r=9.0, bright=0.95)
    xs = np.linspace(x0, x1, frames)
    return [scene.frame(x, y) for x in xs], scene


# ---------- 1. a still scene comes back as the bent frame ----------

def test_a_still_body_rebuilds_into_the_bent_frame_after_hold():
    hold = 0.6
    moving, scene = _sweep(40, 160, 40)
    still = [scene.frame(160, 58)] * int(30 * (hold + B.MOSH_SPREAD_S + 0.5))
    outs, bents, _ = _run(moving + still, hold=hold)
    # the dot tore the picture while it moved...
    assert np.abs(outs[39].astype(int) - bents[39]).mean() > 1.0
    # ...and once still for Hold plus the spread, every block is the bend
    assert np.array_equal(outs[-1], bents[-1])


def test_the_rebuild_is_block_by_block_not_a_fade():
    """Healing steps whole blocks: on the frames between torn and healed,
    each block is either all bend or untouched by the bend."""
    hold = 0.4
    moving, scene = _sweep(30, 170, 36)
    still = [scene.frame(170, 58)] * 60
    outs, bents, m = _run(moving + still, hold=hold)
    healed_counts = []
    block = 16
    for out, b in zip(outs[36:], bents[36:]):
        same = np.all(out == b, axis=-1)
        bw, bh, _, _ = mosh_blocks(W, H, block)
        per = [same[y * block:(y + 1) * block, x * block:(x + 1) * block].mean()
               for y in range(bh) for x in range(bw)]
        healed_counts.append(sum(p == 1.0 for p in per))
    assert healed_counts == sorted(healed_counts)          # only ever more healed
    steps = [b - a for a, b in zip(healed_counts, healed_counts[1:]) if b > a]
    assert len(steps) >= 5                                 # many small returns


def test_turning_mosh_on_starts_clean():
    cam = DotScene(cam=CAM).frame(80, 58)
    outs, bents, _ = _run([cam])
    assert np.array_equal(outs[0], bents[0])


# ---------- 2. zero flow moves no pixel ----------

def test_zero_flow_moves_no_pixel_over_600_frames():
    """The 'slip' test: a torn picture under exactly zero flow for 600 frames.
    Every pixel stays where it is (torn, or the live bend); none slides."""
    rng = np.random.default_rng(5)
    h, w, block = H, W, 16
    prev = rng.integers(0, 256, (h, w, 3), np.uint8)
    bent = rng.integers(0, 256, (h, w, 3), np.uint8)
    bw, bh, _, _ = mosh_blocks(w, h, block)
    timer = np.zeros((bh, bw), np.uint8)
    flow = np.zeros((FLOW_H, FLOW_W, 2), np.float32)
    out = prev
    for i in range(600):
        out, timer = mosh(out, timer, bent, flow, DT, 1, 1.2, B.MOSH_HOLD[1], block)
        ok = np.all((out == prev) | (out == bent), axis=-1)
        assert ok.all(), f"a pixel moved on frame {i}"
    assert np.array_equal(out, bent)          # and every block came back


def test_a_still_noisy_room_stays_the_plain_bend():
    """Sensor noise under the flow unit's limit: MOSH is exactly the bend."""
    room = backdrop(*CAM, contrast=0.5, level=0.4)
    rng = np.random.default_rng(11)
    frames = [to_bgr(room + rng.standard_normal(room.shape).astype(np.float32) * 0.02)
              for _ in range(300)]
    outs, bents, _ = _run(frames)
    for i, (o, b) in enumerate(zip(outs, bents)):
        assert np.array_equal(o, b), f"the empty room moved on frame {i}"


def _dim(cam_bgr, lift=-0.35, contrast=0.25):
    """A camera frame as a dim, flat room shows it: contrast squeezed about
    mid grey, then darkened."""
    g = (cam_bgr.astype(np.float32) / 255.0 - 0.5) * contrast + 0.5 + lift
    return np.clip(g * 255.0 + 0.5, 0, 255).astype(np.uint8)


def _moved_run(frames, block=16):
    """MOSH over camera frames; per frame the share of blocks that moved
    (their timer started again), and the Mosh."""
    m = Mosh()
    moved = []
    for cam in frames:
        m.step(_bent(cam), cam, DT, 2.0, 1.5, block, bleed=0.05)
        moved.append(float((m.timer == 0).mean()))
    return moved, m


def test_a_dim_flat_room_still_answers_the_dancer():
    """The flow ignores a change under its deadband, so in a dim, flat room
    a dancer barely registers. MOSH stretches the contrast of its own flow's
    input there (as far as the camera's noise allows), so the dancer still
    moves at least half as many blocks as in a lit room. (The tear itself
    is as dim as the room, so this counts blocks, not changed pixels.)"""
    scene = DancerScene(cam=CAM)
    lit = [scene.frame(i * DT) for i in range(75)]
    moved_lit, m = _moved_run(lit)
    assert m.stretch == 1.0                        # a lit room is read as it is
    moved_dim, m = _moved_run([_dim(f) for f in lit])
    assert m.stretch > 1.5, m.stretch
    assert np.median(moved_dim[20:]) >= 0.5 * np.median(moved_lit[20:]), (
        np.median(moved_dim[20:]), np.median(moved_lit[20:]))


@pytest.mark.parametrize("noise", ["fresh", "shared"])
def test_a_dim_noisy_empty_room_stays_the_plain_bend(noise):
    """The stretch never lifts the camera's own noise past what the flow
    ignores: a dim, flat, empty room under noise at the flow's own limits
    (3% fresh per pixel at 416x234, 1% shared over 8x8 pixels at 640x360)
    is exactly the bend for ten seconds."""
    rng = np.random.default_rng(4)
    if noise == "fresh":
        cam = CAM
        room = backdrop(*cam, contrast=0.5, level=0.4)

        def grain():
            return rng.standard_normal(room.shape).astype(np.float32) * 0.03
    else:
        cam = (640, 360)
        room = backdrop(*cam, contrast=0.5, level=0.4)

        def grain():
            n = rng.standard_normal((45, 80)).astype(np.float32) * 0.01
            return cv2.resize(n, cam, interpolation=cv2.INTER_NEAREST)
    dim = (room - 0.5) * 0.25 + 0.5 - 0.35
    m = Mosh()
    for i in range(300):
        frame = to_bgr(dim + grain())
        b = _bent(frame)
        assert np.array_equal(m.step(b, frame, DT, 2.0, 1.5, 32, bleed=0.05), b), i


# ---------- 3. a moving dot leaves a trail its own way ----------

def _excess(out, bent):
    """Where MOSH shows more light than the bend: (h, w) bool."""
    return (out.astype(int).sum(-1) - bent.astype(int).sum(-1)) > 120


@pytest.mark.parametrize("direction", [+1, -1])
def test_a_moving_dot_leaves_a_trail_in_its_direction(direction):
    x0, x1 = (40, 160) if direction > 0 else (160, 40)
    frames, scene = _sweep(x0, x1, 40)
    outs, bents, _ = _run(frames)
    ex = _excess(outs[-1], bents[-1])
    ys, xs = np.nonzero(ex)
    assert xs.size > 200, xs.size
    k = W / FLOW_W
    dot_x = x1 * k
    # the trail lies behind the dot, along the path, wider than it is tall
    assert (np.median(xs) - dot_x) * direction < -20
    assert np.ptp(xs) > 2.5 * np.ptp(ys)
    assert abs(np.median(ys) - 58 * H / FLOW_H) < 20


def test_melt_changes_the_tear_clearly():
    """Low Melt lets the dot outrun its own picture (a trail behind it);
    high Melt drags the room over it. Either way the two differ clearly."""
    frames, _ = _sweep(40, 160, 30)
    low, b, _ = _run(frames, melt=0.4)
    high, _, _ = _run(frames, melt=2.4)
    d = np.abs(low[-1].astype(int) - high[-1].astype(int)).mean()
    assert d > 1.0, d
    assert _excess(low[-1], b[-1]).sum() > _excess(high[-1], b[-1]).sum()


def test_the_block_vector_is_flow_times_melt_in_whole_pixels():
    flow = np.zeros((FLOW_H, FLOW_W, 2), np.float32)
    flow[..., 0] = 0.25          # a quarter of the width a second, rightward
    flow[..., 1] = -0.1
    vx, vy, moving = mosh_vectors(flow, W, H, 16, DT, 1.5)
    assert moving.all()
    assert (vx == math.floor(0.25 * W * DT * 1.5 + 0.5)).all()
    assert (vy == math.floor(-0.1 * H * DT * 1.5 + 0.5)).all()


def test_a_block_takes_the_longest_drag_within_reach():
    """One moving block drags its neighbours within MOSH_REACH the same way
    and makes them move; past the reach nothing moves. A longer drag next
    door wins over a block's own; on a tie the block keeps its own."""
    vx = np.zeros((7, 9), np.int32)
    vy = np.zeros((7, 9), np.int32)
    moving = np.zeros((7, 9), bool)
    vx[3, 4], vy[3, 4], moving[3, 4] = 5, -2, True
    bx, by, mov = mosh_reach(vx, vy, moving, reach=1)
    near = np.zeros((7, 9), bool)
    near[2:5, 3:6] = True
    assert np.array_equal(mov, near)
    assert (bx[near] == 5).all() and (by[near] == -2).all()
    assert (bx[~near] == 0).all() and (by[~near] == 0).all()
    # a longer drag next door wins; an equal one does not
    vx[3, 5], vy[3, 5], moving[3, 5] = -6, 0, True
    vx[3, 3], vy[3, 3], moving[3, 3] = 0, 6, True
    bx, by, _ = mosh_reach(vx, vy, moving, reach=1)
    # both 36 beat its own 29; on the tie the left one is first in the scan
    assert (bx[3, 4], by[3, 4]) == (0, 6)
    vx[3, 4], vy[3, 4] = 0, -6                     # its own 36: it keeps it
    bx, by, _ = mosh_reach(vx, vy, moving, reach=1)
    assert (bx[3, 4], by[3, 4]) == (0, -6)
    # zero reach is the block's own drag
    bx, by, mov = mosh_reach(vx, vy, moving, reach=0)
    assert np.array_equal(bx, vx) and np.array_equal(mov, moving)


def test_hold_spreads_each_block_over_its_own_threshold():
    thr = mosh_thresholds(40, 23, 1.0)
    assert thr.min() >= 30 * 1.0 - 1e-3
    assert thr.max() <= 30 * (1.0 + B.MOSH_SPREAD_S) + 1e-3
    assert np.ptp(thr) > 30 * B.MOSH_SPREAD_S * 0.8
    assert (thr < B.MOSH_TIMER_MAX).all()
    assert mosh_thresholds(40, 23, B.MOSH_HOLD[1]).max() < B.MOSH_TIMER_MAX


# ---------- hands ----------

def test_a_closed_pinch_refuses_the_rebuild_and_an_open_palm_wipes():
    rng = np.random.default_rng(2)
    prev = rng.integers(0, 256, (H, W, 3), np.uint8)
    bent = rng.integers(0, 256, (H, W, 3), np.uint8)
    bw, bh, _, _ = mosh_blocks(W, H, 16)
    flow = np.zeros((FLOW_H, FLOW_W, 2), np.float32)
    timer = np.zeros((bh, bw), np.uint8)
    out = prev
    for _ in range(300):
        out, timer = mosh(out, timer, bent, flow, DT, 1, 0.3, 0.3, 16, freeze=True)
    assert np.array_equal(out, prev)                       # still torn
    out, timer = mosh(out, timer, bent, flow, DT, 0, 1.2, 6.0, 16,
                      wipe=(0.5, 0.5, 0.2))
    same = np.all(out == bent, axis=-1)
    assert same[H // 2, W // 2] and not same[5, 5]


# ---------- 5. flashes ----------

def _lum(rgb):
    o = rgb.astype(np.float32)
    return float((o[..., 0] * 0.2126 + o[..., 1] * 0.7152 + o[..., 2] * 0.0722).mean()) / 255.0


def _jumps(lums):
    return sum(1 for a, b in zip(lums, lums[1:]) if abs(b - a) > 0.1)


def test_a_strobing_subject_is_not_turned_into_flashes():
    """A big subject flashing on and off while it swings: MOSH may smear it
    but must add no full-frame jump the bend did not already have."""
    scene = DotScene(cam=CAM, r=40.0, bright=1.0)
    frames = []
    for i in range(120):
        x = 104 + 60 * math.sin(i / 4.0)
        on = (i // 2) % 2 == 0                               # 7.5 Hz strobe
        frames.append(scene.frame(x, 58) if on else to_bgr(scene.bg))
    for melt, hold, block in ((1.2, 1.5, 16), (3.0, 6.0, 32), (0.2, 0.3, 8)):
        outs, bents, _ = _run(frames, melt, hold, block)
        assert _jumps([_lum(o) for o in outs]) <= _jumps([_lum(b) for b in bents])


def _torn(out, bent):
    """Share of pixels MOSH shows differently from the bend."""
    return float((np.abs(out.astype(int) - bent.astype(int)).sum(-1) > 30).mean())


@pytest.mark.parametrize("level", [0.6, 1.0])
def test_a_pulsing_light_does_not_tear_a_still_room(level):
    """A 25% brightness pulse at 7.5 Hz on a still room with a window
    that clips: the flow's brightness fit cannot explain a texel that only
    just clipped, so it reads motion there. MOSH starts its flow again on
    a frame whose brightness jumps, so nothing tears."""
    light, _ = window_room(*CAM)
    m = Mosh()
    for i in range(120):
        k = 1.25 if (i // 2) % 2 == 0 else 1.0
        cam = to_bgr(light * level * k)
        b = _bent(cam)
        out = m.step(b, cam, DT, 2.0, 1.5, 32, bleed=0.05)
        assert _torn(out, b) == 0.0, (i, _torn(out, b))


def test_a_slow_exposure_drift_still_lets_the_dancer_tear():
    """Auto-exposure creeping half a percent a frame is no jump: a moving
    dancer under it still tears the picture."""
    scene = DancerScene(cam=CAM)
    m = Mosh()
    torn = []
    for i in range(60):
        g = scene.frame(i * DT).astype(np.float32) * (1.0 - 0.005 * i)
        cam = np.clip(g + 0.5, 0, 255).astype(np.uint8)
        b = _bent(cam)
        torn.append(_torn(m.step(b, cam, DT, 2.0, 1.5, 16, bleed=0.05), b))
    assert np.median(torn[15:]) > 0.05, np.median(torn[15:])


def test_the_rebuild_never_jumps_the_frames_brightness():
    """A bright subject sweeps a dark room and stops: the torn blocks heal
    in their own time, never as one jump."""
    scene = DotScene(cam=CAM, r=30.0, bright=1.0)
    scene.bg = np.full_like(scene.bg, 0.02)
    moving = [scene.frame(x, 58) for x in np.linspace(30, 180, 30)]
    still = [scene.frame(180, 58)] * 120
    for hold in (B.MOSH_HOLD[0], 1.5):
        outs, _, _ = _run(moving + still, melt=3.0, hold=hold, block=32)
        lums = [_lum(o) for o in outs]
        assert max(abs(b - a) for a, b in zip(lums, lums[1:])) < 0.05
        # over any third of a second the brightness moves under 0.1
        assert max(abs(lums[i + 10] - lums[i]) for i in range(len(lums) - 10)) < 0.1


# ---------- 7. cost ----------

def test_the_mosh_step_is_cheap_at_720p(perf_reference):
    """One MOSH frame at 1280x720 with every block torn, moving and
    bleeding (the worst case): within the ratio budget of the suite's
    reference pass. Measured on the development Mac: 3.3 ms, about 5x the
    reference. A per-block-row Python loop for the bleed measured 16.8 ms
    and fails here."""
    rng = np.random.default_rng(1)
    h, w, block = 720, 1280, 16
    prev = rng.integers(0, 256, (h, w, 3), np.uint8)
    bent = rng.integers(0, 256, (h, w, 3), np.uint8)
    flow = rng.normal(0, 0.2, (FLOW_H, FLOW_W, 2)).astype(np.float32)
    bw, bh, _, _ = mosh_blocks(w, h, block)
    timer = np.zeros((bh, bw), np.uint8)
    bleed = bleed_weight(0.15, DT)

    def one():
        return mosh(prev, timer, bent, flow, DT, 1, 1.2, 1.5, block, bleed=bleed)
    out, _ = one()
    assert not np.array_equal(out, prev)          # it really dragged and bled
    assert_within(best_ms(one), MOSH_RATIO, perf_reference, "mosh 720p")


MOSH_RATIO = 5.0


# ---------- the mode ----------

def test_the_looks_keep_mosh_off_except_the_mosh_looks():
    for name, cfg in BenderMode.BUILTIN.items():
        want = "on" if name in B.MOSH_LOOKS else "off"
        assert cfg["mosh"] == want, name
    assert BenderMode.DEFAULTS["mosh"] == "off"
    assert list(B.MOSH_LOOKS)[0] == B.MOSH_SAFE_LOOK
    assert 2 <= len(B.MOSH_LOOKS) <= 4
    for cfg in B.MOSH_LOOKS.values():
        assert B.MOSH_MELT[0] <= cfg["melt"] <= B.MOSH_MELT[1]
        assert B.MOSH_HOLD[0] <= cfg["hold"] <= B.MOSH_HOLD[1]
        assert cfg["blocks"] in B.MOSH_BLOCKS
        assert cfg["effect"] in B.EFFECTS


def test_existing_looks_are_unchanged():
    """The effect looks are exactly the shared table, with MOSH off."""
    for k, v in B.LOOKS.items():
        assert set(v) == {"effect", "amount", "split", "sort", "copy", "long"}
    assert BenderMode.DEFAULTS["effect"] == "bent cam"
    assert next(iter(BenderMode.BUILTIN)) == "bent cam"


def test_mosh_key_is_free_and_local():
    assert M.COMMAND_KEYS["bender.mosh"] == "w"
    assert "w" in BenderMode.release_keys
    from dtouch.modes import REGISTRY
    switch = {getattr(m, "key", m.id[:1]) for m in REGISTRY}
    assert "w" not in switch


def test_melt_hold_and_blocks_draw_only_while_mosh_is_on():
    from types import SimpleNamespace
    from dtouch.panelspec import visible, walk_spec
    rows = {getattr(w, "attr", None): w for _s, w in walk_spec(BenderMode().panel_spec())}
    for attr in ("bd_melt", "bd_hold", "bd_blocks_idx"):
        assert not visible(SimpleNamespace(bd_mosh_idx=0), rows[attr])
        assert visible(SimpleNamespace(bd_mosh_idx=1), rows[attr])
    assert visible(SimpleNamespace(bd_mosh_idx=0), rows["bd_mosh_idx"])


# ---------- the mode answers the performer ----------

def _mode_run(frames, mosh_on, hands=None, ui_set=None, res=(W, H)):
    """The real mode, every frame bent in the caller (InlineWorker), on a
    stub host at `res`; the outputs. `ui_set` sets panel values first."""
    from types import SimpleNamespace
    from dtouch.bender_worker import InlineWorker

    ui = SimpleNamespace()
    host = SimpleNamespace(ui=ui, res=res, hud=SimpleNamespace(
        toasts=SimpleNamespace(flash=lambda *a, **k: None, hint=lambda *a, **k: None)))
    if hands is not None:
        host.hands = hands
    m = BenderMode()
    m.configure_ui(ui)
    m.start(host)
    m._worker.kill()
    m._worker = InlineWorker()
    ui.bd_mosh_idx = 1 if mosh_on else 0
    for k, v in (ui_set or {}).items():
        setattr(ui, k, v)
    outs = []
    try:
        for cam in frames:
            m.next_due = -math.inf            # bend every frame, whatever the clock
            outs.append(m.step(cam, None, DT))
    finally:
        m.stop()
    return outs


def _mad(a, b):
    return float(np.abs(a.astype(np.float32) - b.astype(np.float32)).mean())


def test_the_mode_answers_motion_and_stays_calm_when_still():
    """Same camera, MOSH off and on. A still room: exactly the same
    picture. A performer crossing it: clearly different, and the tear sits
    where they moved, not across the room."""
    room = DotScene(cam=CAM, r=12.0, bright=0.95)
    still = [room.frame(104, 58)] * 45
    off, on = _mode_run(still, False), _mode_run(still, True)
    for i, (a, b) in enumerate(zip(off, on)):
        assert np.array_equal(a, b), f"MOSH moved a still room on frame {i}"
    xs = np.linspace(30, 180, 45)
    moving = [room.frame(x, 58) for x in xs]
    # 8 px blocks: at this small working size they are what 32 px blocks are
    # at 720p, so the band below is not a sixth of the frame per block
    blocks = {"bd_blocks_idx": B.MOSH_BLOCKS.index(8)}
    off = _mode_run(moving, False, ui_set=blocks)
    on = _mode_run(moving, True, ui_set=blocks)
    tail = [_mad(a, b) for a, b in zip(off[-10:], on[-10:])]
    assert min(tail) > 1.0, tail
    # where it differs: the dot's band of rows and the blocks the tear
    # reaches past it, not the rest of the room
    d = np.abs(off[-1].astype(int) - on[-1].astype(int)).sum(-1) > 30
    reach = (B.MOSH_REACH + 1) * 8
    band = slice(int((58 - 25) * H / FLOW_H) - reach,
                 int((58 + 25) * H / FLOW_H) + reach)
    inside = d[band].mean()
    outside = np.concatenate([d[:band.start], d[band.stop:]]).mean()
    assert inside > 5 * max(outside, 1e-3), (inside, outside)


def _changed(a, b):
    """Share of pixels whose RGB moved by more than 90 in sum: a change
    anyone sees at a glance."""
    return float((np.abs(a.astype(np.int16) - b.astype(np.int16)).sum(-1) > 90).mean())


def test_mosh_clearly_answers_one_dancer_on_a_fixed_camera():
    """A webcam's view: one performer, a fixed camera, no pillarbox and no
    captions, moving at a dancer's everyday pace. With MOSH on (W, as it
    comes) at least a tenth of the picture differs from the plain bend at a
    glance on most frames once they are moving. A tear that only follows
    the live motion rebuilds the live picture and stays near 2%."""
    scene = DancerScene(cam=(640, 360))
    frames = [scene.frame(i * DT) for i in range(75)]
    off, on = _mode_run(frames, False), _mode_run(frames, True)
    shares = [_changed(a, b) for a, b in zip(off[15:], on[15:])]
    assert np.median(shares) >= 0.10, np.median(shares)
    assert np.percentile(shares, 10) >= 0.06, np.percentile(shares, 10)


def test_mosh_stays_the_plain_bend_while_the_dancer_holds_a_pose():
    scene = DancerScene(cam=(640, 360), sway=0.0, swing=0.0)
    frames = [scene.frame(0.0)] * 60
    off, on = _mode_run(frames, False), _mode_run(frames, True)
    for i, (a, b) in enumerate(zip(off, on)):
        assert np.array_equal(a, b), f"MOSH moved a still dancer on frame {i}"


def test_the_tear_rebuilds_once_the_performer_holds_still():
    room = DotScene(cam=CAM, r=12.0, bright=0.95)
    moving = [room.frame(x, 58) for x in np.linspace(30, 180, 30)]
    hold = int(30 * (B.MOSH_OFF["hold"] + B.MOSH_SPREAD_S + 0.4))
    frames = moving + [room.frame(180, 58)] * hold
    off, on = _mode_run(frames, False), _mode_run(frames, True)
    assert _mad(off[30], on[30]) > 1.0
    assert np.array_equal(off[-1], on[-1])


def _palm(x, y, pinch=0.0, span=0.1):
    """Hands with one hand on at camera uv (x, y): an open palm facing the
    camera, or a closed pinch when `pinch` is high."""
    from dtouch.hands import Hand, Hands
    h = Hand("R")
    h.on = h.tracked = True
    h.x, h.y, h.span, h.pinch, h.facing, h.fist = x, y, span, pinch, 1.0, 0.0
    return Hands(right=h, enabled=True)


def _hands_frames(cam=(640, 480), y_uv=0.3, still=60):
    """A dot sweeping the full width of a 4:3 camera at camera uv y, then
    holding still; the output (16:9) crops the camera's top and bottom."""
    scene = DotScene(cam=cam, r=12.0, bright=0.95)
    y = y_uv * cam[1] / scene.k
    moving = [scene.frame(x, y) for x in np.linspace(5, 203, 30)]
    return moving + [scene.frame(203, y)] * still


def test_an_open_palm_heals_the_blocks_under_it_in_the_cropped_picture():
    """The palm's camera uv is moved into the cropped picture: a palm at
    camera (0.25, 0.3) of a 4:3 camera wipes the blocks around crop
    (0.25, 0.233) of the 16:9 output, where the dot tore everywhere else
    along its path."""
    frames = _hands_frames(still=0)
    blocks = {"bd_blocks_idx": B.MOSH_BLOCKS.index(8)}
    off = _mode_run(frames, False, ui_set=blocks)
    bare = _mode_run(frames, True, ui_set=blocks)
    palm = _mode_run(frames, True, hands=_palm(0.25, 0.3), ui_set=blocks)
    cy = int(round((0.3 * 480 - 60) / 360 * H))            # 42: the crop's row
    near = (slice(cy - 6, cy + 6), slice(int(0.25 * W) - 6, int(0.25 * W) + 6))
    far = (slice(cy - 6, cy + 6), slice(int(0.75 * W) - 6, int(0.75 * W) + 6))
    for i in range(20, 30):
        assert np.array_equal(palm[i][near], off[i][near]), i     # healed
    assert max(_mad(bare[i][near], off[i][near]) for i in range(20, 30)) > 1.0
    assert max(_mad(palm[i][far], off[i][far]) for i in range(20, 30)) > 1.0
    # the heal sits on the crop's row, not on the camera's row (0.3 x H)
    d = [np.abs(palm[i].astype(int) - off[i].astype(int)).sum(-1) == 0
         for i in range(20, 30)]
    col = np.mean([x[:, int(0.25 * W)] for x in d], axis=0)
    rows = np.flatnonzero(col == 1.0)
    healed = rows[(rows > 10) & (rows < 80)]
    assert abs(np.median(healed) - cy) < 4, (np.median(healed), cy)


@pytest.mark.parametrize("knobs", [False, True])
def test_a_closed_pinch_holds_the_tear_unless_the_pinch_is_a_knob(knobs):
    """A closed pinch holds the tear past Hold; with the pinch knobs on, a
    pinch is a knob, so the tear heals as usual."""
    frames = _hands_frames(still=60)
    ui = {"bd_hold": B.MOSH_HOLD[0], "hand_knobs": knobs}
    off = _mode_run(frames, False, ui_set=ui)
    on = _mode_run(frames, True, hands=_palm(0.9, 0.9, pinch=0.95), ui_set=ui)
    assert _mad(off[29], on[29]) > 1.0                     # torn while moving
    if knobs:
        assert np.array_equal(off[-1], on[-1])             # healed
    else:
        assert _mad(off[-1], on[-1]) > 1.0                 # still held


def test_the_timer_counts_one_tick_a_frame_at_30_fps_and_half_at_60():
    """Summed frame times floored at MOSH_TICK_HZ: 1/30 s is one tick every
    frame (float drift once made it 0 then 2), 1/60 s one every other."""
    import dtouch.bender_post as BP
    seen = []
    real = BP.mosh

    def spy(*a, **k):
        seen.append(a[5])
        return real(*a, **k)
    BP.mosh = spy
    try:
        cam = DotScene(cam=CAM).frame(80, 58)
        b = _bent(cam)
        for dt, want in ((1 / 30, [1] * 300), (1 / 60, [0, 1] * 150)):
            seen.clear()
            m = Mosh()
            for _ in range(300):
                m.step(b, cam, dt, 1.2, 1.5, 16)
            assert seen == want, dt
    finally:
        BP.mosh = real


def test_mosh_waits_for_the_first_bend():
    """Before the first bend lands the mode shows the unbent camera; MOSH
    must not tear that, or the first frame's natural colours would stay
    stuck in the bend's torn blocks."""
    from types import SimpleNamespace
    ui = SimpleNamespace()
    host = SimpleNamespace(ui=ui, res=(W, H), hud=SimpleNamespace(
        toasts=SimpleNamespace(flash=lambda *a, **k: None, hint=lambda *a, **k: None)))
    m = BenderMode()
    m.configure_ui(ui)
    m.start(host)
    m._worker.kill()
    m._worker = None                       # no bend ever arrives
    m.respawn_at = None
    ui.bd_mosh_idx = 1
    scene = DotScene(cam=CAM, r=12.0)
    try:
        for x in np.linspace(30, 180, 20):
            m.step(scene.frame(x, 58), None, DT)
            assert m.mosh_state.prev is None
    finally:
        m.stop()
