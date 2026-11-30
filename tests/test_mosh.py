"""MOSH, the SIGNAL rack's tear that follows the performer (dtouch.mosh,
dtouch/shaders/mosh/mosh.frag, the rack's MOSH rows, the shell's per-frame
plan).

MOSH runs over every mode's picture, after the mode and before the rest of
the rack. The checks, in order:
  1. the kernel: a still scene comes back as the live picture once Hold has
     passed, block by block; zero flow moves no pixel; a moving dot leaves a
     trail its own way; Melt, the reach and the timers do what they say;
  2. the camera's input: an empty or noisy room stays calm, a dim room
     still answers, a pulsing light or a strobe is no motion;
  3. the shell: in Particles, Dither, Physarum and Circuit Bender the
     picture answers a dancer, is exactly the mode while the room is still
     and heals once the dancer holds still, with and without Glitch, and
     adds no flash; the flow is read once a frame from the camera;
  4. the panel: the rows, their gates, panic, and Circuit Bender without
     its own MOSH;
  5. the GPU: mosh.frag draws exactly what the kernel computes, and the
     GPU rack with MOSH draws what the CPU rack does.
"""
import math
import os

import cv2
import numpy as np
import pytest

import dtouch.mosh as MO
import dtouch.shell as shell_mod
from dtouch import oscompat
from dtouch.flow import FLOW_H, FLOW_W
from dtouch.mosh import (RackMosh, bleed_weight, mosh, mosh_blocks,
                         mosh_reach, mosh_thresholds, mosh_vectors)
from dtouch.shell import Host

from conftest import assert_gpu_matches_cpu, assert_within, best_ms, is_software_gl
from flow_scenes import DancerScene, DotScene, backdrop, to_bgr, window_room
from test_perceptibility import _clock, _FakeTime, _InlineBender, _Writer

MOSH_UNIT_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                             "dtouch", "shaders", "mosh")

DT = 1.0 / 30.0
W, H = 320, 180                     # the output these tests tear at
CAM = (416, 234)                    # the camera: 2x the flow grid, same aspect


def _style(block, bleed=0.0, reach=1, melt=1.0):
    """A style for an exact block size at W x H."""
    return dict(rows=H / block, reach=reach, bleed=bleed, melt=melt)


def _live(cam_bgr):
    """The camera as the mode's picture (RGB, W x H): what MOSH tears."""
    return cv2.cvtColor(cv2.resize(cam_bgr, (W, H), interpolation=cv2.INTER_AREA),
                        cv2.COLOR_BGR2RGB)


def _run(frames, melt=1.2, hold=1.5, block=16, bleed=0.0):
    m = RackMosh()
    outs, lives = [], []
    for cam in frames:
        b = _live(cam)
        outs.append(m.step(b, cam, DT, _style(block, bleed), melt, hold))
        lives.append(b)
    return outs, lives, m


def _sweep(x0, x1, frames, y=58.0, scene=None):
    scene = scene or DotScene(cam=CAM, r=9.0, bright=0.95)
    xs = np.linspace(x0, x1, frames)
    return [scene.frame(x, y) for x in xs], scene


# ---------- 1. the kernel ----------

def test_a_still_body_rebuilds_into_the_live_picture_after_hold():
    hold = 0.6
    moving, scene = _sweep(40, 160, 40)
    still = [scene.frame(160, 58)] * int(30 * (hold + MO.SPREAD_S + 0.5))
    outs, lives, _ = _run(moving + still, hold=hold)
    assert np.abs(outs[39].astype(int) - lives[39]).mean() > 1.0
    assert np.array_equal(outs[-1], lives[-1])


def test_the_rebuild_is_block_by_block_not_a_fade():
    hold = 0.4
    moving, scene = _sweep(30, 170, 36)
    still = [scene.frame(170, 58)] * 60
    outs, lives, _ = _run(moving + still, hold=hold)
    block = 16
    bw, bh, _, _ = mosh_blocks(W, H, block)
    healed = []
    for out, b in zip(outs[36:], lives[36:]):
        same = np.all(out == b, axis=-1)
        per = [same[y * block:(y + 1) * block, x * block:(x + 1) * block].mean()
               for y in range(bh) for x in range(bw)]
        healed.append(sum(p == 1.0 for p in per))
    assert healed == sorted(healed)
    assert len([1 for a, b in zip(healed, healed[1:]) if b > a]) >= 5


def test_turning_mosh_on_starts_clean():
    cam = DotScene(cam=CAM).frame(80, 58)
    outs, lives, _ = _run([cam])
    assert np.array_equal(outs[0], lives[0])


def test_zero_flow_moves_no_pixel_over_600_frames():
    rng = np.random.default_rng(5)
    block = 16
    prev = rng.integers(0, 256, (H, W, 3), np.uint8)
    live = rng.integers(0, 256, (H, W, 3), np.uint8)
    bw, bh, _, _ = mosh_blocks(W, H, block)
    timer = np.zeros((bh, bw), np.uint8)
    flow = np.zeros((FLOW_H, FLOW_W, 2), np.float32)
    out = prev
    for i in range(600):
        out, timer = mosh(out, timer, live, flow, DT, 1, 1.2, MO.HOLD[1], block)
        assert np.all((out == prev) | (out == live), axis=-1).all(), i
    assert np.array_equal(out, live)


def _excess(out, live):
    return (out.astype(int).sum(-1) - live.astype(int).sum(-1)) > 120


@pytest.mark.parametrize("direction", [+1, -1])
def test_a_moving_dot_leaves_a_trail_in_its_direction(direction):
    x0, x1 = (40, 160) if direction > 0 else (160, 40)
    frames, _ = _sweep(x0, x1, 40)
    outs, lives, _ = _run(frames)
    ys, xs = np.nonzero(_excess(outs[-1], lives[-1]))
    assert xs.size > 200, xs.size
    dot_x = x1 * W / FLOW_W
    assert (np.median(xs) - dot_x) * direction < -20
    assert np.ptp(xs) > 2.5 * np.ptp(ys)
    assert abs(np.median(ys) - 58 * H / FLOW_H) < 20


def test_melt_changes_the_tear_clearly():
    frames, _ = _sweep(40, 160, 30)
    low, b, _ = _run(frames, melt=0.4)
    high, _, _ = _run(frames, melt=2.4)
    assert np.abs(low[-1].astype(int) - high[-1].astype(int)).mean() > 1.0
    assert _excess(low[-1], b[-1]).sum() > _excess(high[-1], b[-1]).sum()


def test_the_block_vector_is_flow_times_melt_in_whole_pixels():
    flow = np.zeros((FLOW_H, FLOW_W, 2), np.float32)
    flow[..., 0], flow[..., 1] = 0.25, -0.1
    vx, vy, moving = mosh_vectors(flow, W, H, 16, DT, 1.5)
    assert moving.all()
    assert (vx == math.floor(0.25 * W * DT * 1.5 + 0.5)).all()
    assert (vy == math.floor(-0.1 * H * DT * 1.5 + 0.5)).all()


def test_a_block_takes_the_longest_drag_within_reach():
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
    # two blocks of reach take in a 5 x 5 neighbourhood
    _, _, mov2 = mosh_reach(vx, vy, moving, reach=2)
    assert mov2.sum() == 25
    vx[3, 5], vy[3, 5], moving[3, 5] = -6, 0, True
    vx[3, 3], vy[3, 3], moving[3, 3] = 0, 6, True
    bx, by, _ = mosh_reach(vx, vy, moving, reach=1)
    assert (bx[3, 4], by[3, 4]) == (0, 6)
    vx[3, 4], vy[3, 4] = 0, -6
    bx, by, _ = mosh_reach(vx, vy, moving, reach=1)
    assert (bx[3, 4], by[3, 4]) == (0, -6)
    bx, by, mov = mosh_reach(vx, vy, moving, reach=0)
    assert np.array_equal(bx, vx) and np.array_equal(mov, moving)


def _two_tone(rng, shape):
    return np.where(rng.random(shape[:2])[..., None] < 0.5, 0, 255).astype(np.uint8) \
        * np.ones(shape, np.uint8)


def test_the_bleed_picks_live_or_held_per_pixel_and_never_mixes_them():
    """A moving block's bleed shows the live picture on its share of the
    pixels and the held one on the rest: every output pixel is one or the
    other, so a two-tone picture (Dither) stays two-tone."""
    rng = np.random.default_rng(11)
    block = 16
    prev = _two_tone(rng, (H, W, 3))
    live = _two_tone(rng, (H, W, 3))
    bw, bh, _, _ = mosh_blocks(W, H, block)
    timer = np.zeros((bh, bw), np.uint8)
    flow = np.zeros((FLOW_H, FLOW_W, 2), np.float32)
    flow[..., 0] = 1e-4                    # every block moves, drag 0 px
    bleed = bleed_weight(0.25, DT)
    out, _ = mosh(prev, timer, live, flow, DT, 1, 1.2, 1.5, block, bleed=bleed, salt=3)
    assert set(np.unique(out)) <= {0, 255}
    took = np.all(out == live, axis=-1) & np.any(prev != live, axis=-1)
    kept = np.all(out == prev, axis=-1)
    assert (took | kept).all()
    share = took.sum() / float(np.any(prev != live, axis=-1).sum())
    assert abs(share - bleed / 256.0) < 0.02, share
    # a new frame (salt) picks other pixels, so a long move still shows you
    out2, _ = mosh(prev, timer, live, flow, DT, 1, 1.2, 1.5, block, bleed=bleed, salt=4)
    assert not np.array_equal(out, out2)
    # the whole weight shows live; none shows held
    full, _ = mosh(prev, timer, live, flow, DT, 1, 1.2, 1.5, block, bleed=256)
    assert np.array_equal(full, live)


def test_the_bleed_comes_in_short_streaks_along_each_row():
    """With a dash of D pixels the bleed picks whole runs of D pixels along
    a row (each row's runs shifted), so the live picture shows through in
    streaks that the drag smears, not as single-pixel dust."""
    rng = np.random.default_rng(13)
    block, dash = 16, 6
    prev = np.zeros((H, W, 3), np.uint8)
    live = np.full((H, W, 3), 255, np.uint8)
    bw, bh, _, _ = mosh_blocks(W, H, block)
    timer = np.zeros((bh, bw), np.uint8)
    flow = np.zeros((FLOW_H, FLOW_W, 2), np.float32)
    flow[..., 0] = 1e-4
    bleed = bleed_weight(0.25, DT)
    out, _ = mosh(prev, timer, live, flow, DT, 1, 1.2, 1.5, block, bleed=bleed,
                  salt=int(rng.integers(0, 1000)), dash=dash)
    took = out[..., 0] == 255
    assert abs(took.mean() - bleed / 256.0) < 0.03, took.mean()
    ys, xs = np.mgrid[0:H, 0:W]
    run = (xs + (ys * 37) % dash) // dash
    for y in range(H):
        for r in np.unique(run[y]):
            seg = took[y][run[y] == r]
            assert seg.all() or not seg.any(), (y, r)
    # the plan's dash is a share of the picture's height, like the blocks
    cam = DotScene(cam=CAM).frame(80, 58)
    assert RackMosh().plan(cam, DT, "tear", 2.0, 1.5, 1280, 720).dash == 24
    assert RackMosh().plan(cam, DT, "tear", 2.0, 1.5, 3840, 2160).dash == 72


def test_ragged_blocks_fray_the_grid_by_whole_cells():
    """A frayed pixel takes the block a hashed offset of at most `ragged`
    pixels lands in, one offset per cell; ragged 0 is the plain grid."""
    block, ragged, cell = 16, 16, 4
    bx0, by0 = MO.ragged_blocks(H, W, block, 0, cell)
    ys, xs = np.mgrid[0:H, 0:W]
    assert np.array_equal(bx0, xs // block) and np.array_equal(by0, ys // block)
    bx, by = MO.ragged_blocks(H, W, block, ragged, cell)
    # the block it takes lies within `ragged` pixels of the pixel
    assert (bx * block <= np.minimum(xs + ragged, W - 1)).all()
    assert ((bx + 1) * block > np.maximum(xs - ragged, 0)).all()
    assert (by * block <= np.minimum(ys + ragged, H - 1)).all()
    assert ((by + 1) * block > np.maximum(ys - ragged, 0)).all()
    moved = (bx != bx0) | (by != by0)
    assert 0.2 < moved.mean() < 0.8, moved.mean()


def test_a_soft_tear_has_frayed_edges_not_a_box():
    """One torn block on a soft mode: the torn pixels spill past the
    block's square and leave holes inside it, so its edge is ragged."""
    block = 16
    prev = np.zeros((H, W, 3), np.uint8)
    live = np.full((H, W, 3), 255, np.uint8)
    bw, bh, _, _ = mosh_blocks(W, H, block)
    timer = np.full((bh, bw), MO.TIMER_MAX, np.uint8)
    timer[5, 9] = 0                        # the one torn, still block
    flow = np.zeros((FLOW_H, FLOW_W, 2), np.float32)
    crisp, _ = mosh(prev, timer, live, flow, DT, 0, 1.2, 1.5, block)
    torn = crisp[..., 0] == 0
    box = np.zeros((H, W), bool)
    box[5 * block:6 * block, 9 * block:10 * block] = True
    assert np.array_equal(torn, box)
    soft, _ = mosh(prev, timer, live, flow, DT, 0, 1.2, 1.5, block,
                   ragged=block, cell=4)
    torn = soft[..., 0] == 0
    assert (torn & ~box).sum() > 0.2 * box.sum()
    assert (box & ~torn).sum() > 0.2 * box.sum()


def test_smooth_drags_blend_the_block_drags_between_their_centres():
    """A smooth tear's drag at a pixel is the block drags blended between
    the blocks' centres by whole-pixel weights and rounded to whole
    pixels: a block centre takes its own drag, the edges take the end
    blocks', and a pixel between two centres lies between their drags."""
    rng = np.random.default_rng(4)
    block, h, w = 12, 70, 101
    bw, bh, _, _ = mosh_blocks(w, h, block)
    vx = rng.integers(-40, 41, (bh, bw)).astype(np.int32)
    vy = rng.integers(-40, 41, (bh, bw)).astype(np.int32)
    dx, dy = MO.smooth_drags(vx, vy, h, w, block)
    assert dx.shape == dy.shape == (h, w)
    c = block // 2
    for by in range(bh):
        for bx in range(bw):
            y, x = by * block + c, bx * block + c
            if y < h and x < w:
                assert (dx[y, x], dy[y, x]) == (vx[by, bx], vy[by, bx])
    # before the first centre: the first block's drag
    assert np.array_equal(dx[0, :c], np.full(c, vx[0, 0]))
    # between two centres on a row through the centres: the rounded blend
    y = c
    for x in range(c, min(w, (bw - 1) * block + c)):
        f = (x - c) % block
        b0 = (x - c) // block
        a, b = int(vx[0, b0]), int(vx[0, b0 + 1])
        assert dx[y, x] == math.floor((a * (block - f) + b * f) / block + 0.5)
    const = MO.smooth_drags(np.full((bh, bw), -7, np.int32),
                            np.full((bh, bw), 3, np.int32), h, w, block)
    assert (const[0] == -7).all() and (const[1] == 3).all()


def _coords(h, w):
    """A picture whose pixels name their own place: R = x mod 256,
    G = x // 256, B = y."""
    ys, xs = np.mgrid[0:h, 0:w]
    return np.dstack([xs & 255, xs >> 8, ys]).astype(np.uint8)


def test_a_smooth_tear_bends_a_line_instead_of_chopping_it():
    """The soft tear drags each pixel by the blended drag (smooth_drags),
    so a sheared drag moves neighbouring pixels by drags that differ by
    at most a pixel: a fine line bends along the motion. The frayed grid
    alone (no smooth) jumps by whole block drags between cells, which
    chops thin lines into specks."""
    block = 16
    bw, bh, _, _ = mosh_blocks(W, H, block)
    prev = _coords(H, W)
    live = np.zeros((H, W, 3), np.uint8)
    timer = np.zeros((bh, bw), np.uint8)
    # a shear: each block column is dragged down about 4 pixels further
    # than the one to its left (40 pixels up at the left edge, 40 down at
    # the right)
    flow = np.zeros((FLOW_H, FLOW_W, 2), np.float32)
    flow[..., 1] = np.linspace(-3.33, 3.33, FLOW_W, dtype=np.float32)[None, :]
    kw = dict(ragged=block, cell=4)

    def drag_y(out):
        return np.mgrid[0:H, 0:W][0] - out[..., 2].astype(np.int32)

    rough, _ = mosh(prev, timer, live, flow, DT, 0, 2.0, 1.5, block, **kw)
    smooth, _ = mosh(prev, timer, live, flow, DT, 0, 2.0, 1.5, block, smooth=True, **kw)
    inner = (slice(48, H - 48), slice(block, W - block))   # off the clamped edge
    assert np.abs(np.diff(drag_y(smooth)[inner], axis=1)).max() <= 1
    assert np.abs(np.diff(drag_y(rough)[inner], axis=1)).max() > 2


def test_held_still_blocks_keep_their_smear_and_take_no_bleed():
    """Only moving blocks bleed: a torn block that holds still (or is
    frozen by a closed pinch) stays exactly as torn until its threshold."""
    rng = np.random.default_rng(12)
    block = 16
    prev = rng.integers(0, 256, (H, W, 3), np.uint8)
    live = rng.integers(0, 256, (H, W, 3), np.uint8)
    bw, bh, _, _ = mosh_blocks(W, H, block)
    timer = np.zeros((bh, bw), np.uint8)
    still = np.zeros((FLOW_H, FLOW_W, 2), np.float32)
    bleed = bleed_weight(0.25, DT)
    hold = 1.5
    n = int(30 * hold) - 2                 # fewer ticks than any threshold
    out = prev
    for i in range(n):
        out, timer = mosh(out, timer, live, still, DT, 1, 1.2, hold, block,
                          bleed=bleed, salt=i)
        assert np.array_equal(out, prev), i
    for i in range(300):
        out, timer = mosh(out, timer, live, still, DT, 1, 1.2, hold, block,
                          freeze=True, bleed=bleed, salt=i)
    assert np.array_equal(out, prev)


def test_hold_spreads_each_block_over_its_own_threshold():
    thr = mosh_thresholds(40, 23, 1.0)
    assert thr.min() >= 30 * 1.0 - 1e-3
    assert thr.max() <= 30 * (1.0 + MO.SPREAD_S) + 1e-3
    assert np.ptp(thr) > 30 * MO.SPREAD_S * 0.8
    assert mosh_thresholds(40, 23, MO.HOLD[1]).max() < MO.TIMER_MAX


def test_a_closed_pinch_refuses_the_rebuild_and_an_open_palm_wipes():
    rng = np.random.default_rng(2)
    prev = rng.integers(0, 256, (H, W, 3), np.uint8)
    live = rng.integers(0, 256, (H, W, 3), np.uint8)
    bw, bh, _, _ = mosh_blocks(W, H, 16)
    flow = np.zeros((FLOW_H, FLOW_W, 2), np.float32)
    timer = np.zeros((bh, bw), np.uint8)
    out = prev
    for _ in range(300):
        out, timer = mosh(out, timer, live, flow, DT, 1, 0.3, 0.3, 16, freeze=True)
    assert np.array_equal(out, prev)
    out, timer = mosh(out, timer, live, flow, DT, 0, 1.2, 6.0, 16, wipe=(0.5, 0.5, 0.2))
    same = np.all(out == live, axis=-1)
    assert same[H // 2, W // 2] and not same[5, 5]


def test_the_timer_counts_one_tick_a_frame_at_30_fps_and_half_at_60():
    cam = DotScene(cam=CAM).frame(80, 58)
    for dt, want in ((1 / 30, [1] * 300), (1 / 60, [0, 1] * 150)):
        m = RackMosh()
        seen = [m.plan(cam, dt, "tear", 2.0, 1.5, W, H).ticks for _ in range(300)]
        assert seen == want, dt


def test_the_styles_are_resolution_free_and_distinct():
    """A style names block ROWS, so a tear is the same share of the picture
    at 720p and 4K; shatter tears finer than tear, and both stay inside the
    rack's own limits."""
    assert MO.LADDER[0] == "off" and set(MO.LADDER[1:]) == set(MO.STYLES)
    assert MO.LADDER[1] == "tear"                       # the default look
    for name, s in MO.STYLES.items():
        assert 0.0 <= s["bleed"] <= 0.5 and s["reach"] >= 1, name
    assert MO.block_px(720, MO.STYLES["tear"]) > MO.block_px(720, MO.STYLES["shatter"])
    assert MO.block_px(2160, MO.STYLES["tear"]) == 3 * MO.block_px(720, MO.STYLES["tear"])
    assert MO.block_px(20, MO.STYLES["shatter"]) == MO.MIN_BLOCK


# ---------- 2. what the camera shows ----------

def test_a_still_noisy_room_stays_the_live_picture():
    room = backdrop(*CAM, contrast=0.5, level=0.4)
    rng = np.random.default_rng(11)
    frames = [to_bgr(room + rng.standard_normal(room.shape).astype(np.float32) * 0.02)
              for _ in range(300)]
    outs, lives, _ = _run(frames)
    for i, (o, b) in enumerate(zip(outs, lives)):
        assert np.array_equal(o, b), f"the empty room moved on frame {i}"


def _dim(cam_bgr, lift=-0.35, contrast=0.25):
    g = (cam_bgr.astype(np.float32) / 255.0 - 0.5) * contrast + 0.5 + lift
    return np.clip(g * 255.0 + 0.5, 0, 255).astype(np.uint8)


def _moved_share(frames, block=16):
    m = RackMosh()
    moved = []
    for cam in frames:
        m.step(_live(cam), cam, DT, _style(block, 0.05), 2.0, 1.5)
        moved.append(float((m.timer == 0).mean()))
    return moved, m


def test_a_dim_flat_room_still_answers_the_dancer():
    scene = DancerScene(cam=CAM)
    lit = [scene.frame(i * DT) for i in range(75)]
    moved_lit, m = _moved_share(lit)
    assert m.stretch == 1.0
    moved_dim, m = _moved_share([_dim(f) for f in lit])
    assert m.stretch > 1.5, m.stretch
    assert np.median(moved_dim[20:]) >= 0.5 * np.median(moved_lit[20:])


def test_a_dim_noisy_empty_room_stays_the_live_picture():
    rng = np.random.default_rng(4)
    room = backdrop(*CAM, contrast=0.5, level=0.4)
    dim = (room - 0.5) * 0.25 + 0.5 - 0.35
    m = RackMosh()
    for i in range(300):
        frame = to_bgr(dim + rng.standard_normal(room.shape).astype(np.float32) * 0.03)
        b = _live(frame)
        assert np.array_equal(m.step(b, frame, DT, "tear", 2.0, 1.5), b), i


def _lum(rgb):
    o = rgb.astype(np.float32)
    return float((o[..., 0] * 0.2126 + o[..., 1] * 0.7152 + o[..., 2] * 0.0722).mean()) / 255.0


def _jumps(lums, step=0.1):
    return sum(1 for a, b in zip(lums, lums[1:]) if abs(b - a) > step)


def test_a_strobing_subject_is_not_turned_into_flashes():
    scene = DotScene(cam=CAM, r=40.0, bright=1.0)
    frames = []
    for i in range(120):
        x = 104 + 60 * math.sin(i / 4.0)
        frames.append(scene.frame(x, 58) if (i // 2) % 2 == 0 else to_bgr(scene.bg))
    for melt, hold, block in ((1.2, 1.5, 16), (3.0, 6.0, 32), (0.2, 0.3, 8)):
        outs, lives, _ = _run(frames, melt, hold, block)
        assert _jumps([_lum(o) for o in outs]) <= _jumps([_lum(b) for b in lives])


def _torn(out, live):
    return float((np.abs(out.astype(int) - live.astype(int)).sum(-1) > 30).mean())


@pytest.mark.parametrize("level", [0.6, 1.0])
def test_a_pulsing_light_does_not_tear_a_still_room(level):
    light, _ = window_room(*CAM)
    m = RackMosh()
    for i in range(120):
        cam = to_bgr(light * level * (1.25 if (i // 2) % 2 == 0 else 1.0))
        b = _live(cam)
        out = m.step(b, cam, DT, "tear", 2.0, 1.5)
        assert _torn(out, b) == 0.0, (i, _torn(out, b))


def test_the_rebuild_never_jumps_the_frames_brightness():
    scene = DotScene(cam=CAM, r=30.0, bright=1.0)
    scene.bg = np.full_like(scene.bg, 0.02)
    moving = [scene.frame(x, 58) for x in np.linspace(30, 180, 30)]
    still = [scene.frame(180, 58)] * 120
    for hold in (MO.HOLD[0], 1.5):
        outs, _, _ = _run(moving + still, melt=3.0, hold=hold, block=32)
        lums = [_lum(o) for o in outs]
        assert max(abs(b - a) for a, b in zip(lums, lums[1:])) < 0.05
        assert max(abs(lums[i + 10] - lums[i]) for i in range(len(lums) - 10)) < 0.1


def test_the_mosh_step_is_cheap_at_720p(perf_reference):
    """One MOSH frame at 1280x720, every block torn, moving and bleeding.
    Measured on the development Mac: about 3 ms, 5x the reference."""
    rng = np.random.default_rng(1)
    h, w, block = 720, 1280, 16
    prev = rng.integers(0, 256, (h, w, 3), np.uint8)
    live = rng.integers(0, 256, (h, w, 3), np.uint8)
    flow = rng.normal(0, 0.2, (FLOW_H, FLOW_W, 2)).astype(np.float32)
    bw, bh, _, _ = mosh_blocks(w, h, block)
    timer = np.zeros((bh, bw), np.uint8)
    bleed = bleed_weight(0.15, DT)

    def one():
        return mosh(prev, timer, live, flow, DT, 1, 1.2, 1.5, block, bleed=bleed)
    out, _ = one()
    assert not np.array_equal(out, prev)
    assert_within(best_ms(one), 5.0, perf_reference, "mosh 720p")


# ---------- 3. the shell: every mode ----------

def _modes():
    from dtouch.modes.dithergirl import DitherGirlMode
    from dtouch.modes.particles import ParticlesMode
    from dtouch.modes.physarum import PhysarumMode
    return {
        "particles": lambda: ParticlesMode(n=12000, grid=(96, 54), seed=1),
        "dithergirl": lambda: DitherGirlMode(),
        "physarum": lambda: PhysarumMode(engine="cpu", grid=(160, 90), n=16000,
                                         seed=7, matte="luma"),
        "bender": lambda: _InlineBender(),
    }


MODES = ("particles", "dithergirl", "physarum", "bender")
HOST_RES = (320, 180)


class _ListSource:
    name = "list"

    def __init__(self, frames, on_read):
        self.frames, self.i, self.on_read = frames, 0, on_read

    def read(self):
        if self.i >= len(self.frames):
            return False, None
        f = self.frames[self.i]
        self.i += 1
        _clock["t"] += DT
        self.on_read(self.i)
        return True, f.copy()

    def release(self):
        pass


def _host_run(mode_id, frames, tmp_path, monkeypatch, ui=None, spy=None, look=None):
    """The real shell, headless, at 1/30 s a frame; every output frame.
    `ui` is written onto the panel state before the first frame, after the
    mode's built-in `look` when one is named."""
    _clock["t"] = 0.0
    holder, wr = {}, _Writer()

    def fake_start(self):
        self.writer, self.rec_path = wr, "fake"

    def on_read(i):
        if i == 1:
            u = holder["host"].ui
            if look is not None:
                h = holder["host"]
                assert h._apply_look(look, type(h.mode).BUILTIN[look])
            for k, v in (ui or {}).items():
                setattr(u, k, v)
            u.record = True

    monkeypatch.setattr(shell_mod, "time", _FakeTime())
    monkeypatch.setattr(Host, "_start_recording", fake_start)
    tag = f"{mode_id}-{len(list(tmp_path.iterdir()))}"
    host = Host(_modes()[mode_id](), source=_ListSource(frames, on_read),
                res=HOST_RES, show=False, max_frames=len(frames), preset=None,
                presets_path=str(tmp_path / f"{tag}p.json"),
                state_path=str(tmp_path / f"{tag}s.json"))
    holder["host"] = host
    if spy is not None:
        spy(host)
    host.run()
    stop = getattr(host.mode, "really_stop", None) or host.mode.stop
    stop()
    assert len(wr.frames) >= len(frames) - 2, len(wr.frames)
    return wr.frames


def _changed(a, b):
    return float((np.abs(a.astype(np.int16) - b.astype(np.int16)).sum(-1) > 90).mean())


DANCER_CAM = (640, 360)


@pytest.mark.parametrize("mode_id", MODES)
def test_a_still_room_is_exactly_the_mode_with_mosh_on(mode_id, tmp_path, monkeypatch):
    still = [DancerScene(cam=DANCER_CAM, sway=0.0, swing=0.0).frame(0.0)] * 40
    off = _host_run(mode_id, still, tmp_path, monkeypatch, ui={"mosh_idx": 0})
    on = _host_run(mode_id, still, tmp_path, monkeypatch, ui={"mosh_idx": 1})
    for i, (a, b) in enumerate(zip(off, on)):
        assert np.array_equal(a, b), f"{mode_id}: MOSH moved a still room on frame {i}"


# Share of the picture MOSH changes at a glance, median over the moving
# frames, per mode: about two thirds of what tear and shatter measure here
# (particles 0.047 / 0.050, dither 0.090 / 0.080, physarum 0.115 / 0.093,
# bender 0.12 / 0.10). Particles draws a mostly black picture, so less of
# its frame has anything to tear. Dither's two tones agree on about half
# their pixels wherever they tear, so it counts about half its torn area.
# Physarum's soft tear bleeds faster, so its torn patches show less.
ANSWER_FLOOR = {"particles": 0.03, "dithergirl": 0.053, "physarum": 0.06,
                "bender": 0.07}


@pytest.mark.parametrize("mode_id", MODES)
def test_mosh_answers_a_dancer_in_every_mode(mode_id, tmp_path, monkeypatch):
    scene = DancerScene(cam=DANCER_CAM)
    frames = [scene.frame(i * DT) for i in range(60)]
    off = _host_run(mode_id, frames, tmp_path, monkeypatch, ui={"mosh_idx": 0})
    for idx in (1, 2):
        on = _host_run(mode_id, frames, tmp_path, monkeypatch, ui={"mosh_idx": idx})
        shares = [_changed(a, b) for a, b in zip(off[15:], on[15:])]
        assert np.median(shares) >= ANSWER_FLOOR[mode_id], (mode_id, idx, np.median(shares))


@pytest.mark.parametrize("mode_id", MODES)
def test_the_tear_heals_once_the_dancer_holds_still(mode_id, tmp_path, monkeypatch):
    scene = DancerScene(cam=DANCER_CAM)
    moving = [scene.frame(i * DT) for i in range(30)]
    hold = int(30 * (MO.DEFAULT_HOLD + MO.SPREAD_S + 0.5))
    frames = moving + [moving[-1]] * hold
    off = _host_run(mode_id, frames, tmp_path, monkeypatch, ui={"mosh_idx": 0})
    on = _host_run(mode_id, frames, tmp_path, monkeypatch, ui={"mosh_idx": 1})
    assert _changed(off[29], on[29]) > ANSWER_FLOOR[mode_id] / 2, mode_id
    assert np.array_equal(off[-1], on[-1]), mode_id


@pytest.mark.parametrize("mode_id", MODES)
def test_mosh_adds_no_flash(mode_id, tmp_path, monkeypatch):
    """A dancer under a light that pulses at 7.5 Hz: MOSH adds no
    full-frame jump the mode did not already show, and the picture stays
    under the rack's floor of 3 flashes a second. The shell's output
    limiter (dtouch.flashguard) is passed through here, so what is measured
    is MOSH itself: the limiter holds the two runs by its own tile measure,
    which is not this test's whole-frame mean."""
    from dtouch.flashguard import FlashLimiter
    monkeypatch.setattr(FlashLimiter, "process", lambda self, frame, now=None: frame)
    scene = DancerScene(cam=DANCER_CAM)
    frames = []
    for i in range(90):
        f = scene.frame(i * DT).astype(np.float32) * (1.3 if (i // 2) % 2 == 0 else 0.7)
        frames.append(np.clip(f, 0, 255).astype(np.uint8))
    off = _host_run(mode_id, frames, tmp_path, monkeypatch, ui={"mosh_idx": 0})
    on = _host_run(mode_id, frames, tmp_path, monkeypatch, ui={"mosh_idx": 2})
    j_off, j_on = _jumps([_lum(o) for o in off]), _jumps([_lum(o) for o in on])
    assert j_on <= j_off, (mode_id, j_on, j_off)
    # the moving dancer alone (no strobe): MOSH stays under 3 a second
    calm = [scene.frame(i * DT) for i in range(90)]
    on = _host_run(mode_id, calm, tmp_path, monkeypatch, ui={"mosh_idx": 2})
    assert _jumps([_lum(o) for o in on]) <= 3 * len(on) / 30.0


def test_physarum_asks_for_a_soft_tear_and_bender_a_crisp_one(tmp_path, monkeypatch):
    """A soft picture (Physarum's veins) tears with frayed edges, a
    smooth drag and no per-pixel bleed: a scatter of live pixels through
    thin veins reads as grey speckle, so the veins bend along the motion
    instead, and a moving block bleeds whole (block_bleed). Circuit
    Bender and Dither keep the crisp grid and its per-pixel bleed."""
    scene = DancerScene(cam=DANCER_CAM)
    frames = [scene.frame(i * DT) for i in range(4)]
    plans = {}
    for mode_id in ("physarum", "bender", "dithergirl"):
        seen = []

        def spy(host, seen=seen):
            real = host._plan_mosh

            def wrapped(frame, dt):
                p = real(frame, dt)
                seen.append(p)
                return p
            host._plan_mosh = wrapped
        _host_run(mode_id, frames, tmp_path, monkeypatch, ui={"mosh_idx": 1}, spy=spy)
        plans[mode_id] = [p for p in seen if p is not None][-1]
    soft, crisp = plans["physarum"], plans["bender"]
    assert crisp.ragged == 0 and plans["dithergirl"].ragged == 0
    assert soft.ragged == soft.block and soft.cell == max(1, soft.block // 4)
    assert not crisp.smooth and not plans["dithergirl"].smooth
    assert soft.smooth and crisp.bleed > 0
    assert soft.block_bleed and soft.bleed > 0
    assert not crisp.block_bleed and not plans["dithergirl"].block_bleed


def test_physarum_torn_patches_keep_refreshing_while_the_dancer_moves(tmp_path,
                                                                     monkeypatch):
    """Five seconds of a dancer who never stops over Physarum's soft tear:
    no torn patch freezes. Every pixel MOSH tore shows the live mold again
    within a bounded time, the moving ones by their whole-block bleed and
    the still ones by Hold, so no flat dead patch stays while the dancer
    keeps moving there. Before the block bleed, blocks under the dancer
    stayed torn for the whole run."""
    scene = DancerScene(cam=DANCER_CAM)
    frames = [scene.frame(i * DT) for i in range(150)]
    off = _host_run("physarum", frames, tmp_path, monkeypatch, ui={"mosh_idx": 0})
    on = _host_run("physarum", frames, tmp_path, monkeypatch, ui={"mosh_idx": 1})
    stale = np.zeros(off[0].shape[:2], np.int32)
    worst = np.zeros_like(stale)
    torn_any = 0.0
    for a, b in zip(off, on):
        torn = np.abs(a.astype(np.int16) - b.astype(np.int16)).sum(-1) > 30
        torn_any = max(torn_any, float(torn.mean()))
        stale = np.where(torn, stale + 1, 0)
        worst = np.maximum(worst, stale)
    assert torn_any > 0.05, torn_any                  # MOSH really tore the mold
    # the slowest a still block heals (Hold + its spread), plus a margin
    bound = int(MO.TICK_HZ * (MO.DEFAULT_HOLD + MO.SPREAD_S)) + 15
    # measured: 0.037 before the block bleed, 0.0019 after it on the Mac
    # and 0.0020 on llvmpipe (the mold is a GPU simulation, so its pixels
    # differ by renderer); the bound sits between with room both ways
    frozen = float((worst > bound).mean())
    assert frozen < 0.005, (frozen, int(worst.max()), bound)


def test_dither_stays_two_tone_with_mosh_on(tmp_path, monkeypatch):
    """Each torn pixel is the live picture or the held one, so Dither's
    1-bit picture keeps its two tones under a moving dancer."""
    scene = DancerScene(cam=DANCER_CAM)
    frames = [scene.frame(i * DT) for i in range(45)]
    off = _host_run("dithergirl", frames, tmp_path, monkeypatch, ui={"mosh_idx": 0})
    tones = {tuple(c) for o in off for c in np.unique(o.reshape(-1, 3), axis=0)}
    assert len(tones) == 2, tones
    on = _host_run("dithergirl", frames, tmp_path, monkeypatch, ui={"mosh_idx": 2})
    for i, o in enumerate(on):
        got = {tuple(c) for c in np.unique(o.reshape(-1, 3), axis=0)}
        assert got <= tones, (i, got)
    assert max(_changed(a, b) for a, b in zip(off, on)) > 0.03


MOSH_LOOKS = ("mosh", "mosh phosphor")


def test_dither_ships_mosh_as_a_look_after_the_older_ones():
    """Mosh over Dither is a named look: `mosh` and `mosh phosphor` come
    after every older Dither look, so none of those leaves its number key
    (test_dither_shared pins the slots); the Stage leads Dither with them
    instead. `mosh phosphor` dithers in another pattern and colour. Both
    carry Mosh on, with their own Melt and Hold."""
    from dtouch.modes.dithergirl import DitherGirlMode
    from dtouch.shell import BANK_SEED_MAX
    names = list(DitherGirlMode.BUILTIN)
    assert names[-2:] == list(MOSH_LOOKS)
    assert names[0] == DitherGirlMode().safe_look()
    assert names.index("mosh") >= BANK_SEED_MAX
    a, b = (DitherGirlMode.BUILTIN[n] for n in MOSH_LOOKS)
    for look in (a, b):
        sig = look["signal"]
        assert sig["mosh"] in MO.LADDER[1:]
        assert MO.MELT[0] <= sig["melt"] <= MO.MELT[1]
        assert MO.HOLD[0] <= sig["hold"] <= MO.HOLD[1]
        assert look["bits"] == 1.0                 # the 1-bit look
    assert (a["algorithm"], a["palette"]) != (b["algorithm"], b["palette"])


@pytest.mark.parametrize("name", MOSH_LOOKS)
def test_the_mosh_looks_tear_a_dancer_and_leave_a_still_room_alone(name, tmp_path,
                                                                   monkeypatch):
    """Picking a Mosh look turns Mosh on: a still room is the look's own
    picture, a dancer tears it in the look's two tones only, and the tear
    stays under the flash floor."""
    still = [DancerScene(cam=DANCER_CAM, sway=0.0, swing=0.0).frame(0.0)] * 30
    off = _host_run("dithergirl", still, tmp_path, monkeypatch, look=name,
                    ui={"mosh_idx": 0})
    on = _host_run("dithergirl", still, tmp_path, monkeypatch, look=name)
    for a, b in zip(off, on):
        assert np.array_equal(a, b), name
    tones = {tuple(c) for o in off for c in np.unique(o.reshape(-1, 3), axis=0)}
    assert len(tones) == 2, tones
    scene = DancerScene(cam=DANCER_CAM)
    frames = [scene.frame(i * DT) for i in range(60)]
    off = _host_run("dithergirl", frames, tmp_path, monkeypatch, look=name,
                    ui={"mosh_idx": 0})
    on = _host_run("dithergirl", frames, tmp_path, monkeypatch, look=name)
    for o in on:
        assert {tuple(c) for c in np.unique(o.reshape(-1, 3), axis=0)} <= tones
    assert np.median([_changed(a, b) for a, b in zip(off[15:], on[15:])]) \
        >= ANSWER_FLOOR["dithergirl"]
    assert _jumps([_lum(o) for o in on]) <= 3 * len(on) / 30.0


def test_mosh_runs_with_glitch_off_and_on(tmp_path, monkeypatch):
    """MOSH is its own row: it tears with Glitch off, and with Glitch on
    the rest of the rack bends the torn picture."""
    scene = DancerScene(cam=DANCER_CAM)
    frames = [scene.frame(i * DT) for i in range(45)]
    for glitch in (False, True):
        off = _host_run("dithergirl", frames, tmp_path, monkeypatch,
                        ui={"mosh_idx": 0, "glitch": glitch})
        on = _host_run("dithergirl", frames, tmp_path, monkeypatch,
                       ui={"mosh_idx": 1, "glitch": glitch})
        assert np.median([_changed(a, b) for a, b in zip(off[15:], on[15:])]) > 0.05, glitch
    still = [frames[0]] * 30
    off = _host_run("dithergirl", still, tmp_path, monkeypatch, ui={"mosh_idx": 0, "glitch": True})
    on = _host_run("dithergirl", still, tmp_path, monkeypatch, ui={"mosh_idx": 1, "glitch": True})
    for a, b in zip(off, on):
        assert np.array_equal(a, b)


def test_the_flow_reads_the_camera_once_a_frame(tmp_path, monkeypatch):
    calls, seen = [], []

    def spy(host):
        real = host.mosh.flow.step_luma

        def step_luma(luma, mask, dt):
            calls.append(luma.shape)
            return real(luma, mask, dt)
        host.mosh.flow.step_luma = step_luma
        real_plan = host.mosh.plan

        def plan(cam, *a, **k):
            seen.append(cam.shape)
            return real_plan(cam, *a, **k)
        host.mosh.plan = plan

    frames = [DancerScene(cam=DANCER_CAM).frame(i * DT) for i in range(20)]
    out = _host_run("particles", frames, tmp_path, monkeypatch, ui={"mosh_idx": 1}, spy=spy)
    assert len(calls) == len(seen) >= len(out)
    assert all(s[:2] == (DANCER_CAM[1], DANCER_CAM[0]) for s in seen)
    # and with MOSH off nothing reads it
    calls.clear()
    seen.clear()
    _host_run("particles", frames, tmp_path, monkeypatch, ui={"mosh_idx": 0}, spy=spy)
    assert calls == [] and seen == []


def _palm(x, y, pinch=0.0, span=0.1):
    from dtouch.hands import Hand, Hands
    h = Hand("R")
    h.on = h.tracked = True
    h.x, h.y, h.span, h.pinch, h.facing, h.fist = x, y, span, pinch, 1.0, 0.0
    return Hands(right=h, enabled=True)


def test_hand_rules_move_the_palm_into_the_cropped_picture():
    """A palm at camera uv (0.25, 0.3) of a 4:3 camera lands at
    (0.25, 0.233) of a 16:9 output; a closed pinch holds the tear unless the
    pinch is a knob."""
    freeze, wipe = MO.hand_rules(_palm(0.25, 0.3), 640, 480, 1280, 720, knobs=False)
    assert not freeze
    assert wipe[0] == pytest.approx(0.25) and wipe[1] == pytest.approx((0.3 * 480 - 60) / 360)
    assert MO.hand_rules(_palm(0.5, 0.5, pinch=0.95), 640, 480, 1280, 720, knobs=False)[0]
    assert not MO.hand_rules(_palm(0.5, 0.5, pinch=0.95), 640, 480, 1280, 720, knobs=True)[0]
    assert MO.hand_rules(None, 640, 480, 1280, 720, knobs=False) == (False, None)


# ---------- 4. the panel ----------

def _signal_rows():
    from dtouch.overlay_ui import build_signal_section
    return {getattr(w, "attr", None): w for w in build_signal_section().widgets}


def test_the_rack_has_mosh_melt_and_hold():
    from types import SimpleNamespace
    from dtouch.panelspec import Cycle, Slider, visible
    rows = _signal_rows()
    assert isinstance(rows["mosh_idx"], Cycle)
    assert list(rows["mosh_idx"].options) == list(MO.LADDER)
    assert isinstance(rows["mosh_melt"], Slider) and isinstance(rows["mosh_hold"], Slider)
    assert (rows["mosh_melt"].lo, rows["mosh_melt"].hi) == MO.MELT
    assert (rows["mosh_hold"].lo, rows["mosh_hold"].hi) == MO.HOLD
    # MOSH shows with Glitch off; Melt and Hold only while MOSH is on
    assert visible(SimpleNamespace(glitch=False, mosh_idx=0), rows["mosh_idx"])
    for attr in ("mosh_melt", "mosh_hold"):
        assert not visible(SimpleNamespace(glitch=True, mosh_idx=0), rows[attr])
        assert visible(SimpleNamespace(glitch=False, mosh_idx=1), rows[attr])
    # template-hopping keeps MOSH, as it keeps Glitch
    for attr in ("mosh_idx", "mosh_melt", "mosh_hold"):
        assert rows[attr].apply == "keep", attr


def test_mosh_is_off_by_default_and_panic_turns_it_off(tmp_path, monkeypatch):
    frames = [DancerScene(cam=DANCER_CAM).frame(0.0)] * 3
    seen = {}

    def spy(host):
        seen["host"] = host
    _host_run("particles", frames, tmp_path, monkeypatch, spy=spy)
    host = seen["host"]
    assert host.ui.mosh_idx == 0
    assert host.ui.mosh_melt == MO.DEFAULT_MELT and host.ui.mosh_hold == MO.DEFAULT_HOLD
    host._wire_keys()
    host.ui.mosh_idx = 1
    host.reg.dispatch(ord("0"))
    assert host.ui.mosh_idx == 0


def test_circuit_bender_has_no_mosh_of_its_own():
    from dtouch.modes import bender as M
    from dtouch.modes.bender import BenderMode
    from dtouch import bender as B
    from dtouch.panelspec import walk_spec
    assert "bender.mosh" not in M.COMMAND_KEYS and "w" not in BenderMode.release_keys
    assert set(BenderMode.BUILTIN) == {B.EFFECT_TITLES[e] for e in B.EFFECTS}
    attrs = {getattr(w, "attr", None) for _s, w in walk_spec(BenderMode().panel_spec())}
    assert not any(a and a.startswith("bd_mosh") for a in attrs)
    assert not hasattr(B, "MOSH_LOOKS")


# ---------- 5. the GPU ----------

@pytest.fixture
def gl_ctx():
    moderngl = pytest.importorskip("moderngl")
    try:
        ctx = oscompat.create_gl_context(moderngl)
    except Exception as e:                       # noqa: BLE001
        pytest.skip(f"no GL context available (CI): {e}")
    yield ctx
    ctx.release()


def test_mosh_frag_stays_inside_glsl_es_300():
    from dtouch.rack_gl import load_shared_shader
    from test_physarum_gl import _lint_es300
    path = os.path.join(MOSH_UNIT_DIR, "mosh.frag")
    with open(path, "r", encoding="utf-8") as fh:
        body = fh.read()
    # browser-shared: marked, no version or precision line of its own
    assert body.startswith("// browser-shared: dtouch/shaders/mosh")
    code = [ln for ln in body.splitlines() if not ln.lstrip().startswith("//")]
    assert not [ln for ln in code if ln.lstrip().startswith(("#version", "precision "))]
    _lint_es300("mosh.frag", body)
    assert "sampler3D" not in body
    assert load_shared_shader("mosh", "mosh.frag").startswith("#version 330 core\n#line 1\n")
    assert not os.path.exists(os.path.join(MOSH_UNIT_DIR, "..", "rack", "mosh.frag"))


def test_mosh_json_matches_the_module():
    from dtouch.mosh_looks import MOSH_JSON_PATH, dumps, payload
    with open(MOSH_JSON_PATH, "r", encoding="utf-8") as fh:
        on_disk = fh.read()
    assert on_disk == dumps(), "dtouch/shaders/mosh/mosh.json is stale: python -m dtouch.mosh_looks"
    assert dumps() == dumps()
    j = payload()["mosh"]
    assert j["ladder"] == list(MO.LADDER) and j["styles"] == MO.STYLES
    assert j["tickHz"] == MO.TICK_HZ and j["jump"] == list(MO.JUMP)


def test_mosh_json_stretch_run_reaches_every_limit():
    # the fixture run is only worth pinning if it passes through a gain the
    # spread limits, one the noise limits, and none
    from dtouch.mosh_looks import payload
    run = payload()["fixtures"]["stretch"]["run"]
    gains = [r["gain"] for r in run]
    assert gains[0] == 1.0 and max(gains) == MO.STRETCH[1]
    assert any(1.05 <= g < MO.STRETCH[1] for g in gains)


def _gpu_mosh(ctx, prev, timer, live, flow, dt, ticks, melt, hold, block,
              freeze=False, wipe=None, bleed=0, reach=1, salt=0, dash=1,
              ragged=0, cell=1, smooth=False, block_bleed=False):
    from dtouch.rack_gl import load_rack_shader, load_shared_shader
    h, w = live.shape[:2]
    fh, fw = flow.shape[:2]
    prog = ctx.program(vertex_shader=load_rack_shader("fullscreen.vert"),
                       fragment_shader=load_shared_shader("mosh", "mosh.frag"))
    a = np.repeat(np.repeat(timer, block, 0), block, 1)[:h, :w]
    t_prev = ctx.texture((w, h), 4, np.ascontiguousarray(np.dstack([prev, a])).tobytes())
    t_live = ctx.texture((w, h), 4, np.ascontiguousarray(
        np.dstack([live, np.full((h, w), 255, np.uint8)])).tobytes())
    t_flow = ctx.texture((fw, fh), 2, np.ascontiguousarray(flow, np.float32).tobytes(),
                         dtype="f4")
    out = ctx.texture((w, h), 4)
    fbo = ctx.framebuffer(color_attachments=[out])
    t_live.use(0)
    t_prev.use(1)
    t_flow.use(2)
    wp = wipe if wipe is not None else (0.0, 0.0, 0.0)
    for name, v in (("u_bent", 0), ("u_prev", 1), ("u_flow", 2),
                    ("u_size", (w, h)), ("u_flowSize", (fw, fh)),
                    ("u_block", block), ("u_reach", int(reach)),
                    ("u_dt", float(dt)), ("u_melt", float(melt)),
                    ("u_ticks", int(ticks)), ("u_hold", float(hold)),
                    ("u_spread", float(MO.SPREAD_S)), ("u_tickHz", float(MO.TICK_HZ)),
                    ("u_freeze", int(bool(freeze))), ("u_wipe", tuple(map(float, wp))),
                    ("u_bleed", int(bleed)), ("u_salt", int(salt) & 0xFFFF),
                    ("u_dash", int(dash)), ("u_ragged", int(ragged)),
                    ("u_cell", int(cell)), ("u_smooth", int(bool(smooth))),
                    ("u_blockBleed", int(bool(block_bleed)))):
        assert name in prog, name
        prog[name].value = v
    tri = ctx.buffer(np.array([-1, -1, 3, -1, -1, 3], np.float32).tobytes())
    vao = ctx.vertex_array(prog, [(tri, "2f", "in_vert")])
    fbo.use()
    ctx.viewport = (0, 0, w, h)
    vao.render(vertices=3)
    px = np.frombuffer(fbo.read(components=4), np.uint8).reshape(h, w, 4)
    bw, bh, _, _ = mosh_blocks(w, h, block)
    per = px[..., 3][::block, ::block][:bh, :bw]
    assert np.array_equal(np.repeat(np.repeat(per, block, 0), block, 1)[:h, :w], px[..., 3])
    for o in (vao, tri, fbo, out, t_flow, t_live, t_prev, prog):
        o.release()
    return px[..., :3].copy(), per.copy()


@pytest.mark.parametrize("block,melt,hold,ticks,freeze,wipe,bleed,reach,salt,dash,"
                         "ragged,cell,smooth,block_bleed", [
    (16, 1.2, 1.5, 1, False, None, 0, 1, 0, 1, 0, 1, False, False),
    (8, 2.7, 0.3, 2, False, (0.4, 0.6, 0.25), bleed_weight(0.15, 1 / 30), 2, 7, 1, 0, 1,
     False, False),
    (32, 0.2, 6.0, 0, True, None, 200, 1, 65535, 5, 0, 1, False, False),
    (13, 3.0, 1.0, 1, False, None, 26, 2, 70001, 3, 0, 1, False, False),
    (16, 1.5, 1.5, 1, False, None, 256, 1, 9, 1, 0, 1, False, False),
    (12, 1.8, 1.5, 1, False, None, 60, 1, 31, 7, 0, 1, False, False),
    (16, 2.2, 1.5, 1, False, (0.3, 0.4, 0.2), 60, 1, 5, 4, 16, 4, False, False),
    (9, 2.9, 0.4, 2, False, None, 120, 2, 77, 3, 5, 2, False, False),
    # the soft tear: frayed, smooth, whole blocks bleeding; and smooth on
    # its own
    (16, 2.2, 1.5, 1, False, (0.3, 0.4, 0.2), 0, 1, 5, 4, 16, 4, True, False),
    (9, 2.9, 0.4, 2, False, None, 0, 2, 77, 3, 9, 2, True, False),
    (13, 1.4, 1.0, 1, False, None, 40, 1, 3, 2, 0, 1, True, False),
    (32, 3.0, 6.0, 0, True, None, 0, 1, 11, 5, 32, 8, True, False),
    (16, 2.2, 1.5, 1, False, (0.3, 0.4, 0.2), 10, 1, 5, 4, 16, 4, True, True),
    (9, 2.9, 0.4, 2, False, None, 120, 2, 77, 3, 9, 2, True, True),
    (13, 1.4, 1.0, 1, False, None, 90, 1, 3, 2, 0, 1, False, True),
])
def test_mosh_frag_draws_exactly_what_mosh_computes(gl_ctx, block, melt, hold, ticks,
                                                    freeze, wipe, bleed, reach, salt,
                                                    dash, ragged, cell, smooth,
                                                    block_bleed):
    dt = 1 / 30
    rng = np.random.default_rng(block)
    w, h = 150, 86
    prev = rng.integers(0, 256, (h, w, 3), np.uint8)
    live = rng.integers(0, 256, (h, w, 3), np.uint8)
    bw, bh, _, _ = mosh_blocks(w, h, block)
    timer = rng.integers(0, 256, (bh, bw)).astype(np.uint8)
    flow = rng.normal(0, 0.4, (31, 53, 2)).astype(np.float32)
    flow[rng.random((31, 53)) < 0.35] = 0.0
    drag = flow * np.array([w, h], np.float32) * np.float32(np.float32(dt) * np.float32(melt))
    frac = drag - np.floor(drag)
    flow[np.any(np.abs(frac - 0.5) < 0.02, axis=-1)] *= np.float32(0.9)
    cpu, cpu_t = mosh(prev, timer, live, flow, dt, ticks, melt, hold, block,
                      freeze, wipe, bleed, reach, salt & 0xFFFF, dash, ragged, cell,
                      smooth, block_bleed)
    gpu, gpu_t = _gpu_mosh(gl_ctx, prev, timer, live, flow, dt, ticks, melt, hold,
                           block, freeze, wipe, bleed, reach, salt, dash, ragged, cell,
                           smooth, block_bleed)
    assert np.array_equal(gpu_t, cpu_t)
    assert np.array_equal(gpu, cpu)
    assert not np.array_equal(cpu, prev)
    if bleed < 256:                    # the whole weight is the live picture
        assert not np.array_equal(cpu, live)


def test_the_gpu_rack_with_mosh_draws_what_the_cpu_rack_does(gl_ctx):
    """The same plans through both backends: MOSH then the whole rack. The
    GPU starts clean the same way the numpy backend does, keeps its torn
    picture across frames, and starts clean again after a frame it missed."""
    from dtouch.circuit_bent import CircuitBent
    from dtouch.rack_gl import SignalRackGL
    w, h = 320, 180
    scene = DancerScene(cam=DANCER_CAM)
    cams = [scene.frame(i * DT) for i in range(30)]
    lives = [cv2.cvtColor(cv2.resize(c, (w, h), interpolation=cv2.INTER_AREA),
                          cv2.COLOR_BGR2RGB) for c in cams]
    # dither off: on this picture the rack's own ordered dither flips a few
    # pixels between backends (last-place rounding in its downsample, with
    # or without MOSH; tests/test_rack_gl.py bounds it), and this test is
    # about MOSH, which is exact
    kw = dict(chroma_shift=6, scan_drift=4, glitch_prob=0.3, scanlines=True,
              dither_mode=None)
    cbc, cbg = CircuitBent(seed=5, **kw), CircuitBent(seed=5, **kw)
    planner, cpu = RackMosh(), RackMosh()
    rack = SignalRackGL(gl_ctx, w, h)
    try:
        torn = 0
        for i, (cam, live) in enumerate(zip(cams, lives)):
            plan = planner.plan(cam, DT, "tear" if i < 20 else "shatter", 2.0, 1.5, w, h)
            if i == 25:
                continue                              # a frame neither applied
            want = cbc.process(cpu.apply(live, plan))
            src = gl_ctx.texture((w, h), 4, dtype="f1")
            src.write(np.ascontiguousarray(np.dstack([live, np.full((h, w), 255, np.uint8)])))
            rack.run(cbg, cbg.plan(h, w), src, mosh=plan)
            got = rack.read()
            src.release()
            assert_gpu_matches_cpu(want, got, is_software_gl(gl_ctx), err_msg=f"frame {i}")
            torn += int(not np.array_equal(cpu.prev, live))
            if i == 26:                # both started clean, as a new backend does
                assert np.array_equal(cpu.prev, RackMosh().apply(live, plan))
        assert torn > 5                               # MOSH really tore
    finally:
        rack.release()


def test_the_tear_carries_over_when_the_rack_changes_backend(gl_ctx):
    """Physarum runs MOSH on the GPU with Glitch on and in numpy with it
    off. Handed over both ways (carry), the torn picture goes on exactly
    as if one backend had drawn every frame, so pressing G keeps the
    tear."""
    from dtouch.circuit_bent import CircuitBent
    from dtouch.rack_gl import SignalRackGL
    w, h = 320, 180
    scene = DancerScene(cam=DANCER_CAM)
    cams = [scene.frame(i * DT) for i in range(36)]
    lives = [cv2.cvtColor(cv2.resize(c, (w, h), interpolation=cv2.INTER_AREA),
                          cv2.COLOR_BGR2RGB) for c in cams]
    cb = CircuitBent(seed=5)
    planner, ref, cpu = RackMosh(), RackMosh(), RackMosh()
    rack = SignalRackGL(gl_ctx, w, h)
    try:
        for i, (cam, live) in enumerate(zip(cams, lives)):
            plan = planner.plan(cam, DT, "tear", 2.0, 1.5, w, h, soft=i >= 18)
            want = ref.apply(live, plan)
            if (i // 6) % 2:                          # Glitch on: the GPU
                src = gl_ctx.texture((w, h), 4, dtype="f1")
                src.write(np.ascontiguousarray(
                    np.dstack([live, np.full((h, w), 255, np.uint8)])))
                rack.run(cb, cb.plan(h, w), src, mosh=plan, carry=cpu)
                got = np.frombuffer(rack.tex_mosh[rack._mosh_cur].read(),
                                    np.uint8).reshape(h, w, 4)[..., :3]
                src.release()
            else:                                     # Glitch off: numpy
                got = cpu.apply(live, plan)
            np.testing.assert_array_equal(want, got, err_msg=f"frame {i}")
        assert not np.array_equal(want, lives[-1])    # still torn at the end
    finally:
        rack.release()


def test_physarum_tears_on_its_gpu_rack_as_the_cpu_rack_does(gl_ctx):
    """Physarum with Glitch on runs the whole rack on its own GL context
    (signal_done); MOSH rides it with the shell's plan. The same sim through
    the CPU rack (MOSH in numpy, then CircuitBent) draws the same picture,
    within the mode-level tolerance tests/test_rack_gl.py uses."""
    del gl_ctx
    from dtouch.circuit_bent import CircuitBent
    from dtouch.overlay_ui import sync_signal
    from test_rack_gl import OUT_RES, _blob_frames, _blurred_mae, _boot_gl_mode, _signal_ui
    frames = _blob_frames(24)
    rw, rh = OUT_RES

    def run(gpu):
        m, host = _boot_gl_mode()
        _signal_ui(host.ui, glitch=gpu)
        host.cb = CircuitBent(seed=42)
        planner, cpu = RackMosh(), RackMosh()
        cb = CircuitBent(seed=42)
        outs = []
        try:
            for f in frames:
                host.mosh_plan = planner.plan(f, 1 / 30, "tear", 3.0, 1.5, rw, rh)
                out = m.step(f, None, 1 / 30)
                assert m.signal_done == gpu
                if not gpu:
                    torn = cpu.apply(out, host.mosh_plan)
                    tore.append(_changed(torn, out))
                    sync_signal(cb, host.ui, m, rh)
                    out = cb.process(torn)
                outs.append(out)
        finally:
            m.stop()
        return outs

    tore = []
    gpu, cpu = run(True), run(False)
    assert max(tore) > 0.01, max(tore)            # MOSH really tore the mold
    for a, b in zip(cpu, gpu):
        d = np.abs(a.astype(np.int16) - b.astype(np.int16))
        assert float((d > 1).mean()) < 0.01
        assert _blurred_mae(a, b) < 1.0
