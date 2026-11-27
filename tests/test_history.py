"""dtouch.history: the frame history's table and ring arithmetic.

The last couple of seconds of a texture kept as slices in one atlas of
tiles. Holds:
  1. the table: tile grid, tile size and stride per tier, the memory each
     costs, and history.json equal to it;
  2. the ring: which frames are written, where the head is, how old a slice
     is in seconds.
"""
import json
import os

import numpy as np
import pytest

from dtouch import history as H
from dtouch.history import HISTORY, HistoryRing, layout, tile_for_age, tile_rect
from dtouch.history_looks import HISTORY_JSON_PATH, dumps

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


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
    r.tick(0.25)                                         # the shell's dt ceiling
    r.tick(1 / 30.0)
    r.tick(1 / 30.0)
    assert r.slice_s < 2 / 30.0 * 1.5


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


def test_reset_starts_the_ring_again():
    r = HistoryRing("full")
    for _ in range(7):
        r.tick(1 / 60.0)
    r.reset()
    assert (r.head, r.writes, r.phase) == (0, 0, 0.0)
    assert r.tick() is True
