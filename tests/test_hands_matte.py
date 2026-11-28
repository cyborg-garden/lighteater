"""The `hands` matte: the published hands drawn as a capsule skeleton, so
anything that follows a matte (Particles, Dither's gate, Physarum's food)
follows the hands with no shader of its own."""
from types import SimpleNamespace

import numpy as np
import pytest

from dtouch import hands as H
from dtouch import matte as matte_mod
from dtouch.matte import HandsMatte, MatteUnavailable, make_matte, select_matte
from dtouch.modes.dithergirl import MATTES_DG
from dtouch.modes.particles import MATTE_H, MATTE_W, MATTES
from hand_fixture import ASPECT, hand_points

FRAME = np.zeros((MATTE_H, MATTE_W, 3), np.uint8)       # 416 x 234


@pytest.fixture
def published():
    """Publish hands for the test, and put no-hands back afterwards."""
    def put(hands):
        H.publish(hands)
        return hands
    yield put
    H.publish(H.NO_HANDS)


def _hands(*dets, t=1.0):
    sm = H.Smoother(aspect=ASPECT)
    for i in range(12):
        sm.observe(list(dets), i / 15.0)
    return sm.sample(11 / 15.0 + (t - 1.0))


def _px(uv):
    return int(uv[1] * MATTE_H), int(uv[0] * MATTE_W)


def test_the_matte_is_lit_on_the_hand_and_dark_elsewhere(published):
    hands = published(_hands(hand_points(0.3, 0.5, size=0.4)))
    m = HandsMatte().compute(FRAME)
    assert m.shape == (MATTE_H, MATTE_W) and m.dtype == np.float32
    assert 0.0 <= float(m.min()) and float(m.max()) <= 1.0
    hand = hands.L
    for i in (0, 4, 8, 12, 16, 20, 5, 9, 13, 17):       # wrist, tips, knuckles
        assert m[_px(hand.points[i])] > 0.5, i
    assert m[_px((hand.x, hand.y))] > 0.9                 # the palm is filled
    # between two fingertips is air, and so is the other half of the frame
    gap = 0.5 * (hand.points[8] + hand.points[12])
    assert m[_px(gap)] < m[_px(hand.points[8])]
    assert float(m[:, MATTE_W // 2:].max()) == 0.0


def test_both_hands_are_drawn(published):
    published(_hands(hand_points(0.25, 0.5), hand_points(0.75, 0.5)))
    m = HandsMatte().compute(FRAME)
    assert m[:, :MATTE_W // 2].max() > 0.9 and m[:, MATTE_W // 2:].max() > 0.9


def test_no_hands_is_an_empty_matte(published):
    published(H.Hands(enabled=True))
    m = HandsMatte().compute(FRAME)
    assert m.shape == (MATTE_H, MATTE_W) and float(m.max()) == 0.0


def test_a_lost_hand_fades_out_of_the_matte(published):
    sm = H.Smoother(aspect=ASPECT)
    for i in range(12):
        sm.observe([hand_points(0.3, 0.5, size=0.4)], i / 15.0)
    t_lost = 12 / 15.0
    sm.observe([], t_lost)
    peaks = []
    for age in (0.0, 0.25, 0.45, 0.6):
        published(sm.sample(t_lost + age))
        peaks.append(float(HandsMatte().compute(FRAME).max()))
    assert peaks[0] > 0.95
    assert peaks[1] == pytest.approx(0.5, abs=0.06)
    assert 0.0 < peaks[2] < 0.2
    assert peaks[3] == 0.0


def test_the_matte_takes_the_size_of_the_frame_it_is_given(published):
    published(_hands(hand_points(0.3, 0.5, size=0.4)))
    m = HandsMatte().compute(np.zeros((90, 160, 3), np.uint8))
    assert m.shape == (90, 160) and m.max() > 0.9


def test_hands_is_a_matte_kind_and_the_last_option_of_every_cycle():
    assert matte_mod.KINDS["hands"] is HandsMatte
    assert MATTES[-1] == "hands" and MATTES_DG[-1] == "hands"
    assert MATTES[:6] == ["auto", "motion", "saliency", "person", "edges",
                          "luma"]            # indices saved tests rely on


def test_with_hands_off_the_matte_is_refused_with_the_fix(published):
    published(H.NO_HANDS)
    with pytest.raises(MatteUnavailable) as e:
        make_matte("hands")
    assert "Hands" in str(e.value)
    published(H.Hands(enabled=True))
    assert isinstance(make_matte("hands"), HandsMatte)


def test_selecting_it_with_hands_off_reverts_and_toasts(published):
    published(H.NO_HANDS)
    said = []
    ui = SimpleNamespace(idx=MATTES.index("hands"))
    toasts = SimpleNamespace(flash=lambda text, color=None: said.append(text))
    mat, kind = select_matte(ui, "idx", MATTES, "luma", toasts)
    assert mat is None and kind == "luma"
    assert ui.idx == MATTES.index("luma")
    assert said and "Hands" in said[0]
