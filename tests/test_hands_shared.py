"""The browser-shared hands unit: dtouch/shaders/hands/.

hands.glsl is an include (prepended to a consumer's fragment shader), so it
is linted like every shared file and then compiled and RUN inside a small
probe shader: the numbers Python packs must be the numbers GLSL reads.
"""
import json
import os
import re

import numpy as np
import pytest

from dtouch import hands as H
from dtouch import oscompat
from dtouch.hands_looks import HANDS_JSON_PATH, dumps, payload
from hand_fixture import ASPECT, hand_points

from test_physarum_gl import _lint_es300

UNIT_DIR = os.path.join(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__))), "dtouch", "shaders", "hands")
MARK = "browser-shared: dtouch/shaders/hands"

VERT = """#version 330 core
in vec2 in_vert;
void main() { gl_Position = vec4(in_vert, 0.0, 1.0); }
"""

# One row, 12 texels: uHand[0], uHand[1], then the ten tips.
READ_FRAG = """
layout(location = 0) out vec4 o;
void main() {
  int i = int(gl_FragCoord.x);
  if (i < 2) { o = vec4(handPos(i), handSpan(i), handPinch(i)); }
  else { o = vec4(handTip((i - 2) / 5, (i - 2) - 5 * ((i - 2) / 5)),
                  handOn((i - 2) / 5), 1.0); }
}
"""

# A picture of both hands' discs, plus the pinch point distance in .g.
DISC_FRAG = """
uniform float u_aspect;
uniform vec2 u_size;
layout(location = 0) out vec4 o;
void main() {
  vec2 uv = gl_FragCoord.xy / u_size;
  o = vec4(handsDisc(uv, 1.0, u_aspect),
           handDist(uv, handPinchPos(0), u_aspect), 0.0, 1.0);
}
"""


def _read(name):
    with open(os.path.join(UNIT_DIR, name), "r", encoding="utf-8") as fh:
        return fh.read()


def _ctx():
    try:
        import moderngl
        return oscompat.create_gl_context(moderngl)
    except Exception as e:                    # noqa: BLE001
        pytest.skip(f"no GL context available (CI): {e}")


def _render(ctx, frag_body, hands, size, uniforms=()):
    prog = ctx.program(vertex_shader=VERT,
                       fragment_shader=H.fragment_source(frag_body))
    vbo = ctx.buffer(np.array([-1, -1, 3, -1, -1, 3], "f4").tobytes())
    vao = ctx.vertex_array(prog, [(vbo, "2f", "in_vert")])
    tex = ctx.texture(size, 4, dtype="f4")
    fbo = ctx.framebuffer([tex])
    try:
        for name, value in uniforms:
            prog[name].value = value
        H.set_uniforms(prog, hands)
        fbo.use()
        ctx.viewport = (0, 0) + tuple(size)
        vao.render(vertices=3)
        return np.frombuffer(fbo.read(components=4, dtype="f4"),
                             "f4").reshape(size[1], size[0], 4)
    finally:
        for o in (fbo, tex, vao, vbo, prog):
            o.release()


def _two_hands():
    sm = H.Smoother(aspect=ASPECT)
    for i in range(12):
        sm.observe([hand_points(0.25, 0.4, pinch=1.0),
                    hand_points(0.7, 0.6, size=0.3)], i / 15.0)
    return sm.sample(11 / 15.0)


# ----- the file ------------------------------------------------------------------

def test_the_unit_holds_only_what_the_readme_lists():
    names = sorted(n for n in os.listdir(UNIT_DIR) if not n.startswith("."))
    assert names == ["README.md", "hands.glsl", "hands.json"]
    readme = _read("README.md")
    for n in names[1:]:
        assert "`%s`" % n in readme


def test_the_include_is_marked_and_carries_no_host_lines():
    src = _read("hands.glsl")
    assert MARK in src
    assert "#version" not in src and "precision " not in src
    assert "—" not in src and "—" not in _read("README.md")


def test_the_include_stays_inside_glsl_es_300():
    _lint_es300("hands.glsl", _read("hands.glsl"))


def test_the_uniforms_are_the_shape_python_packs():
    src = _read("hands.glsl")
    assert re.search(r"^uniform vec4 uHand\[2\];", src, re.M)
    assert re.search(r"^uniform vec2 uTip\[10\];", src, re.M)
    assert len(re.findall(r"^uniform ", src, re.M)) == 2
    u_hand, u_tip = H.NO_HANDS.uniforms()
    assert u_hand.shape == (2, 4) and u_tip.shape == (10, 2)


def test_fragment_source_keeps_file_true_line_numbers():
    src = H.fragment_source("void main() {}\n")
    assert src.startswith("#version 330 core\n#line 1\n")
    assert src.endswith("#line 1\nvoid main() {}\n")
    assert H.glsl() == _read("hands.glsl")


# ----- the numbers reach the shader --------------------------------------------------

def test_a_landmark_stream_reaches_the_uniforms():
    """Brief acceptance 1, the GPU half: what the smoother publishes is what
    a shader reads from uHand and uTip, with nothing in between."""
    ctx = _ctx()
    try:
        hands = _two_hands()
        px = _render(ctx, READ_FRAG, hands, (12, 1))[0]
        L, R = hands.L, hands.R
        assert px[0] == pytest.approx([L.x, L.y, L.span, L.pinch], abs=1e-6)
        assert px[1] == pytest.approx([R.x, R.y, R.span, R.pinch], abs=1e-6)
        assert L.pinch == 1.0 and R.pinch == 0.0 and R.span > L.span > 0.0
        for h, base in ((L, 2), (R, 7)):
            for f in range(5):
                assert px[base + f][:2] == pytest.approx(h.tips[f], abs=1e-6)
                assert px[base + f][2] == 1.0             # handOn
    finally:
        ctx.release()


def test_the_very_next_frame_carries_a_new_observation():
    """One observation, one sample, one draw: no frame of delay inside the
    packing."""
    ctx = _ctx()
    try:
        sm = H.Smoother(aspect=ASPECT)
        before = _render(ctx, READ_FRAG, sm.sample(0.0), (12, 1))[0]
        assert before[0][2] == 0.0 and tuple(before[0][:2]) == (-1.0, -1.0)
        sm.observe([hand_points(0.3, 0.6)], 0.0)
        after = _render(ctx, READ_FRAG, sm.sample(1 / 60.0), (12, 1))[0]
        assert after[0][:2] == pytest.approx([0.3, 0.6], abs=0.01)
        assert after[0][2] > 0.0
    finally:
        ctx.release()


def test_no_hands_reads_as_off_in_the_shader():
    ctx = _ctx()
    try:
        px = _render(ctx, READ_FRAG, H.NO_HANDS, (12, 1))[0]
        assert (px[:2, 2] == 0.0).all()           # span
        assert (px[2:, 2] == 0.0).all()           # handOn
        disc = _render(ctx, DISC_FRAG, H.NO_HANDS, (64, 36),
                       [("u_aspect", ASPECT), ("u_size", (64.0, 36.0))])
        assert float(disc[..., 0].max()) == 0.0
    finally:
        ctx.release()


def test_the_disc_helper_is_round_and_sits_on_the_hand():
    """handsDisc is 1 at each palm centre and reaches 0 one span out, the
    same number of pixels across as down (the aspect is applied)."""
    ctx = _ctx()
    try:
        hands = _two_hands()
        w, h = 320, 180
        img = _render(ctx, DISC_FRAG, hands, (w, h),
                      [("u_aspect", ASPECT), ("u_size", (float(w), float(h)))])
        disc = img[..., 0]
        for hand in hands:
            cx, cy = hand.x * w, hand.y * h
            ys, xs = np.nonzero(disc > 0.0)
            near = (np.abs(xs + 0.5 - cx) < hand.span * h * 1.2) & \
                   (np.abs(ys + 0.5 - cy) < hand.span * h * 1.2)
            xs, ys = xs[near], ys[near]
            assert abs((xs.min() + xs.max() + 1) / 2 - cx) < 1.5
            assert abs((ys.min() + ys.max() + 1) / 2 - cy) < 1.5
            width, height = xs.max() - xs.min() + 1, ys.max() - ys.min() + 1
            assert abs(width - height) <= 2, (width, height)
            assert width == pytest.approx(2 * hand.span * h, abs=3)
            assert disc[int(cy), int(cx)] > 0.9
        # the pinch point of the pinched left hand sits between its thumb
        # and index tips
        tip = 0.5 * (hands.L.tips[0] + hands.L.tips[1])
        gy, gx = np.unravel_index(np.argmin(img[..., 1]), img[..., 1].shape)
        assert abs(gx + 0.5 - tip[0] * w) < 1.5
        assert abs(gy + 0.5 - tip[1] * h) < 1.5
    finally:
        ctx.release()


def test_set_uniforms_skips_a_uniform_the_shader_dropped():
    """A consumer that reads only uHand has no uTip after compilation."""
    ctx = _ctx()
    try:
        body = ("layout(location = 0) out vec4 o;\n"
                "void main() { o = uHand[1]; }\n")
        px = _render(ctx, body, _two_hands(), (1, 1))[0, 0]
        assert px[2] > 0.0
    finally:
        ctx.release()


PARTIAL_BODIES = {
    # a body that indexes an array below its last element: the compiler may
    # keep a shorter array than the include declares
    "uHand[0]": "void main() { o = uHand[0]; }\n",
    "uTip[1]": "void main() { o = vec4(uTip[1], 0.0, 1.0); }\n",
    "uTip[0] and uHand[0]": "void main() { o = vec4(uTip[0], uHand[0].zw); }\n",
    "uTip[7]": "void main() { o = vec4(uTip[7], 0.0, 1.0); }\n",
}


@pytest.mark.parametrize("which", sorted(PARTIAL_BODIES))
def test_set_uniforms_writes_a_shader_that_reads_part_of_an_array(which):
    """Reading uHand[0] or uTip[1] directly, not through the helpers, is
    allowed. The write fits whatever length the program kept, and the
    element the shader reads arrives."""
    ctx = _ctx()
    try:
        hands = _two_hands()
        body = "layout(location = 0) out vec4 o;\n" + PARTIAL_BODIES[which]
        px = _render(ctx, body, hands, (1, 1))[0, 0]
        u_hand, u_tip = hands.uniforms()
        want = {"uHand[0]": u_hand[0],
                "uTip[1]": (u_tip[1][0], u_tip[1][1], 0.0, 1.0),
                "uTip[0] and uHand[0]": (u_tip[0][0], u_tip[0][1],
                                         u_hand[0][2], u_hand[0][3]),
                "uTip[7]": (u_tip[7][0], u_tip[7][1], 0.0, 1.0)}[which]
        assert px == pytest.approx(np.array(want, np.float32), abs=1e-6)
    finally:
        ctx.release()


# ----- the table ---------------------------------------------------------------------

def test_hands_json_is_the_generated_text():
    assert _read("hands.json") == dumps(), (
        "dtouch/shaders/hands/hands.json is stale: python -m dtouch.hands_looks")
    assert os.path.samefile(HANDS_JSON_PATH,
                            os.path.join(UNIT_DIR, "hands.json"))


def test_exporter_rerun_is_a_no_op():
    assert dumps() == dumps()


def test_the_table_carries_the_live_constants():
    t = json.loads(_read("hands.json"))
    assert t == payload()
    assert t["presence"]["lost_s"] == H.LOST_S == 0.5
    assert t["uniforms"] == {"uHand": [2, 4], "uTip": [10, 2]}
    assert t["landmarks"]["tips"] == list(H.TIPS)
    assert t["knobs"]["grab_hold_s"] == 0.3 and t["knobs"]["lag_s"] == 0.15
    assert t["facing"]["palm_shape"] == [list(p) for p in H.PALM_SHAPE]
    assert len(t["facing"]["palm_shape"]) == len(H.PALM)
    assert t["fist"]["open"] == H.FIST_OPEN > t["fist"]["closed"] == H.FIST_CLOSED
    assert t["knobs"]["fist_max"] == 0.5
