"""The three shared inputs in one consumer shader: flow, frame history, hands.

Each unit's own suite proves it alone (tests/test_flow_gl.py,
tests/test_history.py, tests/test_hands_shared.py). This file holds what
only shows when a mode uses all three at once:

  1. the three includes declare no name twice, so they can be prepended
     together in any order;
  2. one fragment program built from all three compiles, and with flow on
     texture units 1-3 and the history atlas on unit 4 it reads each
     input's true values in a single draw.
"""
import re

import numpy as np
import pytest

from dtouch import hands
from dtouch import oscompat
from dtouch.flow import FLOW_H, FLOW_W
from dtouch.history_gl import history_glsl, with_history

moderngl = pytest.importorskip("moderngl")
from dtouch.flow_gl import FlowGL, flow_include, flow_source    # noqa: E402
from dtouch.history_gl import HistoryGL                          # noqa: E402

from test_flow_gl import HALF_STEP, _lit_unit                    # noqa: E402

_DECL = re.compile(r"^\s*(?:uniform\s+\w+\s+(\w+)|\w+\s+(\w+)\s*\()", re.M)


def _names(src):
    code = "\n".join(l.split("//", 1)[0] for l in src.splitlines())
    return {a or b for a, b in _DECL.findall(code)}


def test_the_three_includes_declare_no_name_twice():
    flow, hist, hand = (_names(flow_include()), _names(history_glsl()),
                        _names(hands.glsl()))
    assert {"u_flow", "flowAt"} <= flow
    assert {"u_hist", "hist"} <= hist
    assert {"uHand", "handPos"} <= hand
    assert not (flow & hist), flow & hist
    assert not (flow & hand), flow & hand
    assert not (hist & hand), hist & hand


_BODY = """
in vec2 v_uv;
layout(location = 0) out vec4 o;
void main() {
  o = vec4(flowEnergy(v_uv), hist(v_uv, 0.0).r, handPos(1).x, handPinch(1));
}
"""

GREY = 153          # the remembered picture, one RGBA8 level everywhere


def test_one_shader_reads_flow_history_and_hands_in_one_draw():
    try:
        ctx = oscompat.create_gl_context(moderngl)
    except Exception as e:                    # noqa: BLE001
        pytest.skip(f"no GL context available (CI): {e}")
    flow = hist = None
    made = []
    try:
        flow = FlowGL(ctx)
        hist = HistoryGL(ctx)
        cam = ctx.texture((64, 36), 4, np.full((36, 64, 4), GREY, np.uint8).tobytes())
        cam.filter = (moderngl.LINEAR, moderngl.LINEAR)
        made.append(cam)
        assert hist.push(cam, 1.0 / 30.0)     # the first push fills every slice
        fields = _lit_unit(flow)              # flow, energy and charge all lit

        h = hands.Hands(enabled=True)
        h.R.on = h.R.tracked = True
        h.R.x, h.R.y, h.R.span, h.R.pinch = 0.3, 0.6, 0.2, 0.75

        with ctx:
            prog = ctx.program(
                vertex_shader=flow_source("flow.vert"),
                fragment_shader=with_history(
                    flow_include() + "#line 1\n" + hands.glsl() + "#line 1\n" + _BODY))
            vao = ctx.vertex_array(prog, [])
            out_tex = ctx.texture((FLOW_W, FLOW_H), 4, dtype="f4")
            fbo = ctx.framebuffer(color_attachments=[out_tex])
            made += [fbo, out_tex, vao, prog]
            fbo.use()                          # the mode's target, after push()
            assert flow.bind(prog, 1) == 4     # unit 0 stays the mode's own
            hist.bind(prog, 4)
            hands.set_uniforms(prog, h)
            vao.render(moderngl.TRIANGLES, vertices=3)
            out = np.frombuffer(fbo.read(components=4, dtype="f4"),
                                np.float32).reshape(FLOW_H, FLOW_W, 4)
    finally:
        for obj in made:
            obj.release()
        for unit in (flow, hist):
            if unit is not None:
                unit.release()
        ctx.release()

    # the stored energy texel (llvmpipe filters at a texel centre to
    # within 2e-5, a GPU exactly: test_flow_gl)
    assert np.allclose(out[..., 0], fields["energy"], rtol=0.0, atol=HALF_STEP)
    assert np.allclose(out[..., 1], GREY / 255.0, atol=1.0 / 255.0)
    assert np.allclose(out[..., 2], 0.3) and np.allclose(out[..., 3], 0.75)
