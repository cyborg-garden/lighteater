"""Flow and stillness on the GPU: the shared flow unit's GLSL host.

``FlowGL`` runs the passes in ``dtouch/shaders/flow/`` (README there) on a
moderngl context and keeps three textures a consumer shader samples:

    tex_flow    RG16F  208x117  motion in uv per second (x right, y down)
    tex_energy  R16F   208x117  0..1, where motion was
    tex_charge  R16F   208x117  0..1, how long each part has held still

All three filter linearly and clamp at the edge, so a consumer at any size
samples them with its own uv. ``dtouch.flow`` holds the constants, the
numpy twin (``FlowField``) and the method; tests/test_flow_gl.py holds the
two hosts together.

The engine keeps one standalone moderngl context live at a time (the
physarum_gl rule), so there is no global flow renderer: a GL mode builds
its own ``FlowGL(ctx)`` inside its context and releases it in ``stop()``. ``FlowGL()`` with no context makes
(and owns) one, for a host that has none.

    flow = FlowGL(ctx)
    flow.step(frame_bgr, matte, dt)          # once a frame
    unit = flow.bind(program, first_unit)    # u_flow, u_energy, u_charge

A consumer shader gets the samplers and helpers by prepending
``flow_include()`` (flow.glsl) to its fragment source.
"""
from __future__ import annotations

import os

import cv2
import numpy as np

from . import flow as F
from .flow import FLOW_H, FLOW_W, COARSE_H, COARSE_W, flow_luma, flow_mask

FLOW_DIR = os.path.join(os.path.dirname(__file__), "shaders", "flow")
GLSL_VERSION_LINE = "#version 330 core\n"

# every fragment program of the unit (one file each in shaders/flow/)
PASSES = ("luma", "blur", "mean", "grad", "solve", "merge")
INCLUDE = "flow.glsl"


def _read(name):
    with open(os.path.join(FLOW_DIR, name), "r", encoding="utf-8") as fh:
        return fh.read()


def flow_source(*names):
    """The shared flow files concatenated behind the desktop version line,
    each under its own `#line 1` so compile errors keep file-true lines."""
    return GLSL_VERSION_LINE + "".join("#line 1\n" + _read(n) for n in names)


def flow_include():
    """flow.glsl, for a consumer to splice between its version line and its
    own fragment source: the three samplers and flowAt / flowSpeed /
    flowEnergy / flowCharge."""
    return "#line 1\n" + _read(INCLUDE)


class FlowGLUnavailable(RuntimeError):
    """No GL context can be had, or the unit's programs and float render
    targets cannot be built on it. A host catches it and runs without flow,
    or on dtouch.flow.FlowField."""


class FlowGL:
    """The flow unit on a moderngl context (see the module docstring).

    Every public entry binds this unit's context first (`with self.ctx:`),
    the physarum_gl rule: without it a context created later would receive
    these GL calls.
    """

    def __init__(self, ctx=None):
        self._own_ctx = ctx is None
        self.ctx = ctx
        self._built = []
        try:
            if ctx is None:
                import moderngl
                self.ctx = moderngl.create_standalone_context()
            with self.ctx:
                self._build()
        except Exception as e:                          # noqa: BLE001
            self.release()
            raise FlowGLUnavailable(f"GPU flow unavailable: {e}") from e

    # ----- GL setup -----
    def _tex(self, size, comps, dtype="f4", linear=False):
        import moderngl
        t = self.ctx.texture(size, comps, dtype=dtype)
        f = moderngl.LINEAR if linear else moderngl.NEAREST
        t.filter = (f, f)
        t.repeat_x = t.repeat_y = False
        self._built.append(t)
        return t

    def _target(self, size, comps, dtype="f4", linear=False):
        t = self._tex(size, comps, dtype, linear)
        fbo = self.ctx.framebuffer(color_attachments=[t])
        self._built.append(fbo)
        return t, fbo

    def _build(self):
        ctx = self.ctx
        vs = flow_source("flow.vert")
        self.prog, self.vao = {}, {}
        for key in PASSES:
            p = ctx.program(vertex_shader=vs,
                            fragment_shader=flow_source(key + ".frag"))
            self.prog[key] = p
            self.vao[key] = ctx.vertex_array(p, [])
            self._built += [p, self.vao[key]]

        fine, coarse = (FLOW_W, FLOW_H), (COARSE_W, COARSE_H)
        # inputs: the luma plane (float32, uploaded or drawn by luma.frag)
        # and the on/off mask
        self.t_src, self.f_src = self._target(fine, 1)
        self.t_mask = self._tex(fine, 1, "f1")
        # pass 1: two blurred scales (this frame / last frame) and the mean
        self.t_tmp, self.f_tmp = self._target(fine, 1)
        self.luma = [self._target(fine, 1) for _ in range(2)]
        self.t_col, self.f_col = self._target((1, FLOW_H), 1)
        self.mean = [self._target((1, 1), 1) for _ in range(2)]
        self.t_tmpc, self.f_tmpc = self._target(coarse, 1)
        self.lumac = [self._target(coarse, 1) for _ in range(2)]
        # passes 2-3: gradient + evidence, least-squares flow, per scale
        self.t_grad, self.f_grad = self._target(fine, 4)
        self.t_gradc, self.f_gradc = self._target(coarse, 4)
        self.t_est, self.f_est = self._target(fine, 4)
        self.t_estc, self.f_estc = self._target(coarse, 4)
        # pass 4: the three published textures, ping-pong, one framebuffer
        # per side. Half floats (every WebGL2 host filters those); the
        # working planes above are float32, which the wide scale's small
        # differences need
        self.out = []
        for _ in range(2):
            tex = (self._tex(fine, 2, "f2", True), self._tex(fine, 1, "f2", True),
                   self._tex(fine, 1, "f2", True))
            fbo = ctx.framebuffer(color_attachments=list(tex))
            self._built.append(fbo)
            self.out.append((tex, fbo))

        # the constants, once (dtouch.flow is the table)
        P = self.prog
        P["luma"]["u_src"].value = 0
        P["luma"]["u_texel"].value = (1.0 / FLOW_W, 1.0 / FLOW_H)
        P["blur"]["u_src"].value = 0
        P["mean"]["u_src"].value = 0
        for i, name in enumerate(("u_cur", "u_prev", "u_meanCur", "u_meanPrev")):
            P["grad"][name].value = i
        P["solve"]["u_grad"].value = 0
        P["solve"]["u_window"].value = F.WINDOW
        for i, name in enumerate(("u_fine", "u_coarse", "u_prevFlow",
                                  "u_prevEnergy", "u_prevCharge", "u_mask")):
            P["merge"][name].value = i
        P["merge"]["u_select"].value = (F.SELECT_LO, F.SELECT_HI)
        P["merge"]["u_mix"].value = F.MIX
        P["merge"]["u_floor"].value = F.SPEED_FLOOR
        P["merge"]["u_energyFull"].value = F.ENERGY_FULL
        P["merge"]["u_energyDecay"].value = F.ENERGY_DECAY
        P["merge"]["u_refFps"].value = F.ENERGY_REF_FPS
        P["merge"]["u_energyFloor"].value = F.ENERGY_FLOOR
        P["merge"]["u_tau"].value = F.TAU
        P["merge"]["u_collapse"].value = F.COLLAPSE

        self._i = 0                # which of each pair is "this frame"
        self._primed = False       # a last frame exists to difference against
        self._clear()

    def _clear(self):
        for _, fbo in self.out:
            fbo.clear(0.0, 0.0, 0.0, 0.0)
        self._primed = False

    # ----- one pass -----
    def _draw(self, key, fbo, *textures):
        fbo.use()
        for unit, tex in enumerate(textures):
            tex.use(location=unit)
        self.vao[key].render(self.ctx.TRIANGLES, vertices=3)

    def _blur(self, src, box, tmp_fbo, tmp_tex, dst_fbo, sigma, radius):
        p = self.prog["blur"]
        p["u_sigma"].value = sigma
        p["u_radius"].value = radius
        p["u_dir"].value = (1, 0)
        p["u_box"].value = box
        self._draw("blur", tmp_fbo, src)
        p["u_dir"].value = (0, 1)
        p["u_box"].value = 0
        self._draw("blur", dst_fbo, tmp_tex)

    def _prefilter(self, i):
        """Pass 1 into slot i: both blurred scales."""
        self._blur(self.t_src, 0, self.f_tmp, self.t_tmp, self.luma[i][1],
                   F.BLUR_SIGMA, F.BLUR_RADIUS)
        self._blur(self.t_src, 1, self.f_tmpc, self.t_tmpc, self.lumac[i][1],
                   F.COARSE_SIGMA, F.COARSE_RADIUS)

    def _draw_mean(self, i):
        """The luma plane's frame mean into slot i, on the GPU (mean.frag)."""
        self.prog["mean"]["u_axis"].value = (1, 0)
        self._draw("mean", self.f_col, self.t_src)
        self.prog["mean"]["u_axis"].value = (0, 1)
        self._draw("mean", self.mean[i][1], self.t_col)

    def _run(self, dt, mean=None):
        """One frame from the luma plane in t_src. `mean` is that plane's
        mean when the host knows it; None draws it with mean.frag."""
        dt = min(max(float(dt), F.DT_MIN), F.DT_MAX)
        i, j = self._i, 1 - self._i
        P = self.prog
        slots = (i,) if self._primed else (i, j)   # first frame: last = this
        self._primed = True
        for k in slots:
            self._prefilter(k)
            if mean is None:
                self._draw_mean(k)
            else:
                self.mean[k][0].write(np.float32(mean).tobytes())
        gain = F.COARSE_GAIN
        for luma, grad_fbo, grad_tex, est_fbo, db, sigma, lam, step in (
                (self.luma, self.f_grad, self.t_grad, self.f_est,
                 F.DEADBAND, F.BLUR_SIGMA, F.LAMBDA, F.MAX_STEP),
                (self.lumac, self.f_gradc, self.t_gradc, self.f_estc,
                 F.DEADBAND * gain, F.COARSE_SIGMA, F.LAMBDA * gain * gain,
                 F.COARSE_MAX_STEP)):
            P["grad"]["u_deadband"].value = db
            P["grad"]["u_sigma"].value = sigma
            self._draw("grad", grad_fbo, luma[i][0], luma[j][0],
                       self.mean[i][0], self.mean[j][0])
            P["solve"]["u_lambda"].value = lam
            P["solve"]["u_maxStep"].value = step
            self._draw("solve", est_fbo, grad_tex)
        P["merge"]["u_dt"].value = dt
        self._draw("merge", self.out[i][1], self.t_est, self.t_estc,
                   *self.out[j][0], self.t_mask)
        self._i = j
        return self

    # ----- what a consumer calls -----
    @property
    def tex_flow(self):
        """RG16F: motion in uv per second, this frame."""
        return self.out[1 - self._i][0][0]

    @property
    def tex_energy(self):
        """R16F: 0..1, where motion was."""
        return self.out[1 - self._i][0][1]

    @property
    def tex_charge(self):
        """R16F: 0..1, how long each part has held still."""
        return self.out[1 - self._i][0][2]

    def step(self, frame_bgr, matte, dt):
        """Advance one frame from a uint8 BGR camera frame and a matte
        (float 0..1 plane of any size, or None for the whole frame)."""
        return self.step_luma(flow_luma(frame_bgr), flow_mask(matte), dt)

    def step_luma(self, luma, mask, dt):
        """Advance one frame from a luma plane and an on/off mask already at
        the flow grid (dtouch.flow.flow_luma / flow_mask)."""
        luma = np.ascontiguousarray(luma, np.float32)
        with self.ctx:
            self.t_src.write(luma.tobytes())
            self._write_mask(mask)
            return self._run(dt, cv2.mean(luma)[0])

    def step_texture(self, picture, matte, dt):
        """Advance one frame from a picture already on this context (any
        size, RGB, linear filter): luma.frag draws the luma plane. `matte`
        as in step()."""
        with self.ctx:
            self._draw("luma", self.f_src, picture)
            self._write_mask(flow_mask(matte))
            return self._run(dt)

    def _write_mask(self, mask):
        self.t_mask.write((np.ascontiguousarray(mask, np.uint8) * np.uint8(255)).tobytes())

    def bind(self, program, first_unit=0):
        """Bind the three textures for a consumer program that carries
        flow.glsl: units first_unit.. and the u_flow / u_energy / u_charge
        samplers. Returns the next free unit."""
        with self.ctx:
            for k, (name, tex) in enumerate((("u_flow", self.tex_flow),
                                             ("u_energy", self.tex_energy),
                                             ("u_charge", self.tex_charge))):
                tex.use(location=first_unit + k)
                if name in program:
                    program[name].value = first_unit + k
        return first_unit + 3

    def fields(self):
        """The three fields read back as numpy arrays, shaped like
        dtouch.flow.FlowField's (for tests and the debug view; a consumer
        shader samples the textures instead)."""
        fbo = self.out[1 - self._i][1]
        with self.ctx:
            def read(k, comps):
                buf = fbo.read(attachment=k, components=comps, dtype="f4")
                shape = (FLOW_H, FLOW_W, comps) if comps > 1 else (FLOW_H, FLOW_W)
                return np.frombuffer(buf, np.float32).reshape(shape).copy()
            return {"flow": read(0, 2), "energy": read(1, 1), "charge": read(2, 1)}

    def reset(self):
        """Forget the last frame and zero every field."""
        with self.ctx:
            self._clear()

    def release(self):
        """Free every GL object this unit made (and the context, when it
        made that too). Safe to call twice."""
        built, self._built = self._built, []
        if self.ctx is not None and built:
            with self.ctx:
                for obj in reversed(built):
                    obj.release()
        if self._own_ctx and self.ctx is not None:
            self.ctx.release()
        self.ctx = None
