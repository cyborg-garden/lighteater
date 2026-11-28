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

import numpy as np

from . import flow as F
from .flow import (FLOW_H, FLOW_W, COARSE_H, COARSE_W, fit_brightness,
                   flow_luma, flow_mask, flow_plane)

FLOW_DIR = os.path.join(os.path.dirname(__file__), "shaders", "flow")
GLSL_VERSION_LINE = "#version 330 core\n"

# every fragment program of the unit (one file each in shaders/flow/)
PASSES = ("luma", "fit", "blur", "grad", "solve", "pick", "tensor", "spread", "merge")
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

    A step draws with blending off whatever the host had on (moderngl cannot
    read the old setting back, so it stays off), each pass on its own
    framebuffer, so no host scissor applies; the framebuffer the host had
    bound, and its viewport, are bound again before step() returns.
    """

    def __init__(self, ctx=None):
        self._own_ctx = ctx is None
        self.ctx = ctx
        self._built = []
        try:
            if ctx is None:
                import moderngl
                from .oscompat import create_gl_context
                self.ctx = create_gl_context(moderngl)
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
        return t, self._fbo(t)

    def _fbo(self, *textures):
        fbo = self.ctx.framebuffer(color_attachments=list(textures))
        self._built.append(fbo)
        return fbo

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
        # inputs: the luma plane of this frame and of the last one
        # (float32, uploaded or drawn by luma.frag) and the on/off mask
        self.src = [self._target(fine, 1) for _ in range(2)]
        self.t_mask = self._tex(fine, 1, "f1")
        # pass 0: the brightness fit, a 1x1 texture (gain, lift). The host
        # writes it, or fit.frag draws it through the 1 x H row sums
        self.t_rows = (self._tex((1, FLOW_H), 4), self._tex((1, FLOW_H), 4))
        self.f_rows = self._fbo(*self.t_rows)
        self.t_fit = self._tex((1, 1), 4)
        self.f_fit = self._fbo(self.t_fit, self._tex((1, 1), 4))
        # pass 1: per scale, this frame and the fitted last frame, blurred
        self.t_tmp, self.f_tmp = self._target(fine, 2)
        self.t_pair, self.f_pair = self._target(fine, 2)
        self.t_tmpc, self.f_tmpc = self._target(coarse, 2)
        self.t_pairc, self.f_pairc = self._target(coarse, 2)
        # passes 2-3: gradient + evidence, least-squares flow, per scale
        self.t_grad, self.f_grad = self._target(fine, 4)
        self.t_gradc, self.f_gradc = self._target(coarse, 4)
        self.t_est, self.f_est = self._target(fine, 4)
        self.t_estc, self.f_estc = self._target(coarse, 4)
        # pass 4: one estimate per texel; passes 5-6, on the fill grid: the
        # edges' sums (two targets), their row blur (two targets), then the
        # solved fill
        self.t_pick, self.f_pick = self._target(fine, 4)
        fill = (F.FILL_W, F.FILL_H)
        self.t_edges = (self._tex(fill, 4), self._tex(fill, 4))
        self.f_edges = self._fbo(*self.t_edges)
        self.t_rowsum = (self._tex(fill, 4), self._tex(fill, 4))
        self.f_rowsum = self._fbo(*self.t_rowsum)
        self.t_fill = self._tex(fill, 4)
        self.f_fill = self._fbo(self.t_fill, self._tex(fill, 4))
        # pass 7: the three published textures, ping-pong, one framebuffer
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
        for i, name in enumerate(("u_src", "u_prev")):
            P["fit"][name].value = i
        P["fit"]["u_band"].value = F.FIT_BAND
        P["fit"]["u_sat"].value = F.SATURATED
        P["fit"]["u_gainLimit"].value = F.GAIN_LIMIT
        P["fit"]["u_stride"].value = F.FIT_STRIDE
        P["fit"]["u_fitMin"].value = F.FIT_MIN
        P["fit"]["u_fitFloor"].value = F.FIT_FLOOR
        for i, name in enumerate(("u_src", "u_prev", "u_fit")):
            P["blur"][name].value = i
        P["blur"]["u_sat"].value = F.SATURATED
        P["grad"]["u_pair"].value = 0
        P["solve"]["u_grad"].value = 0
        P["solve"]["u_window"].value = F.WINDOW
        for i, name in enumerate(("u_fine", "u_coarse")):
            P["pick"][name].value = i
        P["pick"]["u_select"].value = (F.SELECT_LO, F.SELECT_HI)
        for i, name in enumerate(("u_grad", "u_pick", "u_mask")):
            P["tensor"][name].value = i
        P["tensor"]["u_structure"].value = F.STRUCTURE
        for i, name in enumerate(("u_src", "u_more")):
            P["spread"][name].value = i
        P["spread"]["u_sigma"].value = F.FILL_SIGMA
        P["spread"]["u_radius"].value = F.FILL_RADIUS
        P["spread"]["u_fillShare"].value = F.FILL_SHARE
        P["spread"]["u_fillReg"].value = F.FILL_REG
        for i, name in enumerate(("u_pick", "u_fillFlow", "u_prevFlow",
                                  "u_prevEnergy", "u_prevCharge", "u_mask")):
            P["merge"][name].value = i
        P["merge"]["u_evidenceStep"].value = F.EVIDENCE_STEP
        P["merge"]["u_mix"].value = F.MIX
        P["merge"]["u_floor"].value = F.SPEED_FLOOR
        P["merge"]["u_energyFull"].value = F.ENERGY_FULL
        P["merge"]["u_energyDecay"].value = F.ENERGY_DECAY
        P["merge"]["u_refFps"].value = F.ENERGY_REF_FPS
        P["merge"]["u_energyFloor"].value = F.ENERGY_FLOOR
        P["merge"]["u_tau"].value = F.TAU
        P["merge"]["u_collapse"].value = F.COLLAPSE

        self._i = 0                # which of each pair is "this frame"
        self._clear()

    def _clear(self):
        for _, fbo in self.out:
            fbo.clear(0.0, 0.0, 0.0, 0.0)
        self._last = None          # the last luma plane, when the host has it
        self._matte = False        # this frame came with a matte
        self._dt = F.DT_MAX        # the last frame time (its flow is zero now)
        self._primed = False       # a last frame exists to difference against

    def _live(self):
        """This unit's context, or FlowGLUnavailable once it is released."""
        if self.ctx is None:
            raise FlowGLUnavailable("this flow unit was released")
        return self.ctx

    # ----- one pass -----
    def _draw(self, key, fbo, *textures):
        fbo.use()
        for unit, tex in enumerate(textures):
            tex.use(location=unit)
        self.vao[key].render(self.ctx.TRIANGLES, vertices=3)

    def _blur(self, box, tmp_fbo, tmp_tex, dst_fbo, sigma, radius):
        """Pass 1 for one scale: rows from the two luma planes, then columns."""
        p = self.prog["blur"]
        p["u_sigma"].value = sigma
        p["u_radius"].value = radius
        p["u_dir"].value = (1, 0)
        p["u_raw"].value = 1
        p["u_box"].value = box
        i = self._i
        self._draw("blur", tmp_fbo, self.src[i][0], self.src[1 - i][0], self.t_fit)
        p["u_dir"].value = (0, 1)
        p["u_raw"].value = 0
        p["u_box"].value = 0
        self._draw("blur", dst_fbo, tmp_tex)

    def _draw_fit(self):
        """The brightness fit between the two luma planes, on the GPU
        (fit.frag): the row sums, then the 1x1 gain and lift."""
        i = self._i
        self.prog["fit"]["u_stage"].value = 0
        self._draw("fit", self.f_rows, self.src[i][0], self.src[1 - i][0])
        self.prog["fit"]["u_stage"].value = 1
        self._draw("fit", self.f_fit, *self.t_rows)

    def _run(self, dt):
        """One frame from the luma planes in self.src (this frame in slot
        self._i) and the fit in t_fit."""
        dt = F.clamp_dt(dt)
        last_dt, self._dt = self._dt, dt
        i, j = self._i, 1 - self._i
        P = self.prog
        self._primed = True
        self._blur(0, self.f_tmp, self.t_tmp, self.f_pair,
                   F.BLUR_SIGMA, F.BLUR_RADIUS)
        self._blur(1, self.f_tmpc, self.t_tmpc, self.f_pairc,
                   F.COARSE_SIGMA, F.COARSE_RADIUS)
        gain = F.COARSE_GAIN
        for pair, grad_fbo, grad_tex, est_fbo, db, sigma, lam, step in (
                (self.t_pair, self.f_grad, self.t_grad, self.f_est,
                 F.DEADBAND, F.BLUR_SIGMA, F.LAMBDA, F.MAX_STEP),
                (self.t_pairc, self.f_gradc, self.t_gradc, self.f_estc,
                 F.DEADBAND * gain, F.COARSE_SIGMA, F.LAMBDA * gain * gain,
                 F.COARSE_MAX_STEP)):
            P["grad"]["u_deadband"].value = db
            P["grad"]["u_sigma"].value = sigma
            self._draw("grad", grad_fbo, pair)
            P["solve"]["u_lambda"].value = lam
            P["solve"]["u_maxStep"].value = step
            self._draw("solve", est_fbo, grad_tex)
        self._draw("pick", self.f_pick, self.t_est, self.t_estc)
        if self._matte:
            self._draw("tensor", self.f_edges, self.t_grad, self.t_pick, self.t_mask)
            P["spread"]["u_stage"].value = 0
            self._draw("spread", self.f_rowsum, *self.t_edges)
            P["spread"]["u_stage"].value = 1
            self._draw("spread", self.f_fill, *self.t_rowsum)
        P["merge"]["u_fill"].value = int(self._matte)
        P["merge"]["u_dt"].value = dt
        P["merge"]["u_lastDt"].value = last_dt
        self._draw("merge", self.out[i][1], self.t_pick, self.t_fill,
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
        (float 0..1 plane of any size, or None for no matte: charge builds
        everywhere and nothing is filled)."""
        return self.step_luma(flow_luma(frame_bgr), flow_mask(matte), dt)

    def step_luma(self, luma, mask, dt):
        """Advance one frame from a luma plane and an on/off mask already at
        the flow grid (dtouch.flow.flow_luma / flow_mask; the mask may be
        None)."""
        ctx = self._live()
        luma = flow_plane(luma)
        last, self._last = self._last, luma
        with ctx:
            host = self._enter()
            for k in (self._i,) if self._primed else (0, 1):   # first frame: last = this
                self.src[k][0].write(luma.tobytes())
            if last is None and self._primed:
                self._draw_fit()       # the last frame came in by step_texture
            else:
                fit = fit_brightness(luma, luma if last is None else last)
                self.t_fit.write(np.array(fit + (0.0, 1.0), np.float32).tobytes())
            self._write_mask(mask)
            self._run(dt)
            self._leave(host)
        return self

    def step_texture(self, picture, matte, dt):
        """Advance one frame from a picture already on this context (any
        size, RGB, linear filter): luma.frag draws the luma plane. `matte`
        as in step()."""
        with self._live():
            host = self._enter()
            for k in (self._i,) if self._primed else (0, 1):   # first frame: last = this
                self._draw("luma", self.src[k][1], picture)
            self._draw_fit()
            self._last = None      # the luma is on the GPU only
            self._write_mask(flow_mask(matte))
            self._run(dt)
            self._leave(host)
        return self

    def _kept(self):
        """The host's framebuffer and its viewport, for _leave. None when
        nothing is bound, or when what moderngl last bound has been freed
        (an earlier unit's framebuffer, say)."""
        host = self.ctx.fbo
        try:
            return None if host is None else (host, tuple(host.viewport))
        except AttributeError:     # a released moderngl object
            return None

    def _enter(self):
        """Before a step's draws: the host's binding kept, blending off."""
        import moderngl
        kept = self._kept()
        self.ctx.disable(moderngl.BLEND)
        return kept

    def _leave(self, kept):
        if kept is not None:
            host, viewport = kept
            host.use()
            host.viewport = viewport

    def _write_mask(self, mask):
        self._matte = mask is not None
        if mask is not None:
            self.t_mask.write((np.ascontiguousarray(mask, np.uint8) * np.uint8(255)).tobytes())

    def bind(self, program, first_unit=0):
        """Bind the three textures for a consumer program that carries
        flow.glsl: units first_unit.. and the u_flow / u_energy / u_charge
        samplers. Returns the next free unit."""
        with self._live():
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
        with self._live():
            fbo = self.out[1 - self._i][1]

            def read(k, comps):
                buf = fbo.read(attachment=k, components=comps, dtype="f4")
                shape = (FLOW_H, FLOW_W, comps) if comps > 1 else (FLOW_H, FLOW_W)
                return np.frombuffer(buf, np.float32).reshape(shape).copy()

            kept = self._kept()
            # read with this framebuffer bound: with a host's bound instead,
            # moderngl 5.12 returned wrong values here
            fbo.use()
            out = {"flow": read(0, 2), "energy": read(1, 1), "charge": read(2, 1)}
            self._leave(kept)
            return out

    def reset(self):
        """Forget the last frame and zero every field."""
        with self._live():
            self._clear()

    def release(self):
        """Free every GL object this unit made (and the context, when it
        made that too). Safe to call twice, and after the host has freed its
        context: the unit's objects went with it, so the references are
        just dropped. Any later call raises FlowGLUnavailable."""
        built, self._built = self._built, []
        ctx, self.ctx = self.ctx, None
        if ctx is None:
            return
        try:
            if built:
                with ctx:
                    for obj in reversed(built):
                        obj.release()
            if self._own_ctx:
                ctx.release()
        except Exception:                               # noqa: BLE001
            pass                                        # the context was already gone
