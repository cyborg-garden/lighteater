"""Chrome on the GPU: the host for the shared passes in dtouch/shaders/chrome/.

``ChromeGL`` owns one moderngl context (the engine keeps one live at a time),
the shared flow unit built inside it, and these targets:

    src     R16F     SIM_W x SIM_H  the body's height this frame, uploaded
    sd      R16F     SD_W x SD_H    the signed distance to the body (half size), uploaded
    keep    R16F     SD_W x SD_H    0 on small pieces of growth floating free, uploaded
    state   RGBA16F  SIM_W x SIM_H  ping-pong: height, wave, wave velocity, crease
    grow    RGBA16F  SIM_W x SIM_H  ping-pong: the growth's height profile
    surf    RGBA16F  SIM_W x SIM_H  the folded surface and the metal's height
    out     RGBA8    output size    the chrome, read back once a frame

A frame: upload the body source, step the flow unit, run height.frag once
per sim step, grow.frag once (only while the growth is on), fold.frag
once, shade.frag once at the output size, read back.
Every public entry binds the context first (`with self.ctx:`), the
physarum_gl rule.
"""
from __future__ import annotations

import os

import numpy as np

from .chrome import SD_H, SD_W, SIM_H, SIM_W
from .flow import FLOW_W

CHROME_DIR = os.path.join(os.path.dirname(__file__), "shaders", "chrome")
GLSL_VERSION_LINE = "#version 330 core\n"
PASSES = ("height", "grow", "fold", "shade")


def _read(name):
    with open(os.path.join(CHROME_DIR, name), "r", encoding="utf-8") as fh:
        return fh.read()


def chrome_source(name, include=""):
    """A chrome file behind the desktop version line (and an include),
    each under its own `#line 1` so compile errors keep file-true lines."""
    return GLSL_VERSION_LINE + include + "#line 1\n" + _read(name)


class ChromeGLUnavailable(RuntimeError):
    """No GL context, or the passes or float targets cannot be built."""


class ChromeGL:
    def __init__(self, size, ctx=None):
        self._own_ctx = ctx is None
        self.ctx = ctx
        self.flow = None
        self._built = []
        self.size = (int(size[0]), int(size[1]))
        try:
            if ctx is None:
                import moderngl
                from .oscompat import create_gl_context
                self.ctx = create_gl_context(moderngl)
            with self.ctx:
                self._build()
        except Exception as e:                          # noqa: BLE001
            self.release()
            raise ChromeGLUnavailable(f"GPU chrome unavailable: {e}") from e

    # ----- GL setup -----
    def _tex(self, size, comps, dtype="f2"):
        import moderngl
        t = self.ctx.texture(size, comps, dtype=dtype)
        t.filter = (moderngl.LINEAR, moderngl.LINEAR)
        t.repeat_x = t.repeat_y = False
        self._built.append(t)
        return t

    def _fbo(self, tex):
        fbo = self.ctx.framebuffer(color_attachments=[tex])
        self._built.append(fbo)
        return fbo

    def _build(self):
        from .flow_gl import FlowGL, flow_include
        ctx = self.ctx
        vs = chrome_source("quad.vert")
        self.prog, self.vao = {}, {}
        for key in PASSES:
            inc = flow_include() if key in ("height", "grow") else ""
            p = ctx.program(vertex_shader=vs,
                            fragment_shader=chrome_source(key + ".frag", inc))
            self.prog[key] = p
            self.vao[key] = ctx.vertex_array(p, [])
            self._built += [p, self.vao[key]]
        sim = (SIM_W, SIM_H)
        self.t_src = self._tex(sim, 1)       # R16F: every WebGL2 host filters it
        self.state = []
        for _ in range(2):
            t = self._tex(sim, 4)
            self.state.append((t, self._fbo(t)))
        self.t_sd = self._tex((SD_W, SD_H), 1)
        self.t_keep = self._tex((SD_W, SD_H), 1)
        self.grow = []
        for _ in range(2):
            t = self._tex(sim, 4)
            self.grow.append((t, self._fbo(t)))
        self._g = 0
        self._growing = False
        self.t_surf = self._tex(sim, 4)
        self.f_surf = self._fbo(self.t_surf)
        self._make_out()
        self.flow = FlowGL(ctx)
        self._i = 0
        self.clear()

    def _make_out(self):
        w, h = self.size
        self.t_out = self.ctx.texture((w, h), 4, dtype="f1")
        self.f_out = self.ctx.framebuffer(color_attachments=[self.t_out])

    def _live(self):
        if self.ctx is None:
            raise ChromeGLUnavailable("this chrome unit was released")
        return self.ctx

    def clear(self):
        """No metal, no ripple; the flow forgets its last frame."""
        with self._live():
            for _, fbo in self.state + self.grow:
                fbo.clear(0.0, 0.0, 0.0, 0.0)
            self._growing = False
            if self.flow is not None:
                self.flow.reset()

    def resize(self, w, h):
        with self._live():
            if (int(w), int(h)) == self.size:
                return
            self.size = (int(w), int(h))
            self.f_out.release()
            self.t_out.release()
            self._make_out()

    # ----- one frame -----
    @staticmethod
    def _set(prog, **values):
        for k, v in values.items():
            name = "u_" + k
            if name in prog:
                prog[name].value = v

    def _draw(self, key, fbo, *textures):
        fbo.use()
        for unit, tex in enumerate(textures):
            tex.use(location=unit)
        self.vao[key].render(self.ctx.TRIANGLES, vertices=3)

    def step(self, src, frame_bgr, matte, dt, steps, sim, shade, grow=None):
        """One frame. `src` is the body source (SIM_H x SIM_W float32),
        `frame_bgr` and `matte` feed the flow unit, `steps` is (count,
        step_s), `sim` the height pass's uniforms per step (keep, rise,
        slide, drag, c2, waveKeep, push, creaseR), `shade` the fold and
        shade uniforms. `grow` is None (no growth: the pass is skipped, its
        targets cleared, and the metal is left as it is) or the growth
        pass's uniforms with its signed distance under "sd" (SD_H x SD_W
        float32), where it may stay under "keep" (SD_H x SD_W float32, see
        dtouch.chrome.loose_keep) and its height under "height". Returns
        the chrome as RGB uint8 at the output size."""
        import moderngl
        ctx = self._live()
        with ctx:
            self.t_src.write(np.ascontiguousarray(src, np.float16).tobytes())
            if frame_bgr is not None:
                self.flow.step(frame_bgr, matte, dt)
            ctx.disable(moderngl.BLEND)
            n, step_s = steps
            P = self.prog["height"]
            self._set(P, state=0, src=1, texel=(1.0 / SIM_W, 1.0 / SIM_H),
                      dt=step_s, push=sim["push"] / FLOW_W,
                      **{k: v for k, v in sim.items() if k != "push"})
            ctx.viewport = (0, 0, SIM_W, SIM_H)
            for _ in range(n):
                src_tex = self.state[self._i][0]
                dst_fbo = self.state[1 - self._i][1]
                dst_fbo.use()
                self.flow.bind(P, 2)
                src_tex.use(location=0)
                self.t_src.use(location=1)
                self.vao["height"].render(ctx.TRIANGLES, vertices=3)
                self._i = 1 - self._i
            grow_h = 0.0
            if grow is not None:
                self._grow(grow, dt)
                grow_h = float(grow["height"])
            elif self._growing:
                for _, fbo in self.grow:
                    fbo.clear(0.0, 0.0, 0.0, 0.0)
                self._growing = False
            F = self.prog["fold"]
            self._set(F, state=0, grow=1, growH=grow_h,
                      texel=(1.0 / SIM_W, 1.0 / SIM_H), seam=shade["seam"],
                      foldW=shade["foldW"], crease=shade["crease"],
                      ripple=shade["ripple"])
            self._draw("fold", self.f_surf, self.state[self._i][0],
                       self.grow[self._g][0])
            S = self.prog["shade"]
            self._set(S, surf=0, texel=(1.0 / SIM_W, 1.0 / SIM_H),
                      **{k: v for k, v in shade.items()
                         if k not in ("seam", "foldW", "crease", "ripple")})
            w, h = self.size
            self.f_out.use()
            ctx.viewport = (0, 0, w, h)
            self._draw("shade", self.f_out, self.t_surf)
            buf = self.f_out.read(components=3)
        return np.frombuffer(buf, np.uint8).reshape(h, w, 3)

    def _grow(self, grow, dt):
        """The growth pass, once a frame, after the sim steps (bound
        context, blending off, the sim viewport)."""
        self.t_sd.write(np.ascontiguousarray(grow["sd"], np.float16).tobytes())
        self.t_keep.write(np.ascontiguousarray(grow["keep"], np.float16).tobytes())
        G = self.prog["grow"]
        self._set(G, grow=0, sd=1, state=2, keep=6, texel=(1.0 / SIM_W, 1.0 / SIM_H),
                  **{k: v for k, v in grow.items() if k not in ("sd", "keep", "height")})
        self.grow[1 - self._g][1].use()
        self.flow.bind(G, 3)
        self.grow[self._g][0].use(location=0)
        self.t_sd.use(location=1)
        self.state[self._i][0].use(location=2)
        self.t_keep.use(location=6)
        self.vao["grow"].render(self.ctx.TRIANGLES, vertices=3)
        self._g = 1 - self._g
        self._growing = True

    @property
    def growing(self):
        """Whether the growth pass ran last frame (its targets hold growth)."""
        return self._growing

    def grow_field(self):
        """The growth's height profile (SIM_H x SIM_W float32), read back."""
        with self._live():
            gf = self.grow[self._g][1]
            gf.use()
            return np.frombuffer(gf.read(components=1, dtype="f2"),
                                 np.float16).reshape(SIM_H, SIM_W).astype(np.float32)

    def fields(self):
        """The state (height, wave, velocity, crease), the surface and the
        growth, read back as float32 arrays, for tests."""
        with self._live():
            st = self.state[self._i][1]
            st.use()
            s = np.frombuffer(st.read(components=4, dtype="f2"),
                              np.float16).reshape(SIM_H, SIM_W, 4).astype(np.float32)
            self.f_surf.use()
            u = np.frombuffer(self.f_surf.read(components=4, dtype="f2"),
                              np.float16).reshape(SIM_H, SIM_W, 4).astype(np.float32)
            gf = self.grow[self._g][1]
            gf.use()
            g = np.frombuffer(gf.read(components=4, dtype="f2"),
                              np.float16).reshape(SIM_H, SIM_W, 4).astype(np.float32)
        return {"height": s[..., 0], "wave": s[..., 1], "vel": s[..., 2],
                "crease": s[..., 3], "surface": u[..., 0], "metal": u[..., 1],
                "grow": g[..., 0]}

    def release(self):
        """Free everything; safe to call twice."""
        flow, self.flow = self.flow, None
        if flow is not None:
            flow.release()
        built, self._built = self._built, []
        ctx, self.ctx = self.ctx, None
        if ctx is None:
            return
        try:
            with ctx:
                for name in ("f_out", "t_out"):
                    obj = self.__dict__.pop(name, None)
                    if obj is not None:
                        obj.release()
                for obj in reversed(built):
                    obj.release()
            if self._own_ctx:
                ctx.release()
        except Exception:                               # noqa: BLE001
            pass
