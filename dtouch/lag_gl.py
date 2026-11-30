"""Lag on the GPU: the camera texture, the passes, the delay map.

The desktop host of `dtouch/shaders/lag/` (README there). One `LagGL` owns a
moderngl context of its own (one live context at a time: the mode builds it
in start() and frees it in stop()) and, on it, the two shared inputs it reads:
the frame history (`dtouch.history_gl.HistoryGL`) and the flow unit's motion
energy (`dtouch.flow_gl.FlowGL`).

Per frame, `render(frame_bgr, params, dt)`:
  1. the camera frame is uploaded (RGB) and pushed into the history;
  2. the flow unit steps on it, giving the motion energy and the stillness
     charge; fresh motion is the energy where nothing has held still since;
  3. fresh motion is reduced to the cell grid and the bands, and blurred wide;
  4. the cell grid is read back (16 x 9 floats) for the motion floor (what
     the whole frame has: a moving camera) and, above it, how much someone
     is moving (flip reads it);
  5. the delay map moves one frame on (delay.frag);
  6. the picture is drawn small first as a probe (out.frag, u_probe 1): the
     mean luminance the past would add, which sets how much of the past
     may show (dtouch.lag.keep_step, the brightness budget);
  7. the picture is drawn at the output size (out.frag), its alpha marking
     the late body (where the past that shows differs from now);
  8. with the lines or the chrome layer up: the picture is drawn small and
     blurred (luma.frag, blur.frag: its luminance and the late body), the
     chrome's drips move one frame on (drip.frag), and the chrome and the
     lines' contours go over it (ink.frag);
  9. the picture is read back; with the web or the lines layer up, the
     moving parts are tracked (dtouch.lag_web, from the fresh motion and
     the flow read back), the lines' roots grow from them
     (dtouch.lag_roots), and the roots and the web are drawn on it.

Each layer has a strength (0..1) that eases toward its switch over
LAG["layerTau"], so a layer switched on or off never cuts. A layer at 0
costs nothing and leaves the picture as it was.

Every public entry binds this context first (`with self.ctx:`).
"""
from __future__ import annotations

import os

import cv2
import numpy as np

from . import hands as _hands
from .history_gl import HistoryGL, with_history
from . import lag_roots, lag_web
from .lag import (LAG, LAYERS, SHAPES, activity, cover_crop, ema, keep_step,
                  motion_floor, prism_a, slew)

SHADERS_ROOT = os.path.join(os.path.dirname(__file__), "shaders")
LAG_DIR = os.path.join(SHADERS_ROOT, "lag")
GLSL_VERSION_LINE = "#version 330 core\n"
FILES = ("quad.vert", "fresh.frag", "reduce.frag", "blur.frag", "delay.frag", "out.frag",
         "luma.frag", "drip.frag", "ink.frag")


class LagGLUnavailable(RuntimeError):
    """No GL context, or the passes cannot be built on it. The mode shows
    the live camera instead and says so."""


def _read(name):
    with open(os.path.join(LAG_DIR, name), "r", encoding="utf-8") as fh:
        return fh.read()


def lag_source(name, version_line=GLSL_VERSION_LINE):
    """One file of the unit behind the version line, under `#line 1`."""
    return version_line + "#line 1\n" + _read(name)


def delay_source(version_line=GLSL_VERSION_LINE):
    """delay.frag with the shared hands include in front of it."""
    return _hands.fragment_source(_read("delay.frag"), version_line=version_line)


def out_source(version_line=GLSL_VERSION_LINE):
    """out.frag with the shared history include in front of it."""
    return with_history(_read("out.frag"), version_line=version_line)


class LagGL:
    """The lag passes on their own standalone moderngl context.

    render(frame_bgr, p, dt) -> RGB uint8 (h, w, 3) at p["res"], where p
    holds: res (w, h), depth (s), prism (0..1, already slewed by the caller
    through dtouch.lag.step_prism), shape (a SHAPES name), flip (bool),
    hands (a dtouch.hands.Hands), seed (any float that changes each frame),
    and optionally lines, web, chrome (bool: the layers' switches; the
    mode turns on at most one, and while one eases out the next eases in).

    delay() reads the delay map back (slices, float32) for tests;
    activity is the last frame's smoothed reading.
    """

    def __init__(self):
        self.ctx = None
        self._built = []
        self.hist = self.flow = None
        self.cam = None
        self.out_tex = self.out_fbo = None
        self.ink_tex = self.ink_fbo = None
        self._cam_size = self._out_size = None
        self._i = 0
        self.activity = 0.0
        self.keep = 1.0              # the share of the past that shows
        self.offset = 0.0            # the brightness it added last frame
        self.frames = 0
        self.level = {k: 0.0 for k in LAYERS}   # each layer's strength
        self.wanted = {k: 0.0 for k in LAYERS}  # each layer's toggle, as 0 or 1
        self.web = None              # the moving parts' tracker (web, lines)
        self.garden = None           # the lines' roots
        self._phase = 0.0
        self._drift = 0.0
        try:
            import moderngl
            self._gl = moderngl
            from .oscompat import create_gl_context
            self.ctx = create_gl_context(moderngl)
            with self.ctx:
                self._build()
            from .flow_gl import FlowGL
            self.flow = FlowGL(self.ctx)
            self.hist = HistoryGL(self.ctx, LAG["historyTier"])
        except Exception as e:                          # noqa: BLE001
            self.release()
            raise LagGLUnavailable(f"GPU lag unavailable: {e}") from e

    # ----- setup -----
    def _tex(self, size, comps, dtype, linear):
        gl = self._gl
        t = self.ctx.texture(size, comps, dtype=dtype)
        f = gl.LINEAR if linear else gl.NEAREST
        t.filter = (f, f)
        t.repeat_x = t.repeat_y = False
        self._built.append(t)
        return t

    def _target(self, size, linear, comps=1):
        t = self._tex(size, comps, "f2", linear)
        fbo = self.ctx.framebuffer(color_attachments=[t])
        self._built.append(fbo)
        return t, fbo

    def _program(self, frag_src):
        p = self.ctx.program(vertex_shader=lag_source("quad.vert"),
                             fragment_shader=frag_src)
        vao = self.ctx.vertex_array(p, [])
        self._built += [p, vao]
        return p, vao

    def _build(self):
        from .flow import FLOW_H, FLOW_W
        self.p_fresh = self._program(lag_source("fresh.frag"))
        self.p_reduce = self._program(lag_source("reduce.frag"))
        self.p_blur = self._program(lag_source("blur.frag"))
        self.p_delay = self._program(delay_source())
        self.p_out = self._program(out_source())
        flow = (FLOW_W, FLOW_H)
        self.cells = self._target((LAG["cellsW"], LAG["cellsH"]), False)
        self.rows = self._target((1, LAG["rows"]), False)
        self.fresh = self._target(flow, False)
        self.blur_tmp = self._target(flow, False)
        self.trail = self._target(flow, True)
        dsize = (LAG["delayW"], LAG["delayH"])
        self.probe = self._target((LAG["probeW"], LAG["probeH"]), False)
        self.delay_maps = [self._target(dsize, True) for _ in range(2)]
        for _t, fbo in self.delay_maps:
            fbo.clear(0.0, 0.0, 0.0, 0.0)
        # the layers
        self.p_luma = self._program(lag_source("luma.frag"))
        self.p_ink = self._program(lag_source("ink.frag"))
        lsize = (LAG["lumaW"], LAG["lumaH"])
        self.luma = self._target(lsize, True, 2)
        self.luma_tmp = self._target(lsize, False, 2)
        self.luma_blur = self._target(lsize, True, 2)
        self.p_drip = self._program(lag_source("drip.frag"))
        self.drip_maps = [self._target(lsize, True, 2) for _ in range(2)]
        self._clear_drips()
        self._di = 0

    def _clear_drips(self):
        for _t, fbo in self.drip_maps:
            fbo.clear(0.0, 0.0, 0.0, 0.0)
        self._drips_on = False

    def _ensure_cam(self, w, h):
        if self._cam_size == (w, h):
            return
        if self.cam is not None:
            self.cam.release()
        gl = self._gl
        self.cam = self.ctx.texture((w, h), 3, dtype="f1")
        self.cam.filter = (gl.LINEAR, gl.LINEAR)
        self.cam.repeat_x = self.cam.repeat_y = False
        self._cam_size = (w, h)
        if self.hist is not None:
            self.hist.reset()           # a new input: no age shows the old one

    def _ensure_out(self, w, h):
        if self._out_size == (w, h):
            return
        for obj in (self.out_fbo, self.out_tex, self.ink_fbo, self.ink_tex):
            if obj is not None:
                obj.release()
        gl = self._gl
        self.out_tex = self.ctx.texture((w, h), 4, dtype="f1")   # a: the late body
        self.out_tex.filter = (gl.LINEAR, gl.LINEAR)
        self.out_tex.repeat_x = self.out_tex.repeat_y = False
        self.out_fbo = self.ctx.framebuffer(color_attachments=[self.out_tex])
        self.ink_tex = self.ctx.texture((w, h), 3, dtype="f1")
        self.ink_fbo = self.ctx.framebuffer(color_attachments=[self.ink_tex])
        self._out_size = (w, h)

    @staticmethod
    def _set(prog, name, value):
        if name in prog:
            prog[name].value = value

    def _draw(self, pv, fbo, size):
        fbo.use()
        fbo.viewport = (0, 0) + tuple(size)
        pv[1].render(self._gl.TRIANGLES, vertices=3)

    # ----- per frame -----
    def render(self, frame_bgr, p, dt):
        gl, ctx = self._gl, self.ctx
        fh, fw = frame_bgr.shape[:2]
        self._step_levels(p, dt)
        lv = self.level
        ow, oh = p["res"]
        crop = cover_crop(fw, fh, ow, oh)
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        with ctx:
            self._ensure_cam(fw, fh)
            self._ensure_out(ow, oh)
            self.cam.write(np.ascontiguousarray(rgb).tobytes(), alignment=1)
            self.hist.push(self.cam, dt)
            self.flow.step_texture(self.cam, None, dt)
            ctx.disable(gl.BLEND)

            # fresh motion: energy where nothing has held still since
            prog = self.p_fresh[0]
            self.flow.tex_energy.use(0)
            self.flow.tex_charge.use(1)
            self._set(prog, "u_energy", 0)
            self._set(prog, "u_charge", 1)
            self._draw(self.p_fresh, self.fresh[1], self.fresh[0].size)
            energy = self.fresh[0]
            # the most of it per cell and per band
            prog = self.p_reduce[0]
            energy.use(0)
            self._set(prog, "u_src", 0)
            for tex, fbo in (self.cells, self.rows):
                self._set(prog, "u_blocks", (float(tex.width), float(tex.height)))
                self._draw(self.p_reduce, fbo, tex.size)
            # the energy blurred wide, across then down
            prog = self.p_blur[0]
            self._set(prog, "u_sigma", float(LAG["blurSigma"]))
            for src, (tex, fbo), d in ((energy, self.blur_tmp, (1.0, 0.0)),
                                       (self.blur_tmp[0], self.trail, (0.0, 1.0))):
                src.use(0)
                self._set(prog, "u_src", 0)
                self._set(prog, "u_dir", d)
                self._draw(self.p_blur, fbo, tex.size)

            # how much someone is moving
            cells = np.frombuffer(
                self.cells[1].read(components=1, dtype="f2", alignment=1),
                np.float16).astype(np.float32).reshape(LAG["cellsH"], LAG["cellsW"])
            floor = motion_floor(cells)
            act = activity(np.maximum(cells - floor, 0.0))
            self.activity = ema(self.activity, act, dt, LAG["activityTau"])

            # the delay map, one frame on
            prev_t, _ = self.delay_maps[self._i]
            nxt_t, nxt_fbo = self.delay_maps[1 - self._i]
            prog = self.p_delay[0]
            for unit, (name, tex) in enumerate((("u_prev", prev_t),
                                                ("u_trail", self.trail[0]),
                                                ("u_cells", self.cells[0]),
                                                ("u_rows", self.rows[0]))):
                tex.use(unit)
                self._set(prog, name, unit)
            hist = self.hist
            depth_slices = float(p["depth"]) / hist.slice_s
            prism = float(p["prism"])
            self._set(prog, "u_crop", crop)
            self._set(prog, "u_floor", floor)
            self._set(prog, "u_spread", LAG["blockSpread"])
            self._set(prog, "u_shape", float(SHAPES.index(p["shape"])))
            self._set(prog, "u_flip", 1.0 if p["flip"] else 0.0)
            self._set(prog, "u_activity", float(self.activity))
            self._set(prog, "u_aspect", fw / float(fh))
            self._set(prog, "u_gain", (LAG["smoothGain"], LAG["cellGain"], LAG["rowGain"]))
            self._set(prog, "u_depth", min(depth_slices, hist.slices - 1.0))
            self._set(prog, "u_slew", (slew(prism, True), slew(prism, False)))
            self._set(prog, "u_handRadius", LAG["handRadius"])
            _hands.set_uniforms(prog, p.get("hands") or _hands.NO_HANDS)
            self._draw(self.p_delay, nxt_fbo, nxt_t.size)
            self._i = 1 - self._i

            # the picture: a small probe first, for the brightness budget
            prog = self.p_out[0]
            self.cam.use(0)
            nxt_t.use(1)
            self._set(prog, "u_cam", 0)
            self._set(prog, "u_delay", 1)
            hist.bind(prog, 2)
            self._set(prog, "u_crop", crop)
            self._set(prog, "u_prism", prism_a(prism))
            self._set(prog, "u_liveBelow", LAG["liveBelow"])
            self._set(prog, "u_grain", LAG["grain"])
            self._set(prog, "u_seed", float(p.get("seed", self.frames) % 97))
            self._set(prog, "u_phase", float(hist.phase))
            self._set(prog, "u_sliceEdge", LAG["sliceEdge"])
            self._set(prog, "u_same", (LAG["sameLo"], LAG["sameHi"]))
            self._set(prog, "u_grade", tuple(map(float, LAG["gradeTint"])) + (float(LAG["grade"]),))
            self._set(prog, "u_gradeFull", float(LAG["gradeFull"]))
            self._set(prog, "u_apart", tuple(map(float, LAG["apart"])))
            self._set(prog, "u_probe", 1.0)
            ptex, pfbo = self.probe
            self._draw(self.p_out, pfbo, ptex.size)
            effect = float(np.frombuffer(pfbo.read(components=1, dtype="f2", alignment=1),
                                         np.float16).astype(np.float32).mean())
            self.keep, self.offset = keep_step(self.keep, effect, self.offset, dt)
            self._set(prog, "u_probe", 0.0)
            self._set(prog, "u_keep", float(self.keep))
            self._draw(self.p_out, self.out_fbo, (ow, oh))
            final = self.out_fbo
            if lv["chrome"] <= 0.0 and self._drips_on:
                self._clear_drips()      # the chrome is off: its drips go with it
            if lv["lines"] > 0.0 or lv["chrome"] > 0.0:
                final = self._ink(dt)
            fresh = None
            if lv["web"] > 0.0 or lv["lines"] > 0.0:
                fresh = np.frombuffer(self.fresh[1].read(components=1, dtype="f2", alignment=1),
                                      np.float16).astype(np.float32).reshape(
                                          self.fresh[0].height, self.fresh[0].width)
                fresh = lag_web.motion_map(fresh, floor, self.flow.fields()["flow"], dt,
                                           self.fresh[0].width)
            buf = final.read(components=3, alignment=1)
        self.frames += 1
        img = np.frombuffer(buf, np.uint8).reshape(oh, ow, 3)
        if fresh is None:
            self.web = None
        else:
            if self.web is None:
                self.web = lag_web.WebTracker(fw / float(fh))
            self.web.step(fresh, 0.0, dt)          # the floor is already off
            img = img.copy()
        if lv["lines"] > 0.0:
            if self.garden is None:
                self.garden = lag_roots.RootGarden(fw / float(fh))
            # roots planted only while the layer is wanted; once it is
            # switched off the ones growing draw back as the layer fades
            self.garden.step(self.web.tracks if self.wanted["lines"] else [], dt)
            img = lag_roots.draw(img, self.garden, crop, gain=lv["lines"])
        else:
            self.garden = None
        if lv["web"] > 0.0:
            img = lag_web.draw(img, self.web, crop, gain=lv["web"])
        return img

    def _step_levels(self, p, dt):
        """Each layer's strength one frame on, toward its toggle, linear
        over LAG["layerTau"]; a layer at Depth 0 is off. On the first frame
        the strengths start at their toggles: there is no picture yet for a
        layer to cut into."""
        on = float(p.get("depth", 0.0)) > 0.0
        step = max(float(dt), 0.0) / LAG["layerTau"] if self.frames else 1.0
        self.wanted = {}
        for k in LAYERS:
            want = 1.0 if (on and p.get(k)) else 0.0
            self.wanted[k] = want
            cur = self.level[k]
            self.level[k] = min(want, cur + step) if want > cur else max(want, cur - step)

    def _ink(self, dt):
        """The chrome and lines layers: the picture small and blurred, then
        ink.frag (the chrome, the contours) over the finished picture.
        Returns the framebuffer that holds the result."""
        dt = max(float(dt), 0.0)
        self._drift = (self._drift + dt * LAG["chromeDrift"]) % 1.0
        # the small picture: its luminance (the lines' height field, the
        # metal's relief) and the late body
        prog = self.p_luma[0]
        self.out_tex.use(0)
        self._set(prog, "u_pic", 0)
        lw, lh = self.luma[0].size
        self._set(prog, "u_quarter", (0.25 / lw, 0.25 / lh))
        self._draw(self.p_luma, self.luma[1], self.luma[0].size)
        prog = self.p_blur[0]
        self._set(prog, "u_sigma", float(LAG["lumaSigma"]))
        for src, (tex, fbo), d in ((self.luma[0], self.luma_tmp, (1.0, 0.0)),
                                   (self.luma_tmp[0], self.luma_blur, (0.0, 1.0))):
            src.use(0)
            self._set(prog, "u_src", 0)
            self._set(prog, "u_dir", d)
            self._draw(self.p_blur, fbo, tex.size)
        # the chrome's drips, one frame on
        if self.level["chrome"] > 0.0:
            prev_t, _ = self.drip_maps[self._di]
            nxt_t, nxt_fbo = self.drip_maps[1 - self._di]
            prog = self.p_drip[0]
            prev_t.use(0)
            self.luma_blur[0].use(1)
            self._set(prog, "u_prev", 0)
            self._set(prog, "u_luma", 1)
            self._set(prog, "u_cover", tuple(map(float, LAG["cover"])))
            self._set(prog, "u_dt", min(dt, 0.1))
            self._set(prog, "u_fall", LAG["dripFall"])
            self._set(prog, "u_age", tuple(map(float, LAG["dripAge"])))
            self._set(prog, "u_rate", LAG["dripRate"])
            self._set(prog, "u_runners", LAG["dripRunners"])
            self._set(prog, "u_pool", LAG["dripPool"])
            self._set(prog, "u_level", float(self.level["chrome"]))
            self._draw(self.p_drip, nxt_fbo, nxt_t.size)
            self._di = 1 - self._di
            self._drips_on = True
        # the chrome and the contours
        self._phase = (self._phase + dt * LAG["crawl"]) % 1.0
        prog = self.p_ink[0]
        for unit, (name, tex) in enumerate((("u_pic", self.out_tex),
                                            ("u_luma", self.luma_blur[0]),
                                            ("u_drip", self.drip_maps[self._di][0]))):
            tex.use(unit)
            self._set(prog, name, unit)
        self._set(prog, "u_lift", LAG["lift"])
        self._set(prog, "u_contours", LAG["contours"])
        self._set(prog, "u_phase", self._phase)
        self._set(prog, "u_ink", LAG["contourInk"])
        self._set(prog, "u_level", float(self.level["lines"]))
        self._set(prog, "u_chrome", float(self.level["chrome"]))
        self._set(prog, "u_cover", tuple(map(float, LAG["cover"])))
        self._set(prog, "u_metal", (LAG["chromeDome"], LAG["chromeRelief"], LAG["chromeSlope"]))
        self._set(prog, "u_core", tuple(map(float, LAG["chromeCore"])))
        self._set(prog, "u_inner", LAG["chromeInner"])
        self._set(prog, "u_dripLift", LAG["dripLift"])
        self._set(prog, "u_dripShow", tuple(map(float, LAG["dripShow"])))
        self._set(prog, "u_contrast", LAG["chromeContrast"])
        self._set(prog, "u_tint", tuple(map(float, LAG["chromeTint"])))
        self._set(prog, "u_filmA", tuple(map(float, LAG["chromeFilmA"])))
        self._set(prog, "u_filmB", tuple(map(float, LAG["chromeFilmB"])))
        self._set(prog, "u_drift", self._drift)
        self._set(prog, "u_keepLight", (LAG["chromeKeepLight"], LAG["chromeMean"]))
        self._set(prog, "u_pale", tuple(map(float, LAG["paleInk"])))
        self._set(prog, "u_dark", tuple(map(float, LAG["darkInk"])))
        self._set(prog, "u_switch", LAG["inkSwitch"])
        self._draw(self.p_ink, self.ink_fbo, self._out_size)
        return self.ink_fbo

    def delay(self):
        """The delay map now, in slices: float32 (delayH, delayW)."""
        with self.ctx:
            fbo = self.delay_maps[self._i][1]
            buf = fbo.read(components=1, dtype="f2", alignment=1)
        return np.frombuffer(buf, np.float16).astype(np.float32).reshape(
            LAG["delayH"], LAG["delayW"])

    def drips(self):
        """The chrome's drips now: float32 (lumaH, lumaW, 2), metal and metal
        times its age (s)."""
        with self.ctx:
            fbo = self.drip_maps[self._di][1]
            buf = fbo.read(components=2, dtype="f2", alignment=1)
        return np.frombuffer(buf, np.float16).astype(np.float32).reshape(
            LAG["lumaH"], LAG["lumaW"], 2)

    def reset(self):
        """Forget the past: history, flow, the delay map and the drips."""
        with self.ctx:
            for _t, fbo in self.delay_maps:
                fbo.clear(0.0, 0.0, 0.0, 0.0)
            self.hist.reset()
            self.flow.reset()
            self._clear_drips()
        if self.web is not None:
            self.web.reset()
        if self.garden is not None:
            self.garden.reset()
        self.activity = 0.0
        self.keep, self.offset = 1.0, 0.0

    def release(self):
        """Free everything, the context last. Safe to call twice."""
        for unit in (self.hist, self.flow):
            if unit is not None:
                try:
                    unit.release()
                except Exception:                       # noqa: BLE001
                    pass
        self.hist = self.flow = None
        ctx, self.ctx = self.ctx, None
        if ctx is None:
            return
        built = self._built + [o for o in (self.cam, self.out_fbo, self.out_tex,
                                           self.ink_fbo, self.ink_tex)
                               if o is not None]
        self._built, self.cam, self.out_fbo, self.out_tex = [], None, None, None
        self.ink_fbo = self.ink_tex = None
        try:
            with ctx:
                for obj in reversed(built):
                    obj.release()
            ctx.release()
        except Exception:                               # noqa: BLE001
            pass
