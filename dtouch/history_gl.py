"""Frame history on the GPU: the atlas, the write, and the uniforms.

The desktop host of the browser-shared unit in `dtouch/shaders/history/`
(README there). A mode that wants to look into the past builds one
`HistoryGL` on its OWN moderngl context, pushes its camera texture once per
frame, and compiles its fragment shaders through `with_history()` so they
can call `hist(uv, age)`:

    self.hist = HistoryGL(ctx)                        # in start(), 16.6 MB
    prog = ctx.program(vertex_shader=..., fragment_shader=with_history(body))
    ...
    self.hist.push(camera_tex, dt)                    # every frame, in step()
    self.hist.bind(prog, 4)                           # after push, before drawing
    self.hist.release()                               # in stop()

The layout and the ring arithmetic are in `dtouch.history` (no GL).
"""
from __future__ import annotations

import os

from .history import HistoryRing, layout, tile_rect, write_taps

SHADERS_ROOT = os.path.join(os.path.dirname(__file__), "shaders")
HISTORY_DIR = os.path.join(SHADERS_ROOT, "history")
GLSL_VERSION_LINE = "#version 330 core\n"

# What history.glsl declares and bind() sets, in the file's order.
UNIFORMS = ("u_hist", "u_histGrid", "u_histTile", "u_histHead")


def _read(name):
    with open(os.path.join(HISTORY_DIR, name), "r", encoding="utf-8") as fh:
        return fh.read()


def history_source(*names, version_line=GLSL_VERSION_LINE):
    """The unit's files concatenated behind the version line, each under its
    own `#line 1` so compile errors keep file-true line numbers."""
    return version_line + "".join("#line 1\n" + _read(n) for n in names)


def history_glsl():
    """The text of history.glsl: the uniforms, histSlice() and hist()."""
    return _read("history.glsl")


def with_history(body, version_line=GLSL_VERSION_LINE):
    """A fragment shader that can call hist(): the version line, history.glsl,
    then `body` (a shared file's text, with no #version of its own), each
    under its own `#line 1`."""
    return version_line + "#line 1\n" + history_glsl() + "#line 1\n" + body


class HistoryGL:
    """The atlas and its write pass on an existing moderngl context.

    Build it inside the consuming mode's context and release it in the
    mode's stop(). `tier` names a row of dtouch.history.HISTORY. Every
    method that issues GL binds the context itself.

    push(src, dt)   once per frame: writes `src` into the head tile on every
                    stride-th call (and into every tile on the first); a
                    write takes texture unit 0, so bind textures after it
    bind(prog, n)   binds the atlas to texture unit n and sets the helper's
                    uniforms on a program built with with_history()
    reset()         forget the stored frames; the next push refills
    release()       free the GL objects (safe to call twice)

    head, phase, slice_s and age_of() are the ring's (HistoryRing).
    """

    def __init__(self, ctx, tier="full"):
        import moderngl
        lay = layout(tier)                      # KeyError before any GL
        self._gl = moderngl
        self.ctx = ctx
        self.tier = tier
        self.ring = HistoryRing(tier)
        self.slices, self.stride = lay["slices"], lay["stride"]
        self.grid = (lay["cols"], lay["rows"])
        self.tile = (lay["tile_w"], lay["tile_h"])
        self.size = (lay["atlas_w"], lay["atlas_h"])
        self.nbytes = lay["bytes"]
        self.tex = self.fbo = self.prog = self.vao = None
        try:
            with ctx:
                self.tex = ctx.texture(self.size, 4, dtype="f1")
                self.tex.filter = (moderngl.LINEAR, moderngl.LINEAR)
                self.tex.repeat_x = self.tex.repeat_y = False
                self.fbo = ctx.framebuffer(color_attachments=[self.tex])
                self.fbo.clear(0.0, 0.0, 0.0, 0.0)
                self.prog = ctx.program(
                    vertex_shader=history_source("quad.vert"),
                    fragment_shader=history_source("write.frag"))
                self.vao = ctx.vertex_array(self.prog, [])
        except Exception:
            self.release()
            raise

    # ----- the ring, read through -----
    @property
    def head(self):
        return self.ring.head

    @property
    def phase(self):
        return self.ring.phase

    @property
    def slice_s(self):
        return self.ring.slice_s

    def age_of(self, seconds):
        return self.ring.age_of(seconds)

    # ----- GL -----
    def push(self, src, dt=None):
        """Call once per frame with the texture to remember (the camera, or
        a mode's own output) and the frame time. True when this frame was
        written. If the write raises, the ring has not moved and the next
        push writes in its place.

        A write changes GL state and leaves it: blending off, the atlas's
        framebuffer bound, and `src` bound on texture unit 0. After push(),
        bind the mode's own target, re-enable blending, and bind textures
        (bind() included): one the mode had on unit 0 is no longer there.

        The write is one triangle drawn with the context's culling and
        polygon mode. Back-face culling is fine. Front-face culling,
        wireframe or RASTERIZER_DISCARD lose the write, and push() still
        returns True."""
        ring = self.ring
        if ring.due:
            # the ring moves on only once the write is drawn, so a push that
            # raises is owed again: the next one writes the same tile
            gl = self._gl
            tw, th = self.tile
            with self.ctx:
                self.ctx.disable(gl.BLEND)
                src.use(0)
                self.prog["u_src"].value = 0
                (nx, dx), (ny, dy) = write_taps(src.width, tw), write_taps(src.height, th)
                self.prog["u_taps"].value = (float(nx), float(ny))
                self.prog["u_tapStep"].value = (dx, dy)
                self.fbo.use()
                self.fbo.scissor = None
                for i in (range(self.slices) if ring.writes == 0 else (ring.head,)):
                    self.fbo.viewport = tile_rect(i, self.tier)
                    self.vao.render(gl.TRIANGLES, vertices=3)
        return ring.tick(dt)

    def bind(self, prog, unit):
        """Bind the atlas to texture unit `unit` and set the uniforms
        history.glsl declares on `prog`. One the compiler dropped (a shader
        that never calls hist) is skipped."""
        values = (unit, tuple(map(float, self.grid)), tuple(map(float, self.tile)),
                  float(self.ring.head))
        with self.ctx:
            self.tex.use(unit)
            for name, value in zip(UNIFORMS, values):
                if name in prog:
                    prog[name].value = value

    def reset(self):
        """Forget what is stored (a new camera, a still swapped in). The
        next push fills every slice with its frame."""
        self.ring.reset()

    def release(self):
        """Free the atlas, its framebuffer and the write program, with the
        history's own context bound. Safe to call twice, and after the
        context itself is gone (its objects went with it)."""
        objs = [getattr(self, n, None) for n in ("vao", "prog", "fbo", "tex")]
        self.vao = self.prog = self.fbo = self.tex = None
        if not any(o is not None for o in objs):
            return
        try:
            with self.ctx:
                for obj in objs:
                    if obj is not None:
                        obj.release()
        except Exception:                       # noqa: BLE001
            pass
