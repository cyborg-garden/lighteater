"""Lag: every pixel looks a different distance into the past.

A still body is live and sharp. Whatever moves arrives late, and the older
a part of the picture, the more it turns to a dim, cool monochrome, so the
past reads at a glance. Spread pulls the colours apart in time: red looks a
little further back than green, and green than blue. Stillness brings each
part back to now. With Hands on, an open palm is a window onto the past and
a pinch closes it.

Three layers draw over the picture, each its own toggle: Lines (contour
and draped lines over the picture read as terrain, reaching out from what
moves along vein-like paths), Web (small brackets on the moving parts with
tiny ids, joined by thin lines that fade in and out) and Chrome (the late
copies of a body are poured as liquid metal; hold still and you come back
to flesh). Each eases in and out, and none draws at Depth 0.

How it differs from the two time effects that already exist: Circuit
Bender's long exposure and the web page's Echo BLEND frames together (a
smear). Lag shows each pixel one moment, so a late limb is a whole limb,
only somewhere else. Two moments mix only in a short step between stored
frames. The past is stored at 960 x 540, so a late limb is a little softer
than a live one; the still room keeps the live detail.

The engine is `dtouch.lag_gl.LagGL` (GPU, its own context, built in start()
and freed in stop()); the numbers are in `dtouch.lag.LAG`. Without a GPU the
mode shows the camera and says why.

ASCII text only in panel strings (Hershey fonts render non-ASCII as '?').
"""
from __future__ import annotations

import cv2
import numpy as np

from .. import hands as _hands
from ..hud import AMBER
from ..lag import LAG, LAYERS, SHAPES, ema, step_prism
from ..overlay_ui import RES_OPTIONS
from ..panelspec import Cycle, PresetList, Section, Slider, Toggle

# Lag violet: clear of Physarum's amber, Dither's magenta, Bender's cyan,
# Particles' green and AUTO's gold. BGR (255, 110, 150) = RGB (150, 110, 255).
ACCENT = (255, 110, 150)

# The mode's perform keys. Each changes the whole picture's timing, so each
# takes the shared flash budget (not in FREE_COMMANDS) and hands control
# back from AUTO inside this mode (`release_keys`).
COMMAND_KEYS = {"lag.shape": "h", "lag.flip": "f"}

DEPTH_HELP = ("How far back a moving part looks, at most (0 to 2 s). "
              "Fast moves reach it, slow ones lag less.")
SPREAD_HELP = ("Pulls the colours apart in time: red looks further back "
               "than green, green than blue. 0 gives clean late copies.")
SHAPE_HELP = ("smooth: the moving limb lags. tiles: a moving body breaks "
              "into blocks of different moments. rows: into strips (H).")
FLIP_HELP = ("While you move, the room sinks into a dim, cool past and you "
             "stay live in full colour (F).")
LINES_HELP = ("Contour lines and draped lines over the picture, as if it were "
              "terrain. They reach out from what moves, then fade.")
WEB_HELP = ("Small brackets on the moving parts, each with an id, joined by "
            "thin lines that fade in and out.")
CHROME_HELP = ("Move and your late copies pour as liquid chrome. Hold "
               "still and you come back to flesh.")


def _depth_on(s):
    return float(getattr(s, "lg_depth", LagMode.DEFAULTS["depth"])) > 0.0


class LagMode:
    """Per-pixel time lag as a shell plugin (Mode protocol, DESIGN.md §2.2)."""

    id = "lag"
    title = "Lag"
    key = "t"                    # t for time: l is Bender's long exposure
    accent = ACCENT
    accepts_still = False
    blurb = "you arrive late\nwhere you move"
    release_keys = "".join(COMMAND_KEYS.values())

    # Built-in looks, most playable first. The first is where the mode lands
    # and the panic target: a normal picture where a moving body breaks into
    # blocks of different moments, the older ones dim and cool.
    # The first four draw no layer; then one look per layer, and all three.
    BUILTIN = {
        "time tiles": dict(depth=1.4, prism=0.2, shape="tiles", flip=False,
                           lines=False, web=False, chrome=False),
        "late self": dict(depth=1.4, prism=0.15, shape="smooth", flip=False,
                          lines=False, web=False, chrome=False),
        "only now": dict(depth=1.0, prism=0.15, shape="smooth", flip=True,
                         lines=False, web=False, chrome=False),
        "slit rows": dict(depth=1.2, prism=0.5, shape="rows", flip=False,
                          lines=False, web=False, chrome=False),
        "contour lines": dict(depth=1.4, prism=0.15, shape="smooth", flip=False,
                              lines=True, web=False, chrome=False),
        "tracking web": dict(depth=1.4, prism=0.15, shape="smooth", flip=False,
                             lines=False, web=True, chrome=False),
        "liquid chrome": dict(depth=1.4, prism=0.0, shape="smooth", flip=False,
                          lines=False, web=False, chrome=True),
        "all layers": dict(depth=1.4, prism=0.15, shape="smooth", flip=False,
                           lines=True, web=True, chrome=True),
    }
    DEFAULTS = dict(BUILTIN["time tiles"])

    _UI_DEFAULTS = dict(lg_depth=DEFAULTS["depth"], lg_prism=DEFAULTS["prism"],
                        lg_shape_idx=SHAPES.index(DEFAULTS["shape"]),
                        lg_flip=DEFAULTS["flip"], lg_lines=DEFAULTS["lines"],
                        lg_web=DEFAULTS["web"], lg_chrome=DEFAULTS["chrome"])

    def __init__(self):
        self.host = None
        self.engine = None           # "gl", or None without a GPU
        self.gl = None
        self._reset()

    def _reset(self):
        self.prism = None            # the effective prism (slewed toward the knob)
        self.bass = 0.0
        self.frames = 0

    # ----- lifecycle -----
    def start(self, host):
        self.host = host
        self._reset()
        from ..lag_gl import LagGL, LagGLUnavailable
        try:
            self.gl = LagGL()
            self.engine = "gl"
        except LagGLUnavailable:
            self.gl, self.engine = None, None
            self._toast("lag needs the GPU - showing the camera")

    def stop(self):
        """Idempotent (DESIGN.md §2.2)."""
        if self.gl is not None:
            self.gl.release()
            self.gl = None
        self.engine = None

    def on_resize(self, w, h):
        pass                         # the output target follows host.res per step

    def _toast(self, text):
        hud = getattr(self.host, "hud", None) if self.host is not None else None
        if hud is not None:
            hud.toasts.flash(text, AMBER)

    # ----- ui plumbing -----
    def configure_ui(self, ui):
        for k, v in self._UI_DEFAULTS.items():
            if not hasattr(ui, k):
                setattr(ui, k, v)

    def _ui(self, attr, default):
        ui = self.host.ui if self.host is not None else None
        return getattr(ui, attr, default) if ui is not None else default

    def depth(self):
        return min(max(float(self._ui("lg_depth", self.DEFAULTS["depth"])), 0.0),
                   LAG["depthMax"])

    def prism_knob(self):
        return min(max(float(self._ui("lg_prism", self.DEFAULTS["prism"])), 0.0), 1.0)

    def shape(self):
        idx = self._ui("lg_shape_idx", SHAPES.index(self.DEFAULTS["shape"]))
        return SHAPES[int(idx) % len(SHAPES)]

    def flip(self):
        return bool(self._ui("lg_flip", False))

    def layer(self, name):
        return bool(self._ui("lg_" + name, False))

    # ----- panel -----
    def panel_spec(self):
        return [
            Section("TEMPLATES", [PresetList()]),
            Section("SOURCE", [
                Cycle("output", "res_idx", [n for n, _, _ in RES_OPTIONS],
                      key="res", save=False, nudge=False),
                Toggle("Mirror", "mirror", on_text="on", save=False),
            ]),
            Section("LAG", [
                Slider("Depth", "lg_depth", 0.0, LAG["depthMax"], fmt=".1f",
                       save_key="depth", status="{:.1f} s", hand="R",
                       tip=DEPTH_HELP),
                Slider("Spread", "lg_prism", 0.0, 1.0, save_key="prism",
                       hand="L", show_when=_depth_on, tip=SPREAD_HELP),
                Cycle("shape", "lg_shape_idx", list(SHAPES), save_key="shape",
                      status=str, show_when=_depth_on, tip=SHAPE_HELP),
                Toggle("Flip", "lg_flip", on_text="on", save_key="flip",
                       apply="reset", show_when=_depth_on, tip=FLIP_HELP),
            ]),
            Section("LAYERS", [
                Toggle("Lines", "lg_lines", on_text="on", save_key="lines",
                       apply="reset", show_when=_depth_on, tip=LINES_HELP),
                Toggle("Web", "lg_web", on_text="on", save_key="web",
                       apply="reset", show_when=_depth_on, tip=WEB_HELP),
                Toggle("Chrome", "lg_chrome", on_text="on", save_key="chrome",
                       apply="reset", show_when=_depth_on, tip=CHROME_HELP),
            ]),
        ]

    def commands(self):
        """H steps the shape, F flips which parts lag."""
        from ..commands import Command
        ui, toasts = self.host.ui, self.host.hud.toasts

        def _shape():
            ui.lg_shape_idx = (int(getattr(ui, "lg_shape_idx", 0)) + 1) % len(SHAPES)
            toasts.flash("SHAPE " + SHAPES[ui.lg_shape_idx].upper())

        def _flip():
            ui.lg_flip = not bool(getattr(ui, "lg_flip", False))
            toasts.flash("FLIP ON" if ui.lg_flip else "flip off")

        return {
            "lag.shape": Command("lag.shape", "Lag shape", COMMAND_KEYS["lag.shape"], _shape),
            "lag.flip": Command("lag.flip", "Flip: still parts lag",
                                COMMAND_KEYS["lag.flip"], _flip),
        }

    def safe_look(self):
        return "time tiles"

    def status_tail(self, cam_name):
        tail = f"cam {cam_name[:16]}"
        return tail if self.engine == "gl" else "no gpu  " + tail

    # ----- per frame -----
    def params(self, audio_levels, dt):
        """What the engine draws with this frame: the knobs, the prism
        slewed (dtouch.lag.step_prism), depth nudged by the bass."""
        want = self.prism_knob()
        self.prism = want if self.prism is None else step_prism(self.prism, want)
        bass = 0.0
        if audio_levels is not None:
            bass = float(audio_levels.get("bass", 0.0)) * float(self._ui("sens", 1.0))
        self.bass = ema(self.bass, bass, dt, LAG["bassTau"])
        depth = min(self.depth() * (1.0 + LAG["bassGain"] * self.bass), LAG["depthMax"])
        return dict(res=tuple(self.host.res), depth=depth, prism=self.prism,
                    shape=self.shape(), flip=self.flip(),
                    hands=_hands.of(self.host), seed=float(self.frames),
                    **{k: self.layer(k) for k in LAYERS})

    def step(self, frame_bgr, audio_levels, dt):
        p = self.params(audio_levels, dt)
        self.frames += 1
        if self.gl is None:
            w, h = p["res"]
            return cv2.cvtColor(cv2.resize(frame_bgr, (w, h)), cv2.COLOR_BGR2RGB)
        return np.ascontiguousarray(self.gl.render(frame_bgr, p, dt))
