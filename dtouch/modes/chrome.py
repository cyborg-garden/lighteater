"""Chrome: the performer poured as liquid metal (DESIGN.md §2.2).

The metal exists only where the matte finds the performer. Moving sends
ripples through it and drags it the way they travel; what they leave behind
runs and fades; holding still lets it settle into a chrome cast of them.
The fold mirrors the metal about the performer's centroid, so the seam
follows them. An empty room is black.

Grow lets the metal reach out of the body as spines and tendrils that
breathe and crawl while the performer holds still, surge and sweep when
they move, reach further the longer they stay, and draw back once they
leave. Melt shapes them: tight metal grows straight spines, runny metal
curling tendrils that hang down.

Five knobs: Melt (tight skin to runny metal), Sheen (black chrome to oil
slick), Grow (none to far-reaching spines), Fold (off / 2 / 4) and Void
(how much is black), plus the Metal palette. Bass loosens the metal and
pushes the growth further, treble drifts the film.

The engine is the shared GLSL unit in dtouch/shaders/chrome/, run by
dtouch.chrome_gl on the mode's own context; the tables and the per-frame CPU
maths are dtouch.chrome. There is no CPU fallback: without a GPU start()
raises, so a switch into Chrome toasts and stays where it was, and a boot
straight into Chrome fails (the shell's rule for any mode that cannot start).
"""
from __future__ import annotations

import os

import cv2
import numpy as np

from .. import chrome as C
from ..chrome_gl import ChromeGL, ChromeGLUnavailable
from ..hands_knobs import tag_hands
from ..hud import AMBER
from ..matte import (AutoMatte, MatteUnavailable, MotionMatte, make_matte,
                      person_model_path, select_matte)
from ..overlay_ui import RES_OPTIONS
from ..panelspec import Cycle, PresetList, Section, Slider

MATTE_W, MATTE_H = 416, 234
# the person matte reads a small, far performer much better from a bigger
# frame (a full body in a studio at 416 wide picked up the floor)
PERSON_W, PERSON_H = 640, 360
MATTES = ["auto", "person", "motion", "luma", "hands"]
ACCENT = (225, 215, 200)          # BGR: a cool silver


# said when Chrome lands on auto because the person model is not on disk
NO_PERSON_HINT = "chrome: no person matte here, using auto (SOURCE > matte > person)"


def default_matte():
    """`person` when it can be built with no download (mediapipe importable
    and the model already on disk), else `auto`."""
    if os.path.exists(person_model_path()):
        try:
            import mediapipe  # noqa: F401
            return "person"
        except Exception:                               # noqa: BLE001
            pass
    return "auto"


def _look_cfg(look):
    return dict(look)


class ChromeMode:
    """Liquid chrome as a shell plugin (Mode protocol)."""

    id = "chrome"
    title = "Chrome"
    key = "u"                     # c is Circuit Bender's copy key; u is free
    # the commands as data, name -> (key, help); see ParticlesMode.COMMAND_HELP
    COMMAND_HELP = {"chrome.fold": ("y", "Fold off/2/4")}
    accent = ACCENT
    accepts_still = False
    blurb = "your body poured\nas liquid metal"
    mattes = list(MATTES)

    BUILTIN = {name: _look_cfg(v) for name, v in C.LOOKS.items()}
    DEFAULTS = _look_cfg(C.LOOKS[C.SAFE_LOOK])

    _UI_DEFAULTS = dict(
        cr_melt=C.LOOKS[C.SAFE_LOOK]["melt"],
        cr_sheen=C.LOOKS[C.SAFE_LOOK]["sheen"],
        cr_void=C.LOOKS[C.SAFE_LOOK]["void"],
        cr_grow=C.LOOKS[C.SAFE_LOOK]["grow"],
        cr_fold_idx=C.FOLD_LABELS.index(C.LOOKS[C.SAFE_LOOK]["fold"]),
        cr_metal_idx=C.METAL_NAMES.index(C.LOOKS[C.SAFE_LOOK]["metal"]),
    )

    def __init__(self, matte=None):
        self._defaulted = matte is None
        self.matte_kind = matte if matte is not None else default_matte()
        # the matte this instance starts on, so describe names it as the default
        self._UI_DEFAULTS = dict(ChromeMode._UI_DEFAULTS, cr_matte_idx=(
            MATTES.index(self.matte_kind) if self.matte_kind in MATTES else 0))
        self.host = None
        self.gl = None
        self.mat = None
        self._reset()

    def _reset(self):
        self.t = 0.0
        self.film = 0.0
        self.expo = 1.0
        self.seam = (0.5, 0.5)
        self.fold_w = None            # (off, 2, 4) weights; None until the first frame
        self.bass = 0.0
        self.treble = 0.0
        self.src = None               # the eased body source (dtouch.chrome.smooth_source)
        self.arrived = None           # the metal poured so far (dtouch.chrome.pour_step)
        self.matte = None             # the eased matte (dtouch.chrome.steady_matte)
        self.seen = None              # where something moved lately (dtouch.chrome.presence_step)
        self.grown = 0.0              # how far the growth has reached (dtouch.chrome.grown_step)
        self.stir = 0.0               # how much the performer moves (dtouch.chrome.stir_step)
        self.drain = 0.0              # s the growth pass runs on after Grow goes to 0
        self.phase = 0.0              # the growth's breathing clock, cycles
        self.crawl = 0.0              # the growth's crawl clock, cycles

    # ----- lifecycle -----
    def start(self, host):
        self.host = host
        self._reset()
        try:
            self.mat = make_matte(self.matte_kind)
        except MatteUnavailable as e:
            host.hud.toasts.flash(str(e), AMBER)
            self.matte_kind = "auto"
            self.mat = make_matte(self.matte_kind)
        if self._defaulted and self.matte_kind != "person":
            host.hud.toasts.flash(NO_PERSON_HINT, AMBER)
        try:
            self.gl = ChromeGL(host.res)
        except ChromeGLUnavailable as e:
            self.mat = None
            raise RuntimeError("chrome needs a GPU: " + str(e)) from e

    def stop(self):
        """Release GL and the matte; idempotent."""
        if self.gl is not None:
            self.gl.release()
            self.gl = None
        self.mat = None

    @property
    def flow(self):
        """The mode's flow unit, for the shell's flow debug strip."""
        return self.gl.flow if self.gl is not None else None

    def on_resize(self, w, h):
        if self.gl is not None:
            self.gl.resize(w, h)

    # ----- ui -----
    def configure_ui(self, ui):
        for k, v in self._UI_DEFAULTS.items():
            if not hasattr(ui, k):
                setattr(ui, k, v)
        if not hasattr(ui, "cr_matte_idx"):
            ui.cr_matte_idx = MATTES.index(self.matte_kind) \
                if self.matte_kind in MATTES else 0

    def _ui(self, attr, default=None):
        ui = self.host.ui if self.host is not None else None
        if default is None:
            default = self._UI_DEFAULTS.get(attr)
        return getattr(ui, attr, default) if ui is not None else default

    def fold(self):
        return C.FOLDS[int(self._ui("cr_fold_idx")) % len(C.FOLDS)]

    def metal(self):
        return C.METAL_NAMES[int(self._ui("cr_metal_idx")) % len(C.METAL_NAMES)]

    def panel_spec(self):
        spec = [
            Section("TEMPLATES", [PresetList()]),
            Section("SOURCE", [
                Cycle("output", "res_idx", [n for n, _, _ in RES_OPTIONS],
                      key="res", save=False, nudge=False),
                Cycle("matte", "cr_matte_idx", list(MATTES), save=False,
                      status=str,
                      tip="What counts as the performer. The metal exists "
                          "only there."),
            ]),
            Section("METAL", [
                Slider("Melt", "cr_melt", 0.0, 1.0, save_key="melt",
                       status="melt {:.2f}",
                       tip="Tight skin to runny metal: how far what you "
                           "leave behind runs and how long it stays."),
                Slider("Sheen", "cr_sheen", 0.0, 1.0, save_key="sheen",
                       tip="Black chrome to oil slick: the film's colour "
                           "on the slopes."),
                Slider("Grow", "cr_grow", 0.0, 1.0, save_key="grow",
                       status="grow {:.2f}",
                       tip="None to far-reaching: spines of metal grow out "
                           "of you, further the longer you stay. Melt makes "
                           "them straight or curling."),
                Cycle("fold", "cr_fold_idx", list(C.FOLD_LABELS),
                      save_key="fold", status=lambda v: "fold " + str(v),
                      tip="Mirror the metal about you: off, 2 or 4 ways (Y). "
                          "The seam follows you."),
                Slider("Void", "cr_void", 0.0, 1.0, save_key="void",
                       tip="How much is black: higher keeps only the "
                           "thickest metal."),
                Cycle("metal", "cr_metal_idx", list(C.METAL_NAMES),
                      save_key="metal",
                      tip="The chrome's colour and its film."),
            ]),
        ]
        return tag_hands(spec, L="cr_melt", R="cr_sheen")

    def commands(self):
        """Y steps the fold: off, 2, 4."""
        from ..commands import Command
        ui, toasts = self.host.ui, self.host.hud.toasts

        def _fold():
            ui.cr_fold_idx = (int(getattr(ui, "cr_fold_idx", 0)) + 1) % len(C.FOLDS)
            toasts.flash("FOLD " + C.FOLD_LABELS[ui.cr_fold_idx].upper())

        return {"chrome.fold": Command("chrome.fold", "Fold off/2/4", "y", _fold)}

    def safe_look(self):
        return C.SAFE_LOOK

    def status_tail(self, cam_name):
        return f"cam {cam_name[:16]}"

    # ----- per frame -----
    def _sync_matte(self):
        ui = self.host.ui if self.host is not None else None
        if ui is None or not hasattr(ui, "cr_matte_idx"):
            return
        want = MATTES[int(ui.cr_matte_idx) % len(MATTES)]
        if want != self.matte_kind:
            mat, self.matte_kind = select_matte(ui, "cr_matte_idx", MATTES,
                                                self.matte_kind,
                                                self.host.hud.toasts)
            if mat is not None:
                self.mat = mat

    def _camera_matte(self, small, dt):
        """The auto or motion matte, stricter than dtouch.matte's: saliency
        counts only near recent motion, and a frame where most of the
        picture moves at once (the lights) restarts the motion model rather
        than pouring metal over the room."""
        auto = isinstance(self.mat, AutoMatte)
        op = self.mat.motion if auto else self.mat
        motion = op.compute(small)
        if not op.warm:
            motion = np.zeros_like(motion)
        elif float(motion.mean()) > C.CHROME["room_change"]:
            op = MotionMatte()
            op.compute(small)
            if auto:
                self.mat.motion = op
            else:
                self.mat = op
            motion = np.zeros_like(motion)
        self.seen = C.presence_step(self.seen, motion, dt)
        if not auto:
            return motion
        return C.auto_matte(motion, self.mat.saliency.compute(small), self.seen)

    def _grow(self, mp, matte, dt, root):
        """The growth pass's uniforms this frame, or None while Grow is 0
        and the spines have drawn back.
        The spines root in the metal that has poured in (the host's
        estimate, `arrived`), so they come and go with it."""
        T = C.CHROME
        present = float(matte.mean()) > T["grow_presence"]
        self.grown = C.grown_step(self.grown, present, dt, self.stir)
        self.phase += T["grow_breath_hz"] * dt
        self.crawl += T["grow_crawl_hz"] * dt
        reach = C.grow_reach(self._ui("cr_grow"), self.grown, self.bass, self.stir)
        fall = T["grow_fall_per_s"]
        if reach > 0.0:
            self.drain = 1.0 / T["grow_drain_per_s"] + 0.2
            sd = C.signed_distance(self.arrived, 0.15)
            if self.gl.growing:
                keep = C.loose_keep(self.gl.grow_field(), sd)
            else:
                keep = np.ones((C.SD_H, C.SD_W), np.float32)
        else:
            # Grow turned to 0: the pass runs on, growing nothing, until the
            # spines have drawn back at their own rate, then stops
            self.drain -= dt
            if self.drain <= 0.0:
                return None
            sd = np.ones((C.SD_H, C.SD_W), np.float32)
            keep = sd
            fall = T["grow_drain_per_s"]
        gp = C.grow_params(mp["melt"])
        return dict(sd=sd, keep=keep,
                    height=T["grow_height"], sdMax=T["grow_sd_max"],
                    reach=reach, surge=T["grow_surge"], sweep=T["grow_sweep"],
                    curl=gp["curl"], droop=gp["droop"], width=gp["width"], rest=gp["rest"],
                    cell=T["grow_cell"],
                    breath=T["grow_breath"], phase=self.phase, crawl=self.crawl,
                    root=root, ragged=T["grow_ragged"],
                    sprout=T["grow_sprout"],
                    rise=T["grow_rise_per_s"] * dt, fall=fall * dt)

    def step(self, frame_bgr, audio_levels, dt):
        T = C.CHROME
        self._sync_matte()
        dt = float(dt)
        self.t += dt
        sens = float(self._ui("sens", 1.0))
        if audio_levels is not None:
            self.bass = float(audio_levels.get("bass", 0.0)) * sens
            self.treble = float(audio_levels.get("treble", 0.0)) * sens
        else:
            self.bass = self.treble = 0.0

        small = cv2.resize(frame_bgr, (MATTE_W, MATTE_H), interpolation=cv2.INTER_AREA)
        if self.matte_kind == "person":
            big = cv2.resize(frame_bgr, (PERSON_W, PERSON_H), interpolation=cv2.INTER_AREA)
            matte = np.asarray(self.mat.compute(big), np.float32)
        elif isinstance(self.mat, (AutoMatte, MotionMatte)):
            matte = self._camera_matte(small, dt)
        else:
            matte = np.asarray(self.mat.compute(small), np.float32)
        if matte.ndim == 3:                  # the person matte is (h, w, 1)
            matte = matte[..., 0]
        if matte.shape != (MATTE_H, MATTE_W):
            matte = cv2.resize(matte, (MATTE_W, MATTE_H), interpolation=cv2.INTER_AREA)
        matte = C.steady_matte(self.matte, np.clip(matte, 0.0, 1.0), dt)
        self.stir = C.stir_step(self.stir, self.matte, matte, dt)
        self.matte = matte
        luma = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0

        mp = C.melt_params(self._ui("cr_melt"), self.bass)
        src = C.smooth_source(self.src, C.body_source(luma, matte, mp["blur"]), dt)
        self.src = src
        self.arrived, rise = C.pour_step(self.arrived, src, C.per_step(mp["keep"], dt), dt)
        self.seam = C.seam_step(self.seam, C.matte_centroid(matte[::4, ::4]), dt)
        fold = self.fold()
        if self.fold_w is None:
            self.fold_w = tuple(1.0 if f == fold else 0.0 for f in C.FOLDS)
        self.fold_w = C.fold_weights_step(self.fold_w, fold, dt)
        self.film += (T["film_hz"] + T["treble_film"] * self.treble) * dt

        n, step_s = C.substeps(dt)
        sim = dict(keep=C.per_step(mp["keep"], step_s),
                   rise=rise * step_s,
                   slide=mp["slide"] * step_s * 30.0,
                   drag=mp["drag"],
                   c2=T["wave_c2"],
                   waveKeep=C.per_step(T["wave_keep"], step_s),
                   push=T["wave_push"] * step_s,
                   spring=T["wave_spring"],
                   deadband=T["wave_deadband"],
                   creaseR=3.0 + 3.0 * mp["melt"])
        metal = C.METALS[self.metal()]
        v = float(self._ui("cr_void"))
        shade = dict(seam=self.seam, foldW=self.fold_w,
                     crease=mp["crease"], ripple=1.0,
                     relief=T["relief"],
                     void=C.lerp(T["void_lo"], T["void_hi"], v),
                     voidSoft=T["void_soft"],
                     sheen=float(self._ui("cr_sheen")),
                     tint=metal["tint"], filmA=metal["film_a"],
                     filmB=metal["film_b"], rainbow=metal["rainbow"],
                     room=metal["room"],
                     drift=T["drift_hz"] * self.t, film=self.film,
                     expo=self.expo)
        grow = self._grow(mp, matte, dt, shade["void"])
        out = self.gl.step(src, small, matte, dt, (n, step_s), sim, shade, grow)
        self.expo = C.expo_step(self.expo, C.lit_mean(out), dt)
        return out
