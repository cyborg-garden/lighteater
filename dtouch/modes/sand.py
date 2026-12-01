"""Sand: grains on a vibrating plate, played by the body and the sound.

Hold still and sand slides in until you appear in it; move and you scatter
yourself, and your motion (or the music, with Sound react on) rings the
plate so the loose sand runs off the shaking parts and settles on the
still ones: a Chladni figure around you. The music's pitch picks most of
the figure and your motion the rest; the loudness sets how sharp the
lines are. A silent, empty room has
no plate and nothing moves.

The engine is dtouch.sand (numpy, no GL), fed by the shared flow unit
(dtouch.flow: where the picture moves and where it holds still) and the
mode's matte. When the light is too dim for the person matte to see the
performer while the picture still moves, Sand follows a motion matte
until the person matte sees a body again, and says so once. Optional hands: a pinch carries a pile, an open palm sweeps a
clearing.

Knobs: Ring (the plate's pull against the body's), Grain (grain size in
pixels, 1 fine sand to 8 coarse gravel),
Plate (a square plate's classic figures, or a round plate's rings and
spokes), Paper (white sand on black, or black sand on paper) and Fold
(off, 2 or 4, the source half on the performer's side). K flips the paper and Y steps the
fold; both take the shared flash budget, and the paper itself flips at most
once per half second and fades over 0.3 s, never a cut.

ASCII text only in panel strings (Hershey fonts render non-ASCII as '?').
"""
from __future__ import annotations

import cv2
import numpy as np

from .. import alive
from .. import hands as _hands
from .. import sand as S
from ..flow import FlowField
from ..hud import AMBER
from ..matte import (MatteUnavailable, MotionMatte, make_matte, person_ready,
                     select_matte)
from ..overlay_ui import RES_OPTIONS
from ..panelspec import Cycle, Param, PresetList, Section, Slider, Toggle

# Pale sand, BGR: clear of Physarum's amber, Dither's magenta, Bender's cyan
# and Particles' green.
ACCENT = (170, 218, 240)

MATTES = ["person", "motion", "auto", "luma", "hands"]
MATTE_W, MATTE_H = 416, 234      # the shared matte size (modes/particles.py)

FOLDS = ["off", "2", "4"]
PLATES = list(S.PLATES)
FOLD_N = {"off": 0, "2": 2, "4": 4}

# Sand colours (RGB, grain on ground). A look names one by its index in
# TINT_NAMES: a look's undrawn values are numbers (panelspec.apply_look).
# No built-in look uses gold now; it keeps its place so a saved look that
# names ochre (or gold) by index still gets the same colour.
TINTS = {
    "white": dict(ink=(236, 232, 222), ground=(6, 6, 8)),
    "gold": dict(ink=(242, 196, 112), ground=(10, 7, 4)),
    "ochre": dict(ink=(226, 150, 82), ground=(12, 8, 6)),
}
TINT_NAMES = list(TINTS)


def tint_index(name):
    """A tint's value in a look."""
    return float(TINT_NAMES.index(name))


PAPER_INK = (24, 20, 22)
PAPER_GROUND = (236, 230, 214)

COMMAND_KEYS = {"sand.paper": "k", "sand.fold": "y"}

# Too dark for the person matte: it has lost the performer (under DARK_AREA
# of the frame) while the picture still moves (mean flow energy over
# DARK_MOVE) for DARK_HOLD s, so Sand follows motion until the person matte
# sees a body again (over LIT_AREA for DARK_HOLD s).
DARK_AREA = 0.004
LIT_AREA = 0.01
DARK_MOVE = 0.005
DARK_HOLD = 0.7
DARK_HINT = "too dark for the person matte: following motion"

# The person matte's confidence jumps along the body's edge from frame to
# frame under sensor noise. Sand reads a steadied copy: it follows a change
# past STEADY_BAND over STEADY_FAST s, and the rest of the way over
# STEADY_SLOW s, so a flicker barely moves it and a real step lands fully.
STEADY_BAND = 0.2
STEADY_FAST = 0.1
STEADY_SLOW = 2.0


# said when Sand lands on auto because the person model is not on disk
NO_PERSON_HINT = "sand: no person matte here, using auto (SOURCE > matte > person)"


class SandMode:
    """Sand on a vibrating plate as a shell plugin (Mode protocol)."""

    id = "sand"
    title = "Sand"
    key = "n"                    # s is Save; n is bound in no mode
    accent = ACCENT
    accepts_still = False
    blurb = "sand on a\nringing plate"
    release_keys = "".join(COMMAND_KEYS.values())
    # the commands as data, name -> (key, help); see ParticlesMode.COMMAND_HELP
    COMMAND_HELP = {"sand.paper": (COMMAND_KEYS["sand.paper"], "Paper"),
                    "sand.fold": (COMMAND_KEYS["sand.fold"], "Mirror fold 2/4")}
    mattes = list(MATTES)

    # Built-in looks, most playable first. "white sand" is the landing and
    # the panic target.
    BUILTIN = {
        "white sand": dict(ring=0.6, grain=1.0, paper=False, fold="off",
                           tint=tint_index("white"), plate="square"),
        "paper": dict(ring=0.5, grain=1.0, paper=True, fold="off",
                      tint=tint_index("white"), plate="square"),
        "round plate": dict(ring=0.7, grain=1.0, paper=False, fold="off",
                            tint=tint_index("white"), plate="round"),
        "dune": dict(ring=0.4, grain=4.5, paper=False, fold="off",
                     tint=tint_index("ochre"), plate="square"),
    }
    DEFAULTS = dict(BUILTIN["white sand"])

    _UI_DEFAULTS = dict(sd_ring=0.6, sd_grain=1.0, sd_paper=False,
                        sd_fold_idx=0, sd_tint=tint_index("white"),
                        sd_plate_idx=0)

    def __init__(self, matte=None, grid=S.SAND["grid"]):
        # left unset, Sand finds the performer with the person matte when it
        # can be built with no download, else on auto (and says so on start)
        self._defaulted = matte is None
        if matte is None:
            matte = "person" if person_ready() else "auto"
        self.matte_kind = matte
        # the matte this instance starts on, so describe names it as the default
        self._UI_DEFAULTS = dict(SandMode._UI_DEFAULTS, sd_matte_idx=(
            MATTES.index(matte) if matte in MATTES else 0))
        self.grid = tuple(grid)
        self.host = None
        self.mat = None
        self.flow = None
        self.sand = None
        self._reset_clocks()

    def _reset_clocks(self):
        self.t = 0.0
        self.paper_amt = 0.0          # what the paper shows, 0..1
        self.paper_on = False         # the side the paper is fading toward
        self.paper_at = None          # when it last flipped (mode time)
        self.fold_state = (-1.0, -1.0, 0.0, None)
        self.fold_shown = 0
        self.level = 0.0              # how hard the performer moves, 0..1
        self.dark = False             # following motion: too dark for person
        self.dark_t = 0.0             # how long the switch's condition has held
        self.dark_said = False        # the hint shows once a run
        self.backup = None            # the motion matte behind the person one
        self.matte_area = 0.0         # the share of the frame the matte used covers
        self.steady = None            # the steadied person matte
        self.ladder = S.Ladder()      # which figure, with memory
        self.pitch = S.PitchRange()   # the music's pitch, against its range
        self.kick = S.Kick()          # the beats, from the loudness alone
        self.tick = 0                 # frames drawn: the dancing grains' clock

    # ----- lifecycle -----
    def start(self, host):
        self.host = host
        try:
            self.mat = make_matte(self.matte_kind)
        except MatteUnavailable as e:
            # no [person] extra here: say so and run on what moves
            if getattr(host, "hud", None) is not None:
                host.hud.toasts.flash(str(e), AMBER)
            self.matte_kind = "auto"
            self.mat = make_matte(self.matte_kind)
        if (self._defaulted and self.matte_kind != "person"
                and getattr(host, "hud", None) is not None):
            host.hud.toasts.flash(NO_PERSON_HINT, AMBER)
        self.flow = FlowField()
        self.sand = S.SandField(self.grid)
        self._reset_clocks()
        ui = getattr(host, "ui", None)
        if ui is not None and hasattr(ui, "sd_paper"):
            self.paper_on = bool(ui.sd_paper)
            self.paper_amt = 1.0 if self.paper_on else 0.0

    def stop(self):
        """Idempotent (DESIGN.md §2.2)."""
        if self.flow is not None:
            self.flow.release()
        self.flow = None
        self.sand = None
        self.mat = None

    def on_resize(self, w, h):
        pass                          # the grain canvas follows host.res per step

    # ----- ui plumbing -----
    def configure_ui(self, ui):
        for k, v in self._UI_DEFAULTS.items():
            if not hasattr(ui, k):
                setattr(ui, k, v)
        if not hasattr(ui, "sd_matte_idx"):
            ui.sd_matte_idx = (MATTES.index(self.matte_kind)
                               if self.matte_kind in MATTES else 0)

    def _ui(self, attr, default):
        ui = self.host.ui if self.host is not None else None
        return getattr(ui, attr, default) if ui is not None else default

    def fold(self):
        return FOLD_N[FOLDS[int(self._ui("sd_fold_idx", 0)) % len(FOLDS)]]

    def plate(self):
        return PLATES[int(self._ui("sd_plate_idx", 0)) % len(PLATES)]

    # ----- panel / commands -----
    def panel_spec(self):
        return [
            Section("TEMPLATES", [PresetList()]),
            Section("SOURCE", [
                Cycle("output", "res_idx", [n for n, _, _ in RES_OPTIONS],
                      key="res", save=False, nudge=False),
                Toggle("Mirror", "mirror", on_text="on", save=False),
                Cycle("matte", "sd_matte_idx", list(MATTES), save_key="matte",
                      status="matte {}",
                      tip="How the plate finds you: your whole body, only "
                          "what moves, or the brightest parts. Too dark for "
                          "person: Sand follows what moves."),
            ]),
            Section("SAND", [
                Slider("Ring", "sd_ring", 0.0, 1.0, save_key="ring",
                       status="ring {:.0%}", hand="R",
                       tip="The plate against the body. Low: sand runs to "
                           "you. High: your motion and the music draw a "
                           "figure around you."),
                Slider("Grain", "sd_grain", 1.0, S.GRAIN_MAX, save_key="grain",
                       hand="L",
                       tip="Grain size in pixels: 1 is fine sand, a grain "
                           "a pixel; 8 is coarse gravel."),
                Cycle("plate", "sd_plate_idx", list(PLATES), save_key="plate",
                      status="plate {}",
                      tip="The plate's shape: square rings the classic "
                          "figures, round rings rings and spokes."),
                Toggle("Paper", "sd_paper", save_key="paper", apply="reset",
                       tip="Black sand on paper (K). Fades, never cuts."),
                Cycle("fold", "sd_fold_idx", list(FOLDS), save_key="fold",
                      tip="Mirror fold (Y): 2 or 4. The half you stand in "
                          "is the one that shows."),
                Param("sd_tint", save_key="tint", lo=0.0,
                      hi=float(len(TINT_NAMES) - 1)),
            ]),
        ]

    def commands(self):
        """K paper, Y fold. Both change the whole picture, so both take the
        shared flash budget (not in FREE_COMMANDS)."""
        from ..commands import Command
        ui, toasts = self.host.ui, self.host.hud.toasts

        def _paper():
            ui.sd_paper = not bool(getattr(ui, "sd_paper", False))
            toasts.flash("PAPER" if ui.sd_paper else "paper off")

        def _fold():
            ui.sd_fold_idx = (int(getattr(ui, "sd_fold_idx", 0)) + 1) % len(FOLDS)
            label = FOLDS[ui.sd_fold_idx]
            toasts.flash("FOLD OFF" if label == "off" else "FOLD " + label)

        return {
            "sand.paper": Command("sand.paper", "Paper", COMMAND_KEYS["sand.paper"],
                                  _paper),
            "sand.fold": Command("sand.fold", "Mirror fold 2/4",
                                 COMMAND_KEYS["sand.fold"], _fold),
        }

    def safe_look(self):
        return "white sand"

    def look_applied(self, cfg):
        """A look that lands before the first frame is where the mode starts,
        not a flip: its paper shows at once. Later looks fade as K does."""
        if self.t == 0.0 and "paper" in cfg:
            self.paper_on = bool(cfg["paper"])
            self.paper_amt = 1.0 if self.paper_on else 0.0

    def status_tail(self, cam_name):
        return f"src {cam_name[:16]}"

    # ----- per-frame -----
    def _sound(self, audio, dt):
        """(drive, pitch, level) from the audio levels, or None: the drive
        is the level on a square-root curve, the pitch the audio's spectral
        centroid against the range it has used lately (S.PitchRange), or,
        from a source without one, the coarse centroid of the three bands
        (S.centroid)."""
        if audio is None:
            return None
        sens = float(self._ui("sens", 1.0))
        amp = float(np.clip(audio.get("amp", 0.0) * sens, 0.0, 1.0))
        if "centroid" in audio:
            pitch = self.pitch.step(audio["centroid"], amp, dt)
        else:
            bands = [float(np.clip(audio.get(k, 0.0), 0.0, 1.0))
                     for k in ("bass", "mid", "treble")]
            pitch = S.centroid(*bands)
        return amp ** 0.5, pitch, amp

    def _paper(self, dt):
        """What the paper shows this frame. The shown side follows the
        toggle at most once per SAND["paper_gap"] s; each flip fades."""
        want = bool(self._ui("sd_paper", False))
        if want != self.paper_on and (
                self.paper_at is None
                or self.t - self.paper_at >= S.SAND["paper_gap"]):
            self.paper_on, self.paper_at = want, self.t
        self.paper_amt = S.paper_step(self.paper_amt, self.paper_on, dt)
        return self.paper_amt

    def _fold_side(self, m, fold):
        """The fold's source half: the side the matte's lit centroid is on
        (dtouch.alive.fold_side: hysteresis, and a hold after each move)."""
        if fold == 0:
            self.fold_shown = 0
            return (self.fold_state[0], self.fold_state[1])
        tot = float(m.sum())
        if tot > 1e-3:
            h, w = m.shape
            cx = float((m.sum(axis=0) * (np.arange(w) + 0.5)).sum()) / (tot * w)
            cy = float((m.sum(axis=1) * (np.arange(h) + 0.5)).sum()) / (tot * h)
        else:
            cx = cy = 0.5
        aspect = self.host.res[0] / float(self.host.res[1])
        if fold != self.fold_shown:
            self.fold_state = alive.fold_snap(self.fold_state, cx, cy, aspect,
                                              self.t, fold)
            self.fold_shown = fold
        else:
            self.fold_state = alive.fold_side(self.fold_state, cx, cy, aspect,
                                              self.t, fold)
        return (self.fold_state[0], self.fold_state[1])

    def _steady_person(self, m, dt):
        """The person matte, steadied (STEADY_BAND); any other matte as is."""
        if self.matte_kind != "person":
            self.steady = None
            return m
        if self.steady is None or self.steady.shape != m.shape:
            self.steady = m.copy()
            return self.steady
        dt = max(dt, 0.0)
        kf = np.float32(1.0 - np.exp(-dt / STEADY_FAST))
        ks = np.float32(1.0 - np.exp(-dt / STEADY_SLOW))
        band = np.float32(STEADY_BAND)
        diff = m - self.steady
        near = np.clip(diff, -band, band)
        self.steady = self.steady + (diff - near) * kf + near * ks
        return self.steady

    def _light_check(self, small, m, dt):
        """The matte to use this frame. With the person matte, a motion
        matte runs behind it; when the person matte has lost the performer
        while the picture still moves (too dark), Sand follows motion and
        says so once, and goes back when the person matte sees a body."""
        if self.matte_kind != "person":
            self.dark, self.dark_t, self.backup = False, 0.0, None
            return m
        if self.backup is None:
            self.backup = MotionMatte()
        motion = np.asarray(self.backup.compute(small), np.float32)
        area = float(m.mean())
        moving = (self.flow is not None
                  and float(self.flow.energy.mean()) > DARK_MOVE)
        flip = (area > LIT_AREA) if self.dark else (area < DARK_AREA and moving)
        self.dark_t = self.dark_t + max(dt, 0.0) if flip else 0.0
        if self.dark_t >= DARK_HOLD:
            self.dark, self.dark_t = not self.dark, 0.0
            if self.dark and not self.dark_said:
                self.dark_said = True
                if getattr(self.host, "hud", None) is not None:
                    self.host.hud.toasts.flash(DARK_HINT, AMBER)
        return motion if self.dark else m

    def step(self, frame_bgr, audio_levels, dt):
        ui = self.host.ui
        dt = float(dt)
        self.t += max(dt, 0.0)

        if ui is not None and hasattr(ui, "sd_matte_idx"):
            if MATTES[int(ui.sd_matte_idx) % len(MATTES)] != self.matte_kind:
                mat, self.matte_kind = select_matte(
                    ui, "sd_matte_idx", MATTES, self.matte_kind,
                    self.host.hud.toasts)
                if mat is not None:
                    self.mat = mat

        small = cv2.resize(frame_bgr, (MATTE_W, MATTE_H),
                           interpolation=cv2.INTER_LINEAR)
        m = np.asarray(self.mat.compute(small), np.float32)
        if m.ndim == 3:               # the person matte is (h, w, 1)
            m = m[..., 0]
        m = self._steady_person(m, dt)
        m = self._light_check(small, m, dt)
        self.matte_area = float(m.mean())
        f = self.flow
        f.step(small, m, dt)

        self.level, drive = S.motion_drive(f.energy, m)
        snd = self._sound(audio_levels, dt)
        ring = float(self._ui("sd_ring", self.DEFAULTS["ring"]))
        kick = 0.0
        if snd is not None:
            # with sound on, the sound draws the figure: it drives the
            # plate, outweighs the body as it gets louder, and its beats
            # kick the sand
            sdrive, pitch, amp = snd
            drive = S.sound_drive(drive, sdrive)
            ring = S.sound_ring(ring, amp)
            kick = self.kick.step(amp, dt)
            pos = S.ladder_pos(self.level, pitch)
        else:
            self.kick = S.Kick()
            pos = S.ladder_pos(self.level)
        pair = S.PAIRS[self.ladder.step(pos, dt)]

        gw, gh = self.grid
        hv = None
        hs = _hands.of(self.host)
        if hs.L.on or hs.R.on:
            hv = S.hand_field(hs, gw, gh)

        self.sand.step(dt, energy=f.energy, charge=f.charge, flow=f.flow,
                       drive=drive, pair=pair, ring=ring, plate=self.plate(),
                       hands_v=hv, matte=m, kick=kick,
                       luma=cv2.cvtColor(small, cv2.COLOR_BGR2GRAY).astype(np.float32)
                       * np.float32(1.0 / 255.0))

        fold = self.fold()
        side = self._fold_side(m, fold)
        d = S.fold_density(self.sand.d, fold, side)
        shake = S.fold_density(self.sand.shake, fold, side)
        self.tick += 1
        ti = int(round(float(self._ui("sd_tint", 0.0)))) % len(TINT_NAMES)
        tint = TINTS[TINT_NAMES[ti]]
        return S.render(d, self.host.res,
                        grain=float(self._ui("sd_grain", self.DEFAULTS["grain"])),
                        ink=tint["ink"], ground=tint["ground"],
                        paper=self._paper(dt),
                        paper_ink=PAPER_INK, paper_ground=PAPER_GROUND,
                        dance=shake, tick=self.tick)
