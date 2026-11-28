"""UI state: the parameter store every mode reads, with no drawing in it.

The instrument's controls are declared as data (dtouch.panelspec) and their
live values sit on one shared state object. `UIState` is that object: the
parameter values, the mailboxes the loop drains (`pending_preset`,
`pending_commands`, ...), the bound spec and the quantising write rule. It
imports no window toolkit, so anything can read and write a parameter: the
cv2 sidebar (`dtouch.overlay_ui.OverlayUI`, a subclass that adds drawing and
hit-testing), the control core (`dtouch.control`), a test, or another view.

The panel specs the shell composes (`build_signal_section`,
`build_global_rows`, the Particles sections) are data too and live here for
the same reason. `dtouch.overlay_ui` re-exports every name.
"""
from __future__ import annotations

import numpy as np

from .panelspec import (Slider, Toggle, Cycle, Action, Param, PresetList,
                        Section, nudge_to, quantise)

# The default accent (BGR): the shipped Particles chrome green. The same
# value as dtouch.imgui.ACC, written out so this module needs no toolkit
# import (a test holds the two equal).
DEFAULT_ACCENT = (120, 215, 140)

# Post-FX dither modes, in cycle order. "off" is a deliberate third choice rather than a
# disabled state — the glitch chain is still worth having without the dither.
DITHERS = ["bayer", "blue", "fs", "riemersma", "off"]

# SIGNAL rack dither-quality bias options (DESIGN.md §4.1): the ordered
# dithers' rounding direction — auto flips on dark frames, light/dark force it.
SIGNAL_BIASES = ["auto", "light", "dark"]
SIGNAL_BIAS_INVERT = {"auto": "auto", "light": False, "dark": True}


# ----- SIGNAL visibility gates (panelspec.visible; the magic-over-control
# ----- decision, 2026-08-24). The rack only runs while Glitch is ON
# ----- (dtouch/shell.py gates CircuitBent on ui.glitch; the physarum GPU
# ----- rack gates the same way), so every dependent row measured 0.000
# ----- rendered difference with Glitch off — a panel of working-looking
# ----- controls bending nothing. They now appear only where they act.
# ----- MOSH is its own row and runs with Glitch on or off; its Melt and
# ----- Hold appear only while it is on.

def _mosh():
    """dtouch.mosh, imported on first use: it pulls in cv2, which this
    module does not import (tests/test_uistate.py)."""
    from . import mosh
    return mosh


def _sig_dither_name(s):
    return DITHERS[int(getattr(s, "dither_idx", 0)) % len(DITHERS)]


def _sig_on(s):
    return bool(getattr(s, "glitch", False))


def _mosh_on(s):
    return int(getattr(s, "mosh_idx", 0)) % len(_mosh().LADDER) != 0


def _sig_dither_on(s):
    """Dither-quality rows: the rack must be on AND its dither not 'off'."""
    return _sig_on(s) and _sig_dither_name(s) != "off"


def _sig_ordered_on(s):
    """Bias only steers the ordered dithers — error diffusion self-corrects
    and ignores it (dtouch.dither), so the row hides under fs/riemersma."""
    return _sig_on(s) and _sig_dither_name(s) in ("bayer", "blue")


def sync_signal(cb, ui, mode, out_h):
    """Copy the SIGNAL section's live values onto a CircuitBent — the one
    source of truth for the rack's per-frame configuration. The shell's CPU
    rack and PhysarumMode's GPU rack both call it, so the two backends can
    never drift apart on what the panel means.

    Includes the suppression rule (DESIGN.md §2.4: a mode that claims
    "dither" owns dithering — the rack runs minus its dither) and the
    per-mode dither working resolution (`signal_dither_rows(out_h)`;
    default 72 rows, the lo-fi block look)."""
    cb.chroma_shift = ui.chroma
    cb.scan_drift = ui.drift
    cb.bit_crush = int(ui.crush)
    cb.scanlines = ui.scanlines
    # dither-quality controls (DESIGN.md §4.1: Bits int-snapped 1-4,
    # Gamma default ON, Bias auto/light/dark)
    cb.dither_bits = int(np.clip(round(ui.sig_bits), 1, 4))
    cb.dither_gamma = bool(ui.sig_gamma)
    cb.dither_invert = SIGNAL_BIAS_INVERT[
        SIGNAL_BIASES[int(ui.sig_bias_idx) % len(SIGNAL_BIASES)]]
    claimed = frozenset(getattr(mode, "claims", ()))
    cb.dither_mode = (None if "dither" in claimed or ui.dither_name == "off"
                      else ui.dither_name)
    # Pixel (the dither's block size, in output pixels). 0 = auto: the mode's
    # own working resolution (`signal_dither_rows(out_h)`; default 72 rows,
    # the lo-fi block look). A set value converts to working rows so both
    # backends (CircuitBent._apply_dither and SignalRackGL's downsample
    # stage) read the SAME dither_size — px 1 lands on out_h rows, which
    # both treat as full-res dithering.
    px = int(round(float(getattr(ui, "sig_px", 0.0))))
    if px > 0:
        cb.dither_size = max(1, round(out_h / px))
    else:
        rows_fn = getattr(mode, "signal_dither_rows", None)
        cb.dither_size = rows_fn(out_h) if callable(rows_fn) else 72


RES_OPTIONS = [("720p", 1280, 720), ("1080p", 1920, 1080),
               ("1440p", 2560, 1440), ("4K", 3840, 2160)]

_RANGES = {
    "fade": (0.50, 0.985), "exposure": (0.3, 4.0), "spark": (0.0, 1.0),
    "curl": (0.0, 1.0), "dot": (0.004, 0.020), "sens": (0.0, 3.0),
    # reseed's ceiling is 0.16, not 0.15, because the shipped `portrait` look is
    # authored at 0.16. A built-in is the authority on its own value: when
    # apply_look started clamping, a 0.15 ceiling silently retuned a look that
    # had rendered at 0.16 since before the panel had ranges at all.
    "count": (0.1, 1.0), "damp": (0.82, 0.985), "pull": (8.0, 40.0), "reseed": (0.005, 0.16),
    "video_mix": (0.05, 1.0),
    # MOTION (boids gains) and SIGNAL (circuit-bent) — see dtouch.flock / dtouch.circuit_bent
    "cohere": (0.0, 1.0), "align": (0.0, 1.0), "separate": (0.0, 1.0),
    "chroma": (0.0, 60.0), "drift": (0.0, 40.0), "crush": (0.0, 8.0),
}

# Sliders whose engine cannot use a fraction, and how a raw value lands on the
# whole number it will actually be used as (panelspec.Slider.step/snap). The
# rest of the rack is genuinely continuous and stays so.
#
# Crush TRUNCATES rather than rounds because the shell consumes it as
# `int(ui.crush)` — see dtouch/shell.py's SIGNAL sync. Matching that here is
# what makes the change invisible to already-saved looks: a stored Crush of
# 2.92 has always rendered at bit depth 2, it just used to *read* "3".
_QUANTISED = {
    "sig_bits": (1.0, "round"),   # int(clip(round(v), 1, 4)) — 4 real settings
    "sig_px":   (1.0, "round"),   # int(round(v)) whole pixels — 0 = auto
    "crush":    (1.0, "floor"),   # int(v) — whole output bits, 0 = off
}

_SLIDERS = [
    ("Trails", "fade", "How long particle motion trails linger before fading."),
    ("Glow", "exposure", "Overall brightness and bloom of the particles."),
    ("Spark", "spark", "How much fast motion scatters particles into bursts of sparks."),
    ("Flow", "curl", "Swirling, turbulent drift of the particles."),
    ("Size", "dot", "Size of each individual particle dot."),
    ("Count", "count", "How many particles (density of the cloud)."),
    ("Glide", "damp", "How long particles keep gliding. High = they overshoot into sharp "
                      "contour lines (the sigil look); low = they stop quickly."),
    ("Pull", "pull", "How sharply particles are pulled to the shape. Low = tighter, brighter "
                     "edge bands."),
    ("Reseed", "reseed", "How fast particles respawn. Low = they persist and trace flowing "
                         "lines; high = a constantly refreshing spray."),
]


# UI attr -> serialized preset key, where they differ (the v1 names — so a
# migrated look and a fresh capture are byte-compatible; DESIGN.md §7).
_SAVE_KEYS = {"curl": "curl_amp", "dot": "base_size", "reseed": "reseed_frac",
              "pull": "pull_falloff"}


def _slider_spec(label, attr, tip, **kw):
    lo, hi = _RANGES[attr]
    kw.setdefault("save_key", _SAVE_KEYS.get(attr))
    if attr in _QUANTISED:
        step, snap = _QUANTISED[attr]
        kw.setdefault("step", step)
        kw.setdefault("snap", snap)
        kw.setdefault("fmt", ".0f")
    return Slider(label, attr, lo, hi, tip=tip, **kw)


def build_particles_sections(palettes, mattes):
    """The Particles mode's own panel sections (DESIGN.md §4.1) — what
    ParticlesMode.panel_spec() returns. The shell appends the SIGNAL rack and
    the global rows below these (DESIGN.md §2.4)."""
    look_sliders = [_slider_spec(label, attr, tip) for label, attr, tip in _SLIDERS]
    return [
        Section("TEMPLATES", [PresetList()]),
        Section("SOURCE", [
            Cycle("matte", "matte_idx", list(mattes), save_key="matte",
                  status="matte {}"),
            Cycle("output", "res_idx", [n for n, _, _ in RES_OPTIONS],
                  key="res", save=False, nudge=False),
            Toggle("Video bg", "video_bg"),
            _slider_spec("Vid mix", "video_mix",
                         "How visible the raw camera footage is behind the particles.",
                         apply="keep",
                         show_when=lambda s: bool(getattr(s, "video_bg", False))),
        ]),
        Section("LOOK", [
            Cycle("color", "palette_idx", list(palettes), gap=4,
                  save_key="palette", status="{}"),
        ] + look_sliders + [
            # captured-but-undrawn: saved since v1, no panel control yet
            Param("attract_speed", lo=0.0, hi=12.0),
        ]),
        # MOTION — boids steering (dtouch.flock). The section header + Flock
        # toggle stay visible while off (it still reads as a thing you can
        # turn on); the gain sliders appear only while Flock is ON, because
        # off means every gain is forced to 0 and the sliders steer nothing
        # (magic-over-control, 2026-08-24: a control that does nothing
        # perceptible in the current state is a bug).
        Section("MOTION", key_hint="F", widgets=[
            Toggle("Flock", "flock"),
            _slider_spec("Cohere", "cohere",
                         "Steer toward the local centre. Pulls the cloud into shoals.",
                         show_when=lambda s: bool(getattr(s, "flock", False))),
            _slider_spec("Align", "align",
                         "Match neighbours' direction. This is what makes it move as one.",
                         show_when=lambda s: bool(getattr(s, "flock", False))),
            _slider_spec("Separate", "separate",
                         "Push apart when crowded. Stops the shoal collapsing to a dot.",
                         show_when=lambda s: bool(getattr(s, "flock", False))),
        ], open=False),
    ]


def build_signal_section():
    """The shell's SIGNAL rack (DESIGN.md §2.4) — circuit-bent post-processing
    (dtouch.circuit_bent) applied to every mode's output after render + video
    composite, before recorder and panel (so the panel stays readable). Its
    state serializes under "signal" inside each mode's looks."""
    _m = _mosh()
    return Section("SIGNAL", key_hint="G", widgets=[
            Toggle("Glitch", "glitch"),
            # MOSH (dtouch.mosh): its own row, before the glitch chain and
            # independent of it. Like Glitch, a look without it leaves it
            # as it is (apply="keep").
            Cycle("mosh", "mosh_idx", list(_m.LADDER), save_key="mosh",
                  apply="keep",
                  tip="Moving tears the picture along your motion and keeps "
                      "it torn; hold still and it rebuilds block by block. "
                      "An empty room stays clean, and a flashing light "
                      "pauses it. Shatter tears in finer blocks and drags "
                      "half as far again."),
            Slider("Melt", "mosh_melt", _m.MELT[0], _m.MELT[1], fmt=".1f",
                   save_key="melt", apply="keep", show_when=_mosh_on,
                   tip="How far your motion drags the picture: low pulls "
                       "syrup trails, high shatters it."),
            Slider("Hold", "mosh_hold", _m.HOLD[0], _m.HOLD[1], fmt=".1f",
                   save_key="hold", apply="keep", show_when=_mosh_on,
                   tip="Seconds of stillness before the torn blocks come "
                       "back. Low heals fast, high keeps every smear."),
            # Everything below only bends the picture while Glitch is ON
            # (the shell runs CircuitBent behind ui.glitch), so the rows
            # gate their visibility on it (panelspec.visible): the section
            # opens as one honest toggle and unfolds when it starts acting.
            Cycle("dither", "dither_idx", list(DITHERS), save_key="dither",
                  show_when=_sig_on,
                  tip="Repaints the picture from small two-tone dots, like "
                      "newsprint or an old handheld console. Off = clean."),
            # dither-quality controls (DESIGN.md §2.4/§4.1: the audit's
            # quality controls grow the rack; a mode that claims them —
            # Dither owns ALL dither quality — hides them). They also gate
            # on the rack's dither being on at all: with dither 'off' they
            # move nothing, so they show nothing.
            Slider("Pixel", "sig_px", 0.0, 32.0, fmt=".0f", save_key="pixel",
                   step=_QUANTISED["sig_px"][0],
                   snap=_QUANTISED["sig_px"][1],
                   show_when=_sig_dither_on,
                   tip="Size of the dither's blocks, in pixels. 0 = auto: "
                       "each mode picks its own cell. 1 = full detail; "
                       "higher = chunkier."),
            Slider("Bits", "sig_bits", 1.0, 4.0, fmt=".0f", save_key="bits",
                   step=_QUANTISED["sig_bits"][0],
                   snap=_QUANTISED["sig_bits"][1],
                   show_when=_sig_dither_on,
                   tip="Dither bit depth. 1 = pure two-tone; higher keeps "
                       "more shades. Whole numbers only - there are four "
                       "settings."),
            Toggle("Gamma", "sig_gamma", save_key="gamma",
                   show_when=_sig_dither_on,
                   tip="Dither in linear light so mid-tones keep their "
                       "perceived brightness. Off = the crushed retro look."),
            Cycle("bias", "sig_bias_idx", list(SIGNAL_BIASES), save_key="bias",
                  show_when=_sig_ordered_on,
                  tip="Which way the dots lean on a mostly-dark or mostly-"
                      "bright picture. Auto decides per frame."),
            # Chroma and Drift look like pixel counts and are not: each is the
            # AMPLITUDE of a per-frame random draw that then lands on a whole
            # pixel. The fraction is used — 12.4 and 12.6 are different bleeds
            # — so the slider stays continuous and the tooltip says where the
            # whole numbers come in, rather than the panel pretending the
            # control is coarser than it is (DESIGN.md §4.1: the human
            # explanation lives in the `i` tooltip).
            _slider_spec("Chroma", "chroma",
                         "Colour bleed: red and blue drift apart, slowly. "
                         "This is how far they can go; each frame lands on a "
                         "whole pixel.",
                         show_when=_sig_on),
            _slider_spec("Drift", "drift",
                         "Scan-line sync loss. Rows slip sideways; sometimes a whole band tears. "
                         "This is the most any row can slip, in whole pixels.",
                         show_when=_sig_on),
            _slider_spec("Crush", "crush",
                         "Hard bit-depth reduction, in whole bits. 0 = off.",
                         show_when=_sig_on),
            Toggle("Scanlines", "scanlines", on_text="on", show_when=_sig_on),
        ], open=False, gap=6, store="signal")


def build_global_rows():
    """The shell's global rows (below every mode's sections) — the §4.1
    sketch: Sound react (A) - Sens - Record (R) - Mirror - Menu (M) - Quit.
    Key hints live in the labels; the Menu row is an Action posting the
    `menu.open` command through the walker's pending_commands mailbox."""
    return [
        Toggle("Sound react (A)", "audio"),
        # Sens scales the audio modulation, which is zero while Sound react
        # is off — the row only appears while the mic is actually driving
        # the picture (panelspec.visible).
        _slider_spec("Sens", "sens", "How strongly sound drives the visuals.",
                     apply="keep", gap=4,
                     show_when=lambda s: bool(getattr(s, "audio", False))),
        Toggle("Record (R)", "record", save=False,
               label_fn=lambda v: "Stop recording (R)" if v else "Record (R)"),
        Toggle("Mirror", "mirror", on_text="on", save=False, gap=4),
        Action("Menu (M)", "menu.open"),
        Action("Quit", "quit"),
    ]


def build_particles_spec(presets, palettes, mattes):
    """Today's Particles panel as data — the exact shipped section order,
    names, labels, and vertical rhythm (goldens hold). Composed the same way
    the shell composes any mode's panel: mode sections + SIGNAL rack + global
    rows (DESIGN.md §2.4). `presets` is unused (PresetList reads the walker's
    live list) but kept for signature stability."""
    return (build_particles_sections(palettes, mattes)
            + [build_signal_section()] + build_global_rows())


class UIState:
    """The shared parameter store plus the mailboxes the loop drains.

    Every control's live value is a plain attribute here (`fade`, `dg_bits`,
    `ph_gain`, ...); a mode reads them in `step()` and a view writes them.
    The interaction hooks at the bottom (`begin_rename`, `on_key`,
    `on_mouse`, `expire_offscreen_rename`) do nothing: a view that draws a
    panel overrides them, and a host with no panel still runs.
    """

    def __init__(self, w, h, presets, palettes, mattes,
                 preset="abstract", matte="auto", palette="ice"):
        self.w, self.h = w, h
        self.presets, self.palettes, self.mattes = presets, palettes, mattes
        self.preset_idx = presets.index(preset) if preset in presets else 0
        self.matte_idx = mattes.index(matte) if matte in mattes else 0
        self.palette_idx = palettes.index(palette) if palette in palettes else 0
        self.fade, self.exposure, self.spark, self.curl, self.dot = 0.90, 1.4, 0.35, 0.5, 0.011
        self.damp, self.pull, self.reseed = 0.90, 22.0, 0.06   # motion physics (sigil knobs)
        self.count = 0.75   # fraction of the allocated particles to render
        self.mirror, self.audio, self.sens, self.record = True, False, 1.0, False
        self.video_bg, self.video_mix = False, 0.5   # raw footage behind the particles
        # MOTION — boids steering on the particle cloud (dtouch.flock). Off by default:
        # every gain at 0 short-circuits the solver, so the existing look is untouched.
        self.flock = False
        self.cohere, self.align, self.separate = 0.35, 0.45, 0.30
        # SIGNAL — circuit-bent post-processing on the rendered frame (dtouch.circuit_bent).
        # `dither_idx` indexes DITHERS; "off" is a real choice, not a disabled state.
        self.glitch = False
        # MOSH (dtouch.mosh): off, tear or shatter; runs with Glitch on or off
        self.mosh_idx = 0
        self.mosh_melt, self.mosh_hold = _mosh().DEFAULT_MELT, _mosh().DEFAULT_HOLD
        self.chroma, self.drift, self.crush = 10.0, 8.0, 0.0
        self.dither_idx = 0
        # dither-quality controls (DESIGN.md §4.1): defaults match CircuitBent's
        # shipped behaviour (3-bit, gamma-correct, auto bias)
        self.sig_bits, self.sig_gamma, self.sig_bias_idx = 3.0, True, 0
        # dither block size in output pixels; 0 = auto (the mode's own
        # working resolution via signal_dither_rows — sync_signal)
        self.sig_px = 0.0
        self.scanlines = True
        self.attract_speed = 4.5   # captured Param — no panel control yet
        self.res_options = list(RES_OPTIONS)
        self.res_idx = next((i for i, (_, rw, rh) in enumerate(self.res_options)
                             if (rw, rh) == (w, h)), None)
        if self.res_idx is None:
            # non-standard boot res (tests, custom rigs): a real option, so the
            # shell's res sync doesn't silently "correct" the output to 1080p
            self.res_options.insert(0, (f"{w}x{h}", w, h))
            self.res_idx = 0
        self.open = True
        self.quit = False
        self.pending_preset = None
        # set with pending_preset when the shell is LANDING (a first entry,
        # panic): after the look applies, the mode's optional landing() hook
        # runs (physarum lands in the molten ink)
        self.land_pending = False
        self.pending_save = False
        # per-mode perform state (DESIGN.md §7): explicit slot assignments and
        # setlist order for the ACTIVE mode, seeded by the shell. An empty
        # setlist means "all looks, load order".
        self.bank = {}               # {"1": name, ...} — digits 1-9 recall these
        self.setlist = []            # [ / ] walk this order
        self.pending_slot = None     # preset name whose slot badge was clicked
        self.pending_commands = []   # Action commands with no dedicated mailbox
        self.user_presets = set()    # names that can be renamed/deleted (saved looks)
        self.pending_delete = None   # name confirmed for deletion (live loop applies)
        self.pending_rename = None   # (old, new) committed via Enter (live loop applies)
        self.renaming = None         # name currently being renamed (typing mode)
        self.rename_buf = ""
        # per-mode accent (DESIGN.md §5): exactly one accent on screen, owned by
        # the active mode. Default ACC green = the shipped Particles chrome, so
        # a bare OverlayUI (goldens, tests) renders identical pixels.
        self.accent = DEFAULT_ACCENT
        # panel title (DESIGN.md §4.1/§4.2 sketch: 'lighteater - MODE TITLE',
        # ASCII hyphen). The shell sets it per mode; the bare default matches
        # the goldens' Particles panel.
        self.panel_title = "lighteater - PARTICLES"
        # still-image mailbox (DESIGN.md §2.1: the shell owns still sources) —
        # a path posted here is loaded by the shell's mailbox pump.
        self.pending_still_path = None
        self._hot = []               # hit rects of a drawn panel (none here)
        self.set_spec(build_particles_spec(presets, palettes, mattes))

    def set_spec(self, spec):
        """Bind a panel spec: build the sections state (collapsible headers keep
        their defaults from the spec — the two new families start closed so the
        panel opens looking like it always did, and the default column still
        fits a 1080p window; tests/test_overlay_scroll.py) and the activation
        maps the generic _activate routes through."""
        self.spec = spec
        self.sections = {s.title: s.open for s in spec if isinstance(s, Section)}
        # keyboard param-nudge selection (DESIGN.md §6.2): an index into the
        # spec-order list of nudgeable widgets (Sliders + Cycles). Rebinding
        # the spec (mode switch) resets it to the first control.
        self.nudge_idx = 0
        # ...and the ANCHOR that index is re-derived from. The nudgeable list
        # is filtered by panelspec.visible, so it changes shape the moment a
        # master toggle (Glitch/Flock/Video bg) flips. An index alone would
        # then point at whatever row slid into that slot — see the shell's
        # nudge wiring.
        self.nudge_attr = None
        self._toggles = {}    # hit key -> Toggle
        self._cycles = {}     # hit key -> Cycle
        self._sliders = {}    # attr -> Slider
        self._quant = {}      # attr -> Slider, for the sliders with a quantum
        for wdg in self.iter_widgets():
            if isinstance(wdg, Toggle):
                self._toggles[wdg.attr] = wdg
            elif isinstance(wdg, Cycle):
                if wdg.attr == "res_idx":
                    # the instance may carry a custom boot resolution option
                    wdg.options = [n for n, _, _ in self.res_options]
                self._cycles[wdg.hit_key] = wdg
            elif isinstance(wdg, Slider):
                self._sliders[wdg.attr] = wdg
                if wdg.step:
                    self._quant[wdg.attr] = wdg
        # A spec swap (mode switch) can bind a quantum to an attr that is
        # already carrying an off-grid value from before — land it now, so the
        # panel never draws a number the engine is not using. Only where the
        # engine snaps, though: an `engine_snaps=False` slider (Scale, Hue)
        # can legitimately hold a stored look's fraction — the engine renders
        # it — and re-gridding it on every mode switch would silently retune
        # the look the operator is coming back to.
        for attr, wdg in self._quant.items():
            if wdg.engine_snaps and hasattr(self, attr):
                setattr(self, attr, quantise(wdg, getattr(self, attr)))

    def __setattr__(self, name, value):
        """Quantised sliders (DESIGN.md §4.1/§4.2) land on their own step here
        rather than at each of the four places that write one.

        Sliders, the nudge keys, preset apply and a mode's seeded defaults all
        write plain attributes on this object, and only one of them — the
        panel's own drag — lives in this file. Putting the rule at the write
        means there is exactly one answer to "what value does this control
        hold", which is the whole point: the readout, the OSD, the spec-derived
        HUD line and the engine all read that one number.

        The rule applies only where the ENGINE lands on the grid
        (`Slider.engine_snaps`, the default): for those, any fractional value
        would be a readout lie about a picture already rendered at the snapped
        number. A slider whose engine consumes the value continuously (Scale,
        Hue) is quantised at its input surfaces instead — the drag in
        `_set_from_track`, the nudge keys in the shell — because its one other
        writer, `apply_look`, is a stored look that is the authority on its
        own value and must pass through exactly (see panelspec's `step`
        docstring).

        `nudge_to` (not `quantise`) is the rule, so a 1/40-of-range nudge on a
        four-step slider still moves it; see its docstring for why that cannot
        misfire on the writers that mean an exact value.
        """
        quant = self.__dict__.get("_quant")
        wdg = quant.get(name) if quant else None
        if wdg is not None and wdg.engine_snaps \
                and isinstance(value, (int, float)) \
                and not isinstance(value, bool):
            value = nudge_to(wdg, value, self.__dict__.get(name))
        object.__setattr__(self, name, value)

    def iter_widgets(self):
        """Every widget in the spec, sections flattened (spec order)."""
        for item in self.spec:
            if isinstance(item, Section):
                yield from item.widgets
            else:
                yield item

    @property
    def typing(self): return self.renaming is not None
    @property
    def res_name(self): return self.res_options[self.res_idx][0]
    @property
    def res_wh(self): return self.res_options[self.res_idx][1:3]
    @property
    def matte_name(self): return self.mattes[self.matte_idx]
    @property
    def palette_name(self): return self.palettes[self.palette_idx]

    @property
    def dither_name(self): return DITHERS[self.dither_idx]
    @property
    def preset_name(self): return self.presets[self.preset_idx]

    def sync_from(self, pf, glow, matte):
        """Reflect engine state into the sliders (after a preset is applied)."""
        self.fade, self.exposure = glow.fade, glow.exposure
        self.spark, self.curl, self.dot = pf.spark, pf.curl_amp, pf.base_size
        self.damp, self.pull, self.reseed = pf.damp, pf.pull_falloff, pf.reseed_frac
        self.attract_speed = pf.attract_speed
        if matte in self.mattes: self.matte_idx = self.mattes.index(matte)
        if pf.palette in self.palettes: self.palette_idx = self.palettes.index(pf.palette)

    # ----- interaction hooks a drawing view overrides -----
    def begin_rename(self, name, buf=None):
        """Open a rename box on `name`. Nothing to open without a panel."""

    def cancel_rename(self):
        self.renaming = None
        self.rename_buf = ""

    def expire_offscreen_rename(self):
        """A rename box that left the screen loses the keyboard. No box here."""

    def on_key(self, key):
        """Feed a key to an open rename box. Never consumed without one."""
        return False

    def on_mouse(self, event, x, y, flags, param=None):
        """Route a mouse event to the panel. No panel here."""
