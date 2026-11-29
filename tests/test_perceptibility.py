"""Perceptibility floors — the panel may not show a control that bends nothing.

The magic-over-control decision (2026-08-24): a visible control that does
nothing perceptible in the current state is a bug — hide it (panelspec's
`show_when` visibility gate) or make it matter. These tests hold BOTH sides
of that contract against the real rendered picture, so the surface cannot
silently go dead (or a gate silently go stale) again:

- **visible ⇒ perceptible**: every control the panel draws in a state must
  move the rendered frames above a floor somewhere in its range, in that
  state. A new widget added without a perceptible effect fails here.
- **gated-off ⇒ imperceptible**: every `show_when`-gated control must
  genuinely do nothing where it hides (that is the gate's justification),
  and must clear the floor in its gate-ON state (the gate must not hide a
  live control).

Method: the real Host loop runs fully headless (synthetic deterministic
source, injected writer, faked clock so dt is exactly 1/30 — no camera, no
window, no audio), one control changed per render, mean-abs-diff over the
tail frames. Everything is deterministic, so the diff is exactly the
control's effect.

The 2026-08-25 audit sweep (36 frames at 192x108, all candidate pairs) that
these floors were distilled from measured, e.g.: Chroma/Drift/Crush/
Scanlines/dither/Bits/Gamma/bias = 0.000 in every mode with Glitch off
(13.7-56.0 with it on); Cohere/Align/Separate = 0.000 with Flock off
(15.5-32.5 on); Vid mix = 0.000 with Video bg off (31.4-51.1 on); Dither
mode's bias = 0.000 under the error-diffusion algorithms (72.9 under Bayer)
and its Hue = 0.000 at Tint 0 (9.1 with Tint up). Note bias is the one gate
whose OFF state is not the boot state: Dither boots on `menu`, an ordered
dither, so the row is drawn and live there — see GATE_OFF.
"""
import itertools
import math
import os
import time as _time
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

import dtouch.shell as shell_mod
from dtouch.bender_worker import InlineWorker
from dtouch.modes.bender import BenderMode
from dtouch.modes.chrome import ChromeMode
from dtouch.modes.dithergirl import DitherGirlMode
from dtouch.modes.lag import LagMode
from dtouch.modes.particles import ParticlesMode
from dtouch.modes.physarum import PhysarumMode
from dtouch.modes.sand import SandMode
from dtouch.panelspec import Cycle, Slider, Toggle, visible, walk_spec
from dtouch.shell import Host

RES = (160, 90)
FRAMES = 24
TAIL = 8
# mean-abs-diff (uint8 scale) over the tail frames. Real effects measured
# 4.6-244; a dead control measures exactly 0.0 (the runs are deterministic).
FLOOR = 0.75


# ----- deterministic headless rig ------------------------------------------

_clock = {"t": 0.0}


class _FakeTime:
    """Stands in for dtouch.shell's `time` during a render: monotonic
    advances 1/30 s per source frame (the source ticks it), so dt — and with
    it every simulation trajectory — is identical run to run."""

    @staticmethod
    def monotonic():
        return _clock["t"]

    @staticmethod
    def perf_counter():
        return _clock["t"]

    @staticmethod
    def time():
        return _clock["t"]

    @staticmethod
    def sleep(_s):
        pass

    def __getattr__(self, name):
        return getattr(_time, name)


class _DetSource:
    """Deterministic animated scene: a drifting bright blob over
    frame-indexed noise. Same frames every run, motion for the mattes."""
    name = "det"

    def __init__(self, on_read=None, w=96, h=54, stop_at=None):
        self.w, self.h = w, h
        self.i = 0
        self.on_read = on_read
        self.stop_at = stop_at        # from this frame on the scene holds still

    def read(self):
        self.i += 1
        _clock["t"] += 1.0 / 30.0
        if self.on_read:
            self.on_read(self.i)
        k = self.i if self.stop_at is None else min(self.i, self.stop_at)
        rng = np.random.default_rng(k)
        yy, xx = np.mgrid[0:self.h, 0:self.w].astype(np.float32)
        cx = self.w * (0.45 + 0.20 * np.sin(k / 9.0))
        cy = self.h * (0.5 + 0.10 * np.cos(k / 13.0))
        g = np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2)
                   / (2 * (self.h * 0.28) ** 2))
        img = np.clip(g * 215.0 + rng.integers(0, 40, (self.h, self.w)),
                      0, 255).astype(np.uint8)
        return True, cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)

    def release(self):
        pass


class _Writer:
    def __init__(self):
        self.frames = []

    def append_data(self, f):
        self.frames.append(f.copy())

    def close(self):
        pass


class _InlineBender(BenderMode):
    """Circuit Bender with every frame bent in the caller, at once: no
    worker process and no wall-clock bend rate, so a render is the same
    every run (the shell's clock is faked; the bend deadline reads the real
    one, so it is opened for every frame)."""

    def start(self, host):
        self.host = host
        self._reset()
        self._worker = InlineWorker()

    def _kick(self, frame, now):
        self.next_due = -math.inf
        BenderMode._kick(self, frame, now)


_MODES = {
    "bender": lambda: _InlineBender(),
    "particles": lambda: ParticlesMode(n=12000, grid=(96, 54), seed=1),
    "physarum": lambda: PhysarumMode(engine="cpu", grid=RES, n=16000,
                                     seed=7, matte="luma"),
    "dithergirl": lambda: DitherGirlMode(),
    # the luma matte: deterministic, and the drifting blob is the performer
    "chrome": lambda: ChromeMode(matte="luma"),
    # GPU only: the rig skips where no GL context can be made (CI)
    "lag": lambda: LagMode(),
    # the motion matte: deterministic (MOG2), and the drifting blob is
    # what moves, so the plate rings and the body pulls
    "sand": lambda: SandMode(matte="motion"),
}
# Rigs for controls whose gate is the ENGINE rather than a panel state: the
# sweep's physarum runs on the CPU fallback (deterministic, no GPU in CI),
# where such a control is hidden and must be dead; its gate-ON side is
# checked here, on the engine that draws it (skipped where there is none).
class _PenHand:
    """Stands in for the hand tracker on the sweep's clock: one pinching
    hand drawing a slow loop, a result every frame. No camera, no model."""

    def __init__(self):
        self.ready, self.error = True, None
        self._t = None

    def start(self):
        pass

    def offer(self, frame, t):
        self._t = t
        return True

    def poll(self):
        if self._t is None:
            return []
        from hand_fixture import hand_points
        t, self._t = self._t, None
        return [(t, [hand_points(0.5 + 0.25 * np.cos(2.4 * t), 0.45 + 0.25 * np.sin(1.9 * t),
                                 pinch=1.0)])]

    def stop(self, wait=0.0):
        pass


class _PenPhysarum(PhysarumMode):
    """The GPU rig with a scripted hand: the air pen's knobs act only with
    a hand writing, so their gate-ON side is measured with one, on the
    paper the air sigil looks write on."""

    def look_applied(self, cfg):
        PhysarumMode.look_applied(self, cfg)
        self.ink_paper = True

    def start(self, host):
        PhysarumMode.start(self, host)
        rig = getattr(host, "hand_rig", None)
        if rig is None:                   # the stub host that only asks for the engine
            return
        rig.available = lambda: None
        rig.make_tracker = _PenHand
        rig.clock = lambda: shell_mod.time.monotonic()


_ENGINE_MODES = {
    "physarum-gl": lambda: PhysarumMode(engine="gl", grid=RES, n=16000,
                                        seed=7, matte="luma"),
    "physarum-gl-pen": lambda: _PenPhysarum(engine="gl", grid=RES, n=16000,
                                            seed=7, matte="luma"),
}
# attr -> the rig its gate-ON perceptibility is measured on
ENGINE_GATED = {"ph_fractal": "physarum-gl", "ph_pen_idx": "physarum-gl-pen",
                "ph_pen_weight": "physarum-gl-pen", "ph_pen_dry": "physarum-gl-pen",
                "ph_pen_feed": "physarum-gl-pen"}

# Rigs whose scene is the point: the rack's MOSH Hold acts only once the
# performer holds still, and the sweep's scene never does (its blob moves
# every frame across the whole picture). This rig's scene moves for 3
# frames, then holds.
_SCENE_MODES = {
    "bender-stop": (lambda: _InlineBender(), {"stop_at": 3}),
}
# attr -> the scene rig its gate-ON perceptibility is measured on
SCENE_GATED = {"mosh_hold": "bender-stop"}

_render_cache = {}


def _render(mode_id, overrides, tmp_path):
    """Tail frames (float32) of a headless run with `overrides` written onto
    the shared UI state before the first frame. Cached per settings."""
    key = (mode_id, tuple(sorted((k, repr(v)) for k, v in overrides.items())))
    if key in _render_cache:
        return _render_cache[key]
    _clock["t"] = 0.0
    real_time, holder, wr = shell_mod.time, {}, _Writer()

    def fake_start(self):
        self.writer, self.rec_path = wr, "fake"

    def on_read(i):
        if i == 1:
            ui = holder["host"].ui
            for k, v in overrides.items():
                setattr(ui, k, v)
            ui.record = True          # routes frames into the fake writer

    shell_mod.time = _FakeTime()
    real_start = Host._start_recording
    Host._start_recording = fake_start
    try:
        scene = {}
        if mode_id in _SCENE_MODES:
            make, scene = _SCENE_MODES[mode_id]
        else:
            make = _MODES.get(mode_id) or _ENGINE_MODES[mode_id]
        host = Host(make(), source=_DetSource(on_read=on_read, **scene),
                    res=RES, show=False, max_frames=FRAMES, preset=None,
                    presets_path=str(tmp_path / f"{len(_render_cache)}p.json"),
                    state_path=str(tmp_path / f"{len(_render_cache)}s.json"))
        holder["host"] = host
        host.run()
    finally:
        shell_mod.time = real_time
        Host._start_recording = real_start
    assert len(wr.frames) >= TAIL, (mode_id, overrides, len(wr.frames))
    out = [f.astype(np.float32) for f in wr.frames[-TAIL:]]
    _render_cache[key] = out
    return out


def _diff(mode_id, state, a, b, tmp_path):
    fa = _render(mode_id, {**state, **a}, tmp_path)
    fb = _render(mode_id, {**state, **b}, tmp_path)
    return float(np.mean([np.abs(x - y).mean() for x, y in zip(fa, fb)]))


def _max_diff(mode_id, state, attr, values, tmp_path):
    return max(_diff(mode_id, state, {attr: a}, {attr: b}, tmp_path)
               for a, b in itertools.combinations(values, 2))


# ----- what gets swept ------------------------------------------------------

# Controls the sweep must not touch, with the reason. Their perceptibility is
# either meaningless (system surface) or unverifiable headless (hardware).
SKIP = {
    "res_idx": "system: output resolution (already nudge=False)",
    "record": "system: starts the recorder (the harness rides it)",
    "quit": "system",
    "audio": "hardware: toggling it would open the microphone",
    "sens": "audio-gated; the mic never opens here — visibility gate on "
            "`audio` is asserted in test_gate_states_match_visibility",
    "input_idx": "system: still-image picker",
    "ph_quality_idx": "system: sim quality tier (save=False, nudge=False)",
    "hands": "hardware: toggling it would start camera hand tracking",
    "hand_knobs": "hands-gated; the tracker never runs here (the gate and "
                  "the knobs are tested in test_hands_shell / test_hands_knobs)",
}

# attr -> the state overrides under which a show_when-gated control acts.
GATE_ON = {
    "dither_idx": {"glitch": True},
    "sig_px": {"glitch": True},
    "sig_bits": {"glitch": True},
    "sig_gamma": {"glitch": True},
    "sig_bias_idx": {"glitch": True},
    "chroma": {"glitch": True},
    "drift": {"glitch": True},
    "crush": {"glitch": True},
    "scanlines": {"glitch": True},
    "cohere": {"flock": True},
    "align": {"flock": True},
    "separate": {"flock": True},
    "video_mix": {"video_bg": True},
    "ph_video_mix": {"ph_video_bg": True},
    "dg_matte_black": {"dg_matte_idx": 2},     # motion matte on
    "dg_hue": {"dg_tint": 0.6},
    "dg_bias_idx": {"dg_algo_idx": 0},         # Bayer (ordered)
    # engine-gated (ENGINE_GATED): the mode publishes whether its engine
    # draws the fractal veins; the ON render runs on the GPU rig
    "ph_fractal": {"ph_fractal_ok": True},
    # the air pen: GPU only, with Hands on, writing in the ink (the
    # fractal step on paper), the pen down for the three sliders
    "ph_pen_idx": {"ph_fractal_ok": True, "hands": True, "ph_fractal": 1.0},
    "ph_pen_weight": {"ph_fractal_ok": True, "hands": True, "ph_fractal": 1.0,
                      "ph_pen_idx": 1},
    "ph_pen_dry": {"ph_fractal_ok": True, "hands": True, "ph_fractal": 1.0,
                   "ph_pen_idx": 1},
    "ph_pen_feed": {"ph_fractal_ok": True, "hands": True, "ph_fractal": 1.0,
                    "ph_pen_idx": 1},
    # Lag: Depth 0 means no delay, so the rest of its row moves nothing
    "lg_prism": {"lg_depth": 1.0},
    "lg_shape_idx": {"lg_depth": 1.0},
    "lg_flip": {"lg_depth": 1.0},
    "lg_layer_idx": {"lg_depth": 1.0},
    # the rack's MOSH rows act only while MOSH is on
    "mosh_melt": {"mosh_idx": 1},
    "mosh_hold": {"mosh_idx": 1},
}

# attr -> the state overrides under which a show_when-gated control is HIDDEN.
# The boot state ({}) is the off state for almost every gate — that is where
# they all measured exactly 0.000 in the audit sweep — but it is not a safe
# default: `dg_bias_idx` hides under error diffusion, and Dither's boot look
# is `menu`, whose Blue noise IS an ordered dither, so at boot that row is
# both drawn and live. Naming the off state explicitly keeps the sweep
# measuring the gate rather than whichever look happens to boot.
GATE_OFF = {
    "dg_bias_idx": {"dg_algo_idx": 2},         # Floyd-Steinberg (diffusion)
    "lg_prism": {"lg_depth": 0.0},
    "lg_shape_idx": {"lg_depth": 0.0},
    "lg_flip": {"lg_depth": 0.0},
    "lg_layer_idx": {"lg_depth": 0.0},
}

# (mode, attr) -> extra overrides for the gate-ON perceptibility check.
# Dither mode's default mono palette is pure black/white, on which bit-crush
# is mathematically an identity at every depth; amber's off-white ink moves.
# Chrome's Grow roots spines only in metal that shows above the Void. The
# rig's soft blob is a faint, blurred body whose rim barely clears the boot
# look's Void (thorn's 0.25), so almost nothing roots there (0.03 over 4 s,
# under the 0.75 floor); with the
# Void a little lower the spines root and the knob moves the picture
# (about 7.5). A body with a clear edge grows spines at that same Void 0.25
# (thorn and tendril in tests/test_chrome).
ON_EXTRA = {
    ("dithergirl", "crush"): {"dg_palette_idx": 1},
    # the pen's line is a few pixels wide at this size; Dry shows on the
    # broad brush (it thins and dries the line, and the slime follows)
    ("physarum", "ph_pen_dry"): {"ph_pen_weight": 1.0},
    ("chrome", "cr_grow"): {"cr_void": 0.15},
}

# Cycle candidates: default first three options; matte cycles skip the
# heavyweight person/saliency entries (model downloads, nondeterminism).
CYCLE_CANDS = {
    "matte_idx": [0, 1, 5],          # auto / motion / luma
    "ph_matte_idx": [0, 1, 5],
    "dg_matte_idx": [0, 2, 6],       # off / motion / luma
    "dg_algo_idx": [0, 2, 4],        # Bayer / Floyd-Steinberg / ASCII
    "cr_matte_idx": [0, 2, 3],       # auto / motion / luma (person needs a model)
    "lg_shape_idx": [0, 1, 2],       # smooth / tiles / rows
    "lg_layer_idx": [0, 1, 2, 3],    # none / chrome / web / lines
    "sd_matte_idx": [1, 2, 3],       # motion / auto / luma (not person)
}


def _candidates(w, on_check):
    """Values to probe a control at. Extremes alone are not enough: Hue's
    ends are the same colour (0 == 360) and Crush's hi (8 bits) is a near
    no-op, so sliders get lo / one-step / mid / hi."""
    if isinstance(w, Slider):
        vals = [w.lo, (w.lo + w.hi) / 2.0, w.hi]
        if w.step:
            vals.append(min(w.lo + w.step, w.hi))
        return sorted(set(vals)) if on_check else [w.lo, w.hi]
    if isinstance(w, Toggle):
        return [False, True]
    if isinstance(w, Cycle):
        cands = CYCLE_CANDS.get(w.attr, [0, 1, 2])
        return [c for c in cands if c < len(list(w.options))]
    return []


def _stub_host():
    return SimpleNamespace(ui=SimpleNamespace(), res=RES, hud=SimpleNamespace(
        toasts=SimpleNamespace(flash=lambda *a, **k: None)))


_engine_ok = {}
_lag_ok = []


def _skip_without_gl(mode_id):
    """Lag has no CPU engine: its sweep needs a GL context."""
    if mode_id != "lag":
        return
    if not _lag_ok:
        m = LagMode()
        m.start(_stub_host())
        _lag_ok.append(m.engine == "gl")
        m.stop()
    if not _lag_ok[0]:
        pytest.skip("no GL context available (CI)")


def _engine_available(rig):
    """Whether an engine rig really boots its engine here."""
    if rig not in _engine_ok:
        m = _ENGINE_MODES[rig]()
        m.start(_stub_host())
        _engine_ok[rig] = m.engine == "gl"
        m.stop()
    return _engine_ok[rig]


def test_engine_gated_rig_draws_the_control():
    """The engine rig is not vacuous: where it boots, the fractal row is
    shown there and hidden on the sweep's CPU rig."""
    if not _engine_available("physarum-gl"):
        pytest.skip("no GL context available (CI)")
    for rig, want in (("physarum-gl", True), ("physarum", False)):
        m = (_ENGINE_MODES.get(rig) or _MODES[rig])()
        host = _stub_host()
        ui = host.ui
        m.start(host)
        try:
            m.configure_ui(ui)
            w = next(x for _s, x in walk_spec(m.panel_spec())
                     if getattr(x, "attr", None) == "ph_fractal")
            assert visible(ui, w) is want, rig
        finally:
            m.stop()


def _composed_spec(mode_id):
    mode = _MODES[mode_id]()
    host = Host(mode, source=_DetSource(), res=RES, show=False, max_frames=0,
                preset=None, presets_path="unused-p.json",
                state_path="unused-s.json")
    return host.compose_spec(mode)


def _controls(mode_id):
    """(widget, gated) for every sweepable control on the mode's panel."""
    out = []
    for _section, w in walk_spec(_composed_spec(mode_id)):
        attr = getattr(w, "attr", None)
        if attr is None or attr in SKIP:
            continue
        if not isinstance(w, (Slider, Toggle, Cycle)):
            continue
        out.append((w, getattr(w, "show_when", None) is not None))
    return out


# ----- the contract ---------------------------------------------------------

@pytest.mark.parametrize("mode_id", sorted(_MODES))
def test_every_visible_control_is_perceptible(mode_id, tmp_path):
    """visible ⇒ perceptible: in its gate-ON state (boot state for ungated
    controls), every drawn control must move the picture above the floor."""
    _skip_without_gl(mode_id)
    failures = []
    for w, gated in _controls(mode_id):
        state = dict(GATE_ON[w.attr]) if gated else {}
        state.update(ON_EXTRA.get((mode_id, w.attr), {}))
        rig = SCENE_GATED.get(w.attr, mode_id)
        if w.attr in ENGINE_GATED:
            rig = ENGINE_GATED[w.attr]
            if not _engine_available(rig):
                continue              # no GPU here (CI): the OFF side still runs
        d = _max_diff(rig, state, w.attr,
                      _candidates(w, on_check=True), tmp_path)
        if d < FLOOR:
            failures.append(f"{w.attr} ({w.label}) in {state or 'base'}: "
                            f"{d:.3f} < {FLOOR}")
    assert not failures, (
        f"[{mode_id}] controls the panel draws but the picture ignores "
        f"(hide them with show_when, or fix the wiring):\n  "
        + "\n  ".join(failures))


@pytest.mark.parametrize("mode_id", sorted(_MODES))
def test_gated_controls_are_dead_exactly_where_hidden(mode_id, tmp_path):
    """gated-off ⇒ imperceptible: where a show_when gate hides a control
    (the boot state, for every current gate), the control must truly move
    nothing — otherwise the gate is hiding a live control."""
    _skip_without_gl(mode_id)
    failures = []
    for w, gated in _controls(mode_id):
        if not gated:
            continue
        assert w.attr in GATE_ON, (
            f"[{mode_id}] {w.attr} declares show_when but has no gate-ON "
            f"state registered here — add one so both sides stay tested")
        off = dict(GATE_OFF.get(w.attr, {}))
        d = _max_diff(mode_id, off, w.attr,
                      _candidates(w, on_check=False), tmp_path)
        if d >= FLOOR:
            failures.append(f"{w.attr} ({w.label}) in {off or 'base'}: "
                            f"{d:.3f} in the hidden state — the gate is "
                            f"hiding a live control")
    assert not failures, f"[{mode_id}]:\n  " + "\n  ".join(failures)


@pytest.mark.parametrize("mode_id", sorted(_MODES))
def test_gate_states_match_visibility(mode_id):
    """The show_when predicates agree with the states the sweep uses: hidden
    in the registered gate-OFF state, shown in the registered gate-ON state.
    Pure spec — no rendering — so it also covers the mic-gated Sens row."""
    for w, gated in _controls(mode_id):
        if not gated:
            continue
        off_state = GATE_OFF.get(w.attr, {})
        assert not visible(SimpleNamespace(**off_state), w), \
            f"[{mode_id}] {w.attr} should hide in {off_state or 'the base state'}"
        on = SimpleNamespace(**GATE_ON[w.attr])
        assert visible(on, w), \
            f"[{mode_id}] {w.attr} should draw in {GATE_ON[w.attr]}"
    # the one hardware-gated row the render sweep must not exercise
    if mode_id == "particles":
        sens = next(w for _s, w in walk_spec(_composed_spec(mode_id))
                    if getattr(w, "attr", None) == "sens")
        assert not visible(SimpleNamespace(), sens)
        assert visible(SimpleNamespace(audio=True), sens)
