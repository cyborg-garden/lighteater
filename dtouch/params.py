"""Parameters by id: read and write any control without the panel.

Every control is declared once as data (dtouch.panelspec) and its live value
is an attribute on the shared UI state (dtouch.uistate). This module gives
each one a stable public id and the three operations a remote surface needs:
describe it, read it, write it. No window toolkit, no sockets.

Ids are ``<scope>.<key>``:

- scope is the mode id (``particles``, ``dithergirl``, ``physarum``,
  ``bender``), ``signal`` for the shared post-FX rack, or ``global`` for the
  shell's own rows (sound, record, mirror, output size);
- key is the name the control already has in a saved look (its store key),
  so ``particles.curl_amp`` is the Flow slider whose look key is
  ``curl_amp``.

Values travel by VALUE, never by index: a Cycle reads and writes its option
(``"fingers"``), a Toggle a bool, a Slider a number.

State the panel does not draw (physarum's ink paper and mirror fold, the
autopilot, the overlay state, blackout) is declared as an `AgentParam`: it
has an id, a type and a tip like any control, and it gets no panel row.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Callable, List, Optional

from .panelspec import (Cycle, Param, Section, Slider, Toggle, quantise,
                        visible, walk_spec)

SIGNAL = "signal"
GLOBAL = "global"

# Shell-owned state. These attrs are `global.*` wherever a mode's panel puts
# the row (Dither and Bender draw Mirror and Output inside SOURCE).
GLOBAL_ATTRS = frozenset({"audio", "sens", "record", "mirror", "res_idx"})

# A slider crosses its whole range in no less than this, however it is asked.
# A tenth of the range then takes 0.2 s each way, which keeps a parameter
# swung back and forth under three full swings a second.
SLEW_FULL_RANGE_S = 2.0

# Plain-words tips for the controls whose panel row carries none.
TIPS = {
    "particles.matte": "What counts as the subject the particles gather on.",
    "particles.video_bg": "Show the raw camera picture behind the particles.",
    "particles.palette": "The colour scheme of the particles.",
    "particles.attract_speed": "How fast particles are drawn toward the subject.",
    "particles.flock": "The cloud moves as a shoal. Cohere, Align and Separate "
                       "act only while this is on.",
    "dithergirl.input": "Dither the live camera or the loaded still image. "
                        "still needs one loaded at launch (run --still PATH).",
    "dithergirl.matte": "Dither only the subject, picked this way. Off dithers "
                        "the whole frame.",
    "dithergirl.algorithm": "The dithering method: ordered patterns, error "
                            "diffusion, or ASCII characters.",
    "dithergirl.palette": "The ink and paper colours.",
    "physarum.video_bg": "Show the raw camera picture behind the mold.",
    "sand.tint": "The sand's colour, by number: 0 white, 1 gold, 2 ochre.",
    "signal.glitch": "The circuit-bent rack: colour bleed, scan drift, bit "
                     "crush and dither. Every signal control acts only while "
                     "this is on.",
    "signal.scanlines": "Dark CRT-style lines across the picture.",
    "global.audio": "Sound react: the microphone drives the picture. It opens "
                    "the mic, so a person turns it on.",
    "global.record": "Record the clean output (no panel, no HUD) to an mp4 in "
                     "the recordings folder.",
    "global.mirror": "Flip the camera left to right, like a mirror.",
    "global.res": "Output size. It resizes the window, so only a person "
                  "changes it.",
}

# What a gated control waits on, by id. Used only to word the reply when a
# value is set while its row is gated off; the gate itself is the widget's
# own `show_when`.
NEEDS = {
    "particles.video_mix": "particles.video_bg",
    "particles.cohere": "particles.flock",
    "particles.align": "particles.flock",
    "particles.separate": "particles.flock",
    "physarum.video_mix": "physarum.video_bg",
    "signal.dither": "signal.glitch",
    "signal.pixel": "signal.glitch",
    "signal.bits": "signal.glitch",
    "signal.gamma": "signal.glitch",
    "signal.bias": "signal.glitch",
    "signal.chroma": "signal.glitch",
    "signal.drift": "signal.glitch",
    "signal.crush": "signal.glitch",
    "signal.scanlines": "signal.glitch",
    "signal.melt": "signal.mosh",
    "signal.hold": "signal.mosh",
    "global.sens": "global.audio",
    "global.hand_knobs": "global.hands",
    "physarum.pen": "global.hands",
    "physarum.pen_weight": "physarum.pen",
    "physarum.pen_dry": "physarum.pen",
    "physarum.pen_feed": "physarum.pen",
}

# Switches that change no picture, so they take no flash budget.
NO_PICTURE_SWITCHES = frozenset({"global.record", "global.audio",
                                 "global.hands", "global.hand_knobs"})

# Controls an agent may read and may not write, and why.
LOCKED = {
    "global.res": "output size is a person's call: it resizes the window. "
                  "Change it on the panel.",
}


@dataclass
class AgentParam:
    """State with an id and no panel row.

    `get()` returns the current value; `set(value)` writes it. `scene_change`
    marks a write that swaps the whole picture, which the control core lands
    through the shared flash budget.
    """
    key: str
    type: str                          # "toggle" | "cycle" | "slider"
    label: str
    tip: str
    get: Callable[[], Any]
    set: Callable[[Any], None]
    options: Optional[list] = None
    lo: Optional[float] = None
    hi: Optional[float] = None
    default: Any = None
    scene_change: bool = False
    # when only some values swap the picture: value -> bool (blackout OFF
    # takes the budget, ON is an immediate cut)
    scene_when: Optional[Callable[[Any], bool]] = None
    saved: bool = False                # captured into a saved look
    # does it act right now? None means always. With `needs` (the id it
    # waits on) and `idle_note` (the words for a reply), this is the
    # AgentParam's version of a panel row's `show_when`.
    active: Optional[Callable[[], bool]] = None
    needs: Optional[str] = None
    idle_note: Optional[str] = None


@dataclass
class ParamDef:
    """One addressable parameter: everything `describe` says about it."""
    id: str
    scope: str
    key: str
    type: str                          # "slider" | "toggle" | "cycle" | "number"
    label: str
    tip: str = ""
    section: Optional[str] = None
    lo: Optional[float] = None
    hi: Optional[float] = None
    step: Optional[float] = None
    options: Optional[list] = None
    default: Any = None
    scene_change: bool = False
    saved: bool = True
    agent_only: bool = False
    gated: bool = False
    needs: Optional[str] = None
    idle_note: Optional[str] = None    # the words when it is set while idle
    locked: Optional[str] = None
    widget: Any = field(default=None, repr=False)
    agent: Optional[AgentParam] = field(default=None, repr=False)

    @property
    def max_slew_per_s(self):
        if (self.type not in ("slider", "number") or self.lo is None
                or self.hi is None):
            return None
        return (self.hi - self.lo) / SLEW_FULL_RANGE_S

    def describe(self):
        d = {"id": self.id, "type": self.type, "label": self.label,
             "tip": self.tip, "section": self.section}
        if self.type in ("slider", "number"):
            d["min"], d["max"], d["step"] = self.lo, self.hi, self.step
            if self.max_slew_per_s is not None:
                d["max_slew_per_s"] = round(self.max_slew_per_s, 6)
        if self.options is not None:
            d["options"] = list(self.options)
        d["default"] = self.default
        d["scene_change"] = self.scene_change
        d["saved_in_looks"] = self.saved
        d["agent_only"] = self.agent_only
        d["gated"] = self.gated
        if self.needs:
            d["needs"] = self.needs
        if self.locked:
            d["locked"] = self.locked
        return d


def one_line(text):
    """A tip as a single line of plain words."""
    return " ".join(str(text or "").split())


def _slug(text):
    return "".join(c if c.isalnum() else "_" for c in str(text).lower()).strip("_")


def param_key(w):
    """The public key of a spec widget: its look key when it has one. An
    unsaved Cycle is named by its panel label (``res``, ``input``,
    ``quality``), never by its index attribute."""
    if getattr(w, "save_key", None):
        return w.save_key
    attr = w.attr
    if isinstance(w, Cycle) and attr.endswith("_idx"):
        return _slug(w.key or w.label)
    return attr


def param_scope(section, w, mode_id):
    if section is not None and section.store == SIGNAL:
        return SIGNAL
    if section is None or w.attr in GLOBAL_ATTRS:
        return GLOBAL
    return mode_id


def _bare_state():
    from .uistate import UIState
    return UIState(1920, 1080, [""], [""], [""])


def _default_for(w, mode, bare):
    """The control's default, by value: the mode's declared look default,
    else the value the mode seeds on the UI state, else the shell's."""
    key = getattr(w, "store_key", None)
    defaults = getattr(mode, "DEFAULTS", None) or {}
    opts = list(w.options) if isinstance(w, Cycle) else None
    if key in defaults:
        return defaults[key]
    seeded = getattr(mode, "_UI_DEFAULTS", None) or {}
    if w.attr in seeded:
        raw = seeded[w.attr]
    elif hasattr(bare, w.attr):
        raw = getattr(bare, w.attr)
    elif isinstance(w, Toggle):
        # a switch the UI state does not carry until its owner seeds it
        # (the hands rig's Hands and Pinch knobs) starts off
        return False
    else:
        return None
    if opts is not None:
        try:
            return opts[int(raw) % len(opts)]
        except (TypeError, ValueError):
            return None
    if isinstance(w, Toggle):
        return bool(raw)
    return raw


def spec_params(mode, spec, bare=None) -> List[ParamDef]:
    """Every value widget of a composed panel spec as a `ParamDef`, in spec
    order. `mode` is a mode instance (started or not)."""
    bare = bare if bare is not None else _bare_state()
    out, seen = [], set()
    for section, w in walk_spec(spec):
        if not isinstance(w, (Slider, Toggle, Cycle, Param)):
            continue
        scope = param_scope(section, w, mode.id)
        key = param_key(w)
        pid = "%s.%s" % (scope, key)
        if pid in seen:
            continue                       # one id, one control
        seen.add(pid)
        if isinstance(w, Slider):
            kind, lo, hi, step = "slider", float(w.lo), float(w.hi), w.step
        elif isinstance(w, Toggle):
            kind, lo, hi, step = "toggle", None, None, None
        elif isinstance(w, Cycle):
            kind, lo, hi, step = "cycle", None, None, None
        else:
            kind, step = "number", None
            lo = None if w.lo is None else float(w.lo)
            hi = None if w.hi is None else float(w.hi)
        label = getattr(w, "label", None) or key
        tip = one_line(getattr(w, "tip", "") or TIPS.get(pid, ""))
        # Record, Sound react and the two hands switches change no picture
        # (hand marks go on the window only); every other toggle and every
        # cycle switches the whole frame (the panel budgets the same clicks)
        scene = kind == "cycle" or (kind == "toggle"
                                    and pid not in NO_PICTURE_SWITCHES)
        out.append(ParamDef(
            id=pid, scope=scope, key=key, type=kind, label=label, tip=tip,
            section=section.title if section is not None else None,
            lo=lo, hi=hi, step=step,
            options=list(w.options) if isinstance(w, Cycle) else None,
            default=_default_for(w, mode, bare),
            scene_change=scene, saved=bool(getattr(w, "save", True)),
            gated=getattr(w, "show_when", None) is not None,
            needs=NEEDS.get(pid), locked=LOCKED.get(pid), widget=w))
    return out


def agent_params(scope, items) -> List[ParamDef]:
    """`AgentParam` declarations as `ParamDef`s under `scope`."""
    out = []
    for a in items:
        pid = "%s.%s" % (scope, a.key)
        out.append(ParamDef(
            id=pid, scope=scope, key=a.key, type=a.type, label=a.label,
            tip=one_line(a.tip), lo=a.lo, hi=a.hi,
            options=list(a.options) if a.options is not None else None,
            default=a.default, scene_change=a.scene_change, saved=a.saved,
            agent_only=True, gated=a.active is not None, needs=a.needs,
            idle_note=a.idle_note, locked=LOCKED.get(pid), agent=a))
    return out


# ----- read / write by value -----

def read_param(state, p: ParamDef):
    """The parameter's current value, by value."""
    if p.agent is not None:
        return p.agent.get()
    w = p.widget
    raw = getattr(state, w.attr)
    if isinstance(w, Cycle):
        opts = list(w.options)
        return opts[int(raw) % len(opts)]
    if isinstance(w, Toggle):
        return bool(raw)
    return float(raw)


def is_visible(state, p: ParamDef):
    """Does the control act right now (its panel row would be drawn)?"""
    if p.widget is None:
        active = p.agent.active if p.agent is not None else None
        return True if active is None else bool(active())
    return bool(visible(state, p.widget))


_TRUE = {"1", "true", "on", "yes", "y"}
_FALSE = {"0", "false", "off", "no", "n"}


class BadValue(ValueError):
    """A value the parameter cannot take; the message says what it can."""


def coerce(p: ParamDef, raw):
    """Turn a requested value (JSON or CLI text) into one the parameter can
    hold. Returns ``(value, clamped)``; raises `BadValue` with the allowed
    range or options."""
    if p.type == "toggle":
        if isinstance(raw, bool):
            return raw, False
        if isinstance(raw, (int, float)) and raw in (0, 1):
            return bool(raw), False
        text = str(raw).strip().lower()
        if text in _TRUE:
            return True, False
        if text in _FALSE:
            return False, False
        raise BadValue("%s is on or off (true/false)" % p.id)
    if p.type == "cycle":
        opts = list(p.options or [])
        if raw in opts and not isinstance(raw, bool):
            return raw, False
        text = str(raw).strip().lower()
        for o in opts:
            if str(o).lower() == text:
                return o, False
        raise BadValue("%s takes one of: %s"
                       % (p.id, ", ".join(str(o) for o in opts)))
    # slider / number
    if isinstance(raw, bool):
        raise BadValue("%s takes a number" % p.id)
    try:
        num = float(raw)
    except (TypeError, ValueError):
        raise BadValue("%s takes a number" % p.id)
    if not math.isfinite(num):
        raise BadValue("%s takes a finite number" % p.id)
    if p.lo is None or p.hi is None:
        return num, False
    clamped = min(max(num, p.lo), p.hi)
    w = p.widget
    if w is not None and getattr(w, "step", None):
        clamped = float(quantise(w, clamped))
    return clamped, clamped != num and not (
        w is not None and getattr(w, "step", None)
        and p.lo <= num <= p.hi)


def write_param(state, p: ParamDef, value):
    """Write an already-coerced value."""
    if p.agent is not None:
        p.agent.set(value)
        return
    w = p.widget
    if isinstance(w, Cycle):
        setattr(state, w.attr, list(w.options).index(value))
    elif isinstance(w, Toggle):
        setattr(state, w.attr, bool(value))
    else:
        setattr(state, w.attr, float(value))

