"""Pinch knobs: grab one slider per hand in the air.

A mode marks at most one `Slider` per hand in its panel spec
(`Slider(..., hand="L")` or `hand="R"`). While Hands and Pinch knobs are
both on:

- a pinch held for `GRAB_HOLD_S` grabs that hand's slider;
- the hand's height since the grab moves it (up is more): `TRAVEL` frame
  heights of lift cover the slider's whole range, and the value follows
  with a `LAG_S` lag so a twitch is not a jump;
- opening the hand lets go, and the value stays where it is.

A slider is also let go when its hand is lost, when its row leaves the
panel, and when anything else writes it (a look, a key, the mouse: the other
writer wins). After any of those the hand has to open before it can grab
again, so a pinch that is still closed does not snatch the slider back.

Only a `Slider` has a `hand` field. A pinch can therefore never step a
cycle or flip a toggle, the controls that swap the whole picture at once.

A dancer's hands are not grabbing. To arm, the pinch must be closed on a
hand that is facing the camera (`FACING_MIN`: an edge-on hand's thumb and
index overlap on screen without touching) and nearly still
(`ARM_SPEED_MAX`), for the whole hold. Once a slider is held, the hand may
move as fast as it likes.

Every write goes through one function, `PinchKnobs.write(state, widget,
value)`, which defaults to setting the UI attribute the panel itself sets.
`update` returns the grabs and releases as events, so the shell can show
them and whoever else is driving (the autopilot) can stand down.
"""
from __future__ import annotations

import math

from .hands import SIDES
from .panelspec import Slider, quantise, visible, walk_spec

GRAB_HOLD_S = 0.3     # a pinch held this long grabs
LAG_S = 0.15          # the slider trails the hand by about this much
TRAVEL = 0.4          # frame heights of hand travel for the slider's full range
PINCH_ON = 0.8        # pinch at or above this counts as closed
PINCH_OFF = 0.4       # pinch at or below this lets go
FACING_MIN = 0.5      # arming needs the hand at least this flat to the camera
ARM_SPEED_MAX = 0.4   # ...and slower than this, in frame heights per second

SETTLE = 0.005        # within this fraction of the range, land on the target

_DT_MAX = 0.25


def hand_sliders(spec):
    """{"L": slider, "R": slider} for the sliders a spec marks with `hand`.
    Raises ValueError for a second slider on one hand or an unknown hand."""
    out = {}
    for _section, w in walk_spec(spec):
        side = getattr(w, "hand", None)
        if side is None:
            continue
        if side not in SIDES or not isinstance(w, Slider):
            raise ValueError("hand=%r on %r: a hand knob is a Slider with "
                             "hand 'L' or 'R'" % (side, getattr(w, "attr", w)))
        if side in out:
            raise ValueError("two sliders for hand %s: %s and %s"
                             % (side, out[side].attr, w.attr))
        out[side] = w
    return out


def tag_hands(spec, **by_hand):
    """Mark sliders as hand knobs by attr: `tag_hands(spec, L="curl",
    R="fade")`. For a spec built by a shared function the mode does not
    own. Returns the spec."""
    sliders = {w.attr: w for _s, w in walk_spec(spec) if isinstance(w, Slider)}
    for side, attr in by_hand.items():
        if side not in SIDES:
            raise ValueError("unknown hand %r" % (side,))
        if attr not in sliders:
            raise ValueError("no slider %r to give hand %s" % (attr, side))
        sliders[attr].hand = side
    hand_sliders(spec)                      # one per hand, checked once here
    return spec


def _set_attr(state, widget, value):
    setattr(state, widget.attr, value)


class _Held:
    __slots__ = ("w", "v0", "y0", "value", "seen")


class PinchKnobs:
    """The grab / move / release state for both hands. Call `bind(spec)`
    when the panel changes and `update(hands, state)` once a frame."""

    def __init__(self, write=None, facing_min=FACING_MIN,
                 arm_speed_max=ARM_SPEED_MAX):
        self.write = write or _set_attr
        self.facing_min, self.arm_speed_max = facing_min, arm_speed_max
        self._knob = {}
        self._held = {}
        self._armed = {}
        self._wait_open = set()             # hands that must open before arming
        self._t = None

    # -- the panel --
    def bind(self, spec):
        """Take the hand sliders of a (new) panel spec. Anything held is
        let go: its slider may not exist on this panel."""
        self._knob = hand_sliders(spec)
        self._wait_open.update(self._held)
        self._held.clear()
        self._armed.clear()

    def knob(self, side):
        """The slider this hand can grab on the current panel, or None."""
        return self._knob.get(side)

    def held(self, side):
        """The slider this hand is holding right now, or None."""
        h = self._held.get(side)
        return h.w if h is not None else None

    def arming(self, side):
        """0..1: how far through the hold a closing pinch is."""
        t0 = self._armed.get(side)
        if t0 is None or self._t is None:
            return 0.0
        return min(max((self._t - t0) / GRAB_HOLD_S, 0.0), 1.0)

    # -- one frame --
    def update(self, hands, state):
        """Advance both hands. Returns the events of this frame as
        (kind, side, slider, value) with kind "grab" or "release"."""
        now = hands.t
        dt = 0.0 if self._t is None else min(max(now - self._t, 0.0), _DT_MAX)
        self._t = now
        events = []
        for side in SIDES:
            hand = hands[side]
            held = self._held.get(side)
            if held is not None:
                self._hold(side, held, hand, state, dt, events)
            else:
                self._arm(side, hand, state, now, events)
        return events

    def release_all(self, state):
        """Let go of everything (Hands or Pinch knobs switched off)."""
        events = [("release", side, h.w, getattr(state, h.w.attr, h.value))
                  for side, h in self._held.items()]
        self._wait_open.update(self._held)
        self._held.clear()
        self._armed.clear()
        return events

    def _arm(self, side, hand, state, now, events):
        w = self._knob.get(side)
        if not hand.on or hand.pinch <= PINCH_OFF:
            self._wait_open.discard(side)
        ready = (w is not None and hand.tracked
                 and side not in self._wait_open
                 and hand.pinch >= PINCH_ON
                 and hand.facing >= self.facing_min
                 and hand.speed <= self.arm_speed_max
                 and visible(state, w))
        if not ready:
            self._armed.pop(side, None)
            return
        t0 = self._armed.setdefault(side, now)
        if now - t0 < GRAB_HOLD_S:
            return
        del self._armed[side]
        held = _Held()
        held.w, held.y0 = w, hand.y
        held.v0 = held.value = held.seen = float(getattr(state, w.attr))
        self._held[side] = held
        events.append(("grab", side, w, held.value))

    def _hold(self, side, held, hand, state, dt, events):
        w = held.w
        current = getattr(state, w.attr, None)
        let_go = (not hand.on
                  or (hand.tracked and hand.pinch <= PINCH_OFF)
                  or current != held.seen          # someone else wrote it
                  or not visible(state, w))
        if let_go:
            del self._held[side]
            self._wait_open.add(side)       # cleared once the hand is open
            events.append(("release", side, w, current))
            return
        if hand.tracked:
            target = held.v0 + (held.y0 - hand.y) * (w.hi - w.lo) / TRAVEL
            target = min(max(target, w.lo), w.hi)
            held.value += (target - held.value) * (1.0 - math.exp(-dt / LAG_S))
            if abs(target - held.value) <= SETTLE * (w.hi - w.lo):
                held.value = target         # reach the end, not approach it
        self.write(state, w, quantise(w, held.value))
        held.seen = getattr(state, w.attr)
