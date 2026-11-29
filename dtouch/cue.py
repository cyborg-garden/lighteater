"""Cues: a small timeline an agent writes and the loop plays on time.

A model takes seconds to decide and the picture runs at frame rate, so
anything that has to land on time is written down first and played by a
scheduler on the loop thread. A cue file is a JSON list. Each cue has `at`
(seconds from the start of the list) and exactly one action:

    [
      {"at": 0,  "mode": "physarum"},
      {"at": 1,  "look": "veinwork"},
      {"at": 4,  "set":  {"physarum.gain": 1.8, "signal.glitch": true}},
      {"at": 6,  "ramp": {"physarum.exposure": 4.0}, "over": 12},
      {"at": 20, "do":   "physarum.burst"}
    ]

- ``set``   parameter ids to values. An optional ``glide`` (seconds) slides
            the sliders there; switches land at once.
- ``ramp``  slider ids to targets, reached ``over`` that many seconds.
- ``look``  recall a look by name (the owning mode is switched to first).
- ``mode``  switch mode.
- ``do``    run a named command.

``note`` is free text and is ignored. An object with a ``cues`` list (and an
optional ``title``) is accepted in place of the bare list.

`parse_cues` checks the shape only. The control core checks every id, value,
look, mode and command against the running instrument before it plays one
(`ControlCore.check_cues`), following the mode the list itself puts the
instrument in from cue to cue. Cues go through the same doors as a live
call: the flash budget, the slew limit and the pilot lease all apply, so a
cue that fires while a person is flying is refused and the clock keeps
running. Playing a list while another plays replaces it, and the reply
says so.

`Scheduler.tick(dt)` has the autopilot's shape: advance a clock, return what
is due. It holds no reference to the instrument.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, List

from . import renames

KINDS = ("set", "ramp", "look", "mode", "do")
_EXTRA = {"at", "over", "glide", "note"}
MAX_CUES = 5000
MAX_SECONDS = 24 * 3600.0


class CueError(ValueError):
    """A cue list that cannot be played; the message names the cue."""


@dataclass
class Cue:
    index: int            # position in the file, for messages
    at: float             # seconds from the start
    kind: str             # one of KINDS
    value: Any            # dict for set/ramp, str for look/mode/do
    seconds: float = 0.0  # glide (set) or over (ramp)

    def describe(self):
        d = {"index": self.index, "at": self.at, self.kind: self.value}
        if self.seconds:
            d["over" if self.kind == "ramp" else "glide"] = self.seconds
        return d


def _seconds(raw, what, index, minimum=0.0):
    if isinstance(raw, bool) or not isinstance(raw, (int, float)):
        raise CueError("cue %d: %s must be a number of seconds" % (index, what))
    v = float(raw)
    if not math.isfinite(v) or v < minimum or v > MAX_SECONDS:
        raise CueError("cue %d: %s must be between %g and %g seconds"
                       % (index, what, minimum, MAX_SECONDS))
    return v


def _parse_one(i, raw) -> Cue:
    """One cue from parsed JSON. Raises `CueError` naming the cue."""
    if not isinstance(raw, dict):
        raise CueError("cue %d: a cue is an object like "
                       '{"at": 0, "look": "veinwork"}' % i)
    unknown = set(raw) - set(KINDS) - _EXTRA
    if unknown:
        raise CueError("cue %d: unknown key %s (a cue has at, plus one of %s)"
                       % (i, ", ".join(sorted(map(str, unknown))),
                          ", ".join(KINDS)))
    if "at" not in raw:
        raise CueError("cue %d: missing at (seconds from the start)" % i)
    at = _seconds(raw["at"], "at", i)
    kinds = [k for k in KINDS if k in raw]
    if len(kinds) != 1:
        raise CueError("cue %d: needs exactly one of %s" % (i, ", ".join(KINDS)))
    kind = kinds[0]
    value, seconds = raw[kind], 0.0
    if kind in ("set", "ramp"):
        if not isinstance(value, dict) or not value:
            raise CueError('cue %d: %s takes an object of ids to values, like '
                           '{"physarum.gain": 1.8}' % (i, kind))
        if not all(isinstance(k, str) for k in value):
            raise CueError("cue %d: parameter ids are strings" % i)
        # a renamed mode's old ids (lag.depth) read as the new ones
        value = {renames.scoped(k): v for k, v in value.items()}
        if kind == "ramp":
            if "over" not in raw:
                raise CueError("cue %d: ramp needs over (seconds)" % i)
            seconds = _seconds(raw["over"], "over", i, minimum=0.0)
        elif "glide" in raw:
            seconds = _seconds(raw["glide"], "glide", i)
    else:
        if not isinstance(value, str) or not value.strip():
            raise CueError("cue %d: %s takes a name" % (i, kind))
        value = value.strip()
        if kind == "mode":
            value = renames.mode_id(value)
        elif kind == "do":
            value = renames.scoped(value)
    if kind != "ramp" and "over" in raw:
        raise CueError("cue %d: over belongs to ramp" % i)
    if kind != "set" and "glide" in raw:
        raise CueError("cue %d: glide belongs to set" % i)
    return Cue(i, at, kind, value, seconds)


def parse_cues(obj, problems=None) -> List[Cue]:
    """A cue list from parsed JSON, sorted by time.

    Raises `CueError` at the first cue with a broken shape. With a
    `problems` list, every such cue is recorded there as ``(index,
    message)`` and left out, and the cues that do parse are returned: a
    rehearsal gets every problem in one pass. A file that is not a cue list
    at all raises either way."""
    if isinstance(obj, dict) and isinstance(obj.get("cues"), list):
        obj = obj["cues"]
    if not isinstance(obj, list):
        raise CueError("a cue file is a JSON list of cues")
    if len(obj) > MAX_CUES:
        raise CueError("too many cues (%d, the limit is %d)" % (len(obj), MAX_CUES))
    cues = []
    for i, raw in enumerate(obj):
        try:
            cues.append(_parse_one(i, raw))
        except CueError as e:
            if problems is None:
                raise
            problems.append((i, str(e)))
    cues.sort(key=lambda c: (c.at, c.index))
    return cues


class Scheduler:
    """Plays a cue list against a clock it is handed in steps."""

    def __init__(self):
        self.cues: List[Cue] = []
        self.playing = False
        self.t = 0.0
        self._i = 0
        self.title = ""

    def load(self, cues, title=""):
        """Start playing `cues` from zero. Replaces any list in progress."""
        self.cues = list(cues)
        self.title = str(title or "")
        self.t, self._i = 0.0, 0
        self.playing = bool(self.cues)

    def stop(self):
        was = self.playing
        self.playing = False
        return was

    @property
    def duration(self):
        return max((c.at + (c.seconds if c.kind == "ramp" else 0.0)
                    for c in self.cues), default=0.0)

    def tick(self, dt):
        """Advance by `dt` seconds; return the cues that are now due, in
        order. The first tick returns the cues at zero."""
        if not self.playing:
            return []
        self.t += max(float(dt), 0.0)
        due = []
        while self._i < len(self.cues) and self.cues[self._i].at <= self.t:
            due.append(self.cues[self._i])
            self._i += 1
        if self._i >= len(self.cues) and self.t >= self.duration:
            self.playing = False
        return due

    def info(self):
        nxt = self.cues[self._i].at if self._i < len(self.cues) else None
        return {"playing": self.playing, "title": self.title,
                "position_s": round(self.t, 3), "next_at": nxt,
                "fired": self._i, "total": len(self.cues),
                "duration_s": round(self.duration, 3)}
