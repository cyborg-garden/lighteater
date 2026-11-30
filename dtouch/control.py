"""ControlCore: the instrument's remote surface, with no network in it.

One object over a `Host` that anything can drive: the loopback server
(dtouch.server), the `lighteater` command, a test, another view. It
describes itself, reads and writes any parameter by id, runs named
commands, switches modes and looks, plays cue lists, reports status and
hands back the picture so an agent can see what it made.

    core = ControlCore(host)            # attaches as host.control
    core.describe()                     # modes, parameters, commands, looks
    core.set("physarum.gain", 1.8, glide_seconds=4)
    core.snapshot()["data"]             # PNG bytes of the clean output
    core.change(over=2.5)               # how far the picture moved in 2.5 s

The one rule about threads
--------------------------
The loop owns the instrument. Every request, read or write, is put in an
inbox and handled when the loop drains it: once per frame, on the loop
thread (`Host._control_pump` calls `pump`). A caller on another thread gets
its reply when that frame comes round. Nothing here touches the UI state,
the registry or a renderer from any other thread.

What a write goes through
-------------------------
- The pilot lease. A person's touch pauses the agent until they hand back
  (`Host.pilot`); while they fly, an agent's writes are refused with the
  reason. The autopilot holds the controls the same way: when either takes
  over, the agent's glides stop where they are and its changes still
  waiting on the flash budget are dropped.
- The slew limit. A slider moves no faster than its whole range in
  `SLEW_FULL_RANGE_S` seconds, so a set becomes a glide and the reply says
  when it lands.
- The flash budget. A cycle, a toggle, a look, a mode or a gated command
  swaps the whole picture, so it takes the shell's one-change-per-half-
  second budget. If the budget is busy the change waits its turn and the
  reply says so.
- The output flash limiter (dtouch.flashguard), last and always.

Every reply says plainly what happened: ``result`` is ``applied``,
``gliding``, ``deferred`` or ``refused``, with a ``message`` in words.

Who is asking
-------------
Every write takes an ``actor``: ``"agent"`` (the default) or ``"human"``.
This object trusts the caller to say which; it has no network in it. The
server sets it from the credential a request carries, never from the
request itself (`dtouch.server`). ``"human"`` lifts the pilot lease, the
slew limit and the agent-only refusals. It does not lift consent to the
microphone: that is checked for every caller, and again where the device
is opened (`Host._open_mic`).
"""
from __future__ import annotations

import collections
import difflib
import io
import math
import queue
import threading
import time
from typing import Any, Dict, List, Optional

import numpy as np

from . import presets as _presets
from . import renames
from .consent import mic_allowed
from .cue import CueError, Scheduler, parse_cues
from .flashguard import MAX_FLASHES_PER_S
from .params import (BadValue, AgentParam, ParamDef, SLEW_FULL_RANGE_S,
                     agent_params, coerce, is_visible, one_line, read_param,
                     spec_params, write_param)
from .panelspec import quantise

PROTOCOL = 1
FRAME_S = 1.0 / 30.0          # a glide shorter than this lands at once
DT_MAX = 0.25                 # the most one pump may advance a glide or a cue
SCENE_QUEUE_MAX = 8           # full-frame changes that may wait their turn
EVENTS_MAX = 512
GLIDE_MAX_S = 3600.0
CALL_TIMEOUT_S = 5.0
# The picture history `change` reads: one small signature of the frame
# every HISTORY_EVERY_S, kept for HISTORY_KEEP_S (about 7 KB each). Each
# end of a comparison is the mean over CHANGE_WINDOW_S, so a picture that
# moves within a look reads as one picture and a change of look stands out.
HISTORY_EVERY_S = 0.125
HISTORY_KEEP_S = 40.0
CHANGE_WINDOW_S = 0.5
BASELINE_SPANS = 5
CHANGE_MAX_S = 30.0
TONE_GRID = (18, 32)          # rows, columns of blocks for a frame's tone
TEXTURE_GRID = (6, 8)         # and, coarser, for its texture
TEXTURE_WEIGHT = 0.5          # texture counts half as much as tone
COLOUR_BINS = (12, 4, 8)      # hue, saturation, value bins of `colours`
GRAIN_EDGES = (0, 2, 4, 8, 16, 32, 64, 256)   # step sizes of `grain`

# Commands an agent may not run, and what to do instead. A person (or a view
# acting for one) may run any of them.
AGENT_DENIED = {
    "app.quit": "quit is a person's double press; use stop to end a session "
                "you started",
    "pilot.handback": "only a person hands the controls back",
    "preset.save": "saving a look is a panel action",
    "param.prev": "use set with a parameter id",
    "param.next": "use set with a parameter id",
    "param.down": "use set with a parameter id",
    "param.up": "use set with a parameter id",
    "param.down.big": "use set with a parameter id",
    "param.up.big": "use set with a parameter id",
}
MIC_COMMANDS = ("audio.toggle",)
# How long a parameter or command cue waits after the cue that switches to
# its mode: the switch takes the flash budget and lands on the next frame.
MODE_SETTLE_S = 1.0

# run.py's historical spelling of the particles mode
# Other names a mode answers to: the launcher's `flow`, and each renamed
# mode's old id (dtouch.renames).
MODE_ALIASES = dict({"flow": "particles"}, **renames.MODES)

HANDBACK = {"key": "T", "command": "lighteater handback"}


def _ok(result, message, **kw):
    d = {"ok": True, "result": result, "message": message}
    d.update(kw)
    return d


def _refused(error, reason, **kw):
    d = {"ok": False, "result": "refused", "error": error, "reason": reason,
         "message": "refused: " + reason}
    d.update(kw)
    return d


def _fmt(v):
    if isinstance(v, bool):
        return "on" if v else "off"
    if isinstance(v, float):
        return ("%.4f" % v).rstrip("0").rstrip(".")
    return str(v)


def _num(v):
    """A value as it goes out in a reply: floats without the float noise."""
    return round(v, 6) if isinstance(v, float) else v


def _look_glitch(cfg):
    """Does this stored look turn the glitch rack on? A look keeps the rack
    under "signal" (DESIGN.md §7) and reads it the way applying it does
    (`bool`); a look with no such block says no."""
    signal = cfg.get("signal") if isinstance(cfg, dict) else None
    return isinstance(signal, dict) and bool(signal.get("glitch"))


class Ticket:
    """One request waiting in the inbox; `reply` is set when the loop has
    handled it."""

    def __init__(self, op, params):
        self.op, self.params = op, params
        self.reply = None
        self._done = threading.Event()
        self._lock = threading.Lock()
        self._state = "queued"           # queued -> taken | withdrawn

    def take(self):
        """The loop is about to handle this. False when the caller withdrew
        it first: a withdrawn request is never run."""
        with self._lock:
            if self._state != "queued":
                return False
            self._state = "taken"
            return True

    def withdraw(self):
        """The caller stops waiting. True when the request was still queued
        and now never runs; False when the loop already has it."""
        with self._lock:
            if self._state != "queued":
                return False
            self._state = "withdrawn"
            return True

    @property
    def withdrawn(self):
        return self._state == "withdrawn"

    def resolve(self, reply):
        self.reply = reply
        self._done.set()

    def wait(self, timeout=None):
        return self._done.wait(timeout)

    @property
    def done(self):
        return self._done.is_set()


class _Glide:
    __slots__ = ("p", "start", "target", "dur", "t", "last")

    def __init__(self, p, start, target, dur):
        self.p, self.start, self.target, self.dur = p, start, target, dur
        self.t = 0.0
        self.last = start


class ControlCore:
    """The instrument's control surface over one `Host`. See the module
    docstring; `OPS` lists what it answers."""

    OPS = ("describe", "status", "get", "set", "do", "mode", "look",
           "snapshot", "change", "watch", "cue", "handback", "stop")

    def __init__(self, host, clock=time.monotonic, wall=time.time):
        self.host = host
        self._clock, self._wall = clock, wall
        self._inbox = queue.Queue()
        self._loop_thread = None
        self.ready = threading.Event()      # the loop has pumped at least once
        self.closed = threading.Event()     # the loop has ended
        self._last_pump = None
        self._glides: Dict[str, _Glide] = {}
        self._scene_q = collections.deque()     # (label, run) waiting on the budget
        self._events = collections.deque(maxlen=EVENTS_MAX)
        self._seq = 0
        self.cues = Scheduler()
        self.agent_seen = False             # an agent has acted this session
        self._pilot_was = None              # who flew at the last pump
        self._tables = {}                   # mode id -> static param table
        self._safe = {}                     # mode id -> its safe look
        self._live = None                   # (spec, mode, table, by id)
        self._small = None                  # last frame, subsampled (motion)
        self._motion = 0.0
        self._history = collections.deque()  # (time, signature), oldest first
        host.control = self

    # ------------------------------------------------------------------
    # inbox
    # ------------------------------------------------------------------
    def post(self, op, **params):
        """Queue a request and return its `Ticket` without waiting."""
        t = Ticket(op, params)
        if self.closed.is_set():
            t.resolve(self._not_running())
        else:
            self._inbox.put(t)
        return t

    def call(self, op, timeout=CALL_TIMEOUT_S, **params):
        """Queue a request and wait for the loop's reply. On the loop
        thread itself it is handled at once (the scheduler, a test that
        pumps by hand)."""
        if threading.get_ident() == self._loop_thread:
            return self._execute(op, params)
        t = self.post(op, **params)
        if t.wait(timeout):
            return t.reply
        if t.withdraw():
            # still in the inbox: it is taken back, so "refused" is true
            # and a caller that asks again does not act twice
            return {"ok": False, "result": "refused", "error": "timeout",
                    "reason": "the instrument did not answer in %g s; the "
                              "request was withdrawn and will not land"
                              % timeout,
                    "withdrawn": True,
                    "message": "no answer: is the instrument running? "
                               "(nothing was changed)"}
        # the loop picked it up as the wait ran out: its answer is the truth
        if t.wait(CALL_TIMEOUT_S):
            return t.reply
        return {"ok": False, "result": "unknown", "error": "timeout",
                "reason": "the instrument took the request and has not "
                          "answered; it may still land",
                "withdrawn": False,
                "message": "no answer yet: the request may still land, "
                           "check status before asking again"}

    @staticmethod
    def _not_running():
        return {"ok": False, "result": "refused", "error": "not_running",
                "reason": "the instrument is not running",
                "message": "refused: the instrument is not running"}

    def pump(self):
        """Handle everything in the inbox, then advance cues, waiting scene
        changes and glides. Called by the loop once per iteration."""
        now = self._clock()
        dt = 0.0 if self._last_pump is None else min(
            max(now - self._last_pump, 0.0), DT_MAX)
        self._last_pump = now
        self._loop_thread = threading.get_ident()
        self._measure(now)
        for _ in range(self._inbox.qsize()):
            try:
                t = self._inbox.get_nowait()
            except queue.Empty:
                break
            if not t.take():
                continue                 # its caller gave up and withdrew it
            t.resolve(self._execute(t.op, t.params))
        self._pilot_watch()
        self._tick_cues(dt)
        self._land_scene()
        self._tick_glides(dt)
        self.ready.set()

    def shutdown(self):
        """The loop has ended: answer whatever is still queued."""
        self.closed.set()
        self.ready.clear()
        self._loop_thread = None
        while True:
            try:
                self._inbox.get_nowait().resolve(self._not_running())
            except queue.Empty:
                break

    def _execute(self, op, params):
        fn = getattr(self, "_op_" + str(op), None) if op in self.OPS else None
        if fn is None:
            return _refused("unknown_op", "unknown request %r; one of: %s"
                            % (op, ", ".join(self.OPS)))
        if self.host.ui is None and op != "describe":
            return self._not_running()
        try:
            return fn(**params)
        except TypeError as e:
            return _refused("bad_request", str(e))
        except Exception as e:                       # noqa: BLE001
            # the show goes on: a request that broke is a reply, not a crash
            return {"ok": False, "result": "refused", "error": "internal",
                    "reason": "%s: %s" % (type(e).__name__, e),
                    "message": "that request failed inside the instrument"}

    # ------------------------------------------------------------------
    # public calls (each waits for the loop; see `post` to not wait)
    # ------------------------------------------------------------------
    def describe(self):
        """The whole surface as one JSON-ready dict: modes, every parameter
        with its id, type, range, options, default and tip, every command,
        the looks, the pilot and the limits."""
        if self._loop_thread is None and not self.ready.is_set():
            return self._op_describe()               # not running: static
        return self.call("describe")

    def status(self):
        """Mode, look, fps, who is flying, and brightness and motion of the
        last frame sent."""
        return self.call("status")

    def get(self, id=None):
        """One parameter's value, or every value in the active mode."""
        return self.call("get", id=id)

    def set(self, id, value, glide_seconds=0.0, actor="agent"):
        """Set a parameter. Sliders glide (slew-limited); switches take the
        flash budget. The reply says applied, gliding, deferred or refused."""
        return self.call("set", id=id, value=value,
                         glide_seconds=glide_seconds, actor=actor)

    def do(self, command, actor="agent"):
        """Run a named command."""
        return self.call("do", command=command, actor=actor)

    def mode(self, name, actor="agent"):
        """Switch mode by id or title."""
        return self.call("mode", name=name, actor=actor)

    def look(self, name, actor="agent"):
        """Recall a look by name; the owning mode is switched to first."""
        return self.call("look", name=name, actor=actor)

    def cue(self, cues=None, action="play", actor="agent"):
        """Play a cue list (parsed JSON), or ``action="stop"``."""
        return self.call("cue", cues=cues, action=action, actor=actor)

    def handback(self, actor="human"):
        """The person hands the controls to the agent."""
        return self.call("handback", actor=actor)

    def stop(self):
        """End the instrument's loop."""
        return self.call("stop")

    def watch(self, since=0):
        """Status plus the events after sequence number `since`."""
        return self.call("watch", since=since)

    def change(self, over=2.0):
        """How much the picture differs from `over` seconds ago, 0..1, and
        how much it moved by itself over the same span before that."""
        return self.call("change", over=over)

    def snapshot(self, format="png", max_width=None, quality=85):
        """The clean output frame (post-FX, pre-overlay: what the recorder
        gets) encoded as PNG or JPEG. Returns a dict with ``data`` bytes."""
        reply = self.call("snapshot")
        if not reply.get("ok"):
            return reply
        frame = reply.pop("frame")
        data, w, h, fmt = encode_frame(frame, format, max_width, quality)
        reply.update(data=data, format=fmt, width=w, height=h,
                     message="%dx%d %s of %s" % (w, h, fmt, reply.get("look")
                                                 or reply.get("mode")))
        return reply

    # ------------------------------------------------------------------
    # the pilot lease (called by the shell)
    # ------------------------------------------------------------------
    def human_touched(self, what, first):
        """A person took the controls. Everything the agent had in flight
        stops where it is. True when an agent was active (the shell says so
        on screen)."""
        dropped = [g.p.id for g in self._glides.values()]
        self._glides.clear()
        waiting = [label for label, _ in self._scene_q]
        self._scene_q.clear()
        if first or dropped or waiting:
            self._event("human_touch", what=what, pilot="human",
                        glides_stopped=dropped, changes_dropped=waiting)
        return bool(first and self.agent_seen)

    def handed_back(self, by, was_human):
        self._event("handback", by=by, pilot=self.host.pilot)

    def _pilot_watch(self):
        """Once per pump: when the autopilot has become the pilot, whoever
        switched it on, it holds the controls the way a person does.
        Everything the agent had in flight stops where it is."""
        pilot = self.host.pilot
        was, self._pilot_was = self._pilot_was, pilot
        if pilot != "auto" or was == "auto":
            return
        dropped = [g.p.id for g in self._glides.values()]
        self._glides.clear()
        waiting = [label for label, _ in self._scene_q]
        self._scene_q.clear()
        self._event("autopilot", pilot="auto", glides_stopped=dropped,
                    changes_dropped=waiting)

    def look_landing(self, name, attrs):
        """A look is about to be applied (by anyone: a key, the panel, the
        autopilot, a recall here). It wins over a glide still steering a
        control it sets: those glides stop, so the look's values hold."""
        for pid in list(self._glides):
            p = self._glides[pid].p
            hit = (getattr(p.widget, "attr", None) in attrs
                   if p.widget is not None else bool(p.saved))
            if hit:
                del self._glides[pid]
                self._event("glide_dropped", id=pid,
                            reason="look %s sets it" % name)

    def mic_refused(self, why):
        """The shell did not open the microphone (`Host._open_mic`)."""
        self._event("refused", op="microphone", error="needs_a_person",
                    reason=why, id="global.audio")

    def _lease(self, actor, allow_auto=False):
        """None when `actor` may write now, else the refusal."""
        host = self.host
        if actor == "human":
            return None
        pilot = host.pilot
        if pilot == "human":
            ago = None
            if host.human_last_touch is not None:
                ago = max(host._now() - host.human_last_touch[0], 0.0)
            when = ("%.0f s ago" % ago) if ago is not None else "earlier"
            return _refused(
                "paused",
                "a person is flying: they touched the controls %s and have "
                "not handed back" % when,
                pilot="human",
                human_last_touch_s=None if ago is None else round(ago, 1),
                handed_back_at=None, handback=dict(HANDBACK),
                hint="the person hands back with the %s key in the window "
                     "or by running `%s`; wait for status to say "
                     "pilot agent" % (HANDBACK["key"], HANDBACK["command"]))
        if pilot == "auto" and not allow_auto:
            return _refused(
                "autopilot",
                "the autopilot is flying; turn it off first with "
                "set global.autopilot off", pilot="auto")
        return None

    def _acting(self, actor):
        if actor == "human":
            self.host.human_touched("client")
        else:
            self.agent_seen = True

    # ------------------------------------------------------------------
    # parameter tables
    # ------------------------------------------------------------------
    def _shell_agent_params(self):
        host = self.host
        from .hud import OverlayState

        def set_auto(v):
            host.auto.set(bool(v))
            host.hud.toasts.hint("auto on - it plays itself, any scene key "
                                 "stops it" if v else "auto off")

        def get_overlay():
            return host.overlay.name.lower()

        def set_overlay(v):
            if v == "panel":
                host._open_panel()
            else:
                host.overlay = OverlayState[v.upper()]

        def get_flow_debug():
            fd = getattr(host, "flow_debug", None)
            return bool(fd is not None and fd.on)

        def set_flow_debug(v):
            fd = getattr(host, "flow_debug", None)
            if fd is None:
                raise BadValue("this instrument has no flow debug view")
            if bool(v) != bool(fd.on):
                fd.toggle(host.hud.toasts, host.overlay)

        def set_blackout(v):
            if bool(v) == bool(host.ps.blackout):
                return
            cmd = host.reg.get("output.blackout")
            if cmd is not None:
                cmd.run()                # the same hold and budget as SPACE
            else:
                host.ps.blackout = bool(v)
            if bool(host.ps.blackout) != bool(v):
                raise BadValue("blackout holds for half a second after it "
                               "goes on; ask again")

        return [
            AgentParam("autopilot", "toggle", "Autopilot",
                       "The instrument plays itself: new looks, casts and "
                       "mode hops on a slow cadence. While it is on, it is "
                       "the pilot.",
                       get=lambda: bool(host.auto.on), set=set_auto,
                       default=False),
            AgentParam("overlay", "cycle", "Overlay",
                       "What is drawn over the picture in the window: "
                       "nothing, the status line, or the control panel. "
                       "Snapshots and recordings never include it.",
                       get=get_overlay, set=set_overlay,
                       options=["hidden", "hud", "panel"], default="hud"),
            AgentParam("flow_debug", "toggle", "Flow debug view",
                       "A small strip in the window, bottom left: the "
                       "motion the modes read, as flow, energy and charge. "
                       "Never in the output or a recording.",
                       get=get_flow_debug, set=set_flow_debug,
                       default=False),
            AgentParam("blackout", "toggle", "Blackout",
                       "Hard black output (it is recorded). On is immediate; "
                       "off waits out a half-second hold.",
                       get=lambda: bool(host.ps.blackout), set=set_blackout,
                       default=False,
                       scene_when=lambda v: not v),
        ]

    def _mode_agent_params(self, mode):
        fn = getattr(mode, "agent_params", None)
        return list(fn()) if callable(fn) else []

    def _static_table(self, cls):
        """The parameter table of a mode that is not running (describe)."""
        if cls.id not in self._tables:
            mode = cls()
            params = spec_params(mode, self.host.compose_spec(mode))
            params += agent_params(cls.id, self._mode_agent_params(mode))
            self._tables[cls.id] = params
        return self._tables[cls.id]

    def _safe_look(self, cls):
        if cls.id not in self._safe:
            self._safe[cls.id] = cls().safe_look()
        return self._safe[cls.id]

    def _table(self):
        """The live table: the active mode's composed spec (the very widgets
        the UI state is bound to) plus the agent-only parameters."""
        host = self.host
        ui, mode = host.ui, host.mode
        live = self._live
        if live is None or live[0] is not ui.spec or live[1] is not mode:
            params = spec_params(mode, ui.spec)
            params += agent_params(mode.id, self._mode_agent_params(mode))
            params += agent_params("global", self._shell_agent_params())
            live = self._live = (ui.spec, mode, params,
                                 {p.id: p for p in params})
        return live[2], live[3]

    def _resolve(self, pid):
        """(ParamDef, None) for an id in the active mode, else (None,
        refusal) that says where the id does live."""
        from .modes import REGISTRY
        if not isinstance(pid, str) or not pid:
            return None, _refused("bad_request", "a parameter id is text like "
                                  "physarum.gain")
        pid = renames.scoped(pid)        # lag.depth is afterself.depth
        params, by_id = self._table()
        if pid in by_id:
            return by_id[pid], None
        mode = self.host.mode
        scope = pid.split(".", 1)[0]
        for cls in REGISTRY:
            if cls.id == scope and cls.id != mode.id:
                if any(p.id == pid for p in self._static_table(cls)):
                    return None, _refused(
                        "wrong_mode",
                        "%s belongs to %s and the active mode is %s; switch "
                        "with mode %s first" % (pid, cls.title, mode.title,
                                                cls.id),
                        mode=mode.id, needs_mode=cls.id)
        if scope in ("signal", "global"):
            for cls in REGISTRY:
                if any(p.id == pid for p in self._static_table(cls)):
                    return None, _refused(
                        "not_in_this_mode",
                        "%s is not available in %s (the mode has its own "
                        "control for it)" % (pid, mode.title), mode=mode.id)
        near = difflib.get_close_matches(pid, list(by_id), n=3, cutoff=0.75)
        return None, _refused(
            "unknown_id", "no parameter %s in %s%s"
            % (pid, mode.title,
               "; did you mean %s?" % ", ".join(near) if near else
               "; describe lists every id"),
            did_you_mean=near)

    # ------------------------------------------------------------------
    # describe / get / status / snapshot / watch
    # ------------------------------------------------------------------
    def _looks(self, cls):
        host = self.host
        if host.mode is not None and cls.id == host.mode.id and host.all_presets:
            looks = host.all_presets
        else:
            looks = _presets.load(host.presets_path, mode=cls.id,
                                  builtin=getattr(cls, "BUILTIN", {}))
        builtin = set(getattr(cls, "BUILTIN", {}))
        # `glitch`: the look turns the glitch rack on. The rack is shared,
        # and a look that does not name it leaves it as it is, so a page
        # that picks looks reads this to say, or decide, whether the rack
        # belongs on the look it picked.
        return [{"name": n, "builtin": n in builtin,
                 "glitch": _look_glitch(cfg)} for n, cfg in looks.items()]

    def _command_rows(self, cls, live_reg=None):
        rows = {}
        for name, (key, label) in getattr(cls, "COMMAND_HELP", {}).items():
            rows[name] = {"help": label, "key": key}
        if live_reg is not None:
            for name in list(rows):
                cmd = live_reg.get(name)
                if cmd is not None:
                    rows[name]["takes_flash_budget"] = bool(
                        getattr(cmd.run, "_scene_gated", False))
        for name, row in rows.items():
            row.update(self._agent_may(name))
        return rows

    @staticmethod
    def _agent_may(name):
        if name in AGENT_DENIED:
            return {"agent": False, "why": AGENT_DENIED[name]}
        if name in MIC_COMMANDS:
            return {"agent": False,
                    "why": "it opens the microphone; a person presses A, or "
                           "the launch sets LIGHTEATER_ALLOW_MIC=1"}
        return {"agent": True}

    def _pilot_info(self):
        host = self.host
        now = host._now()
        touch = None
        if host.human_last_touch is not None:
            touch = {"ago_s": round(max(now - host.human_last_touch[0], 0.0), 1),
                     "what": host.human_last_touch[1]}
        back = None
        if host.handed_back_at is not None:
            back = {"ago_s": round(max(now - host.handed_back_at, 0.0), 1)}
        return {"pilot": host.pilot, "human_last_touch": touch,
                "handed_back_at": back}

    def _op_describe(self):
        from .modes import REGISTRY
        host = self.host
        running = (host.ui is not None and host.mode is not None
                   and not self.closed.is_set())
        active = host.mode.id if running else None
        ui = host.ui
        modes = {}
        for cls in REGISTRY:
            is_active = cls.id == active
            if is_active:
                params, _ = self._table()
            else:
                params = self._static_table(cls)
            own = {}
            for p in params:
                if p.scope in ("signal", "global"):
                    continue
                d = p.describe()
                if is_active:
                    d["value"] = _num(read_param(ui, p))
                    d["visible"] = is_visible(ui, p)
                own[p.id] = d
            modes[cls.id] = {
                "title": cls.title,
                "about": one_line(getattr(cls, "blurb", "")),
                "active": is_active,
                "safe_look": self._safe_look(cls),
                "looks": self._looks(cls),
                "params": own,
                "commands": self._command_rows(
                    cls, host.reg if is_active else None),
                "shared_params": sorted(p.id for p in params
                                        if p.scope in ("signal", "global")),
            }
        shared = {}
        if running:
            params, _ = self._table()
            for p in params:
                if p.scope in ("signal", "global"):
                    d = p.describe()
                    d["value"] = _num(read_param(ui, p))
                    d["visible"] = is_visible(ui, p)
                    shared[p.id] = d
        else:
            for cls in REGISTRY:
                for p in self._static_table(cls):
                    if p.scope in ("signal", "global") and p.id not in shared:
                        shared[p.id] = p.describe()
            for p in agent_params("global", self._shell_agent_params()):
                shared[p.id] = p.describe()
        shell_cmds = {}
        if running:
            mode_cmds = set()
            for cls in REGISTRY:
                mode_cmds |= set(getattr(cls, "COMMAND_HELP", {}))
            for cmd in host.reg.commands():
                if cmd.name in mode_cmds:
                    continue
                row = {"help": cmd.label, "key": cmd.key,
                       "takes_flash_budget": bool(
                           getattr(cmd.run, "_scene_gated", False))}
                row.update(self._agent_may(cmd.name))
                shell_cmds[cmd.name] = row
        out = {
            "ok": True, "app": "lighteater", "protocol": PROTOCOL,
            "version": _version(),
            "running": running,
            "active": {"mode": active,
                       "look": self._look_name() if running else None},
            "modes": modes,
            "shared": {"params": shared, "commands": shell_cmds},
            "limits": {
                "flash_limiter": {"max_flashes_per_s": MAX_FLASHES_PER_S,
                                  "can_disable": False},
                "full_frame_changes_per_s": 2,
                "slider_full_range_s": SLEW_FULL_RANGE_S,
                "queued_changes_max": SCENE_QUEUE_MAX,
            },
            "pilot": {
                "states": ["human", "auto", "agent"],
                "rule": "A person's touch on a scene control pauses the "
                        "agent until they hand back. The agent never takes "
                        "the controls itself: the hand-back needs the "
                        "person's credential, not the session token.",
                "handback": dict(HANDBACK),
            },
            "ops": list(self.OPS),
            "message": "%d modes, %d parameters"
                       % (len(modes), sum(len(m["params"]) for m in
                                          modes.values()) + len(shared)),
        }
        if running:
            out["pilot"].update(self._pilot_info())
        return out

    def _look_name(self):
        ui = self.host.ui
        if ui is None or not ui.presets or ui.preset_idx >= len(ui.presets):
            return None
        return ui.preset_name

    def _op_get(self, id=None):
        ui = self.host.ui
        if id is None:
            params, _ = self._table()
            values = {p.id: _num(read_param(ui, p)) for p in params}
            # which of them act right now: a view keeps its gated rows in
            # step with one read, without describing the surface again
            acts = {p.id: is_visible(ui, p) for p in params}
            return _ok("read", "%d values" % len(values), values=values,
                       visible=acts, mode=self.host.mode.id)
        p, err = self._resolve(id)
        if err is not None:
            return err
        value = _num(read_param(ui, p))
        out = _ok("read", "%s = %s" % (p.id, _fmt(value)), id=p.id,
                  value=value, type=p.type, visible=is_visible(ui, p))
        g = self._glides.get(p.id)
        if g is not None:
            out["gliding_to"] = g.target
            out["lands_in_s"] = round(max(g.dur - g.t, 0.0), 2)
        return out

    def _measure(self, now=None):
        """Motion of the last frame sent against the one before it: the
        mean absolute change, 0..1, on a coarse subsample. Once per frame.
        (Brightness is the flash limiter's own measure of the same frame.)
        Every `HISTORY_EVERY_S` the same subsample is kept for `change`."""
        frame = self.host.last_out
        if not isinstance(frame, np.ndarray) or frame.ndim != 3:
            return
        k = max(1, frame.shape[0] // 90)
        small = frame[::k, ::k].astype(np.int16)
        prev = self._small
        if prev is not None and prev.shape == small.shape:
            self._motion = float(np.abs(small - prev).mean() / 255.0)
        else:
            self._motion = 0.0
        self._small = small
        if now is None:
            return
        hist = self._history
        if not hist or now - hist[-1][0] >= HISTORY_EVERY_S or now < hist[-1][0]:
            hist.append((now, picture_signature(frame, small)))
            while hist and now - hist[0][0] > HISTORY_KEEP_S:
                hist.popleft()

    def _op_change(self, over=2.0):
        """The picture now against the picture `over` seconds ago, as two
        numbers from 0 to 1 (`picture_signature`, `signature_diff`):

        - ``change``, where things are: block tone plus half the block
          texture. It moves when the layout, brightness or colour of a
          region does, and with the picture's own motion;
        - ``look_change``, what the picture is made of: its colours and its
          grain, wherever they are. It moves when a palette, a dither or a
          look does, and hardly with motion.

        Each end is the mean signature over the `CHANGE_WINDOW_S` up to it.
        ``baseline`` and ``look_baseline`` are the same measures over the
        second quietest of up to `BASELINE_SPANS` spans of the same length
        just before, so a caller can tell its own change from the picture's
        own motion."""
        try:
            over = float(over)
        except (TypeError, ValueError):
            over = float("nan")
        if not math.isfinite(over) or over <= 0 or over > CHANGE_MAX_S:
            return _refused("bad_value", "over is a number of seconds, more "
                            "than 0 and at most %g" % CHANGE_MAX_S)
        frame, now_small = self.host.last_out, self._small
        hist = self._history
        if (not isinstance(frame, np.ndarray) or now_small is None
                or not hist):
            return _refused("no_frame", "no frame has been drawn yet; ask "
                            "again in a moment")
        now = self._last_pump if self._last_pump is not None else self._clock()
        current = picture_signature(frame, now_small)
        shape = current[0].shape

        def at_or_before(t):
            """The time of the newest kept signature from `t` or earlier,
            else None."""
            found = None
            for when, _ in hist:
                if when > t:
                    break
                found = when
            return found

        def mean_to(t, extra=None):
            """The mean signature over the window that ends at `t`, from
            the kept ones of this output size (and `extra`), or None."""
            got = [kept for when, kept in hist
                   if t - CHANGE_WINDOW_S < when <= t
                   and kept[0].shape == shape]
            if extra is not None:
                got.append(extra)
            if not got:
                return None
            return tuple(sum(parts) / len(got) for parts in zip(*got))

        def measures(a, b):
            tone, texture, colours, grain = signature_diff(a, b)
            return (tone + TEXTURE_WEIGHT * texture,
                    0.5 * (colours + grain), tone, texture)

        def level(a):
            return float(a[0].mean() / 255.0)

        t_before = at_or_before(now - over)
        if t_before is None:
            t_before = hist[0][0]
        after = mean_to(now, current)
        before = mean_to(t_before)
        if before is None:
            return _refused("no_history", "the output size changed in the "
                            "last %g s, so there is nothing to compare; ask "
                            "again in a moment" % over)
        span = max(now - t_before, 0.0)
        layout, look, tone, texture = measures(before, after)
        out = _ok("read", "",
                  change=round(layout, 4), look_change=round(look, 4),
                  tone=round(tone, 4), texture=round(texture, 4),
                  over_s=round(span, 2), asked_s=round(over, 2),
                  brightness=round(level(current), 4),
                  brightness_before=round(level(before), 4),
                  blackout=bool(self.host.ps.blackout),
                  mode=self.host.mode.id, look=self._look_name(),
                  frame=int(self.host.frame_count))
        # The picture's own motion: the same measures over up to
        # BASELINE_SPANS spans of the same length, one after another back
        # from `t_before`, and the second quietest of those (the quietest
        # when there are fewer than three). A span that holds an earlier
        # change of the caller's own reads louder, so it is passed over
        # while two spans without one are in reach; the very quietest is
        # passed over too, as it is often a lull.
        own, t_end, sig_end = [], t_before, before
        while span > 0 and len(own) < BASELINE_SPANS:
            t_start = at_or_before(t_end - span)
            sig_start = None if t_start is None else mean_to(t_start)
            if sig_start is None or t_start >= t_end:
                break
            own.append(measures(sig_start, sig_end)[:2])
            t_end, sig_end = t_start, sig_start
        if own:
            pick = 1 if len(own) >= 3 else 0
            out["baseline"] = round(sorted(o[0] for o in own)[pick], 4)
            out["look_baseline"] = round(sorted(o[1] for o in own)[pick], 4)
            out["baseline_over_s"] = round(span, 2)
            out["baseline_spans"] = len(own)
        else:
            out["baseline"] = out["look_baseline"] = None
        out["message"] = ("the picture differs by %.3f in layout and %.3f "
                          "in colour and grain from %.1f s ago%s" % (
                              out["change"], out["look_change"], span,
                              "" if out["baseline"] is None else
                              " (by itself it moves %.3f and %.3f over that "
                              "long)" % (out["baseline"],
                                         out["look_baseline"])))
        return out

    def _op_status(self):
        host = self.host
        ui = host.ui
        lim = host.limiter
        out = _ok("read", "", mode=host.mode.id, mode_title=host.mode.title,
                  look=self._look_name(), fps=round(float(host.fps), 1),
                  frame=int(host.frame_count), res=list(host.res),
                  source=host.cam_name)
        out.update(self._pilot_info())
        out.update({
            "brightness": round(float(lim.luminance), 4),
            "motion": round(float(self._motion), 4),
            "blackout": bool(host.ps.blackout),
            "recording": host.writer is not None,
            "overlay": host.overlay.name.lower(),
            "menu_open": bool(host.menu.open),
            "window": bool(host.show),
            "flash_limiter": lim.info(),
            "glides": {pid: {"target": g.target,
                             "lands_in_s": round(max(g.dur - g.t, 0.0), 2)}
                       for pid, g in self._glides.items()},
            "waiting_changes": [label for label, _ in self._scene_q],
            "cue": self.cues.info(),
            "hands": self._hands_info(),
            "seq": self._seq,
        })
        out["message"] = "%s / %s, %s flying, %.0f fps" % (
            host.mode.title, out["look"], out["pilot"], out["fps"])
        return out

    def _op_snapshot(self):
        host = self.host
        frame = host.last_out
        if frame is None:
            return _refused("no_frame", "no frame has been drawn yet; ask "
                            "again in a moment")
        return _ok("read", "", frame=np.array(frame, copy=True),
                   mode=host.mode.id, look=self._look_name(),
                   frame_number=int(host.frame_count),
                   blackout=bool(host.ps.blackout))

    def _op_watch(self, since=0):
        try:
            since = int(since or 0)
        except (TypeError, ValueError):
            since = 0
        return {"ok": True, "status": self._op_status(),
                "events": [e for e in self._events if e["seq"] > since],
                "seq": self._seq}

    def _event(self, kind, **data):
        self._seq += 1
        e = {"seq": self._seq, "t": round(self._wall(), 3), "event": kind}
        e.update(data)
        self._events.append(e)
        return e

    # ------------------------------------------------------------------
    # writes
    # ------------------------------------------------------------------
    def _op_set(self, id, value, glide_seconds=0.0, actor="agent"):
        ui = self.host.ui
        p, err = self._resolve(id)
        if err is not None:
            return self._note(err, "set", id=id)
        lease = self._lease(actor, allow_auto=(p.id == "global.autopilot"))
        if lease is not None:
            return self._note(lease, "set", id=p.id)
        if actor != "human":
            if p.locked:
                return self._note(_refused("locked", p.locked, id=p.id),
                                  "set", id=p.id)
        try:
            glide = float(glide_seconds or 0.0)
        except (TypeError, ValueError):
            glide = float("nan")
        if not math.isfinite(glide) or glide < 0 or glide > GLIDE_MAX_S:
            return _refused("bad_value", "glide is a number of seconds from "
                            "0 to %g" % GLIDE_MAX_S, id=p.id)
        try:
            target, clamped = coerce(p, value)
        except BadValue as e:
            extra = {"id": p.id}
            if p.options is not None:
                extra["options"] = list(p.options)
            if p.lo is not None:
                extra["min"], extra["max"] = p.lo, p.hi
            return self._note(_refused("bad_value", str(e), **extra),
                              "set", id=p.id)
        if p.id == "global.audio" and target:
            # whoever is asking: only a press in the window is a person's
            # own consent to the microphone
            no = self._mic_no()
            if no is not None:
                return self._note(_refused("needs_a_person", no, id=p.id),
                                  "set", id=p.id)
        if p.id == "global.hands" and target:
            no = self._hands_no()
            if no is not None:
                return self._note(_refused("not_ready", no, id=p.id,
                                           fix=self._hands_fix()),
                                  "set", id=p.id)
        why = self._would_not_hold(p, target)
        if why is not None:
            return self._note(_refused("not_now", why, id=p.id), "set",
                              id=p.id)
        self._acting(actor)
        current = _num(read_param(ui, p))
        info = {"id": p.id, "from": current, "target": target}
        if clamped:
            info["clamped"] = True
            info["asked"] = value
        note = ""
        if not is_visible(ui, p):
            info["inactive"] = True
            info["needs"] = p.needs
            if p.idle_note:
                note = " (%s)" % p.idle_note
            else:
                note = (" (it does nothing until %s is on)" % p.needs
                        if p.needs
                        else " (it does nothing in the current state)")
        if clamped:
            note += " (clamped to the range %s..%s)" % (_fmt(p.lo), _fmt(p.hi))

        if p.type in ("slider", "number"):
            self._glides.pop(p.id, None)
            slew = p.max_slew_per_s
            dur = glide
            if slew and actor != "human":
                dur = max(glide, abs(target - current) / slew)
            if dur <= FRAME_S:
                write_param(ui, p, target)
                self._event("set", id=p.id, value=target, by=actor)
                return _ok("applied", "applied: %s = %s%s"
                           % (p.id, _fmt(target), note),
                           value=_num(read_param(ui, p)), **info)
            self._glides[p.id] = _Glide(p, float(current), float(target), dur)
            self._event("glide", id=p.id, start=current, target=target,
                        seconds=round(dur, 2), by=actor)
            why = "" if glide >= dur - 1e-9 else (
                " (slew limit: the whole range takes %g s)"
                % SLEW_FULL_RANGE_S)
            return _ok("gliding", "gliding: %s %s -> %s, lands in %.1f s%s%s"
                       % (p.id, _fmt(current), _fmt(target), dur, why, note),
                       lands_in_s=round(dur, 2), value=current, **info)

        # a switch: toggle or cycle
        if glide > FRAME_S:
            note += " (glide ignored: this one switches, it does not slide)"
        if target == current:
            return _ok("applied", "applied: %s is already %s%s"
                       % (p.id, _fmt(target), note), value=current,
                       unchanged=True, **info)
        scene = p.scene_change
        if p.agent is not None and p.agent.scene_when is not None:
            scene = bool(p.agent.scene_when(target))

        def write():
            write_param(ui, p, target)
            self._event("set", id=p.id, value=target, by=actor)

        if scene:
            return self._scene(write, "set %s %s" % (p.id, _fmt(target)),
                               "%s = %s%s" % (p.id, _fmt(target), note), info)
        try:
            write()
        except BadValue as e:
            return self._note(_refused("not_now", str(e), id=p.id),
                              "set", id=p.id)
        return _ok("applied", "applied: %s = %s%s" % (p.id, _fmt(target), note),
                   value=_num(read_param(ui, p)), **info)

    @staticmethod
    def _mic_no():
        """None when sound react may be switched on from here, else why
        not. Asked of every caller of the control surface."""
        ok, why = mic_allowed()
        if ok:
            return None
        return ("sound react opens the microphone, and that takes a person "
                "in the window (the A key) or LIGHTEATER_ALLOW_MIC=1 at "
                "launch (%s)" % why)

    def _hands_no(self):
        """None when Hands can start here, else the sentence that says what
        is missing (the rig's own: `hands_track.availability`)."""
        rig = getattr(self.host, "hand_rig", None)
        if rig is None:
            return "this instrument has no hand tracking"
        try:
            return rig.available()
        except Exception as e:                       # noqa: BLE001
            return "hand tracking cannot start (%s)" % e

    @staticmethod
    def _hands_fix():
        """The command that fetches the hand model in this install."""
        from . import hands_track
        return hands_track.fetch_command()

    def _hands_info(self):
        """Hands for status: on, ready, and when not ready why and the fix.
        A page shows this before a person reaches for the switch."""
        ui = self.host.ui
        why = self._hands_no()
        out = {"on": bool(getattr(ui, "hands", False)) if ui is not None
               else False,
               "ready": why is None, "why": why}
        if why is not None:
            from . import hands_track
            if why == hands_track.NO_MEDIAPIPE:
                out["missing"], out["fix"] = "mediapipe", None
            elif why.startswith("hand model"):
                out["missing"], out["fix"] = "model", self._hands_fix()
            else:
                out["missing"], out["fix"] = "other", None
        return out

    def _would_not_hold(self, p, target):
        """Why a value that the parameter accepts would not stay set, or
        None. The shell falls back to the camera when the still input is
        picked with no still loaded, so that set is refused here instead of
        applied and undone a frame later."""
        w = p.widget
        if (w is not None and getattr(w, "attr", None) == "input_idx"
                and list(p.options or []).index(target) == 1
                and self.host.still is None):
            return ("no still is loaded; start with `lighteater run "
                    "--still PATH` to use one")
        return None

    def _note(self, refusal, op, **data):
        """A refusal is said out loud in the feed as well as in the reply."""
        self._event("refused", op=op, error=refusal.get("error"),
                    reason=refusal.get("reason"), **data)
        return refusal

    # ----- full-frame changes: one per budget, in order -----
    def _scene_wait(self, ahead):
        from .shell import SCENE_COOLDOWN_S
        host = self.host
        now = getattr(host, "scene_clock", time.monotonic)()
        last = getattr(host, "_scene_key_t", None)
        left = 0.0 if last is None else max(SCENE_COOLDOWN_S - (now - last), 0.0)
        return left + SCENE_COOLDOWN_S * ahead

    def _run_granted(self, run):
        host = self.host
        host._scene_grant = True
        try:
            run()
        finally:
            host._scene_grant = False

    def _scene(self, run, label, words, info):
        """Land a full-frame change through the shell's one flash budget.
        Now when the budget is free and nothing is ahead of it; otherwise it
        waits its turn here and the reply says for how long."""
        if not self._scene_q and self.host.scene_cast():
            try:
                self._run_granted(run)
            except BadValue as e:
                return self._note(_refused("not_now", str(e), **info), label)
            return _ok("applied", "applied: " + words, **info)
        if len(self._scene_q) >= SCENE_QUEUE_MAX:
            return self._note(_refused(
                "busy", "%d full-frame changes are already waiting; one "
                "lands every half second" % len(self._scene_q), **info), label)
        wait = self._scene_wait(len(self._scene_q))
        self._scene_q.append((label, run))
        return _ok("deferred",
                   "deferred: %s lands in about %.1f s (one full-frame "
                   "change every half second)" % (words, wait),
                   lands_in_s=round(wait, 2), **info)

    def _land_scene(self):
        if not self._scene_q or not self.host.scene_cast():
            return
        label, run = self._scene_q.popleft()
        try:
            self._run_granted(run)
            self._event("landed", what=label)
        except BadValue as e:
            self._event("refused", op=label, error="not_now", reason=str(e))
        except Exception as e:                       # noqa: BLE001
            self._event("failed", what=label,
                        reason="%s: %s" % (type(e).__name__, e))

    def _tick_glides(self, dt):
        if not self._glides:
            return
        ui = self.host.ui
        _, by_id = self._table()
        for pid in list(self._glides):
            g = self._glides[pid]
            if by_id.get(pid) is not g.p:
                # the mode changed under it: the control is gone
                del self._glides[pid]
                self._event("glide_dropped", id=pid, reason="mode changed")
                continue
            g.t += dt
            frac = 1.0 if g.dur <= 0 else min(g.t / g.dur, 1.0)
            v = g.start + (g.target - g.start) * frac
            w = g.p.widget
            if w is not None and getattr(w, "step", None):
                # a stepped control only ever holds a whole step
                v = float(quantise(w, v))
            if frac >= 1.0:
                v = g.target
            if v != g.last:
                write_param(ui, g.p, v)
                g.last = v
            if frac >= 1.0:
                del self._glides[pid]
                self._event("glide_done", id=pid, value=g.target)

    # ----- looks, modes, commands -----
    def _mode_class(self, name):
        from .modes import REGISTRY
        if not isinstance(name, str):
            return None
        key = MODE_ALIASES.get(name.strip().lower(), name.strip().lower())
        for cls in REGISTRY:
            if key in (cls.id, cls.title.lower()):
                return cls
        return None

    def _op_mode(self, name, actor="agent"):
        from .modes import REGISTRY
        host = self.host
        cls = self._mode_class(name)
        if cls is None:
            return self._note(_refused(
                "unknown_mode", "no mode %r; one of: %s"
                % (name, ", ".join(c.id for c in REGISTRY)),
                modes=[c.id for c in REGISTRY]), "mode", name=str(name))
        lease = self._lease(actor)
        if lease is not None:
            return self._note(lease, "mode", name=cls.id)
        self._acting(actor)
        info = {"mode": cls.id}
        if cls.id == host.mode.id and host.pending_mode is None:
            return _ok("applied", "applied: already in %s" % cls.title,
                       unchanged=True, **info)

        def run():
            host.request_mode(cls.id)
            self._event("mode", mode=cls.id, by=actor)

        return self._scene(run, "mode %s" % cls.id, "mode %s" % cls.id, info)

    def _all_looks(self, first=None):
        """[(mode class, [look names])], the active mode first (or the mode
        `first`, for a cue list rehearsing where it will be)."""
        from .modes import REGISTRY
        host = self.host
        if first is None and host.mode is not None:
            first = host.mode.id
        order = [c for c in REGISTRY if c.id == first] + [
            c for c in REGISTRY if c.id != first]
        return [(cls, [r["name"] for r in self._looks(cls)]) for cls in order]

    def _look_owner(self, name, looks=None):
        """(mode class, exact look name) for a look in any mode, the active
        mode first; an exact name beats a case-folded one."""
        looks = self._all_looks() if looks is None else looks
        want = str(name).strip().lower()
        for cls, names in looks:
            if name in names:
                return cls, name
        for cls, names in looks:
            for n in names:
                if n.lower() == want:
                    return cls, n
        return None, None

    def _op_look(self, name, actor="agent"):
        host = self.host
        if not isinstance(name, str) or not name.strip():
            return _refused("bad_request", "a look is named, like veinwork")
        cls, look = self._look_owner(name)
        if cls is None:
            here = list(host.ui.presets)
            near = difflib.get_close_matches(name, here, n=3, cutoff=0.5)
            return self._note(_refused(
                "unknown_look", "no look %r in any mode; %s has: %s"
                % (name, host.mode.title, ", ".join(here)),
                looks=here, did_you_mean=near), "look", name=name)
        lease = self._lease(actor)
        if lease is not None:
            return self._note(lease, "look", name=look)
        self._acting(actor)
        info = {"look": look, "mode": cls.id}

        def recall():
            ui = host.ui
            if host.mode.id != cls.id or look not in ui.presets:
                raise BadValue("%s is not a look in %s"
                               % (look, host.mode.title))
            ui.preset_idx = ui.presets.index(look)
            ui.pending_preset = look
            self._event("look", look=look, mode=cls.id, by=actor)

        if cls.id == host.mode.id and host.pending_mode is None:
            return self._scene(recall, "look %s" % look, "look %s" % look, info)
        # another mode owns it: switch first, then recall on the next budget
        if len(self._scene_q) + 2 > SCENE_QUEUE_MAX:
            return self._note(_refused(
                "busy", "too many full-frame changes are waiting; one lands "
                "every half second", **info), "look", name=look)

        def switch():
            host.request_mode(cls.id)
            self._event("mode", mode=cls.id, by=actor)

        first = self._scene(switch, "mode %s" % cls.id, "mode %s" % cls.id,
                            dict(info))
        if not first.get("ok"):
            return first
        wait = self._scene_wait(len(self._scene_q))
        self._scene_q.append(("look %s" % look, recall))
        return _ok("deferred",
                   "deferred: switching to %s, then look %s lands in about "
                   "%.1f s" % (cls.title, look, wait),
                   lands_in_s=round(wait, 2), switches_mode=True, **info)

    def _op_do(self, command, actor="agent"):
        host = self.host
        from .modes import REGISTRY
        if not isinstance(command, str) or not command.strip():
            return _refused("bad_request", "a command is named, like "
                            "physarum.burst")
        command = renames.scoped(command.strip())    # lag.flip, mode.lag
        cmd = host.reg.get(command)
        if cmd is None:
            for cls in REGISTRY:
                if command in getattr(cls, "COMMAND_HELP", {}):
                    return self._note(_refused(
                        "wrong_mode", "%s is a %s command and the active "
                        "mode is %s" % (command, cls.title, host.mode.title),
                        needs_mode=cls.id), "do", command=command)
            names = [c.name for c in host.reg.commands()]
            near = difflib.get_close_matches(command, names, n=3, cutoff=0.5)
            return self._note(_refused(
                "unknown_command", "no command %s%s"
                % (command, "; did you mean %s?" % ", ".join(near) if near
                   else "; describe lists them"),
                did_you_mean=near), "do", command=command)
        if command in MIC_COMMANDS:
            # off is always fine; on is asked of every caller
            no = None if host.ui.audio else self._mic_no()
            if no is not None:
                return self._note(_refused(
                    "needs_a_person" if actor == "human" else "not_for_agents",
                    no, command=command), "do", command=command)
        elif actor != "human":
            may = self._agent_may(command)
            if not may["agent"]:
                return self._note(_refused("not_for_agents", may["why"],
                                           command=command),
                                  "do", command=command)
        lease = self._lease(actor)
        if lease is not None:
            return self._note(lease, "do", command=command)
        self._acting(actor)
        info = {"command": command, "help": cmd.label}

        def run():
            cmd.run()
            self._event("do", command=command, by=actor)

        if getattr(cmd.run, "_scene_gated", False):
            return self._scene(run, "do %s" % command,
                               "%s (%s)" % (command, cmd.label), info)
        run()
        return _ok("applied", "applied: %s (%s)" % (command, cmd.label), **info)

    def _op_handback(self, actor="human"):
        host = self.host
        if actor != "human":
            return self._note(_refused(
                "not_for_agents", "only a person hands the controls back",
                pilot=host.pilot), "handback")
        was = host.hand_back("command")
        return _ok("applied",
                   "applied: the agent has the controls" if was else
                   "applied: nobody was holding the controls",
                   pilot=host.pilot, was_human=bool(was))

    def _op_stop(self):
        self.host.request_stop()
        self._event("stop")
        return _ok("applied", "applied: stopping")

    # ----- cues -----
    def check_cues(self, cues):
        """Every problem that would stop a cue from landing when the list
        plays, as sentences in the list's own order. An empty list means it
        can play. See `_check_cues`."""
        return [text for _, text in
                sorted(self._check_cues(cues), key=lambda p: p[0])]

    def _check_cues(self, cues):
        """[(cue index, problem)] against the real tables: ids, values,
        ramp targets, looks, modes and commands.

        The list is walked in time order with the mode it would be in at
        each cue: it starts in the mode that is running, and a `mode` cue
        or a `look` owned by another mode moves it. A parameter or command
        of a mode the list is not in at that moment is a problem here, the
        way it is a refusal when the list plays; so is one that comes
        sooner than `MODE_SETTLE_S` after the switch to its mode, and so is
        switching sound react on where the microphone may not be opened."""
        from .modes import REGISTRY
        host = self.host
        problems = []
        tables = {cls.id: {p.id: p for p in self._static_table(cls)}
                  for cls in REGISTRY}
        shell = {p.id: p for p in
                 agent_params("global", self._shell_agent_params())}
        titles = {cls.id: cls.title for cls in REGISTRY}
        mode_cmds = {cls.id: set(getattr(cls, "COMMAND_HELP", {}))
                     for cls in REGISTRY}
        every_mode_cmd = set().union(*mode_cmds.values()) if mode_cmds else set()
        shell_cmds = {c.name for c in host.reg.commands()} - every_mode_cmd
        # where the list is: None until it says (nothing is running)
        at_mode = host.mode.id if host.mode is not None else None
        switched_at = None

        def too_soon(c, what, scope):
            """A cue for the mode the list has only just switched to."""
            if (switched_at is None or scope != at_mode
                    or c.at - switched_at >= MODE_SETTLE_S):
                return False
            problems.append((c.index, "%s: %s comes %g s after the switch to "
                             "%s; allow %g s for the switch to land"
                             % (where, what, c.at - switched_at,
                                titles[at_mode], MODE_SETTLE_S)))
            return True

        def find_param(pid):
            """(ParamDef, None), or (None, why it is not there now)."""
            if at_mode is None:
                for table in list(tables.values()) + [shell]:
                    if pid in table:
                        return table[pid], None
                return None, "no parameter %s" % pid
            p = tables[at_mode].get(pid) or shell.get(pid)
            if p is not None:
                return p, None
            scope = pid.split(".", 1)[0]
            for mid, table in tables.items():
                if pid in table:
                    if scope == mid:
                        return None, ("%s belongs to %s and the list is in "
                                      "%s at this cue; switch with a mode "
                                      "cue first" % (pid, titles[mid],
                                                     titles[at_mode]))
                    return None, ("%s is not available in %s (the mode has "
                                  "its own control for it)"
                                  % (pid, titles[at_mode]))
            return None, "no parameter %s" % pid

        for c in cues:
            where = "cue %d (at %g)" % (c.index, c.at)
            if c.kind in ("set", "ramp"):
                for pid, val in c.value.items():
                    p, why = find_param(pid)
                    if p is None:
                        problems.append((c.index, "%s: %s" % (where, why)))
                        continue
                    if p.locked:
                        problems.append((c.index, "%s: %s" % (where, p.locked)))
                        continue
                    if c.kind == "ramp" and p.type != "slider":
                        problems.append((c.index, "%s: %s is not a slider; "
                                         "use set" % (where, pid)))
                        continue
                    try:
                        target, _ = coerce(p, val)
                    except BadValue as e:
                        problems.append((c.index, "%s: %s" % (where, e)))
                        continue
                    if p.id == "global.audio" and target:
                        no = self._mic_no()
                        if no is not None:
                            problems.append((c.index, "%s: %s" % (where, no)))
                            continue
                    if p.id == "global.hands" and target:
                        no = self._hands_no()
                        if no is not None:
                            problems.append((c.index, "%s: %s" % (where, no)))
                            continue
                    no = self._would_not_hold(p, target)
                    if no is not None:
                        problems.append((c.index, "%s: %s" % (where, no)))
                        continue
                    too_soon(c, pid, p.scope)
            elif c.kind == "mode":
                cls = self._mode_class(c.value)
                if cls is None:
                    problems.append((c.index, "%s: no mode %s"
                                     % (where, c.value)))
                elif cls.id != at_mode:
                    at_mode, switched_at = cls.id, c.at
            elif c.kind == "look":
                cls = self._look_owner(c.value, self._all_looks(at_mode))[0]
                if cls is None:
                    problems.append((c.index, "%s: no look %s"
                                     % (where, c.value)))
                elif cls.id != at_mode:
                    at_mode, switched_at = cls.id, c.at
            elif c.kind == "do":
                name = c.value
                owners = [mid for mid, names in mode_cmds.items()
                          if name in names]
                here = at_mode is None or at_mode in owners
                if not owners and name not in shell_cmds:
                    problems.append((c.index, "%s: no command %s"
                                     % (where, name)))
                elif owners and not here:
                    problems.append((c.index, "%s: %s is a %s command and "
                                     "the list is in %s at this cue"
                                     % (where, name, titles[owners[0]],
                                        titles[at_mode])))
                elif not self._agent_may(name)["agent"]:
                    problems.append((c.index, "%s: %s"
                                     % (where, self._agent_may(name)["why"])))
                elif owners:
                    too_soon(c, name, at_mode)
        return problems

    def _op_cue(self, cues=None, action="play", actor="agent"):
        if action == "stop":
            was = self.cues.stop()
            self._event("cue_stop", reason="asked")
            return _ok("applied", "applied: cues stopped" if was else
                       "applied: no cues were playing", cue=self.cues.info())
        if action not in ("play", "check"):
            return _refused("bad_request", "cue action is play, check or stop")
        title = cues.get("title", "") if isinstance(cues, dict) else ""
        found = []
        try:
            # a cue with a broken shape is a problem like any other: the
            # rest of the list is still checked, so one pass lists them all
            parsed = parse_cues(cues, problems=found)
        except CueError as e:
            return _refused("bad_cues", str(e), problems=[str(e)])
        found += self._check_cues(parsed)
        problems = [text for _, text in sorted(found, key=lambda p: p[0])]
        if problems:
            return _refused("bad_cues", "%d problem%s: %s"
                            % (len(problems), "" if len(problems) == 1 else "s",
                               problems[0]), problems=problems)
        if action == "check":
            # the same length play reports: the last cue, or the end of
            # the last ramp when that is later
            length = max((c.at + (c.seconds if c.kind == "ramp" else 0.0)
                          for c in parsed), default=0.0)
            return _ok("checked", "checked: %d cues, %.1f s, no problems"
                       % (len(parsed), length), cues=len(parsed),
                       duration_s=round(length, 3))
        lease = self._lease(actor)
        if lease is not None:
            return self._note(lease, "cue")
        self._acting(actor)
        replaced, words = None, ""
        if self.cues.playing:
            # one list plays at a time: the new one takes over, out loud
            old = self.cues.info()
            replaced = {"title": old["title"], "position_s": old["position_s"],
                        "fired": old["fired"], "total": old["total"]}
            self._event("cue_stop", reason="replaced", **replaced)
            words = (" (replaced a list at %.1f s, %d of %d fired)"
                     % (old["position_s"], old["fired"], old["total"]))
        self.cues.load(parsed, title)
        self._event("cue_start", cues=len(parsed),
                    duration_s=self.cues.duration)
        out = _ok("playing", "playing: %d cues over %.1f s%s"
                  % (len(parsed), self.cues.duration, words),
                  cue=self.cues.info())
        if replaced is not None:
            out["replaced"] = replaced
        return out

    def _tick_cues(self, dt):
        if not self.cues.playing:
            return
        for c in self.cues.tick(dt):
            replies = []
            if c.kind == "set":
                for pid, val in c.value.items():
                    replies.append(self._op_set(pid, val,
                                                glide_seconds=c.seconds))
            elif c.kind == "ramp":
                for pid, val in c.value.items():
                    replies.append(self._op_set(pid, val,
                                                glide_seconds=c.seconds))
            elif c.kind == "look":
                replies.append(self._op_look(c.value))
            elif c.kind == "mode":
                replies.append(self._op_mode(c.value))
            elif c.kind == "do":
                replies.append(self._op_do(c.value))
            self._event("cue", index=c.index, at=c.at, action=c.kind,
                        results=[r.get("result") for r in replies],
                        messages=[r.get("message") for r in replies])
        if not self.cues.playing:
            self._event("cue_end")


def _version():
    try:
        from importlib import metadata
        return metadata.version("lighteater")
    except Exception:                                # noqa: BLE001
        return "unknown"


def _blocks(a, grid):
    """`a` (rows, columns) averaged down to a grid of blocks."""
    h, w = a.shape[:2]
    rows, cols = min(grid[0], h), min(grid[1], w)
    a = a[:h - h % rows, :w - w % cols]
    return a.reshape(rows, a.shape[0] // rows, cols,
                     a.shape[1] // cols).mean(axis=(1, 3))


def picture_signature(frame, small):
    """A frame as four small arrays: ``(tone, texture, colours, grain)``.

    `tone` is the mean colour of each block of the whole frame (every
    pixel is averaged in), which moves when brightness, colour or layout
    does. `texture` is the mean difference between neighbouring samples of
    `small` (the frame subsampled by stride) in each of a few large
    blocks, which moves when fine detail does there. `colours` is the
    share of `small` in each hue, saturation and value bin, and `grain` the
    share of its neighbouring-sample differences in each size bin: those
    two say what the picture is made of, wherever it is, so they hold
    still while things move and change with a palette, a dither or a look.

    Comparing a moving picture pixel by pixel calls every frame different.
    Block means, block texture and the two shares hold still under motion
    inside a block, so a change in the look stands out from the picture's
    own motion."""
    import cv2
    rows, cols = TONE_GRID
    tone = cv2.resize(np.ascontiguousarray(frame), (cols, rows),
                      interpolation=cv2.INTER_AREA).astype(np.float32)
    small8 = np.ascontiguousarray(np.clip(small, 0, 255).astype(np.uint8))
    luma = small8.astype(np.float32).mean(axis=2)
    step = np.abs(luma[:, 1:] - luma[:, :-1])
    rough = np.zeros_like(luma)
    rough[:, :-1] += step
    rough[:-1, :] += np.abs(luma[1:, :] - luma[:-1, :])
    hsv = cv2.cvtColor(small8, cv2.COLOR_RGB2HSV)
    colours = cv2.calcHist([hsv], [0, 1, 2], None, list(COLOUR_BINS),
                           [0, 180, 0, 256, 0, 256]).ravel()
    colours /= max(float(colours.sum()), 1.0)
    grain = np.histogram(step, bins=GRAIN_EDGES)[0].astype(np.float32)
    grain /= max(float(grain.sum()), 1.0)
    return tone, _blocks(rough, TEXTURE_GRID), colours, grain


def signature_diff(a, b):
    """``(tone, texture, colours, grain)``: how far apart two signatures
    are, each 0..1. Tone and texture are mean absolute differences; colours
    and grain are the share of the picture that moved bin (half the summed
    absolute difference of the shares)."""
    return (float(np.abs(a[0] - b[0]).mean() / 255.0),
            float(np.abs(a[1] - b[1]).mean() / 255.0),
            float(0.5 * np.abs(a[2] - b[2]).sum()),
            float(0.5 * np.abs(a[3] - b[3]).sum()))


def encode_frame(frame, format="png", max_width=None, quality=85):
    """An RGB frame as image bytes. Returns (data, width, height, format).
    Runs on the caller's thread: the loop only copies the frame."""
    from PIL import Image
    fmt = str(format or "png").lower()
    fmt = "jpeg" if fmt in ("jpg", "jpeg") else "png"
    img = Image.fromarray(np.ascontiguousarray(frame))
    if max_width and img.width > int(max_width) > 0:
        h = max(1, round(img.height * int(max_width) / img.width))
        img = img.resize((int(max_width), h), Image.BOX)
    buf = io.BytesIO()
    if fmt == "jpeg":
        img.save(buf, "JPEG", quality=int(min(max(quality, 1), 95)))
    else:
        img.save(buf, "PNG", compress_level=3)
    return buf.getvalue(), img.width, img.height, fmt
