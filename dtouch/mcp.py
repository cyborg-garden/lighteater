"""`lighteater mcp`: the instrument as Model Context Protocol tools.

A stdio MCP server: one JSON-RPC 2.0 message per line on standard input,
one per line on standard output, nothing else on standard output. It finds
the running instrument in the session registry (`dtouch.session`) and
talks to its loopback control server, so it is a third way in beside the
`lighteater` command and plain HTTP, with the same rules.

Which protocol
--------------
The specification implemented is MCP revision **2026-07-28**
(https://modelcontextprotocol.io/specification/2026-07-28). That revision
is stateless: there is no handshake, every request carries its protocol
version and the client's capabilities in ``params._meta``, every result
carries ``resultType``, and ``server/discover`` reports what the server
speaks. A request for a version this server does not speak is answered
with ``UnsupportedProtocolVersion`` (-32022) and the list it does.

Clients written for the revisions before it open with an ``initialize``
handshake. The specification calls a server that answers both "dual-era",
and this is one: ``initialize`` is answered for 2025-11-25, 2025-06-18,
2025-03-26 and 2024-11-05 (the client's version when it is one of those,
else the newest of them), and from then on that process also answers
requests that carry no ``_meta``, the way those revisions expect.

Who it is
---------
Always the agent. The server reads the session token from the session
file and nothing else: there is no code path here that sends the person's
credential, so no tool can hand the controls back or act as the person.

What a tool says back
---------------------
Every answer from the instrument is an ordinary tool result in words,
refusals included: what happened, why, and what to do next. `set`, `look`,
`mode` and `do` wait for the change to land and then say how much the
picture changed. A tool result is marked ``isError`` only when the tool
could not ask at all (no instrument running, arguments that do not fit the
schema).

Standard library only.
"""
from __future__ import annotations

import base64
import json
import os
import queue
import sys
import threading
import time

from . import assist
from . import recipes as _recipes
from . import renames
from . import session as _session

PROTOCOL_VERSION = "2026-07-28"
MODERN_VERSIONS = (PROTOCOL_VERSION,)
LEGACY_VERSIONS = ("2025-11-25", "2025-06-18", "2025-03-26", "2024-11-05")
SERVER_NAME = "lighteater"

META_VERSION = "io.modelcontextprotocol/protocolVersion"
META_CAPS = "io.modelcontextprotocol/clientCapabilities"
META_SERVER = "io.modelcontextprotocol/serverInfo"

PARSE_ERROR, INVALID_REQUEST = -32700, -32600
METHOD_NOT_FOUND, INVALID_PARAMS, INTERNAL_ERROR = -32601, -32602, -32603
UNSUPPORTED_VERSION = -32022

TOOLS_TTL_MS = 3600 * 1000        # the tool list is fixed for a release
DEFAULT_WAIT_S = 6.0              # how long a write waits to land, by default
MAX_WAIT_S = 30.0
SETTLE_S = 0.75                   # after it lands: past the measure's half-second window
SEE_WIDTH, SEE_MIN, SEE_MAX = 640, 160, 1280
WATCH_DEFAULT_S, WATCH_MAX_S = 5.0, 30.0
HTTP_TIMEOUT_S = 10.0

START_HINT = ("Start one from a shell, in the background, with no window "
              "and no camera: `lighteater run --headless --source synthetic "
              "--mode physarum &`. Then call sessions.")

INSTRUCTIONS = (
    "LightEater is a live video instrument: a camera or a file goes in, a "
    "picture comes out, and about eighty parameters shape it. These tools "
    "drive one that is already running.\n"
    "The loop: see (look at the picture), describe (find a parameter, a "
    "look or a recipe), change one thing (set, look, mode, do), read how "
    "much the picture changed in the reply, then see again. Do not "
    "describe a picture you have not looked at.\n"
    "Rules. A person wins: when someone touches the controls your changes "
    "are refused with `a person is flying` until they hand back with the T "
    "key or `lighteater handback`; wait, and never hand back for them. "
    "Never open the camera or the microphone unasked: start a session only "
    "with --source synthetic or a file. The flash floor cannot be turned "
    "off: the output is held to three flashes a second, full-frame changes "
    "land one per half second and sliders take two seconds to cross their "
    "range, so prefer slow moves and glides. Anything that must land on "
    "time goes in a cue list (play_cues) or a recipe (play_recipe), not in "
    "a live call. The full guide is docs/AGENT.md in the LightEater "
    "checkout; `lighteater guide` prints it.")


# ----------------------------------------------------------------------
# the instrument, as the agent
# ----------------------------------------------------------------------

class CouldNotAsk(Exception):
    """The instrument could not be asked at all: nothing running, several
    running and none picked, or the one picked did not answer."""


class Instrument:
    """Talks to a running instrument's control server with the session
    token, which makes every request the agent's."""

    def __init__(self, pid=None, runtime_dir=None):
        self.pid = pid
        self.runtime_dir = runtime_dir

    def session(self, pid=None):
        """``{"pid", "port", "token"}`` for the session to talk to. Only
        those three fields are taken from the session file."""
        want = pid or self.pid or os.environ.get("LIGHTEATER_SESSION") or None
        sess, problem = _session.find(want, runtime_dir=self.runtime_dir)
        if sess is None:
            raise CouldNotAsk(_no_session_words(problem))
        return {"pid": sess["pid"], "port": sess["port"],
                "token": sess["token"]}

    def sessions(self):
        problem = _session.folder_problem(self.runtime_dir)
        if problem is not None:
            raise CouldNotAsk(problem)
        return _session.list_sessions(self.runtime_dir)

    def _open(self, sess, method, path, body=None, timeout=HTTP_TIMEOUT_S):
        import urllib.request
        data = None if body is None else json.dumps(body).encode("utf-8")
        req = urllib.request.Request(
            "http://127.0.0.1:%d%s" % (int(sess["port"]), path),
            data=data, method=method)
        req.add_header("Authorization", "Bearer %s" % sess["token"])
        if data is not None:
            req.add_header("Content-Type", "application/json")
        return urllib.request.urlopen(req, timeout=timeout)

    def raw(self, method, path, body=None, pid=None, timeout=HTTP_TIMEOUT_S,
            sess=None):
        """``(bytes, content type)`` of one request."""
        import urllib.error
        sess = sess or self.session(pid)
        try:
            with self._open(sess, method, path, body, timeout) as r:
                return r.read(), str(r.headers.get("Content-Type", ""))
        except urllib.error.HTTPError as e:
            return e.read(), str(e.headers.get("Content-Type", ""))
        except (urllib.error.URLError, OSError) as e:
            raise CouldNotAsk(
                "The instrument (pid %s) did not answer on port %s (%s). It "
                "may be stopping or busy; call sessions to see what is "
                "running." % (sess["pid"], sess["port"],
                              getattr(e, "reason", e)))

    def call(self, method, path, body=None, pid=None, timeout=HTTP_TIMEOUT_S,
             sess=None):
        """One request; the instrument's reply as a dict."""
        payload, _ = self.raw(method, path, body, pid, timeout, sess)
        try:
            reply = json.loads(payload.decode("utf-8"))
        except ValueError:
            raise CouldNotAsk("The instrument sent something that is not "
                              "JSON; is this the right session?")
        if not isinstance(reply, dict):
            raise CouldNotAsk("The instrument sent something unexpected.")
        return reply

    def lines(self, path, pid=None, timeout=HTTP_TIMEOUT_S, stop=None):
        """The NDJSON lines of a streaming GET, as dicts, until it ends or
        `stop()` says so."""
        import urllib.error
        sess = self.session(pid)
        try:
            with self._open(sess, "GET", path, None, timeout) as r:
                for raw in r:
                    try:
                        yield json.loads(raw.decode("utf-8"))
                    except ValueError:
                        continue
                    if stop is not None and stop():
                        return
        except urllib.error.HTTPError as e:
            try:
                yield json.loads(e.read().decode("utf-8"))
            except ValueError:
                raise CouldNotAsk("The instrument refused the watch feed.")
        except (urllib.error.URLError, OSError) as e:
            raise CouldNotAsk("The watch feed ended early (%s)."
                              % getattr(e, "reason", e))


def _no_session_words(problem):
    text = str(problem)
    text = text[0].upper() + text[1:]
    if "no instrument is running" in problem:
        return "No instrument is running. " + START_HINT
    if "pick one with --session" in problem:
        return (text.replace("--session PID", "the session argument (a pid)")
                + ". Call sessions to see which is which.")
    return text + ". Call sessions to see what is running."


# ----------------------------------------------------------------------
# tool definitions
# ----------------------------------------------------------------------

_SESSION = {
    "type": "integer", "minimum": 1,
    "description": "The pid of the instrument to talk to. Leave it out when "
                   "one is running; sessions lists them.",
}
_WAIT = {
    "type": "number", "minimum": 0, "maximum": MAX_WAIT_S,
    "description": "The most seconds to wait for the change to land before "
                   "the picture is measured (default %g). 0 answers at once "
                   "and measures nothing." % DEFAULT_WAIT_S,
}
_CUES = {
    "type": "array", "minItems": 1, "maxItems": 5000,
    "description": "The cue list, in any order. Each cue has `at` (seconds "
                   "from the start) and exactly one of set, ramp, look, "
                   "mode, do.",
    "items": {
        "type": "object",
        "properties": {
            "at": {"type": "number", "minimum": 0,
                   "description": "Seconds from the start of the list."},
            "set": {"type": "object",
                    "description": "Parameter ids to values, like "
                                   "{\"physarum.gain\": 1.8}."},
            "ramp": {"type": "object",
                     "description": "Slider ids to targets, reached `over` "
                                    "seconds after `at`."},
            "look": {"type": "string", "description": "A look to recall."},
            "mode": {"type": "string", "description": "A mode to switch to."},
            "do": {"type": "string", "description": "A command to run."},
            "over": {"type": "number", "minimum": 0,
                     "description": "Seconds a ramp takes. Required with "
                                    "ramp, not allowed elsewhere."},
            "glide": {"type": "number", "minimum": 0,
                      "description": "Seconds the sliders in a set take to "
                                     "get there."},
            "note": {"type": "string", "description": "Free text, ignored."},
        },
        "required": ["at"],
        "additionalProperties": False,
    },
}


def _tool(name, title, description, properties=None, required=(),
          read_only=False):
    return {
        "name": name, "title": title, "description": description,
        "inputSchema": {"type": "object",
                        "properties": dict(properties or {}),
                        "required": list(required),
                        "additionalProperties": False},
        "annotations": {"title": title, "readOnlyHint": bool(read_only),
                        "destructiveHint": False, "openWorldHint": False},
    }


TOOLS = [
    _tool("see", "See the picture",
          "Look at what the instrument is putting out right now. Returns the "
          "current frame as an image (the clean output: no panel, no status "
          "line, the same picture a recording gets) and the status in words: "
          "mode, look, who is flying, frame rate, how bright the picture is "
          "and how much it is moving. Call it before you decide anything, "
          "and again once a change has landed. Do not describe a picture "
          "you have not seen.",
          {"width": {"type": "integer", "minimum": SEE_MIN,
                     "maximum": SEE_MAX,
                     "description": "Width of the image in pixels (default "
                                    "%d). Smaller is cheaper to look at."
                                    % SEE_WIDTH},
           "session": _SESSION}, read_only=True),
    _tool("describe", "Describe the controls",
          "What there is to change, by name. With no arguments it is short: "
          "what is running, the modes, the looks of the active mode and the "
          "recipes. With `mode` it lists that mode's parameters (id, range "
          "or options, value now, one line on what it does), its looks and "
          "its commands; mode `shared` lists the glitch rack (signal.*) and "
          "the global controls, which work in every mode. With `find` it "
          "lists only the parameters, looks and commands whose name or "
          "description contains that text, across every mode. It never "
          "lists everything at once.",
          {"mode": {"type": "string",
                    "description": "A mode id (particles, dithergirl, "
                                   "physarum, bender) or `shared`."},
           "find": {"type": "string", "minLength": 2,
                    "description": "Text to search for, like bright, "
                                   "colour or trail."},
           "session": _SESSION}, read_only=True),
    _tool("set", "Set a parameter",
          "Change one parameter of the picture. `id` is `<mode>.<name>`, "
          "`signal.<name>` or `global.<name>`, like physarum.gain (describe "
          "lists them). A near miss is matched to the real id when it can "
          "only mean one, and otherwise answered with the three nearest "
          "ids. `value` is a number for a slider, on or off for a switch, "
          "and the option's name for a choice (fire, not an index); for a "
          "slider min, max, default and a percentage like 50% also work. "
          "`glide` slides a slider there over that many seconds: slow moves "
          "read better, and a slider never crosses its range in under two "
          "seconds anyway. The reply says whether it applied, is gliding, "
          "was delayed by the flash floor or was refused and why, then how "
          "much the picture changed (barely changed, clearly changed). It "
          "is refused while a person or the autopilot is flying.",
          {"id": {"type": "string", "minLength": 1,
                  "description": "The parameter id, like physarum.exposure."},
           "value": {"type": ["string", "number", "boolean"],
                     "description": "The value: 1.8, on, fire, max, 50%."},
           "glide": {"type": "number", "minimum": 0, "maximum": 3600,
                     "description": "Seconds a slider takes to get there "
                                    "(default: as fast as the two-second "
                                    "slew limit allows)."},
           "wait": _WAIT, "session": _SESSION}, required=("id", "value")),
    _tool("look", "Recall a look",
          "Recall a saved look by name: a whole picture in one move "
          "(veinwork, inkblot, newsprint, embers). A look belongs to a mode "
          "and that mode is switched to first, so this is also the quickest "
          "way to a good starting point. It is a full-frame change, so the "
          "flash floor may delay it by half a second or so; the reply says "
          "when it lands and then how much the picture changed. An unknown "
          "name is answered with the nearest looks.",
          {"name": {"type": "string", "minLength": 1,
                    "description": "The look's name, like veinwork."},
           "wait": _WAIT, "session": _SESSION}, required=("name",)),
    _tool("mode", "Switch mode",
          "Switch the instrument to another mode: particles (a cloud of "
          "glowing dots), dithergirl (the picture redrawn in dots, patterns "
          "or characters), physarum (a slime mold growing veins toward "
          "light and movement) or bender (the frame bent as data). Each "
          "mode has its own parameters, looks and commands. It is a "
          "full-frame change, so the flash floor may delay it; the reply "
          "says when it lands and how much the picture changed.",
          {"name": {"type": "string", "minLength": 1,
                    "description": "The mode id: particles, dithergirl, "
                                   "physarum or bender."},
           "wait": _WAIT, "session": _SESSION}, required=("name",)),
    _tool("do", "Run a command",
          "Run a named one-shot command: a gesture such as physarum.burst "
          "(pour mold onto the subject) or physarum.wave (send a ripple "
          "out). describe with a mode lists that mode's commands. Commands "
          "marked `a person's` are refused. To switch something on or off "
          "prefer set, which says which way it went; a command that toggles "
          "cannot. The reply says what happened and how much the picture "
          "changed.",
          {"command": {"type": "string", "minLength": 1,
                       "description": "The command name, like "
                                      "physarum.burst."},
           "wait": _WAIT, "session": _SESSION}, required=("command",)),
    _tool("play_cues", "Play a cue list",
          "Play a timeline that lands on time. You take seconds to answer "
          "and the picture runs thirty times a second, so anything timed "
          "(a build, a hit on a beat) is written as a cue list and played "
          "by the instrument. The whole list is checked first and refused "
          "with every problem listed if any cue would not land. Playing a "
          "list replaces one that is already playing. Leave a second "
          "between a mode cue and the first cue for that mode. Use "
          "check_cues to rehearse without playing, watch to see cues fire, "
          "stop_cues to end it.",
          {"cues": _CUES,
           "title": {"type": "string",
                     "description": "A name for the list, shown in status."},
           "session": _SESSION}, required=("cues",)),
    _tool("check_cues", "Check a cue list",
          "Rehearse a cue list without playing it: every id, value, look, "
          "mode and command is checked against the instrument, following "
          "the mode the list itself would be in at each cue. Says how many "
          "cues and how long, or lists every problem in one pass. Changes "
          "nothing.",
          {"cues": _CUES, "session": _SESSION}, required=("cues",),
          read_only=True),
    _tool("stop_cues", "Stop the cues",
          "Stop the cue list or recipe that is playing. Glides already "
          "under way finish; nothing else fires. Says so when nothing was "
          "playing.",
          {"session": _SESSION}),
    _tool("watch", "Watch for a while",
          "Watch the instrument for a few seconds and get a summary, not a "
          "stream: where brightness and motion went, the frame rate, who "
          "was flying, and what happened since your last watch (cues that "
          "fired, glides that landed, refusals, a person touching the "
          "controls, a hand-back). Use it to wait for a glide or a recipe, "
          "or to wait out a person. It returns after `seconds` at most.",
          {"seconds": {"type": "number", "minimum": 1,
                       "maximum": WATCH_MAX_S,
                       "description": "How long to watch (default %g, at "
                                      "most %g)." % (WATCH_DEFAULT_S,
                                                     WATCH_MAX_S)},
           "session": _SESSION}, read_only=True),
    _tool("sessions", "List running instruments",
          "Which instruments are running and who is flying each: pid, mode, "
          "look, pilot (human, auto or agent), frame rate, and whether it "
          "has a window. Call it first. When none is running the reply says "
          "how to start one with no window and no camera. Never start one "
          "with a camera unless a person asked for that.",
          {}, read_only=True),
    _tool("recipes", "List recipes",
          "The recipes that ship with the instrument: named, tested "
          "timelines such as a build from minimal to dense, a creepy turn, "
          "calm paper ink or a hit on the drop. Each line has the name, its "
          "mode, its usual length and what it does. A recipe plays at any "
          "length (play_recipe with `over`).",
          {"mode": {"type": "string",
                    "description": "Only recipes for this mode id."}},
          read_only=True),
    _tool("play_recipe", "Play a recipe",
          "Play a recipe by name, stretched to `over` seconds from now to "
          "its last move (default: the recipe's own length). The recipe's "
          "mode is switched to first, so it works from anywhere. It plays "
          "as a cue list: the reply says how many cues over how long, watch "
          "shows them firing and stop_cues ends it. For a recipe that ends "
          "on a hit, `over` is how long until the hit.",
          {"name": {"type": "string", "minLength": 1,
                    "description": "The recipe's name; recipes lists them."},
           "over": {"type": "number", "minimum": 1, "maximum": 14400,
                    "description": "The whole length in seconds."},
           "session": _SESSION}, required=("name",)),
]
TOOL_NAMES = tuple(t["name"] for t in TOOLS)
_BY_NAME = {t["name"]: t for t in TOOLS}


# ----------------------------------------------------------------------
# a small validator for the schemas above
# ----------------------------------------------------------------------

_TYPES = {
    "string": lambda v: isinstance(v, str),
    "boolean": lambda v: isinstance(v, bool),
    "number": lambda v: isinstance(v, (int, float))
    and not isinstance(v, bool) and v == v and abs(v) != float("inf"),
    "integer": lambda v: (isinstance(v, int) and not isinstance(v, bool))
    or (isinstance(v, float) and v.is_integer()),
    "object": lambda v: isinstance(v, dict),
    "array": lambda v: isinstance(v, list),
}


def schema_problems(value, schema, where="arguments"):
    """What is wrong with `value` against `schema`, as sentences. Covers
    the keywords the tool schemas use: type, properties, required,
    additionalProperties false, items, minimum, maximum, minLength,
    minItems, maxItems."""
    kinds = schema.get("type")
    kinds = [kinds] if isinstance(kinds, str) else list(kinds or [])
    if kinds and not any(_TYPES[k](value) for k in kinds):
        return ["%s must be %s" % (where, " or ".join(
            ("an " if k[0] in "aeiou" else "a ") + k for k in kinds))]
    out = []
    if isinstance(value, dict) and "properties" in schema:
        props = schema["properties"]
        for name in schema.get("required", ()):
            if name not in value:
                out.append("%s needs `%s`" % (where, name))
        for name, sub in value.items():
            if name in props:
                out += schema_problems(sub, props[name], "`%s`" % name)
            elif schema.get("additionalProperties") is False:
                out.append("%s has no `%s` (it takes: %s)"
                           % (where, name, ", ".join(props) or "nothing"))
    if isinstance(value, list):
        if len(value) < schema.get("minItems", 0):
            out.append("%s needs at least %d" % (where, schema["minItems"]))
        if len(value) > schema.get("maxItems", len(value)):
            out.append("%s takes at most %d" % (where, schema["maxItems"]))
        if "items" in schema:
            for i, item in enumerate(value):
                out += schema_problems(item, schema["items"],
                                       "%s[%d]" % (where.strip("`"), i))
                if len(out) > 12:
                    break
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        if "minimum" in schema and value < schema["minimum"]:
            out.append("%s is at least %g" % (where, schema["minimum"]))
        if "maximum" in schema and value > schema["maximum"]:
            out.append("%s is at most %g" % (where, schema["maximum"]))
    if isinstance(value, str) and len(value.strip()) < schema.get(
            "minLength", 0):
        out.append("%s is too short" % where)
    return out


# ----------------------------------------------------------------------
# words
# ----------------------------------------------------------------------

def _g(v):
    if isinstance(v, bool):
        return "on" if v else "off"
    if isinstance(v, float):
        return "%g" % v
    return str(v)


def _pilot_words(st):
    pilot = st.get("pilot")
    if pilot == "human":
        touch = st.get("human_last_touch") or {}
        ago = touch.get("ago_s")
        when = "" if ago is None else " (they touched the controls %.0f s ago)" % ago
        return ("A person is flying%s: your changes are refused until they "
                "hand back with the T key in the window or `lighteater "
                "handback`. Wait; do not hand back for them." % when)
    if pilot == "auto":
        return ("The autopilot is flying: set global.autopilot off before "
                "anything else, and only if you were asked to take over.")
    return "You are flying: changes are accepted."


def status_words(st):
    """A status reply as a few plain lines."""
    lines = ["%s (%s) / look %s. %s fps, %sx%s, source %s%s." % (
        st.get("mode_title"), st.get("mode"), st.get("look"),
        _g(st.get("fps")), st["res"][0], st["res"][1], st.get("source"),
        "" if st.get("window") else ", no window")]
    lines.append(_pilot_words(st))
    b, m = float(st.get("brightness", 0)), float(st.get("motion", 0))
    lines.append("The picture is %s (brightness %.2f) and %s (motion %.3f)."
                 % (assist.brightness_word(b), b, assist.motion_word(m), m))
    if st.get("blackout"):
        lines.append("Blackout is on: the output is black until set "
                     "global.blackout off.")
    if (st.get("flash_limiter") or {}).get("active"):
        lines.append("The flash limiter is holding the output right now: "
                     "the picture is changing too fast. Slow down or lower "
                     "the amount.")
    if st.get("glides"):
        lines.append("Gliding: " + ", ".join(
            "%s to %s in %.1f s" % (k, _g(v["target"]), v["lands_in_s"])
            for k, v in st["glides"].items()) + ".")
    if st.get("waiting_changes"):
        lines.append("Waiting on the flash floor: %s."
                     % ", ".join(st["waiting_changes"]))
    cue = st.get("cue") or {}
    if cue.get("playing"):
        lines.append("Cues playing%s: %d of %d fired, at %.1f of %.1f s."
                     % (" (%s)" % cue["title"] if cue.get("title") else "",
                        cue["fired"], cue["total"], cue["position_s"],
                        cue["duration_s"]))
    if st.get("recording"):
        lines.append("Recording is on.")
    return "\n".join(lines)


def _param_line(pid, p):
    kind = p["type"]
    if kind == "cycle":
        rng = "one of " + " | ".join(str(o) for o in p["options"])
    elif kind == "toggle":
        rng = "on | off"
    elif p.get("min") is not None and p.get("max") is not None:
        rng = "%s to %s" % (_g(p["min"]), _g(p["max"]))
        if p.get("step"):
            rng += " in steps of %s" % _g(p["step"])
    else:
        rng = "a number"
    now = "" if "value" not in p else ", now %s" % _g(p["value"])
    tags = []
    if p.get("locked"):
        tags.append("a person's to change")
    if p.get("visible") is False:
        tags.append("idle until %s is on" % p["needs"] if p.get("needs")
                    else "idle in the current state")
    tag = (" [%s]" % "; ".join(tags)) if tags else ""
    return "%s: %s%s%s. %s" % (pid, rng, now, tag, p.get("tip") or p["label"])


def _command_line(name, c):
    who = "" if c.get("agent", True) else " [a person's: %s]" % c.get("why")
    return "%s: %s%s" % (name, c.get("help"), who)


def describe_words(d, mode=None, find=None, recipes=None):
    """A `describe` reply as text: short by default, one mode on request,
    or the lines that match `find`."""
    modes = d.get("modes") or {}
    shared = d.get("shared") or {}
    act = d.get("active") or {}
    lines = []
    if d.get("running"):
        lines.append("Running: %s / look %s, %s flying."
                     % (act.get("mode"), act.get("look"),
                        (d.get("pilot") or {}).get("pilot")))
    else:
        lines.append("Nothing is running: this is what the instrument can "
                     "do, with no values. " + START_HINT)
    if find:
        want = find.strip().lower()
        hits = []
        for mid, m in modes.items():
            for pid, p in m["params"].items():
                if want in (pid + " " + p["label"] + " " + p["tip"]).lower():
                    hits.append(_param_line(pid, p))
            for name, c in m["commands"].items():
                if want in (name + " " + str(c.get("help"))).lower():
                    hits.append("command " + _command_line(name, c))
            for look in m["looks"]:
                if want in look["name"].lower():
                    hits.append("look %s (in %s)" % (look["name"], mid))
        for pid, p in shared.get("params", {}).items():
            if want in (pid + " " + p["label"] + " " + p["tip"]).lower():
                hits.append(_param_line(pid, p))
        for r in (recipes or {}).values():
            if want in (r["name"] + " " + r["title"] + " "
                        + r["description"]).lower():
                hits.append("recipe %s (%s): %s" % (r["name"], r["mode"],
                                                    r["description"]))
        if not hits:
            lines.append("Nothing matches %r. Try a plainer word (bright, "
                         "colour, speed, trail), or describe with a mode."
                         % find)
        else:
            lines.append("%d match%s for %r:" % (len(hits), "" if len(hits)
                                                 == 1 else "es", find))
            lines += ["  " + h for h in hits[:40]]
            if len(hits) > 40:
                lines.append("  and %d more: narrow the search."
                             % (len(hits) - 40))
        return "\n".join(lines)
    if mode == "shared":
        lines.append("Shared controls (they work in every mode):")
        here = None
        if act.get("mode") in modes:
            here = set(modes[act["mode"]].get("shared_params") or [])
        for pid, p in shared.get("params", {}).items():
            if here is None or pid in here:
                lines.append("  " + _param_line(pid, p))
        cmds = shared.get("commands") or {}
        if cmds:
            lines.append("Shared commands (do):")
            lines += ["  " + _command_line(n, c) for n, c in cmds.items()
                      if c.get("agent", True)]
        return "\n".join(lines)
    if mode is not None:
        m = modes[mode]
        lines.append("%s (%s)%s: %s" % (
            m["title"], mode, ", active" if m["active"] else
            ", not active: switch with mode %s" % mode, m["about"]))
        lines.append("Looks (look): " + ", ".join(
            l["name"] for l in m["looks"]))
        lines.append("Parameters (set):")
        lines += ["  " + _param_line(pid, p) for pid, p in m["params"].items()]
        if m["commands"]:
            lines.append("Commands (do):")
            lines += ["  " + _command_line(n, c)
                      for n, c in m["commands"].items()]
        mine = [r for r in (recipes or {}).values() if r["mode"] == mode]
        if mine:
            lines.append("Recipes (play_recipe): " + ", ".join(
                r["name"] for r in mine))
        lines.append("Also: describe mode=shared for the glitch rack and the "
                     "global controls.")
        return "\n".join(lines)
    lines.append("Modes (mode):")
    for mid, m in modes.items():
        lines.append("  %s%s: %s. %d parameters, %d looks."
                     % (mid, " (active)" if m["active"] else "", m["about"],
                        len(m["params"]), len(m["looks"])))
    for mid, m in modes.items():
        if m["active"] or not d.get("running"):
            lines.append("Looks in %s (look): %s" % (mid, ", ".join(
                l["name"] for l in m["looks"])))
    lines.append("Shared in every mode: %d controls (signal.* is the glitch "
                 "rack, global.* the rest)." % len(shared.get("params", {})))
    if recipes:
        lines.append("Recipes (play_recipe): " + ", ".join(sorted(recipes)))
    lines.append("Next: describe mode=%s for its parameters, or describe "
                 "find=WORD to search every mode."
                 % (act.get("mode") or next(iter(modes), "physarum")))
    return "\n".join(lines)


_EVENT_WORDS = {
    "human_touch": "a person took the controls",
    "handback": "the controls were handed back",
    "autopilot": "the autopilot took the controls",
    "cue_start": "a cue list started",
    "cue_end": "the cue list finished",
    "cue_stop": "the cue list was stopped",
    "stop": "the instrument was told to stop",
}


def watch_words(lines, seconds):
    """A watch feed (status and event lines) as a short summary."""
    status = [l for l in lines if l.get("type") == "status"]
    events = [l for l in lines if l.get("type") == "event"]
    if not status:
        return "The instrument sent no status in %g s." % seconds
    first, last = status[0], status[-1]
    out = ["Watched %g s: %s / look %s, %s flying, %s fps." % (
        seconds, last.get("mode"), last.get("look"), last.get("pilot"),
        _g(last.get("fps")))]
    b = [float(s.get("brightness", 0)) for s in status]
    m = [float(s.get("motion", 0)) for s in status]
    drift = b[-1] - b[0]
    trend = ("steady" if abs(drift) < 0.02 else
             "rising" if drift > 0 else "falling")
    out.append("Brightness %.2f to %.2f (%s; low %.2f, high %.2f), now %s. "
               "Motion about %.3f, %s."
               % (b[0], b[-1], trend, min(b), max(b),
                  assist.brightness_word(b[-1]), sum(m) / len(m),
                  assist.motion_word(sum(m) / len(m))))
    if first.get("pilot") != last.get("pilot"):
        out.append("The pilot changed from %s to %s."
                   % (first.get("pilot"), last.get("pilot")))
    if any((s.get("flash_limiter") or {}).get("active") for s in status):
        out.append("The flash limiter held the output during this time.")
    if last.get("glides"):
        out.append("Still gliding: " + ", ".join(
            "%s to %s in %.1f s" % (k, _g(v["target"]), v["lands_in_s"])
            for k, v in last["glides"].items()) + ".")
    cue = last.get("cue") or {}
    if cue.get("playing"):
        out.append("Cues: %d of %d fired, at %.1f of %.1f s."
                   % (cue["fired"], cue["total"], cue["position_s"],
                      cue["duration_s"]))
    said = []
    for e in events:
        kind = e.get("event")
        if kind == "cue":
            said.append("cue at %g s (%s): %s" % (
                e.get("at", 0), e.get("action"),
                "; ".join(str(x) for x in e.get("messages") or [])))
        elif kind == "refused":
            said.append("refused %s: %s" % (e.get("op"), e.get("reason")))
        elif kind in _EVENT_WORDS:
            said.append(_EVENT_WORDS[kind])
        elif kind == "glide_done":
            said.append("%s landed at %s" % (e.get("id"), _g(e.get("value"))))
        elif kind == "glide_dropped":
            said.append("glide on %s stopped (%s)" % (e.get("id"),
                                                      e.get("reason")))
        elif kind == "landed":
            said.append("landed: %s" % e.get("what"))
    if said:
        out.append("What happened:")
        out += ["  " + s for s in said[-20:]]
        if len(said) > 20:
            out.insert(-20, "  (%d earlier events left out)" % (len(said) - 20))
    else:
        out.append("Nothing else happened.")
    out.append(_pilot_words(last))
    return "\n".join(out)


def refusal_words(reply, notes=()):
    """An instrument refusal as text: what it said, anything this side
    worked out, and what to do."""
    lines = [reply.get("message") or "refused"]
    for p in reply.get("problems") or []:
        lines.append("  " + str(p))
    lines += list(notes)
    what = assist.advice(reply)
    if what:
        lines.append("What to do: " + what)
    return "\n".join(lines)


# ----------------------------------------------------------------------
# the tools
# ----------------------------------------------------------------------

class Tools:
    """The tool calls. Each returns ``(content blocks, is_error)``."""

    def __init__(self, instrument=None, sleep=time.sleep, clock=time.monotonic):
        self.inst = instrument or Instrument()
        self._sleep, self._clock = sleep, clock
        # per session pid: the last event a watch has told the caller about
        # (at first, the newest one when this server first asked)
        self._seen = {}

    def call(self, name, args, cancelled=lambda: False):
        try:
            if name not in ("sessions", "recipes"):
                try:
                    self._mark(args.get("session"))
                except CouldNotAsk:
                    pass                 # the tool itself says why
            return getattr(self, "tool_" + name)(args, cancelled)
        except CouldNotAsk as e:
            return _text(str(e)), True

    def _mark(self, pid):
        """Remember where the event log stood the first time this server
        talks to a session, so watch reports only what came after."""
        sess = self.inst.session(pid)
        if sess["pid"] not in self._seen:
            st = self.inst.call("GET", "/status", sess=sess)
            self._seen[sess["pid"]] = int(st.get("seq") or 0)

    # ----- helpers -----
    def _pause(self, seconds, cancelled):
        """Sleep in short steps; False when the request was cancelled."""
        end = self._clock() + max(seconds, 0.0)
        while True:
            if cancelled():
                return False
            left = end - self._clock()
            if left <= 0:
                return True
            self._sleep(min(left, 0.1))

    def _after(self, reply, notes, t0, wait, cancelled, pid, check=None):
        """The words for a write that was accepted: what the instrument
        said, then (after waiting for it to land) how much the picture
        changed. `check()` returns a sentence when the change is not where
        it was headed, else None."""
        lines = [reply.get("message") or reply.get("result") or "done"]
        lines += list(notes)
        if reply.get("result") == "deferred":
            lines.append("The flash floor delayed it: full-frame changes "
                         "land one per half second. It lands by itself; do "
                         "not ask again.")
        if reply.get("unchanged"):
            lines.append("Nothing was changed, so the picture was not "
                         "measured.")
            return _text("\n".join(lines)), False
        if wait <= 0:
            lines.append("Not measured (wait 0): call see once it has "
                         "landed.")
            return _text("\n".join(lines)), False
        lands = float(reply.get("lands_in_s") or 0.0)
        if not self._pause(min(lands + SETTLE_S, wait), cancelled):
            return _text("\n".join(lines)), False
        if check is not None:
            said = check()
            if said:
                lines.append(said)
        over = min(self._clock() - t0 + 0.1, MAX_WAIT_S)
        ch = self.inst.call("GET", "/change?over=%.2f" % over, pid=pid)
        words = assist.change_words(ch)
        if words:
            lines.append(words)
        return _text("\n".join(lines)), False

    # ----- looking -----
    def tool_see(self, args, cancelled):
        pid = args.get("session")
        sess = self.inst.session(pid)
        width = int(args.get("width", SEE_WIDTH))
        st = self.inst.call("GET", "/status", sess=sess)
        if not st.get("ok"):
            return _text(refusal_words(st)), False
        data, ctype = self.inst.raw("GET", "/snapshot.jpg?w=%d&q=80" % width,
                                    sess=sess)
        if not ctype.startswith("image/"):
            try:
                why = refusal_words(json.loads(data.decode("utf-8")))
            except ValueError:
                why = "The instrument did not send a picture."
            return _text(why + "\n" + status_words(st)), False
        return [{"type": "image", "mimeType": "image/jpeg",
                 "data": base64.b64encode(data).decode("ascii")},
                {"type": "text", "text": status_words(st)}], False

    def tool_describe(self, args, cancelled):
        # an old mode id (dtouch.renames) reads as the mode it names now
        mode, find = renames.mode_id(args.get("mode")), args.get("find")
        found, _ = _recipes.load_all()
        try:
            d = self.inst.call("GET", "/describe", pid=args.get("session"))
        except CouldNotAsk as e:
            if args.get("session") or "No instrument is running" not in str(e):
                raise
            d = static_describe()
        if not d.get("ok"):
            return _text(refusal_words(d)), False
        if mode is not None and mode != "shared":
            real = assist.match_name(mode, list(d["modes"]), {
                mid: m["title"] for mid, m in d["modes"].items()})
            if real is None:
                return _text("refused: no mode %r\nWhat to do: use one of %s, "
                             "or shared." % (mode, ", ".join(d["modes"]))), False
            mode = real
        return _text(describe_words(d, mode, find, found)), False

    def tool_watch(self, args, cancelled):
        seconds = float(args.get("seconds", WATCH_DEFAULT_S))
        sess = self.inst.session(args.get("session"))
        since = self._seen.get(sess["pid"], 0)
        lines = []
        path = "/watch?every=0.5&seconds=%g&since=%d" % (seconds, since)
        for line in self.inst.lines(path, pid=sess["pid"],
                                    timeout=seconds + HTTP_TIMEOUT_S,
                                    stop=cancelled):
            if line.get("ok") is False:
                return _text(refusal_words(line)), False
            lines.append(line)
            if line.get("type") == "event":
                since = max(since, int(line.get("seq") or 0))
        self._seen[sess["pid"]] = since
        return _text(watch_words(lines, seconds)), False

    def tool_sessions(self, args, cancelled):
        live = self.inst.sessions()
        if not live:
            return _text("No instrument is running. " + START_HINT), False
        rows = []
        for s in live:
            sess = {"pid": s["pid"], "port": s["port"], "token": s["token"]}
            up = max(time.time() - float(s.get("started") or 0), 0)
            try:
                st = self.inst.call("GET", "/status", sess=sess, timeout=3.0)
            except CouldNotAsk:
                st = {}
            if st.get("ok"):
                rows.append("pid %s: %s / look %s, %s flying, %s fps, up "
                            "%.0f s, source %s, %s."
                            % (s["pid"], st.get("mode"), st.get("look"),
                               st.get("pilot"), _g(st.get("fps")), up,
                               s.get("source"),
                               "has a window" if s.get("window")
                               else "no window"))
            else:
                rows.append("pid %s: not answering." % s["pid"])
        head = ("1 instrument is running." if len(rows) == 1 else
                "%d instruments are running: pass `session` (a pid) to every "
                "tool to pick one." % len(rows))
        tail = ("Leave an instrument you did not start running. Stop one you "
                "started from a shell with `lighteater stop --session PID`.")
        return _text("\n".join([head] + rows + [tail])), False

    # ----- changing -----
    def tool_set(self, args, cancelled):
        pid = args.get("session")
        wait = float(args.get("wait", DEFAULT_WAIT_S))
        t0 = self._clock()

        def ask(method, path, body):
            return self.inst.call(method, path, body, pid=pid)

        reply, notes = assist.set_with_help(ask, args["id"], args["value"],
                                            float(args.get("glide", 0.0)))
        if not reply.get("ok"):
            return _text(refusal_words(reply, notes)), False
        real = reply.get("id")

        def check():
            from urllib.parse import quote
            g = self.inst.call("GET", "/get?id=" + quote(str(real)), pid=pid)
            if not g.get("ok"):
                return None
            if "gliding_to" in g:
                return ("Still gliding: %s is at %s and lands in %.1f s "
                        "more. The measure below is of the picture so far."
                        % (real, _g(g["value"]), g["lands_in_s"]))
            target = reply.get("target")
            same = (g["value"] == target or (
                isinstance(target, (int, float))
                and not isinstance(target, bool)
                and abs(float(g["value"]) - float(target)) < 1e-6))
            if same:
                return None
            st = self.inst.call("GET", "/status", pid=pid)
            who = st.get("pilot")
            why = ("a person took the controls" if who == "human" else
                   "the autopilot took the controls" if who == "auto" else
                   "something else set it (a look, a cue, or a newer set)")
            return ("It did not get there: %s is %s, not %s, because %s."
                    % (real, _g(g["value"]), _g(target), why))

        return self._after(reply, notes, t0, wait, cancelled, pid, check)

    def _named(self, kind, path, field, args, cancelled, check_for):
        """A look, mode or command by name, with the nearest names when
        the instrument does not know it."""
        pid = args.get("session")
        wait = float(args.get("wait", DEFAULT_WAIT_S))
        t0 = self._clock()

        def ask(method, path, body):
            return self.inst.call(method, path, body, pid=pid)

        reply, notes = assist.named_with_help(ask, kind, path, field,
                                              args[field].strip())
        if not reply.get("ok"):
            return _text(refusal_words(reply, notes)), False
        return self._after(reply, notes, t0, wait, cancelled, pid,
                           check_for(reply, pid))

    def tool_look(self, args, cancelled):
        def check_for(reply, pid):
            def check():
                st = self.inst.call("GET", "/status", pid=pid)
                if st.get("ok") and st.get("look") != reply.get("look"):
                    return ("Not there yet: the instrument is in %s / look "
                            "%s%s. Call see in a moment."
                            % (st.get("mode"), st.get("look"),
                               ", with %s still waiting" % ", ".join(
                                   st["waiting_changes"])
                               if st.get("waiting_changes") else ""))
                return None
            return check
        return self._named("look", "/look", "name", args, cancelled, check_for)

    def tool_mode(self, args, cancelled):
        def check_for(reply, pid):
            def check():
                st = self.inst.call("GET", "/status", pid=pid)
                if st.get("ok") and st.get("mode") != reply.get("mode"):
                    return ("Not there yet: the instrument is still in %s. "
                            "Call see in a moment." % st.get("mode"))
                return None
            return check
        return self._named("mode", "/mode", "name", args, cancelled, check_for)

    def tool_do(self, args, cancelled):
        return self._named("command", "/do", "command", args, cancelled,
                           lambda reply, pid: None)

    # ----- cues and recipes -----
    def _cue(self, action, args, cues=None, title=None, lead=None):
        body = {"action": action}
        if cues is not None:
            body["cues"] = cues
        if title:
            body["title"] = title
        reply = self.inst.call("POST", "/cue", body, pid=args.get("session"))
        if not reply.get("ok"):
            return _text(refusal_words(reply)), False
        lines = ([lead] if lead else []) + [reply.get("message") or "done"]
        if action == "play":
            lines.append("It plays by itself from now. watch shows the cues "
                         "as they fire; stop_cues ends it. A cue that fires "
                         "while a person is flying is refused and the clock "
                         "keeps running.")
        return _text("\n".join(lines)), False

    def tool_play_cues(self, args, cancelled):
        return self._cue("play", args, args["cues"], args.get("title"))

    def tool_check_cues(self, args, cancelled):
        return self._cue("check", args, args["cues"])

    def tool_stop_cues(self, args, cancelled):
        return self._cue("stop", args)

    def tool_recipes(self, args, cancelled):
        found, problems = _recipes.load_all()
        want = renames.mode_id(args.get("mode"))
        rows = [r for r in found.values() if not want or r["mode"] == want]
        if not rows:
            modes = sorted({r["mode"] for r in found.values()})
            return _text("No recipes%s. Recipes exist for: %s."
                         % (" for mode %s" % want if want else "",
                            ", ".join(modes) or "no mode")), False
        lines = ["%d recipe%s. Play one with play_recipe; `over` sets its "
                 "length in seconds." % (len(rows), "" if len(rows) == 1
                                         else "s")]
        for r in sorted(rows, key=lambda r: (r["mode"], r["name"])):
            lines.append("  %s (%s, usually %g s, at least %g s): %s"
                         % (r["name"], r["mode"], r["duration_s"],
                            r["min_duration_s"], r["description"]))
        for p in problems:
            lines.append("  left out: " + p)
        return _text("\n".join(lines)), False

    def tool_play_recipe(self, args, cancelled):
        found, _ = _recipes.load_all()
        asked = args["name"].strip()
        name = assist.match_name(asked, list(found), {
            n: r["title"] for n, r in found.items()})
        if name is None:
            return _text("refused: no recipe %r\nnearest recipes: %s\nWhat "
                         "to do: use one of those names; recipes lists them "
                         "all." % (asked, ", ".join(
                             assist.nearest(asked, list(found))))), False
        matched = "" if name == asked else "matched %s to %s\n" % (asked, name)
        try:
            plan = _recipes.expand(found[name], args.get("over"))
        except _recipes.RecipeError as e:
            return _text("refused: %s\n%sWhat to do: give `over` a length "
                         "the recipe can be played at (recipes lists each "
                         "one's shortest)." % (e, matched)), False
        lead = "%srecipe %s: %s" % (matched, name,
                                    found[name]["description"])
        return self._cue("play", args, plan["cues"], plan["title"], lead)


def _text(text):
    return [{"type": "text", "text": text}]


def static_describe():
    """The description of an instrument that is not running: what it can
    do, with no values. Builds the tables without a window, a camera or a
    session."""
    from . import paths
    from .control import ControlCore
    from .shell import Host
    host = Host(None, show=False, presets_path=paths.presets_file(),
                state_path=paths.state_file())
    return ControlCore(host).describe()


# ----------------------------------------------------------------------
# the protocol
# ----------------------------------------------------------------------

def _version():
    try:
        from importlib import metadata
        return metadata.version("lighteater")
    except Exception:                                # noqa: BLE001
        return "unknown"         # run from a checkout that is not installed


def _error(rid, code, message, data=None):
    err = {"code": code, "message": message}
    if data is not None:
        err["data"] = data
    return {"jsonrpc": "2.0", "id": rid, "error": err}


class Server:
    """The MCP server, one message at a time. `handle` takes a parsed
    JSON-RPC message and returns the response, or None for a notification.
    It holds one piece of state: whether a client has opened with the
    `initialize` handshake of an older revision."""

    def __init__(self, tools=None):
        self.tools = tools or Tools()
        self.legacy = None            # the handshake's version, once made
        self.info = {"name": SERVER_NAME, "title": "LightEater",
                     "version": _version()}

    # ----- results -----
    def _result(self, rid, body, modern, cacheable=False):
        body = dict(body)
        if modern:
            body["resultType"] = "complete"
            if cacheable:
                body["ttlMs"] = TOOLS_TTL_MS
                body["cacheScope"] = "public"
            body["_meta"] = {META_SERVER: dict(self.info)}
        return {"jsonrpc": "2.0", "id": rid, "result": body}

    def handle(self, msg, cancelled=lambda: False):
        if isinstance(msg, list):
            return _error(None, INVALID_REQUEST, "Invalid request: batches "
                          "are not supported, send one message per line")
        if not isinstance(msg, dict) or msg.get("jsonrpc") != "2.0":
            return _error(None, INVALID_REQUEST, "Invalid request: a message "
                          "is a JSON-RPC 2.0 object")
        method = msg.get("method")
        if not isinstance(method, str):
            return None                  # a response or noise: not ours
        if "id" not in msg:
            return None                  # a notification: never answered
        rid = msg["id"]
        if isinstance(rid, bool) or not isinstance(rid, (str, int)):
            return _error(None, INVALID_REQUEST, "Invalid request: id is a "
                          "string or an integer")
        params = msg.get("params")
        if params is None:
            params = {}
        if not isinstance(params, dict):
            return _error(rid, INVALID_PARAMS, "Invalid params: params is "
                          "an object")
        meta = params.get("_meta")
        meta = meta if isinstance(meta, dict) else {}
        if META_VERSION in meta:
            return self._modern(rid, method, params, meta, cancelled)
        return self._legacy(rid, method, params, cancelled)

    # ----- 2026-07-28: every request stands alone -----
    def _modern(self, rid, method, params, meta, cancelled):
        version = meta.get(META_VERSION)
        if version not in MODERN_VERSIONS:
            return _error(rid, UNSUPPORTED_VERSION,
                          "Unsupported protocol version",
                          {"supported": list(MODERN_VERSIONS + LEGACY_VERSIONS),
                           "requested": version})
        if not isinstance(meta.get(META_CAPS), dict):
            return _error(rid, INVALID_PARAMS, "Invalid params: _meta needs "
                          "%s (an object, {} is fine)" % META_CAPS)
        if method == "server/discover":
            return self._result(rid, {
                "supportedVersions": list(MODERN_VERSIONS + LEGACY_VERSIONS),
                "capabilities": {"tools": {"listChanged": False}},
                "instructions": INSTRUCTIONS}, True, cacheable=True)
        return self._common(rid, method, params, True, cancelled)

    # ----- 2025-11-25 and earlier: a handshake, then plain requests -----
    def _legacy(self, rid, method, params, cancelled):
        if method == "initialize":
            asked = params.get("protocolVersion")
            self.legacy = asked if asked in LEGACY_VERSIONS \
                else LEGACY_VERSIONS[0]
            return self._result(rid, {
                "protocolVersion": self.legacy,
                "capabilities": {"tools": {"listChanged": False}},
                "serverInfo": dict(self.info),
                "instructions": INSTRUCTIONS}, False)
        if method == "ping":
            return self._result(rid, {}, False)
        if self.legacy is None:
            return _error(
                rid, INVALID_PARAMS,
                "Invalid params: this request names no protocol version. "
                "This server speaks MCP %s (put %s in params._meta on every "
                "request) and, after an initialize handshake, %s."
                % (PROTOCOL_VERSION, META_VERSION,
                   ", ".join(LEGACY_VERSIONS)),
                {"supported": list(MODERN_VERSIONS + LEGACY_VERSIONS)})
        return self._common(rid, method, params, False, cancelled)

    def _common(self, rid, method, params, modern, cancelled):
        if method == "tools/list":
            return self._result(rid, {"tools": TOOLS}, modern, cacheable=True)
        if method == "tools/call":
            name = params.get("name")
            if name not in _BY_NAME:
                return _error(rid, INVALID_PARAMS, "Unknown tool: %s (the "
                              "tools are %s)" % (name, ", ".join(TOOL_NAMES)))
            args = params.get("arguments")
            args = {} if args is None else args
            problems = schema_problems(args, _BY_NAME[name]["inputSchema"])
            if problems:
                content, is_error = _text(
                    "The arguments to %s do not fit: %s.\nWhat to do: call "
                    "it again with arguments that match its schema."
                    % (name, "; ".join(problems))), True
            else:
                try:
                    content, is_error = self.tools.call(name, args, cancelled)
                except Exception as e:               # noqa: BLE001
                    # a tool that broke is still an answer in words
                    content, is_error = _text(
                        "The %s tool failed inside the server (%s: %s). "
                        "Nothing more was done. What to do: call see to "
                        "check the instrument, then try again."
                        % (name, type(e).__name__, e)), True
            return self._result(rid, {"content": content,
                                      "isError": bool(is_error)}, modern)
        return _error(rid, METHOD_NOT_FOUND, "Method not found: %s (this "
                      "server answers server/discover, tools/list and "
                      "tools/call)" % method)


def serve(stdin=None, stdout=None, server=None):
    """Read JSON-RPC messages, one per line, until standard input closes;
    write one response per line. Requests are handled one at a time, in
    order, and the ones already read are still answered after standard
    input closes, so requests can be piped in. A `notifications/cancelled`
    for a request that is waiting or running stops it, and no response is
    sent for it."""
    server = server or Server()
    stdin = stdin if stdin is not None else sys.stdin.buffer
    out = stdout if stdout is not None else sys.stdout.buffer
    if stdout is None:
        # the protocol owns standard output: a stray print goes to stderr
        sys.stdout = sys.stderr
    inbox = queue.Queue()
    pending, cancelled = set(), set()
    lock = threading.Lock()

    def key(rid):
        return (type(rid).__name__, rid)

    def reader():
        for raw in stdin:
            line = raw.strip()
            if not line:
                continue
            try:
                msg = json.loads(line.decode("utf-8"))
            except (ValueError, UnicodeDecodeError, RecursionError):
                inbox.put(("bad", None))
                continue
            if isinstance(msg, dict) and "id" not in msg \
                    and msg.get("method") == "notifications/cancelled":
                rid = (msg.get("params") or {}).get("requestId") \
                    if isinstance(msg.get("params"), dict) else None
                with lock:
                    if key(rid) in pending:
                        cancelled.add(key(rid))
                continue
            if isinstance(msg, dict) and "id" in msg and "method" in msg:
                try:
                    with lock:
                        pending.add(key(msg["id"]))
                except TypeError:
                    pass                 # an id that is not hashable: refused below
            inbox.put(("msg", msg))
        inbox.put(("eof", None))

    threading.Thread(target=reader, name="lighteater-mcp-reader",
                     daemon=True).start()

    def write(obj):
        out.write((json.dumps(obj) + "\n").encode("utf-8"))
        out.flush()

    while True:
        kind, msg = inbox.get()
        if kind == "eof":
            return 0
        if kind == "bad":
            write(_error(None, PARSE_ERROR, "Parse error: each line is one "
                         "JSON message"))
            continue
        rid = msg.get("id") if isinstance(msg, dict) else None
        try:
            k = key(rid)
            hash(k)
        except TypeError:
            k = None

        def gone():
            with lock:
                return k in cancelled

        reply = None if gone() else server.handle(msg, gone)
        with lock:
            dropped = k in cancelled
            pending.discard(k)
            cancelled.discard(k)
        if reply is not None and not dropped:
            try:
                write(reply)
            except (BrokenPipeError, OSError):
                return 0


def config_snippet(executable=None):
    """The ``.mcp.json`` entry that starts this server from this install,
    as a dict. The interpreter is the one running now. When the package is
    a checkout and not in site-packages, ``PYTHONPATH`` points at it so
    the entry works from any folder."""
    here = os.path.dirname(os.path.abspath(__file__))
    root = os.path.dirname(here)
    entry = {"command": executable or sys.executable,
             "args": ["-m", "dtouch", "mcp"]}
    if os.path.basename(root) not in ("site-packages", "dist-packages"):
        entry["env"] = {"PYTHONPATH": root}
    return {"mcpServers": {SERVER_NAME: entry}}


def main(argv=None):
    """`lighteater mcp [--print-config] [--session PID]`."""
    import argparse
    ap = argparse.ArgumentParser(
        prog="lighteater mcp",
        description="Serve the running instrument as Model Context Protocol "
                    "tools on standard input and output (MCP %s; also "
                    "answers the initialize handshake of %s). It always "
                    "acts as the agent."
                    % (PROTOCOL_VERSION, ", ".join(LEGACY_VERSIONS)))
    ap.add_argument("--print-config", action="store_true",
                    help="print the .mcp.json entry for this install and "
                         "exit")
    ap.add_argument("--session", metavar="PID", default=None,
                    help="which running instrument (default: the only one; "
                         "or $LIGHTEATER_SESSION). A tool call can also "
                         "name one.")
    args = ap.parse_args(argv)
    if args.print_config:
        print(json.dumps(config_snippet(), indent=2))
        return 0
    return serve(server=Server(Tools(Instrument(pid=args.session))))
