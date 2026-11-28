"""Help for a caller that is nearly right, and plain words for the replies.

The control core answers exactly: an id it does not know is refused. This
module sits on the caller's side of that (the `lighteater` command and the
MCP server) and does three things with the instrument's own description:

- matches a near-miss id or value to the real one when there is exactly one
  thing it can mean (``gain`` in Physarum is ``physarum.gain``; ``floyd`` is
  ``Floyd-Steinberg``), and otherwise names the three nearest;
- says what to do about a refusal (`advice`);
- turns the picture-change measure into words (`change_words`).

A match is always said out loud in the reply, so the caller learns the real
name. Cue lists get none of this: a list is checked exactly, in rehearsal.

Standard library only; no sockets. `set_with_help` takes the function that
talks to the instrument.
"""
from __future__ import annotations

import difflib
import math

SUGGEST = 3
# A typo is taken as the real name only when one candidate is this close
# and the next one is clearly further away.
TYPO_MIN = 0.84
TYPO_LEAD = 0.06

_ON = {"enable", "enabled", "active", "activate"}
_OFF = {"disable", "disabled", "inactive", "deactivate", "none"}


def norm(text):
    """Lower case, letters and digits only: ``Floyd-Steinberg`` and
    ``floyd steinberg`` are the same thing to a person."""
    return "".join(c for c in str(text).lower() if c.isalnum())


def _ratio(a, b):
    return difflib.SequenceMatcher(None, a, b).ratio()


# ----------------------------------------------------------------------
# the description, flattened
# ----------------------------------------------------------------------

def params_of(describe):
    """Every parameter in a `describe` reply as ``{id: row}``. Each row is
    the described parameter plus ``mode`` (its mode id, or None for the
    shared ones) and ``usable``: can it be set in the mode that is active
    now. With nothing running every parameter counts as usable."""
    out = {}
    active = (describe.get("active") or {}).get("mode")
    modes = describe.get("modes") or {}
    shared_here = None
    if active in modes:
        shared_here = set(modes[active].get("shared_params") or [])
    for mid, m in modes.items():
        for pid, p in (m.get("params") or {}).items():
            out[pid] = dict(p, id=pid, mode=mid,
                            usable=active is None or mid == active)
    for pid, p in ((describe.get("shared") or {}).get("params") or {}).items():
        out[pid] = dict(p, id=pid, mode=None,
                        usable=shared_here is None or pid in shared_here)
    return out


def looks_of(describe):
    """``{look name: mode id}`` for every look, the active mode's first."""
    out = {}
    modes = describe.get("modes") or {}
    active = (describe.get("active") or {}).get("mode")
    order = [m for m in modes if m == active] + [m for m in modes if m != active]
    for mid in order:
        for look in modes[mid].get("looks") or []:
            out.setdefault(look["name"], mid)
    return out


def commands_of(describe):
    """``{command name: row}`` with ``mode`` and ``usable`` like
    `params_of`."""
    out = {}
    active = (describe.get("active") or {}).get("mode")
    for mid, m in (describe.get("modes") or {}).items():
        for name, c in (m.get("commands") or {}).items():
            out[name] = dict(c, mode=mid,
                             usable=active is None or mid == active)
    for name, c in ((describe.get("shared") or {}).get("commands")
                    or {}).items():
        out[name] = dict(c, mode=None, usable=True)
    return out


# ----------------------------------------------------------------------
# nearest names
# ----------------------------------------------------------------------

def _score(asked, name):
    """How close `asked` is to the dotted `name`, 0..1: the better of the
    whole name and its last part, so ``exposre`` finds
    ``physarum.exposure``."""
    a, n = norm(asked), norm(name)
    key = norm(str(name).rsplit(".", 1)[-1])
    akey = norm(str(asked).rsplit(".", 1)[-1])
    return max(_ratio(a, n), _ratio(akey, key) * 0.97)


def nearest(asked, names, n=SUGGEST, prefer=None):
    """The `n` names closest to `asked`, best first. Always returns up to
    `n`, however far off they are. `prefer` (a set) is the names that can be
    used right now; one of them wins a tie."""
    prefer = prefer or ()
    ranked = sorted(names, key=lambda name: (
        -(_score(asked, name) + (0.04 if name in prefer else 0.0)), name))
    return ranked[:n]


def _swapped(a, b):
    """True when `b` is `a` with two neighbouring letters swapped."""
    if len(a) != len(b) or a == b:
        return False
    diff = [i for i in range(len(a)) if a[i] != b[i]]
    return (len(diff) == 2 and diff[1] == diff[0] + 1
            and a[diff[0]] == b[diff[1]] and a[diff[1]] == b[diff[0]])


def _one(found):
    found = sorted(set(found))
    return found[0] if len(found) == 1 else None


def match_name(asked, names, labels=None, prefer=None):
    """The single name `asked` can mean, or None.

    Tried in order, each only when it gives exactly one answer: the name
    with case and punctuation ignored; its last part (``gain``) or its
    label (``Exposure``); an opening of three or more letters; two
    neighbouring letters swapped; a close typo. `prefer` narrows every
    step to the names usable now when any of them fit."""
    names = list(names)
    labels = labels or {}
    a = norm(asked)
    if not a:
        return None
    if asked in names:
        return asked

    def pick(test):
        hits = [n for n in names if test(n)]
        if prefer:
            usable = [n for n in hits if n in prefer]
            hits = usable or hits
        return _one(hits)

    def key(n):
        return norm(str(n).rsplit(".", 1)[-1])

    for test in (
            lambda n: norm(n) == a,
            lambda n: key(n) == a or norm(labels.get(n, "")) == a,
            lambda n: len(a) >= 3 and (norm(n).startswith(a)
                                       or key(n).startswith(a)),
            # two letters swapped (fier, gian): a ratio scores these low
            lambda n: len(a) >= 4 and (_swapped(a, norm(n))
                                       or _swapped(a, key(n)))):
        got = pick(test)
        if got is not None:
            return got
    pool = [n for n in names if not prefer or n in prefer] or names
    scored = sorted(((_score(asked, n), n) for n in pool), reverse=True)
    if scored and scored[0][0] >= TYPO_MIN and (
            len(scored) == 1 or scored[0][0] - scored[1][0] >= TYPO_LEAD):
        return scored[0][1]
    return None


def resolve_id(asked, describe):
    """``(id, None)`` when `asked` means one parameter that can be set now,
    else ``(None, [the three nearest ids])``."""
    params = params_of(describe)
    usable = {pid for pid, p in params.items() if p["usable"]}
    labels = {pid: p.get("label", "") for pid, p in params.items()}
    got = match_name(asked, list(params), labels, prefer=usable)
    if got is not None and got in usable:
        return got, None
    return None, nearest(asked, list(params), prefer=usable)


def resolve_value(param, asked):
    """``(value, None)`` when `asked` means one value the parameter takes,
    else ``(None, [nearest options])``. `param` is one row of `params_of`.

    A cycle takes a near miss of an option. A toggle takes enable and
    disable. A slider takes ``min``, ``max``, ``default`` and a percentage
    of its range (``50%``)."""
    kind = param.get("type")
    text = str(asked).strip()
    low = text.lower()
    if kind == "cycle":
        options = [str(o) for o in param.get("options") or []]
        got = match_name(text, options)
        if got is None and len(norm(text)) >= 3:
            got = _one(o for o in options if norm(text) in norm(o))
        if got is not None:
            return got, None
        return None, (options if len(options) <= 6
                      else nearest(text, options))
    if kind == "toggle":
        if low in _ON:
            return True, None
        if low in _OFF:
            return False, None
        return None, ["on", "off"]
    lo, hi = param.get("min"), param.get("max")
    if low in ("min", "minimum", "lowest") and lo is not None:
        return lo, None
    if low in ("max", "maximum", "highest", "full") and hi is not None:
        return hi, None
    if low in ("default", "reset") and param.get("default") is not None:
        return param["default"], None
    if low.endswith("%") and lo is not None and hi is not None:
        try:
            frac = float(low[:-1]) / 100.0
        except ValueError:
            frac = float("nan")
        if math.isfinite(frac):
            return lo + (hi - lo) * min(max(frac, 0.0), 1.0), None
    return None, []


# ----------------------------------------------------------------------
# a set that helps
# ----------------------------------------------------------------------

def takes(param, value):
    """True when the instrument takes `value` for `param` as it is (the
    same rules as `dtouch.params.coerce`, without the range check)."""
    from .params import _FALSE, _TRUE
    kind = param.get("type")
    if kind == "toggle":
        if isinstance(value, bool) or value in (0, 1):
            return True
        return str(value).strip().lower() in (_TRUE | _FALSE)
    if kind == "cycle":
        text = str(value).strip().lower()
        return any(str(o).lower() == text
                   for o in param.get("options") or [])
    if isinstance(value, bool):
        return False
    try:
        return math.isfinite(float(value))
    except (TypeError, ValueError):
        return False


def set_with_help(call, pid, value, glide=0.0):
    """Set a parameter, matching a near-miss id or value to the real one.

    `call(method, path, body)` talks to the instrument and returns its
    reply as a dict. The instrument's own description is read first, so a
    near miss is matched before anything is sent and only one set goes
    out: the instrument's event log holds what was really asked, not a
    trail of refused guesses. What cannot be matched is sent as asked, and
    the instrument's refusal says why. Returns ``(reply, notes)``: `notes`
    are sentences for the caller (what was matched to what, or the nearest
    names)."""
    notes = []
    describe = call("GET", "/describe", None)
    if describe.get("ok"):
        params = params_of(describe)
        if pid not in params:
            real, near = resolve_id(pid, describe)
            if real is None:
                notes.append(_nearest_ids(near, params, describe))
            else:
                notes.append("matched %s to %s" % (pid, real))
                pid = real
        row = params.get(pid)
        if row is not None and not takes(row, value):
            real, _ = resolve_value(row, value)
            if real is not None:
                notes.append("matched %s to %s" % (value, fmt(real)))
                value = real
    reply = call("POST", "/set", {"id": pid, "value": value, "glide": glide})
    if notes:
        reply = dict(reply, notes=list(notes))
    return reply, notes


def named_with_help(call, kind, path, field, asked):
    """Recall a look, switch a mode or run a command by name, matching a
    near miss to the real name first, like `set_with_help`. `kind` is
    ``look``, ``mode`` or ``command``; `path` and `field` are the request
    (``/look``, ``name``). Returns ``(reply, notes)``."""
    notes = []
    describe = call("GET", "/describe", None)
    if describe.get("ok") and asked not in known_names(kind, describe):
        real, near = name_help(kind, asked, describe)
        if real is not None:
            notes.append("matched %s to %s" % (asked, real))
            asked = real
        else:
            notes.append(near)
    reply = call("POST", path, {field: asked})
    if notes:
        reply = dict(reply, notes=list(notes))
    return reply, notes


def known_names(kind, describe):
    """Every name of `kind` the instrument takes exactly: look names, mode
    ids and titles, or command names (a person's included: the instrument
    gives the reason it refuses those)."""
    if kind == "look":
        return set(looks_of(describe))
    if kind == "mode":
        modes = describe.get("modes") or {}
        return set(modes) | {m.get("title") for m in modes.values()}
    return set(commands_of(describe))


def _nearest_ids(near, params, describe):
    active = (describe.get("active") or {}).get("mode")
    parts = []
    for pid in near:
        p = params[pid]
        if p["usable"] or p["mode"] is None:
            parts.append(pid)
        else:
            parts.append("%s (in %s; the active mode is %s)"
                         % (pid, p["mode"], active))
    return "nearest ids: " + ", ".join(parts)


def name_help(kind, asked, describe):
    """For a look, mode or command name the instrument does not know:
    ``(real name or None, sentence naming the nearest)``. A look or command
    of the active mode wins a tie; one of another mode still matches (a
    look switches to its mode; a command says which mode it needs)."""
    active = (describe.get("active") or {}).get("mode")
    if kind == "mode":
        modes = describe.get("modes") or {}
        labels = {mid: m.get("title", "") for mid, m in modes.items()}
        got = match_name(asked, list(modes), labels)
        return got, "modes: " + ", ".join(modes)
    if kind == "look":
        looks = looks_of(describe)
        names = list(looks)
        prefer = {n for n, mid in looks.items() if mid == active}
        got = (match_name(asked, names, prefer=prefer)
               or match_name(asked, names))
        shown = nearest(asked, names, prefer=prefer)
        return got, "nearest looks: " + ", ".join(
            n if looks[n] == active else "%s (%s)" % (n, looks[n])
            for n in shown)
    cmds = commands_of(describe)
    mine = [n for n, c in cmds.items() if c.get("agent", True)]
    prefer = {n for n in mine if cmds[n]["usable"]}
    got = match_name(asked, mine, prefer=prefer) or match_name(asked, mine)
    shown = nearest(asked, list(cmds), prefer=prefer)
    return got, "nearest commands: " + ", ".join(
        n if cmds[n].get("agent", True) else "%s (a person's)" % n
        for n in shown)


# ----------------------------------------------------------------------
# words
# ----------------------------------------------------------------------

def fmt(v):
    if isinstance(v, bool):
        return "on" if v else "off"
    if isinstance(v, float):
        return ("%.4f" % v).rstrip("0").rstrip(".")
    return str(v)


ADVICE = {
    "paused": "A person has the controls and you do not take them back. "
              "Tell them you are ready: they hand back with the T key in "
              "the window or by running `lighteater handback`. Until then "
              "you can still look (see, watch, describe).",
    "autopilot": "The autopilot is flying. Turn it off with set "
                 "global.autopilot off, and only if you were asked to take "
                 "over.",
    "wrong_mode": "Switch to that mode first (mode), or recall one of its "
                  "looks, then ask again.",
    "not_in_this_mode": "This mode has its own control for that; describe "
                        "the active mode to find it.",
    "unknown_id": "Use one of the nearest ids, or describe the mode to see "
                  "every id.",
    "unknown_look": "Use one of the nearest looks; describe lists them all.",
    "unknown_mode": "Use one of the mode ids listed.",
    "unknown_command": "Use one of the nearest commands; describe the mode "
                       "to see them all.",
    "bad_value": "Give a value inside the range or one of the options "
                 "listed.",
    "locked": "This one is a person's to change. Leave it.",
    "not_for_agents": "This one is a person's to run. Leave it.",
    "needs_a_person": "Only a person in the window can turn this on. Leave "
                      "it, and say so if they asked for it.",
    "not_now": "Nothing was changed. Do what the reason says, then ask "
               "again.",
    "busy": "Too many full-frame changes are queued. One lands every half "
            "second: wait two seconds and ask again.",
    "bad_cues": "Nothing was played. Fix every problem listed and check "
                "again.",
    "no_frame": "The instrument has only just started. Ask again in a "
                "second.",
    "not_running": "The instrument has stopped. Start one with `lighteater "
                   "run --headless --source synthetic` (no window, no "
                   "camera).",
    "timeout": "Check status (see or watch) before asking again.",
}


def advice(reply):
    """What to do about a refusal, as a sentence. The instrument's own
    `hint` wins when it gave one. Empty for a reply that is not a refusal
    or needs no advice."""
    if not isinstance(reply, dict) or reply.get("ok"):
        return ""
    if reply.get("hint"):
        hint = str(reply["hint"]).rstrip(".")
        hint = hint[0].upper() + hint[1:] + "."
        return hint + (" Do not hand back for them."
                       if reply.get("error") == "paused" else "")
    return ADVICE.get(reply.get("error"), "")


def brightness_word(b):
    if b < 0.02:
        return "black"
    if b < 0.1:
        return "very dark"
    if b < 0.3:
        return "dark"
    if b < 0.6:
        return "mid-bright"
    if b < 0.85:
        return "bright"
    return "nearly white"


def motion_word(m):
    if m < 0.0008:
        return "still"
    if m < 0.008:
        return "moving gently"
    if m < 0.04:
        return "moving"
    return "busy"


# The picture-change measures (`ControlCore.change`) run 0..1. `change` is
# where things are (layout); `look_change` is what the picture is made of
# (its colours and grain). Below the first step each is noise. A change
# counts as the caller's own only by how far it stands above what the
# picture did by itself over the same span.
WORDS = ("did not change", "barely changed", "changed a little",
         "clearly changed", "changed a lot")
#                 nothing  little  clear  lot
CHANGE_STEPS = (0.004, 0.012, 0.035, 0.12)
LOOK_STEPS = (0.004, 0.02, 0.06, 0.2)
CHANGE_NOTHING = CHANGE_STEPS[0]
OWN_MOTION_MARGIN = 1.3


# Each step past `nothing` is also at least this many times the picture's
# own motion: the busier the picture, the more a change must stand out.
OWN_STEP_SCALE = (0.5, 1.0, 2.0)


def change_word(change, baseline=None, steps=CHANGE_STEPS):
    """One of `WORDS` for one measure, set against the picture's own
    motion over the same span (`baseline`)."""
    if change < steps[0]:
        return WORDS[0]
    own = baseline or 0.0
    if own and change < own * OWN_MOTION_MARGIN:
        return WORDS[1]
    extra = change - own
    for word, step, scale in zip(WORDS[1:], steps[1:], OWN_STEP_SCALE):
        if extra < max(step, scale * own):
            return word
    return WORDS[-1]


def picture_word(ch):
    """The word for a `change` reply: the stronger of the layout measure
    and the colour-and-grain measure."""
    words = [change_word(float(ch["change"]), ch.get("baseline"))]
    if ch.get("look_change") is not None:
        words.append(change_word(float(ch["look_change"]),
                                 ch.get("look_baseline"), LOOK_STEPS))
    return max(words, key=WORDS.index)


def change_words(ch):
    """A `change` reply as one sentence about the picture, with the numbers
    behind the word."""
    if not isinstance(ch, dict) or not ch.get("ok"):
        return ""
    if ch.get("blackout"):
        return ("Picture: the output is blacked out, so nothing shows "
                "(set global.blackout off to see it).")
    word = picture_word(ch)
    span = float(ch.get("over_s") or 0.0)
    c, look = float(ch["change"]), ch.get("look_change")
    nums = "layout %.3f" % c
    if look is not None:
        nums += ", colour and grain %.3f" % float(look)
    text = "Picture: %s against %.1f s ago (%s" % (word, span, nums)
    b, lb = ch.get("baseline"), ch.get("look_baseline")
    if b is None:
        text += ")"
    else:
        own = "%.3f" % b + ("" if lb is None else " and %.3f" % lb)
        text += "; by itself it moves %s over that long)" % own
        if word == WORDS[1]:
            text += (". The picture moves a lot by itself, so a small "
                     "change may not show in these numbers: look with see")
    now, was = ch.get("brightness"), ch.get("brightness_before")
    if now is not None and was is not None:
        if now < 0.02:
            text += ". It is black now"
        elif abs(now - was) >= 0.03:
            text += ". It got %s (%.2f to %.2f)" % (
                "brighter" if now > was else "darker", was, now)
    return text + "."
