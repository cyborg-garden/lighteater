"""Recipes: named, described cue lists kept as data.

A recipe is a JSON file, one per recipe, that says what it does in words
and how to do it as a timeline. It lives in ``docs/recipes/`` of the
checkout (a person's own go in ``recipes/`` in the user data folder, and
``LIGHTEATER_RECIPES`` names more folders). The file's name is the recipe's
name.

    {
      "title": "Calm paper ink",
      "description": "Black ink on white paper, mirrored, slow.",
      "mode": "physarum",
      "look": "inkblot",
      "duration_s": 20,
      "min_duration_s": 6,
      "timeline": [
        {"at": 0.0, "ramp": {"physarum.gain": 0.7}, "over": 1.0},
        {"at": 0.5, "do": "physarum.wave"}
      ]
    }

A recipe is written for any length. In its timeline `at`, `over` and
`glide` are fractions of the recipe, 0 to 1, not seconds. `expand` turns
it into a plain cue list (`dtouch.cue`) for a length in seconds: the mode
is switched to first and the glitch rack is switched off, the look (if
any) is recalled a second later, and the timeline fills what is left, so
the whole list ends at the length asked for. A timeline entry is a `set`,
a `ramp`, a `look` or a `do`; the mode is the recipe's, so a timeline never
switches it.

The rack is switched off at the start because a look leaves it as it was
(it is a live switch, like a pedal), so without that a recipe would sound
like whatever played before it. A recipe that wants the rack turns it on
in its timeline.

A recipe is checked twice: its shape here, and every id, value, look and
command against the instrument when it is played (`ControlCore.check_cues`).
`tests/test_recipes.py` does both for every recipe that ships.

Standard library only.
"""
from __future__ import annotations

import json
import math
import os
import re

from . import renames

ENV_DIRS = "LIGHTEATER_RECIPES"
# The lead-in before the timeline: the mode switch takes the flash budget
# and lands on the next frame, and a look recalled after it needs the same.
LEAD_MODE_S = 1.0
LEAD_LOOK_S = 1.0
MIN_BODY_S = 2.0
RACK = "signal.glitch"
MAX_DURATION_S = 4 * 3600.0
_NAME = re.compile(r"^[a-z0-9]+(?:-[a-z0-9]+)*$")
_KINDS = ("set", "ramp", "look", "do")
_KEYS = {"title", "description", "mode", "look", "duration_s",
         "min_duration_s", "timeline", "tags"}
_ENTRY_KEYS = set(_KINDS) | {"at", "over", "glide", "note"}


class RecipeError(ValueError):
    """A recipe that cannot be used; the message names it and says why."""


def shipped_dir():
    """``docs/recipes`` beside the package: there in a checkout and in an
    editable install."""
    here = os.path.dirname(os.path.abspath(__file__))
    return os.path.join(os.path.dirname(here), "docs", "recipes")


def recipe_dirs(environ=None):
    """Folders recipes are read from, later ones winning on a name clash:
    the shipped ones, then the person's own, then ``LIGHTEATER_RECIPES``."""
    environ = os.environ if environ is None else environ
    dirs = [shipped_dir()]
    try:
        from . import paths
        dirs.append(os.path.join(paths.data_dir(environ), "recipes"))
    except Exception:                                # noqa: BLE001
        pass             # no user folder to read (tests guard the real one)
    for d in str(environ.get(ENV_DIRS, "")).split(os.pathsep):
        if d.strip():
            dirs.append(os.path.abspath(os.path.expanduser(d.strip())))
    return dirs


def _frac(raw, what, name, i):
    if isinstance(raw, bool) or not isinstance(raw, (int, float)) \
            or not math.isfinite(float(raw)) or not 0.0 <= float(raw) <= 1.0:
        raise RecipeError("recipe %s: timeline %d: %s is a fraction of the "
                          "recipe, 0 to 1" % (name, i, what))
    return float(raw)


def validate(name, data):
    """Check a recipe's shape and return it normalised (with `name`).
    Raises `RecipeError`. Ids and values are checked by the instrument."""
    if not _NAME.match(name or ""):
        raise RecipeError("recipe %r: a name is lower-case words joined by "
                          "hyphens, like calm-paper-ink" % name)
    if not isinstance(data, dict):
        raise RecipeError("recipe %s: the file is a JSON object" % name)
    unknown = set(data) - _KEYS
    if unknown:
        raise RecipeError("recipe %s: unknown key %s"
                          % (name, ", ".join(sorted(map(str, unknown)))))
    out = {"name": name}
    for key in ("title", "description", "mode"):
        v = data.get(key)
        if not isinstance(v, str) or not v.strip():
            raise RecipeError("recipe %s: %s is missing" % (name, key))
        out[key] = " ".join(v.split())
    out["mode"] = renames.mode_id(out["mode"])       # a renamed mode's old id
    look = data.get("look")
    if look is not None and (not isinstance(look, str) or not look.strip()):
        raise RecipeError("recipe %s: look is a look's name" % name)
    out["look"] = look.strip() if look else None
    tags = data.get("tags", [])
    if not isinstance(tags, list) or not all(isinstance(t, str) for t in tags):
        raise RecipeError("recipe %s: tags is a list of words" % name)
    out["tags"] = list(tags)
    lead = LEAD_MODE_S + (LEAD_LOOK_S if out["look"] else 0.0)
    for key, default in (("duration_s", None),
                         ("min_duration_s", lead + MIN_BODY_S)):
        v = data.get(key, default)
        if isinstance(v, bool) or not isinstance(v, (int, float)) \
                or not math.isfinite(float(v)):
            raise RecipeError("recipe %s: %s is a number of seconds"
                              % (name, key))
        out[key] = float(v)
    if out["min_duration_s"] < lead + MIN_BODY_S:
        raise RecipeError("recipe %s: min_duration_s is at least %g (the "
                          "lead-in plus %g s)" % (name, lead + MIN_BODY_S,
                                                  MIN_BODY_S))
    if not out["min_duration_s"] <= out["duration_s"] <= MAX_DURATION_S:
        raise RecipeError("recipe %s: duration_s is between min_duration_s "
                          "and %g" % (name, MAX_DURATION_S))
    timeline = data.get("timeline")
    if not isinstance(timeline, list) or not timeline:
        raise RecipeError("recipe %s: timeline is a list with at least one "
                          "entry" % name)
    entries = []
    for i, raw in enumerate(timeline):
        if not isinstance(raw, dict):
            raise RecipeError("recipe %s: timeline %d is an object" % (name, i))
        unknown = set(raw) - _ENTRY_KEYS
        if unknown:
            raise RecipeError("recipe %s: timeline %d: unknown key %s (a "
                              "timeline never switches mode)"
                              % (name, i, ", ".join(sorted(map(str, unknown)))))
        kinds = [k for k in _KINDS if k in raw]
        if len(kinds) != 1:
            raise RecipeError("recipe %s: timeline %d needs exactly one of %s"
                              % (name, i, ", ".join(_KINDS)))
        kind = kinds[0]
        entry = {"at": _frac(raw.get("at"), "at", name, i), kind: raw[kind]}
        if kind in ("set", "ramp"):
            if not isinstance(raw[kind], dict) or not raw[kind]:
                raise RecipeError("recipe %s: timeline %d: %s takes an object "
                                  "of ids to values" % (name, i, kind))
        elif not isinstance(raw[kind], str) or not raw[kind].strip():
            raise RecipeError("recipe %s: timeline %d: %s takes a name"
                              % (name, i, kind))
        if kind == "ramp":
            if "over" not in raw:
                raise RecipeError("recipe %s: timeline %d: ramp needs over"
                                  % (name, i))
            entry["over"] = _frac(raw["over"], "over", name, i)
            if entry["at"] + entry["over"] > 1.0 + 1e-9:
                raise RecipeError("recipe %s: timeline %d: the ramp runs past "
                                  "the end (at + over is more than 1)"
                                  % (name, i))
        elif "over" in raw:
            raise RecipeError("recipe %s: timeline %d: over belongs to ramp"
                              % (name, i))
        if "glide" in raw:
            if kind != "set":
                raise RecipeError("recipe %s: timeline %d: glide belongs to "
                                  "set" % (name, i))
            entry["glide"] = _frac(raw["glide"], "glide", name, i)
        if isinstance(raw.get("note"), str) and raw["note"].strip():
            entry["note"] = raw["note"].strip()
        entries.append(entry)
    out["timeline"] = entries
    return out


def load_all(dirs=None):
    """``({name: recipe}, [problems])`` from every recipe folder. A file
    that does not parse or validate is left out and named in `problems`."""
    found, problems = {}, []
    for d in (recipe_dirs() if dirs is None else dirs):
        try:
            names = sorted(os.listdir(d))
        except OSError:
            continue
        for fname in names:
            if not fname.endswith(".json"):
                continue
            path = os.path.join(d, fname)
            try:
                with open(path, encoding="utf-8") as f:
                    data = json.load(f)
                recipe = validate(fname[:-5], data)
            except (OSError, ValueError) as e:
                problems.append("%s: %s" % (path, e))
                continue
            recipe["file"] = path
            found[recipe["name"]] = recipe
    return found, problems


def expand(recipe, over=None):
    """A recipe as a plain cue list for a length in seconds: ``{"title":
    ..., "cues": [...]}``, ready for `lighteater cue` or ``POST /cue``.
    `over` is the whole length, lead-in included; None is the recipe's own
    `duration_s`. Raises `RecipeError` when it is shorter than the recipe
    can be played."""
    name = recipe["name"]
    total = recipe["duration_s"] if over is None else over
    if isinstance(total, bool) or not isinstance(total, (int, float)) \
            or not math.isfinite(float(total)):
        raise RecipeError("recipe %s: the length is a number of seconds" % name)
    total = float(total)
    if total < recipe["min_duration_s"]:
        raise RecipeError("recipe %s needs at least %g s (asked for %g)"
                          % (name, recipe["min_duration_s"], total))
    if total > MAX_DURATION_S:
        raise RecipeError("recipe %s: at most %g s" % (name, MAX_DURATION_S))
    lead = LEAD_MODE_S
    cues = [{"at": 0, "mode": recipe["mode"], "note": "recipe " + name},
            {"at": 0, "set": {RACK: False},
             "note": "start clean: a look leaves the rack as it was"}]
    if recipe["look"]:
        cues.append({"at": LEAD_MODE_S, "look": recipe["look"]})
        lead += LEAD_LOOK_S
    body = total - lead
    for entry in recipe["timeline"]:
        cue = {"at": round(lead + entry["at"] * body, 3)}
        for kind in _KINDS:
            if kind in entry:
                cue[kind] = entry[kind]
        if "over" in entry:
            cue["over"] = round(entry["over"] * body, 3)
        if "glide" in entry:
            cue["glide"] = round(entry["glide"] * body, 3)
        if "note" in entry:
            cue["note"] = entry["note"]
        cues.append(cue)
    return {"title": "%s (%g s)" % (recipe["title"], total), "cues": cues}


def summary(recipe):
    """One line for a list: name, mode, default length, what it does."""
    return "%-22s %-10s %4g s  %s" % (recipe["name"], recipe["mode"],
                                      recipe["duration_s"],
                                      recipe["description"])
