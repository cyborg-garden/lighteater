"""Old mode names that still work after a mode is renamed.

A renamed mode keeps answering to its old id wherever that id was typed or
saved: a launch flag, a parameter or command id (``lag.depth``,
``mode.lag``), a mode request or cue, a recipe, state.json's last mode, and
the looks saved under it in presets.json. Each of those reads its name
through here, so the table below is the one place a rename is written.

No imports from the rest of the package: the preset store and the mode
registry both read this module.
"""
from __future__ import annotations

# old mode id -> the id it has now
MODES = {"lag": "afterself"}


def mode_id(name):
    """`name` with an old mode id swapped for the new one; any other value
    comes back as it is."""
    if isinstance(name, str):
        return MODES.get(name, name)
    return name


def scoped(name):
    """A parameter or command id with an old mode id in it swapped for the
    new one: ``lag.depth`` -> ``afterself.depth``, and the shell's mode
    switch ``mode.lag`` -> ``mode.afterself``. A bare mode id is swapped
    too; any other value comes back as it is."""
    if not isinstance(name, str):
        return name
    if "." not in name:
        return mode_id(name)
    scope, rest = name.split(".", 1)
    if scope in MODES:
        return MODES[scope] + "." + rest
    if scope == "mode" and rest in MODES:
        return "mode." + MODES[rest]
    return name
