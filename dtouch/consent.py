"""Consent for the two things that reach into the room: camera and mic.

An agent can start this program, and a program that opens a camera when
nobody asked is a real-world side effect. So opening the camera takes one of
two things:

- a terminal: the launch has an interactive TTY, meaning a person typed it
  or double-clicked a launcher that opens one; or
- ``LIGHTEATER_ALLOW_CAMERA=1``, set by whoever the owner told yes.

``LIGHTEATER_ALLOW_CAMERA=0`` is a hard no that nothing overrides. Under
pytest only the explicit ``=1`` counts, so a test run in a terminal cannot
open one by accident.

The microphone follows the same rule with ``LIGHTEATER_ALLOW_MIC``. A person
pressing A in the window is their own consent and is not asked twice; the
rule covers a launch flag and anything an agent asks for.

The check lives where the device is opened (`dtouch.camera.open_camera`), so
it holds for every caller, not only the launcher.
"""
from __future__ import annotations

import os
import sys

CAMERA_ENV = "LIGHTEATER_ALLOW_CAMERA"
MIC_ENV = "LIGHTEATER_ALLOW_MIC"


class NotAllowed(RuntimeError):
    """The device may not be opened here; the message says why and how."""


def _allowed(env_name, thing, environ=None, stdin=None):
    environ = os.environ if environ is None else environ
    flag = str(environ.get(env_name, "")).strip()
    if flag == "0":
        return False, "%s=0: the %s is switched off here" % (env_name, thing)
    if flag == "1":
        return True, "%s=1" % env_name
    if "PYTEST_CURRENT_TEST" in environ:
        return False, "tests never open the %s" % thing
    stdin = sys.stdin if stdin is None else stdin
    try:
        tty = bool(stdin is not None and stdin.isatty())
    except (AttributeError, ValueError):
        tty = False
    if tty:
        return True, "launched from a terminal"
    return False, ("this launch has no terminal, so nobody at a keyboard "
                   "asked for the %s. A person can launch it from a terminal, "
                   "or set %s=1 once the owner has said yes"
                   % (thing, env_name))


def camera_allowed(environ=None, stdin=None):
    """(allowed, why) for opening the camera."""
    return _allowed(CAMERA_ENV, "camera", environ, stdin)


def mic_allowed(environ=None, stdin=None):
    """(allowed, why) for opening the microphone."""
    return _allowed(MIC_ENV, "microphone", environ, stdin)


def require_camera(environ=None, stdin=None):
    ok, why = camera_allowed(environ, stdin)
    if not ok:
        raise NotAllowed(
            "LightEater will not open the camera unasked: %s. To run with no "
            "camera use --source FILE or --source synthetic." % why)
