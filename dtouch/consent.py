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

The installed app is opened from the Finder, the Start menu or a launcher,
where there is no terminal. It opens its window with the camera off and a
card that says so, and a person pressing C in that window is their own
consent, the same way the A key is for the microphone. It holds for that
run and is asked again the next time the app is opened: nothing saved to
disk switches a camera on.

The microphone follows the same rule with ``LIGHTEATER_ALLOW_MIC``. A person
pressing A in the window (or clicking the Sound react row) is their own
consent and is not asked twice. Nothing else is: not a launch flag, not a
saved look, not a request over the control surface, whoever it says it is
from. ``LIGHTEATER_ALLOW_MIC=0`` is a no for the A key as well.

Each check lives where the device is opened (`dtouch.camera.open_camera`,
`dtouch.shell.Host._open_mic`), so it holds for every caller, not only the
launcher.

Acting as the person
--------------------
The control surface tells a person from an agent by credential
(`dtouch.server`). The `lighteater` command uses the person's credential
only for `handback` and ``--as human``, and only from a terminal or with
``LIGHTEATER_AS_PERSON=1``, by the same rule as the camera: a keyboard is a
person, and a shell with no terminal has to say so on purpose.
"""
from __future__ import annotations

import os
import sys

CAMERA_ENV = "LIGHTEATER_ALLOW_CAMERA"
MIC_ENV = "LIGHTEATER_ALLOW_MIC"
PERSON_ENV = "LIGHTEATER_AS_PERSON"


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


def mic_forbidden(environ=None):
    """The reason the microphone is switched off outright (``=0``), or None.
    This is the one no that a person's own key press does not lift."""
    environ = os.environ if environ is None else environ
    if str(environ.get(MIC_ENV, "")).strip() == "0":
        return "%s=0: the microphone is switched off here" % MIC_ENV
    return None


def person_allowed(environ=None, stdin=None):
    """(allowed, why) for a command to act as the person at the controls:
    a terminal, or ``LIGHTEATER_AS_PERSON=1``; ``=0`` is a no."""
    environ = os.environ if environ is None else environ
    flag = str(environ.get(PERSON_ENV, "")).strip()
    if flag == "0":
        return False, "%s=0: acting as the person is switched off here" % PERSON_ENV
    if flag == "1":
        return True, "%s=1" % PERSON_ENV
    if "PYTEST_CURRENT_TEST" in environ:
        return False, "tests act as the person only with %s=1" % PERSON_ENV
    stdin = sys.stdin if stdin is None else stdin
    try:
        tty = bool(stdin is not None and stdin.isatty())
    except (AttributeError, ValueError):
        tty = False
    if tty:
        return True, "run from a terminal"
    return False, ("this shell has no terminal, so nobody at a keyboard is "
                   "asking. A person runs it from a terminal. An agent "
                   "rehearsing on a session it started itself sets %s=1"
                   % PERSON_ENV)


def camera_forbidden(environ=None):
    """The reason the camera is switched off outright (``=0``), or None.
    This is the one no that a person's own key press does not lift."""
    environ = os.environ if environ is None else environ
    if str(environ.get(CAMERA_ENV, "")).strip() == "0":
        return "%s=0: the camera is switched off here" % CAMERA_ENV
    return None


def require_camera(environ=None, stdin=None, person=False):
    """Raise `NotAllowed` unless the camera may be opened. `person` says a
    person asked for it in the window (their own consent); only
    ``LIGHTEATER_ALLOW_CAMERA=0`` refuses that."""
    if person:
        no = camera_forbidden(environ)
        if no is None:
            return
        ok, why = False, no
    else:
        ok, why = camera_allowed(environ, stdin)
    if not ok:
        raise NotAllowed(
            "LightEater will not open the camera unasked: %s. To run with no "
            "camera use --source FILE or --source synthetic." % why)
