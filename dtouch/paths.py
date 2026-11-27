"""Where LightEater keeps a person's files.

Looks (`presets.json`), the autosaved state (`state.json`) and recordings
live in one per-user data folder, wherever the app is launched from:

- macOS    ``~/Library/Application Support/LightEater``
- Windows  ``%APPDATA%\\LightEater``
- Linux    ``$XDG_DATA_HOME/lighteater`` (``~/.local/share/lighteater``)

``LIGHTEATER_HOME`` replaces the folder outright. ``LIGHTEATER_RECORDINGS``
moves only the recordings. The launcher's ``--presets``, ``--state`` and
``--rec-dir`` flags name a file or folder directly and win over both.

A `presets.json` or `state.json` found in the launch folder is copied in the
first time the data folder has none (`adopt_launch_dir_files`), so looks
saved beside a checkout are still there after the move. The originals are
left where they are.

Session files for the control server (a port and a token per running
instance) live in a separate per-user runtime folder (`runtime_dir`).

The `Host` itself takes plain paths and resolves nothing: this module is for
the entry point. Under pytest the real folders are refused unless a test
points `LIGHTEATER_HOME` somewhere, so a test can never write a person's
looks.
"""
from __future__ import annotations

import os
import shutil
import sys
import tempfile

APP_DIR = "LightEater"
ENV_HOME = "LIGHTEATER_HOME"
ENV_RECORDINGS = "LIGHTEATER_RECORDINGS"
ENV_RUNTIME = "LIGHTEATER_RUNTIME"
USER_FILES = ("presets.json", "state.json")


def _guard(environ, name):
    if "PYTEST_CURRENT_TEST" in environ and name not in environ:
        raise RuntimeError(
            "refusing the real user folders under pytest: set %s to a "
            "temporary folder" % name)


def data_dir(environ=None, platform=None, home=None):
    """The per-user data folder (not created here)."""
    environ = os.environ if environ is None else environ
    platform = sys.platform if platform is None else platform
    if environ.get(ENV_HOME):
        return os.path.abspath(os.path.expanduser(environ[ENV_HOME]))
    _guard(environ, ENV_HOME)
    home = os.path.expanduser("~") if home is None else home
    if platform == "darwin":
        return os.path.join(home, "Library", "Application Support", APP_DIR)
    if platform.startswith("win"):
        base = environ.get("APPDATA") or os.path.join(home, "AppData", "Roaming")
        return os.path.join(base, APP_DIR)
    base = environ.get("XDG_DATA_HOME") or os.path.join(home, ".local", "share")
    return os.path.join(base, APP_DIR.lower())


def presets_file(environ=None, platform=None, home=None):
    return os.path.join(data_dir(environ, platform, home), "presets.json")


def state_file(environ=None, platform=None, home=None):
    return os.path.join(data_dir(environ, platform, home), "state.json")


def recordings_dir(environ=None, platform=None, home=None):
    environ = os.environ if environ is None else environ
    if environ.get(ENV_RECORDINGS):
        return os.path.abspath(os.path.expanduser(environ[ENV_RECORDINGS]))
    return os.path.join(data_dir(environ, platform, home), "recordings")


def runtime_dir(environ=None, platform=None):
    """The per-user folder for session files (not created here)."""
    environ = os.environ if environ is None else environ
    platform = sys.platform if platform is None else platform
    if environ.get(ENV_RUNTIME):
        return os.path.abspath(os.path.expanduser(environ[ENV_RUNTIME]))
    _guard(environ, ENV_RUNTIME)
    if not platform.startswith("win") and platform != "darwin" \
            and environ.get("XDG_RUNTIME_DIR"):
        return os.path.join(environ["XDG_RUNTIME_DIR"], APP_DIR.lower())
    # macOS and Windows hand each user a private temp folder; elsewhere the
    # folder is named for the user and made private when it is created
    uid = getattr(os, "getuid", lambda: None)()
    name = "lighteater" if uid is None else "lighteater-%d" % uid
    return os.path.join(tempfile.gettempdir(), name)


def ensure_dir(path, private=False):
    """Create `path` (and parents). `private` keeps it to this user."""
    os.makedirs(path, exist_ok=True)
    if private and os.name == "posix":
        try:
            os.chmod(path, 0o700)
        except OSError:
            pass
    return path


def adopt_launch_dir_files(dest=None, launch_dir=None):
    """Copy a launch-folder `presets.json` / `state.json` into the data
    folder when the data folder has none. Returns the names copied.

    A copy, never a move, and never over a file that is already there: the
    data folder's own copy is the one in use from the first launch on."""
    dest = data_dir() if dest is None else dest
    launch_dir = os.getcwd() if launch_dir is None else launch_dir
    copied = []
    try:
        if os.path.realpath(dest) == os.path.realpath(launch_dir):
            return copied
        for name in USER_FILES:
            src, dst = os.path.join(launch_dir, name), os.path.join(dest, name)
            if os.path.isfile(src) and not os.path.exists(dst):
                ensure_dir(dest)
                shutil.copy2(src, dst)
                copied.append(name)
    except OSError:
        pass                      # an unreadable launch folder costs nothing
    return copied


def user_files(presets=None, state=None, rec_dir=None, adopt=True):
    """The three paths a launch uses: explicit ones win, the rest resolve to
    the data folder (created, with launch-folder files adopted)."""
    if presets is None or state is None:
        base = ensure_dir(data_dir())
        if adopt:
            adopt_launch_dir_files(base)
    return {
        "presets_path": presets if presets is not None else presets_file(),
        "state_path": state if state is not None else state_file(),
        "rec_dir": rec_dir if rec_dir is not None else recordings_dir(),
    }
