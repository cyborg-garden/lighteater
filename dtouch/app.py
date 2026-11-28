"""The installed app's front door.

`LightEater` (the app a person double-clicks) starts here; `lighteater-cli`
beside it is the plain command (`dtouch.cli`). They are the same program
and differ in what a launch with no words means:

- Opened with a double click there is no terminal. Output goes to a log
  file in the user data folder, the window is sized to fit the screen, the
  camera starts off until a person asks for it in the window
  (`dtouch.consent`), and anything that stops the launch is said in a
  window in plain words (`dtouch.firstrun`), never as a traceback. The
  control page (the Stage skin unless another is chosen) opens in the
  browser once the instrument answers, so the window can stay a clean
  picture.
- Given words (``LightEater --smoke``, ``LightEater run --headless ...``,
  ``LightEater status``) it runs the same command as `lighteater`. On
  macOS and Linux its output reaches the terminal it was started from.
  On Windows it is a windowed program with no console, so the output goes
  to the log; `lighteater-cli` (or the `bin\\lighteater.cmd` the
  installer puts on the PATH) is the command to type there.

Nothing here opens a camera or a microphone.
"""
from __future__ import annotations

import os
import sys
import time
import traceback

from . import oscompat

LOG_NAME = "lighteater.log"
LOG_MAX_BYTES = 1000000            # past this the log starts again
EXIT_NO_GRAPHICS = 3


def version():
    """The app's version: the file the build puts beside the package, else
    the installed package's, else the checkout's pyproject.toml."""
    try:
        with open(oscompat.bundled("VERSION"), encoding="utf-8") as f:
            text = f.read().strip()
        if text:
            return text
    except OSError:
        pass
    try:
        from importlib import metadata
        return metadata.version("lighteater")
    except Exception:                                 # noqa: BLE001
        pass
    try:
        import re
        toml = os.path.join(os.path.dirname(oscompat.package_dir()),
                            "pyproject.toml")
        with open(toml, encoding="utf-8") as f:
            m = re.search(r'(?m)^version\s*=\s*"([^"]+)"', f.read())
        if m:
            return m.group(1)
    except OSError:
        pass
    return "0+unknown"


def launch_args(argv):
    """The words a launch was given, without what the system adds to a
    double click (old macOS passes a ``-psn_`` process number)."""
    return [a for a in argv if not a.startswith("-psn_")]


def log_file_path():
    """Where the log goes: the user data folder, or None when there is
    none to be had."""
    from . import paths
    try:
        return os.path.join(paths.ensure_dir(paths.data_dir()), LOG_NAME)
    except (OSError, RuntimeError):
        return None


def start_log(path=None, max_bytes=LOG_MAX_BYTES, now=None):
    """Send stdout and stderr to the log file and return its path, or None
    when no log could be opened (output is then dropped, as it would have
    been with no terminal).

    The log is appended to across launches and starts again once it has
    grown past `max_bytes`; the one before is kept as ``.1``."""
    path = log_file_path() if path is None else path
    if path is None:
        return None
    try:
        if os.path.exists(path) and os.path.getsize(path) > max_bytes:
            os.replace(path, path + ".1")
        f = open(path, "a", buffering=1, encoding="utf-8", errors="replace")
    except OSError:
        return None
    sys.stdout = sys.stderr = f
    stamp = time.strftime("%Y-%m-%d %H:%M:%S",
                          time.localtime(time.time() if now is None else now))
    print("---- LightEater %s, %s, %s ----"
          % (version(), stamp, sys.platform))
    return path


def needs_log():
    """True when this launch has nowhere to print (a windowed app on
    Windows has no stdout at all)."""
    return sys.stdout is None or sys.stderr is None


def pick_res(screen):
    """The launch resolution for a screen of ``(width, height)``, as the
    ``WxH`` the launcher takes. The window is fixed at the output size, so
    it has to fit: 1080p only where it does with room for the title bar,
    otherwise 720p, and 960x540 on a screen smaller than that."""
    if not screen:
        return "1280x720"
    w, h = screen
    if w >= 1920 and h >= 1080 + 60:
        return "1920x1080"
    if w >= 1280 and h >= 720 + 60:
        return "1280x720"
    return "960x540"


def desktop_launch(log=None, show_notice=None, run=None, probe=None,
                   screen=None):
    """The double click: check for a graphics context, then open the
    instrument's window. Returns an exit status. The arguments stand in
    for the window, the launcher, the probe and the screen in tests."""
    from . import firstrun
    show_notice = firstrun.show_notice if show_notice is None else show_notice
    probe = oscompat.gl_probe if probe is None else probe
    try:
        ok, detail = probe()
        if not ok:
            print("no graphics context: %s" % detail)
            show_notice(*firstrun.gl_notice(detail, log_path=log))
            return EXIT_NO_GRAPHICS
        print("graphics: %s" % detail)
        if run is None:
            from .cli import run_instrument
            run = run_instrument
        size = oscompat.screen_size() if screen is None else screen
        return run(["--res", pick_res(size), "--gui"], desktop=True)
    except KeyboardInterrupt:
        return 130
    except Exception:                                 # noqa: BLE001
        # the one place a traceback goes: the log, for whoever is asked to
        # look. The person sees a sentence.
        traceback.print_exc()
        try:
            show_notice(*firstrun.problem_notice(log))
        except Exception:                             # noqa: BLE001
            traceback.print_exc()
        return 1


def main(argv=None):
    """The app's entry. Returns an exit status."""
    argv = launch_args(sys.argv[1:] if argv is None else argv)
    if argv:
        if needs_log():
            start_log()
        from .cli import main as cli_main
        return cli_main(argv)
    return desktop_launch(log=start_log())


def entry():
    """What the packaged `LightEater` runs. `multiprocessing.freeze_support`
    has already been called by the launcher script (packaging/
    lighteater_app.py): Circuit Bender's worker is this same program
    started again, and must not open a second window."""
    code = main()
    try:
        sys.stdout.flush()
    except Exception:                                 # noqa: BLE001
        pass
    sys.exit(code)
