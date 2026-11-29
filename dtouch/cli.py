"""`lighteater`: start the instrument, and drive a running one.

    lighteater                        start the instrument (same as `run`)
    lighteater run [flags]            start it; `run --help` lists the flags
    lighteater sessions               the instruments running now
    lighteater describe               every mode, parameter, command and look
    lighteater status                 mode, look, fps, who is flying
    lighteater get [ID]               one value, or all of the active mode's
    lighteater set ID VALUE [--glide S]
    lighteater do COMMAND
    lighteater mode NAME
    lighteater look NAME
    lighteater snap [PATH]            save the clean output frame, print its path
    lighteater watch                  NDJSON: status and events as they happen
    lighteater cue FILE|-             play a cue list (docs/AGENT.md)
    lighteater recipes                the named, tested cue lists that ship
    lighteater recipe NAME [--over S] play one, stretched to S seconds
    lighteater mcp                    serve the instrument as MCP tools (stdio)
    lighteater guide                  print the agent guide (docs/AGENT.md)
    lighteater handback               the person hands the controls to the agent
    lighteater gui [--skin NAME]      open the control page in the browser
    lighteater hands-model [--check]  fetch the hand model Hands needs (once)
    lighteater stop                   end a running instrument
    lighteater doctor                 check this install

Every verb takes ``--json``. Without it a reply is one plain sentence that
says whether the change was applied, is gliding, was deferred, or was
refused and why. Exit status: 0 done, 1 refused, 2 could not ask.

`lighteater run` starts the control server by default (loopback only, with
a token in a session file only this user can read); ``--no-control`` leaves
it off. The legacy launcher (experiments/05-live-webcam/run.py) is a shim
over `run_instrument` with control off unless ``--control`` is given.

Every verb asks as the agent, with the session token. Three things ask as
the person, with the person's credential: `handback`, ``--as human`` on a
write, and `gui` (the control page acts as the person at the desk). They
need a terminal or ``LIGHTEATER_AS_PERSON=1``
(`dtouch.consent.person_allowed`).

The client verbs talk to the server with the standard library only.
"""
from __future__ import annotations

import argparse
import json
import multiprocessing
import os
import sys
import time

from . import gui as _gui
from . import presets as _presets
from . import renames
from . import session as _session
from .camera import list_cameras
from .live import live
from .modes import REGISTRY, mode_by_id
from .modes.bender import BenderMode
from .modes.chrome import ChromeMode
from .modes.dithergirl import DitherGirlMode
from .modes.lag import LagMode
from .modes.particles import ParticlesMode
from .modes.physarum import PhysarumMode
from .modes.sand import SandMode
from .shell import Host

VERBS = ("run", "sessions", "describe", "status", "get", "set", "do", "mode",
         "look", "snap", "watch", "cue", "recipes", "recipe", "mcp", "guide",
         "handback", "gui", "hands-model", "stop", "doctor")
HEADLESS_FPS = 30.0


# ----------------------------------------------------------------------
# the launcher (experiments/05-live-webcam/run.py is a shim over this)
# ----------------------------------------------------------------------

def parse_wh(s):
    a, b = s.lower().split("x")
    return int(a), int(b)


# Engine flags that only Particles/flow can honour. A value different from the
# default is an explicit request, so it means "boot into flow" (DESIGN.md §3:
# CLI flags mean "boot into") — otherwise the flag would be silently dropped by
# the state.json resume path, which constructs the mode with DEFAULT args.
ENGINE_DEFAULTS = dict(matte="auto", grid="416x234", particles=200000,
                       flock=False, glitch=False)


def engine_flags_given(args):
    """The particles-implying flags the user actually set, as CLI spellings."""
    return ["--" + name for name, default in ENGINE_DEFAULTS.items()
            if getattr(args, name) != default]


def boot_mode_name(mode_arg, still_arg, particles_flags=False):
    """Boot precedence: --mode > --still > engine flags > state.json.

    --still PATH implies dithergirl unless --mode is given (DESIGN.md §3: CLI
    flags mean 'boot into'). Any particles-implying engine flag set to a
    non-default value (--matte/--grid/--particles/--flock/--glitch) boots flow
    WITH those args. With no mode-implying flag at all, returns None — the
    shell opens the HOME MENU with the last-used mode from state.json running
    behind it and selected (§3, amended: launch opens on the menu; first run:
    Particles is the selection)."""
    if mode_arg:
        return mode_arg
    if still_arg:
        return "dithergirl"
    return "flow" if particles_flags else None


# The --mode spellings vs Mode.id — the launcher predates the registry, so
# 'flow' is the CLI name for the particles mode ('grid' is the legacy
# non-shell path and owns no looks).
MODE_ARG = {"particles": "flow", "dithergirl": "dithergirl", "physarum": "physarum",
            "bender": "bender", "chrome": "chrome", "afterself": "afterself",
            "sand": "sand"}
MODE_ID = {v: k for k, v in MODE_ARG.items()}


def preset_owners(name, path="presets.json"):
    """Mode ids whose look set contains `name`, in REGISTRY order — built-ins
    plus that mode's saved looks, exactly what the shell would resolve."""
    return [cls.id for cls in REGISTRY
            if name in _presets.load(path, mode=cls.id,
                                     builtin=getattr(cls, "BUILTIN", {}))]


def resolve_preset(name, boot, path="presets.json"):
    """Resolve `--preset NAME` against a real mode's looks. Returns
    (boot_mode_arg, preset) and prints the note when it had to choose.

    `--preset` is NOT an entry in ENGINE_DEFAULTS on purpose. That rule is
    "any non-default value boots flow", and a preset name can legitimately
    belong to either mode — it would send every Dither look to Particles.
    The name is resolved against the modes' actual look sets instead:

    - No higher-precedence mode flag: the mode that OWNS the look boots. The
      name IS the request.
    - One already chosen (--mode / --still / an engine flag): that wins, per
      the documented precedence. A look it does not own is called out and we
      land on that mode's safe_look, rather than silently starting on
      whatever index 0 happens to be.
    - A name no mode owns is called out, and the normal resume happens.
    """
    if not name:
        return boot, name
    owners = preset_owners(name, path)
    if boot is None:
        if not owners:
            print('note: no preset named "%s" - booting the last-used look'
                  % name)
            return None, None
        if len(owners) > 1:
            print('note: "%s" is a look in %s - booting %s'
                  % (name, " and ".join(mode_by_id(m).title for m in owners),
                     mode_by_id(owners[0]).title))
        return MODE_ARG[owners[0]], name
    cls = mode_by_id(MODE_ID.get(boot))
    if cls is None:                       # 'grid': the legacy path has no looks
        print('note: --preset %s ignored - %s has no looks' % (name, boot))
        return boot, None
    if cls.id in owners:
        return boot, name
    safe = cls().safe_look()
    print('note: preset "%s" is not a %s look - booting %s'
          % (name, cls.title, safe))
    return boot, safe


def build_run_parser(prog="lighteater run", control_default=True):
    ap = argparse.ArgumentParser(
        prog=prog,
        description="Start the instrument. With no mode flag it opens on the "
                    "home menu with the last-used mode behind it.",
        epilog="The control server is %s by default here: it listens on "
               "127.0.0.1 only, on a random port, and needs the token in "
               "this user's session file (`lighteater sessions`). %s"
               % ("ON" if control_default else "OFF",
                  "--no-control leaves it off." if control_default
                  else "--control turns it on."))
    ap.add_argument("--mode", default=None,
                    choices=["particles", "dithergirl", "physarum", "bender",
                             "chrome", "afterself", "sand", "flow", "grid",
                             "lag"],
                    help="boot into this mode. particles is the id every "
                         "other verb uses; flow is its older name here, lag "
                         "is Afterself's older name and grid is the legacy "
                         "non-shell path")
    ap.add_argument("--still", default=None, metavar="PATH",
                    help="load a still image (implies --mode dithergirl)")
    ap.add_argument("--ui", default="panel", choices=["panel", "keys"],
                    help="panel = render + slider window (default); keys = render only")
    ap.add_argument("--audio", action="store_true", help="start with mic reactivity on")
    ap.add_argument("--device", default="builtin",
                    help="'builtin' (laptop cam), an index, or a name substring")
    ap.add_argument("--matte", default="auto",
                    choices=["auto", "motion", "saliency", "person", "edges", "luma"])
    ap.add_argument("--preset", default=None,
                    help="named look: abstract | portrait | textured | embers | aurora | <your saved>")
    ap.add_argument("--res", default="1920x1080")
    ap.add_argument("--grid", default="416x234")
    ap.add_argument("--particles", type=int, default=200000,
                    help="max particles allocated; the Count slider scales how many render")
    ap.add_argument("--list-cameras", action="store_true")
    ap.add_argument("--flock", action="store_true",
                    help="start with boids steering on the particle cloud (MOTION panel)")
    ap.add_argument("--glitch", action="store_true",
                    help="start with the circuit-bent post-FX chain on (SIGNAL panel)")
    ap.add_argument("--no-mirror", action="store_true")
    # ----- control, sources and files -----
    grp = ap.add_mutually_exclusive_group()
    grp.add_argument("--control", dest="control", action="store_true",
                     default=control_default,
                     help="start the loopback control server%s"
                          % (" (the default)" if control_default else ""))
    grp.add_argument("--no-control", dest="control", action="store_false",
                     help="do not start the control server%s"
                          % ("" if control_default else " (the default)"))
    ap.add_argument("--source", default="camera", metavar="FILE|synthetic|camera",
                    help="where frames come from: the camera (default), a "
                         "video or image file, or a built-in synthetic "
                         "picture. A file or synthetic opens no device.")
    ap.add_argument("--headless", action="store_true",
                    help="no window. Needs --source FILE or --source "
                         "synthetic: a headless run never opens the camera")
    ap.add_argument("--frames", type=int, default=None, metavar="N",
                    help="stop after N frames (for scripts and CI)")
    ap.add_argument("--smoke", action="store_true",
                    help="run a few frames of every mode with no window and "
                         "no camera, then exit 0 if all of them drew")
    ap.add_argument("--presets", default=None, metavar="PATH",
                    help="looks file (default: presets.json in the user data folder)")
    ap.add_argument("--state", default=None, metavar="PATH",
                    help="autosave file (default: state.json in the user data folder)")
    ap.add_argument("--rec-dir", default=None, metavar="DIR",
                    help="where recordings go (default: recordings/ in the "
                         "user data folder)")
    ap.add_argument("--gui", action="store_true",
                    help="open the control page in the browser once the "
                         "instrument is running (the page acts as the "
                         "person, so this needs a terminal or "
                         "LIGHTEATER_AS_PERSON=1)")
    ap.add_argument("--skin", default=None, metavar="NAME",
                    help="with --gui: the skin to open, remembered for next "
                         "time (`lighteater gui --list` names them)")
    ap.add_argument("--json", action="store_true",
                    help="print the session (pid, port) as one JSON line at start")
    return ap


def run_instrument(argv=None, deps=None, control_default=True,
                   prog="lighteater run", desktop=False):
    """Parse launch flags and run the instrument. Returns an exit status.

    `deps` is where the heavy names are looked up (Host, the mode classes,
    `live`, `resolve_preset`): this module by default, the legacy launcher
    module when it calls in, so its tests can stand fakes in.

    `desktop` is the installed app opened with a double click
    (`dtouch.app`): there is no terminal to give consent from, so the
    window opens with the camera off and asks for it there. The double
    click is the person's own launch, so ``--gui`` opens the control page
    without a terminal.
    """
    from . import oscompat, paths
    from .consent import NotAllowed, mic_allowed
    deps = deps if deps is not None else sys.modules[__name__]
    ap = build_run_parser(prog, control_default)
    args = ap.parse_args(argv)
    # one id everywhere: `particles` is the mode's id; the launcher's own
    # name for it is `flow`. A renamed mode's old id (lag) is its new one.
    args.mode = MODE_ARG.get(renames.mode_id(args.mode), args.mode)

    if args.list_cameras:
        cams = deps.list_cameras()
        if not cams:
            print("  (no camera found, or cameras cannot be listed here; "
                  "--device 0 is the first one)")
        for i, name, dtype in cams:
            tag = dtype.replace("AVCaptureDeviceType", "")
            print(f"  [{i}] {name}  ({tag})")
        if any(dtype == "windows" for _i, _n, dtype in cams) and len(cams) > 1:
            print("  (Windows lists names in its own order; if a name opens "
                  "the wrong camera, use --device with a number)")
        return 0
    if args.smoke:
        return smoke(as_json=args.json)

    device = int(args.device) if args.device.isdigit() else args.device
    given = engine_flags_given(args)
    boot = boot_mode_name(args.mode, args.still, particles_flags=bool(given))
    if given and boot != "flow":
        # a higher-precedence flag won; say so instead of dropping the flag —
        # but only for flags the boot mode really drops (physarum, chrome
        # and sand eat --matte)
        used = {"physarum": {"--matte"}, "chrome": {"--matte"},
                "sand": {"--matte"}}.get(boot, set())
        ignored = [f for f in given if f not in used]
        if ignored:
            print("note: %s ignored - booting %s" % (", ".join(ignored), boot))
    try:
        files = paths.user_files(args.presets, args.state, args.rec_dir)
    except OSError as e:
        # a data folder that cannot be made costs the saved looks, not the
        # show (DESIGN.md §6.4): fall back to the launch folder, or to a
        # temporary one where there is none to write (paths.fallback_dir)
        base = paths.fallback_dir()
        try:
            os.makedirs(base, exist_ok=True)
        except OSError:
            pass                  # nowhere to save: the show still starts
        print("note: user data folder unavailable (%s) - using %s"
              % (e, base))
        files = {"presets_path": args.presets or os.path.join(base, "presets.json"),
                 "state_path": args.state or os.path.join(base, "state.json"),
                 "rec_dir": args.rec_dir or os.path.join(base, "recordings")}
    # --preset resolves against a mode's real looks; with no mode-implying
    # flag, the mode that owns the named look is the one that boots
    boot, preset = deps.resolve_preset(args.preset, boot,
                                       files["presets_path"])
    res = parse_wh(args.res)

    source = None
    if args.source != "camera":
        from .framesource import make_source
        try:
            source = make_source(args.source, (min(res[0], 1280),
                                               min(res[1], 720)))
        except (OSError, ValueError) as e:
            print("lighteater: %s" % e, file=sys.stderr)
            return 2
    if args.headless and source is None:
        print("lighteater: --headless needs --source FILE or --source "
              "synthetic (a headless run never opens the camera)",
              file=sys.stderr)
        return 2
    audio = args.audio
    if audio:
        ok, why = mic_allowed()
        if not ok:
            print("note: --audio ignored - the microphone is not opened "
                  "unasked (%s)" % why)
            audio = False

    if boot == "grid":
        deps.live(device=device, res=res, mirror=not args.no_mirror)
        return 0
    # thin launcher: shell + mode (DESIGN.md §8 step 6)
    if boot is None:
        mode = None      # shell opens the home menu over the last-used mode (§3)
    elif boot == "dithergirl":
        mode = deps.DitherGirlMode(still=bool(args.still))
    elif boot == "physarum":
        mode = deps.PhysarumMode(matte=args.matte)
    elif boot == "bender":
        mode = deps.BenderMode()
    elif boot == "chrome":
        # left at auto, chrome picks the person matte when it is installed
        mode = deps.ChromeMode(matte=None if args.matte == "auto" else args.matte)
    elif boot == "afterself":
        mode = deps.LagMode()
    elif boot == "sand":
        # Sand finds the performer with the person matte unless --matte names one
        mode = deps.SandMode(matte=args.matte) if "--matte" in given else deps.SandMode()
    else:
        mode = deps.ParticlesMode(matte=args.matte, grid=parse_wh(args.grid),
                                  n=args.particles, flock=args.flock,
                                  glitch=args.glitch)
    kw = dict(device=device, res=res, preset=preset, audio=audio,
              still=args.still, panel=(args.ui == "panel"),
              mirror=not args.no_mirror, **files)
    if source is not None:
        kw["source"] = source
    if args.headless:
        kw["show"] = False
        kw["fps_cap"] = HEADLESS_FPS
    if args.frames is not None:
        kw["max_frames"] = args.frames
    if desktop and source is None and not args.headless:
        kw["camera_ask"] = True
    host = deps.Host(mode, **kw)

    server = None
    if args.control:
        from .control import ControlCore
        from .server import ControlServer
        core = ControlCore(host)
        info = {"mode": boot and MODE_ID.get(boot, boot),
                "window": not args.headless, "source": args.source}
        try:
            server = ControlServer(core, info=info).start()
        except OSError as e:
            print("note: control server not started (%s)" % e)
        else:
            if args.json:
                print(json.dumps({"pid": os.getpid(), "port": server.port,
                                  "address": server.address,
                                  "session_file": server.session_file}),
                      flush=True)
            else:
                print("control: 127.0.0.1:%d  (pid %d; `lighteater describe` "
                      "from another terminal)" % (server.port, os.getpid()),
                      flush=True)
    if args.gui:
        _open_gui_at_launch(server, core if server is not None else None,
                            args.skin, desktop=desktop)
    try:
        host.run()
    except NotAllowed as e:
        print("lighteater: %s" % e, file=sys.stderr)
        return 2
    except oscompat.GLUnavailable as e:
        # no mode can draw: one sentence, not a traceback
        print("lighteater: %s" % e, file=sys.stderr)
        return 3
    except KeyboardInterrupt:
        return 130
    finally:
        if server is not None:
            server.close()
    return 0


def _open_gui_at_launch(server, core, skin, desktop=False):
    """`run --gui`: open the control page once the loop is answering.

    The page acts as the person, so the launch has to be a person's: a
    terminal, LIGHTEATER_AS_PERSON=1, or the installed app opened with a
    double click (`desktop`). LIGHTEATER_AS_PERSON=0 is a no for all
    three. The link is made in this process and handed straight to the
    browser; it is never printed."""
    import threading
    from .consent import PERSON_ENV, person_allowed
    if server is None:
        print("note: --gui ignored - the control page needs the control "
              "server (drop --no-control)")
        return
    ok, why = person_allowed()
    if (not ok and desktop
            and str(os.environ.get(PERSON_ENV, "")).strip() != "0"):
        ok = True                       # the double click is the person's
    if not ok:
        print("note: --gui ignored - the control page acts as the person, "
              "and %s" % why)
        return
    if skin is not None:
        try:
            _gui.choose_skin(skin)
        except (ValueError, OSError) as e:
            print("note: --skin ignored - %s" % e)

    def open_when_ready():
        # the page's first request waits on the loop, so wait for the loop
        if not core.ready.wait(120) or core.closed.is_set():
            return
        if not _gui.open_browser(server.gui_url()):
            print("note: no browser was opened here; run `lighteater gui` "
                  "from a terminal", flush=True)

    threading.Thread(target=open_when_ready, name="lighteater-gui",
                     daemon=True).start()


def smoke(as_json=False, frames=5, size=(320, 180)):
    """A few frames of every mode with no window, no camera and none of the
    user's files, through the control core. 0 when every mode drew."""
    import tempfile
    from .control import ControlCore
    from .framesource import SyntheticSource
    rows, ok_all = [], True
    with tempfile.TemporaryDirectory(prefix="lighteater-smoke-") as tmp:
        for cls in REGISTRY:
            row = {"mode": cls.id, "ok": False}
            mode = None
            try:
                mode = cls()
                host = Host(mode, source=SyntheticSource(size), res=size,
                            show=False, preset=None, max_frames=frames,
                            presets_path=os.path.join(tmp, "presets.json"),
                            state_path=os.path.join(tmp, "state.json"),
                            rec_dir=os.path.join(tmp, "rec"))
                core = ControlCore(host)
                count, out = host.run()
                d = core.describe()
                drew = out is not None and tuple(out.shape[:2]) == (size[1],
                                                                   size[0])
                row.update(ok=bool(count == frames and drew
                                   and d["modes"][cls.id]["params"]),
                           frames=count,
                           params=len(d["modes"][cls.id]["params"]),
                           brightness=round(float(host.limiter.luminance), 4))
            except Exception as e:                   # noqa: BLE001
                row["error"] = "%s: %s" % (type(e).__name__, e)
            finally:
                if mode is not None:
                    try:
                        (getattr(mode, "really_stop", None) or mode.stop)()
                    except Exception:                # noqa: BLE001
                        pass
            ok_all = ok_all and row["ok"]
            rows.append(row)
    if as_json:
        print(json.dumps({"ok": ok_all, "modes": rows}))
    else:
        for r in rows:
            if r["ok"]:
                print("ok    %-11s %d frames, %d parameters, brightness %.3f"
                      % (r["mode"], r["frames"], r["params"], r["brightness"]))
            else:
                print("FAIL  %-11s %s" % (r["mode"], r.get("error", "did not draw")))
        print("smoke: %s" % ("all modes drew" if ok_all else "FAILED"))
    return 0 if ok_all else 1


# ----------------------------------------------------------------------
# the client: talk to a running instrument
# ----------------------------------------------------------------------

class ClientError(Exception):
    """Could not ask the instrument at all (exit status 2)."""


def _request(sess, method, path, body=None, timeout=10.0, raw=False,
             person=False):
    """One HTTP request to a session. Returns parsed JSON, or (bytes,
    headers) with `raw`. `person` sends the person's credential in place of
    the session token (see `_as_person`)."""
    import urllib.error
    import urllib.request
    url = "http://127.0.0.1:%d%s" % (int(sess["port"]), path)
    data = None if body is None else json.dumps(body).encode("utf-8")
    req = urllib.request.Request(url, data=data, method=method)
    req.add_header("Authorization", "Bearer %s"
                   % sess["person_token" if person else "token"])
    if data is not None:
        req.add_header("Content-Type", "application/json")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            payload, headers = r.read(), r.headers
    except urllib.error.HTTPError as e:
        payload, headers = e.read(), e.headers
    except (urllib.error.URLError, OSError) as e:
        raise ClientError("could not reach the instrument on port %s (%s)"
                          % (sess["port"], getattr(e, "reason", e)))
    if raw:
        return payload, headers
    try:
        return json.loads(payload.decode("utf-8"))
    except ValueError:
        raise ClientError("the instrument sent something that is not JSON")


def _session_for(args):
    pid = getattr(args, "session", None) or os.environ.get("LIGHTEATER_SESSION")
    sess, problem = _session.find(pid)
    if sess is None:
        raise ClientError(problem)
    return sess


def _as_person(sess):
    """Check that this command may ask as the person at the controls, and
    that the session has a credential for it. Raises ClientError with the
    reason otherwise.

    The server tells a person from an agent by credential. This is the one
    place the command reaches for the person's, and it does so only from a
    terminal or with LIGHTEATER_AS_PERSON=1: a shell with no terminal has
    to say on purpose that it stands in for the person."""
    from .consent import person_allowed
    ok, why = person_allowed()
    if not ok:
        raise ClientError("not asking as the person: %s" % why)
    if not sess.get("person_token"):
        raise ClientError("this session has no credential for the person; "
                          "use the T key in its window")
    return sess


def _finish(reply, args, text=None):
    """Print a reply and turn it into an exit status. A refusal that comes
    with a `hint` (what to do about it) prints the hint after the sentence."""
    if getattr(args, "json", False):
        print(json.dumps(reply, indent=None))
    else:
        if text is None:
            text = reply.get("message") or json.dumps(reply)
            if not reply.get("ok") and reply.get("hint"):
                text = "%s. %s" % (text, reply["hint"])
        print(text)
    return 0 if reply.get("ok") else 1


def _value(text):
    """A CLI value as JSON when it is JSON (1.8, true, "x"), else as text."""
    try:
        return json.loads(text)
    except ValueError:
        return text


def cmd_sessions(args):
    problem = _session.folder_problem()
    if problem is not None:
        raise ClientError(problem)
    live = _session.list_sessions()
    rows = []
    for s in live:
        row = {"pid": s["pid"], "port": s["port"],
               "uptime_s": round(max(time.time() - s.get("started", 0), 0)),
               "window": s.get("window"), "source": s.get("source"),
               "stop": "lighteater stop --session %s" % s["pid"]}
        try:
            st = _request(s, "GET", "/status", timeout=3.0)
            row.update(mode=st.get("mode"), look=st.get("look"),
                       pilot=st.get("pilot"), fps=st.get("fps"))
        except ClientError as e:
            row["unreachable"] = str(e)
        rows.append(row)
    if args.json:
        print(json.dumps({"ok": True, "sessions": rows}))
        return 0
    if not rows:
        print("no instrument is running. Start one: lighteater run "
              "(--headless --source synthetic for no window, no camera)")
        return 0
    for r in rows:
        if "unreachable" in r:
            print("pid %-7s port %-6s not answering (%s)"
                  % (r["pid"], r["port"], r["unreachable"]))
        else:
            print("pid %-7s port %-6s %s / %s, %s flying, %s fps, up %ds%s"
                  % (r["pid"], r["port"], r["mode"], r["look"], r["pilot"],
                     r["fps"], r["uptime_s"],
                     "" if r.get("window") else ", no window"))
    return 0


def _describe_text(d, mode=None):
    lines = []
    act = d.get("active") or {}
    lines.append("lighteater: %s" % (
        "running %s / %s, %s flying" % (act.get("mode"), act.get("look"),
                                        (d.get("pilot") or {}).get("pilot"))
        if d.get("running") else "not running (static description)"))

    def rows(params):
        for pid, p in params.items():
            if p["type"] == "slider":
                rng = "%s..%s" % (_g(p["min"]), _g(p["max"]))
            elif p["type"] == "cycle":
                rng = "|".join(str(o) for o in p["options"])
            elif p["type"] == "toggle":
                rng = "on|off"
            elif p.get("min") is not None and p.get("max") is not None:
                rng = "%s..%s" % (_g(p["min"]), _g(p["max"]))
            else:
                rng = "number"
            now = "" if "value" not in p else "  = %s" % _g(p["value"])
            flags = "".join([" [agent-only]" if p.get("agent_only") else "",
                             " [locked]" if p.get("locked") else "",
                             " [idle now]" if p.get("visible") is False else ""])
            lines.append("  %-26s %-7s %s%s%s" % (pid, p["type"], rng, now, flags))
            lines.append("      %s" % p["tip"])
    for mid, m in d["modes"].items():
        if mode and mid != mode:
            continue
        lines.append("")
        lines.append("%s (%s)%s: %s" % (m["title"], mid,
                                        " ACTIVE" if m["active"] else "",
                                        m["about"]))
        lines.append("  looks: %s" % ", ".join(l["name"] for l in m["looks"]))
        rows(m["params"])
        for name, c in m["commands"].items():
            lines.append("  do %-23s %s%s" % (name, c["help"], "" if c.get(
                "agent", True) else "  [not for agents]"))
    lines.append("")
    lines.append("shared (every mode):")
    rows(d["shared"]["params"])
    for name, c in d["shared"]["commands"].items():
        lines.append("  do %-23s %s%s" % (name, c["help"], "" if c.get(
            "agent", True) else "  [not for agents]"))
    lim = d["limits"]
    lines.append("")
    lines.append("limits: at most %d flashes a second on the output (cannot "
                 "be turned off); one full-frame change per half second; a "
                 "slider takes %g s to cross its range."
                 % (lim["flash_limiter"]["max_flashes_per_s"],
                    lim["slider_full_range_s"]))
    lines.append("pilot: %s" % d["pilot"]["rule"])
    lines.append("tags: [agent-only] has no row on the panel, it is set by "
                 "id only; [locked] can be read and is a person's to "
                 "change; [idle now] is accepted and does nothing until the "
                 "control it waits on is on; [not for agents] is a command "
                 "only a person runs.")
    return "\n".join(lines)


def _g(v):
    if isinstance(v, bool):
        return "on" if v else "off"
    if isinstance(v, float):
        return "%g" % v
    return str(v)


def cmd_describe(args):
    try:
        sess = _session_for(args)
    except ClientError:
        if getattr(args, "session", None):
            raise
        # nothing running: the static description still answers "what can
        # this instrument do"
        from . import paths
        from .control import ControlCore
        host = Host(None, show=False, presets_path=paths.presets_file(),
                    state_path=paths.state_file())
        d = ControlCore(host).describe()
    else:
        d = _request(sess, "GET", "/describe")
    args.mode = renames.mode_id(args.mode)
    if args.mode and args.mode not in d.get("modes", {}):
        raise ClientError("no mode %s; one of: %s"
                          % (args.mode, ", ".join(d.get("modes", {}))))
    if args.json:
        if args.mode:
            d = dict(d, modes={args.mode: d["modes"][args.mode]})
        print(json.dumps(d))
        return 0 if d.get("ok") else 1
    print(_describe_text(d, args.mode))
    return 0


def cmd_status(args):
    st = _request(_session_for(args), "GET", "/status")
    if args.json or not st.get("ok"):
        return _finish(st, args)
    touch = st.get("human_last_touch")
    lines = [st["message"],
             "brightness %.3f  motion %.3f  frame %d  %dx%d  source %s"
             % (st["brightness"], st["motion"], st["frame"], st["res"][0],
                st["res"][1], st["source"])]
    if touch:
        lines.append("a person last touched the controls %.0f s ago (%s)"
                     % (touch["ago_s"], touch["what"]))
    if st["glides"]:
        lines.append("gliding: " + ", ".join(
            "%s -> %s in %.1fs" % (k, _g(v["target"]), v["lands_in_s"])
            for k, v in st["glides"].items()))
    if st["waiting_changes"]:
        lines.append("waiting on the flash budget: " + ", ".join(
            st["waiting_changes"]))
    if st["flash_limiter"]["active"]:
        lines.append("the flash limiter is holding the output right now")
    if st["cue"]["playing"]:
        lines.append("cues: %d of %d fired, at %.1f s"
                     % (st["cue"]["fired"], st["cue"]["total"],
                        st["cue"]["position_s"]))
    return _finish(st, args, "\n".join(lines))


def cmd_get(args):
    from urllib.parse import quote
    path = "/get" + ("?id=" + quote(args.id) if args.id else "")
    r = _request(_session_for(args), "GET", path)
    if args.json or not r.get("ok") or args.id:
        return _finish(r, args)
    text = "\n".join("%-28s %s" % (k, _g(v)) for k, v in r["values"].items())
    return _finish(r, args, text)


def _post(args, path, body):
    sess = _session_for(args)
    person = getattr(args, "actor", None) == "human"
    if person:
        _as_person(sess)
    return _finish(_request(sess, "POST", path, dict(body), person=person),
                   args)


def _asker(args):
    """The function `dtouch.assist` talks to the instrument with: one
    session, and the person's credential when --as human was given."""
    sess = _session_for(args)
    person = getattr(args, "actor", None) == "human"
    if person:
        _as_person(sess)

    def ask(method, path, body):
        # reads always go as the agent: only the write is the person's
        return _request(sess, method, path, body,
                        person=person and method == "POST")
    return ask


def _finish_helped(reply, notes, args):
    """Print a reply that `dtouch.assist` may have helped along: a match
    is said in the sentence, the nearest names on a line of their own."""
    if getattr(args, "json", False) or not notes:
        return _finish(reply, args)
    text = reply.get("message") or json.dumps(reply)
    matched = [n for n in notes if n.startswith("matched ")]
    other = [n for n in notes if not n.startswith("matched ")]
    if matched:
        text = "%s (%s)" % (text, "; ".join(matched))
    if not reply.get("ok") and reply.get("hint"):
        text = "%s. %s" % (text, reply["hint"])
    return _finish(reply, args, "\n".join([text] + other))


def cmd_set(args):
    """Set a parameter. A near-miss id or value is matched to the real one
    when it can only mean one; otherwise the nearest are named."""
    from . import assist
    reply, notes = assist.set_with_help(_asker(args), args.id,
                                        _value(args.value), args.glide)
    return _finish_helped(reply, notes, args)


def _named(args, kind, path, field, asked):
    from . import assist
    reply, notes = assist.named_with_help(_asker(args), kind, path, field,
                                          asked)
    return _finish_helped(reply, notes, args)


def cmd_do(args):
    return _named(args, "command", "/do", "command", args.command)


def cmd_mode(args):
    return _named(args, "mode", "/mode", "name", args.name)


def cmd_look(args):
    return _named(args, "look", "/look", "name", args.name)


def cmd_handback(args):
    sess = _as_person(_session_for(args))
    return _finish(_request(sess, "POST", "/handback", {}, person=True), args)


def cmd_gui(args):
    """Open the control page for the running instrument. Starts nothing."""
    skins = _gui.list_skins()
    if args.list:
        current = _gui.chosen_skin()
        if args.json:
            print(json.dumps({"ok": True, "skins": skins, "current": current}))
            return 0
        for s in skins:
            print("%s %-12s %s" % ("*" if s["name"] == current else " ",
                                   s["name"], s["about"] or s["title"]))
        if not skins:
            print("this install has no skins")
        return 0
    if args.skin is not None:
        try:
            _gui.choose_skin(args.skin)
        except ValueError as e:
            raise ClientError(str(e))
        except OSError as e:
            raise ClientError("the skin choice could not be saved (%s)" % e)
    skin = _gui.chosen_skin()
    try:
        sess = _session_for(args)
    except ClientError as e:
        if args.skin is not None:
            raise ClientError("the %s skin is chosen for next time. %s"
                              % (skin, e))
        raise
    _as_person(sess)
    r = _request(sess, "POST", "/gui/nonce", {}, person=True)
    if not r.get("ok") or not r.get("url"):
        return _finish(r, args)
    reply = {"ok": True, "result": "opened", "skin": r.get("skin") or skin,
             "pid": sess["pid"]}
    if args.print_url:
        # a link that works once: for a script, or a browser of your choice
        reply.update(result="minted", url=r["url"], message=r["url"],
                     expires_in_s=r.get("expires_in_s"))
        return _finish(reply, args)
    if _gui.open_browser(r["url"]):
        reply["message"] = ("opened the control page in your browser "
                            "(skin: %s)" % reply["skin"])
        return _finish(reply, args)
    reply.update(ok=False, result="refused", error="no_browser", url=r["url"],
                 message="no browser was opened here. Open this link "
                         "yourself within a minute (it works once): %s"
                         % r["url"])
    return _finish(reply, args)


def cmd_stop(args):
    return _finish(_request(_session_for(args), "POST", "/stop", {}), args)


def cmd_snap(args):
    from . import paths
    sess = _session_for(args)
    path = args.path
    fmt = args.format
    if fmt is None:
        fmt = "jpg" if path and path.lower().endswith((".jpg", ".jpeg")) else "png"
    if not path:
        try:
            d = paths.ensure_dir(os.path.join(paths.runtime_dir(), "snaps"),
                                 private=True)
        except OSError as e:
            raise ClientError("no private folder for snapshots (%s); give "
                              "snap a PATH" % e)
        path = _snap_path(d, fmt)
    q = ("?w=%d" % args.width) if args.width else ""
    payload, headers = _request(sess, "GET", "/snapshot.%s%s"
                                % ("jpg" if fmt == "jpg" else "png", q),
                                raw=True)
    if not str(headers.get("Content-Type", "")).startswith("image/"):
        # the instrument's answer in words (no frame yet, not running): a
        # refusal is printed, never saved as if it were a picture
        try:
            return _finish(json.loads(payload.decode("utf-8")), args)
        except ValueError:
            raise ClientError("the instrument did not send a picture")
    if args.path:
        path = os.path.abspath(os.path.expanduser(path))
        f = open(path, "wb")                 # a named file is theirs to replace
    else:
        # a name this command picked is never one that is already there,
        # even if two snaps picked it in the same millisecond
        while True:
            try:
                f = open(path, "xb")
                break
            except FileExistsError:
                path = _snap_path(os.path.dirname(path), fmt)
    with f:
        f.write(payload)
    reply = {"ok": True, "result": "saved", "path": path, "bytes": len(payload),
             "mode": headers.get("X-LightEater-Mode"),
             "look": headers.get("X-LightEater-Look"),
             "frame": headers.get("X-LightEater-Frame"),
             "message": path}
    return _finish(reply, args)


def _snap_path(folder, fmt, now=None):
    """A snapshot name that is not taken: the time to the millisecond, and
    a counter after that. Two snaps a moment apart (look, change, look) are
    two files; the second never replaces the first."""
    now = time.time() if now is None else now
    stamp = "%s-%03d" % (time.strftime("%Y%m%d-%H%M%S", time.localtime(now)),
                         int(now * 1000) % 1000)
    path, n = os.path.join(folder, "snap-%s.%s" % (stamp, fmt)), 2
    while os.path.exists(path):
        path, n = os.path.join(folder, "snap-%s-%d.%s" % (stamp, n, fmt)), n + 1
    return path


def cmd_watch(args):
    import urllib.error
    import urllib.request
    sess = _session_for(args)
    q = "?every=%g" % args.every
    if args.seconds is not None:
        q += "&seconds=%g" % args.seconds
    req = urllib.request.Request("http://127.0.0.1:%d/watch%s"
                                 % (int(sess["port"]), q))
    req.add_header("Authorization", "Bearer %s" % sess["token"])
    try:
        with urllib.request.urlopen(req, timeout=max(args.every * 4, 15)) as r:
            for line in r:
                sys.stdout.write(line.decode("utf-8"))
                sys.stdout.flush()
    except KeyboardInterrupt:
        return 0
    except (urllib.error.URLError, OSError) as e:
        raise ClientError("the watch feed ended (%s)" % getattr(e, "reason", e))
    return 0


def cmd_cue(args):
    if args.stop:
        return _post(args, "/cue", {"action": "stop"})
    if not args.file:
        raise ClientError("cue needs a file (or - for standard input), or --stop")
    try:
        text = sys.stdin.read() if args.file == "-" else open(
            os.path.expanduser(args.file), encoding="utf-8").read()
    except OSError as e:
        raise ClientError("could not read %s (%s)" % (args.file, e))
    try:
        cues = json.loads(text)
    except ValueError as e:
        raise ClientError("the cue file is not JSON (%s)" % e)
    body = {"cues": cues, "action": "check" if args.check else "play"}
    sess = _session_for(args)
    person = getattr(args, "actor", None) == "human" and not args.check
    if person:
        _as_person(sess)
    r = _request(sess, "POST", "/cue", body, person=person)
    if not args.json and not r.get("ok") and r.get("problems"):
        print("refused: the cue list has problems")
        for p in r["problems"]:
            print("  " + p)
        return 1
    return _finish(r, args)


def _recipe_or_nearest(name):
    """The recipe `name` means, or a ClientError naming the nearest."""
    from . import assist
    from . import recipes
    found, _ = recipes.load_all()
    real = assist.match_name(name, list(found),
                             {n: r["title"] for n, r in found.items()})
    if real is None:
        raise ClientError("no recipe %s; nearest: %s (`lighteater recipes` "
                          "lists them)" % (name, ", ".join(
                              assist.nearest(name, list(found))) or "none"))
    return found[real]


def cmd_recipes(args):
    """List the recipes: name, mode, usual length, what each does."""
    from . import recipes
    found, problems = recipes.load_all()
    want = renames.mode_id(args.mode)
    rows = sorted((r for r in found.values()
                   if not want or r["mode"] == want),
                  key=lambda r: (r["mode"], r["name"]))
    if args.json:
        print(json.dumps({"ok": True, "recipes": rows, "problems": problems}))
        return 0
    if not rows:
        print("no recipes%s" % (" for mode %s" % args.mode if args.mode
                                else ""))
    for r in rows:
        print(recipes.summary(r))
    for p in problems:
        print("left out: %s" % p, file=sys.stderr)
    if rows:
        print("play one: lighteater recipe NAME [--over SECONDS]")
    return 0


def cmd_recipe(args):
    """Play a recipe, stretched to --over seconds; --check rehearses it,
    --print shows the cue list it becomes."""
    from . import recipes
    recipe = _recipe_or_nearest(args.name)
    try:
        plan = recipes.expand(recipe, args.over)
    except recipes.RecipeError as e:
        raise ClientError(str(e))
    if args.print_cues:
        print(json.dumps(plan, indent=2))
        return 0
    body = dict(plan, action="check" if args.check else "play")
    sess = _session_for(args)
    person = getattr(args, "actor", None) == "human" and not args.check
    if person:
        _as_person(sess)
    r = _request(sess, "POST", "/cue", body, person=person)
    if not args.json and not r.get("ok") and r.get("problems"):
        print("refused: recipe %s has problems" % recipe["name"])
        for p in r["problems"]:
            print("  " + p)
        return 1
    if args.json or not r.get("ok"):
        return _finish(r, args)
    return _finish(r, args, "%s (recipe %s: %s)"
                   % (r.get("message"), recipe["name"], recipe["title"]))


def guide_path():
    """Where docs/AGENT.md is: beside the package in a checkout or an
    editable install."""
    here = os.path.dirname(os.path.abspath(__file__))
    return os.path.join(os.path.dirname(here), "docs", "AGENT.md")


def cmd_guide(args):
    """Print the agent guide, or with --path where it is."""
    path = guide_path()
    if args.path:
        print(path)
        return 0 if os.path.isfile(path) else 2
    try:
        with open(path, encoding="utf-8") as f:
            sys.stdout.write(f.read())
    except OSError as e:
        raise ClientError("the guide is not installed here (%s); it is "
                          "docs/AGENT.md in the LightEater checkout" % e)
    return 0


def cmd_doctor(args):
    """Check this install without opening a window, a camera or a mic."""
    import importlib.util
    import platform
    from . import paths
    from .consent import camera_allowed, mic_allowed
    checks = []

    def add(name, ok, detail, required=True):
        checks.append({"check": name, "ok": bool(ok), "detail": str(detail),
                       "required": required})

    add("python", sys.version_info >= (3, 9),
        "%s on %s" % (platform.python_version(), platform.platform()))
    try:
        import cv2
        add("opencv", cv2.__version__.startswith("4."),
            "%s (the panel is drawn for cv2 4.x)" % cv2.__version__)
    except Exception as e:                            # noqa: BLE001
        add("opencv", False, e)
    for mod, required, why in (
            ("numpy", True, ""), ("moderngl", True, "GPU modes"),
            ("PIL", True, "snapshots"), ("imageio", True, "recording"),
            ("imageio_ffmpeg", True, "recording"),
            ("sounddevice", False, "sound react (optional)"),
            ("mediapipe", False, "the person matte (optional)")):
        found = importlib.util.find_spec(mod) is not None
        add(mod, found, ("installed" if found else "not installed")
            + (" - " + why if why else ""), required)
    from . import oscompat
    gl_ok, gl_detail = oscompat.gl_probe()
    add("gl context", gl_ok, gl_detail if gl_ok else
        "none (%s): GPU modes fall back or fail" % gl_detail, required=False)
    try:
        d = paths.ensure_dir(paths.data_dir())
        probe = os.path.join(d, ".write-test")
        open(probe, "w").close()
        os.remove(probe)
        add("data folder", True, d)
    except Exception as e:                            # noqa: BLE001
        add("data folder", False, e)
    try:
        add("runtime folder", True,
            paths.ensure_dir(paths.runtime_dir(), private=True))
    except Exception as e:                            # noqa: BLE001
        add("runtime folder", False, e)
    ok, why = camera_allowed()
    add("camera consent", True, ("allowed: " if ok else "not from here: ") + why,
        required=False)
    ok, why = mic_allowed()
    add("microphone consent", True,
        ("allowed: " if ok else "not from here: ") + why, required=False)
    live = _session.list_sessions()
    add("running instruments", True,
        ", ".join("pid %s port %s" % (s["pid"], s["port"]) for s in live)
        or "none", required=False)
    healthy = all(c["ok"] for c in checks if c["required"])
    if args.json:
        print(json.dumps({"ok": healthy, "checks": checks}))
    else:
        for c in checks:
            mark = "ok  " if c["ok"] else ("FAIL" if c["required"] else "note")
            print("%s  %-20s %s" % (mark, c["check"], c["detail"]))
        print("doctor: %s" % ("ready" if healthy else "something required is "
                              "missing (see FAIL above)"))
    return 0 if healthy else 1


def build_parser():
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--json", action="store_true",
                        help="print the reply as JSON")
    common.add_argument("--session", metavar="PID", default=None,
                        help="which running instrument (default: the only "
                             "one; or $LIGHTEATER_SESSION)")
    actor = argparse.ArgumentParser(add_help=False)
    actor.add_argument("--as", dest="actor", choices=["agent", "human"],
                       default=None,
                       help="who is asking (default agent). A person at this "
                            "terminal may say human: it is never refused by "
                            "the pilot rule and it takes the controls. It "
                            "uses the person's credential, so it needs a "
                            "terminal or LIGHTEATER_AS_PERSON=1.")
    ap = argparse.ArgumentParser(
        prog="lighteater",
        description="LightEater: a live video instrument. With no verb it "
                    "starts the instrument (see `lighteater run --help`); "
                    "the other verbs drive one that is running.",
        epilog="`lighteater run` starts a loopback control server by default "
               "(127.0.0.1, random port, token in this user's session file). "
               "Agents: read docs/AGENT.md.")
    sub = ap.add_subparsers(dest="verb", metavar="VERB")
    sub.add_parser("run", add_help=False,
                   help="start the instrument (control server ON by default)")
    sub.add_parser("sessions", parents=[common],
                   help="list the instruments running now").set_defaults(
        fn=cmd_sessions)
    p = sub.add_parser("describe", parents=[common],
                       help="every mode, parameter, command and look")
    p.add_argument("--mode", default=None, help="only this mode")
    p.set_defaults(fn=cmd_describe)
    sub.add_parser("status", parents=[common],
                   help="mode, look, fps, who is flying, brightness, motion"
                   ).set_defaults(fn=cmd_status)
    p = sub.add_parser("get", parents=[common], help="read a parameter")
    p.add_argument("id", nargs="?", default=None, metavar="ID")
    p.set_defaults(fn=cmd_get)
    p = sub.add_parser("set", parents=[common, actor], help="set a parameter")
    p.add_argument("id", metavar="ID")
    p.add_argument("value", metavar="VALUE")
    p.add_argument("--glide", type=float, default=0.0, metavar="S",
                   help="slide there over S seconds (sliders)")
    p.set_defaults(fn=cmd_set)
    p = sub.add_parser("do", parents=[common, actor], help="run a named command")
    p.add_argument("command", metavar="COMMAND")
    p.set_defaults(fn=cmd_do)
    p = sub.add_parser("mode", parents=[common, actor], help="switch mode")
    p.add_argument("name", metavar="NAME")
    p.set_defaults(fn=cmd_mode)
    p = sub.add_parser("look", parents=[common, actor], help="recall a look")
    p.add_argument("name", metavar="NAME")
    p.set_defaults(fn=cmd_look)
    p = sub.add_parser("snap", parents=[common],
                       help="save the clean output frame and print its path")
    p.add_argument("path", nargs="?", default=None, metavar="PATH")
    p.add_argument("--width", type=int, default=None, metavar="PX",
                   help="scale down to this width")
    p.add_argument("--format", choices=["png", "jpg"], default=None)
    p.set_defaults(fn=cmd_snap)
    p = sub.add_parser("watch", parents=[common],
                       help="stream status and events as NDJSON")
    p.add_argument("--every", type=float, default=1.0, metavar="S",
                   help="seconds between status lines (default 1)")
    p.add_argument("--seconds", type=float, default=None, metavar="S",
                   help="stop after this long (default: until Ctrl-C)")
    p.set_defaults(fn=cmd_watch)
    p = sub.add_parser("cue", parents=[common, actor],
                       help="play a cue list: a JSON file, or - for stdin")
    p.add_argument("file", nargs="?", default=None, metavar="FILE|-")
    p.add_argument("--check", action="store_true",
                   help="check every id, value, look and command; play nothing")
    p.add_argument("--stop", action="store_true", help="stop the cues playing")
    p.set_defaults(fn=cmd_cue)
    p = sub.add_parser("recipes", parents=[common],
                       help="list the recipes: named, tested cue lists")
    p.add_argument("--mode", default=None, help="only this mode")
    p.set_defaults(fn=cmd_recipes)
    p = sub.add_parser("recipe", parents=[common, actor],
                       help="play a recipe, stretched to --over seconds")
    p.add_argument("name", metavar="NAME")
    p.add_argument("--over", type=float, default=None, metavar="SECONDS",
                   help="the whole length, from now to its last move "
                        "(default: the recipe's own)")
    p.add_argument("--check", action="store_true",
                   help="check it against the instrument; play nothing")
    p.add_argument("--print", dest="print_cues", action="store_true",
                   help="print the cue list it becomes; ask nothing")
    p.set_defaults(fn=cmd_recipe)
    sub.add_parser("mcp", add_help=False,
                   help="serve the running instrument as MCP tools on "
                        "stdio (`mcp --print-config` for the .mcp.json "
                        "entry)")
    p = sub.add_parser("guide", help="print the agent guide (docs/AGENT.md)")
    p.add_argument("--path", action="store_true",
                   help="print where the guide is, not the guide")
    p.set_defaults(fn=cmd_guide)
    sub.add_parser("handback", parents=[common],
                   help="the person hands the controls to the agent (needs "
                        "a terminal or LIGHTEATER_AS_PERSON=1)"
                   ).set_defaults(fn=cmd_handback)
    p = sub.add_parser("gui", parents=[common],
                       help="open the control page in the browser (needs a "
                            "terminal or LIGHTEATER_AS_PERSON=1)",
                       description="Open the control page for the running "
                                   "instrument in the default browser. It "
                                   "starts nothing: `lighteater run --gui` "
                                   "starts the instrument and opens the "
                                   "page.")
    p.add_argument("--skin", default=None, metavar="NAME",
                   help="open with this skin, and remember it")
    p.add_argument("--list", action="store_true",
                   help="list the skins and exit (* marks the chosen one)")
    p.add_argument("--print-url", action="store_true",
                   help="print the one-time link and open nothing")
    p.set_defaults(fn=cmd_gui)
    sub.add_parser("hands-model", add_help=False,
                   help="fetch the hand model Hands needs, once, by hand "
                        "(--check says whether Hands can run here, --where "
                        "where the model goes)")
    sub.add_parser("stop", parents=[common],
                   help="end a running instrument").set_defaults(fn=cmd_stop)
    sub.add_parser("doctor", parents=[common],
                   help="check this install (opens nothing)").set_defaults(
        fn=cmd_doctor)
    return ap


def main(argv=None):
    """The `lighteater` console entry point. Returns an exit status."""
    argv = list(sys.argv[1:] if argv is None else argv)
    # no verb, or launch flags with no verb: start the instrument
    if not argv or (argv[0] not in VERBS and argv[0] not in ("-h", "--help")):
        return run_instrument(argv)
    if argv[0] == "run":
        return run_instrument(argv[1:])
    if argv[0] == "mcp":
        from . import mcp
        return mcp.main(argv[1:])
    if argv[0] == "hands-model":
        from . import hands_model
        return hands_model.main(argv[1:], prog="lighteater hands-model")
    args = build_parser().parse_args(argv)
    try:
        return args.fn(args)
    except ClientError as e:
        if getattr(args, "json", False):
            print(json.dumps({"ok": False, "result": "refused",
                              "error": "no_session", "reason": str(e),
                              "message": str(e)}))
        else:
            print("lighteater: %s" % e, file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        return 130


def entry():
    """Console-script target: freeze_support first (Circuit Bender bends in
    a spawned worker; a frozen build must not re-run the launcher in it)."""
    multiprocessing.freeze_support()
    sys.exit(main())


if __name__ == "__main__":
    entry()
