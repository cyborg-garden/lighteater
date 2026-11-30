"""Where macOS, Windows and Linux differ, in one module.

Everything here answers one question: "how is this done on the computer we
are on". The rest of the package asks and does not branch on the platform.

- Cameras: which capture backend cv2 opens a camera with, and how the
  cameras are listed by name (`camera_backends`, `open_capture`,
  `list_cameras`).
- Camera permission: what the system says about it, and where a person
  switches it on (`camera_permission`, `request_camera_permission`,
  `camera_settings_hint`, `microphone_settings_hint`).
- Graphics: a standalone OpenGL context, with a second way in on Linux for
  a session with no X11 (`create_gl_context`, `gl_probe`).
- Pipes: writing to a child process against a deadline, and noticing that
  the parent process is gone (`PipeWriter`, `wait_for_parent_exit`).
- The installed app: whether this is a frozen build, where its read-only
  files are, how big the screen is (`frozen`, `bundled`, `screen_size`).

Every function takes the platform (and the modules it would import) as an
argument with the real one as the default, so each branch runs in a test on
any machine. What only a real Windows or Linux box can prove is listed in
docs/RELEASING.md.
"""
from __future__ import annotations

import os
import subprocess
import sys
import threading
import time

# ----------------------------------------------------------------------
# the platform
# ----------------------------------------------------------------------


def platform_name(platform=None):
    """'macos', 'windows' or 'linux' (every other POSIX counts as linux)."""
    p = sys.platform if platform is None else platform
    if p == "darwin":
        return "macos"
    if p.startswith("win") or p == "cygwin":
        return "windows"
    return "linux"


def frozen():
    """True inside the installed app (a PyInstaller build)."""
    return bool(getattr(sys, "frozen", False))


def package_dir():
    """The folder this package's read-only files sit in (shaders, assets).
    Inside the installed app this is part of the app itself: read it,
    never write into it."""
    return os.path.dirname(os.path.abspath(__file__))


def bundled(*parts):
    """A path under the package folder, for a file that ships with the
    app. The file may or may not be there; nothing is created."""
    return os.path.join(package_dir(), *parts)


def no_window_flags(platform=None):
    """Keyword arguments for `subprocess` that keep a helper command from
    flashing a console window on Windows. Empty elsewhere."""
    if platform_name(platform) == "windows":
        return {"creationflags": 0x08000000}          # CREATE_NO_WINDOW
    return {}


# ----------------------------------------------------------------------
# cameras
# ----------------------------------------------------------------------

BACKEND_ENV = "LIGHTEATER_CAMERA_BACKEND"
# name -> the cv2 attribute that carries the backend's number
_BACKEND_ATTR = {
    "avfoundation": "CAP_AVFOUNDATION",
    "dshow": "CAP_DSHOW",
    "msmf": "CAP_MSMF",
    "v4l2": "CAP_V4L2",
    "any": "CAP_ANY",
}
# best first. Windows tries DirectShow before Media Foundation: DirectShow
# opens a webcam at once, and Media Foundation is the way in for the
# cameras DirectShow cannot see.
_BACKENDS = {
    "macos": ("avfoundation",),
    "windows": ("dshow", "msmf"),
    "linux": ("v4l2",),
}


def camera_backends(platform=None, cv2=None, environ=None):
    """The capture backends to try on this OS, best first, as
    ``[(name, cv2 number)]``. ``LIGHTEATER_CAMERA_BACKEND`` (avfoundation,
    dshow, msmf, v4l2 or any) names one to use in their place."""
    if cv2 is None:
        import cv2
    environ = os.environ if environ is None else environ
    forced = str(environ.get(BACKEND_ENV, "")).strip().lower()
    names = (forced,) if forced in _BACKEND_ATTR else \
        _BACKENDS[platform_name(platform)]
    out = []
    for name in names:
        number = getattr(cv2, _BACKEND_ATTR[name], None)
        if number is not None:
            out.append((name, number))
    return out or [("any", getattr(cv2, "CAP_ANY", 0))]


def open_capture(index, platform=None, cv2=None, environ=None):
    """Open camera `index` with the first backend that takes it. Returns
    ``(capture, backend name)``, or ``(None, None)`` when none of them
    opened it. Consent is the caller's to check (`dtouch.camera`).

    Each backend numbers cameras its own way. On Windows, where Media
    Foundation is tried after DirectShow, an index that DirectShow would
    not open can open a different camera under Media Foundation; the
    backend name returned says which one did."""
    if cv2 is None:
        import cv2
    for name, number in camera_backends(platform, cv2, environ):
        cap = cv2.VideoCapture(index, number)
        if cap.isOpened():
            return cap, name
        try:
            cap.release()
        except Exception:                             # noqa: BLE001
            pass
    return None, None


def _macos_cameras():
    import AVFoundation as AV                         # pyobjc
    out = []
    devices = AV.AVCaptureDevice.devicesWithMediaType_(AV.AVMediaTypeVideo)
    for i, d in enumerate(list(devices)):
        try:
            kind = str(d.deviceType())
        except Exception:                             # noqa: BLE001
            kind = "?"
        out.append((i, str(d.localizedName()), kind))
    return out


def _linux_cameras(root="/sys/class/video4linux"):
    """Cameras from sysfs. `/dev/videoN` is capture index N for cv2's V4L2
    backend. One camera usually has two nodes, the picture and its
    metadata; the `index` file is 0 for the picture one."""
    out = []
    try:
        names = os.listdir(root)
    except OSError:
        return out
    nodes = sorted(int(n[5:]) for n in names
                   if n.startswith("video") and n[5:].isdigit())
    for n in nodes:
        base = os.path.join(root, "video%d" % n)
        try:
            with open(os.path.join(base, "index")) as f:
                if f.read().strip() not in ("", "0"):
                    continue
        except OSError:
            pass                                      # old kernels: no file
        try:
            with open(os.path.join(base, "name")) as f:
                label = f.read().strip() or "video%d" % n
        except OSError:
            label = "video%d" % n
        out.append((n, label, "v4l2"))
    return out


_WINDOWS_CAMERA_QUERY = (
    "Get-CimInstance Win32_PnPEntity | Where-Object { $_.PNPClass -eq "
    "'Camera' -and $_.Present -ne $false } | ForEach-Object { $_.Name }")


def _windows_cameras(run=None):
    """Camera names from Windows' device list, numbered in the order
    Windows gives them. Only the Cameras class is read: the Imaging class
    also holds scanners, which DirectShow does not number.

    cv2 numbers cameras in DirectShow's order, which is the same list on a
    machine with one camera and may differ with several. A Windows Hello
    infrared camera is in this list and may not be in DirectShow's, and an
    old webcam whose driver files it under Imaging is not in this one. A
    name that opens the wrong camera is picked by number instead."""
    run = subprocess.run if run is None else run
    try:
        done = run(["powershell", "-NoProfile", "-NonInteractive", "-Command",
                    _WINDOWS_CAMERA_QUERY],
                   capture_output=True, text=True, timeout=8,
                   **no_window_flags("win32"))
    except (OSError, subprocess.SubprocessError):
        return []
    if getattr(done, "returncode", 1) != 0:
        return []
    lines = [ln.strip() for ln in (done.stdout or "").splitlines()]
    return [(i, name, "windows") for i, name in enumerate(n for n in lines if n)]


def list_cameras(platform=None):
    """``[(capture index, name, kind)]`` for the cameras on this computer,
    or ``[]`` when they cannot be listed. Opens no device and shows no
    prompt. `kind` is the AVFoundation device type on macOS, ``v4l2`` on
    Linux and ``windows`` on Windows."""
    which = platform_name(platform)
    try:
        if which == "macos":
            return _macos_cameras()
        if which == "windows":
            return _windows_cameras()
        return _linux_cameras()
    except Exception:                                 # noqa: BLE001
        return []


# ----- permission -----

_AV_STATUS = {0: "undetermined", 1: "restricted", 2: "denied", 3: "authorized"}


def camera_permission(platform=None, av=None):
    """What the system says about this app and the camera: ``authorized``,
    ``denied``, ``restricted``, ``undetermined`` (never asked) or
    ``unknown`` (this OS has no such answer, or it could not be read).
    Reading it opens no device and shows no prompt."""
    if platform_name(platform) != "macos":
        return "unknown"
    try:
        if av is None:
            import AVFoundation as av                 # pyobjc
        status = av.AVCaptureDevice.authorizationStatusForMediaType_(
            av.AVMediaTypeVideo)
        return _AV_STATUS.get(int(status), "unknown")
    except Exception:                                 # noqa: BLE001
        return "unknown"


def request_camera_permission(platform=None, av=None):
    """Have macOS show its "may this app use the camera" prompt. Returns
    True when the request was made. Only ever called once a person has
    asked for the camera (`dtouch.camera.open_camera`)."""
    if platform_name(platform) != "macos":
        return False
    if av is None and "PYTEST_CURRENT_TEST" in os.environ:
        return False                  # a test never raises a system prompt
    try:
        if av is None:
            import AVFoundation as av                 # pyobjc
        av.AVCaptureDevice.requestAccessForMediaType_completionHandler_(
            av.AVMediaTypeVideo, lambda granted: None)
        return True
    except Exception:                                 # noqa: BLE001
        return False


def camera_settings_hint(platform=None):
    """Where a person lets this app use the camera, as short ASCII lines
    for the in-window card."""
    which = platform_name(platform)
    if which == "macos":
        return ["Open System Settings > Privacy & Security > Camera,",
                "switch LightEater on, then open LightEater again."]
    if which == "windows":
        return ["Open Settings > Privacy & security > Camera and switch on",
                "'Let desktop apps access your camera'."]
    return ["Close other apps that use the camera. If it still does not",
            "open, add your user to the 'video' group and sign in again."]


def microphone_settings_hint(platform=None):
    """Where a person lets this app use the microphone, in one line."""
    which = platform_name(platform)
    if which == "macos":
        return ("System Settings > Privacy & Security > Microphone: "
                "switch LightEater on")
    if which == "windows":
        return ("Settings > Privacy & security > Microphone: let desktop "
                "apps use it")
    return "check the input device in your sound settings"


# ----------------------------------------------------------------------
# graphics
# ----------------------------------------------------------------------

class GLUnavailable(RuntimeError):
    """This computer gave no OpenGL context. The message is for a person."""


def gl_attempts(platform=None, environ=None):
    """The ways to ask for a standalone context here, in order, as keyword
    arguments for ``moderngl.create_standalone_context``.

    macOS and Windows have one way. Linux has two: the default asks the X
    server, and EGL works on a Wayland session with no X11 and on a
    computer with no screen at all."""
    if platform_name(platform) != "linux":
        return [{}]
    environ = os.environ if environ is None else environ
    if str(environ.get("PYOPENGL_PLATFORM", "")).lower() == "egl":
        return [{"backend": "egl"}]
    return [{}, {"backend": "egl"}]


# The context this thread made current through an EGL context (and the
# ones to put back when a `with` block ends). OpenGL's current context is
# per thread, so this is too.
_egl_current = threading.local()
_restoring_classes = {}


def _egl_state():
    if not hasattr(_egl_current, "stack"):
        _egl_current.ctx, _egl_current.stack = None, []
    return _egl_current


def _restoring_class(base):
    """`base` (moderngl.Context) with a `with` block that ends by putting
    back the context that was current before it."""
    cls = _restoring_classes.get(base)
    if cls is not None:
        return cls

    class RestoringContext(base):
        def __enter__(self):
            state = _egl_state()
            state.stack.append(state.ctx)
            base.__enter__(self)
            state.ctx = self
            return self

        def __exit__(self, *exc):
            state = _egl_state()
            base.__exit__(self, *exc)
            state.ctx = None
            before = state.stack.pop() if state.stack else None
            if before is not None and not getattr(
                    before, "_lighteater_released", False):
                base.__enter__(before)
                state.ctx = before

        def release(self):
            self._lighteater_released = True
            state = _egl_state()
            if state.ctx is self:
                state.ctx = None
            base.release(self)

    RestoringContext.__name__ = base.__name__
    RestoringContext.__qualname__ = base.__qualname__
    _restoring_classes[base] = RestoringContext
    return RestoringContext


def _restore_on_exit(ctx, moderngl):
    """Make an EGL context's `with` block end the way it does on macOS,
    Windows and X11: with the context from before still current.
    glcontext's EGL backend instead leaves no context current, so a GL call
    after any `with ctx:` failed ("cannot create program") on Linux only.
    A new context is current, so it is recorded as this thread's."""
    base = getattr(moderngl, "Context", None)
    if base is None or not isinstance(ctx, base):
        return ctx
    ctx.__class__ = _restoring_class(base)
    _egl_state().ctx = ctx
    return ctx


# Renderer names (comma separated, any case, a part of the name is enough)
# to treat as no graphics context. CI sets it on GitHub's macOS machines,
# which have no GPU: Apple Software Renderer draws the GL tests 20 to 30
# times slower than Mesa's llvmpipe, too slow for them to finish.
REFUSE_GL_ENV = "LIGHTEATER_REFUSE_GL"


def _refused_renderer(ctx, environ):
    """The renderer's name when `environ` refuses it, else None."""
    wanted = [s.strip().lower()
              for s in str(environ.get(REFUSE_GL_ENV, "")).split(",")]
    wanted = [s for s in wanted if s]
    if not wanted:
        return None
    name = str(ctx.info.get("GL_RENDERER", ""))
    return name if any(s in name.lower() for s in wanted) else None


def create_gl_context(moderngl=None, platform=None, environ=None):
    """A standalone OpenGL context, or `GLUnavailable` in plain words.

    On Linux a failed first try is followed by EGL. glcontext's EGL
    backend needs no display: it takes a graphics device straight from the
    EGL device platform (device 0; ``GLCONTEXT_DEVICE_INDEX`` picks
    another). A renderer named in ``LIGHTEATER_REFUSE_GL`` counts as a
    failed try. The environment is read, never changed."""
    if moderngl is None:
        import moderngl
    environ = os.environ if environ is None else environ
    errors = []
    for kwargs in gl_attempts(platform, environ):
        try:
            ctx = moderngl.create_standalone_context(**kwargs)
        except Exception as e:                        # noqa: BLE001
            errors.append("%s: %s" % (kwargs.get("backend", "default"),
                                      str(e).strip() or type(e).__name__))
            continue
        refused = _refused_renderer(ctx, environ)
        if refused is not None:
            ctx.release()
            errors.append("%s: %s is refused by %s" % (
                kwargs.get("backend", "default"), refused, REFUSE_GL_ENV))
            continue
        if kwargs.get("backend") == "egl":
            ctx = _restore_on_exit(ctx, moderngl)
        return ctx
    raise GLUnavailable(
        "this computer did not give LightEater a graphics context "
        "(OpenGL 3.3 is needed): " + "; ".join(errors))


def gl_probe(moderngl=None, platform=None, environ=None):
    """``(True, renderer name)`` when a context can be made here, else
    ``(False, why)``. The context is released again."""
    try:
        ctx = create_gl_context(moderngl, platform, environ)
    except GLUnavailable as e:
        return False, str(e)
    except Exception as e:                            # noqa: BLE001
        return False, "%s: %s" % (type(e).__name__, e)
    try:
        name = str(ctx.info.get("GL_RENDERER", "ok"))
    except Exception:                                 # noqa: BLE001
        name = "ok"
    try:
        ctx.release()
    except Exception:                                 # noqa: BLE001
        pass
    return True, name


def gl_help(platform=None):
    """What a person can do about a missing graphics context, as short
    ASCII lines."""
    which = platform_name(platform)
    if which == "windows":
        return ["Install the latest driver for your graphics card",
                "(Intel, AMD or NVIDIA), then open LightEater again.",
                "A remote desktop session may not offer one."]
    if which == "linux":
        return ["Install your graphics driver and Mesa (libgl1, libegl1),",
                "then open LightEater again."]
    return ["This Mac did not offer OpenGL. Restart it and try again."]


# ----------------------------------------------------------------------
# pipes and processes
# ----------------------------------------------------------------------

class PosixPipeWriter:
    """Write to a multiprocessing pipe against a deadline, on POSIX: the
    descriptor is made non-blocking and `select` waits for room."""

    def __init__(self, conn):
        self._fd = conn.fileno()
        os.set_blocking(self._fd, False)

    def write(self, payload, deadline, clock=time.perf_counter):
        """Send `payload` as one message. Returns ``(ok, waited)``: whether
        all of it was written by `deadline` (a `clock` time), and the
        seconds spent waiting for room."""
        import selectors
        import struct
        n = len(payload)
        head = (struct.pack("!i", n) if n <= 0x7FFFFFFF
                else struct.pack("!iQ", -1, n))
        view = memoryview(head + payload)
        waited = 0.0
        with selectors.DefaultSelector() as sel:
            sel.register(self._fd, selectors.EVENT_WRITE)
            while view:
                left = deadline - clock()
                if left <= 0:
                    return False, waited
                t0 = clock()
                ready = sel.select(left)
                waited += clock() - t0
                if not ready:
                    return False, waited
                try:
                    sent = os.write(self._fd, view)
                except BlockingIOError:
                    continue
                view = view[sent:]
        return True, waited


class ThreadPipeWriter:
    """The same, with no descriptor tricks: a daemon thread does the
    blocking send and the caller waits for it up to the deadline.

    This is the Windows way (there a pipe end is a handle that `select`
    does not take and that cannot be made non-blocking from here), and it
    runs on every OS, so the tests exercise it on the build machine. A
    send that misses its deadline leaves its thread blocked until the pipe
    is closed or the reader dies; the worker is killed straight after, and
    the thread is a daemon, so it never holds up exit.

    The time reported as waited is the whole send, the copy into the pipe
    included: from outside the send the two cannot be told apart."""

    def __init__(self, conn):
        self._conn = conn

    def write(self, payload, deadline, clock=time.perf_counter):
        done = threading.Event()
        failed = []

        def send():
            try:
                self._conn.send_bytes(payload)
            except Exception as e:                    # noqa: BLE001
                failed.append(e)
            finally:
                done.set()

        t0 = clock()
        threading.Thread(target=send, daemon=True,
                         name="lighteater-pipe-send").start()
        finished = done.wait(max(deadline - t0, 0.0))
        waited = clock() - t0
        if not finished:
            return False, waited
        if failed:
            raise failed[0] if isinstance(failed[0], OSError) \
                else OSError(str(failed[0]))
        return True, waited


def pipe_writer(conn, platform=None):
    """The deadline writer for this OS over the sending end of a
    ``multiprocessing.Pipe``."""
    if platform_name(platform) == "windows":
        return ThreadPipeWriter(conn)
    return PosixPipeWriter(conn)


def wait_for_parent_exit(parent_pid, platform=None, poll_s=0.5,
                         getppid=None, sleep=time.sleep, parent_process=None):
    """Return once the process that started this one is gone.

    POSIX: a child whose parent died is handed to another process, so its
    parent pid changes; that is polled. Windows keeps reporting the dead
    parent's pid, so there the wait is on the parent process itself,
    through the handle multiprocessing gives a spawned child. With no such
    handle (not a multiprocessing child) this returns at once on Windows
    and the caller must not treat it as "the parent died": see
    `dtouch.bender_worker._watch_parent`, which only calls it in a child."""
    if platform_name(platform) == "windows":
        if parent_process is None:
            import multiprocessing
            parent_process = multiprocessing.parent_process
        parent = parent_process()
        if parent is None:
            return False
        parent.join()
        return True
    getppid = os.getppid if getppid is None else getppid
    while getppid() == parent_pid:
        sleep(poll_s)
    return True


# ----------------------------------------------------------------------
# the screen
# ----------------------------------------------------------------------

def screen_size(platform=None):
    """``(width, height)`` of the main screen in the units a window is
    sized in, or None when it cannot be read. Opens no window."""
    which = platform_name(platform)
    try:
        if which == "macos":
            from AppKit import NSScreen               # pyobjc
            frame = NSScreen.mainScreen().visibleFrame()
            return int(frame.size.width), int(frame.size.height)
        if which == "windows":
            import ctypes
            user32 = ctypes.windll.user32
            # 16, 17: the client area of a maximised window on the main
            # screen (SM_CXFULLSCREEN, SM_CYFULLSCREEN)
            return int(user32.GetSystemMetrics(16)), \
                int(user32.GetSystemMetrics(17))
        done = subprocess.run(["xrandr", "--current"], capture_output=True,
                              text=True, timeout=3)
        for line in (done.stdout or "").splitlines():
            if "*" in line:                           # the mode in use
                w, _, h = line.split()[0].partition("x")
                return int(w), int(h)
    except Exception:                                 # noqa: BLE001
        return None
    return None
