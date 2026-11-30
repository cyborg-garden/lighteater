"""The per-OS choices (dtouch.oscompat), each branch run on this machine.

Every function takes the platform and the modules it would import as
arguments, so the Windows and Linux branches run here with stand-ins. What
they cannot show is that the real cv2, the real Windows pipe or a real EGL
driver behaves as assumed: docs/RELEASING.md lists those.
"""
import multiprocessing
import os
import subprocess
import threading
import time
import types

import pytest

from dtouch import oscompat


# ---------- the platform ----------

def test_platform_names():
    assert oscompat.platform_name("darwin") == "macos"
    assert oscompat.platform_name("win32") == "windows"
    assert oscompat.platform_name("linux") == "linux"
    assert oscompat.platform_name("freebsd14") == "linux"


def test_a_checkout_is_not_a_frozen_app():
    assert oscompat.frozen() is False
    assert os.path.isfile(oscompat.bundled("assets", "bluenoise64.npy"))


def test_helper_commands_hide_their_console_on_windows_only():
    assert oscompat.no_window_flags("win32") == {"creationflags": 0x08000000}
    assert oscompat.no_window_flags("darwin") == {}
    assert oscompat.no_window_flags("linux") == {}


# ---------- cameras: the backend per OS ----------

class FakeCap:
    def __init__(self, opens):
        self._opens, self.released = opens, False

    def isOpened(self):
        return self._opens

    def release(self):
        self.released = True


def fake_cv2(opens=()):
    """A cv2 stand-in whose VideoCapture opens only with the backends in
    `opens`. `tried` records every (index, backend) asked for."""
    tried, caps = [], []

    def capture(index, backend):
        tried.append((index, backend))
        caps.append(FakeCap(backend in opens))
        return caps[-1]
    return types.SimpleNamespace(
        CAP_AVFOUNDATION=1200, CAP_DSHOW=700, CAP_MSMF=1400, CAP_V4L2=200,
        CAP_ANY=0, VideoCapture=capture, tried=tried, caps=caps)


@pytest.mark.parametrize("platform, names", [
    ("darwin", ["avfoundation"]),
    ("win32", ["dshow", "msmf"]),
    ("linux", ["v4l2"]),
])
def test_each_os_opens_cameras_with_its_own_backend(platform, names):
    got = oscompat.camera_backends(platform, fake_cv2(), environ={})
    assert [n for n, _ in got] == names


def test_no_os_but_macos_is_handed_avfoundation():
    cv2 = fake_cv2()
    for platform in ("win32", "linux"):
        numbers = [n for _, n in oscompat.camera_backends(platform, cv2, {})]
        assert cv2.CAP_AVFOUNDATION not in numbers


def test_the_backend_can_be_named_by_hand():
    env = {oscompat.BACKEND_ENV: "MSMF"}
    assert oscompat.camera_backends("win32", fake_cv2(), env) == [("msmf", 1400)]
    # a name that is not a backend is ignored, not obeyed
    env = {oscompat.BACKEND_ENV: "nonsense"}
    got = oscompat.camera_backends("linux", fake_cv2(), env)
    assert [n for n, _ in got] == ["v4l2"]


def test_a_cv2_without_the_backend_falls_back_to_its_default():
    bare = types.SimpleNamespace(CAP_ANY=0)
    assert oscompat.camera_backends("linux", bare, {}) == [("any", 0)]


def test_windows_tries_media_foundation_when_directshow_will_not_open():
    cv2 = fake_cv2(opens={1400})
    cap, name = oscompat.open_capture(2, "win32", cv2, {})
    assert name == "msmf" and cap.isOpened()
    assert cv2.tried == [(2, 700), (2, 1400)]
    assert cv2.caps[0].released                      # the failed one is let go


def test_a_camera_nothing_opens_is_none_not_a_dead_capture():
    cv2 = fake_cv2(opens=())
    assert oscompat.open_capture(0, "linux", cv2, {}) == (None, None)
    assert cv2.tried == [(0, 200)]


# ---------- cameras: listing by name ----------

def _v4l(root, n, name, index="0"):
    d = root / ("video%d" % n)
    d.mkdir()
    (d / "name").write_text(name + "\n")
    if index is not None:
        (d / "index").write_text(index + "\n")


def test_linux_lists_cameras_by_their_device_number(tmp_path):
    _v4l(tmp_path, 0, "Integrated Camera: Integrated C")
    _v4l(tmp_path, 1, "Integrated Camera: Integrated C", index="1")  # metadata
    _v4l(tmp_path, 2, "USB Capture HDMI")
    _v4l(tmp_path, 10, "OBS Virtual Camera", index=None)             # no file
    (tmp_path / "v4l-subdev0").mkdir()
    got = oscompat._linux_cameras(str(tmp_path))
    assert got == [(0, "Integrated Camera: Integrated C", "v4l2"),
                   (2, "USB Capture HDMI", "v4l2"),
                   (10, "OBS Virtual Camera", "v4l2")]


def test_linux_with_no_video_devices_lists_nothing(tmp_path):
    assert oscompat._linux_cameras(str(tmp_path / "absent")) == []


def test_windows_lists_camera_names_without_a_console_window():
    seen = {}

    def run(cmd, **kw):
        seen.update(cmd=cmd, kw=kw)
        return types.SimpleNamespace(
            returncode=0, stdout="Integrated Webcam\r\n\r\nLogitech BRIO\r\n")
    got = oscompat._windows_cameras(run)
    assert got == [(0, "Integrated Webcam", "windows"),
                   (1, "Logitech BRIO", "windows")]
    assert seen["cmd"][0] == "powershell"
    assert seen["kw"]["creationflags"] == 0x08000000
    assert seen["kw"]["timeout"] > 0


def test_windows_listing_that_fails_is_an_empty_list():
    def missing(cmd, **kw):
        raise FileNotFoundError("powershell")

    def slow(cmd, **kw):
        raise subprocess.TimeoutExpired(cmd, 8)

    def bad(cmd, **kw):
        return types.SimpleNamespace(returncode=1, stdout="junk")
    for run in (missing, slow, bad):
        assert oscompat._windows_cameras(run) == []


def test_listing_never_raises(monkeypatch):
    def boom():
        raise RuntimeError("no such framework")
    monkeypatch.setattr(oscompat, "_macos_cameras", boom)
    assert oscompat.list_cameras("darwin") == []


def test_a_name_picks_the_camera_on_linux(monkeypatch):
    """By-name selection is the rule in dtouch.camera over this listing."""
    from dtouch import camera
    cams = [(0, "Integrated Camera", "v4l2"), (2, "USB Capture HDMI", "v4l2")]
    monkeypatch.setattr(camera, "list_cameras", lambda: cams)
    # on Linux by name, whatever this computer is (on Windows 'builtin' and
    # an index skip the slow listing on purpose)
    linux = dict(platform="linux")
    assert camera.resolve_device("hdmi", **linux) == (2, "USB Capture HDMI")
    assert camera.resolve_device("builtin", **linux) == (0, "Integrated Camera")
    assert camera.resolve_device(2, **linux) == (2, "USB Capture HDMI")
    assert camera.resolve_device(7, **linux) == (7, "index 7")


def test_builtin_lists_the_cameras_once(monkeypatch):
    from dtouch import camera
    calls = []
    cams = [(0, "Integrated Camera", "v4l2")]
    monkeypatch.setattr(camera, "list_cameras",
                        lambda: calls.append(1) or cams)
    assert camera.resolve_device("builtin", platform="linux") == \
        (0, "Integrated Camera")
    assert len(calls) == 1


def test_windows_opens_builtin_and_numbers_without_listing(monkeypatch):
    """Listing on Windows starts PowerShell, which takes seconds, and no
    Windows camera is ever 'builtin' by kind: the answer is index 0."""
    from dtouch import camera

    def no(*a):
        raise AssertionError("listed the cameras")
    monkeypatch.setattr(camera, "list_cameras", no)
    assert camera.resolve_device("builtin", platform="win32") == (0, "index 0")
    assert camera.resolve_device(1, platform="win32") == (1, "index 1")
    # a name still needs the list
    monkeypatch.setattr(camera, "list_cameras",
                        lambda: [(0, "Integrated Webcam", "windows"),
                                 (1, "Logitech BRIO", "windows")])
    assert camera.resolve_device("brio", platform="win32") == \
        (1, "Logitech BRIO")


def test_windows_lists_only_present_cameras():
    """'Image' is scanners and other imaging devices DirectShow does not
    number; counting them would shift every name off its index."""
    q = oscompat._WINDOWS_CAMERA_QUERY
    assert "'Camera'" in q and "'Image'" not in q and "Present" in q


# ---------- camera permission ----------

def fake_av(status=3):
    asked = []

    class Device:
        @staticmethod
        def authorizationStatusForMediaType_(kind):
            return status

        @staticmethod
        def requestAccessForMediaType_completionHandler_(kind, handler):
            asked.append(kind)
    return types.SimpleNamespace(AVCaptureDevice=Device,
                                 AVMediaTypeVideo="vide", asked=asked)


@pytest.mark.parametrize("status, word", [
    (0, "undetermined"), (1, "restricted"), (2, "denied"), (3, "authorized"),
    (9, "unknown")])
def test_macos_permission_in_words(status, word):
    assert oscompat.camera_permission("darwin", fake_av(status)) == word


def test_other_systems_have_no_permission_answer():
    av = fake_av(2)
    assert oscompat.camera_permission("win32", av) == "unknown"
    assert oscompat.camera_permission("linux", av) == "unknown"


def test_the_system_prompt_is_only_raised_on_macos():
    av = fake_av(0)
    assert oscompat.request_camera_permission("linux", av) is False
    assert av.asked == []
    assert oscompat.request_camera_permission("darwin", av) is True
    assert av.asked == ["vide"]


def test_a_test_run_never_raises_the_real_prompt():
    assert oscompat.request_camera_permission("darwin") is False


def test_the_settings_hint_names_the_right_place_per_os():
    mac = " ".join(oscompat.camera_settings_hint("darwin"))
    win = " ".join(oscompat.camera_settings_hint("win32"))
    lin = " ".join(oscompat.camera_settings_hint("linux"))
    assert "System Settings > Privacy & Security > Camera" in mac
    assert "Settings > Privacy & security > Camera" in win
    assert "video" in lin
    for text in (mac, win, lin, oscompat.microphone_settings_hint("darwin"),
                 oscompat.microphone_settings_hint("win32"),
                 oscompat.microphone_settings_hint("linux")):
        assert text.isascii()                      # the window's font is ASCII


# ---------- graphics ----------

class FakeGL:
    """A moderngl stand-in: `works` is the set of backends that give a
    context ('default' for the plain call)."""

    def __init__(self, works):
        self.works, self.calls = set(works), []

    def create_standalone_context(self, **kw):
        self.calls.append(kw)
        name = kw.get("backend", "default")
        if name not in self.works:
            raise RuntimeError("cannot open display" if name == "default"
                               else "no %s here" % name)
        return types.SimpleNamespace(
            info={"GL_RENDERER": "fake %s" % name}, release=lambda: None,
            backend=name)


def test_macos_and_windows_ask_once():
    for platform in ("darwin", "win32"):
        gl = FakeGL({"default"})
        ctx = oscompat.create_gl_context(gl, platform, {})
        assert ctx.backend == "default" and gl.calls == [{}]


def test_linux_falls_back_to_egl_with_no_x11():
    gl = FakeGL({"egl"})
    ctx = oscompat.create_gl_context(gl, "linux", {})
    assert ctx.backend == "egl"
    assert gl.calls == [{}, {"backend": "egl"}]


def test_linux_with_x11_uses_it_and_never_touches_egl():
    gl = FakeGL({"default", "egl"})
    assert oscompat.create_gl_context(gl, "linux",
                                      {"DISPLAY": ":0"}).backend == "default"
    assert gl.calls == [{}]


@pytest.mark.parametrize("env", [{}, {"WAYLAND_DISPLAY": "wayland-0"},
                                 {"EGL_PLATFORM": "device"}])
def test_asking_for_a_context_leaves_the_environment_alone(env):
    """glcontext's EGL backend picks a device itself (eglQueryDevicesEXT,
    device 0) and never reads EGL_PLATFORM, so there is nothing to set,
    and a change here would reach every child process too."""
    before = dict(env)
    oscompat.create_gl_context(FakeGL({"egl"}), "linux", env)
    assert env == before


def test_linux_told_to_use_egl_goes_straight_there():
    gl = FakeGL({"egl"})
    oscompat.create_gl_context(gl, "linux", {"PYOPENGL_PLATFORM": "egl"})
    assert gl.calls == [{"backend": "egl"}]


def _egl_like_gl():
    """A moderngl stand-in whose contexts behave like glcontext's EGL
    backend: entering makes a context current, and leaving makes NO context
    current, where macOS, Windows and X11 put back the one before. `world`
    holds the name of the current context."""
    world = {"current": None}

    class Mglo:
        def __init__(self, name):
            self.name = name

        def __enter__(self):
            world["current"] = self.name

        def __exit__(self, *exc):
            world["current"] = None

        def release(self):
            pass

    class Context:
        def __init__(self, name):
            self.mglo = Mglo(name)

        def __enter__(self):
            self.mglo.__enter__()
            return self

        def __exit__(self, *exc):
            self.mglo.__exit__(*exc)

        def release(self):
            self.mglo.release()

    made = []

    def create_standalone_context(**kw):
        if kw.get("backend") != "egl":
            raise RuntimeError("cannot open display")
        ctx = Context("ctx%d" % len(made))
        made.append(ctx)
        world["current"] = ctx.mglo.name       # a new context is current
        return ctx

    gl = types.SimpleNamespace(Context=Context,
                               create_standalone_context=create_standalone_context)
    return gl, world


def test_an_egl_context_is_current_again_after_a_with_block():
    """`with ctx:` then a bare `ctx.program(...)` worked on macOS and Windows
    and failed on Linux with "cannot create program": glcontext's EGL exit
    left no context current. Leaving puts back the context from before."""
    gl, world = _egl_like_gl()
    ctx = oscompat.create_gl_context(gl, "linux", {})
    assert world["current"] == "ctx0"
    with ctx:
        assert world["current"] == "ctx0"
    assert world["current"] == "ctx0"
    with ctx:
        with ctx:
            pass
        assert world["current"] == "ctx0"
    assert world["current"] == "ctx0"


def test_leaving_one_egl_context_puts_back_the_other():
    gl, world = _egl_like_gl()
    a = oscompat.create_gl_context(gl, "linux", {})
    b = oscompat.create_gl_context(gl, "linux", {})
    assert world["current"] == "ctx1"
    with a:
        assert world["current"] == "ctx0"
    assert world["current"] == "ctx1"
    with b:
        with a:
            pass
        assert world["current"] == "ctx1"
    b.release()
    with a:
        pass
    assert world["current"] is None                # a released one stays gone


def test_a_real_context_still_draws_after_a_with_block():
    try:
        import moderngl
        ctx = oscompat.create_gl_context(moderngl)
    except Exception as e:                    # noqa: BLE001
        pytest.skip(f"no GL context available (CI): {e}")
    vs = "#version 330 core\nvoid main() { gl_Position = vec4(0.0); }"
    fs = "#version 330 core\nout vec4 o;\nvoid main() { o = vec4(1.0); }"
    try:
        with ctx:
            ctx.program(vertex_shader=vs, fragment_shader=fs)
        ctx.program(vertex_shader=vs, fragment_shader=fs)
    finally:
        ctx.release()


def test_no_context_at_all_is_one_plain_sentence():
    gl = FakeGL(set())
    with pytest.raises(oscompat.GLUnavailable) as e:
        oscompat.create_gl_context(gl, "linux", {})
    text = str(e.value)
    assert "did not give LightEater a graphics context" in text
    assert "cannot open display" in text and "no egl here" in text
    assert "Traceback" not in text


class _Released:
    """A FakeGL whose contexts note their release."""

    def __init__(self, renderers):
        self.renderers, self.released = dict(renderers), []

    def create_standalone_context(self, **kw):
        name = kw.get("backend", "default")
        if name not in self.renderers:
            raise RuntimeError("no %s here" % name)
        return types.SimpleNamespace(
            info={"GL_RENDERER": self.renderers[name]}, backend=name,
            release=lambda: self.released.append(name))


def test_a_refused_renderer_is_no_context():
    """GitHub's macOS machines have no GPU, and Apple Software Renderer
    draws the GL tests far too slowly to finish; CI names it in
    LIGHTEATER_REFUSE_GL and the tests skip as they do with no GL."""
    gl = _Released({"default": "Apple Software Renderer"})
    env = {oscompat.REFUSE_GL_ENV: "Apple Software Renderer"}
    with pytest.raises(oscompat.GLUnavailable) as e:
        oscompat.create_gl_context(gl, "darwin", env)
    assert "Apple Software Renderer" in str(e.value)
    assert oscompat.REFUSE_GL_ENV in str(e.value)
    assert gl.released == ["default"]
    ok, why = oscompat.gl_probe(gl, "darwin", env)
    assert ok is False and oscompat.REFUSE_GL_ENV in why


def test_refusing_one_renderer_keeps_the_others():
    env = {oscompat.REFUSE_GL_ENV: " software renderer , swiftshader"}
    gl = _Released({"default": "Apple M2 Max"})
    assert oscompat.create_gl_context(gl, "darwin", env).backend == "default"
    # on Linux a refused X11 renderer still leaves EGL to try
    gl = _Released({"default": "SwiftShader", "egl": "llvmpipe (LLVM 15)"})
    assert oscompat.create_gl_context(gl, "linux", env).backend == "egl"
    assert gl.released == ["default"]
    # unset or empty refuses nothing
    gl = _Released({"default": "Apple Software Renderer"})
    for env in ({}, {oscompat.REFUSE_GL_ENV: ""}, {oscompat.REFUSE_GL_ENV: " , "}):
        assert oscompat.create_gl_context(gl, "darwin", env).backend == "default"


def test_the_probe_answers_in_words_either_way():
    assert oscompat.gl_probe(FakeGL({"default"}), "darwin", {}) == \
        (True, "fake default")
    ok, why = oscompat.gl_probe(FakeGL(set()), "win32", {})
    assert ok is False and "graphics context" in why


def test_the_renderers_and_the_tests_ask_through_the_one_helper():
    """No module makes a context behind the fallback's back, and neither
    does a test: a test that asked moderngl directly would get the X11
    context on Linux, where the app gets EGL, and a headless Linux runner
    would skip or fail it for a reason the app never meets."""
    import dtouch
    tests = os.path.dirname(os.path.abspath(__file__))
    for root in (os.path.dirname(dtouch.__file__), tests):
        for dirpath, _dirs, files in os.walk(root):
            for name in files:
                if not name.endswith(".py") or name in ("oscompat.py",
                                                        "test_oscompat.py"):
                    continue
                with open(os.path.join(dirpath, name), encoding="utf-8") as f:
                    assert "create_standalone_context(" not in f.read(), name


def test_no_module_names_a_capture_backend_itself():
    import dtouch
    root = os.path.dirname(dtouch.__file__)
    for dirpath, _dirs, files in os.walk(root):
        for name in files:
            if not name.endswith(".py") or name == "oscompat.py":
                continue
            with open(os.path.join(dirpath, name), encoding="utf-8") as f:
                text = f.read()
            for backend in ("CAP_AVFOUNDATION", "CAP_DSHOW", "CAP_MSMF",
                            "CAP_V4L2"):
                assert backend not in text, (name, backend)


def test_gl_help_is_ascii_for_the_window():
    for platform in ("darwin", "win32", "linux"):
        for line in oscompat.gl_help(platform):
            assert line.isascii() and len(line) < 70


# ---------- pipes ----------

def _reader(conn, out):
    try:
        out.append(conn.recv_bytes())
    except (EOFError, OSError) as e:
        out.append(e)


@pytest.mark.parametrize("writer", [oscompat.PosixPipeWriter,
                                    oscompat.ThreadPipeWriter])
def test_a_message_bigger_than_the_pipe_arrives_whole(writer):
    if writer is oscompat.PosixPipeWriter and os.name != "posix":
        pytest.skip("POSIX descriptors only")
    r, w = multiprocessing.Pipe(duplex=False)
    payload = os.urandom(3 * 1024 * 1024)             # a bent frame's size
    got = []
    t = threading.Thread(target=_reader, args=(r, got), daemon=True)
    t.start()
    ok, waited = writer(w).write(payload, time.perf_counter() + 10.0)
    t.join(10)
    assert ok and got == [payload] and waited >= 0.0
    r.close(), w.close()


@pytest.mark.parametrize("writer", [oscompat.PosixPipeWriter,
                                    oscompat.ThreadPipeWriter])
def test_a_reader_that_never_reads_costs_only_the_deadline(writer):
    if writer is oscompat.PosixPipeWriter and os.name != "posix":
        pytest.skip("POSIX descriptors only")
    r, w = multiprocessing.Pipe(duplex=False)
    payload = b"x" * (3 * 1024 * 1024)                # far more than a pipe holds
    t0 = time.perf_counter()
    ok, waited = writer(w).write(payload, t0 + 0.3)
    took = time.perf_counter() - t0
    assert ok is False
    assert 0.25 <= took < 3.0                         # bounded, not forever
    assert waited > 0.2
    r.close(), w.close()                              # frees a blocked sender


def test_the_writer_follows_the_os():
    r, w = multiprocessing.Pipe(duplex=False)
    try:
        assert isinstance(oscompat.pipe_writer(w, "win32"),
                          oscompat.ThreadPipeWriter)
        if os.name == "posix":
            assert isinstance(oscompat.pipe_writer(w, "linux"),
                              oscompat.PosixPipeWriter)
    finally:
        r.close(), w.close()


def test_posix_notices_the_parent_is_gone_by_its_changed_pid():
    pids = iter([41, 41, 1])
    naps = []
    assert oscompat.wait_for_parent_exit(
        41, "linux", getppid=lambda: next(pids), sleep=naps.append) is True
    assert len(naps) == 2


def test_windows_waits_on_the_parent_process_itself():
    joined = []
    parent = types.SimpleNamespace(join=lambda: joined.append(True))
    assert oscompat.wait_for_parent_exit(
        41, "win32", parent_process=lambda: parent) is True
    assert joined == [True]


def test_windows_with_no_parent_handle_does_not_claim_the_parent_died():
    assert oscompat.wait_for_parent_exit(
        41, "win32", parent_process=lambda: None) is False


# ---------- the bend worker over the Windows writer ----------

def _double(x):
    return x * 2


def test_the_bend_worker_runs_a_job_over_the_thread_writer():
    """The worker's whole round trip (spawn, ready, job, reply, kill) with
    the writer Windows uses, on this machine."""
    from dtouch.bender_worker import ProcessWorker
    w = ProcessWorker(writer=oscompat.ThreadPipeWriter)
    try:
        end = time.time() + 60
        while not w.ready and time.time() < end:
            w.poll()
            time.sleep(0.01)
        assert w.ready
        assert w.submit(_double, b"ab" * (1024 * 1024))
        got = None
        while got is None and time.time() < end:
            got = w.poll()
            time.sleep(0.01)
        assert got == ("ok", b"ab" * (2 * 1024 * 1024))
        assert w.io_s >= 0.0
    finally:
        w.kill()
    assert w.poll() == ("dead", None)
