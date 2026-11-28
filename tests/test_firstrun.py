"""The first minutes of the installed app (dtouch.firstrun, dtouch.app).

No window, camera or microphone is opened here: the window calls are
stand-ins, the camera is a fake, and the cards are checked as pictures and
as the words they draw.
"""
import io
import os
import sys
import types

import cv2
import numpy as np
import pytest

from dtouch import app, camera, consent, firstrun, oscompat
from dtouch import shell as shell_mod
from dtouch.consent import NotAllowed
from dtouch.modes.dithergirl import DitherGirlMode
from dtouch.shell import CameraSource, Host

RES = (640, 360)


class FakeCap:
    def __init__(self):
        self.released = False

    def read(self):
        return True, np.full((36, 64, 3), 90, np.uint8)

    def release(self):
        self.released = True


def _paths(tmp_path):
    return dict(presets_path=str(tmp_path / "presets.json"),
                state_path=str(tmp_path / "state.json"))


def _words(monkeypatch):
    """Every string drawn through the card helper from here on."""
    seen = []
    real = firstrun.put_outlined
    monkeypatch.setattr(firstrun, "put_outlined",
                        lambda img, text, *a, **k:
                        seen.append(text) or real(img, text, *a, **k))
    return seen


def _patch_gui(monkeypatch, keys=(), shown=None):
    seq = list(keys)
    monkeypatch.setattr(cv2, "namedWindow", lambda *a, **k: None)
    monkeypatch.setattr(cv2, "setMouseCallback", lambda *a, **k: None)
    monkeypatch.setattr(cv2, "imshow",
                        (lambda win, img: shown.append(img.copy()))
                        if shown is not None else (lambda *a: None))
    monkeypatch.setattr(cv2, "waitKey", lambda ms=0: seq.pop(0) if seq else 255)
    monkeypatch.setattr(cv2, "getWindowProperty", lambda *a: 1.0)
    monkeypatch.setattr(cv2, "destroyAllWindows", lambda: None)


# ---------- the camera card: one message per reason ----------

@pytest.mark.parametrize("state, must", [
    ("consent", ["The camera is off.", "Press C to turn it on."]),
    ("asking", ["asking if LightEater may use the camera", "Choose Allow"]),
    ("denied", ["not allowed to use the camera",
                "System Settings > Privacy & Security > Camera"]),
    ("missing", ["Looking for a camera", "Plug one in"]),
])
def test_the_card_says_why_there_is_no_picture(state, must):
    headline, lines = firstrun.camera_card(state, platform="darwin")
    text = " ".join([headline] + lines)
    for words in must:
        assert words in text
    assert text.isascii() and "Traceback" not in text
    assert "!" not in text


def test_a_denied_camera_points_at_the_right_settings_per_os():
    win = " ".join(firstrun.camera_card("denied", platform="win32")[1])
    lin = " ".join(firstrun.camera_card("denied", platform="linux")[1])
    assert "Settings > Privacy & security > Camera" in win
    assert "video" in lin


def test_a_camera_switched_off_outright_says_so():
    headline, lines = firstrun.camera_card(
        "off", "LIGHTEATER_ALLOW_CAMERA=0: the camera is switched off here")
    assert "switched off" in headline
    assert "LIGHTEATER_ALLOW_CAMERA=0" in lines[0]


def test_the_cards_fit_the_window_at_every_size(monkeypatch):
    """Nothing runs off the edge: each line is shrunk to the title-safe
    width, at the smallest window and the largest."""
    for w, h in ((640, 360), (960, 540), (1920, 1080)):
        for state in ("consent", "asking", "denied", "missing"):
            for platform in ("darwin", "win32", "linux"):
                img = np.zeros((h, w, 3), np.uint8)
                headline, lines = firstrun.camera_card(state, platform=platform)
                firstrun.draw_card(img, headline, lines)
                assert img.any()
                edge = int(w * 0.02)
                assert not img[:, w - edge:].any(), (w, state, platform)


# ---------- the camera source: off until a person asks ----------

def test_with_no_consent_a_window_launch_waits_instead_of_refusing(monkeypatch):
    opened = []

    def open_camera(device, person=False):
        consent.require_camera(person=person)
        opened.append(person)
        return FakeCap(), "FaceTime HD"
    monkeypatch.setattr(shell_mod, "open_camera", open_camera)

    src = CameraSource("builtin", ask=True)
    assert src.state == "consent" and src.cap is None and src.error is None
    for _ in range(5):
        assert src.read() == (False, None)
    assert opened == []                    # waiting is not retrying

    assert src.grant() is True             # the person pressed C
    assert opened == [True] and src.state == "open"
    assert src.name == "FaceTime HD"
    ok, frame = src.read()
    assert ok and frame is not None
    assert src.grant() is False            # nothing left to grant


def test_without_ask_a_refusal_still_ends_the_launch(monkeypatch):
    def refuse(device):
        raise NotAllowed("nobody asked")
    monkeypatch.setattr(shell_mod, "open_camera", refuse)
    with pytest.raises(NotAllowed):
        CameraSource("builtin")


def test_the_hard_no_is_not_lifted_by_a_key(monkeypatch):
    monkeypatch.setenv("LIGHTEATER_ALLOW_CAMERA", "0")
    opened = []

    def open_camera(device, person=False):
        consent.require_camera(person=person)
        opened.append(person)
        return FakeCap(), "cam"
    monkeypatch.setattr(shell_mod, "open_camera", open_camera)
    src = CameraSource("builtin", ask=True)
    assert src.state == "off" and "LIGHTEATER_ALLOW_CAMERA=0" in src.why
    assert src.grant() is False and opened == []
    with pytest.raises(NotAllowed):
        consent.require_camera(person=True)


def test_a_persons_key_is_consent_and_nothing_else_is(monkeypatch):
    consent.require_camera(person=True)                # no terminal, no env
    with pytest.raises(NotAllowed):
        consent.require_camera()


def test_the_system_prompt_and_a_system_no_are_states_not_failures(monkeypatch):
    clock = [0.0]
    answers = [camera.CameraBlocked("asking", "the system is asking"),
               camera.CameraBlocked("denied", "not allowed"),
               None]

    def open_camera(device):
        answer = answers.pop(0)
        if answer is not None:
            raise answer
        return FakeCap(), "FaceTime HD"
    monkeypatch.setattr(shell_mod, "open_camera", open_camera)
    src = CameraSource("builtin", now=lambda: clock[0])
    assert src.state == "asking"
    clock[0] += CameraSource.RETRY_S
    assert src.read() == (False, None) and src.state == "denied"
    clock[0] += CameraSource.RETRY_S
    ok, _frame = src.read()                             # the person said yes
    assert ok and src.state == "open"


def test_open_camera_asks_the_system_before_cv2(monkeypatch):
    """macOS has never been asked: the prompt is raised, cv2 is not handed
    the camera, and the caller hears 'asking'. Refused: 'denied'."""
    monkeypatch.setenv("LIGHTEATER_ALLOW_CAMERA", "1")
    touched, asked = [], []
    monkeypatch.setattr(camera, "list_cameras", lambda: [])
    monkeypatch.setattr(oscompat, "open_capture",
                        lambda idx: touched.append(idx) or (FakeCap(), "x"))
    monkeypatch.setattr(oscompat, "request_camera_permission",
                        lambda: asked.append(1) or True)

    monkeypatch.setattr(oscompat, "camera_permission", lambda: "undetermined")
    with pytest.raises(camera.CameraBlocked) as e:
        camera.open_camera(0)
    assert e.value.state == "asking" and asked == [1] and touched == []

    monkeypatch.setattr(oscompat, "camera_permission", lambda: "denied")
    with pytest.raises(camera.CameraBlocked) as e:
        camera.open_camera(0)
    assert e.value.state == "denied" and touched == []

    for status in ("authorized", "unknown"):
        monkeypatch.setattr(oscompat, "camera_permission", lambda s=status: s)
        cap, name = camera.open_camera(0)
        assert name == "index 0"
    assert touched == [0, 0] and asked == [1]


def test_a_camera_no_backend_opens_is_an_error_in_words(monkeypatch):
    monkeypatch.setenv("LIGHTEATER_ALLOW_CAMERA", "1")
    monkeypatch.setattr(camera, "list_cameras", lambda: [])
    monkeypatch.setattr(oscompat, "camera_permission", lambda: "unknown")
    monkeypatch.setattr(oscompat, "open_capture", lambda idx: (None, None))
    with pytest.raises(RuntimeError) as e:
        camera.open_camera(1)
    assert "could not open camera" in str(e.value)


# ---------- the window: C turns the camera on ----------

def test_a_window_with_no_consent_shows_the_card_and_c_starts_the_show(
        tmp_path, monkeypatch):
    """The installed app's first launch, end to end with a stand-in window:
    the card, the key, then pictures."""
    opened = []

    def open_camera(device, person=False):
        consent.require_camera(person=person)
        opened.append(person)
        return FakeCap(), "FaceTime HD"
    monkeypatch.setattr(shell_mod, "open_camera", open_camera)
    shown, words = [], _words(monkeypatch)
    _patch_gui(monkeypatch, keys=[255, 255, ord("c"), 255, 255, ord("q"),
                                  ord("q")], shown=shown)

    host = Host(DitherGirlMode(), source=None, res=RES, show=True, preset=None,
                camera_ask=True, **_paths(tmp_path))
    count, out = host.run()                            # must not raise

    assert "The camera is off." in words and "Press C to turn it on." in words
    assert opened == [True]                            # opened by the key only
    assert count >= 1 and out is not None              # pictures followed
    assert host.cam_name == "FaceTime HD"
    # the card itself: dark, with type on it
    assert float(shown[0].mean()) < 20 and shown[0].max() > 0


def test_c_goes_to_the_mode_when_the_card_is_not_asking(tmp_path, monkeypatch):
    def busy(device):
        raise RuntimeError("could not open camera")
    monkeypatch.setattr(shell_mod, "open_camera", busy)
    host = Host(DitherGirlMode(), source=None, res=RES, show=False,
                preset=None, **_paths(tmp_path))
    host._source = CameraSource("builtin")
    routed = []
    host._route_key = routed.append
    assert host._waiting_key(ord("c")) is False
    assert routed == [ord("c")]


def test_a_launch_with_no_window_never_asks(tmp_path):
    host = Host(DitherGirlMode(), res=RES, show=False, camera_ask=True,
                **_paths(tmp_path))
    assert host.camera_ask is False        # nobody is there to press the key


def test_a_microphone_that_will_not_open_says_where_the_switch_is(
        tmp_path, monkeypatch):
    class DeadMic:
        available = False

        def start(self):
            return False

        def stop(self):
            pass

    class Src:
        name = "synthetic"

        def read(self):
            return True, np.full((36, 64, 3), 90, np.uint8)

    monkeypatch.setattr(shell_mod, "LiveMic", DeadMic)
    monkeypatch.setenv("LIGHTEATER_ALLOW_MIC", "1")
    host = Host(DitherGirlMode(), source=Src(), res=RES, show=False,
                preset=None, max_frames=1, **_paths(tmp_path))
    host.run()
    host._open_mic()
    hints = [t.text for t in host.hud.toasts._hints]
    assert any("Microphone" in h or "sound settings" in h for h in hints)


# ---------- notices: the launch that cannot start ----------

def test_no_graphics_is_a_notice_in_plain_words():
    headline, lines = firstrun.gl_notice(
        "default: cannot open display", platform="linux",
        log_path="/tmp/x/lighteater.log")
    text = " ".join([headline] + lines)
    assert "cannot draw on this computer" in headline
    assert "OpenGL 3.3" in text and "Mesa" in text
    assert "/tmp/x/lighteater.log" in text
    assert "Traceback" not in text and "cannot open display" not in text
    win = " ".join(firstrun.gl_notice(platform="win32")[1])
    assert "driver" in win


def test_a_notice_is_ink_on_the_dark_ground():
    img = firstrun.notice_image(*firstrun.gl_notice(platform="darwin"))
    assert img.shape == (540, 960, 3)
    assert tuple(img[5, 5]) == firstrun.BACKGROUND
    assert img.max() > 200                              # the type
    assert float(img.mean()) < 40                       # mostly ground


def test_show_notice_waits_for_a_key_and_closes(monkeypatch):
    calls = []
    keys = [255, 255, 32]
    fake = types.SimpleNamespace(
        WINDOW_AUTOSIZE=1, WND_PROP_VISIBLE=4,
        namedWindow=lambda *a: calls.append("open"),
        imshow=lambda win, img: calls.append("draw"),
        waitKey=lambda ms=0: keys.pop(0) if keys else 255,
        getWindowProperty=lambda *a: 1.0,
        destroyAllWindows=lambda: calls.append("close"))
    assert firstrun.show_notice("h", ["l"], cv2=fake) is True
    assert calls == ["open", "draw", "draw", "draw", "close"]


def test_show_notice_closes_with_the_close_box_or_a_timeout():
    def fake(visible):
        return types.SimpleNamespace(
            WINDOW_AUTOSIZE=1, WND_PROP_VISIBLE=4,
            namedWindow=lambda *a: None, imshow=lambda *a: None,
            waitKey=lambda ms=0: 255,
            getWindowProperty=lambda *a: visible,
            destroyAllWindows=lambda: None)
    assert firstrun.show_notice("h", [], cv2=fake(0.0)) is True
    ticks = iter(range(100))
    assert firstrun.show_notice("h", [], cv2=fake(1.0), timeout_s=3,
                                clock=lambda: next(ticks)) is True


def test_a_computer_that_cannot_open_a_window_does_not_raise():
    def boom(*a):
        raise RuntimeError("could not connect to display")
    fake = types.SimpleNamespace(WINDOW_AUTOSIZE=1, namedWindow=boom)
    assert firstrun.show_notice("h", [], cv2=fake) is False


# ---------- the app's front door ----------

def test_a_double_click_checks_graphics_then_opens_the_window():
    ran = []
    code = app.desktop_launch(
        show_notice=lambda *a: ran.append(("notice",) + a),
        run=lambda argv, desktop: ran.append((argv, desktop)) or 0,
        probe=lambda: (True, "Apple M2"), screen=(1512, 944))
    assert code == 0
    assert ran == [(["--res", "1280x720", "--gui"], True)]


def test_no_graphics_shows_the_notice_and_does_not_start(capsys):
    shown, ran = [], []
    code = app.desktop_launch(
        log="/tmp/l.log", show_notice=lambda h, lines: shown.append((h, lines)),
        run=lambda *a, **k: ran.append(1) or 0,
        probe=lambda: (False, "default: cannot open display"))
    assert code == app.EXIT_NO_GRAPHICS and ran == []
    assert "cannot draw on this computer" in shown[0][0]
    assert "cannot open display" in capsys.readouterr().out   # the log's copy


def test_a_crash_is_a_sentence_for_the_person_and_a_traceback_in_the_log(
        capsys):
    shown = []

    def crash(argv, desktop):
        raise ValueError("a bug nobody planned for")
    code = app.desktop_launch(
        log="/tmp/l.log", show_notice=lambda h, lines: shown.append((h, lines)),
        run=crash, probe=lambda: (True, "ok"), screen=None)
    assert code == 1
    headline, lines = shown[0]
    said = " ".join([headline] + lines)
    assert "ran into a problem" in said and "/tmp/l.log" in said
    assert "ValueError" not in said and "Traceback" not in said
    assert "ValueError: a bug nobody planned for" in capsys.readouterr().err


@pytest.mark.parametrize("screen, res", [
    (None, "1280x720"),
    ((1512, 944), "1280x720"),          # a 14 inch laptop
    ((1920, 1055), "1280x720"),         # 1080p has no room for the title bar
    ((2560, 1415), "1920x1080"),
    ((1280, 720), "960x540"),
    ((1024, 768), "960x540"),
])
def test_the_window_is_sized_to_fit_the_screen(screen, res):
    assert app.pick_res(screen) == res


def test_the_system_process_number_is_not_a_launch_word():
    assert app.launch_args(["-psn_0_12345"]) == []
    assert app.launch_args(["--smoke"]) == ["--smoke"]


def test_words_after_the_app_name_are_the_lighteater_command(monkeypatch):
    seen = []
    from dtouch import cli
    monkeypatch.setattr(cli, "main", lambda argv: seen.append(argv) or 7)
    assert app.main(["status", "--json"]) == 7
    assert seen == [["status", "--json"]]


def test_the_log_takes_stdout_and_starts_again_when_it_grows(tmp_path,
                                                              monkeypatch):
    log = tmp_path / "lighteater.log"
    log.write_text("x" * 200)
    monkeypatch.setattr(sys, "stdout", io.StringIO())
    monkeypatch.setattr(sys, "stderr", io.StringIO())
    path = app.start_log(str(log), max_bytes=100, now=0)
    try:
        print("hello from the app")
        sys.stdout.flush()
    finally:
        sys.stdout.close()
    assert path == str(log)
    text = log.read_text()
    assert text.startswith("---- LightEater ") and "hello from the app" in text
    assert (tmp_path / "lighteater.log.1").read_text() == "x" * 200


def test_the_log_lives_in_the_user_data_folder():
    from dtouch import paths
    assert app.log_file_path() == os.path.join(paths.data_dir(),
                                               "lighteater.log")


def test_a_windowed_app_with_no_stdout_needs_the_log(monkeypatch):
    assert app.needs_log() is False
    monkeypatch.setattr(sys, "stdout", None)
    assert app.needs_log() is True


def test_the_version_is_the_projects():
    import re
    here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    with open(os.path.join(here, "pyproject.toml"), encoding="utf-8") as f:
        want = re.search(r'(?m)^version\s*=\s*"([^"]+)"', f.read()).group(1)
    assert app.version() == want


def test_run_instrument_asks_for_the_camera_only_on_a_desktop_launch(
        tmp_path, monkeypatch):
    from dtouch import cli
    made = []

    class FakeHost:
        def __init__(self, mode, **kw):
            made.append(kw)

        def run(self):
            return 0, None
    deps = types.SimpleNamespace(
        Host=FakeHost, DitherGirlMode=lambda **k: "dither",
        resolve_preset=lambda name, boot, path: (boot, name),
        list_cameras=lambda: [])
    argv = ["--mode", "dithergirl", "--no-control", "--res", "320x180"]
    assert cli.run_instrument(argv, deps=deps, desktop=True) == 0
    assert cli.run_instrument(argv, deps=deps) == 0
    assert cli.run_instrument(argv + ["--source", "synthetic"], deps=deps,
                              desktop=True) == 0
    assert [kw.get("camera_ask", False) for kw in made] == [True, False, False]


def test_no_graphics_at_boot_is_one_sentence_from_the_command(tmp_path,
                                                              capsys):
    from dtouch import cli

    class NoGL:
        def __init__(self, mode, **kw):
            pass

        def run(self):
            raise oscompat.GLUnavailable(
                "this computer did not give LightEater a graphics context")
    deps = types.SimpleNamespace(
        Host=NoGL, DitherGirlMode=lambda **k: "dither",
        resolve_preset=lambda name, boot, path: (boot, name))
    code = cli.run_instrument(
        ["--mode", "dithergirl", "--no-control", "--headless", "--source",
         "synthetic", "--res", "320x180"], deps=deps)
    err = capsys.readouterr().err
    assert code == 3
    assert "did not give LightEater a graphics context" in err
    assert "Traceback" not in err
