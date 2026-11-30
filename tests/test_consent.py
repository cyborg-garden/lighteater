"""Camera and microphone consent (dtouch.consent).

Nothing here opens a device: the check is asked with made-up environments
and stand-in terminals, and the one call into `open_camera` is expected to
refuse before it touches cv2.
"""
import pytest

from dtouch import camera, consent
from dtouch.consent import NotAllowed, camera_allowed, mic_allowed


class _Tty:
    def __init__(self, tty):
        self._tty = tty

    def isatty(self):
        return self._tty


def test_a_terminal_is_consent():
    ok, why = camera_allowed(environ={}, stdin=_Tty(True))
    assert ok and "terminal" in why


def test_no_terminal_and_no_flag_is_a_no_that_says_how():
    ok, why = camera_allowed(environ={}, stdin=_Tty(False))
    assert not ok
    assert "LIGHTEATER_ALLOW_CAMERA=1" in why and "terminal" in why


def test_the_flag_allows_without_a_terminal():
    assert camera_allowed({"LIGHTEATER_ALLOW_CAMERA": "1"}, _Tty(False))[0]


def test_zero_is_a_hard_no_even_in_a_terminal():
    ok, why = camera_allowed({"LIGHTEATER_ALLOW_CAMERA": "0"}, _Tty(True))
    assert not ok and "=0" in why


def test_under_pytest_only_the_explicit_flag_counts():
    env = {"PYTEST_CURRENT_TEST": "x"}
    assert not camera_allowed(env, _Tty(True))[0]
    env["LIGHTEATER_ALLOW_CAMERA"] = "1"
    assert camera_allowed(env, _Tty(True))[0]


def test_the_microphone_has_its_own_flag():
    assert not mic_allowed({"LIGHTEATER_ALLOW_CAMERA": "1"}, _Tty(False))[0]
    assert mic_allowed({"LIGHTEATER_ALLOW_MIC": "1"}, _Tty(False))[0]
    assert not mic_allowed({"LIGHTEATER_ALLOW_MIC": "0"}, _Tty(True))[0]


def test_a_stdin_that_is_gone_is_not_a_terminal():
    class Closed:
        def isatty(self):
            raise ValueError("I/O operation on closed file")
    assert not camera_allowed({}, Closed())[0]


def test_open_camera_refuses_before_it_touches_a_device(monkeypatch):
    """The check sits where the camera is opened, so every caller gets it."""
    touched = []
    monkeypatch.setattr(camera, "list_cameras",
                        lambda: touched.append("list") or [])
    monkeypatch.setattr(camera.cv2, "VideoCapture",
                        lambda *a, **k: touched.append("open"))
    with pytest.raises(NotAllowed) as e:
        camera.open_camera("builtin")
    assert touched == []
    assert "will not open the camera unasked" in str(e.value)
    assert "--source" in str(e.value)


def test_the_camera_source_passes_a_refusal_straight_up(monkeypatch):
    """A refusal is not a camera that failed to open: no waiting card, no
    retry every second."""
    from dtouch import shell

    def refuse(device):
        raise NotAllowed("nobody asked")
    monkeypatch.setattr(shell, "open_camera", refuse)
    with pytest.raises(NotAllowed):
        shell.CameraSource("builtin")


def test_the_env_names_are_the_documented_ones():
    assert consent.CAMERA_ENV == "LIGHTEATER_ALLOW_CAMERA"
    assert consent.MIC_ENV == "LIGHTEATER_ALLOW_MIC"


def test_the_old_webcam_source_asks_too(monkeypatch):
    from dtouch import sources
    opened = []
    monkeypatch.setattr(sources.cv2, "VideoCapture",
                        lambda *a, **k: opened.append(a))
    with pytest.raises(NotAllowed):
        sources.VideoSource(0, 8, 8)
    assert opened == []
