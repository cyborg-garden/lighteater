"""dtouch.hands_track: the worker thread, and what happens with no model.

The detector here is always a fake. The thread is real: these tests are
about who waits for whom. A detector that never answers must cost the
caller nothing, and a missing dependency or model must end in a plain
sentence, never a download and never a traceback.
"""
import hashlib
import io
import os
import subprocess
import sys
import threading
import time

import numpy as np
import pytest

from dtouch import hands_model as M
from dtouch import hands_track as T
from hand_fixture import hand_points


class FakeDetector:
    """Returns one scripted hand. `gate`, when given, blocks every call
    until it is set (5 s at most, so a broken test fails instead of
    hanging)."""

    def __init__(self, gate=None, fail=None):
        self.gate, self.fail = gate, fail
        self.frames = []
        self.closed = False

    def detect(self, bgr, t):
        self.frames.append((bgr, t))
        if self.gate is not None:
            self.gate.wait(5.0)
        if self.fail is not None:
            raise self.fail
        return [hand_points(0.3, 0.5)]

    def close(self):
        self.closed = True


def _frame(w=1920, h=1080, fill=40):
    return np.full((h, w, 3), fill, np.uint8)


def _wait(pred, timeout=3.0):
    end = time.perf_counter() + timeout
    while time.perf_counter() < end:
        if pred():
            return True
        time.sleep(0.002)
    return False


def _started(det, **kw):
    tr = T.Tracker(lambda: det, **kw)
    tr.start()
    assert _wait(lambda: tr.ready), "the worker never came up"
    return tr


# ----- who waits for whom ------------------------------------------------------

def test_a_detector_that_never_answers_costs_the_caller_nothing():
    """Brief acceptance 2, the structural half: tracking runs off the render
    thread. The detector is stuck; 200 offers still return at once."""
    gate = threading.Event()
    det = FakeDetector(gate=gate)
    tr = _started(det)
    try:
        frame = _frame()
        worst, t0 = 0.0, time.perf_counter()
        for i in range(200):
            a = time.perf_counter()
            tr.offer(frame, i / 60.0)
            tr.poll()
            worst = max(worst, time.perf_counter() - a)
        total = time.perf_counter() - t0
        assert total < 1.0, "200 offers took %.2f s against a stuck detector" % total
        assert worst < 0.25
        assert _wait(lambda: det.frames)
        time.sleep(0.05)
        assert len(det.frames) == 1          # the stuck call, nothing queued
    finally:
        gate.set()
        tr.stop(wait=2.0)


def test_stop_does_not_wait_for_a_detection_in_flight():
    gate = threading.Event()
    det = FakeDetector(gate=gate)
    tr = _started(det)
    tr.offer(_frame(), 0.0)
    assert _wait(lambda: det.frames)
    a = time.perf_counter()
    tr.stop()
    assert time.perf_counter() - a < 0.25
    gate.set()
    assert _wait(lambda: not tr.alive)
    assert det.closed


def test_a_result_is_stamped_with_the_time_its_frame_was_taken():
    det = FakeDetector()
    tr = _started(det)
    try:
        assert tr.offer(_frame(), 12.5)
        got = []
        assert _wait(lambda: got.extend(tr.poll()) or got)
        t, dets = got[0]
        assert t == 12.5
        assert len(dets) == 1 and np.asarray(dets[0]).shape == (21, 2)
        assert tr.poll() == []               # drained
    finally:
        tr.stop(wait=2.0)


def test_frames_offered_while_busy_are_dropped_not_queued():
    gate = threading.Event()
    det = FakeDetector(gate=gate)
    tr = _started(det)
    try:
        assert tr.offer(_frame(fill=1), 0.0)
        assert _wait(lambda: det.frames)
        refused = [tr.offer(_frame(fill=2 + i), 1.0 + i) for i in range(20)]
        assert not any(refused)
        gate.set()
        assert _wait(lambda: tr.poll())
        time.sleep(0.05)
        assert len(det.frames) == 1, "a frame offered while busy ran later"
    finally:
        gate.set()
        tr.stop(wait=2.0)


def test_the_rate_is_capped():
    det = FakeDetector()
    tr = _started(det, rate_hz=20.0)
    try:
        taken = 0
        for i in range(600):                 # 600 frames across one second
            done = tr.detections
            if tr.offer(_frame(64, 36), i / 600.0):
                taken += 1
                assert _wait(lambda: tr.detections > done)
        assert 15 <= taken <= 21
    finally:
        tr.stop(wait=2.0)


def test_the_worker_gets_a_small_copy_of_the_frame():
    det = FakeDetector()
    tr = _started(det)
    try:
        frame = _frame(1920, 1080, fill=40)
        assert tr.offer(frame, 0.0)
        frame[:] = 200                       # the caller reuses its buffer
        assert _wait(lambda: det.frames)
        small, _t = det.frames[0]
        assert max(small.shape[:2]) == T.FRAME_PX
        assert small.shape[1] / small.shape[0] == pytest.approx(16 / 9, rel=0.02)
        assert int(small.max()) == 40, "the worker saw the caller's later write"
    finally:
        tr.stop(wait=2.0)


def test_the_detector_is_built_and_run_on_the_worker_thread():
    where = {}

    class Det(FakeDetector):
        def detect(self, bgr, t):
            where["detect"] = threading.current_thread()
            return FakeDetector.detect(self, bgr, t)

    def make():
        where["build"] = threading.current_thread()
        return Det()

    tr = T.Tracker(make)
    tr.start()
    try:
        assert _wait(lambda: tr.ready)
        assert tr.offer(_frame(), 0.0)
        assert _wait(lambda: tr.poll())
    finally:
        tr.stop(wait=2.0)
    me = threading.current_thread()
    assert where["build"] is not me and where["detect"] is where["build"]
    assert where["build"].daemon


# ----- failure is a sentence -----------------------------------------------------

def test_a_detector_that_cannot_be_built_says_why_and_stops():
    def make():
        raise T.HandsUnavailable("hand model missing")

    tr = T.Tracker(make)
    tr.start()
    assert _wait(lambda: tr.error is not None)
    assert tr.error == "hand model missing"
    assert not tr.ready
    assert tr.offer(_frame(), 0.0) is False
    assert tr.poll() == []
    assert _wait(lambda: not tr.alive)


def test_a_detector_that_breaks_mid_show_says_so_and_stops():
    det = FakeDetector(fail=RuntimeError("graph died"))
    tr = _started(det)
    assert tr.offer(_frame(), 0.0)
    assert _wait(lambda: tr.error is not None)
    assert "graph died" in tr.error
    assert tr.offer(_frame(), 1.0) is False
    assert _wait(lambda: not tr.alive)
    assert det.closed


def test_a_tracker_that_was_never_started_refuses_quietly():
    tr = T.Tracker(lambda: FakeDetector())
    assert tr.offer(_frame(), 0.0) is False
    assert tr.poll() == []
    tr.stop()


# ----- no mediapipe, no model ------------------------------------------------------

def _no_downloads(monkeypatch):
    """Any attempt to reach the network fails the test."""
    import urllib.request

    def boom(*a, **k):
        raise AssertionError("the runtime tried to download something")

    monkeypatch.setattr(urllib.request, "urlopen", boom)
    monkeypatch.setattr(urllib.request, "urlretrieve", boom)


def test_without_mediapipe_availability_names_the_extra(monkeypatch):
    _no_downloads(monkeypatch)
    monkeypatch.setattr(T, "_has_mediapipe", lambda: False)
    why = T.availability()
    assert why is not None and "[person]" in why


def test_without_the_model_availability_names_the_fetch_command(
        monkeypatch, tmp_path):
    _no_downloads(monkeypatch)
    monkeypatch.setattr(T, "_has_mediapipe", lambda: True)
    missing = tmp_path / "nope" / "hand_landmarker.task"
    monkeypatch.setenv(T.MODEL_ENV, str(missing))
    why = T.availability()
    assert why is not None and "python -m dtouch.hands_model" in why
    assert not missing.exists() and not missing.parent.exists()


def test_with_both_present_availability_is_none(monkeypatch, tmp_path):
    monkeypatch.setattr(T, "_has_mediapipe", lambda: True)
    model = tmp_path / "hand_landmarker.task"
    model.write_bytes(b"x")
    monkeypatch.setenv(T.MODEL_ENV, str(model))
    assert T.availability() is None


def test_the_model_path_is_the_assets_copy_when_there_is_one(monkeypatch):
    monkeypatch.delenv(T.MODEL_ENV, raising=False)
    shipped = os.path.join(os.path.dirname(T.__file__), "assets",
                           "hand_landmarker.task")
    real_isfile = os.path.isfile
    monkeypatch.setattr(T.os.path, "isfile",
                        lambda p: p == shipped or real_isfile(p))
    assert T.model_path() == shipped


def test_with_no_assets_copy_the_model_goes_to_the_user_data_folder(
        monkeypatch, tmp_path):
    """The package folder is read-only inside an installed app, so a model
    that does not ship is fetched to models/ in the user data folder."""
    from dtouch import paths
    monkeypatch.delenv(T.MODEL_ENV, raising=False)
    shipped = os.path.join(os.path.dirname(T.__file__), "assets",
                           "hand_landmarker.task")
    real_isfile = os.path.isfile
    monkeypatch.setattr(T.os.path, "isfile",
                        lambda p: p != shipped and real_isfile(p))
    monkeypatch.setattr(paths, "models_dir", lambda: str(tmp_path / "models"))
    assert T.model_path() == str(tmp_path / "models" / "hand_landmarker.task")


def test_the_fetch_command_is_the_apps_own_inside_the_app(monkeypatch):
    import sys
    assert T.fetch_command() == T.FETCH_COMMAND
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    # the app's folder in this computer's own path form (backslashes on
    # Windows, where lighteater-cli.exe sits beside LightEater.exe)
    folder = os.path.join(os.sep + "Apps", "LightEater.app", "Contents", "MacOS")
    monkeypatch.setattr(sys, "executable", os.path.join(folder, "LightEater"))
    cmd = T.fetch_command()
    assert cmd == '"%s" hands-model' % os.path.join(folder, "lighteater-cli")
    if os.sep == "/":
        assert cmd == ('"/Apps/LightEater.app/Contents/MacOS/lighteater-cli" '
                       'hands-model')
    assert cmd in T.no_model()


def test_lighteater_hands_model_is_the_fetch_command(capsys, monkeypatch,
                                                     tmp_path):
    from dtouch import cli
    monkeypatch.setenv(T.MODEL_ENV, str(tmp_path / "hand_landmarker.task"))
    assert cli.main(["hands-model", "--where"]) == 0
    assert capsys.readouterr().out.strip() == str(
        tmp_path / "hand_landmarker.task")


def test_git_ignores_the_downloaded_model():
    root = os.path.dirname(os.path.dirname(T.__file__))
    with open(os.path.join(root, ".gitignore"), encoding="utf-8") as fh:
        assert "dtouch/assets/*.task" in fh.read().split()


def test_asking_about_availability_imports_nothing_heavy():
    """The render loop calls availability() when Hands is switched on; it
    must not pull mediapipe in (that import is the worker's to pay)."""
    root = os.path.dirname(os.path.dirname(T.__file__))
    code = ("import sys; import dtouch.hands_track as T; T.availability(); "
            "print('mediapipe' in sys.modules, T.__file__)")
    out = subprocess.run([sys.executable, "-c", code], cwd=root,
                         capture_output=True, text=True, timeout=120)
    assert out.returncode == 0, out.stderr
    loaded, path = out.stdout.split()[:2]
    assert loaded == "False"
    assert os.path.samefile(path, T.__file__)


def test_the_real_detector_refuses_a_missing_model_without_fetching(
        monkeypatch, tmp_path):
    _no_downloads(monkeypatch)
    missing = tmp_path / "hand_landmarker.task"
    with pytest.raises(T.HandsUnavailable) as e:
        T.MediaPipeDetector(str(missing))
    assert "python -m dtouch.hands_model" in str(e.value)
    assert not missing.exists()


def test_the_real_detector_without_mediapipe_is_unavailable_not_a_crash(
        monkeypatch, tmp_path):
    _no_downloads(monkeypatch)
    model = tmp_path / "hand_landmarker.task"
    model.write_bytes(b"x")
    monkeypatch.setitem(sys.modules, "mediapipe", None)   # import raises
    with pytest.raises(T.HandsUnavailable) as e:
        T.MediaPipeDetector(str(model))
    assert "[person]" in str(e.value)


def test_a_missing_system_library_is_named_not_blamed_on_the_model(
        monkeypatch, tmp_path):
    """MediaPipe's library loads OpenGL ES from the system on Linux. On a
    machine without it (Ubuntu with no libgles2) the old sentence said the
    model would not load and sent the person to fetch it again."""
    pytest.importorskip("mediapipe.tasks.python.vision")
    from mediapipe.tasks.python import vision
    _no_downloads(monkeypatch)
    model = tmp_path / "hand_landmarker.task"
    model.write_bytes(b"x")

    def no_gles(*a, **k):
        try:
            raise OSError("libGLESv2.so.2: cannot open shared object file: "
                          "No such file or directory")
        except OSError as e:
            raise RuntimeError("could not load the MediaPipe library") from e
    monkeypatch.setattr(vision.HandLandmarker, "create_from_options", no_gles)
    with pytest.raises(T.HandsUnavailable) as e:
        T.MediaPipeDetector(str(model))
    said = str(e.value)
    assert "libGLESv2.so.2" in said and "libgles2" in said
    assert "hands-model" not in said and "dtouch.hands_model" not in said


def test_the_runtime_modules_hold_no_way_to_download():
    """The fetch lives in dtouch.hands_model and nowhere else. The modules
    the show imports do not import it and name no network library."""
    root = os.path.dirname(T.__file__)
    names = sorted(n for n in os.listdir(root)
                   if n.startswith("hands") and n.endswith(".py")
                   and n != "hands_model.py")
    assert "hands.py" in names and "hands_track.py" in names
    for name in names:
        with open(os.path.join(root, name), encoding="utf-8") as fh:
            src = fh.read()
        for word in ("urllib", "urlretrieve", "urlopen", "http.client",
                     "socket"):
            assert word not in src, "%s mentions %s" % (name, word)
        for line in src.splitlines():
            assert not ("import" in line and "hands_model" in line), (
                "%s imports the fetch module: %s" % (name, line.strip()))


# ----- the explicit fetch ------------------------------------------------------------

class _Resp(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *a):
        self.close()


def test_fetch_writes_the_model_when_the_hash_matches(tmp_path):
    body = b"a hand model, honest"
    dest = tmp_path / "assets" / "hand_landmarker.task"
    out = M.fetch(str(dest), sha256=hashlib.sha256(body).hexdigest(),
                  opener=lambda url: _Resp(body))
    assert out == str(dest) and dest.read_bytes() == body


def test_fetch_refuses_a_file_with_the_wrong_hash(tmp_path):
    dest = tmp_path / "hand_landmarker.task"
    with pytest.raises(M.FetchError) as e:
        M.fetch(str(dest), sha256="0" * 64,
                opener=lambda url: _Resp(b"something else"))
    assert "sha256" in str(e.value)
    assert not dest.exists()
    assert list(tmp_path.iterdir()) == [], "a partial download was left behind"


def test_fetch_asks_for_the_pinned_url(tmp_path):
    seen = []
    body = b"x"

    def opener(url):
        seen.append(url)
        return _Resp(body)

    M.fetch(str(tmp_path / "m.task"), sha256=hashlib.sha256(body).hexdigest(),
            opener=opener)
    assert seen == [M.MODEL_URL]
    assert M.MODEL_URL.startswith("https://storage.googleapis.com/mediapipe-models/")
    assert len(M.MODEL_SHA256) == 64


def test_where_prints_the_path_and_downloads_nothing(monkeypatch, capsys,
                                                    tmp_path):
    _no_downloads(monkeypatch)
    target = tmp_path / "hand_landmarker.task"
    monkeypatch.setenv(T.MODEL_ENV, str(target))
    assert M.main(["--where"]) == 0
    assert str(target) in capsys.readouterr().out
    assert not target.exists()


def test_check_reports_what_is_missing(monkeypatch, capsys, tmp_path):
    _no_downloads(monkeypatch)
    monkeypatch.setattr(T, "_has_mediapipe", lambda: True)
    monkeypatch.setenv(T.MODEL_ENV, str(tmp_path / "hand_landmarker.task"))
    assert M.main(["--check"]) == 1
    assert "python -m dtouch.hands_model" in capsys.readouterr().out


GOOD = b"the pinned hand model, byte for byte"


@pytest.fixture
def model_at(monkeypatch, tmp_path):
    """Point the model path at a temp file and pin GOOD's hash. Returns
    (path, calls): `calls` lists every URL main() opens through `opener`."""
    target = tmp_path / "assets" / "hand_landmarker.task"
    monkeypatch.setenv(T.MODEL_ENV, str(target))
    monkeypatch.setattr(T, "_has_mediapipe", lambda: True)
    monkeypatch.setattr(M, "MODEL_SHA256", hashlib.sha256(GOOD).hexdigest())
    _no_downloads(monkeypatch)
    return target


def _serving(body, calls):
    def opener(url):
        calls.append(url)
        return _Resp(body)
    return opener


def test_the_command_installs_a_missing_model(model_at, capsys):
    calls = []
    assert M.main([], opener=_serving(GOOD, calls)) == 0
    assert model_at.read_bytes() == GOOD and calls == [M.MODEL_URL]
    assert "installed" in capsys.readouterr().out


def test_the_command_leaves_a_good_model_alone(model_at, capsys):
    model_at.parent.mkdir()
    model_at.write_bytes(GOOD)
    calls = []
    assert M.main([], opener=_serving(GOOD, calls)) == 0
    assert calls == [] and "already installed" in capsys.readouterr().out


def test_the_command_replaces_a_damaged_model(model_at, capsys):
    """A junk file where the model should be: the show's toast names this
    command, so this command has to notice and fetch the model again."""
    model_at.parent.mkdir()
    model_at.write_bytes(b"\x00" * 11000)
    calls = []
    assert M.main([], opener=_serving(GOOD, calls)) == 0
    assert calls == [M.MODEL_URL]
    assert model_at.read_bytes() == GOOD
    out = capsys.readouterr().out
    assert "already installed" not in out
    assert "not the pinned model" in out and "installed" in out


def test_a_failed_refetch_says_so_and_keeps_what_was_there(model_at, capsys):
    model_at.parent.mkdir()
    junk = b"\x00" * 11000
    model_at.write_bytes(junk)

    def offline(url):
        raise OSError("no route to host")

    assert M.main([], opener=offline) == 1
    assert model_at.read_bytes() == junk
    assert sorted(p.name for p in model_at.parent.iterdir()) == [
        "hand_landmarker.task"]
    assert "could not fetch" in capsys.readouterr().out


def test_check_hashes_the_model_and_downloads_nothing(model_at, capsys):
    model_at.parent.mkdir()
    model_at.write_bytes(b"\x00" * 11000)
    assert M.main(["--check"]) == 1
    out = capsys.readouterr().out
    assert "ready" not in out
    assert "not the pinned model" in out
    assert "python -m dtouch.hands_model" in out
    model_at.write_bytes(GOOD)
    assert M.main(["--check"]) == 0
    assert "hands: ready" in capsys.readouterr().out


def test_verify_reads_the_file_against_the_pin(tmp_path):
    f = tmp_path / "m.task"
    f.write_bytes(GOOD)
    assert M.verify(str(f), hashlib.sha256(GOOD).hexdigest())
    assert not M.verify(str(f), "0" * 64)
    assert not M.verify(str(tmp_path / "missing.task"), "0" * 64)


# ----- the real thing, when it is installed -------------------------------------------

def test_mediapipe_on_an_empty_frame_finds_no_hands():
    """Runs only where mediapipe AND the hand model are present (the model
    is fetched by hand: python -m dtouch.hands_model)."""
    why = T.availability()
    if why is not None:
        pytest.skip(why)
    det = T.MediaPipeDetector()
    try:
        assert det.detect(np.zeros((144, 256, 3), np.uint8), 0.0) == []
        assert det.detect(np.zeros((144, 256, 3), np.uint8), 0.05) == []
        # the same instant twice, and a step back: still answers
        assert det.detect(np.zeros((144, 256, 3), np.uint8), 0.05) == []
        assert det.detect(np.zeros((144, 256, 3), np.uint8), 0.01) == []
    finally:
        det.close()
