"""Hand tracking off the render thread.

`Tracker` owns one worker thread and one detector. The render loop calls
`offer(frame, t)` and `poll()` once a frame; neither ever waits for the
detector. A frame is taken only when the worker is idle and the rate
allows, it is shrunk to `FRAME_PX` on the way in, and a frame offered while
the worker is busy is dropped, never queued: a slow detection costs
freshness, not frames of the show.

The detector is anything with `detect(bgr, t) -> [landmarks, ...]` (each a
(21, 2) array in uv of the frame it was given) and `close()`. The real one
is `MediaPipeDetector` (MediaPipe Tasks hand landmarker, the `person`
extra). It is built ON the worker thread: importing mediapipe and loading
the model took half a second when measured, which is fifteen frames.

Nothing here downloads anything. The hand model is a file that either
exists or does not; `availability()` says in one sentence what is missing
and how to get it. The fetch is a separate, explicit command:

    python -m dtouch.hands_model        (a checkout)
    lighteater hands-model              (any install, the app's own too)
"""
from __future__ import annotations

import collections
import importlib.util
import os
import threading
import time

import cv2
import numpy as np

FRAME_PX = 256        # long side of the copy the detector sees
RATE_HZ = 20.0        # at most this many detections a second
MAX_HANDS = 2

MODEL_NAME = "hand_landmarker.task"
MODEL_ENV = "LIGHTEATER_HAND_MODEL"     # optional: path to the model file
FETCH_COMMAND = "python -m dtouch.hands_model"
FETCH_VERB = "hands-model"              # `lighteater hands-model`, the same

NO_MEDIAPIPE = "hands need the [person] extra"
NO_MODEL = "hand model missing - run: " + FETCH_COMMAND


class HandsUnavailable(RuntimeError):
    """Hand tracking cannot run here: the optional dependency or the model
    file is missing. The message is the plain-language fix (DESIGN.md §6.4:
    a human summary, never a traceback)."""


# what to install for a system library MediaPipe's own library loads (it
# takes OpenGL ES from the system on Linux, as the app takes OpenGL)
SYSTEM_LIBS = {"libGLESv2.so.2": "libgles2", "libEGL.so.1": "libegl1"}


def missing_system_lib(exc):
    """The sentence for a system library that `exc` (or what caused it)
    could not load, else None."""
    import re
    seen = set()
    while exc is not None and id(exc) not in seen:
        seen.add(id(exc))
        m = re.search(r"([\w.+-]+\.so[\w.]*): cannot open shared object",
                      str(exc))
        if m:
            lib = m.group(1)
            pkg = SYSTEM_LIBS.get(lib)
            how = ("sudo apt install %s on Debian and Ubuntu" % pkg if pkg
                   else "it comes with the system's packages")
            return "hands need the system library %s (%s)" % (lib, how)
        exc = exc.__cause__ or exc.__context__
    return None


def model_path():
    """Where the hand model is looked for, and fetched to:
    `$LIGHTEATER_HAND_MODEL` when set; else a copy beside the package's
    other assets (`dtouch/assets/`, where a build puts it and where a
    checkout has always kept it) when there is one; else ``models/`` in the
    user data folder (`dtouch.paths.models_dir`). The package folder is
    never written when it holds no copy: inside an installed app it is
    read-only, or sealed by a signature."""
    env = os.environ.get(MODEL_ENV)
    if env:
        return env
    shipped = os.path.join(os.path.dirname(__file__), "assets", MODEL_NAME)
    if os.path.isfile(shipped):
        return shipped
    from . import paths
    return os.path.join(paths.models_dir(), MODEL_NAME)


def fetch_command():
    """The command that fetches the model, as a person types it here: the
    app's own `lighteater-cli` inside an installed app, else the module."""
    import sys
    if getattr(sys, "frozen", False):
        cli = os.path.join(os.path.dirname(sys.executable), "lighteater-cli")
        return '"%s" %s' % (cli, FETCH_VERB)
    return FETCH_COMMAND


def no_model():
    """The sentence for a missing model, naming this install's command."""
    return "hand model missing - run: " + fetch_command()


def _has_mediapipe():
    return importlib.util.find_spec("mediapipe") is not None


def availability():
    """None when hand tracking can start here, else the sentence to toast.
    Cheap enough to call from the render loop: it imports nothing."""
    if not _has_mediapipe():
        return NO_MEDIAPIPE
    if not os.path.isfile(model_path()):
        return no_model()
    return None


def shrink(frame_bgr, long_side=FRAME_PX):
    """A private copy of the frame, its long side at most `long_side`."""
    h, w = frame_bgr.shape[:2]
    k = long_side / float(max(h, w))
    if k >= 1.0:
        return frame_bgr.copy()
    size = (max(1, int(round(w * k))), max(1, int(round(h * k))))
    return cv2.resize(frame_bgr, size, interpolation=cv2.INTER_LINEAR)


class MediaPipeDetector:
    """MediaPipe Tasks hand landmarker, in its video running mode."""

    def __init__(self, path=None, max_hands=MAX_HANDS):
        path = path or model_path()
        if not os.path.isfile(path):
            raise HandsUnavailable(no_model())
        try:
            from . import mp_import
            mp = mp_import.load()
            from mediapipe.tasks import python
            from mediapipe.tasks.python import vision
        except ImportError as e:
            raise HandsUnavailable(NO_MEDIAPIPE) from e
        self._mp = mp
        self._last_ms = -1
        try:
            self._lm = vision.HandLandmarker.create_from_options(
                vision.HandLandmarkerOptions(
                    base_options=python.BaseOptions(model_asset_path=path),
                    running_mode=vision.RunningMode.VIDEO,
                    num_hands=max_hands))
        except Exception as e:              # noqa: BLE001 - a bad model file
            raise HandsUnavailable(missing_system_lib(e) or (
                "hand model would not load - run: " + fetch_command())) from e

    def detect(self, bgr, t):
        rgb = np.ascontiguousarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        img = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=rgb)
        # video mode takes whole milliseconds and refuses one that does not
        # increase, so a repeated or earlier time is nudged forward
        ms = max(int(t * 1000.0), self._last_ms + 1)
        self._last_ms = ms
        res = self._lm.detect_for_video(img, ms)
        return [np.array([(p.x, p.y) for p in hand], np.float32)
                for hand in res.hand_landmarks]

    def close(self):
        self._lm.close()


class Tracker:
    """One worker thread running one detector. See the module docstring."""

    def __init__(self, make_detector=MediaPipeDetector, rate_hz=RATE_HZ,
                 size=FRAME_PX):
        self._make = make_detector
        self.rate_hz, self.size = float(rate_hz), int(size)
        self._cond = threading.Condition()
        self._pending = None                # (small frame, t) for the worker
        self._results = collections.deque(maxlen=8)
        self._quit = False
        self._thread = None
        self._last_take = None
        self.ready = False                  # the detector is built
        self.busy = False                   # a detection is in flight
        self.error = None                   # why tracking ended, as a sentence
        self.detect_ms = 0.0                # the last detection's duration
        self.detections = 0

    # -- the render thread's side --
    def start(self):
        if self._thread is None:
            self._thread = threading.Thread(target=self._run, daemon=True,
                                            name="lighteater-hands")
            self._thread.start()

    @property
    def alive(self):
        return self._thread is not None and self._thread.is_alive()

    def offer(self, frame_bgr, t):
        """Hand the worker a frame taken at time `t`, if it wants one now.
        Returns whether it was taken. Never waits."""
        if not self.ready or self.busy or self._pending is not None \
                or self.error is not None:
            return False
        if self._last_take is not None \
                and 0.0 <= t - self._last_take < 1.0 / self.rate_hz:
            return False
        small = shrink(frame_bgr, self.size)
        with self._cond:
            self._pending = (small, t)
            self._cond.notify()
        self._last_take = t
        return True

    def poll(self):
        """Results since the last poll: [(t, [landmarks, ...]), ...] with
        `t` the time each frame was taken. Never waits."""
        if not self._results:
            return []
        with self._cond:
            out = list(self._results)
            self._results.clear()
        return out

    def stop(self, wait=0.0):
        """Ask the worker to end. Returns at once unless `wait` seconds are
        given (shutdown, tests); a detection in flight finishes behind it."""
        with self._cond:
            self._quit = True
            self._cond.notify()
        if wait and self._thread is not None:
            self._thread.join(wait)

    # -- the worker's side --
    def _run(self):
        det = None
        try:
            det = self._make()
            self.ready = True
            while True:
                with self._cond:
                    while self._pending is None and not self._quit:
                        self._cond.wait()
                    if self._quit:
                        return
                    frame, t = self._pending
                    self._pending, self.busy = None, True
                t0 = time.perf_counter()
                hands = det.detect(frame, t)
                self.detect_ms = (time.perf_counter() - t0) * 1000.0
                with self._cond:
                    self._results.append((t, hands))
                    self.detections += 1
                    self.busy = False
        except HandsUnavailable as e:
            self.error = str(e)
        except Exception as e:              # noqa: BLE001 - never a traceback
            self.error = "hand tracking stopped: %s" % (str(e)[:60] or
                                                        type(e).__name__)
        finally:
            self.ready = self.busy = False
            if det is not None:
                try:
                    det.close()
                except Exception:           # noqa: BLE001 - already ending
                    pass
