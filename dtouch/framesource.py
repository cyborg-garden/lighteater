"""Frame sources that need no camera: a synthetic picture and a file.

The shell reads frames from anything with a cv2-style
``read() -> (ok, frame_bgr)`` (and optionally ``release()`` and ``name``).
The default is the camera (`dtouch.shell.CameraSource`). These two let the
instrument run with no device at all, which is how an agent rehearses, how
CI runs, and how a packaged build is smoke-tested:

- `SyntheticSource`  a moving, textured test picture, the same every run;
- `FileSource`       a video file, looped, or a still image.

`make_source("synthetic" | PATH)` picks one. Neither opens a camera.
"""
from __future__ import annotations

import os

import cv2
import numpy as np

IMAGE_EXTS = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp")


class SyntheticSource:
    """A deterministic moving picture: a soft blob circling over a slow
    gradient, with a sweeping bar and a little fixed grain. It gives every
    mode something to key on (motion, edges, light and dark) without a
    device, and frame N is the same frame N on every run."""

    def __init__(self, size=(640, 360), seed=7):
        self.w, self.h = int(size[0]), int(size[1])
        self.name = "synthetic"
        self.i = 0
        rng = np.random.default_rng(seed)
        self._grain = rng.integers(0, 14, (self.h, self.w, 1), dtype=np.uint8)
        yy, xx = np.mgrid[0:self.h, 0:self.w].astype(np.float32)
        self._xx, self._yy = xx, yy
        self._ramp = (xx / max(self.w - 1, 1) * 70.0 + 20.0)

    def read(self):
        t = self.i / 30.0
        self.i += 1
        w, h = self.w, self.h
        cx = w * (0.5 + 0.32 * np.cos(t * 0.9))
        cy = h * (0.5 + 0.28 * np.sin(t * 1.3))
        r = 0.16 * min(w, h)
        d2 = (self._xx - cx) ** 2 + (self._yy - cy) ** 2
        blob = 200.0 * np.exp(-d2 / (2.0 * r * r))
        luma = self._ramp + blob
        bar = int((t * 0.25 % 1.0) * w)
        luma[:, bar:bar + max(w // 40, 2)] += 60.0
        luma = np.clip(luma, 0, 255).astype(np.uint8)[..., None]
        frame = np.repeat(luma, 3, axis=2)
        # a faint colour cast so palettes that read the video have something
        frame[..., 0] = np.clip(frame[..., 0].astype(np.int16) + 18, 0, 255)
        frame = cv2.add(frame, np.repeat(self._grain, 3, axis=2))
        return True, frame

    def release(self):
        pass


class FileSource:
    """A video file played in a loop, or a still image held.

    One frame per read: the loop's own pace is the playback pace. A file
    that stops yielding frames (a truncated video) rewinds; one that never
    yields any reports failure the way a lost camera does."""

    def __init__(self, path):
        self.path = path
        self.name = os.path.basename(path)
        self._still = None
        self._cap = None
        if not os.path.isfile(path):
            raise FileNotFoundError("no such file: %s" % path)
        if path.lower().endswith(IMAGE_EXTS):
            self._still = cv2.imread(path, cv2.IMREAD_COLOR)
            if self._still is None:
                raise ValueError("could not read image: %s" % path)
            return
        self._cap = cv2.VideoCapture(path)
        if not self._cap.isOpened():
            raise ValueError("could not open video: %s" % path)

    def read(self):
        if self._still is not None:
            return True, self._still
        ok, frame = self._cap.read()
        if not ok:
            self._cap.set(cv2.CAP_PROP_POS_FRAMES, 0)      # loop
            ok, frame = self._cap.read()
        return (True, frame) if ok and frame is not None else (False, None)

    def release(self):
        if self._cap is not None:
            self._cap.release()
            self._cap = None


def make_source(spec, size=(640, 360)):
    """``"synthetic"`` or a path to a video or image. Raises
    FileNotFoundError / ValueError with a plain message."""
    if spec == "synthetic":
        return SyntheticSource(size)
    return FileSource(os.path.expanduser(str(spec)))
