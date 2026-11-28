"""Synthetic camera scenes for the flow suites (tests/test_flow*.py).

Every scene is a uint8 BGR frame the way a mode receives one. Positions and
speeds are given in the flow unit's fine texels (208 across), so a test reads
in the brief's own units whatever camera size it renders at.
"""
import cv2
import numpy as np

from dtouch.flow import FLOW_H, FLOW_W

CAM = (416, 234)          # default test camera: 2x the flow grid
FPS = 30.0
DT = 1.0 / FPS


def backdrop(w, h, seed=3, contrast=0.25, level=0.25):
    """A soft, textured room: smooth noise around `level`, peak to peak
    `contrast`. Float32 (h, w) in 0..1."""
    rng = np.random.default_rng(seed)
    n = rng.random((h // 8 + 2, w // 8 + 2)).astype(np.float32)
    return level + contrast * (cv2.resize(n, (w, h), interpolation=cv2.INTER_CUBIC) - 0.5)


def disc(w, h, cx, cy, r, edge=1.5):
    """Coverage of a disc at (cx, cy), radius r px, `edge` px soft rim."""
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    d = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)
    return np.clip((r - d) / edge + 0.5, 0.0, 1.0)


def to_bgr(gray01):
    """Float 0..1 grey plane -> uint8 BGR camera frame."""
    u8 = np.clip(gray01 * 255.0 + 0.5, 0, 255).astype(np.uint8)
    return cv2.cvtColor(u8, cv2.COLOR_GRAY2BGR)


class DotScene:
    """A bright dot over the textured room. `x`, `y`, `r` are in fine flow
    texels; the frame is rendered at `cam` size with sub-pixel placement."""

    def __init__(self, cam=CAM, r=7.0, bright=0.85, seed=3):
        self.w, self.h = cam
        self.k = self.w / float(FLOW_W)          # camera px per fine texel
        self.r = r
        self.bright = bright
        self.bg = backdrop(self.w, self.h, seed)

    def frame(self, x, y, noise=0.0, rng=None):
        a = disc(self.w, self.h, x * self.k, y * self.k, self.r * self.k)
        img = self.bg * (1.0 - a) + self.bright * a
        if noise:
            img = img + rng.normal(0.0, noise, img.shape)
        return to_bgr(img)

    def footprint(self, x, y):
        """Bool (FLOW_H, FLOW_W): the fine texels the dot covers."""
        return disc(FLOW_W, FLOW_H, x, y, self.r, edge=0.01) > 0.5

    def matte(self, x, y):
        """The dot as a float matte at the flow grid (what a person matte
        gives a body)."""
        return self.footprint(x, y).astype(np.float32)


class BodyScene(DotScene):
    """A flat body of one shade on a flat wall: nothing inside it to see
    move, only its edge. `r` in fine flow texels; `shade` and `wall` are
    grey levels 0..1, so the body's contrast is their difference."""

    def __init__(self, r, shade, wall, cam=CAM):
        DotScene.__init__(self, cam=cam, r=r, bright=shade)
        self.bg = np.full((self.h, self.w), wall, np.float32)


def figure_on_wall(w, h, figure=0.15, wall=0.75):
    """A dark figure on a bright wall, the high-contrast still scene that
    exposure pumping shows on. Returns the grey plane (float32, 0..1) and
    the figure's matte."""
    a = disc(w, h, 0.5 * w, 0.55 * h, 0.22 * h, edge=2.0)
    return wall * (1.0 - a) + figure * a, a.astype(np.float32)


def window_room(w, h):
    """A softly shaded wall, a dark figure and a window brighter than the
    camera can record (1.6 of full scale). Returns the scene's light
    (float32, unclipped) and the figure's matte; to_bgr clips it the way a
    sensor does."""
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    light = 0.55 + 0.1 * np.sin(xx * (17.3 / w)) * np.cos(yy * (12.4 / h))
    window = (xx > 0.62 * w) & (xx < 0.9 * w) & (yy > 0.1 * h) & (yy < 0.55 * h)
    light = np.where(window, np.float32(1.6), light)
    a = disc(w, h, 0.3 * w, 0.6 * h, 0.22 * h, edge=2.0)
    return (light * (1.0 - a) + 0.12 * a).astype(np.float32), a.astype(np.float32)


def texels_per_frame(flow, dt=DT):
    """flow (uv per second) -> fine texels per frame, (H, W, 2)."""
    return flow * np.array([FLOW_W, FLOW_H], np.float32) * np.float32(dt)
