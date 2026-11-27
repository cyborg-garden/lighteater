"""The flow debug view: flow, energy and charge as three small pictures.

A HUD-only strip, bottom left, toggled by the `flow.debug` command. It is
drawn on the window image, which the shell composes after the recorder
write, and only while the overlay shows (HUD or PANEL): the output and
recordings never carry it, and HIDDEN stays clean.

What it shows: the active mode's own flow unit when the mode keeps one at
`mode.flow` (anything with a `fields()` method: dtouch.flow.FlowField or
dtouch.flow_gl.FlowGL), so the strip is exactly what that mode's shaders
read. A mode with no flow unit gets a private numpy FlowField run on the
camera frame with the `auto` matte, stepped only while the strip shows.
"""
from __future__ import annotations

import time

import cv2
import numpy as np

from .flow import (DT_MAX, ENERGY_FULL, ENERGY_REF_FPS, FLOW_H, FLOW_W,
                   FlowField, flow_speed)
from .hud import DIM, INK, OUTLINE, TITLE_SAFE, OverlayState, put_outlined, u
from .matte import MatteUnavailable, make_matte

LABELS = ("flow", "energy", "charge")
THUMB_FRAC = 0.16          # each picture's width, as a fraction of the frame's
_MATTE_SIZE = (416, 234)   # mattes run at this size in every mode


def flow_colors(flow):
    """Flow as a colour picture, uint8 BGR (H, W, 3): hue is the direction
    (red right, then round the wheel through down, left and up), brightness
    the speed, full at the speed that reads as energy 1. Still is black."""
    speed = flow_speed(flow)
    hsv = np.empty(flow.shape[:2] + (3,), np.uint8)
    ang = np.arctan2(flow[..., 1] * FLOW_H, flow[..., 0] * FLOW_W)
    hsv[..., 0] = (np.rint(np.degrees(ang) * 0.5) % 180).astype(np.uint8)
    hsv[..., 1] = 255
    hsv[..., 2] = np.clip(speed * (255.0 / (ENERGY_REF_FPS * ENERGY_FULL)),
                          0, 255).astype(np.uint8)
    return cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)


def _grey(plane):
    g = np.clip(plane * 255.0, 0, 255).astype(np.uint8)
    return cv2.cvtColor(g, cv2.COLOR_GRAY2BGR)


class FlowDebug:
    """The toggle and the drawing. One per Host."""

    COMMAND = "flow.debug"
    KEY = "`"

    def __init__(self, now=time.monotonic):
        self.on = False
        self._now = now
        self._twin = None          # private FlowField for modes without one
        self._matte = None
        self._last_t = None

    def toggle(self, toasts=None, overlay=None):
        """Flip the view. Says so, and says how to see it when the overlay
        is hidden (the strip never draws there)."""
        self.on = not self.on
        self._drop()
        if toasts is not None:
            if not self.on:
                toasts.hint("flow view off")
            elif overlay is OverlayState.HIDDEN:
                toasts.hint("flow view on - TAB shows it")
            else:
                toasts.hint("flow view on")

    def _drop(self):
        self._twin = self._matte = self._last_t = None

    def fields(self, frame_bgr, mode):
        """The three fields to show for this frame (see the module doc)."""
        unit = getattr(mode, "flow", None)
        if unit is not None and hasattr(unit, "fields"):
            self._drop()
            return unit.fields()
        if self._twin is None:
            self._twin = FlowField()
            try:
                self._matte = make_matte("auto")
            except MatteUnavailable:
                self._matte = None
        now = self._now()
        dt = DT_MAX if self._last_t is None else now - self._last_t
        self._last_t = now
        matte = None
        if self._matte is not None:
            matte = self._matte.compute(cv2.resize(frame_bgr, _MATTE_SIZE))
        return self._twin.step(frame_bgr, matte, dt).fields()

    def covered(self):
        """The strip is not drawn this frame (the home menu is over it, or
        the overlay is hidden): forget the private unit, since the frames it
        misses would read as one frame of motion when it comes back."""
        if self._twin is not None:
            self._drop()

    def draw(self, bgr, frame_bgr, mode, overlay):
        """Draw the strip onto the window image `bgr`. Nothing happens when
        the view is off, the overlay is hidden, or no camera frame exists."""
        if not self.on or overlay is OverlayState.HIDDEN or frame_bgr is None:
            self.covered()
            return bgr
        f = self.fields(frame_bgr, mode)
        h, w = bgr.shape[:2]
        uu = u(h)
        tw = max(8, int(w * THUMB_FRAC))
        th = max(4, int(round(tw * FLOW_H / float(FLOW_W))))
        gap = max(2, int(0.5 * uu))
        px = max(6, int(0.75 * uu))
        x = int(w * TITLE_SAFE)
        # above the param readout's line at the bottom left
        y = h - int(h * TITLE_SAFE) - int(3.5 * uu) - th
        if y < 0 or x + 3 * tw + 2 * gap > w:
            return bgr                 # no room at this size
        pictures = (flow_colors(f["flow"]), _grey(f["energy"]), _grey(f["charge"]))
        for label, pic in zip(LABELS, pictures):
            bgr[y:y + th, x:x + tw] = cv2.resize(pic, (tw, th),
                                                 interpolation=cv2.INTER_NEAREST)
            cv2.rectangle(bgr, (x - 1, y - 1), (x + tw, y + th), OUTLINE, 1)
            cv2.rectangle(bgr, (x, y), (x + tw - 1, y + th - 1), DIM, 1)
            put_outlined(bgr, label, (x + int(0.4 * uu), y + px + int(0.4 * uu)),
                         px, INK)
            x += tw + gap
        return bgr
