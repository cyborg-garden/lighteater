"""What a person sees when something the instrument needs is not there yet.

Plain words, drawn in the instrument's own window with its own type, and
never a traceback (DESIGN.md §6.4). Two things can be missing at a first
launch of the installed app:

- the camera: nobody has asked for it yet, the system is asking about it,
  the system refused it, or there is none (`camera_card`); and
- a graphics context, without which no mode can draw (`gl_notice`).

`notice_image` draws a full-window message for the cases where the
instrument cannot start at all, and `show_notice` puts it on screen until a
key or the close box. Text is ASCII: the window's font has nothing else.
"""
from __future__ import annotations

import numpy as np

from . import oscompat
from .hud import AMBER, DIM, INK, fit_px, put_outlined

BACKGROUND = (22, 20, 18)          # BGR; the dark ground the panel sits on
NOTICE_SIZE = (960, 540)
WINDOW = "LightEater"


def camera_card(state, why=None, platform=None):
    """``(headline, [lines])`` for the card shown while no frame has ever
    arrived. `state` is `dtouch.shell.CameraSource.state`."""
    if state == "consent":
        return ("The camera is off.",
                ["Press C to turn it on."])
    if state == "asking":
        return ("Your computer is asking if LightEater may use the camera.",
                ["Choose Allow in that message. LightEater starts by itself."])
    if state == "denied":
        return ("LightEater is not allowed to use the camera.",
                list(oscompat.camera_settings_hint(platform)))
    if state == "off":
        return ("The camera is switched off for this launch.",
                [str(why)] if why else [])
    return ("Looking for a camera...",
            ["Plug one in, or close another app that is using it.",
             "LightEater starts by itself when the camera answers."])


def gl_notice(detail=None, platform=None, log_path=None):
    """``(headline, [lines])`` for a computer that gave no graphics
    context."""
    lines = ["LightEater draws with the graphics card (OpenGL 3.3),",
             "and this computer did not offer it one."]
    lines += [""] + list(oscompat.gl_help(platform))
    if log_path:
        lines += ["", "Details: " + str(log_path)]
    return "LightEater cannot draw on this computer yet.", lines


def problem_notice(log_path=None):
    """``(headline, [lines])`` for a failure nobody planned for."""
    lines = ["Something went wrong and LightEater has to close.",
             "Your saved looks are untouched."]
    if log_path:
        lines += ["", "What happened is written in:", str(log_path)]
    return "LightEater ran into a problem.", lines


def draw_card(img, headline, lines, x=None, y=None, color=AMBER):
    """Draw a headline and its lines onto `img`, left edge on the
    title-safe inset, each line shrunk to fit the width. Returns the
    baseline of the last line drawn."""
    h, w = img.shape[:2]
    uu = max(h / 45.0, 8.0)                 # the HUD's unit: 1u = H/45
    ix = int(w * 0.035) if x is None else x
    max_w = w - 2 * ix
    y = h // 2 if y is None else y
    px = fit_px(headline, max(int(1.0 * uu), 10), max_w)
    put_outlined(img, headline, (ix, y), px, color)
    for line in lines:
        y += int(1.4 * uu)
        if not line:
            continue
        px = fit_px(line, max(int(0.75 * uu), 8), max_w)
        put_outlined(img, line, (ix, y), px, color)
    return y


def notice_image(headline, lines, size=NOTICE_SIZE, footer="Press any key to close."):
    """A full-window notice as a BGR image: ink on the dark ground."""
    w, h = size
    img = np.empty((h, w, 3), np.uint8)
    img[:] = BACKGROUND
    uu = max(h / 45.0, 8.0)
    ix = int(w * 0.035)
    top = int(h * 0.30)
    put_outlined(img, "LIGHTEATER", (ix, int(h * 0.14)),
                 max(int(0.75 * uu), 8), DIM)
    draw_card(img, headline, lines, x=ix, y=top, color=INK)
    if footer:
        put_outlined(img, footer, (ix, h - int(h * 0.08)),
                     max(int(0.75 * uu), 8), DIM)
    return img


def show_notice(headline, lines, cv2=None, size=NOTICE_SIZE, timeout_s=None,
                clock=None):
    """Show a notice window until a key, the close box or `timeout_s`.
    Returns True when a window was shown. A computer that cannot open a
    window either returns False: the words are in the log and on stderr."""
    import time
    if cv2 is None:
        import cv2
    clock = time.monotonic if clock is None else clock
    img = notice_image(headline, lines, size)
    try:
        cv2.namedWindow(WINDOW, cv2.WINDOW_AUTOSIZE)
        t0 = clock()
        while True:
            cv2.imshow(WINDOW, img)
            if (cv2.waitKey(50) & 0xFF) != 255:
                break
            if cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                break
            if timeout_s is not None and clock() - t0 >= timeout_s:
                break
        cv2.destroyAllWindows()
        cv2.waitKey(1)
    except Exception:                                 # noqa: BLE001
        return False
    return True
