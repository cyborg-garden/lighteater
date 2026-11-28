"""Camera selection: by number, by name, or the built-in laptop camera.

Which capture backend opens a camera, and how cameras are listed by name,
differs per OS; that lives in `dtouch.oscompat` (AVFoundation on macOS,
DirectShow then Media Foundation on Windows, V4L2 on Linux). This module is
the rule on top: consent first, then which camera.

macOS Continuity Camera makes an iPhone appear and disappear as a video
device, and its ordering is not stable. `builtin` therefore selects by
AVFoundation **device type**: only the BuiltInWideAngle (laptop FaceTime)
camera is accepted, and Continuity or External devices are rejected. A
device's position in the list is the index cv2's AVFoundation backend uses.
On Windows and Linux there is no device type to go on: on Linux `builtin`
is the first camera the system lists, and on Windows it is index 0, the
first camera DirectShow numbers.

For a guarantee that the phone never appears at all, switch Continuity
Camera off on the iPhone: Settings > General > AirPlay & Handoff >
Continuity Camera > Off.
"""
from __future__ import annotations

from typing import List, Tuple

import cv2

from . import oscompat

_EXTERNAL_TYPES = ("continuity", "external")


class CameraBlocked(RuntimeError):
    """The system will not let this app use the camera yet. `state` is
    ``asking`` (the system's prompt is up, or about to be) or ``denied``
    (a person or a policy said no; only the system's settings change it)."""

    def __init__(self, state, message):
        super().__init__(message)
        self.state = state


def list_cameras() -> List[Tuple[int, str, str]]:
    """Return [(index, name, kind), ...] in the order cv2 numbers them
    (`dtouch.oscompat.list_cameras`). Empty when they cannot be listed."""
    return oscompat.list_cameras()


def _is_builtin(device_type: str) -> bool:
    t = device_type.lower()
    if any(x in t for x in _EXTERNAL_TYPES):
        return False
    return "builtinwideangle" in t


def find_builtin_index(default: int = 0, cams=None) -> int:
    """Index of the built-in laptop camera (BuiltInWideAngle), rejecting
    Continuity/External. `cams` is a listing already made, if any."""
    cams = list_cameras() if cams is None else cams
    if not cams:
        return default
    for i, _name, dt in cams:
        if _is_builtin(dt):
            return i
    # fallback: first device that is explicitly not Continuity/External
    for i, _name, dt in cams:
        if not any(x in dt.lower() for x in _EXTERNAL_TYPES):
            return i
    return default


def resolve_device(device="builtin", cams=None, platform=None) -> Tuple[int, str]:
    """(capture index, name) for 'builtin' | int index | name substring.
    A name nothing matches falls back to the first camera, index 0.

    The cameras are listed once. On Windows they are listed only for a
    name: listing there starts PowerShell, which takes a second or more,
    and with no device kind to go on 'builtin' is index 0 anyway."""
    if cams is None:
        quick = oscompat.platform_name(platform) == "windows" and \
            (device == "builtin" or isinstance(device, int))
        cams = [] if quick else list_cameras()
    if device == "builtin":
        idx = find_builtin_index(cams=cams)
    elif isinstance(device, int):
        idx = device
    else:  # name substring
        idx = next((i for i, n, _ in cams if str(device).lower() in n.lower()), 0)
    name = next((n for i, n, _ in cams if i == idx), f"index {idx}")
    return idx, name


def open_camera(device="builtin", person=False) -> Tuple[cv2.VideoCapture, str]:
    """Open a capture. device: 'builtin' | int index | device-name substring.

    Returns (capture, resolved_name). Raises if it can't open, and raises
    `dtouch.consent.NotAllowed` before touching any device when nobody at a
    keyboard asked for the camera (see dtouch.consent). `person` says a
    person asked for it in the window (`dtouch.consent.require_camera`).

    Where the system keeps its own switch for the camera (macOS), that is
    read first: a camera the system has never been asked about gets the
    system's prompt and `CameraBlocked('asking')`, one it refused gets
    `CameraBlocked('denied')`, and cv2 is only handed a camera the system
    allows.
    """
    from .consent import require_camera
    require_camera(person=person)
    status = oscompat.camera_permission()
    if status == "undetermined":
        if oscompat.request_camera_permission():
            raise CameraBlocked(
                "asking", "the system is asking whether LightEater may use "
                          "the camera")
        # the prompt could not be raised from here: cv2 raises it on open
    elif status in ("denied", "restricted"):
        raise CameraBlocked(
            "denied", "LightEater is not allowed to use the camera")
    idx, name = resolve_device(device)
    cap, _backend = oscompat.open_capture(idx)
    if cap is None:
        raise RuntimeError(f"could not open camera {device!r} (resolved index {idx}, '{name}')")
    return cap, name
