"""The flow debug view (dtouch/flow_debug.py): a HUD-only strip.

Holds:
  - one key toggles it, as a named command that takes no flash budget;
  - it draws only on the window image and only while the overlay shows:
    the array the mode returned (what the recorder is handed) is untouched
    and HIDDEN stays pixel-clean;
  - it shows the active mode's own flow unit when the mode keeps one, else
    a private numpy twin on the camera frame.
"""
import numpy as np
import pytest

from dtouch.flow import FLOW_H, FLOW_W
from dtouch.flow_debug import FlowDebug, flow_colors
from dtouch.hud import OverlayState, Toasts
from dtouch.modes.dithergirl import DitherGirlMode
from dtouch.shell import FREE_COMMANDS, Host

from flow_scenes import DotScene
from test_physarum_ink import _paths
from test_shell import SyntheticSource

RES = (640, 360)


class _Clock:
    def __init__(self):
        self.t = 100.0

    def __call__(self):
        self.t += 1.0 / 30.0
        return self.t


def _host(tmp_path):
    host = Host(DitherGirlMode(), source=SyntheticSource(), res=RES, show=False,
                preset=None, max_frames=2, **_paths(tmp_path))
    host.run()
    host._wire_keys()
    host.flow_debug = FlowDebug(now=_Clock())
    return host


def _strip_rows(h):
    """Rows the strip may touch: the lower half of the frame."""
    return slice(h // 2, h)


def _compose(host, cam, overlay):
    host.overlay = overlay
    out = np.full((RES[1], RES[0], 3), 90, np.uint8)
    kept = out.copy()
    bgr = host._compose_frame(out, cam)
    assert np.array_equal(out, kept), "the mode's output is never drawn on"
    return bgr


def _sweep_frames(n=12):
    scene = DotScene(r=9.0)
    return [scene.frame(40.0 + 3.0 * i, 58.0) for i in range(n)]


# ---------- the key ----------

def test_one_key_toggles_the_view_as_a_free_named_command(tmp_path):
    host = _host(tmp_path)
    cmd = host.reg.get("flow.debug")
    assert cmd is not None and cmd.key == "`"
    assert "flow.debug" in FREE_COMMANDS
    assert ("`", "Flow debug view") in host.help_rows
    assert host.flow_debug.on is False
    host._route_key(ord("`"))
    assert host.flow_debug.on is True
    host._route_key(ord("`"))                  # at once: no flash budget in the way
    assert host.flow_debug.on is False


def test_toggling_says_so_and_says_how_to_see_it_when_hidden():
    said = []

    class _T(Toasts):
        def hint(self, text, *a, **k):
            said.append(text)

    view = FlowDebug()
    view.toggle(_T(), OverlayState.HUD)
    view.toggle(_T(), OverlayState.HUD)
    view.toggle(_T(), OverlayState.HIDDEN)
    assert said == ["flow view on", "flow view off", "flow view on - TAB shows it"]


# ---------- HUD only ----------

@pytest.mark.parametrize("overlay", [OverlayState.HUD, OverlayState.PANEL])
def test_the_strip_draws_on_the_window_while_the_overlay_shows(tmp_path, overlay):
    host = _host(tmp_path)
    frames = _sweep_frames()
    off = [_compose(host, f, overlay) for f in frames][-1]
    host.flow_debug.toggle()
    on = [_compose(host, f, overlay) for f in frames][-1]
    changed = np.any(on != off, axis=-1)
    assert changed[_strip_rows(RES[1])].sum() > 3 * 40 * 20, "three pictures drawn"
    assert not changed[:RES[1] // 2].any(), "nothing above the strip moves"


def test_hidden_stays_pixel_clean_with_the_view_on(tmp_path):
    host = _host(tmp_path)
    frames = _sweep_frames()
    off = [_compose(host, f, OverlayState.HIDDEN) for f in frames][-1]
    host.flow_debug.toggle()
    on = [_compose(host, f, OverlayState.HIDDEN) for f in frames][-1]
    assert np.array_equal(on, off)
    assert host.flow_debug._twin is None, "and nothing is computed while hidden"


def test_the_menu_covers_the_strip(tmp_path):
    host = _host(tmp_path)
    host.flow_debug.toggle()
    frames = _sweep_frames()
    host.menu.open = True
    for f in frames:
        _compose(host, f, OverlayState.HUD)
    assert host.flow_debug._twin is None, "the strip is not stepped behind the menu"


def test_the_strip_forgets_what_moved_while_the_menu_was_open(tmp_path):
    """The strip already running, the menu open over a moving camera, then
    closed on a still one: the private unit starts again, so the first
    frame back shows no motion that the strip never saw."""
    host = _host(tmp_path)
    host.flow_debug.toggle()
    frames = _sweep_frames(20)
    for f in frames[:4]:
        _compose(host, f, OverlayState.HUD)
    assert host.flow_debug._twin is not None
    host.menu.open = True
    for f in frames[4:]:
        _compose(host, f, OverlayState.HUD)
    assert host.flow_debug._twin is None
    host.menu.open = False
    _compose(host, frames[-1], OverlayState.HUD)
    f = host.flow_debug._twin.fields()
    assert not f["flow"].any() and not f["energy"].any()


# ---------- what it shows ----------

def _thumbs(bgr):
    """Mean colour of each of the three pictures' centres, left to right."""
    from dtouch.flow_debug import THUMB_FRAC
    from dtouch.hud import TITLE_SAFE, u
    h, w = bgr.shape[:2]
    uu = u(h)
    tw = int(w * THUMB_FRAC)
    th = int(round(tw * FLOW_H / float(FLOW_W)))
    gap = max(2, int(0.5 * uu))
    x = int(w * TITLE_SAFE)
    y = h - int(h * TITLE_SAFE) - int(3.5 * uu) - th
    out = []
    for k in range(3):
        x0 = x + k * (tw + gap)
        out.append(bgr[y + th // 2:y + th - 3, x0 + 3:x0 + tw - 3].reshape(-1, 3).mean(axis=0))
    return out


def test_it_shows_the_modes_own_unit_when_the_mode_keeps_one(tmp_path):
    host = _host(tmp_path)
    host.flow_debug.toggle()

    class _Unit:
        def fields(self):
            flow = np.zeros((FLOW_H, FLOW_W, 2), np.float32)
            flow[..., 0] = 0.5                         # everything moves right
            return {"flow": flow,
                    "energy": np.zeros((FLOW_H, FLOW_W), np.float32),
                    "charge": np.ones((FLOW_H, FLOW_W), np.float32)}

    host.mode.flow = _Unit()
    try:
        bgr = _compose(host, _sweep_frames(1)[0], OverlayState.HUD)
    finally:
        del host.mode.flow
    flow, energy, charge = _thumbs(bgr)
    assert flow[2] > 200 and flow[0] < 60 and flow[1] < 60, "right is red"
    assert energy.max() < 10, "no energy: black"
    assert charge.min() > 245, "full charge: white"
    assert host.flow_debug._twin is None, "the private twin is not run"


def test_without_a_unit_it_runs_a_private_twin_on_the_camera_frame(tmp_path):
    host = _host(tmp_path)
    host.flow_debug.toggle()
    scene = DotScene(r=9.0)
    for i in range(12):
        bgr = _compose(host, scene.frame(40.0 + 3.0 * i, 58.0), OverlayState.HUD)
    flow, energy, _ = _thumbs(bgr)
    f = host.flow_debug._twin.fields()
    assert np.abs(f["flow"]).max() > 0 and f["energy"].max() > 0.5
    # and after a hold the strip reads still
    still = scene.frame(40.0 + 3.0 * 11, 58.0)
    for _ in range(10):
        _compose(host, still, OverlayState.HUD)
    assert not host.flow_debug._twin.fields()["flow"].any()


def test_flow_colours_right_is_red_left_is_cyan_still_is_black():
    flow = np.zeros((2, 2, 2), np.float32)
    flow[0, 0] = (1.0, 0.0)
    flow[0, 1] = (-1.0, 0.0)
    bgr = flow_colors(flow)
    assert tuple(bgr[0, 0]) == (0, 0, 255)             # BGR red
    assert tuple(bgr[0, 1]) == (255, 255, 0)           # BGR cyan
    assert not bgr[1].any()


def test_no_em_dashes_in_the_view():
    import dtouch.flow_debug as mod
    with open(mod.__file__, encoding="utf-8") as fh:
        assert "\u2014" not in fh.read()
