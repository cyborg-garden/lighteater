"""The parameter state is separate from the cv2 panel (dtouch.uistate).

`UIState` holds every control's live value, the mailboxes and the bound spec,
and imports no window toolkit. `OverlayUI` is that plus drawing. These pins
keep the split honest: the state module stays toolkit-free, the panel module
re-exports the same objects, and a Host runs on the bare state.
"""
import ast
import os

import numpy as np

from dtouch import imgui, overlay_ui, uistate
from dtouch.overlay_ui import OverlayUI
from dtouch.panelspec import capture_look
from dtouch.shell import Host
from dtouch.uistate import UIState

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TOOLKIT = {"cv2", "imgui", "hud", "menu", "overlay_ui", "shell"}


def _imports(module_file):
    tree = ast.parse(open(os.path.join(ROOT, "dtouch", module_file)).read())
    names = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names.update(a.name.split(".")[0] for a in node.names)
        elif isinstance(node, ast.ImportFrom):
            names.add((node.module or "").split(".")[0])
            names.update(a.name for a in node.names)
    return names


def test_the_state_module_imports_no_window_toolkit():
    assert not (_imports("uistate.py") & TOOLKIT)
    assert not (_imports("panelspec.py") & TOOLKIT)


def test_the_default_accent_is_the_panel_green():
    assert uistate.DEFAULT_ACCENT == imgui.ACC


def test_the_panel_module_reexports_the_same_objects():
    for name in ("DITHERS", "RES_OPTIONS", "_RANGES", "_SLIDERS",
                 "build_signal_section", "build_global_rows",
                 "build_particles_sections", "build_particles_spec",
                 "sync_signal", "UIState"):
        assert getattr(overlay_ui, name) is getattr(uistate, name), name


def test_overlay_ui_is_the_state_plus_a_view():
    assert issubclass(OverlayUI, UIState)
    args = (1920, 1080, ["abstract", "embers"], ["ice", "fire"], ["auto"])
    state, panel = UIState(*args), OverlayUI(*args)
    # the same look comes off both: the values are the inherited attributes
    assert capture_look(state, state.spec) == capture_look(panel, panel.spec)
    assert not hasattr(state, "_gui")          # no toolkit object on the state


def test_the_state_quantises_writes_like_the_panel_does():
    s = UIState(1920, 1080, ["abstract"], ["ice"], ["auto"])
    s.sig_bits = 2.6            # Bits is whole numbers: the engine rounds
    assert s.sig_bits == 3.0
    s.crush = 2.92              # Crush truncates, like int(ui.crush)
    assert s.crush == 2.0
    s.fade = 0.7123             # a continuous slider is left alone
    assert s.fade == 0.7123


def test_the_state_has_inert_interaction_hooks():
    s = UIState(1920, 1080, ["abstract"], ["ice"], ["auto"])
    s.begin_rename("abstract")
    assert s.typing is False
    assert s.on_key(ord("q")) is False
    s.on_mouse(1, 10, 10, 0)
    s.expire_offscreen_rename()


class _Synthetic:
    name = "synthetic"

    def __init__(self):
        self.i = 0

    def read(self):
        self.i += 1
        f = np.zeros((108, 192, 3), np.uint8)
        f[:, (self.i * 7) % 192:] = 200
        return True, f


class _StateHost(Host):
    UI = UIState


def test_a_host_runs_on_the_bare_state(tmp_path):
    """No panel object at all: the loop, the mailboxes and a look recall all
    work on `UIState`."""
    from dtouch.modes.dithergirl import DitherGirlMode

    host = _StateHost(DitherGirlMode(), source=_Synthetic(), res=(192, 108),
                      show=False, preset=None, max_frames=4,
                      presets_path=str(tmp_path / "presets.json"),
                      state_path=str(tmp_path / "state.json"))
    count, out = host.run()
    assert count == 4 and out.shape == (108, 192, 3)
    assert type(host.ui) is UIState
    host.ui.pending_save = True                 # the save flow calls begin_rename
    host._pump_preset_mailboxes()
    assert host.ui.typing is False
