"""A small headless rig for the control-core tests.

`Toy` and `Toy2` are two mode-shaped stand-ins with no GL and no engines: a
slider, a stepped slider, a cycle, a toggle, a gated slider, two commands
and two looks. `Rig` boots a `Host` on one of them with a `ControlCore`
attached and a clock that advances one frame per source read, so glides and
the flash budget are exact in tests.

`ScriptSource.at(frame, fn)` runs `fn` on the loop thread during that
frame's read, which is where a test makes its calls: on the loop thread the
core answers at once.
"""
import threading

import numpy as np

from dtouch.commands import Command
from dtouch.control import ControlCore
from dtouch.panelspec import Cycle, PresetList, Section, Slider, Toggle
from dtouch.shell import Host
from dtouch.uistate import RES_OPTIONS

W, H = 192, 108
FPS = 30.0


class Clock:
    def __init__(self, t=1000.0):
        self.t = t

    def __call__(self):
        return self.t

    def tick(self, dt=1.0 / FPS):
        self.t += dt


class ScriptSource:
    name = "synthetic"

    def __init__(self, clock, moving=True):
        self.clock, self.moving = clock, moving
        self.i = 0
        self.steps = {}

    def at(self, frame, fn):
        self.steps.setdefault(frame, []).append(fn)

    def read(self):
        self.clock.tick()
        i, self.i = self.i, self.i + 1
        for fn in self.steps.get(i, []):
            fn()
        f = np.full((H, W, 3), 60, np.uint8)
        x = (i * 6) % W if self.moving else 40
        f[:, x:x + 30] = 120
        return True, f


class Toy:
    id, title = "toy", "Toy"
    accent = (120, 215, 140)
    accepts_still = False
    blurb = "a test\ninstrument"
    DEFAULTS = {"gain": 1.0, "shape": "bars", "bits": 2.0, "depth": 0.5}
    _UI_DEFAULTS = dict(toy_gain=1.0, toy_shape_idx=0, toy_invert=False,
                        toy_bits=2.0, toy_depth=0.5)
    BUILTIN = {"plain": {"gain": 1.0, "shape": "bars"},
               "hot": {"gain": 1.8, "shape": "dots"}}
    # w and z: letters only a mode binds for itself (Physarum), so a real
    # mode's switch key never lands on them
    COMMAND_HELP = {"toy.poke": ("w", "Poke"), "toy.flip": ("z", "Flip the shape")}

    def __init__(self):
        self.host = None
        self.poked = 0
        self.threads = set()

    def start(self, host):
        self.host = host

    def stop(self):
        pass

    def panel_spec(self):
        return [
            Section("TEMPLATES", [PresetList()]),
            Section("SOURCE", [
                Cycle("output", "res_idx", [n for n, _, _ in RES_OPTIONS],
                      key="res", save=False, nudge=False),
            ]),
            Section("TOY", [
                Slider("Gain", "toy_gain", 0.0, 2.0, save_key="gain",
                       tip="How bright the picture is."),
                Cycle("shape", "toy_shape_idx", ["bars", "dots", "noise"],
                      save_key="shape", tip="What is drawn."),
                Toggle("Invert", "toy_invert", save_key="invert",
                       tip="Swap light and dark."),
                Slider("Bits", "toy_bits", 1.0, 4.0, step=1.0, fmt=".0f",
                       save_key="bits", tip="Whole steps only."),
                Slider("Depth", "toy_depth", 0.0, 1.0, save_key="depth",
                       tip="Acts only while Invert is on.",
                       show_when=lambda s: bool(getattr(s, "toy_invert",
                                                        False))),
            ]),
        ]

    def commands(self):
        ui = self.host.ui

        def poke():
            self.poked += 1
            self.threads.add(threading.get_ident())

        def flip():
            ui.toy_shape_idx = (int(ui.toy_shape_idx) + 1) % 3
        return {"toy.poke": Command("toy.poke", "Poke", "w", poke),
                "toy.flip": Command("toy.flip", "Flip the shape", "z", flip)}

    def configure_ui(self, ui):
        for k, v in self._UI_DEFAULTS.items():
            if not hasattr(ui, k):
                setattr(ui, k, v)

    def safe_look(self):
        return "plain"

    def status_tail(self, cam):
        return ""

    def on_resize(self, w, h):
        pass

    def step(self, frame, audio, dt):
        ui = self.host.ui
        out = np.clip(frame.astype(np.float32) * float(ui.toy_gain), 0, 255)
        out = out.astype(np.uint8)[:, :, ::-1].copy()
        if ui.toy_invert:
            out = 255 - out
        return out


class Toy2(Toy):
    id, title = "toy2", "Second Toy"
    key = "c"
    blurb = "another\ninstrument"
    DEFAULTS = {"rate": 0.5}
    _UI_DEFAULTS = dict(t2_rate=0.5)
    BUILTIN = {"other": {"rate": 0.9}, "calm": {"rate": 0.2}}
    COMMAND_HELP = {"toy2.zap": ("e", "Zap")}

    def panel_spec(self):
        return [Section("TEMPLATES", [PresetList()]),
                Section("TWO", [Slider("Rate", "t2_rate", 0.0, 1.0,
                                       save_key="rate", tip="How fast.")])]

    def commands(self):
        return {"toy2.zap": Command("toy2.zap", "Zap", "e", lambda: None)}

    def safe_look(self):
        return "other"

    def step(self, frame, audio, dt):
        return frame[:, :, ::-1].copy()


class Rig:
    """A headless Host with a ControlCore, on the Toy modes by default."""

    def __init__(self, tmp_path, monkeypatch=None, mode=None, frames=60,
                 moving=True, registry=(Toy, Toy2)):
        if monkeypatch is not None and registry is not None:
            import dtouch.modes as modes
            monkeypatch.setattr(modes, "REGISTRY", list(registry))
        self.clock = Clock()
        self.src = ScriptSource(self.clock, moving=moving)
        self.host = Host(mode if mode is not None else Toy(), source=self.src,
                         res=(W, H), show=False, preset=None,
                         max_frames=frames, now=self.clock,
                         presets_path=str(tmp_path / "presets.json"),
                         state_path=str(tmp_path / "state.json"))
        self.host.scene_clock = self.clock
        self.core = ControlCore(self.host, clock=self.clock)
        self.out = {}
        self.said = []            # every hint toast, in order
        real = self.host.hud.toasts.hint

        def hint(text, *a, **kw):
            self.said.append(text)
            return real(text, *a, **kw)
        self.host.hud.toasts.hint = hint

    def at(self, frame, fn, key=None):
        """Run `fn` on the loop thread at `frame`; keep its return value
        under `key`."""
        def step():
            r = fn()
            if key is not None:
                self.out[key] = r
        self.src.at(frame, step)

    def run(self):
        return self.host.run()



class Live:
    """A toy instrument running on its own thread with a control server:
    what `lighteater run --headless` is, in-process. Use as a context
    manager."""

    def __init__(self, tmp_path, monkeypatch, **kw):
        from dtouch.server import ControlServer
        self.rig = Rig(tmp_path, monkeypatch, frames=None, **kw)
        self.host, self.core = self.rig.host, self.rig.core
        self.host.fps_cap = 200          # do not spin a core flat out
        # the loop's wall clock, not the frame-stepped test clock: the
        # server's callers live in real time
        self.core._clock = __import__("time").monotonic
        self.host.scene_clock = __import__("time").monotonic
        self.host._now = __import__("time").monotonic
        self.server = ControlServer(self.core, info={"mode": "toy",
                                                     "window": False,
                                                     "source": "synthetic"})
        self.thread = threading.Thread(target=self.host.run, daemon=True)

    def __enter__(self):
        self.thread.start()
        assert self.core.ready.wait(20)
        self.server.start()
        return self

    def __exit__(self, *exc):
        self.host.request_stop()
        self.thread.join(20)
        self.server.close()

    @property
    def session(self):
        return {"port": self.server.port, "token": self.server.token,
                "person_token": self.server.person_token,
                "pid": __import__("os").getpid()}
