"""Afterself is the mode once called Lag.

Everything a person or an agent sees says Afterself: the menu card, the
Stage tile, describe, the docs, the recipes and `--mode afterself`. The old
name still works everywhere it was ever typed or saved: `--mode lag`, a
`lag.*` parameter or command id, a `mode lag` request or cue, a recipe that
names lag, a state.json that last ran lag, and the looks a person saved
under lag. The Python modules keep their lag names.
"""
import importlib.util
import json
import os
import sys

import pytest

from dtouch import presets, renames
from dtouch.control import ControlCore
from dtouch.cue import parse_cues
from dtouch.modes import REGISTRY, mode_by_id
from dtouch.modes.lag import LagMode
from dtouch.shell import Host

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RUN_PY = os.path.join(ROOT, "experiments", "05-live-webcam", "run.py")
STATIC = os.path.join(ROOT, "dtouch", "gui_static")


def test_the_mode_is_afterself_and_lag_still_finds_it():
    assert LagMode.id == "afterself" and LagMode.title == "Afterself"
    assert mode_by_id("afterself") is LagMode
    assert mode_by_id("lag") is LagMode
    assert "lag" not in [m.id for m in REGISTRY]


@pytest.mark.parametrize("old, new", [
    ("lag", "afterself"), ("lag.depth", "afterself.depth"),
    ("lag.shape", "afterself.shape"), ("mode.lag", "mode.afterself"),
    ("afterself.depth", "afterself.depth"), ("physarum.gain", "physarum.gain"),
    ("mode.physarum", "mode.physarum"), ("flagship", "flagship"),
])
def test_old_ids_read_as_the_new_ones(old, new):
    assert renames.scoped(old) == new
    assert renames.mode_id("lag") == "afterself"
    assert renames.mode_id("chrome") == "chrome"


def test_the_commands_carry_the_new_name():
    assert set(LagMode.COMMAND_HELP) == {"afterself.shape", "afterself.flip"}


def _run_module():
    spec = importlib.util.spec_from_file_location("dtouch_run_afterself", RUN_PY)
    run = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(run)
    return run


@pytest.mark.parametrize("arg", ["afterself", "lag"])
def test_the_launcher_boots_afterself_by_either_name(monkeypatch, arg):
    run = _run_module()
    made = {}

    class FakeHost:
        def __init__(self, mode, **kw):
            made["mode"] = mode

        def run(self):
            pass

    monkeypatch.setattr(run, "Host", FakeHost)
    monkeypatch.setattr(sys, "argv", ["run.py", "--mode", arg])
    run.main()
    assert isinstance(made["mode"], LagMode)


def test_looks_saved_under_lag_load_as_afterself_looks(tmp_path):
    path = str(tmp_path / "presets.json")
    with open(path, "w") as fh:
        json.dump({"version": 2, "modes": {"lag": {
            "looks": {"my late": {"depth": 0.7}},
            "bank": {"2": "my late"}, "setlist": ["my late"]}}}, fh)
    looks = presets.load(path, mode="afterself", builtin=LagMode.BUILTIN)
    assert looks["my late"] == {"depth": 0.7}
    assert presets.bank(path, mode="afterself") == {"2": "my late"}
    assert presets.setlist(path, mode="afterself") == ["my late"]
    # the next save keeps them, now under the new name
    assert presets.save("another", {"depth": 0.2}, path, mode="afterself")
    with open(path) as fh:
        disk = json.load(fh)["modes"]
    assert "lag" not in disk
    assert set(disk["afterself"]["looks"]) == {"my late", "another"}


def test_a_file_with_both_names_keeps_the_newer_entry(tmp_path):
    path = str(tmp_path / "presets.json")
    with open(path, "w") as fh:
        json.dump({"version": 2, "modes": {
            "lag": {"looks": {"old": {"depth": 0.1}, "same": {"depth": 0.1}},
                    "bank": {"1": "old"}},
            "afterself": {"looks": {"same": {"depth": 0.9}}, "bank": {"3": "same"}}}}, fh)
    looks = presets.load(path, mode="afterself", builtin={})
    assert looks == {"old": {"depth": 0.1}, "same": {"depth": 0.9}}
    assert presets.bank(path, mode="afterself") == {"3": "same"}


def test_a_state_file_that_last_ran_lag_resumes_afterself(tmp_path):
    state = tmp_path / "s.json"
    state.write_text(json.dumps({"mode": "lag"}))
    host = Host(None, show=False, presets_path=str(tmp_path / "p.json"),
                state_path=str(state))
    assert mode_by_id(presets.load_state(str(state)).get("mode")) is LagMode
    assert ControlCore(host)._mode_class("lag") is LagMode
    assert ControlCore(host)._mode_class("Afterself") is LagMode


@pytest.mark.parametrize("saved", ["lag", "afterself"])
def test_a_state_file_that_last_ran_lag_keeps_its_look(tmp_path, saved):
    """The boot runs the Host itself: the saved look comes back under the
    old mode id as well as the new one."""
    from test_dithergirl import SyntheticSource
    state = tmp_path / "s.json"
    state.write_text(json.dumps({"mode": saved, "preset": "roots"}))
    host = Host(None, source=SyntheticSource(), res=(96, 54), show=False,
                preset=None, max_frames=1,
                presets_path=str(tmp_path / "p.json"), state_path=str(state))
    host.run()
    assert host.mode.id == "afterself"
    assert host.ui.preset_name == "roots"


def test_describe_names_afterself_and_its_ids(tmp_path):
    host = Host(None, show=False, presets_path=str(tmp_path / "p.json"),
                state_path=str(tmp_path / "s.json"))
    d = ControlCore(host).describe()
    assert "lag" not in d["modes"]
    m = d["modes"]["afterself"]
    assert m["title"] == "Afterself"
    assert "afterself.depth" in m["params"] and "afterself.layer" in m["params"]
    assert set(m["commands"]) == {"afterself.shape", "afterself.flip"}
    assert m["safe_look"] == "tracking web"


def test_cues_written_for_lag_play_on_afterself():
    cues = parse_cues([
        {"at": 0, "mode": "lag"},
        {"at": 1, "set": {"lag.depth": 0.4, "global.mirror": True}},
        {"at": 2, "ramp": {"lag.prism": 0.3}, "over": 1},
        {"at": 3, "do": "lag.flip"},
        {"at": 4, "do": "mode.lag"},
        {"at": 5, "look": "tracking web"},
    ])
    assert cues[0].value == "afterself"
    assert cues[1].value == {"afterself.depth": 0.4, "global.mirror": True}
    assert cues[2].value == {"afterself.prism": 0.3}
    assert cues[3].value == "afterself.flip"
    assert cues[4].value == "mode.afterself"
    assert cues[5].value == "tracking web"


def test_the_shipped_recipe_and_the_pages_say_afterself():
    with open(os.path.join(ROOT, "docs", "recipes", "arrive-late.json")) as fh:
        recipe = fh.read()
    assert json.loads(recipe)["mode"] == "afterself"
    assert "lag" not in recipe.lower()
    with open(os.path.join(STATIC, "shared", "hints.json")) as fh:
        hints = json.load(fh)
    assert "afterself" in hints["hero"] and "lag" not in hints["hero"]
    with open(os.path.join(STATIC, "shared", "thumbs", "index.json")) as fh:
        index = json.load(fh)["looks"]
    assert "afterself" in index and "lag" not in index
    with open(os.path.join(STATIC, "skins", "stage", "words.js")) as fh:
        words = fh.read()
    assert "afterself: {" in words and "lag:" not in words and "'lag." not in words
