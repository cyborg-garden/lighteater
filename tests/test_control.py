"""ControlCore (dtouch.control): the network-free control surface.

Most tests run a headless Host on the toy modes in tests/rig.py and make
their calls from the loop thread, where the core answers at once. The inbox
tests call from another thread and from before the loop starts.
"""
import io
import json
import threading

import numpy as np
import pytest
from PIL import Image

from dtouch import control as control_mod
from dtouch.control import ControlCore
from dtouch.modes import REGISTRY as REAL_MODES
from dtouch.params import SLEW_FULL_RANGE_S
from dtouch.shell import HANDBACK_KEY, SCENE_COOLDOWN_S, Host

from rig import FPS, H, W, Rig, Toy, Toy2


@pytest.fixture
def rig(tmp_path, monkeypatch):
    return Rig(tmp_path, monkeypatch)


# ---------------------------------------------------------------- describe

def test_describe_before_the_loop_runs_lists_every_real_mode(tmp_path):
    host = Host(None, show=False, presets_path=str(tmp_path / "p.json"),
                state_path=str(tmp_path / "s.json"))
    d = ControlCore(host).describe()
    json.dumps(d)                                   # it is plain JSON
    assert d["running"] is False and d["protocol"] == 1
    assert set(d["modes"]) == {m.id for m in REAL_MODES}
    for mid, mode in d["modes"].items():
        assert mode["title"] and mode["about"] and mode["safe_look"]
        assert mode["looks"] and all(l["builtin"] for l in mode["looks"])
        assert mode["params"], mid
        for pid, p in mode["params"].items():
            assert pid == p["id"] and pid.startswith(mid + ".")
            assert "_idx" not in pid
    assert d["limits"]["flash_limiter"] == {"max_flashes_per_s": 3,
                                            "can_disable": False}


def test_a_look_row_says_whether_the_look_turns_the_glitch_rack_on(tmp_path):
    path = tmp_path / "p.json"
    path.write_text(json.dumps({"version": 2, "modes": {"physarum": {"looks": {
        "mine": {"signal": {"glitch": True}},
        "plain": {"signal": "not a block"}}}}}))
    host = Host(None, show=False, presets_path=str(path),
                state_path=str(tmp_path / "s.json"))
    d = ControlCore(host).describe()
    glitch = {m: {l["name"]: l["glitch"] for l in mode["looks"]}
              for m, mode in d["modes"].items()}
    assert glitch["dithergirl"]["CCCCCC"] is True
    assert glitch["dithergirl"]["classic"] is False
    assert glitch["physarum"]["mine"] is True
    assert glitch["physarum"]["plain"] is False
    assert not any(glitch["physarum"][n] for n in ("inkblot", "veinwork"))


def test_every_parameter_has_a_type_a_default_and_a_one_line_tip(tmp_path):
    host = Host(None, show=False, presets_path=str(tmp_path / "p.json"),
                state_path=str(tmp_path / "s.json"))
    d = ControlCore(host).describe()
    params = dict(d["shared"]["params"])
    for mode in d["modes"].values():
        params.update(mode["params"])
    assert len(params) >= 70
    for pid, p in params.items():
        assert p["type"] in ("slider", "toggle", "cycle", "number"), pid
        assert p["tip"] and "\n" not in p["tip"], pid
        assert p["label"], pid
        if p["type"] == "slider":
            assert p["min"] < p["max"], pid
            assert p["default"] is not None, pid
            assert p["min"] <= p["default"] <= p["max"], pid
            assert p["max_slew_per_s"] > 0, pid
        if p["type"] == "cycle":
            assert p["options"], pid
            assert p["default"] in p["options"], pid       # by value
            assert not isinstance(p["default"], bool), pid
        if p["type"] == "toggle":
            assert isinstance(p["default"], bool), pid


def test_cycles_speak_values_not_indexes(tmp_path):
    host = Host(None, show=False, presets_path=str(tmp_path / "p.json"),
                state_path=str(tmp_path / "s.json"))
    d = ControlCore(host).describe()
    body = d["modes"]["physarum"]["params"]["physarum.point_fg"]
    assert body["options"] == ["veins", "cells", "fingers", "haze", "web",
                               "storm"]
    assert body["default"] == "fingers"
    algo = d["modes"]["dithergirl"]["params"]["dithergirl.algorithm"]
    assert "Floyd-Steinberg" in algo["options"]


def test_the_state_the_panel_hides_is_addressable(tmp_path):
    host = Host(None, show=False, presets_path=str(tmp_path / "p.json"),
                state_path=str(tmp_path / "s.json"))
    d = ControlCore(host).describe()
    ph = d["modes"]["physarum"]["params"]
    assert ph["physarum.ink_paper"]["type"] == "toggle"
    assert ph["physarum.ink_paper"]["agent_only"] is True
    assert ph["physarum.ink_fold"]["options"] == [0, 2, 4, 6]
    shared = d["shared"]["params"]
    assert shared["global.autopilot"]["agent_only"] is True
    assert shared["global.overlay"]["options"] == ["hidden", "hud", "panel"]
    assert shared["global.blackout"]["type"] == "toggle"
    # the shell's own rows are global wherever a mode's panel draws them
    assert "global.mirror" in shared and "global.res" in shared
    assert shared["global.res"]["locked"]
    assert "signal.glitch" in shared and "signal.chroma" in shared
    assert shared["signal.chroma"]["needs"] == "signal.glitch"


def test_every_mode_lists_its_commands_with_help(tmp_path):
    host = Host(None, show=False, presets_path=str(tmp_path / "p.json"),
                state_path=str(tmp_path / "s.json"))
    d = ControlCore(host).describe()
    cmds = d["modes"]["physarum"]["commands"]
    assert cmds["physarum.burst"] == {"help": "Spawn burst on the subject",
                                      "key": "b", "agent": True}
    assert set(d["modes"]["bender"]["commands"]) == {
        "bender.effect", "bender.amount", "bender.split", "bender.copy",
        "bender.sort", "bender.long"}
    assert d["modes"]["dithergirl"]["commands"] == {}


@pytest.mark.parametrize("cls", REAL_MODES, ids=lambda c: c.id)
def test_the_static_command_table_matches_what_the_mode_registers(cls, tmp_path):
    """COMMAND_HELP is what describe prints before a mode has started; it
    must be exactly what `commands()` registers once it has."""
    from rig import ScriptSource, Clock
    host = Host(cls(), source=ScriptSource(Clock()), res=(W, H), show=False,
                preset=None, max_frames=2,
                presets_path=str(tmp_path / "p.json"),
                state_path=str(tmp_path / "s.json"))
    host.run()
    try:
        live = {name: (c.key, c.label)
                for name, c in host.mode.commands().items()}
        assert live == dict(cls.COMMAND_HELP)
    finally:
        (getattr(host.mode, "really_stop", None) or host.mode.stop)()


def test_describe_while_running_carries_live_values(rig):
    rig.at(3, rig.core.describe, "d")
    rig.run()
    d = rig.out["d"]
    json.dumps(d)
    assert d["running"] is True
    assert d["active"] == {"mode": "toy", "look": "plain"}
    toy = d["modes"]["toy"]
    assert toy["active"] is True and d["modes"]["toy2"]["active"] is False
    assert toy["params"]["toy.gain"]["value"] == 1.0
    assert toy["params"]["toy.depth"]["visible"] is False     # gated off
    assert toy["params"]["toy.depth"]["gated"] is True
    assert "value" not in d["modes"]["toy2"]["params"]["toy2.rate"]
    assert [l["name"] for l in toy["looks"]] == ["plain", "hot"]
    assert toy["commands"]["toy.poke"]["takes_flash_budget"] is True
    shell = d["shared"]["commands"]
    assert shell["output.blackout"]["help"] == "Blackout"
    assert shell["app.quit"]["agent"] is False and shell["app.quit"]["why"]
    assert shell["pilot.handback"]["key"] == HANDBACK_KEY
    assert d["pilot"]["pilot"] == "agent"
    assert d["pilot"]["handback"] == {"key": "T",
                                      "command": "lighteater handback"}
    assert d["shared"]["params"]["global.autopilot"]["value"] is False


def test_a_headless_host_with_control_wires_the_whole_registry(rig):
    rig.run()
    for name in ("output.blackout", "preset.panic", "toy.poke", "menu.open",
                 "pilot.handback"):
        assert rig.host.reg.get(name) is not None, name


# ------------------------------------------------------------- get and set

def test_get_reads_one_value_or_all_of_them(rig):
    rig.at(2, lambda: rig.core.get("toy.gain"), "one")
    rig.at(2, lambda: rig.core.get(), "all")
    rig.run()
    assert rig.out["one"]["value"] == 1.0 and rig.out["one"]["type"] == "slider"
    values = rig.out["all"]["values"]
    assert values["toy.shape"] == "bars" and values["toy.invert"] is False
    assert values["global.overlay"] == "hud"


def test_the_full_get_says_which_controls_act_now(rig):
    """A view keeps its gated rows in step from one read: Depth acts only
    while Invert is on."""
    rig.at(2, lambda: rig.core.get(), "before")
    rig.at(3, lambda: rig.core.set("toy.invert", True, actor="human"))
    rig.at(30, lambda: rig.core.get(), "after")
    rig.run()
    before, after = rig.out["before"], rig.out["after"]
    assert set(before["visible"]) == set(before["values"])
    assert before["visible"]["toy.depth"] is False
    assert before["visible"]["toy.gain"] is True
    assert after["values"]["toy.invert"] is True
    assert after["visible"]["toy.depth"] is True


def test_a_small_slider_move_applies_at_once(rig):
    rig.at(2, lambda: rig.core.set("toy.gain", 1.02), "r")
    rig.at(3, lambda: rig.core.get("toy.gain"), "g")
    rig.run()
    r = rig.out["r"]
    assert r["ok"] and r["result"] == "applied"
    assert r["message"] == "applied: toy.gain = 1.02"
    assert rig.out["g"]["value"] == pytest.approx(1.02)


def test_a_big_slider_move_becomes_a_slew_limited_glide(rig):
    seen = []
    rig.at(2, lambda: rig.core.set("toy.gain", 2.0), "r")
    for f in range(2, 50):
        rig.at(f, lambda: seen.append(rig.host.ui.toy_gain))
    rig.run()
    r = rig.out["r"]
    assert r["result"] == "gliding"
    # the whole range takes SLEW_FULL_RANGE_S, and this is half of it
    assert r["lands_in_s"] == pytest.approx(SLEW_FULL_RANGE_S / 2, abs=0.01)
    assert "slew limit" in r["message"]
    steps = np.diff(seen)
    per_frame = (2.0 / SLEW_FULL_RANGE_S) / FPS
    assert steps.max() <= per_frame * 1.01          # never faster than the limit
    assert seen[-1] == 2.0                          # and it lands exactly
    assert seen[10] < 1.5


def test_a_glide_time_longer_than_the_limit_is_honoured(rig):
    rig.at(2, lambda: rig.core.set("toy.gain", 1.5, glide_seconds=1.5), "r")
    rig.at(30, lambda: rig.core.get("toy.gain"), "mid")
    rig.at(55, lambda: rig.core.get("toy.gain"), "end")
    rig.run()
    assert rig.out["r"]["lands_in_s"] == pytest.approx(1.5)
    assert "slew limit" not in rig.out["r"]["message"]
    mid = rig.out["mid"]
    assert 1.2 < mid["value"] < 1.4
    assert mid["gliding_to"] == 1.5 and mid["lands_in_s"] > 0
    assert rig.out["end"]["value"] == 1.5 and "gliding_to" not in rig.out["end"]


def test_a_new_set_replaces_the_glide_in_flight(rig):
    rig.at(2, lambda: rig.core.set("toy.gain", 2.0))
    rig.at(8, lambda: rig.core.set("toy.gain", 0.9, glide_seconds=0.2), "r")
    rig.at(40, lambda: rig.core.get("toy.gain"), "g")
    rig.run()
    assert rig.out["r"]["result"] == "gliding"
    assert rig.out["g"]["value"] == pytest.approx(0.9)


def test_a_stepped_slider_glides_in_whole_steps_and_never_oscillates(rig):
    seen = []
    rig.at(2, lambda: rig.core.set("toy.bits", 4), "r")
    for f in range(2, 58):
        rig.at(f, lambda: seen.append(rig.host.ui.toy_bits))
    rig.run()
    assert rig.out["r"]["result"] == "gliding"
    assert set(seen) <= {2.0, 3.0, 4.0}
    assert all(b >= a for a, b in zip(seen, seen[1:]))
    assert seen[-1] == 4.0


def test_out_of_range_is_clamped_and_the_reply_says_so(rig):
    rig.at(2, lambda: rig.core.set("toy.gain", 9), "r")
    rig.run()
    r = rig.out["r"]
    assert r["ok"] and r["clamped"] is True and r["target"] == 2.0
    assert "clamped" in r["message"]


@pytest.mark.parametrize("pid,bad,word", [
    ("toy.gain", "loud", "number"),
    ("toy.gain", float("nan"), "finite"),
    ("toy.gain", True, "number"),
    ("toy.invert", "maybe", "on or off"),
    ("toy.shape", "triangles", "bars, dots, noise"),
    ("toy.shape", 1, "bars, dots, noise"),          # an index is not a value
])
def test_a_value_the_control_cannot_take_is_refused_with_what_it_can(
        rig, pid, bad, word):
    rig.at(2, lambda: rig.core.set(pid, bad), "r")
    rig.run()
    r = rig.out["r"]
    assert r["ok"] is False and r["result"] == "refused"
    assert r["error"] == "bad_value" and word in r["reason"]


def test_a_cycle_is_set_by_value_whatever_the_case(rig):
    rig.at(2, lambda: rig.core.set("toy.shape", "NOISE"), "r")
    rig.at(4, lambda: rig.core.get("toy.shape"), "g")
    rig.run()
    assert rig.out["r"]["result"] == "applied"
    assert rig.out["g"]["value"] == "noise"
    assert rig.host.ui.toy_shape_idx == 2


@pytest.mark.parametrize("text,want", [("on", True), ("true", True),
                                       ("1", True), ("off", False)])
def test_a_toggle_takes_cli_text(tmp_path, monkeypatch, text, want):
    rig = Rig(tmp_path, monkeypatch, frames=30)
    rig.at(1, lambda: rig.core.set("toy.invert", True))
    rig.at(20, lambda: rig.core.set("toy.invert", text), "r")
    rig.run()
    assert rig.out["r"]["ok"]
    assert rig.host.ui.toy_invert is want


def test_setting_what_is_already_so_says_so(rig):
    rig.at(2, lambda: rig.core.set("toy.shape", "bars"), "r")
    rig.run()
    assert rig.out["r"]["unchanged"] is True
    assert "already bars" in rig.out["r"]["message"]


def test_an_unknown_id_suggests_the_near_ones(rig):
    rig.at(2, lambda: rig.core.set("toy.gian", 1), "r")
    rig.run()
    r = rig.out["r"]
    assert r["error"] == "unknown_id" and r["did_you_mean"] == ["toy.gain"]


def test_another_modes_parameter_names_the_mode_to_switch_to(rig):
    rig.at(2, lambda: rig.core.set("toy2.rate", 0.3), "r")
    rig.run()
    r = rig.out["r"]
    assert r["error"] == "wrong_mode" and r["needs_mode"] == "toy2"
    assert "Second Toy" in r["reason"] and "mode toy2" in r["reason"]


def test_a_gated_control_is_set_and_the_reply_says_it_is_idle(rig):
    rig.at(2, lambda: rig.core.set("toy.depth", 0.55), "r")
    rig.at(2, lambda: rig.core.set("signal.chroma", 12.0), "c")
    rig.run()
    assert rig.out["r"]["ok"] and rig.out["r"]["inactive"] is True
    assert "does nothing in the current state" in rig.out["r"]["message"]
    assert rig.out["c"]["needs"] == "signal.glitch"
    assert "until signal.glitch is on" in rig.out["c"]["message"]


def test_output_size_is_not_an_agents_to_change(rig):
    rig.at(2, lambda: rig.core.set("global.res", "4K"), "r")
    rig.run()
    assert rig.out["r"]["error"] == "locked"
    assert rig.host.res == (W, H)


def test_an_agent_cannot_open_the_microphone(rig):
    rig.at(2, lambda: rig.core.set("global.audio", True), "set")
    rig.at(2, lambda: rig.core.do("audio.toggle"), "do")
    rig.run()
    assert rig.out["set"]["error"] == "needs_a_person"
    assert rig.out["do"]["error"] == "not_for_agents"
    assert rig.host.ui.audio is False and rig.host.mic is None


# ------------------------------------------------- the shared flash budget

def test_switches_take_the_flash_budget_one_every_half_second(rig):
    c = rig.core
    landed = {}
    rig.at(4, lambda: c.set("toy.shape", "dots"), "a")
    rig.at(4, lambda: c.set("toy.invert", True), "b")
    rig.at(4, lambda: c.set("toy.shape", "noise"), "c")
    for f in range(4, 50):
        def look(f=f):
            ui = rig.host.ui
            if ui.toy_invert and "invert" not in landed:
                landed["invert"] = f
            if ui.toy_shape_idx == 2 and "noise" not in landed:
                landed["noise"] = f
        rig.at(f, look)
    rig.at(50, lambda: c.watch(), "w")
    rig.run()
    assert rig.out["a"]["result"] == "applied"
    b, cc = rig.out["b"], rig.out["c"]
    assert b["result"] == "deferred" and cc["result"] == "deferred"
    assert b["lands_in_s"] == pytest.approx(SCENE_COOLDOWN_S, abs=0.05)
    assert cc["lands_in_s"] == pytest.approx(2 * SCENE_COOLDOWN_S, abs=0.05)
    half = SCENE_COOLDOWN_S * FPS
    assert landed["invert"] - 4 >= half - 1         # not before its turn
    assert landed["noise"] - landed["invert"] >= half - 1
    # in order, and each landing is said in the feed
    events = [e for e in rig.out["w"]["events"] if e["event"] == "landed"]
    assert [e["what"] for e in events] == ["set toy.invert on",
                                           "set toy.shape noise"]


def test_the_queue_of_waiting_changes_is_bounded(rig):
    c = rig.core
    replies = []
    rig.at(4, lambda: replies.append(c.set("toy.shape", "dots")))
    for i in range(control_mod.SCENE_QUEUE_MAX + 2):
        # none of these has landed yet, so each one is a real change
        rig.at(4, lambda: replies.append(c.set("toy.invert", True)))
    rig.run()
    assert replies[0]["result"] == "applied"
    refused = [r for r in replies if not r["ok"]]
    assert refused and all(r["error"] == "busy" for r in refused)
    assert sum(r["result"] == "deferred" for r in replies) == \
        control_mod.SCENE_QUEUE_MAX


def test_a_human_key_and_an_agent_change_share_the_one_budget(rig):
    """A person's look recall stamps the budget; the agent's switch right
    after it waits its turn."""
    rig.at(4, lambda: rig.host.scene_ready(), "human")
    rig.at(4, lambda: rig.core.set("toy.invert", True), "agent")
    rig.run()
    assert rig.out["human"] is True
    assert rig.out["agent"]["result"] == "deferred"


# ------------------------------------------------------ looks, modes, do

def test_a_look_is_recalled_through_the_ordinary_mailbox(rig):
    rig.at(4, lambda: rig.core.look("hot"), "r")
    rig.at(8, lambda: rig.core.status(), "st")
    rig.run()
    assert rig.out["r"]["result"] == "applied" and rig.out["r"]["look"] == "hot"
    assert rig.out["st"]["look"] == "hot"
    assert rig.host.ui.toy_gain == 1.8 and rig.host.ui.toy_shape_idx == 1


def test_a_look_in_another_mode_switches_there_first(rig):
    rig.at(4, lambda: rig.core.look("calm"), "r")
    rig.at(50, lambda: rig.core.status(), "st")
    rig.run()
    r = rig.out["r"]
    assert r["ok"] and r["switches_mode"] is True and r["mode"] == "toy2"
    assert rig.out["st"]["mode"] == "toy2" and rig.out["st"]["look"] == "calm"
    assert rig.host.ui.t2_rate == pytest.approx(0.2)


def test_an_unknown_look_lists_the_ones_here(rig):
    rig.at(4, lambda: rig.core.look("ho"), "r")
    rig.run()
    r = rig.out["r"]
    assert r["error"] == "unknown_look" and r["looks"] == ["plain", "hot"]
    assert r["did_you_mean"] == ["hot"]


@pytest.mark.parametrize("name", ["toy2", "Second Toy", "SECOND TOY"])
def test_mode_switches_by_id_or_title(tmp_path, monkeypatch, name):
    rig = Rig(tmp_path, monkeypatch, frames=30)
    rig.at(4, lambda: rig.core.mode(name), "r")
    rig.at(20, lambda: rig.core.status(), "st")
    rig.run()
    assert rig.out["r"]["ok"] and rig.out["r"]["mode"] == "toy2"
    assert rig.out["st"]["mode"] == "toy2"
    assert rig.out["st"]["look"] == "other"          # its safe look


def test_mode_accepts_the_launchers_old_name_for_particles(tmp_path):
    host = Host(None, show=False, presets_path=str(tmp_path / "p.json"),
                state_path=str(tmp_path / "s.json"))
    assert ControlCore(host)._mode_class("flow").id == "particles"
    assert ControlCore(host)._mode_class("Circuit Bender").id == "bender"


def test_an_unknown_mode_and_the_current_mode(rig):
    rig.at(4, lambda: rig.core.mode("nope"), "bad")
    rig.at(4, lambda: rig.core.mode("toy"), "same")
    rig.run()
    assert rig.out["bad"]["error"] == "unknown_mode"
    assert rig.out["bad"]["modes"] == ["toy", "toy2"]
    assert rig.out["same"]["unchanged"] is True


def test_do_runs_a_named_command(rig):
    rig.at(4, lambda: rig.core.do("toy.poke"), "r")
    rig.at(4, lambda: rig.core.do("output.blackout"), "black")
    rig.at(6, lambda: rig.core.status(), "st")
    rig.run()
    assert rig.out["r"]["result"] == "applied"
    assert rig.out["r"]["help"] == "Poke"
    assert rig.host.mode.poked == 1
    assert rig.out["black"]["result"] == "applied"   # a free command: at once
    assert rig.out["st"]["blackout"] is True


def test_a_gated_command_waits_for_the_budget(rig):
    rig.at(4, lambda: rig.core.set("toy.invert", True))
    rig.at(4, lambda: rig.core.do("toy.flip"), "r")
    rig.at(5, lambda: rig.host.ui.toy_shape_idx, "before")
    rig.at(30, lambda: rig.host.ui.toy_shape_idx, "after")
    rig.run()
    assert rig.out["r"]["result"] == "deferred"
    assert rig.out["before"] == 0 and rig.out["after"] == 1


@pytest.mark.parametrize("name,error", [
    ("app.quit", "not_for_agents"),
    ("pilot.handback", "not_for_agents"),
    ("preset.save", "not_for_agents"),
    ("param.up", "not_for_agents"),
    ("toy2.zap", "wrong_mode"),
    ("toy.pokee", "unknown_command"),
])
def test_commands_an_agent_may_not_run_say_why(rig, name, error):
    rig.at(4, lambda: rig.core.do(name), "r")
    rig.run()
    r = rig.out["r"]
    assert r["ok"] is False and r["error"] == error and r["reason"]
    assert rig.host.ps.quit is False


# ----------------------------------------------------------- the pilot lease

def test_a_human_scene_key_pauses_the_agent_until_hand_back(rig):
    c, host = rig.core, rig.host
    rig.at(3, lambda: c.set("toy.gain", 1.2, glide_seconds=3), "before")
    rig.at(6, lambda: host._route_key(ord("]")))       # a person steps a look
    rig.at(7, lambda: c.set("toy.gain", 0.4), "paused")
    rig.at(7, lambda: c.look("hot"), "look")
    rig.at(7, lambda: c.mode("toy2"), "mode")
    rig.at(7, lambda: c.do("toy.poke"), "do")
    rig.at(8, lambda: c.status(), "st")
    rig.at(20, lambda: host._route_key(ord(HANDBACK_KEY)))
    rig.at(21, lambda: c.status(), "st2")
    rig.at(21, lambda: c.set("toy.gain", 1.01), "after")
    rig.run()
    assert rig.out["before"]["result"] == "gliding"
    for key in ("paused", "look", "mode", "do"):
        r = rig.out[key]
        assert r["ok"] is False and r["error"] == "paused", key
        assert r["pilot"] == "human"
        assert "a person is flying" in r["reason"]
        assert r["handed_back_at"] is None
        assert r["handback"] == {"key": "T", "command": "lighteater handback"}
        assert "hands back" in r["hint"]
    assert rig.out["paused"]["human_last_touch_s"] == pytest.approx(1 / FPS,
                                                                    abs=0.1)
    st = rig.out["st"]
    assert st["pilot"] == "human"
    assert st["human_last_touch"]["what"] == "key"
    assert st["human_last_touch"]["ago_s"] < 0.2
    assert st["glides"] == {}                  # the agent's glide stopped
    assert rig.host.mode.poked == 0
    assert rig.out["st2"]["pilot"] == "agent"
    assert rig.out["st2"]["handed_back_at"]["ago_s"] < 0.2
    assert rig.out["after"]["ok"]                  # the agent may write again
    assert "agent paused - you have it (T hands back)" in rig.said
    assert "agent has the controls" in rig.said


def test_a_cast_key_does_not_take_the_controls(rig):
    """Casts and toggles lean on the picture without taking it over: the
    same rule the autopilot follows."""
    rig.at(3, lambda: rig.core.set("toy.gain", 1.01))
    rig.at(5, lambda: rig.host._route_key(ord("w")))       # toy.poke
    rig.at(5, lambda: rig.host._route_key(ord("g")))       # glitch toggle
    rig.at(6, lambda: rig.core.status(), "st")
    rig.run()
    assert rig.host.mode.poked == 1
    assert rig.out["st"]["pilot"] == "agent"


def test_a_panel_click_and_a_menu_pick_take_the_controls(tmp_path, monkeypatch):
    import cv2
    for touch, what in (
            (lambda h: h._on_mouse(cv2.EVENT_LBUTTONDOWN, 5, 5, 0), "mouse"),
            (lambda h: h._menu_commit("toy", False), "menu")):
        rig = Rig(tmp_path, monkeypatch, frames=12)
        rig.at(4, lambda rig=rig, touch=touch: touch(rig.host))
        rig.at(6, lambda rig=rig: rig.core.status(), "st")
        rig.run()
        assert rig.out["st"]["pilot"] == "human", what
        assert rig.out["st"]["human_last_touch"]["what"] == what


def test_the_agent_cannot_hand_the_controls_to_itself(rig):
    c = rig.core
    rig.at(4, lambda: rig.host._route_key(ord("]")))
    rig.at(5, lambda: c.handback(actor="agent"), "agent")
    rig.at(5, lambda: c.do("pilot.handback"), "do")
    rig.at(6, lambda: c.status(), "st")
    rig.at(7, lambda: c.handback(), "human")
    rig.at(8, lambda: c.status(), "st2")
    rig.run()
    assert rig.out["agent"]["error"] == "not_for_agents"
    assert rig.out["do"]["error"] == "not_for_agents"
    assert rig.out["st"]["pilot"] == "human"
    assert rig.out["human"]["ok"] and rig.out["human"]["was_human"] is True
    assert rig.out["st2"]["pilot"] == "agent"


def test_a_human_touch_drops_changes_still_waiting_on_the_budget(rig):
    c = rig.core
    rig.at(4, lambda: c.set("toy.shape", "dots"))
    rig.at(4, lambda: c.set("toy.invert", True), "queued")
    rig.at(5, lambda: rig.host._route_key(ord("]")))
    rig.at(40, lambda: c.watch(), "w")
    rig.run()
    assert rig.out["queued"]["result"] == "deferred"
    assert rig.host.ui.toy_invert is False              # it never landed
    touch = [e for e in rig.out["w"]["events"] if e["event"] == "human_touch"]
    assert touch[0]["changes_dropped"] == ["set toy.invert on"]


def test_a_client_acting_for_the_person_is_a_human_touch(rig):
    """Another view (a GUI) sends actor=human: it is never refused, it moves
    without the agent's slew limit, and it takes the controls."""
    c = rig.core
    rig.at(4, lambda: c.set("toy.gain", 2.0, actor="human"), "r")
    rig.at(5, lambda: c.set("toy.gain", 0.5), "agent")
    rig.run()
    assert rig.out["r"]["result"] == "applied" and rig.host.ui.toy_gain == 2.0
    assert rig.out["agent"]["error"] == "paused"


def test_no_agent_no_toast(rig):
    """A person who never uses an agent is told nothing about one."""
    rig.at(4, lambda: rig.host._route_key(ord("]")))
    rig.run()
    assert not any("agent" in s for s in rig.said)


def test_the_autopilot_is_a_pilot_too(rig):
    c = rig.core
    rig.at(4, lambda: c.set("global.autopilot", True), "on")
    rig.at(5, lambda: c.status(), "st")
    rig.at(5, lambda: c.set("toy.gain", 0.4), "blocked")
    rig.at(6, lambda: c.set("global.autopilot", False), "off")
    rig.at(7, lambda: c.set("toy.gain", 1.01), "free")
    rig.run()
    assert rig.out["on"]["result"] == "applied"
    assert rig.out["st"]["pilot"] == "auto"
    assert rig.out["blocked"]["error"] == "autopilot"
    assert "set global.autopilot off" in rig.out["blocked"]["reason"]
    assert rig.out["off"]["result"] == "applied"
    assert rig.out["free"]["result"] == "applied"


# -------------------------------------------------- agent-only parameters

def test_the_overlay_state_is_a_parameter(rig):
    from dtouch.hud import OverlayState
    c = rig.core
    rig.at(4, lambda: c.set("global.overlay", "hidden"), "h")
    rig.at(5, lambda: rig.host.overlay, "was")
    rig.at(6, lambda: c.set("global.overlay", "panel"), "p")
    rig.run()
    assert rig.out["h"]["result"] == "applied"
    assert rig.out["was"] is OverlayState.HIDDEN
    assert rig.host.overlay is OverlayState.PANEL and rig.host.ui.open is True


def test_blackout_goes_on_at_once_and_comes_off_after_its_hold(rig):
    c = rig.core
    rig.at(4, lambda: c.set("toy.shape", "dots"))          # the budget is busy
    rig.at(4, lambda: c.set("global.blackout", True), "on")
    rig.at(5, lambda: c.get("global.blackout"), "g")
    rig.at(6, lambda: c.set("global.blackout", False), "early")
    rig.at(40, lambda: c.set("global.blackout", False), "off")
    rig.at(41, lambda: c.get("global.blackout"), "g2")
    rig.run()
    assert rig.out["on"]["result"] == "applied"            # a safety cut
    assert rig.out["g"]["value"] is True
    assert rig.out["early"]["result"] in ("deferred", "refused")
    assert rig.out["off"]["result"] == "applied"
    assert rig.out["g2"]["value"] is False


def test_physarum_ink_paper_and_fold_are_set_by_id(tmp_path):
    from dtouch.modes.physarum import PhysarumMode
    rig = Rig(tmp_path, mode=PhysarumMode(), frames=40, registry=None)
    c = rig.core
    rig.at(3, lambda: c.set("physarum.ink_paper", True), "paper")
    rig.at(30, lambda: c.set("physarum.ink_fold", 4), "fold")
    rig.at(32, lambda: c.get("physarum.ink_fold"), "g")
    rig.at(32, lambda: c.set("physarum.ink_fold", 3), "bad")
    rig.at(33, lambda: c.set("physarum.point_fg", "storm"), "body")
    try:
        rig.run()
        m = rig.host.mode
        assert rig.out["paper"]["ok"] and m.ink_paper is True
        assert rig.out["fold"]["ok"] and m.ink_fold == 4
        assert rig.out["g"]["value"] == 4
        assert rig.out["bad"]["error"] == "bad_value"
        assert rig.out["bad"]["options"] == [0, 2, 4, 6]
        assert rig.out["body"]["ok"]
    finally:
        (getattr(rig.host.mode, "really_stop", None) or rig.host.mode.stop)()


# ------------------------------------------------------ status and snapshot

def test_status_says_what_is_on_and_who_is_flying(rig):
    rig.at(10, rig.core.status, "st")
    rig.run()
    st = rig.out["st"]
    json.dumps(st)
    for key in ("mode", "look", "fps", "pilot", "human_last_touch",
                "brightness", "motion", "frame", "res", "blackout",
                "recording", "flash_limiter", "cue"):
        assert key in st, key
    assert st["mode"] == "toy" and st["look"] == "plain"
    assert st["pilot"] == "agent" and st["human_last_touch"] is None
    assert st["frame"] == 10 and st["res"] == [W, H]
    assert 0.0 < st["brightness"] < 1.0
    assert st["motion"] > 0.0                       # the source moves
    assert st["flash_limiter"]["can_disable"] is False


def test_brightness_follows_the_picture_and_a_still_has_no_motion(
        tmp_path, monkeypatch):
    rig = Rig(tmp_path, monkeypatch, frames=40, moving=False)
    c = rig.core
    rig.at(5, c.status, "dim")
    rig.at(6, lambda: c.set("toy.gain", 2.0, actor="human"))
    rig.at(12, c.status, "bright")
    rig.run()
    assert rig.out["bright"]["brightness"] > 2 * rig.out["dim"]["brightness"]
    assert rig.out["dim"]["motion"] == 0.0


def test_snapshot_is_the_clean_output_frame(rig):
    """Post-FX and pre-overlay: the picture the recorder gets, not the
    window with its HUD."""
    frames = {}
    rig.at(9, lambda: rig.core.snapshot(), "png")
    rig.at(9, lambda: frames.setdefault("out", rig.host.last_out.copy()))
    rig.at(9, lambda: rig.core.snapshot(format="jpeg", max_width=96), "jpg")
    rig.run()
    png = rig.out["png"]
    assert png["ok"] and png["format"] == "png" and png["data"][:4] == b"\x89PNG"
    assert (png["width"], png["height"]) == (W, H)
    assert png["mode"] == "toy" and png["look"] == "plain"
    got = np.asarray(Image.open(io.BytesIO(png["data"])).convert("RGB"))
    assert np.array_equal(got, frames["out"])
    jpg = rig.out["jpg"]
    assert jpg["format"] == "jpeg" and jpg["data"][:2] == b"\xff\xd8"
    assert (jpg["width"], jpg["height"]) == (96, 54)


def test_snapshot_before_any_frame_says_so(rig):
    rig.core.post("snapshot")
    t = rig.core.post("snapshot")
    rig.run()
    assert t.reply["error"] == "no_frame"


# --------------------------------------------------------------- the inbox

def test_requests_posted_before_the_loop_are_handled_on_its_first_frame(rig):
    a = rig.core.post("set", id="toy.gain", value=1.03)
    b = rig.core.post("status")
    assert not a.done
    rig.run()
    assert a.reply["result"] == "applied"
    assert b.reply["frame"] == 0


def test_everything_posted_in_one_frame_is_drained_in_one_frame(rig):
    tickets = []

    def burst():
        for v in (1.01, 1.02, 1.03):
            tickets.append(rig.core.post("set", id="toy.gain", value=v))
        tickets.append(rig.core.post("status"))
    rig.at(5, burst)
    rig.run()
    assert all(t.done for t in tickets)
    assert tickets[-1].reply["frame"] == 6          # the very next drain
    assert rig.host.ui.toy_gain == pytest.approx(1.03)


def test_calls_from_another_thread_are_answered_on_the_loop_thread(
        tmp_path, monkeypatch):
    rig = Rig(tmp_path, monkeypatch, frames=None)
    core, host = rig.core, rig.host
    loop = threading.Thread(target=host.run, daemon=True)
    loop.start()
    try:
        assert core.ready.wait(20)
        assert core.status()["ok"]
        assert core.set("toy.gain", 1.02)["result"] == "applied"
        assert core.do("output.blackout")["ok"]
        assert core.do("toy.poke")["ok"]
        deadline = 200
        while host.mode.poked == 0 and deadline:
            core.status()
            deadline -= 1
        assert host.mode.threads == {loop.ident}     # never the caller's thread
        assert core.describe()["running"] is True
        snap = core.snapshot(format="jpeg")
        assert snap["ok"] and snap["data"][:2] == b"\xff\xd8"
    finally:
        assert core.stop()["ok"]
        loop.join(20)
    assert not loop.is_alive()
    assert core.status()["error"] == "not_running"
    assert core.post("status").reply["error"] == "not_running"


def test_stop_ends_a_headless_loop(rig):
    rig.host.max_frames = None
    rig.at(7, lambda: rig.core.stop(), "r")
    count, _ = rig.run()
    assert rig.out["r"]["ok"] and count == 8


def test_an_unknown_request_names_the_ones_there_are(rig):
    t = rig.core.post("launch_missiles")
    bad = rig.core.post("set", wrong="x")
    rig.run()
    assert t.reply["error"] == "unknown_op" and "describe" in t.reply["reason"]
    assert bad.reply["error"] == "bad_request"


def test_a_request_that_breaks_inside_is_a_reply_not_a_crash(rig, monkeypatch):
    def boom(*a, **k):
        raise RuntimeError("kaput")
    monkeypatch.setattr(rig.core, "_op_status", boom)
    t = rig.core.post("status")
    count, _ = rig.run()
    assert t.reply["error"] == "internal" and "kaput" in t.reply["reason"]
    assert count == 60                               # the show went on


# ------------------------------------------------------------------ events

def test_refusals_are_said_in_the_feed_and_watch_takes_a_cursor(rig):
    c = rig.core
    rig.at(4, lambda: c.set("toy.nope", 1))
    rig.at(4, lambda: c.set("toy.gain", 1.01))
    rig.at(5, lambda: c.watch(), "w1")
    rig.at(6, lambda: c.set("toy.gain", 1.02))
    rig.at(7, lambda: c.watch(since=rig.out["w1"]["seq"]), "w2")
    rig.run()
    kinds = [e["event"] for e in rig.out["w1"]["events"]]
    assert kinds == ["refused", "set"]
    assert rig.out["w1"]["events"][0]["error"] == "unknown_id"
    assert [e["event"] for e in rig.out["w2"]["events"]] == ["set"]
    assert rig.out["w2"]["status"]["mode"] == "toy"


# -------------------------------------------------------------------- cues

CUES = [
    {"at": 0, "set": {"toy.shape": "dots"}},
    {"at": 0.5, "ramp": {"toy.gain": 1.6}, "over": 0.5},
    {"at": 1.2, "do": "toy.poke", "note": "a cast"},
    {"at": 1.4, "look": "hot"},
]


def test_a_cue_list_plays_on_the_loop_clock(tmp_path, monkeypatch):
    rig = Rig(tmp_path, monkeypatch, frames=80)
    c = rig.core
    seen = {}
    rig.at(2, lambda: c.cue(CUES), "r")
    rig.at(10, lambda: seen.setdefault("shape", rig.host.ui.toy_shape_idx))
    rig.at(14, lambda: seen.setdefault("gain_before", rig.host.ui.toy_gain))
    rig.at(26, lambda: seen.setdefault("gain_mid", rig.host.ui.toy_gain))
    rig.at(36, lambda: seen.setdefault("gain_end", rig.host.ui.toy_gain))
    rig.at(36, lambda: seen.setdefault("poked", rig.host.mode.poked))
    rig.at(44, lambda: seen.setdefault("poked2", rig.host.mode.poked))
    rig.at(70, lambda: c.status(), "st")
    rig.at(70, lambda: c.watch(), "w")
    rig.run()
    assert rig.out["r"]["result"] == "playing"
    assert rig.out["r"]["cue"]["total"] == 4
    assert seen["shape"] == 1
    assert seen["gain_before"] == 1.0
    assert 1.0 < seen["gain_mid"] < 1.6
    assert seen["gain_end"] == pytest.approx(1.6)
    assert seen["poked"] == 0 and seen["poked2"] == 1
    assert rig.out["st"]["look"] == "hot"
    assert rig.out["st"]["cue"]["playing"] is False
    fired = [e for e in rig.out["w"]["events"] if e["event"] == "cue"]
    assert [e["index"] for e in fired] == [0, 1, 2, 3]
    assert rig.out["w"]["events"][-1]["event"] in ("cue_end", "landed", "look")


@pytest.mark.parametrize("cues,word", [
    ({"nope": 1}, "JSON list"),
    ([{"set": {"toy.gain": 1}}], "missing at"),
    ([{"at": -1, "look": "hot"}], "between"),
    ([{"at": 0}], "exactly one"),
    ([{"at": 0, "look": "hot", "mode": "toy"}], "exactly one"),
    ([{"at": 0, "ramp": {"toy.gain": 1}}], "over"),
    ([{"at": 0, "set": {}}], "ids to values"),
    ([{"at": 0, "look": "hot", "wat": 1}], "unknown key wat"),
    ([{"at": 0, "set": {"toy.nope": 1}}], "no parameter toy.nope"),
    ([{"at": 0, "set": {"toy.gain": "loud"}}], "number"),
    ([{"at": 0, "ramp": {"toy.shape": "dots"}, "over": 1}], "not a slider"),
    ([{"at": 0, "look": "nope"}], "no look nope"),
    ([{"at": 0, "mode": "nope"}], "no mode nope"),
    ([{"at": 0, "do": "nope"}], "no command nope"),
    ([{"at": 0, "do": "app.quit"}], "double press"),
    ([{"at": 0, "set": {"global.res": "4K"}}], "person"),
])
def test_a_bad_cue_list_is_refused_whole_with_the_problem(rig, cues, word):
    rig.at(2, lambda: rig.core.cue(cues), "r")
    rig.at(20, lambda: rig.core.status(), "st")
    rig.run()
    r = rig.out["r"]
    assert r["ok"] is False and r["error"] == "bad_cues"
    assert word in " ".join(r["problems"])
    assert rig.out["st"]["cue"]["playing"] is False


def test_cues_may_name_any_modes_parameters_and_looks(rig):
    cues = [{"at": 0, "mode": "toy2"}, {"at": 1, "set": {"toy2.rate": 0.7}},
            {"at": 2, "look": "calm"}, {"at": 3, "do": "toy2.zap"}]
    rig.at(2, lambda: rig.core.cue(cues, action="check"), "r")
    rig.run()
    assert rig.out["r"]["result"] == "checked" and rig.out["r"]["cues"] == 4


def test_a_check_says_the_same_length_play_does(rig):
    cues = [{"at": 0, "set": {"toy.gain": 0.5}},
            {"at": 2, "ramp": {"toy.gain": 1.5}, "over": 10},
            {"at": 5, "do": "toy.poke"}]
    rig.at(2, lambda: rig.core.cue(cues, action="check"), "check")
    rig.at(3, lambda: rig.core.cue(cues), "play")
    rig.run()
    assert rig.out["check"]["duration_s"] == 12.0
    assert "12.0 s" in rig.out["check"]["message"]
    assert rig.out["play"]["cue"]["duration_s"] == 12.0


def test_cue_writes_are_muted_while_a_person_flies_and_the_clock_runs(
        tmp_path, monkeypatch):
    rig = Rig(tmp_path, monkeypatch, frames=80)
    c = rig.core
    cues = [{"at": 0.5, "set": {"toy.shape": "dots"}},
            {"at": 1.5, "set": {"toy.shape": "noise"}}]
    rig.at(2, lambda: c.cue(cues), "r")
    rig.at(5, lambda: rig.host._route_key(ord("]")))        # the person takes over
    rig.at(30, lambda: rig.host._route_key(ord(HANDBACK_KEY)))
    rig.at(70, lambda: c.watch(), "w")
    rig.run()
    assert rig.host.ui.toy_shape_idx == 2          # the second cue landed
    fired = [e for e in rig.out["w"]["events"] if e["event"] == "cue"]
    assert fired[0]["results"] == ["refused"]      # the first was muted
    assert fired[1]["results"] in (["applied"], ["deferred"])


def test_cue_stop(rig):
    c = rig.core
    rig.at(2, lambda: c.cue([{"at": 1.0, "set": {"toy.shape": "dots"}}]))
    rig.at(5, lambda: c.cue(action="stop"), "r")
    rig.run()
    assert rig.out["r"]["ok"] and rig.host.ui.toy_shape_idx == 0


def test_describe_after_the_loop_has_ended_says_not_running(rig):
    rig.run()
    d = rig.core.describe()
    assert d["running"] is False and d["active"]["mode"] is None
    assert "value" not in d["modes"]["toy"]["params"]["toy.gain"]


# ------------------------------------------- the microphone asks every caller

class _FakeMic:
    opened = 0

    def __init__(self):
        self.available = False
        self.stopped = False

    def start(self):
        type(self).opened += 1

    def stop(self):
        self.stopped = True

    def levels(self):
        return None


@pytest.fixture
def fake_mic(monkeypatch):
    from dtouch import shell as shell_mod
    _FakeMic.opened = 0
    monkeypatch.setattr(shell_mod, "LiveMic", _FakeMic)
    return _FakeMic


@pytest.mark.parametrize("flag", [None, "0"])
def test_saying_human_does_not_open_the_microphone(rig, fake_mic, monkeypatch,
                                                   flag):
    """actor=human lifts the pilot lease. It is not the person's consent to
    a device: that is the A key in the window, or the launch's own yes."""
    if flag is not None:
        monkeypatch.setenv("LIGHTEATER_ALLOW_MIC", flag)
    c = rig.core
    rig.at(2, lambda: c.set("global.audio", True, actor="human"), "set")
    rig.at(4, lambda: c.do("audio.toggle", actor="human"), "do")
    rig.at(8, lambda: c.get("global.audio"), "g")
    rig.run()
    assert rig.out["set"]["ok"] is False
    assert rig.out["set"]["error"] == "needs_a_person"
    assert rig.out["do"]["ok"] is False
    assert rig.out["do"]["error"] == "needs_a_person"
    assert rig.out["g"]["value"] is False
    assert fake_mic.opened == 0 and rig.host.mic is None


def test_the_launchs_yes_lets_sound_react_on_and_anyone_may_turn_it_off(
        rig, fake_mic, monkeypatch):
    monkeypatch.setenv("LIGHTEATER_ALLOW_MIC", "1")
    c = rig.core
    rig.at(2, lambda: c.set("global.audio", True), "on")
    rig.at(6, lambda: rig.host.mic is not None, "open")
    rig.at(8, lambda: monkeypatch.delenv("LIGHTEATER_ALLOW_MIC"))
    rig.at(9, lambda: c.do("audio.toggle"), "off")       # off needs no consent
    rig.at(12, lambda: rig.host.mic, "closed")
    rig.run()
    assert rig.out["on"]["result"] == "applied" and rig.out["open"] is True
    assert rig.out["off"]["ok"] and rig.out["closed"] is None
    assert fake_mic.opened == 1


def test_the_a_key_in_the_window_is_the_persons_own_consent(rig, fake_mic):
    """No terminal, no flag: a person pressing A in the window still gets
    sound react, and is not asked twice."""
    rig.at(3, lambda: rig.host._route_key(ord("a")))
    rig.at(6, lambda: (rig.host.ui.audio, rig.host.mic is not None), "on")
    rig.at(8, lambda: rig.host._route_key(ord("a")))
    rig.at(11, lambda: (rig.host.ui.audio, rig.host.mic), "off")
    rig.run()
    assert rig.out["on"] == (True, True)
    assert rig.out["off"] == (False, None)
    assert fake_mic.opened == 1


def test_a_click_on_the_sound_react_row_is_the_persons_consent_too(
        rig, fake_mic, monkeypatch):
    import cv2
    host = rig.host

    def click():
        # what the panel does with a click on the Sound react row
        monkeypatch.setattr(host.ui, "on_mouse",
                            lambda *a, **k: setattr(host.ui, "audio", True))
        host._on_mouse(cv2.EVENT_LBUTTONDOWN, 5, 5, 0)
    rig.at(3, click)
    rig.at(6, lambda: (host.ui.audio, host.mic is not None), "on")
    rig.run()
    assert rig.out["on"] == (True, True) and fake_mic.opened == 1


def test_consent_zero_is_a_no_for_the_a_key_as_well(rig, fake_mic,
                                                    monkeypatch):
    monkeypatch.setenv("LIGHTEATER_ALLOW_MIC", "0")
    rig.at(3, lambda: rig.host._route_key(ord("a")))
    rig.at(6, lambda: (rig.host.ui.audio, rig.host.mic), "after")
    rig.run()
    assert rig.out["after"] == (False, None)
    assert fake_mic.opened == 0
    assert any("LIGHTEATER_ALLOW_MIC=0" in s for s in rig.said)


def test_nothing_that_sets_the_switch_gets_past_the_place_the_mic_opens(
        rig, fake_mic):
    """The check lives where the device is opened. A saved look can carry
    sound react, a launch flag can, a caller can write the state directly:
    without consent none of them reaches the microphone, and the switch
    goes back off so the panel does not say otherwise."""
    rig.at(3, lambda: setattr(rig.host.ui, "audio", True))
    rig.at(6, lambda: (rig.host.ui.audio, rig.host.mic), "after")
    rig.run()
    assert rig.out["after"] == (False, None)
    assert fake_mic.opened == 0
    assert any("microphone" in s for s in rig.said)


def test_a_look_that_carries_sound_react_does_not_open_the_mic_for_an_agent(
        tmp_path, monkeypatch, fake_mic):
    from dtouch import presets
    presets.save("loud", {"gain": 1.2, "shape": "bars", "audio": True},
                 path=str(tmp_path / "presets.json"), mode="toy")
    rig = Rig(tmp_path, monkeypatch)
    rig.at(3, lambda: rig.core.look("loud"), "look")
    rig.at(30, lambda: (rig.host.ui.audio, rig.host.mic), "after")
    rig.run()
    assert rig.out["look"]["ok"]
    assert rig.out["after"] == (False, None)
    assert fake_mic.opened == 0


# ----------------------------------------------------- a call that times out

def test_a_call_that_times_out_is_withdrawn_and_never_lands(rig):
    """A timeout used to be reported as refused while the request stayed in
    the inbox and landed when the loop came round: a client that retried
    acted twice."""
    c = rig.core
    r = c.call("set", timeout=0.05, id="toy.invert", value=True)
    assert r["ok"] is False and r["error"] == "timeout"
    assert r["withdrawn"] is True
    r2 = c.call("do", timeout=0.05, command="toy.poke")
    assert r2["error"] == "timeout"
    rig.at(5, lambda: c.watch(), "w")
    rig.run()
    assert rig.host.ui.toy_invert is False
    assert rig.host.mode.poked == 0
    assert not any(e["event"] in ("set", "do") for e in rig.out["w"]["events"])


def test_a_call_the_loop_has_already_picked_up_is_waited_for(rig, monkeypatch):
    """Withdrawing loses to the loop: once a request is being handled its
    real answer is the reply, however long the caller meant to wait."""
    import time
    c = rig.core
    release = threading.Event()
    real = c._op_do

    def slow_do(command, actor="agent"):
        release.wait(5)
        return real(command, actor=actor)
    monkeypatch.setattr(c, "_op_do", slow_do)
    got = {}

    def caller():
        got["r"] = c.call("do", timeout=0.2, command="toy.poke")
    t = threading.Thread(target=caller)
    t.start()
    while c._inbox.qsize() == 0:
        time.sleep(0.005)
    threading.Timer(0.6, release.set).start()
    rig.run()
    t.join(5)
    assert got["r"]["ok"] and got["r"]["result"] == "applied"
    assert rig.host.mode.poked == 1


# ---------------------------------------- the autopilot holds the controls

def test_turning_the_autopilot_on_stops_what_the_agent_had_in_flight(rig):
    """The autopilot holds the controls the same way a person does: glides
    stop where they are and changes waiting on the budget are dropped."""
    c = rig.core
    rig.at(3, lambda: c.set("toy.gain", 0.2, glide_seconds=3), "glide")
    rig.at(4, lambda: c.set("toy.shape", "dots"), "first")
    rig.at(4, lambda: c.set("toy.invert", True), "queued")
    rig.at(5, lambda: c.set("global.autopilot", True), "auto")
    rig.at(6, lambda: rig.host.ui.toy_gain, "gain_then")
    rig.at(7, lambda: c.status(), "st")
    rig.at(50, lambda: c.watch(), "w")
    rig.run()
    assert rig.out["glide"]["result"] == "gliding"
    assert rig.out["queued"]["result"] == "deferred"
    assert rig.out["auto"]["result"] == "applied"
    st = rig.out["st"]
    assert st["pilot"] == "auto" and st["glides"] == {}
    assert st["waiting_changes"] == []
    assert rig.host.ui.toy_gain == rig.out["gain_then"]      # it stopped
    assert 0.2 < rig.host.ui.toy_gain < 1.0
    assert rig.host.ui.toy_invert is False                   # never landed
    took = [e for e in rig.out["w"]["events"] if e["event"] == "autopilot"]
    assert took and took[0]["glides_stopped"] == ["toy.gain"]
    assert took[0]["changes_dropped"] == ["set toy.invert on"]
    assert not any(e["event"] == "landed" for e in rig.out["w"]["events"])


def test_the_autopilot_started_by_a_key_stops_them_too(rig):
    c = rig.core
    rig.at(3, lambda: c.set("toy.gain", 0.2, glide_seconds=3))
    rig.at(5, lambda: rig.host._toggle_auto())
    rig.at(7, lambda: c.status(), "st")
    rig.run()
    assert rig.out["st"]["pilot"] == "auto" and rig.out["st"]["glides"] == {}
    assert 0.2 < rig.host.ui.toy_gain < 1.0


# ------------------------------------------------ a look wins over a glide

def test_a_look_recalled_over_a_glide_keeps_its_own_value(rig):
    """A glide in flight used to keep steering its parameter after a look
    that sets it: the look name read `hot` and its gain never held."""
    c = rig.core
    rig.at(3, lambda: c.set("toy.gain", 0.2, glide_seconds=3), "glide")
    rig.at(10, lambda: c.look("hot"), "look")
    rig.at(14, lambda: c.status(), "st")
    rig.at(50, lambda: c.watch(), "w")
    rig.run()
    assert rig.out["look"]["ok"]
    assert rig.out["st"]["look"] == "hot" and rig.out["st"]["glides"] == {}
    assert rig.host.ui.toy_gain == pytest.approx(1.8)
    dropped = [e for e in rig.out["w"]["events"]
               if e["event"] == "glide_dropped"]
    assert dropped and dropped[0]["id"] == "toy.gain"
    assert "look" in dropped[0]["reason"]


def test_a_glide_on_something_the_look_does_not_set_keeps_going(rig):
    """`hot` sets gain and shape. Depth is not in it and resets to the
    mode's default with every look, so its glide is dropped too; the rack's
    values are the look's to leave alone, and a glide there carries on."""
    c = rig.core
    rig.at(2, lambda: c.set("signal.glitch", True))
    rig.at(20, lambda: c.set("signal.chroma", 60, glide_seconds=2), "glide")
    rig.at(30, lambda: c.look("hot"), "look")
    rig.at(34, lambda: c.status(), "st")
    rig.run()
    assert rig.out["glide"]["result"] == "gliding"
    assert "signal.chroma" in rig.out["st"]["glides"]


def test_a_look_by_a_persons_key_drops_the_glide_as_well(rig):
    c = rig.core
    rig.at(3, lambda: c.set("toy.gain", 0.2, glide_seconds=3))
    rig.at(10, lambda: setattr(rig.host.ui, "pending_preset", "hot"))
    rig.at(14, lambda: c.status(), "st")
    rig.run()
    assert rig.out["st"]["glides"] == {}
    assert rig.host.ui.toy_gain == pytest.approx(1.8)


# ------------------------------------------------------------ cues, checked

def test_check_follows_the_mode_the_list_puts_the_instrument_in(rig):
    """A list is rehearsed against the mode it will be in at each cue, not
    against every mode at once."""
    cues = [{"at": 0, "mode": "toy2"},
            {"at": 2, "set": {"toy.gain": 1.2}},          # toy is not active
            {"at": 3, "do": "toy.poke"},
            {"at": 4, "mode": "toy"},
            {"at": 6, "set": {"toy.gain": 1.2}},          # fine now
            {"at": 7, "set": {"toy2.rate": 0.3}},         # and this is not
            {"at": 8, "look": "calm"},                    # a toy2 look: switches
            {"at": 10, "set": {"toy2.rate": 0.3}}]        # fine again
    rig.at(2, lambda: rig.core.cue(cues, action="check"), "r")
    rig.run()
    r = rig.out["r"]
    assert r["ok"] is False and r["error"] == "bad_cues"
    text = "\n".join(r["problems"])
    assert len(r["problems"]) == 3
    assert "cue 1" in text and "toy.gain belongs to Toy" in text
    assert "cue 2" in text and "toy.poke" in text
    assert "cue 5" in text and "toy2.rate belongs to Second Toy" in text


def test_check_starts_from_the_mode_that_is_running(rig):
    cues = [{"at": 0, "set": {"toy2.rate": 0.3}}]
    rig.at(2, lambda: rig.core.cue(cues, action="check"), "r")
    rig.run()
    assert "belongs to Second Toy" in rig.out["r"]["problems"][0]


def test_check_wants_room_for_a_mode_switch_to_land(rig):
    """A switch takes the flash budget and lands on the next frame: a set
    for the new mode at the same instant is refused at play time, so it is
    a problem in rehearsal."""
    cues = [{"at": 0, "mode": "toy2"}, {"at": 0.1, "set": {"toy2.rate": 0.3}}]
    rig.at(2, lambda: rig.core.cue(cues, action="check"), "r")
    rig.run()
    r = rig.out["r"]
    assert r["ok"] is False and "cue 1" in r["problems"][0]
    assert "1 s" in r["problems"][0]


def test_check_flags_sound_react_the_way_play_would_refuse_it(rig,
                                                              monkeypatch):
    cues = [{"at": 0, "set": {"global.audio": True}}]
    rig.at(2, lambda: rig.core.cue(cues, action="check"), "no")
    rig.at(3, lambda: rig.core.cue([{"at": 0, "set": {"global.audio": False}}],
                                   action="check"), "off")
    rig.run()
    assert rig.out["no"]["ok"] is False
    assert "microphone" in rig.out["no"]["problems"][0]
    assert rig.out["off"]["result"] == "checked"


def test_every_problem_is_listed_in_one_pass(rig):
    """One cue with a broken shape used to hide every other problem: it
    took a rehearsal round per kind of mistake."""
    cues = [{"at": 0, "mode": "nope"},
            {"at": 1, "look": "nolook"},
            {"at": 2, "set": {"toy.nope": 1}},
            {"at": 3, "ramp": {"toy.gain": 1.5}},                 # no over
            {"at": 4, "ramp": {"toy.shape": "dots"}, "over": 2},
            {"at": 5, "look": "hot", "mode": "toy"},              # two actions
            {"at": -1, "do": "toy.poke"},
            {"at": 6, "do": "toy.poke"}]                          # fine
    rig.at(2, lambda: rig.core.cue(cues, action="check"), "r")
    rig.at(3, lambda: rig.core.cue(cues), "play")
    rig.run()
    r = rig.out["r"]
    assert r["ok"] is False and len(r["problems"]) == 7
    text = "\n".join(r["problems"])
    for word in ("no mode nope", "no look nolook", "no parameter toy.nope",
                 "ramp needs over", "not a slider", "exactly one", "between"):
        assert word in text, word
    assert [p.split(":")[0].split(" (")[0] for p in r["problems"]] == [
        "cue %d" % i for i in range(7)]            # in the file's order
    assert r["reason"].startswith("7 problems")
    assert rig.out["play"]["error"] == "bad_cues"


def test_a_second_list_says_it_replaced_the_first(rig):
    c = rig.core
    first = [{"at": 0, "do": "toy.poke"}, {"at": 0.2, "do": "toy.poke"},
             {"at": 5, "do": "toy.poke"}, {"at": 6, "do": "toy.poke"}]
    rig.at(2, lambda: c.cue({"title": "one", "cues": first}), "a")
    rig.at(20, lambda: c.cue([{"at": 0, "do": "toy.poke"}]), "b")
    rig.at(40, lambda: c.watch(), "w")
    rig.run()
    assert "replaced" not in rig.out["a"]["message"]
    b = rig.out["b"]
    assert b["result"] == "playing"
    assert "replaced a list" in b["message"] and "2 of 4" in b["message"]
    assert b["replaced"]["fired"] == 2 and b["replaced"]["total"] == 4
    assert b["replaced"]["title"] == "one"
    stops = [e for e in rig.out["w"]["events"] if e["event"] == "cue_stop"]
    assert stops and stops[0]["reason"] == "replaced"
    assert stops[0]["fired"] == 2 and stops[0]["total"] == 4
    assert rig.host.mode.poked == 3


# --------------------------------------------- a set that would not hold

def test_the_still_input_is_refused_when_no_still_is_loaded(tmp_path):
    """`still` used to be accepted and snapped back a frame later: the reply
    said it happened and it had not."""
    from dtouch.modes.dithergirl import DitherGirlMode
    rig = Rig(tmp_path, mode=DitherGirlMode(), frames=12, registry=None)
    c = rig.core
    rig.at(3, lambda: c.set("dithergirl.input", "still"), "still")
    rig.at(3, lambda: c.set("dithergirl.input", "still..."), "old")
    rig.at(4, lambda: c.set("dithergirl.input", "camera"), "cam")
    rig.at(5, lambda: c.cue([{"at": 0, "set": {"dithergirl.input": "still"}}],
                            action="check"), "cue")
    rig.at(6, lambda: c.get("dithergirl.input"), "g")
    rig.at(6, lambda: c.describe(), "d")
    try:
        rig.run()
    finally:
        rig.host.mode.stop()
    r = rig.out["still"]
    assert r["ok"] is False and r["error"] == "not_now"
    assert "--still" in r["reason"]
    assert rig.out["old"]["ok"] is False
    assert rig.out["cam"]["ok"] and rig.out["g"]["value"] == "camera"
    assert rig.out["cue"]["error"] == "bad_cues"         # rehearsal says so too
    assert "--still" in rig.out["cue"]["problems"][0]
    p = rig.out["d"]["modes"]["dithergirl"]["params"]["dithergirl.input"]
    assert p["options"] == ["camera", "still"]


def test_the_still_input_is_taken_when_a_still_is_loaded(tmp_path):
    from dtouch.modes.dithergirl import DitherGirlMode
    rig = Rig(tmp_path, mode=DitherGirlMode(), frames=30, registry=None)
    rig.host.still = np.full((H, W, 3), 90, np.uint8)
    rig.at(3, lambda: rig.core.set("dithergirl.input", "still"), "r")
    rig.at(25, lambda: rig.core.get("dithergirl.input"), "g")
    try:
        rig.run()
    finally:
        rig.host.mode.stop()
    assert rig.out["r"]["ok"] and rig.out["g"]["value"] == "still"


def test_attract_speed_has_a_range_like_every_other_number(tmp_path):
    host = Host(None, show=False, presets_path=str(tmp_path / "p.json"),
                state_path=str(tmp_path / "s.json"))
    d = ControlCore(host).describe()
    p = d["modes"]["particles"]["params"]["particles.attract_speed"]
    assert p["min"] is not None and p["max"] is not None
    assert p["min"] <= p["default"] <= p["max"]
    for m in d["modes"].values():
        for pid, q in m["params"].items():
            if q["type"] in ("slider", "number"):
                assert q["min"] is not None and q["max"] is not None, pid


def test_attract_speed_is_clamped_to_its_range(tmp_path):
    from dtouch.modes.particles import ParticlesMode
    rig = Rig(tmp_path, mode=ParticlesMode(n=2000), frames=14, registry=None)
    c = rig.core
    rig.at(3, lambda: c.set("particles.attract_speed", 99999), "hi")
    rig.at(8, lambda: c.set("particles.attract_speed", -5), "lo")
    try:
        rig.run()
    finally:
        rig.host.mode.stop()
    d = c.describe()["modes"]["particles"]["params"]["particles.attract_speed"]
    assert rig.out["hi"]["clamped"] is True
    assert rig.out["hi"]["target"] == d["max"]
    assert rig.out["lo"]["clamped"] is True and rig.out["lo"]["target"] == d["min"]


def test_the_ink_controls_say_they_are_idle_while_the_fractal_is_off(tmp_path):
    from dtouch.modes.physarum import PhysarumMode
    rig = Rig(tmp_path, mode=PhysarumMode(), frames=70, registry=None)
    c = rig.core
    # a boot lands in the ink, so the amount starts above zero: take it to
    # zero at once (a person's set is not slew-limited), then hand back
    rig.at(3, lambda: c.set("physarum.fractal", 0, actor="human"), "f0")
    rig.at(4, lambda: c.handback())
    rig.at(8, lambda: c.set("physarum.ink_fold", 2), "fold")
    rig.at(9, lambda: c.describe(), "d")
    rig.at(10, lambda: c.set("physarum.fractal", 1.0), "f1")
    rig.at(62, lambda: c.describe(), "d2")
    rig.at(63, lambda: c.set("physarum.ink_fold", 4), "fold2")
    try:
        rig.run()
        fold = rig.out["fold"]
        assert fold["ok"] and fold["inactive"] is True
        assert fold["needs"] == "physarum.fractal"
        assert "does nothing until physarum.fractal is above 0" in fold["message"]
        params = rig.out["d"]["modes"]["physarum"]["params"]
        assert params["physarum.ink_fold"]["visible"] is False
        assert params["physarum.ink_paper"]["visible"] is False
        assert params["physarum.ink_paper"]["needs"] == "physarum.fractal"
        if rig.host.mode.fractal_available():
            after = rig.out["d2"]["modes"]["physarum"]["params"]
            assert after["physarum.ink_fold"]["visible"] is True
            assert "does nothing" not in rig.out["fold2"]["message"]
    finally:
        (getattr(rig.host.mode, "really_stop", None) or rig.host.mode.stop)()


# ---------------------------------------------------------------- hands, flow debug, the air pen

def test_hands_flow_debug_and_the_air_pen_have_ids(tmp_path):
    host = Host(None, show=False, presets_path=str(tmp_path / "p.json"),
                state_path=str(tmp_path / "s.json"))
    d = ControlCore(host).describe()
    shared = d["shared"]["params"]
    assert shared["global.hands"]["type"] == "toggle"
    assert shared["global.hands"]["default"] is False
    assert shared["global.hands"]["scene_change"] is False
    assert shared["global.hand_knobs"]["needs"] == "global.hands"
    assert shared["global.flow_debug"]["default"] is False
    assert shared["global.flow_debug"]["scene_change"] is False
    pen = d["modes"]["physarum"]["params"]
    assert pen["physarum.pen"]["needs"] == "global.hands"
    assert "pinch" in pen["physarum.pen"]["options"]
    for k in ("pen_weight", "pen_dry", "pen_feed"):
        assert pen["physarum." + k]["needs"] == "physarum.pen"


def test_hands_on_is_refused_in_plain_words_when_it_cannot_start(tmp_path):
    rig = Rig(tmp_path, frames=12)
    rig.host.hand_rig.available = lambda: "hand model missing - run: X"
    rig.at(2, lambda: rig.core.set("global.hands", True, actor="human"), "on")
    rig.at(3, lambda: rig.core.status(), "s")
    rig.run()
    on = rig.out["on"]
    assert on["ok"] is False and on["error"] == "not_ready"
    assert "hand model missing" in on["reason"] and on["fix"]
    hands = rig.out["s"]["hands"]
    assert hands == {"on": False, "ready": False,
                     "why": "hand model missing - run: X",
                     "missing": "model", "fix": hands["fix"]}
    assert rig.host.ui.hands is False


def test_hands_on_is_taken_when_hands_can_start(tmp_path):
    class Tracker:
        error = None

        def start(self):
            pass

        def offer(self, frame, t):
            pass

        def poll(self):
            return []

        def stop(self, wait=None):
            pass

    rig = Rig(tmp_path, frames=12)
    rig.host.hand_rig.available = lambda: None
    rig.host.hand_rig.make_tracker = Tracker
    rig.at(2, lambda: rig.core.set("global.hands", True, actor="human"), "on")
    rig.at(6, lambda: rig.core.status(), "s")
    rig.run()
    assert rig.out["on"]["ok"] is True
    assert rig.out["s"]["hands"] == {"on": True, "ready": True, "why": None}


def test_the_flow_debug_view_turns_on_and_off_by_id(tmp_path):
    rig = Rig(tmp_path, frames=12)
    rig.at(2, lambda: rig.core.set("global.flow_debug", True), "on")
    rig.at(3, lambda: rig.core.get("global.flow_debug"), "g")
    rig.at(4, lambda: rig.core.set("global.flow_debug", False), "off")
    rig.run()
    assert rig.out["on"]["ok"] and rig.out["g"]["value"] is True
    assert rig.out["off"]["ok"] and rig.host.flow_debug.on is False
