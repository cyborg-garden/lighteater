"""Recipes (docs/recipes/*.json) are checked against the instrument they
drive: every recipe that ships loads, expands at any length it allows, and
passes the same rehearsal `lighteater recipe NAME --check` runs, on the
real modes."""
import json
import os

import pytest

from dtouch import recipes
from dtouch.control import ControlCore
from dtouch.cue import parse_cues
from dtouch.modes import REGISTRY
from dtouch.modes.dithergirl import DitherGirlMode
from dtouch.shell import Host

from rig import Clock, ScriptSource, W, H

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ASKED_FOR = ("minimal-to-dense", "creepy", "calm-paper-ink", "hit-on-the-drop")


@pytest.fixture(scope="module")
def shipped():
    found, problems = recipes.load_all([recipes.shipped_dir()])
    assert problems == []
    return found


@pytest.fixture(scope="module")
def core(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("recipes")
    host = Host(DitherGirlMode(), source=ScriptSource(Clock()), res=(W, H),
                show=False, preset=None, max_frames=2,
                presets_path=str(tmp / "p.json"),
                state_path=str(tmp / "s.json"))
    c = ControlCore(host)
    host.run()
    return c


def test_the_recipes_ship_beside_the_guide(shipped):
    assert recipes.shipped_dir() == os.path.join(ROOT, "docs", "recipes")
    for name in ASKED_FOR:
        assert name in shipped, name


def test_every_mode_has_a_recipe(shipped):
    assert {m.id for m in REGISTRY} <= {r["mode"] for r in shipped.values()}


def test_every_recipe_says_what_it_does(shipped):
    for r in shipped.values():
        assert r["title"] and r["description"].endswith(".")
        assert "—" not in r["description"] and "!" not in r["description"]


@pytest.mark.parametrize("name", sorted(
    f[:-5] for f in os.listdir(os.path.join(ROOT, "docs", "recipes"))
    if f.endswith(".json")))
def test_every_recipe_checks_clean_on_the_real_instrument(shipped, core,
                                                          name):
    r = shipped[name]
    for length in (r["min_duration_s"], r["duration_s"],
                   r["duration_s"] * 5):
        plan = recipes.expand(r, length)
        cues = parse_cues(plan)
        assert core.check_cues(cues) == [], (name, length)
        # it ends on the length asked for, never after it
        end = max(c.at + (c.seconds if c.kind == "ramp" else 0.0)
                  for c in cues)
        assert end <= length + 1e-6, (name, length, end)
        assert cues[0].kind == "mode" and cues[0].value == r["mode"]


def test_a_hit_lands_on_the_length_asked_for(shipped):
    plan = recipes.expand(shipped["hit-on-the-drop"], 42)
    last = [c for c in plan["cues"] if c["at"] == 42]
    assert {c.get("do") for c in last} == {"physarum.burst", "physarum.wave"}


def test_a_length_is_stretched_not_cut(shipped):
    r = shipped["minimal-to-dense"]
    short, long = recipes.expand(r, 60), recipes.expand(r, 600)
    assert len(short["cues"]) == len(long["cues"])
    assert long["title"] == "Minimal to dense (600 s)"
    ramps = [c["over"] for c in long["cues"] if "ramp" in c]
    assert max(ramps) > 400


def test_a_length_under_the_minimum_is_refused(shipped):
    with pytest.raises(recipes.RecipeError, match="needs at least"):
        recipes.expand(shipped["creepy"], 3)


@pytest.mark.parametrize("data, says", [
    ({"title": "t", "description": "d", "mode": "physarum",
      "duration_s": 20, "timeline": []}, "at least one entry"),
    ({"title": "t", "description": "d", "mode": "physarum",
      "duration_s": 20, "timeline": [{"at": 0, "mode": "bender"}]},
     "never switches mode"),
    ({"title": "t", "description": "d", "mode": "physarum",
      "duration_s": 20, "timeline": [{"at": 2, "do": "physarum.wave"}]},
     "fraction of the recipe"),
    ({"title": "t", "description": "d", "mode": "physarum",
      "duration_s": 20,
      "timeline": [{"at": 0.5, "ramp": {"physarum.gain": 1}, "over": 0.8}]},
     "runs past the end"),
    ({"title": "t", "description": "d", "mode": "physarum",
      "duration_s": 20, "timeline": [{"at": 0, "set": {"x": 1},
                                      "over": 0.2}]}, "over belongs to ramp"),
    ({"description": "d", "mode": "physarum", "duration_s": 20,
      "timeline": [{"at": 0, "do": "x"}]}, "title is missing"),
    ({"title": "t", "description": "d", "mode": "physarum",
      "duration_s": 1, "timeline": [{"at": 0, "do": "x"}]},
     "duration_s is between"),
])
def test_a_bad_recipe_is_refused_with_the_reason(data, says):
    with pytest.raises(recipes.RecipeError, match=says):
        recipes.validate("bad", data)


def test_a_bad_file_is_left_out_and_named(tmp_path):
    (tmp_path / "fine.json").write_text(json.dumps({
        "title": "Fine", "description": "Fine.", "mode": "physarum",
        "duration_s": 20, "timeline": [{"at": 0.5, "do": "physarum.wave"}]}))
    (tmp_path / "broken.json").write_text("{not json")
    (tmp_path / "Bad Name.json").write_text("{}")
    found, problems = recipes.load_all([str(tmp_path)])
    assert list(found) == ["fine"]
    assert len(problems) == 2


def test_a_persons_own_folder_wins_on_a_name(tmp_path, monkeypatch):
    mine = tmp_path / "mine"
    mine.mkdir()
    (mine / "creepy.json").write_text(json.dumps({
        "title": "My creepy", "description": "Mine.", "mode": "bender",
        "duration_s": 20, "timeline": [{"at": 0.5, "do": "bender.copy"}]}))
    monkeypatch.setenv(recipes.ENV_DIRS, str(mine))
    found, _ = recipes.load_all()
    assert found["creepy"]["title"] == "My creepy"


def test_the_command_lists_and_prints_them(capsys):
    from dtouch import cli
    capsys.readouterr()
    assert cli.main(["recipes", "--json"]) == 0
    body = json.loads(capsys.readouterr().out)
    assert {r["name"] for r in body["recipes"]} >= set(ASKED_FOR)
    assert cli.main(["recipe", "hit", "--over", "20", "--print"]) == 0
    plan = json.loads(capsys.readouterr().out)
    assert plan["title"] == "Hit on the drop (20 s)"
    assert cli.main(["recipe", "nothing-like-it", "--print"]) == 2
    assert "nearest:" in capsys.readouterr().err


def test_every_recipe_starts_with_the_rack_off(shipped):
    # a look leaves the glitch rack as it was, so without this a recipe
    # would carry whatever played before it
    for r in shipped.values():
        cues = recipes.expand(r)["cues"]
        assert {"at": 0, "set": {"signal.glitch": False}} == {
            k: v for k, v in cues[1].items() if k != "note"}
