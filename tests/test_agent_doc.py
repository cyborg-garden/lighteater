"""docs/AGENT.md is checked against the instrument it describes.

A guide an agent follows literally cannot name a parameter, a look or a
command that does not exist, and its cue example has to play.
"""
import json
import os
import re

import pytest

from dtouch.control import ControlCore
from dtouch.cue import parse_cues
from dtouch.modes.dithergirl import DitherGirlMode
from dtouch.shell import Host

from rig import Clock, ScriptSource, W, H

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DOC = open(os.path.join(ROOT, "docs", "AGENT.md"), encoding="utf-8").read()
SCOPES = "particles|dithergirl|physarum|bender|chrome|afterself|sand|signal|global"


@pytest.fixture(scope="module")
def surface(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("doc")
    host = Host(DitherGirlMode(), source=ScriptSource(Clock()), res=(W, H),
                show=False, preset=None, max_frames=2,
                presets_path=str(tmp / "p.json"), state_path=str(tmp / "s.json"))
    core = ControlCore(host)
    host.run()
    d = core.describe()
    ids, commands, looks = set(d["shared"]["params"]), set(), set()
    for m in d["modes"].values():
        ids |= set(m["params"])
        ids |= set(m["shared_params"])      # the rack differs a little by mode
        commands |= set(m["commands"])
        looks |= {l["name"] for l in m["looks"]}
    return core, d, ids, commands, looks


def test_every_id_the_guide_names_exists(surface):
    _, _, ids, commands, _ = surface
    named = set(re.findall(r"`[^`]*?\b((?:%s)\.[a-z_]+)\b[^`]*?`" % SCOPES, DOC))
    named |= set(re.findall(r'"((?:%s)\.[a-z_]+)"' % SCOPES, DOC))
    assert len(named) > 30
    unknown = sorted(n for n in named if n not in ids and n not in commands)
    assert unknown == []


def test_every_look_in_the_recipes_exists(surface):
    _, _, _, _, looks = surface
    for line in DOC.splitlines():
        if line.startswith("- Looks to start from:"):
            for name in re.findall(r"`([^`]+)`", line):
                assert name in looks, name


def test_the_cue_example_parses_and_checks_clean(surface):
    core = surface[0]
    block = re.search(r"```json\n(.*?)```", DOC, re.S).group(1)
    cues = parse_cues(json.loads(block))
    assert [c.kind for c in cues] == ["mode", "look", "set", "ramp", "do"]
    assert core.check_cues(cues) == []


def test_every_verb_in_the_guide_is_a_real_verb():
    from dtouch import cli
    used = set(re.findall(r"lighteater ([a-z]+)", DOC))
    assert used and used <= set(cli.VERBS), used - set(cli.VERBS)
    for verb in ("sessions", "describe", "snap", "set", "cue", "handback"):
        assert verb in used


def test_the_guide_states_the_rules():
    assert "LIGHTEATER_ALLOW_CAMERA=1" in DOC
    assert "LIGHTEATER_ALLOW_CAMERA=0" in DOC and "hard no" in DOC
    assert "A person wins" in DOC and "flash floor" in DOC
    assert "three flashes a second" in DOC
    assert "--glide" in DOC


def test_the_guide_has_no_dash_runs():
    assert "—" not in DOC and "--- " not in DOC


def test_the_readme_points_at_the_guide():
    readme = open(os.path.join(ROOT, "README.md"), encoding="utf-8").read()
    assert "docs/AGENT.md" in readme
    agents = open(os.path.join(ROOT, "AGENTS.md"), encoding="utf-8").read()
    assert "docs/AGENT.md" in agents


def test_every_recipe_the_guide_names_ships_and_every_one_is_named():
    from dtouch import recipes
    found, problems = recipes.load_all([recipes.shipped_dir()])
    assert problems == []
    named = set(re.findall(r"^\| `([a-z0-9-]+)` \| [a-z]+ \|", DOC, re.M))
    assert named == set(found)
    for name, r in found.items():
        assert "| `%s` | %s |" % (name, r["mode"]) in DOC


def test_the_guide_lists_every_mcp_tool():
    from dtouch import mcp
    section = DOC.split("## Through MCP", 1)[1].split("\n## ", 1)[0]
    rows = re.findall(r"^\| (`.+?`) \|", section, re.M)
    listed = set()
    for row in rows:
        listed |= set(re.findall(r"`([a-z_]+)`", row))
    assert listed == set(mcp.TOOL_NAMES)
    assert mcp.PROTOCOL_VERSION in section


def test_the_skill_points_at_the_guide_and_states_the_rules():
    skill = open(os.path.join(ROOT, "docs", "agent-kit", "SKILL.md"),
                 encoding="utf-8").read()
    assert skill.startswith("---\nname: lighteater\ndescription: ")
    assert "docs/AGENT.md" in skill
    for rule in ("A person wins", "Never hand back for them",
                 "Never open the camera or the microphone unasked",
                 "flash floor", "three flashes a second",
                 "--source synthetic"):
        assert rule in skill, rule
    assert "—" not in skill and "!" not in skill.replace("<!--", "")
