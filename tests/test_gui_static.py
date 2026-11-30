"""The files the control page is made of, checked against the instrument.

shared/hints.json names controls by id, and shared/thumbs/index.json names
looks by name: neither may name one that does not exist. le.js turns the
instrument's description into the controls a skin draws; where Node is
installed, that is run on the real description and every parameter has to
come out somewhere.
"""
import json
import os
import shutil
import subprocess
import sys

import pytest

from dtouch import gui
from dtouch.control import ControlCore
from dtouch.modes.dithergirl import DitherGirlMode
from dtouch.shell import Host

from rig import Clock, ScriptSource, W, H

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SHARED = os.path.join(gui.STATIC_ROOT, "shared")
TRANSPORT = {"global.record", "global.blackout", "global.autopilot"}


def _json(*parts):
    with open(os.path.join(SHARED, *parts), encoding="utf-8") as f:
        return json.load(f)


@pytest.fixture(scope="module")
def surface(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("gui-static")
    host = Host(DitherGirlMode(), source=ScriptSource(Clock()), res=(W, H),
                show=False, preset=None, max_frames=2,
                presets_path=str(tmp / "p.json"), state_path=str(tmp / "s.json"))
    core = ControlCore(host)
    host.run()
    return core.describe()


def _params(d):
    out = dict(d["shared"]["params"])
    for m in d["modes"].values():
        out.update(m["params"])
    return out


def test_every_id_in_the_hints_is_a_control(surface):
    hints = _json("hints.json")
    params = _params(surface)
    named = set(hints["labels"]) | set(hints["sections"]) | set(hints["options"])
    for ids in hints["hero"].values():
        named |= set(ids)
    assert sorted(n for n in named if n not in params) == []
    for pid, names in hints["options"].items():
        values = {str(v) for v in params[pid].get("options", [])}
        assert set(names) <= values, pid


def test_every_mode_has_three_to_five_hero_controls_of_its_own(surface):
    hero = _json("hints.json")["hero"]
    assert set(hero) == set(surface["modes"])
    for mode_id, ids in hero.items():
        assert 3 <= len(ids) <= 5, mode_id
        assert len(set(ids)) == len(ids), mode_id
        assert all(i in surface["modes"][mode_id]["params"] for i in ids), mode_id


def test_the_thumb_index_names_real_looks_and_real_files(surface):
    index = _json("thumbs", "index.json")["looks"]
    thumbs = os.path.join(SHARED, "thumbs")
    for mode_id, files in index.items():
        looks = {l["name"] for l in surface["modes"][mode_id]["looks"]}
        for name, rel in files.items():
            assert name in looks, (mode_id, name)
            path = os.path.realpath(os.path.join(thumbs, rel))
            assert path.startswith(os.path.realpath(thumbs) + os.sep), rel
            assert os.path.isfile(path), rel
            assert gui.resolve("shared/thumbs/" + rel) is not None, rel


def test_every_built_in_look_has_a_still():
    """A look added or changed needs scripts/make_look_thumbs.py run."""
    sys.path.insert(0, os.path.join(ROOT, "scripts"))
    try:
        import make_look_thumbs
    finally:
        sys.path.pop(0)
    assert make_look_thumbs.problems() == []


def _stage_words():
    with open(os.path.join(gui.STATIC_ROOT, "skins", "stage", "words.js"),
              encoding="utf-8") as f:
        return f.read()


def _js_block(src, name):
    """The body of `export const NAME = { ... };` in words.js."""
    start = src.index("export const %s = {" % name)
    return src[start:src.index("\n};", start)]


def test_the_stage_names_only_real_looks_and_leads_dither_with_mosh():
    """Every still a mode tile shows and every favourite look on the Stage
    is a built-in look of its mode. Dither's tile shows `mosh`, and its
    look row starts with the two Mosh looks."""
    import re
    from dtouch.modes import mode_by_id
    src = _stage_words()
    stills = dict(re.findall(r"(\w+): \{ blurb: '[^']*', still: '([^']+)' \}",
                             _js_block(src, "MODES")))
    favs = {m: re.findall(r"'([^']+)'", body) for m, body in
            re.findall(r"(\w+): \[([^\]]*)\]", _js_block(src, "FAVOURITES"))}
    assert stills and favs
    for mode_id, look in stills.items():
        assert look in mode_by_id(mode_id).BUILTIN, (mode_id, look)
    for mode_id, looks in favs.items():
        for look in looks:
            assert look in mode_by_id(mode_id).BUILTIN, (mode_id, look)
    assert stills["dithergirl"] == "mosh"
    assert favs["dithergirl"][:2] == ["mosh", "mosh phosphor"]


def test_the_skin_guide_is_short():
    with open(os.path.join(ROOT, "docs", "GUI.md"), encoding="utf-8") as f:
        lines = f.read().splitlines()
    assert 20 < len(lines) < 120


GROUP_JS = r"""
import { groupControls } from %(le)s;
import { readFileSync } from 'node:fs';
const surface = JSON.parse(readFileSync(0, 'utf8'));
const hints = JSON.parse(readFileSync(%(hints)s, 'utf8'));
const out = {};
for (const id of Object.keys(surface.modes)) {
  const m = groupControls(surface, { mode: id, hints });
  out[id] = {
    grouped: m.groups.flatMap((g) => g.controls.map((c) => c.id)),
    transport: Object.values(m.transport).map((c) => c.id),
    heroes: m.heroes.map((c) => c.id),
    looks: m.looks.map((l) => l.name),
    commands: m.commands.map((c) => c.name),
    shell: m.shell.map((c) => c.name),
    unlabelled: Object.values(m.byId).filter((c) => !c.label).map((c) => c.id),
  };
}
process.stdout.write(JSON.stringify(out));
"""


@pytest.mark.skipif(shutil.which("node") is None, reason="needs Node")
def test_le_js_puts_every_control_of_every_mode_on_the_page(surface, tmp_path):
    script = tmp_path / "group.mjs"
    script.write_text(GROUP_JS % {
        "le": json.dumps("file://" + os.path.join(SHARED, "le.js")),
        "hints": json.dumps(os.path.join(SHARED, "hints.json"))})
    r = subprocess.run(["node", str(script)], input=json.dumps(surface),
                       capture_output=True, text=True, timeout=60)
    assert r.returncode == 0, r.stderr
    got = json.loads(r.stdout)
    hero = _json("hints.json")["hero"]
    for mode_id, m in surface["modes"].items():
        g = got[mode_id]
        want = set(m["params"]) | set(m["shared_params"])
        if m.get("active"):
            want |= set(surface["shared"]["params"])
        shown = set(g["grouped"]) | set(g["transport"])
        assert sorted(want - shown) == [], mode_id
        assert len(g["grouped"]) == len(set(g["grouped"])), mode_id
        assert set(g["transport"]) <= TRANSPORT
        assert g["heroes"] == hero[mode_id]
        assert g["looks"] == [l["name"] for l in m["looks"]]
        assert set(g["commands"]) == set(m["commands"])
        assert set(g["shell"]) == set(surface["shared"]["commands"])
        assert g["unlabelled"] == [], mode_id
