"""`lighteater mcp`: the protocol, the tools against a toy instrument, and
one end-to-end run that speaks real MCP over stdio to a real headless
instrument in its own process (no window, no camera, no sound)."""
import base64
import io
import json
import os
import subprocess
import sys
import time

import pytest

from dtouch import cli, mcp
from dtouch import session as _session

from rig import Live

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
V = mcp.PROTOCOL_VERSION
META = {mcp.META_VERSION: V, mcp.META_CAPS: {}}


def req(rid, method, params=None, meta=True):
    params = dict(params or {})
    if meta:
        params["_meta"] = dict(META)
    return {"jsonrpc": "2.0", "id": rid, "method": method, "params": params}


def text_of(result):
    return "\n".join(c["text"] for c in result["content"]
                     if c["type"] == "text")


class NoTools:
    """Tools that must not be reached."""

    def call(self, name, args, cancelled=lambda: False):
        raise AssertionError("no tool should run")


# ------------------------------------------------------------- the protocol

def test_discover_says_what_it_speaks():
    r = mcp.Server(NoTools()).handle(req(1, "server/discover"))["result"]
    assert r["supportedVersions"][0] == "2026-07-28"
    assert set(mcp.LEGACY_VERSIONS) <= set(r["supportedVersions"])
    assert r["capabilities"] == {"tools": {"listChanged": False}}
    assert r["resultType"] == "complete"
    assert r["ttlMs"] > 0 and r["cacheScope"] == "public"
    assert r["_meta"][mcp.META_SERVER]["name"] == "lighteater"
    assert "A person wins" in r["instructions"] or "person wins" in \
        r["instructions"]


def test_an_unknown_version_is_refused_with_the_list():
    m = req(1, "tools/list")
    m["params"]["_meta"][mcp.META_VERSION] = "1900-01-01"
    err = mcp.Server(NoTools()).handle(m)["error"]
    assert err["code"] == -32022
    assert err["data"]["requested"] == "1900-01-01"
    assert V in err["data"]["supported"]


def test_a_modern_request_needs_the_client_capabilities():
    m = req(1, "tools/list")
    del m["params"]["_meta"][mcp.META_CAPS]
    assert mcp.Server(NoTools()).handle(m)["error"]["code"] == -32602


def test_a_request_with_no_version_before_a_handshake_says_how():
    err = mcp.Server(NoTools()).handle(req(1, "tools/list", meta=False))
    assert err["error"]["code"] == -32602
    assert V in err["error"]["message"]


def test_the_older_handshake_still_works():
    s = mcp.Server(NoTools())
    r = s.handle(req(1, "initialize", {"protocolVersion": "2025-06-18",
                                       "capabilities": {}}, meta=False))
    assert r["result"]["protocolVersion"] == "2025-06-18"
    assert "resultType" not in r["result"]
    assert s.handle({"jsonrpc": "2.0",
                     "method": "notifications/initialized"}) is None
    tools = s.handle(req(2, "tools/list", meta=False))["result"]["tools"]
    assert [t["name"] for t in tools] == list(mcp.TOOL_NAMES)
    assert s.handle(req(3, "ping", meta=False))["result"] == {}


def test_an_unknown_older_version_gets_the_newest_older_one():
    s = mcp.Server(NoTools())
    r = s.handle(req(1, "initialize", {"protocolVersion": "2023-01-01"},
                     meta=False))
    assert r["result"]["protocolVersion"] == mcp.LEGACY_VERSIONS[0]


def test_notifications_and_bad_messages():
    s = mcp.Server(NoTools())
    assert s.handle({"jsonrpc": "2.0", "method": "notifications/x"}) is None
    assert s.handle([req(1, "tools/list")])["error"]["code"] == -32600
    assert s.handle({"id": 1, "method": "x"})["error"]["code"] == -32600
    assert s.handle(req(1, "nope"))["error"]["code"] == -32601


def test_the_tools_are_named_as_a_vj_would_say_them():
    tools = mcp.Server(NoTools()).handle(
        req(1, "tools/list"))["result"]["tools"]
    names = [t["name"] for t in tools]
    assert names == ["see", "describe", "set", "look", "mode", "do",
                     "play_cues", "check_cues", "stop_cues", "watch",
                     "sessions", "recipes", "play_recipe"]
    for t in tools:
        assert len(t["description"]) > 80, t["name"]
        assert "—" not in t["description"] and "!" not in t["description"]
        schema = t["inputSchema"]
        assert schema["type"] == "object"
        assert schema["additionalProperties"] is False, t["name"]
        for name, prop in schema["properties"].items():
            assert prop.get("description"), (t["name"], name)
        assert t["annotations"]["readOnlyHint"] == (t["name"] in (
            "see", "describe", "check_cues", "watch", "sessions", "recipes"))


@pytest.mark.parametrize("name, args, says", [
    ("set", {"id": "x"}, "needs `value`"),
    ("set", {"id": "x", "value": 1, "colour": 2}, "has no `colour`"),
    ("set", {"id": "x", "value": 1, "glide": -1}, "at least 0"),
    ("see", {"width": 5}, "at least 160"),
    ("set", {"id": "x", "value": [1]}, "must be a string or a number"),
    ("play_cues", {"cues": []}, "at least 1"),
    ("play_cues", {"cues": [{"set": {}}]}, "needs `at`"),
])
def test_arguments_that_do_not_fit_are_a_tool_error_in_words(name, args,
                                                             says):
    r = mcp.Server(NoTools()).handle(
        req(1, "tools/call", {"name": name, "arguments": args}))["result"]
    assert r["isError"] is True and says in text_of(r)


def test_an_unknown_tool_is_an_invalid_params_error():
    r = mcp.Server(NoTools()).handle(req(1, "tools/call", {"name": "fly"}))
    assert r["error"]["code"] == -32602 and "see" in r["error"]["message"]


def test_a_tool_that_breaks_is_still_an_answer():
    class Broken:
        def call(self, *a, **k):
            raise RuntimeError("boom")
    r = mcp.Server(Broken()).handle(
        req(1, "tools/call", {"name": "sessions"}))["result"]
    assert r["isError"] is True and "boom" in text_of(r)


def test_serve_answers_line_by_line_and_drops_a_cancelled_request():
    class Slow:
        def call(self, name, args, cancelled=lambda: False):
            end = time.time() + 2
            while time.time() < end and not cancelled():
                time.sleep(0.01)
            return mcp._text("done"), False
    lines = [json.dumps(req(1, "tools/call", {"name": "sessions"})),
             json.dumps({"jsonrpc": "2.0", "method": "notifications/cancelled",
                         "params": {"requestId": 1}}),
             "not json",
             json.dumps(req(2, "tools/list"))]
    out = io.BytesIO()
    t0 = time.time()
    mcp.serve(io.BytesIO(("\n".join(lines) + "\n").encode()), out,
              mcp.Server(Slow()))
    replies = [json.loads(l) for l in out.getvalue().decode().splitlines()]
    assert [r.get("id") for r in replies] == [None, 2]
    assert replies[0]["error"]["code"] == -32700
    assert time.time() - t0 < 1.5


def test_print_config_points_at_this_install(capsys):
    assert cli.main(["mcp", "--print-config"]) == 0
    cfg = json.loads(capsys.readouterr().out)
    entry = cfg["mcpServers"]["lighteater"]
    assert entry["command"] == sys.executable
    assert entry["args"] == ["-m", "dtouch", "mcp"]
    assert entry["env"]["PYTHONPATH"] == ROOT


def test_the_kit_snippet_has_the_same_shape():
    with open(os.path.join(ROOT, "docs", "agent-kit", "mcp.json")) as f:
        kit = json.load(f)
    entry = kit["mcpServers"]["lighteater"]
    assert entry["args"] == mcp.config_snippet()["mcpServers"][
        "lighteater"]["args"]


def test_the_server_never_holds_the_persons_credential():
    source = open(mcp.__file__, encoding="utf-8").read()
    assert "person_token" not in source
    assert "LIGHTEATER_AS_PERSON" not in source


# ------------------------------------------------ with nothing running

def test_with_nothing_running_the_tools_say_how_to_start_one():
    tools = mcp.Tools()
    content, err = tools.call("sessions", {})
    assert err is False and "--source synthetic" in content[0]["text"]
    content, err = tools.call("see", {})
    assert err is True and "No instrument is running" in content[0]["text"]
    content, err = tools.call("describe", {"mode": "physarum"})
    assert err is False and "physarum.gain" in content[0]["text"]



def test_describe_and_recipes_still_answer_to_lag():
    """Lag is Afterself's old id (dtouch.renames): both tools read it."""
    tools = mcp.Tools()
    content, err = tools.call("describe", {"mode": "lag"})
    text = content[0]["text"]
    assert err is False and "afterself.depth" in text, text
    content, err = tools.call("recipes", {"mode": "lag"})
    text = content[0]["text"]
    assert err is False and not text.startswith("No recipes"), text
    assert "afterself" in text

# ------------------------------------------------- the tools, on a toy

@pytest.fixture
def live(tmp_path, monkeypatch):
    with Live(tmp_path, monkeypatch) as lv:
        deadline = time.time() + 20
        while lv.core.status().get("frame", 0) < 10:
            assert time.time() < deadline
            time.sleep(0.05)
        yield lv


@pytest.fixture
def tools():
    return mcp.Tools()


def test_see_is_a_picture_and_the_status_in_words(live, tools):
    content, err = tools.call("see", {"width": 160})
    assert err is False
    assert content[0]["type"] == "image"
    assert content[0]["mimeType"] == "image/jpeg"
    assert base64.b64decode(content[0]["data"])[:2] == b"\xff\xd8"
    assert "You are flying" in content[1]["text"]


def test_set_matches_and_says_how_much_the_picture_changed(live, tools):
    content, err = tools.call("set", {"id": "gain", "value": "min",
                                      "glide": 0.5})
    text = content[0]["text"]
    assert err is False
    assert "matched gain to toy.gain" in text and "matched min to 0" in text
    assert "Picture: " in text
    assert "did not change" not in text


def test_describe_is_short_and_finds(live, tools):
    short = tools.call("describe", {})[0][0]["text"]
    assert "Modes (mode):" in short and "toy.gain" not in short
    found = tools.call("describe", {"find": "bright"})[0][0]["text"]
    assert "toy.gain" in found
    mode = tools.call("describe", {"mode": "toy"})[0][0]["text"]
    assert "toy.gain: 0 to 2" in mode and "Commands (do):" in mode


def test_an_unknown_look_names_the_nearest(live, tools):
    text = tools.call("look", {"name": "zzzz", "wait": 0})[0][0]["text"]
    assert text.startswith("refused") and "nearest looks:" in text
    assert "What to do:" in text


def test_a_person_flying_is_a_refusal_in_words(live, tools, monkeypatch,
                                               capsys):
    tools.call("see", {"width": 160})       # the server meets the session
    monkeypatch.setenv("LIGHTEATER_AS_PERSON", "1")
    assert cli.main(["set", "toy.gain", "1.5", "--as", "human"]) == 0
    content, err = tools.call("set", {"id": "toy.gain", "value": 0.2})
    text = content[0]["text"]
    assert err is False
    assert "a person is flying" in text
    assert "Do not hand back for them" in text
    watched = tools.call("watch", {"seconds": 1})[0][0]["text"]
    assert "a person took the controls" in watched
    # a second watch reports only what came after the first
    again = tools.call("watch", {"seconds": 1})[0][0]["text"]
    assert "a person took the controls" not in again


def test_cues_are_checked_whole(live, tools):
    bad = [{"at": 0, "set": {"toy.nope": 1}}, {"at": 1, "look": "nope"}]
    text = tools.call("check_cues", {"cues": bad})[0][0]["text"]
    assert "2 problems" in text and "toy.nope" in text and "nope" in text
    good = [{"at": 0, "set": {"toy.gain": 0.5}}]
    text = tools.call("play_cues", {"cues": good, "title": "t"})[0][0]["text"]
    assert text.startswith("playing: 1 cues")
    text = tools.call("stop_cues", {})[0][0]["text"]
    assert text.startswith("applied")


# ------------------------------------------------------- end to end

def _rpc(proc, rid, method, params=None):
    proc.stdin.write((json.dumps(req(rid, method, params)) + "\n").encode())
    proc.stdin.flush()
    line = proc.stdout.readline()
    assert line, "the MCP server closed its output"
    reply = json.loads(line)
    assert reply["id"] == rid
    return reply["result"]


def _call(proc, rid, _tool, **args):
    r = _rpc(proc, rid, "tools/call", {"name": _tool, "arguments": args})
    assert r["isError"] is False, text_of(r)
    return r


def test_mcp_over_stdio_drives_a_real_headless_instrument(tmp_path):
    """see, mode, set with a glide, see: the picture changed. Then a
    person takes the controls and the next set is refused in words."""
    env = dict(os.environ)
    env.pop("PYTEST_CURRENT_TEST", None)
    env.pop("LIGHTEATER_AS_PERSON", None)
    inst = subprocess.Popen(
        [sys.executable, "-m", "dtouch", "run", "--headless", "--source",
         "synthetic", "--mode", "dithergirl", "--res", "320x180", "--json"],
        cwd=ROOT, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    server = None
    try:
        pid = json.loads(inst.stdout.readline())["pid"]
        deadline = time.time() + 60
        while _session.find(pid)[0] is None:
            assert time.time() < deadline
            time.sleep(0.1)
        server = subprocess.Popen(
            [sys.executable, "-m", "dtouch", "mcp"], cwd=ROOT, env=env,
            stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            stderr=subprocess.PIPE)
        found = _rpc(server, 1, "server/discover")
        assert V in found["supportedVersions"]
        assert len(_rpc(server, 2, "tools/list")["tools"]) == 13
        _call(server, 3, "sessions")

        before = _call(server, 4, "see", width=320)
        assert before["content"][0]["type"] == "image"

        r = _call(server, 5, "mode", name="physarum")
        text = text_of(r)
        assert "mode physarum" in text
        assert ("Picture: changed a lot" in text
                or "Picture: clearly changed" in text)

        r = _call(server, 6, "set", id="physarum.exposure", value="max",
                  glide=1.5)
        text = text_of(r)
        assert "gliding" in text and "Picture:" in text
        assert "Picture: did not change" not in text

        after = _call(server, 7, "see", width=320)
        assert after["content"][0]["data"] != before["content"][0]["data"]
        assert "Physarum (physarum)" in text_of(after)

        r = _call(server, 8, "watch", seconds=1)
        assert "physarum.exposure landed at 8" in text_of(r)

        # a person touches the controls from their terminal
        person = dict(env, LIGHTEATER_AS_PERSON="1")
        subprocess.run([sys.executable, "-m", "dtouch", "set",
                        "physarum.gain", "1.2", "--as", "human"],
                       cwd=ROOT, env=person, check=True, timeout=60,
                       capture_output=True)
        r = _call(server, 9, "set", id="physarum.gain", value=2)
        text = text_of(r)
        assert "a person is flying" in text
        assert "Do not hand back for them" in text
        r = _call(server, 10, "see", width=160)
        assert "A person is flying" in text_of(r)
    finally:
        if server is not None:
            server.stdin.close()
            try:
                server.wait(10)
            except subprocess.TimeoutExpired:
                server.kill()
        subprocess.run([sys.executable, "-m", "dtouch", "stop", "--session",
                        str(inst.pid)], cwd=ROOT, env=env, timeout=60,
                       capture_output=True)
        try:
            inst.wait(30)
        except subprocess.TimeoutExpired:
            inst.kill()
            inst.wait(10)
    assert server.returncode == 0


def test_a_recipe_too_short_says_the_match_and_why(live, tools):
    text = tools.call("play_recipe", {"name": "bend and heal",
                                      "over": 5})[0][0]["text"]
    assert text.startswith("refused: recipe bend-and-heal needs at least")
    assert "matched bend and heal to bend-and-heal" in text
