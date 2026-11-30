"""The loopback control server (dtouch.server) and the session registry.

A toy instrument runs on its own thread; requests go over real HTTP to
127.0.0.1 on an ephemeral port.
"""
import inspect
import json
import os
import stat
import urllib.error
import urllib.request

import pytest

from dtouch import session as session_mod
from dtouch.server import ControlServer

from rig import Live


def http(live, method, path, body=None, token="right", host=None, timeout=10):
    url = "http://127.0.0.1:%d%s" % (live.server.port, path)
    data = None if body is None else (
        body if isinstance(body, bytes) else json.dumps(body).encode())
    req = urllib.request.Request(url, data=data, method=method)
    if token == "right":
        req.add_header("Authorization", "Bearer " + live.server.token)
    elif token == "person":
        req.add_header("Authorization", "Bearer " + live.server.person_token)
    elif token:
        req.add_header("Authorization", "Bearer " + token)
    if host:
        req.add_header("Host", host)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, r.read(), r.headers
    except urllib.error.HTTPError as e:
        return e.code, e.read(), e.headers


def js(live, method, path, body=None, **kw):
    code, raw, _ = http(live, method, path, body, **kw)
    return code, json.loads(raw.decode())


@pytest.fixture
def live(tmp_path, monkeypatch):
    with Live(tmp_path, monkeypatch) as lv:
        yield lv


# ---------------------------------------------------------- where it listens

def test_it_binds_loopback_only_and_has_no_option_to_do_otherwise(live):
    assert live.server.address == "127.0.0.1"
    assert live.server._httpd.socket.getsockname()[0] == "127.0.0.1"
    assert live.server.port > 0
    params = inspect.signature(ControlServer.__init__).parameters
    assert not any(n in params for n in ("host", "address", "bind"))
    src = inspect.getsource(inspect.getmodule(ControlServer))
    assert "0.0.0.0" not in src


def test_the_session_file_is_private_and_names_the_port_and_token(live):
    path = live.server.session_file
    assert os.path.dirname(path) == os.path.join(
        os.environ["LIGHTEATER_RUNTIME"], "sessions")
    data = json.load(open(path))
    assert data["port"] == live.server.port
    assert data["token"] == live.server.token and len(data["token"]) >= 32
    assert data["pid"] == os.getpid() and data["mode"] == "toy"
    if os.name == "posix":
        assert stat.S_IMODE(os.stat(path).st_mode) == 0o600
        assert stat.S_IMODE(os.stat(os.path.dirname(path)).st_mode) == 0o700
    listed = session_mod.list_sessions()
    assert [s["pid"] for s in listed] == [os.getpid()]


def test_closing_the_server_removes_the_session_file(tmp_path, monkeypatch):
    with Live(tmp_path, monkeypatch) as lv:
        path = lv.server.session_file
        assert os.path.exists(path)
    assert not os.path.exists(path)
    assert session_mod.list_sessions() == []


# ------------------------------------------------------------------- auth

def test_no_token_or_a_wrong_one_is_refused(live):
    for token in (None, "wrong", live.server.token[:-1]):
        code, body = js(live, "GET", "/status", token=token)
        assert code == 401 and body["error"] == "unauthorized"
    code, body = js(live, "POST", "/set", {"id": "toy.gain", "value": 2},
                    token=None)
    assert code == 401
    assert live.host.ui.toy_gain == 1.0


def test_a_foreign_host_header_is_refused(live):
    code, body = js(live, "GET", "/status", host="evil.example:80")
    assert code == 403 and body["error"] == "bad_host"
    code, _ = js(live, "GET", "/status",
                 host="localhost:%d" % live.server.port)
    assert code == 200


# ------------------------------------------------------------------- reads

def test_describe_status_and_get(live):
    code, d = js(live, "GET", "/describe")
    assert code == 200 and d["running"] and "toy.gain" in d["modes"]["toy"]["params"]
    code, st = js(live, "GET", "/status")
    assert code == 200 and st["mode"] == "toy" and st["pilot"] == "agent"
    assert "brightness" in st and "motion" in st and "human_last_touch" in st
    code, one = js(live, "GET", "/get?id=toy.gain")
    assert one["value"] == 1.0
    code, allv = js(live, "GET", "/get")
    assert allv["values"]["toy.shape"] == "bars"
    code, bad = js(live, "GET", "/get?id=toy.nope")
    assert code == 200 and bad["ok"] is False and bad["error"] == "unknown_id"


def test_snapshot_jpg_and_png(live):
    code, raw, headers = http(live, "GET", "/snapshot.jpg?w=96")
    assert code == 200 and headers["Content-Type"] == "image/jpeg"
    assert raw[:2] == b"\xff\xd8"
    assert headers["X-LightEater-Mode"] == "toy"
    assert headers["X-LightEater-Look"] == "plain"
    code, raw, headers = http(live, "GET", "/snapshot.png")
    assert code == 200 and raw[:4] == b"\x89PNG"
    code, body = js(live, "GET", "/snapshot.jpg?w=wide")
    assert code == 400


def test_watch_streams_status_lines_and_events(live):
    js(live, "POST", "/set", {"id": "toy.gain", "value": 1.02})
    code, raw, headers = http(live, "GET", "/watch?every=0.2&seconds=0.7")
    assert code == 200 and headers["Content-Type"] == "application/x-ndjson"
    lines = [json.loads(l) for l in raw.decode().splitlines()]
    kinds = [l["type"] for l in lines]
    assert kinds[-1] == "end" and lines[-1]["reason"] == "time"
    assert kinds.count("status") >= 2
    events = [l for l in lines if l["type"] == "event"]
    assert any(e["event"] == "set" and e["id"] == "toy.gain" for e in events)
    status = next(l for l in lines if l["type"] == "status")
    assert status["mode"] == "toy" and "pilot" in status


# ------------------------------------------------------------------ writes

def test_set_do_mode_look_over_http(live):
    code, r = js(live, "POST", "/set", {"id": "toy.gain", "value": 1.6,
                                        "glide": 0.4})
    assert code == 200 and r["result"] == "gliding"
    code, r = js(live, "POST", "/set", {"id": "toy.shape", "value": "dots"})
    assert r["ok"] and r["result"] in ("applied", "deferred")
    code, r = js(live, "POST", "/do", {"command": "toy.poke"})
    assert r["ok"]
    code, r = js(live, "POST", "/look", {"name": "hot"})
    assert r["ok"] and r["look"] == "hot"
    code, r = js(live, "POST", "/mode", {"name": "toy2"})
    assert r["ok"] and r["mode"] == "toy2"
    # refusals are the instrument's answer: HTTP 200, ok false, in words
    code, r = js(live, "POST", "/set", {"id": "toy.gain", "value": "loud"})
    assert code == 200 and r["ok"] is False and r["result"] == "refused"
    assert "number" in r["message"]


def test_the_server_only_enqueues(live):
    """A handler thread never runs the command itself: it lands on the loop
    thread."""
    import time
    js(live, "POST", "/do", {"command": "toy.poke"})
    deadline = time.time() + 5
    while live.host.mode.poked == 0 and time.time() < deadline:
        time.sleep(0.02)
    assert live.host.mode.threads == {live.thread.ident}


def test_the_lease_and_hand_back_over_http(live):
    live.core.post("set", id="toy.gain", value=1.01).wait(5)   # an agent acted
    live.host.human_touched("key")
    code, r = js(live, "POST", "/set", {"id": "toy.gain", "value": 0.4})
    assert code == 200 and r["error"] == "paused" and r["pilot"] == "human"
    assert r["handback"]["command"] == "lighteater handback"
    code, r = js(live, "POST", "/handback", {"actor": "agent"})
    assert r["error"] == "not_for_agents"
    # the hand-back is the person's: it takes the person's credential
    code, r = js(live, "POST", "/handback", {}, token="person")
    assert r["ok"] and r["pilot"] == "agent"
    code, r = js(live, "POST", "/set", {"id": "toy.gain", "value": 1.02})
    assert r["ok"]


# ------------------------------------------ who is asking is the credential

def test_the_session_carries_a_separate_credential_for_the_person(live):
    data = json.load(open(live.server.session_file))
    assert data["person_token"] == live.server.person_token
    assert len(data["person_token"]) >= 32
    assert data["person_token"] != data["token"]
    # either credential may read
    assert js(live, "GET", "/status", token="person")[0] == 200


def test_a_body_field_cannot_make_a_request_the_persons(live):
    """`"actor": "human"` in the body is a claim, not a credential. With the
    session token it is refused outright, whatever the verb."""
    live.core.post("set", id="toy.gain", value=1.01).wait(5)
    live.host.human_touched("key")
    for path, body in (
            ("/set", {"id": "toy.gain", "value": 0.4, "actor": "human"}),
            ("/set", {"id": "global.res", "value": "720p", "actor": "human"}),
            ("/do", {"command": "param.next", "actor": "human"}),
            ("/do", {"command": "app.quit", "actor": "human"}),
            ("/mode", {"name": "toy2", "actor": "human"}),
            ("/look", {"name": "hot", "actor": "human"}),
            ("/cue", {"cues": [{"at": 0, "set": {"toy.shape": "dots"}}],
                      "actor": "human"}),
            ("/handback", {"actor": "human"})):
        code, r = js(live, "POST", path, body)
        assert code == 403 and r["ok"] is False, path
        assert r["error"] == "not_a_person", path
    assert live.host.pilot == "human"
    assert live.host.ui.toy_gain == pytest.approx(1.01)
    assert live.host.mode.id == "toy" and live.host.ps.quit is False


def test_the_session_token_alone_cannot_hand_the_controls_back(live):
    """An empty hand-back used to count as the person's. The agent never
    takes the controls itself."""
    live.core.post("set", id="toy.gain", value=1.01).wait(5)
    live.host.human_touched("key")
    code, r = js(live, "POST", "/handback", {})
    assert code == 200 and r["ok"] is False
    assert r["error"] == "not_for_agents"
    assert live.host.pilot == "human"
    code, r = js(live, "POST", "/set", {"id": "toy.gain", "value": 0.4})
    assert r["error"] == "paused"


def test_the_persons_credential_is_never_refused_by_the_lease(live):
    live.host.human_touched("key")
    code, r = js(live, "POST", "/set", {"id": "toy.gain", "value": 2},
                 token="person")
    assert r["result"] == "applied" and live.host.ui.toy_gain == 2.0
    # and it cannot be talked down to an agent, or up from one, by the body
    code, r = js(live, "POST", "/set", {"id": "toy.gain", "value": 1.5,
                                        "actor": "agent"}, token="person")
    assert r["result"] == "applied"


class _FakeMic:
    opened = 0

    def __init__(self):
        self.available = False

    def start(self):
        type(self).opened += 1

    def stop(self):
        pass

    def levels(self):
        return None


@pytest.mark.parametrize("flag", [None, "0"])
def test_no_credential_opens_the_microphone_from_outside(
        tmp_path, monkeypatch, flag):
    """The person's credential lifts the pilot lease, never device consent.
    Without the launch's own yes, sound react is refused for every remote
    caller, and LIGHTEATER_ALLOW_MIC=0 is a no for everyone."""
    import time
    from dtouch import shell as shell_mod
    _FakeMic.opened = 0
    monkeypatch.setattr(shell_mod, "LiveMic", _FakeMic)
    if flag is not None:
        monkeypatch.setenv("LIGHTEATER_ALLOW_MIC", flag)
    with Live(tmp_path, monkeypatch) as lv:
        for token in ("right", "person"):
            code, r = js(lv, "POST", "/set", {"id": "global.audio",
                                              "value": True}, token=token)
            assert r["ok"] is False and r["error"] == "needs_a_person", token
            code, r = js(lv, "POST", "/do", {"command": "audio.toggle"},
                         token=token)
            assert r["ok"] is False, token
        time.sleep(0.2)                       # a few frames for the loop
        assert lv.host.ui.audio is False and lv.host.mic is None
    assert _FakeMic.opened == 0


def test_cue_over_http(live):
    code, r = js(live, "POST", "/cue", {"cues": [
        {"at": 0, "set": {"toy.shape": "noise"}}]})
    assert r["ok"] and r["result"] == "playing"
    code, r = js(live, "POST", "/cue", {"cues": [{"at": 0, "look": "nope"}],
                                        "action": "check"})
    assert r["error"] == "bad_cues" and "no look nope" in r["problems"][0]
    code, r = js(live, "POST", "/cue", {"action": "stop"})
    assert r["ok"]


def test_transport_errors_are_http_errors(live):
    assert js(live, "GET", "/nope")[0] == 404
    assert js(live, "POST", "/nope", {})[0] == 404
    code, r = js(live, "POST", "/set", b"{not json")
    assert code == 400 and r["error"] == "bad_json"
    code, r = js(live, "POST", "/set", [1, 2])
    assert code == 400
    code, r = js(live, "POST", "/set", {"id": "toy.gain"})
    assert code == 400 and "id and value" in r["reason"]


def test_a_watch_interval_that_is_not_a_number_is_a_plain_400(live, capfd):
    for q in ("every=nan", "every=inf", "seconds=nan", "every=-inf",
              "seconds=inf"):
        code, r = js(live, "GET", "/watch?" + q)
        assert code == 400 and r["error"] == "bad_request", q
    assert js(live, "GET", "/status")[0] == 200
    assert "Traceback" not in capfd.readouterr().err


def test_json_nested_too_deep_is_a_plain_400(live, capfd):
    code, r = js(live, "POST", "/cue", b"[" * 100000)
    assert code == 400 and r["error"] == "bad_json"
    assert js(live, "GET", "/status")[0] == 200
    assert "Traceback" not in capfd.readouterr().err


def _threads():
    import threading
    return threading.active_count()


def test_a_connection_that_says_nothing_is_dropped(live, monkeypatch, capfd):
    """An idle socket used to pin a handler thread for as long as the
    client cared to stay."""
    import socket
    import time
    from dtouch import server as server_mod
    assert server_mod._Handler.timeout is not None
    assert 0 < server_mod._Handler.timeout <= 30
    monkeypatch.setattr(server_mod._Handler, "timeout", 0.3)
    before = _threads()
    socks = [socket.create_connection(("127.0.0.1", live.server.port))
             for _ in range(20)]
    # one sends a request line and a body that never arrives in full
    socks[0].sendall(("POST /set HTTP/1.0\r\nHost: 127.0.0.1:%d\r\n"
                      "Authorization: Bearer %s\r\nContent-Length: 100\r\n"
                      "\r\n{" % (live.server.port, live.server.token)
                      ).encode())
    deadline = time.time() + 5
    while _threads() > before and time.time() < deadline:
        time.sleep(0.05)
    assert _threads() <= before
    for s in socks:
        s.settimeout(2)
        try:
            got = s.recv(1)
        except (ConnectionAbortedError, ConnectionResetError):
            # Windows reports the server's hang-up as an aborted or reset
            # connection (WSAECONNABORTED, WSAECONNRESET), not an end of file
            if os.name != "nt":
                raise
            got = b""
        assert got == b""                    # the server hung up
        s.close()
    assert js(live, "GET", "/status")[0] == 200
    assert "Traceback" not in capfd.readouterr().err


def test_stop_ends_the_loop_and_later_requests_say_not_running(live):
    code, r = js(live, "POST", "/stop", {})
    assert code == 200 and r["ok"]
    live.thread.join(10)
    assert not live.thread.is_alive()
    code, r = js(live, "GET", "/status")
    assert code == 503 and r["error"] == "not_running"


# -------------------------------------------------------------- the registry

def test_a_dead_processs_session_file_is_pruned(tmp_path):
    rt = str(tmp_path / "rt")
    path = session_mod.write(1234, "t" * 40, runtime_dir=rt, pid=2 ** 22 + 12345)
    assert os.path.exists(path)
    assert session_mod.list_sessions(rt) == []
    assert not os.path.exists(path)


def test_garbage_in_the_folder_is_skipped(tmp_path):
    rt = str(tmp_path / "rt")
    session_mod.write(1234, "t" * 40, runtime_dir=rt)
    d = session_mod.sessions_dir(rt)
    open(os.path.join(d, "junk.json"), "w").write("{not json")
    open(os.path.join(d, "note.txt"), "w").write("hello")
    open(os.path.join(d, "half.json"), "w").write('{"pid": 1}')
    assert [s["port"] for s in session_mod.list_sessions(rt)] == [1234]


def test_find_picks_the_only_session_or_asks_which(tmp_path):
    rt = str(tmp_path / "rt")
    s, problem = session_mod.find(runtime_dir=rt)
    assert s is None and "lighteater run" in problem
    session_mod.write(1111, "a" * 40, runtime_dir=rt, pid=os.getpid())
    s, problem = session_mod.find(runtime_dir=rt)
    assert s["port"] == 1111 and problem is None
    session_mod.write(2222, "b" * 40, runtime_dir=rt, pid=os.getppid())
    s, problem = session_mod.find(runtime_dir=rt)
    assert s is None and "--session PID" in problem
    s, problem = session_mod.find(os.getppid(), runtime_dir=rt)
    assert s["port"] == 2222
    s, problem = session_mod.find(999999999, runtime_dir=rt)
    assert s is None and "999999999" in problem


def test_pid_alive_never_signals_and_knows_this_process():
    assert session_mod.pid_alive(os.getpid())
    assert not session_mod.pid_alive(0)
    assert not session_mod.pid_alive("nope")
    assert not session_mod.pid_alive(2 ** 22 + 54321)


def test_a_server_that_cannot_write_its_session_file_does_not_stay_up(
        tmp_path, monkeypatch):
    """Without the session file no client can find the token, so a server
    nobody can reach is closed rather than left listening."""
    def fail(*a, **k):
        raise OSError("read-only")
    with Live(tmp_path, monkeypatch) as lv:
        other = ControlServer(lv.core)
        monkeypatch.setattr(session_mod, "write", fail)
        with pytest.raises(OSError):
            other.start()
        assert other.port is None and other.session_file is None


# ------------------------------------------- the session file and its folder

posix = pytest.mark.skipif(os.name != "posix", reason="POSIX permissions")


@posix
def test_writing_over_a_file_that_is_already_there_keeps_the_token_private(
        tmp_path):
    rt = str(tmp_path / "rt")
    d = session_mod.sessions_dir(rt)
    os.makedirs(d)
    path = os.path.join(d, "%d.json" % os.getpid())
    with open(path, "w") as f:
        f.write("{}")
    os.chmod(path, 0o644)
    assert session_mod.write(1234, "t" * 40, runtime_dir=rt) == path
    assert stat.S_IMODE(os.stat(path).st_mode) == 0o600
    assert json.load(open(path))["token"] == "t" * 40


@posix
def test_the_token_is_never_written_through_a_link(tmp_path):
    rt = str(tmp_path / "rt")
    d = session_mod.sessions_dir(rt)
    os.makedirs(d)
    target = tmp_path / "elsewhere.txt"
    target.write_text("untouched")
    path = os.path.join(d, "%d.json" % os.getpid())
    os.symlink(str(target), path)
    session_mod.write(1234, "t" * 40, runtime_dir=rt)
    assert target.read_text() == "untouched"
    assert not os.path.islink(path)
    assert stat.S_IMODE(os.lstat(path).st_mode) == 0o600
    assert json.load(open(path))["token"] == "t" * 40


@posix
def test_a_runtime_folder_that_is_a_link_is_refused(tmp_path):
    real = tmp_path / "real"
    real.mkdir()
    os.symlink(str(real), str(tmp_path / "rt"))
    with pytest.raises(OSError):
        session_mod.write(1234, "t" * 40, runtime_dir=str(tmp_path / "rt"))
    assert list(real.iterdir()) == []


@posix
def test_a_runtime_folder_someone_else_owns_is_refused(tmp_path, monkeypatch):
    rt = tmp_path / "rt"
    rt.mkdir()
    real_uid = os.getuid()
    monkeypatch.setattr(os, "getuid", lambda: real_uid + 1)
    with pytest.raises(OSError):
        session_mod.write(1234, "t" * 40, runtime_dir=str(rt))
    assert list(rt.iterdir()) == []
    assert session_mod.list_sessions(str(rt)) == []


@posix
def test_a_folder_that_cannot_be_made_private_is_an_error(tmp_path,
                                                         monkeypatch):
    from dtouch import paths

    def no_chmod(*a, **k):
        raise PermissionError("not yours")
    monkeypatch.setattr(os, "chmod", no_chmod)
    with pytest.raises(OSError):
        paths.ensure_dir(str(tmp_path / "x"), private=True)


@posix
def test_sessions_planted_in_a_folder_others_can_write_are_not_trusted(
        tmp_path):
    """The client side of the same door: a session file names a port that
    commands and the token are sent to."""
    rt = str(tmp_path / "rt")
    session_mod.write(1111, "a" * 40, runtime_dir=rt, pid=os.getpid())
    d = session_mod.sessions_dir(rt)
    assert [s["port"] for s in session_mod.list_sessions(rt)] == [1111]
    os.chmod(d, 0o777)
    assert session_mod.list_sessions(rt) == []
    s, problem = session_mod.find(runtime_dir=rt)
    assert s is None and "not private" in problem
    os.chmod(d, 0o700)
    # a link in the folder is not a session, wherever it points
    elsewhere = tmp_path / "planted.json"
    elsewhere.write_text(json.dumps({"pid": os.getppid(), "port": 2222,
                                     "token": "b" * 40}))
    os.symlink(str(elsewhere), os.path.join(d, "%d.json" % os.getppid()))
    assert [s["port"] for s in session_mod.list_sessions(rt)] == [1111]
