"""The control page's host (dtouch.gui and the /gui/ routes of dtouch.server).

Three things are held here: what is served (files from gui_static only,
with a policy that allows this origin and nothing else), who may ask (a
browser signs in once with a nonce and gets a cookie that stands for the
person), and what a hostile page cannot do with that cookie.

Requests go over real HTTP to a toy instrument on its own thread, with
`http.client` so every header is exactly what the test says.
"""
import http.client
import json
import os

import pytest

from dtouch import gui
from dtouch import server as server_mod

from rig import Live


@pytest.fixture
def live(tmp_path, monkeypatch):
    with Live(tmp_path, monkeypatch) as lv:
        yield lv


def ask(live, method, path, body=None, headers=None, token=None, cookie=None,
        origin=None, host=None):
    """One request, nothing added but what is asked for. Returns
    (status, headers, body bytes)."""
    port = live.server.port
    h = {"Host": host or "127.0.0.1:%d" % port}
    if token == "agent":
        h["Authorization"] = "Bearer " + live.server.token
    elif token == "person":
        h["Authorization"] = "Bearer " + live.server.person_token
    if cookie:
        h["Cookie"] = cookie
    if origin == "own":
        h["Origin"] = "http://127.0.0.1:%d" % port
    elif origin:
        h["Origin"] = origin
    h.update(headers or {})
    data = None
    if body is not None:
        data = body if isinstance(body, bytes) else json.dumps(body).encode()
        h["Content-Length"] = str(len(data))
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
    try:
        conn.putrequest(method, path, skip_host=True,
                        skip_accept_encoding=True)
        for k, v in h.items():
            conn.putheader(k, v)
        conn.endheaders(data)
        r = conn.getresponse()
        return r.status, r.headers, r.read()
    finally:
        conn.close()


def sign_in(live):
    """What `lighteater gui` and the browser do between them. Returns the
    Cookie header a browser would now send."""
    code, _, raw = ask(live, "POST", "/gui/nonce", {}, token="person")
    assert code == 200
    path = json.loads(raw)["path"]
    code, headers, _ = ask(live, "GET", path)
    assert code == 303
    return headers["Set-Cookie"].split(";")[0]


# ----------------------------------------------------------- resolving paths

@pytest.fixture
def root(tmp_path):
    r = tmp_path / "static"
    (r / "shared").mkdir(parents=True)
    (r / "skins" / "one").mkdir(parents=True)
    (r / "shared" / "le.js").write_text("export {};")
    (r / "shared" / "notes.md").write_text("not served")
    (r / "shared" / ".secret.json").write_text("{}")
    (r / "skins" / "one" / "index.html").write_text("<!doctype html>")
    (r / "skins" / "one" / "style.css").write_text("p{}")
    (tmp_path / "outside.json").write_text('{"token": "x"}')
    return str(r)


def test_a_file_resolves_with_its_type(root):
    kind, path, ctype = gui.resolve("shared/le.js", root)
    assert kind == "file" and path.endswith(os.path.join("shared", "le.js"))
    assert ctype.startswith("text/javascript")
    assert gui.resolve("skins/one/style.css", root)[2].startswith("text/css")
    assert gui.resolve("skins/one/", root)[1].endswith("index.html")
    assert gui.resolve("skins/one/", root)[2].startswith("text/html")


@pytest.mark.parametrize("rel", [
    "../outside.json", "shared/../../outside.json", "..", "../",
    "%2e%2e/outside.json", "shared/%2e%2e/%2e%2e/outside.json",
    "..%2foutside.json", "shared%2f..%2f..%2foutside.json",
    "shared/..\\..\\outside.json", "/etc/passwd", "//etc/passwd",
    "shared//le.js", "shared/./le.js", "shared/le.js%00.html",
    "shared/.secret.json", ".git/config", "shared/le.js/",
    "c:/windows/win.ini", "shared/le.js\x00",
])
def test_nothing_outside_the_folder_resolves(root, rel):
    assert gui.resolve(rel, root) is None


def test_a_folder_is_never_listed(root):
    assert gui.resolve("shared/", root) is None          # no index.html
    assert gui.resolve("skins/", root) is None
    # a folder asked for without its slash is sent to the slash, so the
    # page's own relative links resolve
    assert gui.resolve("skins/one", root) == ("redirect", "skins/one/")
    assert gui.resolve("shared", root) == ("redirect", "shared/")


def test_a_file_of_an_unknown_type_is_not_served(root):
    assert gui.resolve("shared/notes.md", root) is None


def test_a_link_that_leads_outside_is_not_followed(root, tmp_path):
    os.symlink(str(tmp_path / "outside.json"),
               os.path.join(root, "shared", "leak.json"))
    os.symlink(str(tmp_path), os.path.join(root, "skins", "away"))
    assert gui.resolve("shared/leak.json", root) is None
    assert gui.resolve("skins/away/outside.json", root) is None
    assert gui.resolve("skins/away/", root) is None


# -------------------------------------------------------------------- skins

def test_a_skin_is_a_folder_with_an_index(root):
    os.makedirs(os.path.join(root, "skins", "empty"))
    os.makedirs(os.path.join(root, "skins", "Bad Name"))
    open(os.path.join(root, "skins", "Bad Name", "index.html"), "w").close()
    with open(os.path.join(root, "skins", "one", "skin.json"), "w") as f:
        json.dump({"title": "One", "about": "the  first\none"}, f)
    assert gui.list_skins(root) == [{
        "name": "one", "title": "One", "about": "the first one",
        "url": "/gui/skins/one/"}]


def test_the_chosen_skin_is_remembered_in_the_data_folder(root):
    os.makedirs(os.path.join(root, "skins", "two"))
    open(os.path.join(root, "skins", "two", "index.html"), "w").close()
    assert gui.chosen_skin(root) == "one"          # no default here: the first
    assert gui.choose_skin("two", root) == "two"
    assert gui.chosen_skin(root) == "two"
    assert gui.choice_path().startswith(os.environ["LIGHTEATER_HOME"])
    with pytest.raises(ValueError) as e:
        gui.choose_skin("three", root)
    assert "one, two" in str(e.value)
    assert gui.chosen_skin(root) == "two"
    # a remembered skin that has gone falls back; a broken file does too
    os.remove(os.path.join(root, "skins", "two", "index.html"))
    assert gui.chosen_skin(root) == "one"
    with open(gui.choice_path(), "w") as f:
        f.write("{not json")
    assert gui.chosen_skin(root) == "one"


def test_the_shipped_skins_include_the_plain_one():
    names = gui.skin_names()
    assert gui.DEFAULT_SKIN in names
    assert gui.chosen_skin() == gui.DEFAULT_SKIN


# ----------------------------------------------------------------- the nonce

def test_a_nonce_works_once():
    entry = gui.Entry()
    nonce = entry.mint()
    assert len(nonce) >= 32
    cookie = entry.redeem(nonce)
    assert cookie and cookie != nonce and entry.knows(cookie)
    assert entry.redeem(nonce) is None
    assert entry.redeem("") is None and entry.redeem(None) is None
    assert entry.redeem("guess") is None
    assert not entry.knows(nonce) and not entry.knows("") and not entry.knows(None)


def test_a_nonce_goes_stale():
    now = [100.0]
    entry = gui.Entry(clock=lambda: now[0])
    nonce = entry.mint()
    now[0] += gui.NONCE_TTL_S + 0.1
    assert entry.redeem(nonce) is None


def test_nonces_and_cookies_are_bounded():
    entry = gui.Entry()
    nonces = [entry.mint() for _ in range(gui.MAX_NONCES + 5)]
    assert len(entry._nonces) == gui.MAX_NONCES
    assert entry.redeem(nonces[0]) is None             # the oldest gave way
    cookies = [entry.redeem(n) for n in nonces[5:]]
    assert all(cookies)
    for _ in range(gui.MAX_COOKIES):
        entry.redeem(entry.mint())
    assert not entry.knows(cookies[0])
    assert len(entry._cookies) == gui.MAX_COOKIES


def test_reading_one_cookie_out_of_a_crowded_header():
    name = gui.cookie_name(5000)
    assert name == "le_gui_5000"
    header = 'other=1; bad cookie; %s=abc-123; x="y;z"; le_gui_5001=no' % name
    assert gui.read_cookie(header, name) == "abc-123"
    assert gui.read_cookie(header, "le_gui_5002") is None
    assert gui.read_cookie(None, name) is None
    assert gui.read_cookie("", name) is None


def test_a_test_run_never_opens_a_browser(monkeypatch):
    import webbrowser
    opened = []
    monkeypatch.setattr(webbrowser, "open",
                        lambda *a, **k: opened.append(a) or True)
    assert gui.open_browser("http://127.0.0.1:1/gui/") is False
    assert gui.open_browser("http://127.0.0.1:1/", environ={
        "LIGHTEATER_OPEN_BROWSER": "0"}) is False
    assert opened == []
    assert gui.open_browser("http://127.0.0.1:1/", environ={}) is True
    assert len(opened) == 1


# --------------------------------------------------------------- what is served

def test_shared_files_are_served_with_their_types_and_a_strict_policy(live):
    cookie = sign_in(live)
    for path, ctype in (
            ("/gui/shared/le.js", "text/javascript"),
            ("/gui/shared/hints.json", "application/json"),
            ("/gui/shared/fonts/fonts.css", "text/css"),
            ("/gui/shared/fonts/dm-mono-latin-400-normal.woff2", "font/woff2"),
            ("/gui/skins/plain/", "text/html"),
            ("/gui/skins/", "text/html")):
        code, headers, raw = ask(live, "GET", path, cookie=cookie)
        assert code == 200, path
        assert headers["Content-Type"].startswith(ctype), path
        assert int(headers["Content-Length"]) == len(raw) > 0
        assert headers["Content-Security-Policy"] == gui.CSP
        assert headers["X-Content-Type-Options"] == "nosniff"
        assert headers["Cross-Origin-Resource-Policy"] == "same-origin"
        assert headers["Referrer-Policy"] == "no-referrer"
        assert headers["Cache-Control"] == "no-store"


def test_the_policy_allows_this_origin_and_nothing_else():
    rules = dict(r.strip().split(" ", 1) for r in gui.CSP.split(";"))
    assert rules["default-src"] == "'none'"
    for name in ("script-src", "style-src", "img-src", "font-src",
                 "connect-src"):
        assert rules[name] == "'self'", name
    assert rules["frame-ancestors"] == "'none'"
    assert rules["base-uri"] == "'none'"
    for word in ("unsafe-inline", "unsafe-eval", "http:", "https:", "data:",
                 "blob:", "*"):
        assert word not in gui.CSP, word


def test_no_shipped_page_has_inline_script_or_a_remote_address():
    """The policy would refuse them in the browser; this fails first, with
    the file's name."""
    import re
    for folder, _, names in os.walk(gui.STATIC_ROOT):
        for name in names:
            if not name.endswith((".html", ".css", ".js")):
                continue
            path = os.path.join(folder, name)
            text = open(path, encoding="utf-8").read()
            if name.endswith(".html"):
                for tag in re.findall(r"<script\b[^>]*>", text):
                    assert "src=" in tag, path
                assert "<style" not in text and " style=" not in text, path
                assert re.search(r"\son[a-z]+\s*=", text) is None, path
            assert re.search(r"""(?:src|href|url\()\s*=?\s*["'(]?\s*(?:https?:)?//""",
                             text) is None, path
            assert "@import" not in text, path


def test_the_page_address_redirects_to_the_chosen_skin(live):
    cookie = sign_in(live)
    code, headers, _ = ask(live, "GET", "/gui", cookie=cookie)
    assert code == 303 and headers["Location"] == "/gui/"
    code, headers, _ = ask(live, "GET", "/gui/", cookie=cookie)
    assert code == 303 and headers["Location"] == "/gui/skins/plain/"
    code, headers, _ = ask(live, "GET", "/gui/skins/plain", cookie=cookie)
    assert code == 303 and headers["Location"] == "/gui/skins/plain/"
    code, _, raw = ask(live, "GET", "/gui/skins.json", cookie=cookie)
    body = json.loads(raw)
    assert body["current"] == "plain"
    assert {"name": "plain", "url": "/gui/skins/plain/"}.items() <= \
        [s for s in body["skins"] if s["name"] == "plain"][0].items()


@pytest.mark.parametrize("path", [
    "/gui/../dtouch/server.py", "/gui/shared/../../server.py",
    "/gui/%2e%2e/server.py", "/gui/shared/%2e%2e/%2e%2e/server.py",
    "/gui/..%2fserver.py", "/gui/shared/", "/gui/shared/thumbs/",
    "/gui/skins/plain/nope.js", "/gui/shared/fonts/LICENSE-dm-mono.md",
    "/gui//etc/passwd", "/gui/.git/config",
])
def test_nothing_else_is_served_and_no_folder_is_listed(live, path):
    cookie = sign_in(live)
    code, headers, raw = ask(live, "GET", path, cookie=cookie)
    assert code == 404
    assert b"server.py" not in raw and b"le.js" not in raw
    assert b"def " not in raw


def test_the_pages_need_a_sign_in_and_say_how_to_get_one(live):
    for path in ("/gui/", "/gui/skins/plain/", "/gui/shared/le.js"):
        code, headers, raw = ask(live, "GET", path)
        assert code == 401, path
        assert headers["Content-Type"].startswith("text/html")
        assert headers["Content-Security-Policy"] == gui.CSP
        assert b"lighteater gui" in raw and b"<script" not in raw
    code, headers, raw = ask(live, "GET", "/gui/skins.json")
    assert code == 401 and json.loads(raw)["error"] == "unauthorized"
    # either bearer token reads the files too (a script, a test)
    assert ask(live, "GET", "/gui/shared/le.js", token="agent")[0] == 200


def test_the_host_check_covers_the_pages_and_the_way_in(live):
    cookie = sign_in(live)
    assert ask(live, "GET", "/gui/skins/plain/", cookie=cookie,
               host="evil.example")[0] == 403
    code, _, raw = ask(live, "POST", "/gui/nonce", {}, token="person")
    path = json.loads(raw)["path"]
    assert ask(live, "GET", path, host="evil.example:80")[0] == 403
    # and the refused try did not use the nonce up
    assert ask(live, "GET", path)[0] == 303


# ------------------------------------------------------------- signing in

def test_the_link_trades_a_nonce_for_a_cookie_once(live):
    code, _, raw = ask(live, "POST", "/gui/nonce", {}, token="person")
    reply = json.loads(raw)
    assert code == 200 and reply["ok"] and reply["skin"] == "plain"
    assert reply["url"] == "http://127.0.0.1:%d%s" % (live.server.port,
                                                      reply["path"])
    assert reply["path"].startswith("/gui/enter?n=")
    code, headers, _ = ask(live, "GET", reply["path"])
    assert code == 303
    # on to an address with no secret in it
    assert headers["Location"] == "/gui/"
    assert headers["Referrer-Policy"] == "no-referrer"
    assert headers["Cache-Control"] == "no-store"
    cookie = headers["Set-Cookie"]
    parts = [p.strip() for p in cookie.split(";")]
    name, _, value = parts[0].partition("=")
    assert name == "le_gui_%d" % live.server.port and len(value) >= 32
    assert "HttpOnly" in parts and "SameSite=Strict" in parts
    assert "Path=/" in parts
    # the cookie is not either token, and the nonce is not the cookie
    assert value not in (live.server.token, live.server.person_token)
    assert value not in reply["path"]
    # the same link again: refused, in a page, with no cookie
    code, headers, raw = ask(live, "GET", reply["path"])
    assert code == 403 and "Set-Cookie" not in headers
    assert headers["Content-Type"].startswith("text/html")
    assert b"used already" in raw


def test_a_made_up_or_missing_nonce_is_refused(live):
    for path in ("/gui/enter", "/gui/enter?n=", "/gui/enter?n=guess",
                 "/gui/enter?n=" + live.server.person_token,
                 "/gui/enter?n=" + live.server.token):
        code, headers, _ = ask(live, "GET", path)
        assert code == 403 and "Set-Cookie" not in headers, path


def test_a_stale_nonce_is_refused(live, monkeypatch):
    code, _, raw = ask(live, "POST", "/gui/nonce", {}, token="person")
    path = json.loads(raw)["path"]
    entry = live.server.entry
    real = entry._clock
    entry._clock = lambda: real() + gui.NONCE_TTL_S + 1
    code, headers, _ = ask(live, "GET", path)
    assert code == 403 and "Set-Cookie" not in headers


def test_only_the_person_gets_a_link(live):
    """The page acts as the person, so the link is the person's to ask for:
    the session token (the agent's) cannot mint its way to it."""
    for kw in (dict(token="agent"), dict()):
        code, _, raw = ask(live, "POST", "/gui/nonce", {}, **kw)
        assert code in (401, 403)
        assert b"/gui/enter" not in raw
    code, _, raw = ask(live, "POST", "/gui/nonce", {}, token="agent")
    assert code == 403 and json.loads(raw)["error"] == "not_a_person"
    code, _, raw = ask(live, "POST", "/gui/nonce", {"actor": "human"},
                       token="agent")
    assert code == 403


def test_the_launch_makes_its_own_link(live):
    url = live.server.gui_url()
    assert url.startswith("http://127.0.0.1:%d/gui/enter?n=" % live.server.port)
    code, headers, _ = ask(live, "GET", url.split(str(live.server.port))[1])
    assert code == 303 and "Set-Cookie" in headers


def test_a_cookie_from_another_run_means_nothing(live, tmp_path, monkeypatch):
    stale = "%s=%s" % (gui.cookie_name(live.server.port), "x" * 43)
    assert ask(live, "GET", "/status", cookie=stale)[0] == 401
    cookie = sign_in(live)
    wrong_name = "le_gui_1=" + cookie.split("=", 1)[1]
    assert ask(live, "GET", "/status", cookie=wrong_name)[0] == 401


# ---------------------------------------------- the cookie is the person's

def test_the_page_acts_as_the_person(live):
    cookie = sign_in(live)
    code, _, raw = ask(live, "GET", "/status", cookie=cookie)
    assert code == 200 and json.loads(raw)["pilot"] == "agent"
    code, _, raw = ask(live, "POST", "/set", {"id": "toy.gain", "value": 2},
                       cookie=cookie, origin="own")
    r = json.loads(raw)
    # at once, with no slew limit: a person's move
    assert code == 200 and r["result"] == "applied"
    assert live.host.ui.toy_gain == 2.0 and live.host.pilot == "human"
    # the agent is paused, and the page can hand back
    code, _, raw = ask(live, "POST", "/set", {"id": "toy.gain", "value": 1},
                       token="agent")
    assert json.loads(raw)["error"] == "paused"
    code, _, raw = ask(live, "POST", "/handback", {}, cookie=cookie,
                       origin="own")
    assert json.loads(raw)["ok"] and live.host.pilot == "agent"


def test_a_post_with_the_cookie_must_say_it_comes_from_this_page(live):
    """A browser sends the cookie on requests the page never made. What a
    hostile page cannot do is make them look like this server's own."""
    cookie = sign_in(live)
    port = live.server.port
    body = {"id": "toy.gain", "value": 2}
    foreign = (
        None,                                     # no Origin at all
        "http://evil.example",
        "https://127.0.0.1:%d" % port,            # another scheme
        "http://127.0.0.1:%d" % (port + 1),       # another local server
        "http://localhost:%d" % (port + 1),
        "http://127.0.0.1",
        "http://127.0.0.1:%d.evil.example" % port,
        "null",
    )
    for origin in foreign:
        for path, b in (("/set", body), ("/do", {"command": "toy.poke"}),
                        ("/mode", {"name": "toy2"}), ("/look", {"name": "hot"}),
                        ("/handback", {}), ("/stop", {}), ("/gui/nonce", {}),
                        ("/gui/skin", {"name": "plain"}),
                        ("/cue", {"action": "stop"})):
            code, _, raw = ask(live, "POST", path, b, cookie=cookie,
                               origin=origin)
            assert code == 403, (origin, path)
            assert json.loads(raw)["error"] == "bad_origin", (origin, path)
    assert live.host.ui.toy_gain == 1.0 and live.host.pilot == "agent"
    assert live.host.mode.id == "toy" and live.host.mode.poked == 0
    assert live.thread.is_alive()
    # localhost is this server too, when the page was opened that way
    code, _, _ = ask(live, "POST", "/set", body, cookie=cookie,
                     origin="http://localhost:%d" % port)
    assert code == 200


def test_every_post_checks_the_origin_whatever_the_credential(live):
    for token in ("agent", "person"):
        code, _, raw = ask(live, "POST", "/set", {"id": "toy.gain", "value": 2},
                           token=token, origin="http://evil.example")
        assert code == 403 and json.loads(raw)["error"] == "bad_origin"
    assert live.host.ui.toy_gain == 1.0
    # a command line sends no Origin, and that is fine with a bearer token
    code, _, raw = ask(live, "POST", "/set", {"id": "toy.gain", "value": 1.01},
                       token="agent")
    assert code == 200 and json.loads(raw)["ok"]
    # a GET that names a foreign origin is refused too
    assert ask(live, "GET", "/status", token="agent",
               origin="http://evil.example")[0] == 403


def test_a_cookie_request_made_by_another_site_is_refused(live):
    """Browsers that say where a request came from (Sec-Fetch-Site) are
    believed: with the cookie it must be the page itself, or the person
    typing the address."""
    cookie = sign_in(live)
    for site in ("cross-site", "same-site"):
        code, _, _ = ask(live, "GET", "/status", cookie=cookie,
                         headers={"Sec-Fetch-Site": site})
        assert code == 403, site
        code, _, _ = ask(live, "GET", "/snapshot.jpg", cookie=cookie,
                         headers={"Sec-Fetch-Site": site})
        assert code == 403, site
        code, _, _ = ask(live, "POST", "/set", {"id": "toy.gain", "value": 2},
                         cookie=cookie, origin="own",
                         headers={"Sec-Fetch-Site": site})
        assert code == 403, site
    for site in ("same-origin", "none"):
        assert ask(live, "GET", "/status", cookie=cookie,
                   headers={"Sec-Fetch-Site": site})[0] == 200
    assert live.host.ui.toy_gain == 1.0


def test_every_reply_refuses_to_be_embedded_by_another_origin(live):
    cookie = sign_in(live)
    for path in ("/status", "/describe", "/snapshot.jpg",
                 "/watch?seconds=0.1&every=0.1", "/gui/shared/le.js"):
        code, headers, _ = ask(live, "GET", path, cookie=cookie)
        assert code == 200, path
        assert headers["Cross-Origin-Resource-Policy"] == "same-origin", path
        assert headers["X-Content-Type-Options"] == "nosniff", path


def test_a_bearer_request_is_still_the_token_it_carries(live):
    """The cookie makes a request the person's only when no token is
    sent: a token that is there is the one that counts."""
    cookie = sign_in(live)
    code, _, raw = ask(live, "POST", "/handback", {}, token="agent",
                       cookie=cookie, origin="own")
    assert json.loads(raw)["error"] == "not_for_agents"
    code, _, _ = ask(live, "GET", "/status", cookie=cookie,
                     headers={"Authorization": "Bearer wrong"})
    assert code == 401


# ------------------------------------------------------- choosing the skin

def test_the_person_chooses_the_skin_and_it_is_remembered(live):
    cookie = sign_in(live)
    code, _, raw = ask(live, "POST", "/gui/skin", {"name": "plain"},
                       cookie=cookie, origin="own")
    r = json.loads(raw)
    assert code == 200 and r["ok"] and r["url"] == "/gui/skins/plain/"
    assert json.load(open(gui.choice_path())) == {"skin": "plain"}
    for name in ("nope", "../plain", None, ["plain"], 7):
        code, _, raw = ask(live, "POST", "/gui/skin", {"name": name},
                           cookie=cookie, origin="own")
        r = json.loads(raw)
        assert code == 200 and r["ok"] is False, name
        assert r["error"] == "unknown_skin" and "plain" in r["skins"]
    code, _, raw = ask(live, "POST", "/gui/skin", {"name": "plain"},
                       token="agent")
    assert code == 403 and json.loads(raw)["error"] == "not_a_person"


def test_the_server_has_no_way_to_serve_another_folder():
    import inspect
    params = inspect.signature(server_mod.ControlServer.__init__).parameters
    assert not any(n in params for n in ("static", "root", "directory"))
