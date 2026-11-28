"""`lighteater gui` and `lighteater run --gui` (dtouch.cli).

The page acts as the person, so opening it follows the rule for every
other act as the person: a terminal, or LIGHTEATER_AS_PERSON=1. No test
opens a real browser: `dtouch.gui.open_browser` is stood in for, and it
refuses under pytest anyway.
"""
import json
import urllib.error
import urllib.request

import pytest

from dtouch import cli, gui

from rig import Live


@pytest.fixture
def live(tmp_path, monkeypatch):
    with Live(tmp_path, monkeypatch) as lv:
        yield lv


@pytest.fixture
def browser(monkeypatch):
    """Stands in for the default browser: keeps every address it is sent
    to."""
    opened = []
    monkeypatch.setattr(gui, "open_browser",
                        lambda url, **k: opened.append(url) or True)
    return opened


def run(capsys, *argv):
    capsys.readouterr()
    code = cli.main(list(argv))
    out = capsys.readouterr()
    return code, out.out, out.err


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *a, **k):
        return None


def follow_once(url):
    """What a browser does with the link, without following the redirect:
    (status, headers)."""
    opener = urllib.request.build_opener(_NoRedirect)
    try:
        with opener.open(url, timeout=10) as r:
            return r.status, r.headers
    except urllib.error.HTTPError as e:
        return e.code, e.headers


# ------------------------------------------------------------------ skins

def test_list_names_the_skins_and_marks_the_chosen_one(capsys):
    code, out, _ = run(capsys, "gui", "--list")
    assert code == 0
    assert any(line.startswith("* stage") for line in out.splitlines())
    code, out, _ = run(capsys, "gui", "--list", "--json")
    body = json.loads(out)
    assert body["current"] == "stage"
    assert "plain" in [s["name"] for s in body["skins"]]


def test_gui_starts_nothing_by_itself(capsys, browser, monkeypatch):
    monkeypatch.setenv("LIGHTEATER_AS_PERSON", "1")
    code, out, err = run(capsys, "gui")
    assert code == 2 and "no instrument is running" in err
    assert browser == []
    from dtouch import session
    assert session.list_sessions() == []


def test_a_skin_that_does_not_exist_is_named_with_the_ones_that_do(capsys,
                                                                    browser):
    code, out, err = run(capsys, "gui", "--skin", "nope")
    assert code == 2 and "no skin 'nope'" in err and "plain" in err
    assert browser == []


def test_the_skin_is_remembered_even_with_nothing_running(capsys, browser):
    code, out, err = run(capsys, "gui", "--skin", "plain")
    assert code == 2
    assert "the plain skin is chosen for next time" in err
    assert json.load(open(gui.choice_path())) == {"skin": "plain"}


# ----------------------------------------------------- opening the page

def test_gui_needs_a_person(live, capsys, browser):
    """From a shell with no terminal the page is not opened: it would act
    as the person, and nobody at a keyboard asked."""
    code, out, err = run(capsys, "gui")
    assert code == 2 and "not asking as the person" in err
    assert browser == []
    code, out, err = run(capsys, "gui", "--print-url")
    assert code == 2 and "/gui/enter" not in out + err


def test_gui_opens_the_browser_at_a_link_that_works_once(live, capsys,
                                                         browser, monkeypatch):
    monkeypatch.setenv("LIGHTEATER_AS_PERSON", "1")
    code, out, err = run(capsys, "gui")
    assert code == 0 and "opened the control page" in out
    assert "skin: stage" in out
    assert len(browser) == 1
    url = browser[0]
    assert url.startswith("http://127.0.0.1:%d/gui/enter?n=" % live.server.port)
    # the link is handed to the browser and never printed
    assert "/gui/enter" not in out + err
    assert live.server.person_token not in url and live.server.token not in url
    status, headers = follow_once(url)
    assert status == 303 and headers["Location"] == "/gui/"
    assert "HttpOnly" in headers["Set-Cookie"]
    assert follow_once(url)[0] == 403                 # once


def test_print_url_prints_the_link_and_opens_nothing(live, capsys, browser,
                                                     monkeypatch):
    monkeypatch.setenv("LIGHTEATER_AS_PERSON", "1")
    code, out, _ = run(capsys, "gui", "--print-url")
    assert code == 0 and browser == []
    url = out.strip()
    assert url.startswith("http://127.0.0.1:%d/gui/enter?n=" % live.server.port)
    assert follow_once(url)[0] == 303
    code, out, _ = run(capsys, "gui", "--print-url", "--json")
    body = json.loads(out)
    assert body["ok"] and body["result"] == "minted" and body["skin"] == "stage"
    assert body["expires_in_s"] == gui.NONCE_TTL_S


def test_when_no_browser_opens_the_link_is_given_to_the_person(
        live, capsys, monkeypatch):
    monkeypatch.setenv("LIGHTEATER_AS_PERSON", "1")
    # the real opener: it refuses under pytest
    code, out, _ = run(capsys, "gui")
    assert code == 1 and "no browser was opened here" in out
    url = out.strip().split()[-1]
    assert follow_once(url)[0] == 303


def test_gui_with_a_skin_opens_that_skin(live, capsys, browser, monkeypatch):
    monkeypatch.setenv("LIGHTEATER_AS_PERSON", "1")
    code, out, _ = run(capsys, "gui", "--skin", "plain", "--json")
    body = json.loads(out)
    assert code == 0 and body["skin"] == "plain" and body["result"] == "opened"
    assert "url" not in body
    assert json.load(open(gui.choice_path())) == {"skin": "plain"}


# ------------------------------------------------------------- run --gui

RUN = ("run", "--headless", "--source", "synthetic", "--mode", "dithergirl",
       "--res", "320x180")


def test_run_gui_opens_the_page_once_the_instrument_answers(
        capsys, monkeypatch):
    monkeypatch.setenv("LIGHTEATER_AS_PERSON", "1")
    seen = []

    def browser(url, **k):
        # the browser's first requests, made while the instrument runs
        status, headers = follow_once(url)
        cookie = headers["Set-Cookie"].split(";")[0]
        req = urllib.request.Request(url.split("/gui/")[0] + "/status",
                                     headers={"Cookie": cookie})
        with urllib.request.urlopen(req, timeout=10) as r:
            seen.append((status, json.loads(r.read())))
        return True

    monkeypatch.setattr(gui, "open_browser", browser)
    code, out, err = run(capsys, *RUN, "--frames", "120", "--gui",
                         "--skin", "plain")
    assert code == 0, err
    assert len(seen) == 1
    status, st = seen[0]
    assert status == 303 and st["mode"] == "dithergirl"
    assert "/gui/enter" not in out + err              # never printed
    assert json.load(open(gui.choice_path())) == {"skin": "plain"}


def test_run_gui_without_a_person_runs_and_opens_nothing(capsys, browser):
    code, out, err = run(capsys, *RUN, "--frames", "4", "--gui")
    assert code == 0
    assert "--gui ignored" in out and "acts as the person" in out
    assert browser == []


def test_the_double_clicked_app_opens_the_page_with_no_terminal(
        capsys, browser):
    """The installed app's double click is the person's own launch."""
    capsys.readouterr()
    code = cli.run_instrument(list(RUN[1:]) + ["--frames", "120", "--gui"],
                              desktop=True)
    out = capsys.readouterr()
    assert code == 0, out.err
    assert len(browser) == 1 and "/gui/enter?n=" in browser[0]
    assert "--gui ignored" not in out.out
    assert "/gui/enter" not in out.out + out.err      # never printed


def test_as_person_zero_keeps_the_app_from_opening_the_page(
        capsys, browser, monkeypatch):
    monkeypatch.setenv("LIGHTEATER_AS_PERSON", "0")
    capsys.readouterr()
    code = cli.run_instrument(list(RUN[1:]) + ["--frames", "4", "--gui"],
                              desktop=True)
    assert code == 0
    assert "--gui ignored" in capsys.readouterr().out
    assert browser == []


def test_run_gui_needs_the_control_server(capsys, browser, monkeypatch):
    monkeypatch.setenv("LIGHTEATER_AS_PERSON", "1")
    code, out, err = run(capsys, *RUN, "--frames", "4", "--gui",
                         "--no-control")
    assert code == 0 and "--gui ignored" in out and "--no-control" in out
    assert browser == []


def test_run_without_gui_opens_nothing(capsys, browser, monkeypatch):
    monkeypatch.setenv("LIGHTEATER_AS_PERSON", "1")
    code, out, err = run(capsys, *RUN, "--frames", "4")
    assert code == 0 and browser == []
