"""ControlCore.change: how far the picture moved over a span, set against
how far it moved by itself over the span before. What `set`, `look` and
`mode` in the MCP server turn into words."""
import pytest

from dtouch import assist
from dtouch.control import HISTORY_EVERY_S

from rig import FPS, Rig


@pytest.fixture
def rig(tmp_path, monkeypatch):
    return Rig(tmp_path, monkeypatch, frames=100)


def test_a_real_change_stands_out_from_the_pictures_own_motion(rig):
    rig.at(45, lambda: rig.core.change(over=0.5), "before")
    rig.at(60, lambda: setattr(rig.host.ui, "toy_invert", True))
    rig.at(75, lambda: rig.core.change(over=0.5), "after")
    rig.run()
    before, after = rig.out["before"], rig.out["after"]
    assert before["ok"] and after["ok"]
    # the moving bar alone: some change, and about what the span before had
    assert before["change"] > assist.CHANGE_NOTHING
    assert before["baseline"] is not None
    assert before["change"] < assist.OWN_MOTION_MARGIN * before["baseline"]
    # inverting the picture is far beyond that
    assert after["change"] > 0.3
    assert after["change"] > 5 * after["baseline"]
    assert after["brightness"] > after["brightness_before"]
    # what the picture is made of holds still while the bar moves, and
    # moves when the picture is inverted
    assert before["look_change"] < 0.01
    assert after["look_change"] > 0.5
    assert assist.picture_word(after) == "changed a lot"
    assert assist.change_word(after["change"], after["baseline"]) \
        == "changed a lot"
    assert assist.change_word(before["change"], before["baseline"]) in (
        "did not change", "barely changed")
    assert after["over_s"] == pytest.approx(0.5, abs=HISTORY_EVERY_S)


def test_a_still_picture_did_not_change(tmp_path, monkeypatch):
    rig = Rig(tmp_path, monkeypatch, frames=60, moving=False)
    rig.at(50, lambda: rig.core.change(over=1.0), "ch")
    rig.run()
    ch = rig.out["ch"]
    assert ch["change"] < assist.CHANGE_NOTHING
    assert assist.change_word(ch["change"], ch["baseline"]) == \
        "did not change"


def test_a_span_longer_than_the_history_compares_with_the_oldest(rig):
    rig.at(20, lambda: rig.core.change(over=25), "ch")
    rig.run()
    ch = rig.out["ch"]
    assert ch["ok"] and ch["asked_s"] == 25
    assert ch["over_s"] < 1.0                       # only that much is kept
    assert ch["baseline"] is None                   # nothing before it


@pytest.mark.parametrize("over", [0, -1, "x", float("nan"), 31])
def test_a_bad_span_is_refused(rig, over):
    rig.at(20, lambda: rig.core.change(over=over), "ch")
    rig.run()
    assert rig.out["ch"]["ok"] is False
    assert rig.out["ch"]["error"] == "bad_value"


def test_before_the_first_frame_there_is_nothing_to_compare(rig):
    rig.at(0, lambda: rig.core.change(over=1), "ch")
    rig.run()
    assert rig.out["ch"]["error"] == "no_frame"


def test_the_history_is_bounded(rig):
    rig.run()
    hist = rig.core._history
    assert len(hist) <= int(100 / FPS / HISTORY_EVERY_S) + 2
    times = [t for t, _ in hist]
    assert times == sorted(times)


def test_the_server_answers_change_with_the_agents_token(tmp_path,
                                                        monkeypatch):
    import json
    import time
    import urllib.request
    from rig import Live
    with Live(tmp_path, monkeypatch) as live:
        s = live.session
        deadline = time.time() + 20
        while True:
            req = urllib.request.Request(
                "http://127.0.0.1:%d/change?over=0.5" % s["port"],
                headers={"Authorization": "Bearer %s" % s["token"]})
            try:
                with urllib.request.urlopen(req, timeout=5) as r:
                    body = json.loads(r.read())
            except urllib.error.HTTPError as e:
                body = json.loads(e.read())
            if body.get("ok") or time.time() > deadline:
                break
            time.sleep(0.1)
        assert body["ok"] and 0.0 <= body["change"] <= 1.0
