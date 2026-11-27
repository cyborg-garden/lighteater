"""The cue format and its scheduler (dtouch.cue): shape only, no host."""
import pytest

from dtouch.cue import Cue, CueError, Scheduler, parse_cues


def test_a_cue_list_parses_sorted_by_time():
    cues = parse_cues([
        {"at": 4, "do": "physarum.burst"},
        {"at": 0, "mode": "physarum"},
        {"at": 2, "ramp": {"physarum.exposure": 4.0}, "over": 6},
        {"at": 1, "set": {"physarum.gain": 1.8}, "glide": 2, "note": "slow"},
        {"at": 1, "look": " veinwork "},
    ])
    assert [c.kind for c in cues] == ["mode", "set", "look", "ramp", "do"]
    assert cues[1].seconds == 2 and cues[3].seconds == 6
    assert cues[2].value == "veinwork"
    assert cues[0].describe() == {"index": 1, "at": 0.0, "mode": "physarum"}


def test_an_object_with_a_cues_list_is_accepted():
    cues = parse_cues({"title": "set one", "cues": [{"at": 0, "look": "x"}]})
    assert len(cues) == 1


@pytest.mark.parametrize("bad", [
    "nope", [1], [{"at": "soon", "look": "x"}], [{"at": True, "look": "x"}],
    [{"at": 0, "look": ""}], [{"at": 0, "look": 3}],
    [{"at": 0, "set": {"a": 1}, "over": 2}],
    [{"at": 0, "look": "x", "glide": 2}],
    [{"at": 0, "ramp": {"a": 1}, "over": -1}],
    [{"at": 0, "set": {3: 1}}],
])
def test_bad_shapes_raise_with_the_cue_named(bad):
    with pytest.raises(CueError):
        parse_cues(bad)


def test_the_scheduler_returns_what_is_due_and_stops_at_the_end():
    s = Scheduler()
    s.load(parse_cues([{"at": 0, "look": "a"}, {"at": 0.5, "look": "b"},
                       {"at": 0.5, "look": "c"},
                       {"at": 1.0, "ramp": {"p": 1}, "over": 1.0}]))
    assert s.playing and s.duration == 2.0
    assert [c.value for c in s.tick(0.0)] == ["a"]
    assert s.tick(0.25) == []
    assert [c.value for c in s.tick(0.25)] == ["b", "c"]
    assert s.info()["fired"] == 3 and s.info()["next_at"] == 1.0
    assert [c.kind for c in s.tick(0.6)] == ["ramp"]
    assert s.playing                       # the ramp is still running
    s.tick(1.0)
    assert not s.playing
    assert s.tick(1.0) == []


def test_loading_replaces_and_stop_stops():
    s = Scheduler()
    s.load([Cue(0, 5.0, "look", "a")])
    s.tick(1.0)
    s.load([Cue(0, 0.0, "look", "b")], title="two")
    assert s.t == 0.0 and s.info()["title"] == "two"
    assert s.stop() is True and s.stop() is False
    assert s.tick(1.0) == []


def test_an_empty_list_does_not_play():
    s = Scheduler()
    s.load([])
    assert not s.playing
