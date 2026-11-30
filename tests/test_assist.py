"""dtouch.assist: near-miss names and values, advice, and the picture-change
measure in words. Pure functions and a fake instrument; no sockets."""
import pytest

from dtouch import assist


DESCRIBE = {
    "ok": True,
    "running": True,
    "active": {"mode": "physarum", "look": "veinwork"},
    "modes": {
        "physarum": {
            "title": "Physarum",
            "shared_params": ["signal.glitch", "global.blackout"],
            "params": {
                "physarum.gain": {"type": "slider", "label": "Gain",
                                  "min": 0.4, "max": 2.5, "default": 1.0},
                "physarum.exposure": {"type": "slider", "label": "Exposure",
                                      "min": 0.5, "max": 8.0,
                                      "default": 3.5},
                "physarum.palette": {"type": "cycle", "label": "Palette",
                                     "options": ["arctic", "fire", "mono"]},
                "physarum.ink_paper": {"type": "toggle", "label": "Paper"},
            },
            "looks": [{"name": "veinwork"}, {"name": "inkblot"}],
            "commands": {"physarum.burst": {"help": "Burst"},
                         "physarum.wave": {"help": "Wave"}},
        },
        "dithergirl": {
            "title": "Dither",
            "shared_params": ["signal.glitch"],
            "params": {
                "dithergirl.algorithm": {
                    "type": "cycle", "label": "Algorithm",
                    "options": ["Bayer", "Blue noise", "Floyd-Steinberg"]},
                "dithergirl.gain": {"type": "slider", "label": "Gain",
                                    "min": 0.0, "max": 1.0, "default": 0.5},
            },
            "looks": [{"name": "newsprint"}, {"name": "phosphor"}],
            "commands": {},
        },
    },
    "shared": {
        "params": {"signal.glitch": {"type": "toggle", "label": "Glitch"},
                   "global.blackout": {"type": "toggle",
                                       "label": "Blackout"}},
        "commands": {"app.quit": {"help": "Quit", "agent": False,
                                  "why": "a person quits"},
                     "output.blackout": {"help": "Blackout"}},
    },
}


# ------------------------------------------------------------------ names

def test_norm_ignores_case_and_punctuation():
    assert assist.norm("Floyd-Steinberg") == assist.norm("floyd steinberg")


@pytest.mark.parametrize("asked, real", [
    ("physarum.gain", "physarum.gain"),         # exact
    ("Physarum.Gain", "physarum.gain"),         # case
    ("exposure", "physarum.exposure"),          # its last part
    ("expo", "physarum.exposure"),              # an opening
    ("physarum.exposre", "physarum.exposure"),  # a typo
    ("gain", "physarum.gain"),                  # the active mode wins a tie
])
def test_resolve_id_finds_the_one_it_can_mean(asked, real):
    assert assist.resolve_id(asked, DESCRIBE) == (real, None)


def test_an_id_that_means_nothing_gets_the_three_nearest():
    real, near = assist.resolve_id("brightness", DESCRIBE)
    assert real is None and len(near) == 3


def test_an_id_of_another_mode_is_not_matched_but_is_named():
    real, near = assist.resolve_id("algorithm", DESCRIBE)
    assert real is None and "dithergirl.algorithm" in near


@pytest.mark.parametrize("param, asked, value", [
    ("physarum.palette", "FIRE", "fire"),
    ("physarum.palette", "fier", "fire"),
    ("physarum.ink_paper", "enable", True),
    ("physarum.ink_paper", "disabled", False),
    ("physarum.gain", "max", 2.5),
    ("physarum.gain", "min", 0.4),
    ("physarum.gain", "default", 1.0),
    ("physarum.gain", "50%", 1.45),
])
def test_resolve_value(param, asked, value):
    row = assist.params_of(DESCRIBE)[param]
    got, near = assist.resolve_value(row, asked)
    assert near is None and got == pytest.approx(value)


def test_resolve_value_on_a_cycle_names_the_options():
    row = assist.params_of(DESCRIBE)["physarum.palette"]
    assert assist.resolve_value(row, "purple") == (
        None, ["arctic", "fire", "mono"])


def test_takes_mirrors_the_instrument():
    rows = assist.params_of(DESCRIBE)
    assert assist.takes(rows["physarum.ink_paper"], "on")
    assert assist.takes(rows["physarum.ink_paper"], True)
    assert not assist.takes(rows["physarum.ink_paper"], "enable")
    assert assist.takes(rows["physarum.palette"], "Fire")
    assert not assist.takes(rows["physarum.palette"], "fier")
    assert assist.takes(rows["physarum.gain"], "1.5")
    assert not assist.takes(rows["physarum.gain"], "max")
    assert not assist.takes(rows["physarum.gain"], True)


# ------------------------------------------------------- one request out

class FakeInstrument:
    """Answers describe from DESCRIBE and records every write."""

    def __init__(self):
        self.posts = []

    def __call__(self, method, path, body):
        if method == "GET":
            return DESCRIBE
        self.posts.append((path, body))
        return {"ok": True, "result": "applied", "message": "applied: ok",
                "id": body.get("id")}


def test_a_near_miss_is_matched_before_anything_is_sent():
    inst = FakeInstrument()
    reply, notes = assist.set_with_help(inst, "exposre", "max", 3.0)
    assert inst.posts == [("/set", {"id": "physarum.exposure", "value": 8.0,
                                    "glide": 3.0})]
    assert notes == ["matched exposre to physarum.exposure",
                     "matched max to 8"]
    assert reply["notes"] == notes


def test_an_exact_request_goes_out_as_it_is():
    inst = FakeInstrument()
    reply, notes = assist.set_with_help(inst, "physarum.gain", 1.2)
    assert inst.posts == [("/set", {"id": "physarum.gain", "value": 1.2,
                                    "glide": 0.0})]
    assert notes == [] and "notes" not in reply


def test_what_cannot_be_matched_is_sent_as_asked_with_the_nearest():
    inst = FakeInstrument()
    _, notes = assist.set_with_help(inst, "algorithm", "Bayer")
    assert inst.posts[0][1]["id"] == "algorithm"
    assert notes[0].startswith("nearest ids: ")
    assert "dithergirl.algorithm (in dithergirl; the active mode is " \
           "physarum)" in notes[0]


def test_a_look_of_another_mode_still_matches():
    inst = FakeInstrument()
    _, notes = assist.named_with_help(inst, "look", "/look", "name",
                                      "newsprnt")
    assert inst.posts == [("/look", {"name": "newsprint"})]
    assert notes == ["matched newsprnt to newsprint"]


def test_a_mode_matches_by_title():
    inst = FakeInstrument()
    assist.named_with_help(inst, "mode", "/mode", "name", "dither")
    assert inst.posts == [("/mode", {"name": "dithergirl"})]


def test_a_persons_command_is_never_matched_and_is_marked():
    inst = FakeInstrument()
    _, notes = assist.named_with_help(inst, "command", "/do", "command",
                                      "quit")
    assert inst.posts == [("/do", {"command": "quit"})]
    assert "app.quit (a person's)" in notes[0]


def test_with_no_description_the_request_goes_out_as_asked():
    posts = []

    def call(method, path, body):
        if method == "GET":
            return {"ok": False, "error": "timeout"}
        posts.append(body)
        return {"ok": False, "error": "unknown_id", "message": "refused"}
    reply, notes = assist.set_with_help(call, "gain", 1)
    assert posts == [{"id": "gain", "value": 1, "glide": 0.0}]
    assert notes == [] and reply["ok"] is False


# ------------------------------------------------------------------ words

def test_advice_prefers_the_instruments_hint_and_never_hands_back():
    said = assist.advice({"ok": False, "error": "paused",
                          "hint": "the person hands back with T"})
    assert said.startswith("The person hands back with T.")
    assert "Do not hand back for them." in said
    assert assist.advice({"ok": True}) == ""
    assert "Leave it" in assist.advice({"ok": False, "error": "locked"})


@pytest.mark.parametrize("change, baseline, word", [
    (0.001, None, "did not change"),
    (0.010, None, "barely changed"),
    (0.030, None, "changed a little"),
    (0.080, None, "clearly changed"),
    (0.300, None, "changed a lot"),
    (0.080, 0.070, "barely changed"),     # no more than it moves by itself
    (0.200, 0.050, "changed a lot"),
])
def test_change_word(change, baseline, word):
    assert assist.change_word(change, baseline) == word


def test_change_words_says_blackout_and_brightness():
    base = {"ok": True, "change": 0.2, "baseline": 0.01, "over_s": 2.0,
            "brightness": 0.5, "brightness_before": 0.2, "blackout": False}
    text = assist.change_words(base)
    assert text.startswith("Picture: changed a lot")
    assert "brighter (0.20 to 0.50)" in text
    assert "blacked out" in assist.change_words(dict(base, blackout=True))
    assert assist.change_words({"ok": False}) == ""


# ----------------------------------------------- the command, end to end

@pytest.fixture
def live(tmp_path, monkeypatch):
    from rig import Live
    with Live(tmp_path, monkeypatch) as lv:
        yield lv


def _cli(capsys, *argv):
    from dtouch import cli
    capsys.readouterr()
    code = cli.main(list(argv))
    return code, capsys.readouterr().out


def test_the_command_matches_a_near_miss_and_says_so(live, capsys):
    code, out = _cli(capsys, "set", "gain", "max")
    assert code == 0
    assert "toy.gain" in out and "matched gain to toy.gain" in out
    assert "matched max to 2" in out
    code, out = _cli(capsys, "look", "hott")
    assert code == 0 and "matched hott to hot" in out


def test_the_command_names_the_nearest_when_it_cannot_match(live, capsys):
    code, out = _cli(capsys, "set", "toy.colour", "1")
    assert code == 1
    assert "refused" in out and "nearest ids:" in out
    assert len(out.strip().splitlines()) == 2


def test_the_stronger_measure_names_the_change():
    # a palette change: colours move a lot, layout no more than usual
    ch = {"change": 0.13, "baseline": 0.15, "look_change": 0.5,
          "look_baseline": 0.003}
    assert assist.picture_word(ch) == "changed a lot"
    # a busy picture that only moved by itself
    ch = {"change": 0.17, "baseline": 0.13, "look_change": 0.09,
          "look_baseline": 0.08}
    assert assist.picture_word(ch) == "barely changed"


def test_a_busy_picture_needs_a_bigger_change_for_each_word():
    assert assist.change_word(0.06, 0.0) == "clearly changed"
    assert assist.change_word(0.30, 0.2) == "barely changed"
    assert assist.change_word(0.35, 0.2) == "changed a little"
    assert assist.change_word(0.50, 0.2) == "clearly changed"
    assert assist.change_word(0.70, 0.2) == "changed a lot"
