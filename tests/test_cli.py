"""The `lighteater` command (dtouch.cli): the verbs, their replies and exit
statuses, and the headless and smoke launches.

Client verbs run in-process against a toy instrument on its own thread
(tests/rig.py `Live`); the launches use the real modes with a synthetic
source, no window and no camera.
"""
import io
import json
import os
import subprocess
import sys
import time

import pytest

from dtouch import cli

from rig import Live

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


@pytest.fixture
def live(tmp_path, monkeypatch):
    with Live(tmp_path, monkeypatch) as lv:
        yield lv


def run(capsys, *argv):
    capsys.readouterr()
    code = cli.main(list(argv))
    out = capsys.readouterr()
    return code, out.out, out.err


def run_json(capsys, *argv):
    code, out, _ = run(capsys, *argv, "--json")
    return code, json.loads(out)


# --------------------------------------------------------------- no session

def test_a_verb_with_nothing_running_says_how_to_start_one(capsys):
    code, out, err = run(capsys, "status")
    assert code == 2
    assert "no instrument is running" in err and "lighteater run" in err
    code, body = run_json(capsys, "set", "toy.gain", "1")
    assert code == 2 and body["ok"] is False and body["error"] == "no_session"


def test_sessions_with_nothing_running(capsys):
    code, out, _ = run(capsys, "sessions")
    assert code == 0 and "no instrument is running" in out
    code, body = run_json(capsys, "sessions")
    assert body == {"ok": True, "sessions": []}


def test_describe_with_nothing_running_is_the_static_description(capsys):
    code, body = run_json(capsys, "describe")
    assert code == 0 and body["running"] is False
    assert "physarum.gain" in body["modes"]["physarum"]["params"]
    code, out, _ = run(capsys, "describe", "--mode", "physarum")
    assert "physarum.gain" in out and "not running" in out
    assert "particles.fade" not in out


# -------------------------------------------------------------------- verbs

def test_sessions_lists_the_running_instrument(live, capsys):
    code, out, _ = run(capsys, "sessions")
    assert code == 0 and "toy / plain" in out and "agent flying" in out
    assert "port %d" % live.server.port in out
    code, body = run_json(capsys, "sessions")
    s = body["sessions"][0]
    assert s["pid"] == os.getpid() and s["mode"] == "toy"
    assert s["stop"] == "lighteater stop --session %d" % os.getpid()
    assert "token" not in json.dumps(body)           # never printed


def test_describe_is_readable_and_also_json(live, capsys):
    code, out, _ = run(capsys, "describe")
    assert code == 0
    assert "toy.gain" in out and "How bright the picture is." in out
    assert "bars|dots|noise" in out and "ACTIVE" in out
    assert "do toy.poke" in out and "[not for agents]" in out
    assert "at most 3 flashes a second" in out
    code, body = run_json(capsys, "describe", "--mode", "toy")
    assert list(body["modes"]) == ["toy"]


def test_status_get_set(live, capsys):
    code, out, _ = run(capsys, "status")
    assert code == 0 and "Toy / plain, agent flying" in out
    assert "brightness" in out and "motion" in out
    code, out, _ = run(capsys, "get", "toy.gain")
    assert code == 0 and out.strip() == "toy.gain = 1"
    code, out, _ = run(capsys, "get")
    assert "toy.shape" in out and "global.overlay" in out
    code, out, _ = run(capsys, "set", "toy.gain", "1.02")
    assert code == 0 and out.strip() == "applied: toy.gain = 1.02"
    code, body = run_json(capsys, "set", "toy.gain", "1.8", "--glide", "1.5")
    assert code == 0 and body["result"] == "gliding"
    assert body["lands_in_s"] == pytest.approx(1.5, abs=0.05)
    code, out, _ = run(capsys, "set", "toy.shape", "dots")
    assert code == 0 and out.startswith(("applied:", "deferred:"))
    code, out, _ = run(capsys, "set", "toy.invert", "on")
    assert code == 0


def test_a_refusal_is_exit_status_one_and_says_why(live, capsys):
    code, out, _ = run(capsys, "set", "toy.gain", "loud")
    assert code == 1 and out.startswith("refused:") and "number" in out
    code, out, _ = run(capsys, "set", "toy.nope", "1")
    assert code == 1 and "no parameter toy.nope" in out
    code, out, _ = run(capsys, "do", "app.quit")
    assert code == 1 and "refused:" in out
    code, out, _ = run(capsys, "look", "nope")
    assert code == 1
    code, out, _ = run(capsys, "mode", "nope")
    assert code == 1 and "toy, toy2" in out


def test_do_mode_look(live, capsys):
    code, out, _ = run(capsys, "do", "toy.poke")
    assert code == 0 and "toy.poke" in out
    code, out, _ = run(capsys, "look", "hot")
    assert code == 0 and "look hot" in out
    code, out, _ = run(capsys, "mode", "toy2")
    assert code == 0
    # each of those takes the flash budget in turn: half a second apart
    deadline = time.time() + 5
    while time.time() < deadline:
        code, body = run_json(capsys, "status")
        if body["mode"] == "toy2":
            break
        time.sleep(0.1)
    assert body["mode"] == "toy2"


def test_snap_writes_the_picture_and_prints_its_path(live, capsys, tmp_path):
    target = str(tmp_path / "frame.png")
    code, out, _ = run(capsys, "snap", target)
    assert code == 0 and out.strip() == target
    assert open(target, "rb").read(4) == b"\x89PNG"
    code, body = run_json(capsys, "snap", str(tmp_path / "f.jpg"),
                          "--width", "96")
    assert body["ok"] and body["mode"] == "toy" and body["look"] == "plain"
    assert open(body["path"], "rb").read(2) == b"\xff\xd8"
    # with no path it lands in the runtime folder, never the working dir
    code, out, _ = run(capsys, "snap")
    path = out.strip()
    assert path.startswith(os.environ["LIGHTEATER_RUNTIME"])
    assert os.path.isfile(path) and path.endswith(".png")


def test_watch_prints_ndjson(live, capsys):
    code, out, _ = run(capsys, "watch", "--every", "0.2", "--seconds", "0.5")
    assert code == 0
    lines = [json.loads(l) for l in out.splitlines()]
    assert lines[0]["type"] == "status" and lines[-1]["type"] == "end"


def test_cue_from_a_file_from_stdin_and_checked(live, capsys, tmp_path,
                                               monkeypatch):
    good = tmp_path / "set.json"
    good.write_text(json.dumps([{"at": 0, "set": {"toy.shape": "noise"}},
                                {"at": 0.2, "ramp": {"toy.gain": 1.3},
                                 "over": 0.3}]))
    code, out, _ = run(capsys, "cue", str(good), "--check")
    assert code == 0 and "no problems" in out
    code, out, _ = run(capsys, "cue", str(good))
    assert code == 0 and out.startswith("playing: 2 cues")
    code, out, _ = run(capsys, "cue", "--stop")
    assert code == 0
    monkeypatch.setattr(sys, "stdin", io.StringIO(json.dumps(
        [{"at": 0, "look": "nope"}, {"at": 1, "set": {"toy.gain": "x"}}])))
    code, out, _ = run(capsys, "cue", "-")
    assert code == 1
    assert "no look nope" in out and "toy.gain takes a number" in out
    bad = tmp_path / "bad.json"
    bad.write_text("{nope")
    code, out, err = run(capsys, "cue", str(bad))
    assert code == 2 and "not JSON" in err
    code, out, err = run(capsys, "cue", str(tmp_path / "missing.json"))
    assert code == 2


def test_handback_is_the_persons_verb(live, capsys, monkeypatch):
    run(capsys, "set", "toy.gain", "1.01")
    live.host.human_touched("key")
    code, out, _ = run(capsys, "set", "toy.gain", "1.5")
    assert code == 1 and "a person is flying" in out
    code, body = run_json(capsys, "status")
    assert body["pilot"] == "human"
    monkeypatch.setenv("LIGHTEATER_AS_PERSON", "1")     # a person, on purpose
    code, out, _ = run(capsys, "handback")
    assert code == 0 and "agent has the controls" in out
    monkeypatch.delenv("LIGHTEATER_AS_PERSON")
    code, out, _ = run(capsys, "set", "toy.gain", "1.02")
    assert code == 0


def test_a_person_at_the_terminal_can_say_so(live, capsys, monkeypatch):
    live.host.human_touched("key")
    monkeypatch.setenv("LIGHTEATER_AS_PERSON", "1")
    code, out, _ = run(capsys, "set", "toy.gain", "2", "--as", "human")
    assert code == 0 and out.strip() == "applied: toy.gain = 2"


@pytest.mark.parametrize("flag", [None, "0"])
def test_a_shell_with_no_terminal_cannot_ask_as_the_person(live, capsys,
                                                            monkeypatch, flag):
    """An agent's shell has no terminal. `handback` and `--as human` use the
    person's credential, so from there they are not sent at all: the agent
    never takes the controls itself."""
    if flag is not None:
        monkeypatch.setenv("LIGHTEATER_AS_PERSON", flag)
    run(capsys, "set", "toy.gain", "1.01")
    live.host.human_touched("key")
    for argv in (("handback",),
                 ("set", "toy.gain", "0.4", "--as", "human"),
                 ("do", "toy.poke", "--as", "human"),
                 ("mode", "toy2", "--as", "human"),
                 ("look", "hot", "--as", "human")):
        code, out, err = run(capsys, *argv)
        assert code == 2, argv
        assert "not asking as the person" in err, argv
        assert "LIGHTEATER_AS_PERSON" in err, argv
    code, body = run_json(capsys, "handback")
    assert code == 2 and body["ok"] is False
    assert live.host.pilot == "human"
    assert live.host.ui.toy_gain == pytest.approx(1.01)
    assert live.host.mode.poked == 0 and live.host.mode.id == "toy"


def test_saying_human_does_not_get_the_microphone_from_the_command(
        live, capsys, monkeypatch):
    monkeypatch.setenv("LIGHTEATER_AS_PERSON", "1")
    code, out, _ = run(capsys, "set", "global.audio", "on", "--as", "human")
    assert code == 1 and out.startswith("refused:") and "microphone" in out
    assert live.host.ui.audio is False and live.host.mic is None


def test_a_plain_refusal_says_what_to_do_about_it(live, capsys):
    """The what-to-do used to be in --json only."""
    run(capsys, "set", "toy.gain", "1.01")
    live.host.human_touched("key")
    code, out, _ = run(capsys, "set", "toy.gain", "1.5")
    assert code == 1 and out.startswith("refused: a person is flying")
    assert "T key" in out and "lighteater handback" in out
    assert "wait for status to say pilot agent" in out
    assert len(out.strip().splitlines()) == 1


def test_two_snaps_in_the_same_second_are_two_files(live, capsys):
    """Look, change, look: the second snap must not replace the first."""
    paths = [run(capsys, "snap")[1].strip() for _ in range(4)]
    assert len(set(paths)) == 4
    assert all(os.path.isfile(p) for p in paths)
    # and at the very same instant the name still is not reused
    folder = os.path.dirname(paths[0])
    a = cli._snap_path(folder, "png", now=1795750000.25)
    open(a, "wb").close()
    b = cli._snap_path(folder, "png", now=1795750000.25)
    assert a != b and not os.path.exists(b)


def test_describe_explains_its_tags_and_gives_every_number_a_range(capsys):
    code, out, _ = run(capsys, "describe")
    assert code == 0
    assert "tags: [agent-only]" in out and "[idle now]" in out
    row = next(l for l in out.splitlines() if "particles.attract_speed" in l)
    assert "0..12" in row and "number  number" not in row


def test_session_can_be_named(live, capsys, monkeypatch):
    code, body = run_json(capsys, "status", "--session", str(os.getpid()))
    assert code == 0 and body["mode"] == "toy"
    code, out, err = run(capsys, "status", "--session", "999999999")
    assert code == 2 and "999999999" in err
    monkeypatch.setenv("LIGHTEATER_SESSION", str(os.getpid()))
    assert run(capsys, "status")[0] == 0


def test_stop_ends_the_instrument(live, capsys):
    code, out, _ = run(capsys, "stop")
    assert code == 0 and "stopping" in out
    live.thread.join(10)
    assert not live.thread.is_alive()


# ------------------------------------------------------------------- doctor

def test_doctor_reports_without_opening_anything(capsys):
    code, body = run_json(capsys, "doctor")
    names = {c["check"]: c for c in body["checks"]}
    assert code == 0 and body["ok"] is True
    assert names["opencv"]["ok"] and names["numpy"]["ok"]
    assert names["data folder"]["detail"] == os.environ["LIGHTEATER_HOME"]
    assert "not from here" in names["camera consent"]["detail"]
    code, out, _ = run(capsys, "doctor")
    assert "doctor: ready" in out


# ----------------------------------------------------------------- launches

def test_help_says_the_control_server_is_on_by_default(capsys):
    with pytest.raises(SystemExit):
        cli.main(["run", "--help"])
    text = capsys.readouterr().out
    assert "control server is ON by default" in text
    assert "127.0.0.1" in text and "--no-control" in text
    assert "--headless" in text and "--smoke" in text and "--source" in text
    with pytest.raises(SystemExit):
        cli.main(["--help"])
    top = capsys.readouterr().out
    for verb in cli.VERBS:
        assert verb in top
    assert "control server by default" in top


def test_the_legacy_launcher_keeps_control_off_by_default(capsys):
    ap = cli.build_run_parser("run.py", control_default=False)
    assert ap.parse_args([]).control is False
    assert ap.parse_args(["--control"]).control is True
    assert "OFF by default" in ap.format_help()
    assert cli.build_run_parser().parse_args([]).control is True
    assert cli.build_run_parser().parse_args(["--no-control"]).control is False


def test_no_verb_and_bare_flags_start_the_instrument(monkeypatch):
    seen = []
    monkeypatch.setattr(cli, "run_instrument",
                        lambda argv, **kw: seen.append(list(argv)) or 0)
    assert cli.main([]) == 0
    assert cli.main(["--mode", "physarum"]) == 0
    assert cli.main(["run", "--headless", "--source", "synthetic"]) == 0
    assert seen == [[], ["--mode", "physarum"],
                    ["--headless", "--source", "synthetic"]]


def test_headless_needs_a_source_that_is_not_the_camera(capsys):
    code, out, err = run(capsys, "run", "--headless", "--mode", "dithergirl")
    assert code == 2
    assert "--source FILE or --source synthetic" in err
    assert "never opens the camera" in err


def test_a_missing_source_file_is_a_plain_message(capsys, tmp_path):
    code, out, err = run(capsys, "run", "--headless", "--source",
                         str(tmp_path / "nope.mp4"))
    assert code == 2 and "no such file" in err


def _no_devices(monkeypatch):
    """Stand-ins for every cv2 call that could open a camera or a window,
    recording what was asked for. The launch tests below expect an empty
    record; with these in place a regression fails the test instead of
    opening a real device on the machine running it."""
    import cv2
    opened = []
    monkeypatch.setattr(cv2, "VideoCapture", lambda *a, **k: opened.append("cam"))
    for name in ("namedWindow", "imshow", "setMouseCallback",
                 "destroyAllWindows"):
        monkeypatch.setattr(cv2, name,
                            lambda *a, _n=name, **k: opened.append(_n))
    monkeypatch.setattr(cv2, "waitKey", lambda *a, **k: 255)
    monkeypatch.setattr(cv2, "getWindowProperty", lambda *a, **k: 1.0)
    return opened


def test_a_launch_that_wants_the_camera_is_refused_without_a_person(
        capsys, monkeypatch):
    """No terminal, no consent flag: the camera is not opened, no window
    appears, and the message says what to do instead."""
    opened = _no_devices(monkeypatch)
    code, out, err = run(capsys, "run", "--mode", "dithergirl", "--no-control",
                         "--frames", "1")
    assert code == 2 and opened == []
    assert "will not open the camera unasked" in err
    assert "--source FILE or --source synthetic" in err


def test_camera_consent_zero_is_a_hard_no(capsys, monkeypatch):
    opened = _no_devices(monkeypatch)
    monkeypatch.setenv("LIGHTEATER_ALLOW_CAMERA", "0")
    code, out, err = run(capsys, "run", "--mode", "dithergirl", "--no-control",
                         "--frames", "1")
    assert code == 2 and opened == [] and "=0" in err


def test_audio_flag_is_dropped_without_mic_consent(capsys):
    code, out, err = run(capsys, "run", "--headless", "--source", "synthetic",
                         "--mode", "dithergirl", "--no-control", "--frames",
                         "2", "--audio", "--res", "320x180")
    assert code == 0 and "--audio ignored" in out


def test_a_headless_run_with_no_camera_and_no_window(capsys, monkeypatch):
    import cv2
    opened = []
    monkeypatch.setattr(cv2, "namedWindow", lambda *a, **k: opened.append("win"))
    monkeypatch.setattr(cv2, "imshow", lambda *a, **k: opened.append("show"))
    code, out, err = run(capsys, "run", "--headless", "--source", "synthetic",
                         "--mode", "dithergirl", "--frames", "4", "--json",
                         "--res", "320x180")
    assert code == 0 and opened == []
    line = json.loads(out.strip().splitlines()[0])
    assert line["pid"] == os.getpid() and line["address"] == "127.0.0.1"
    assert not os.path.exists(line["session_file"])     # removed on exit
    # looks and state went to the (temporary) user folder, not the cwd
    assert os.path.isfile(os.path.join(os.environ["LIGHTEATER_HOME"],
                                       "state.json"))


def test_explicit_file_flags_still_win(capsys, tmp_path):
    p, s = tmp_path / "p.json", tmp_path / "s.json"
    code, out, err = run(capsys, "run", "--headless", "--source", "synthetic",
                         "--mode", "dithergirl", "--frames", "2",
                         "--no-control", "--res", "320x180",
                         "--presets", str(p), "--state", str(s))
    assert code == 0 and s.is_file()
    assert not os.path.exists(os.path.join(os.environ["LIGHTEATER_HOME"],
                                           "state.json"))


def test_smoke_runs_every_mode_headless_and_exits_zero(capsys):
    from conftest import gl_here
    if not gl_here():
        # particles and chrome draw only with GL, so the smoke rightly fails
        pytest.skip("no GL context available (CI): particles cannot draw")
    code, out, _ = run(capsys, "run", "--smoke")
    assert code == 0, out
    for mode in ("particles", "dithergirl", "physarum", "bender"):
        assert "ok    %s" % mode in out
    assert "smoke: all modes drew" in out
    # and nothing of the user's was touched
    assert not os.path.exists(os.path.join(os.environ["LIGHTEATER_HOME"],
                                           "presets.json"))


def test_smoke_fails_loudly_when_a_mode_cannot_draw(capsys, monkeypatch):
    from dtouch.modes.dithergirl import DitherGirlMode

    def boom(self, *a, **k):
        raise RuntimeError("no picture")
    monkeypatch.setattr(DitherGirlMode, "start", boom)
    code, body = run_json(capsys, "run", "--smoke")
    assert code == 1 and body["ok"] is False
    row = next(r for r in body["modes"] if r["mode"] == "dithergirl")
    assert row["ok"] is False


# ----------------------------------------------------------- the entry point

def test_the_console_script_is_registered():
    text = open(os.path.join(ROOT, "pyproject.toml")).read()
    assert "[project.scripts]" in text
    assert 'lighteater = "dtouch.cli:entry"' in text


def test_python_dash_m_is_the_same_command():
    env = dict(os.environ)
    env.pop("PYTEST_CURRENT_TEST", None)
    r = subprocess.run([sys.executable, "-m", "dtouch", "doctor", "--json"],
                       cwd=ROOT, env=env, capture_output=True, text=True,
                       timeout=120)
    assert r.returncode == 0, r.stderr
    assert json.loads(r.stdout)["ok"] is True


def test_the_sixty_second_loop_against_a_real_headless_instrument(capsys,
                                                                  tmp_path):
    """sessions, describe, snap, set with a glide, snap again, stop: the
    loop docs/AGENT.md teaches, against a real mode in its own process with
    no window and no camera."""
    env = dict(os.environ)
    env.pop("PYTEST_CURRENT_TEST", None)
    proc = subprocess.Popen(
        [sys.executable, "-m", "dtouch", "run", "--headless", "--source",
         "synthetic", "--mode", "dithergirl", "--res", "320x180", "--json"],
        cwd=ROOT, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        text=True)
    try:
        line = json.loads(proc.stdout.readline())
        pid = str(line["pid"])
        deadline = time.time() + 60
        while time.time() < deadline:
            code, body = run_json(capsys, "status", "--session", pid)
            if code == 0 and body.get("frame", 0) > 2:
                break
            time.sleep(0.2)
        code, body = run_json(capsys, "sessions")
        assert [s["pid"] for s in body["sessions"]] == [int(pid)]
        assert body["sessions"][0]["window"] is False
        code, d = run_json(capsys, "describe")
        assert d["active"]["mode"] == "dithergirl"
        contrast = d["modes"]["dithergirl"]["params"]["dithergirl.contrast"]
        code, out, _ = run(capsys, "snap", str(tmp_path / "before.png"))
        assert code == 0
        code, r = run_json(capsys, "set", "dithergirl.contrast",
                           str(contrast["max"]), "--glide", "0.5")
        assert code == 0 and r["result"] == "gliding"
        time.sleep(r["lands_in_s"] + 0.5)
        code, g = run_json(capsys, "get", "dithergirl.contrast")
        assert g["value"] == contrast["max"]
        code, out, _ = run(capsys, "snap", str(tmp_path / "after.png"))
        assert code == 0
        a = open(tmp_path / "before.png", "rb").read()
        b = open(tmp_path / "after.png", "rb").read()
        assert a[:4] == b"\x89PNG" and b[:4] == b"\x89PNG" and a != b
        code, out, _ = run(capsys, "stop")
        assert code == 0
        assert proc.wait(30) == 0
        assert run_json(capsys, "sessions")[1]["sessions"] == []
    finally:
        if proc.poll() is None:
            proc.terminate()
            proc.wait(10)


def test_snap_never_saves_a_refusal_as_a_picture(live, capsys, tmp_path,
                                                 monkeypatch):
    monkeypatch.setattr(live.core, "_op_snapshot", lambda: {
        "ok": False, "result": "refused", "error": "no_frame",
        "reason": "no frame has been drawn yet",
        "message": "refused: no frame has been drawn yet"})
    target = tmp_path / "x.png"
    code, out, _ = run(capsys, "snap", str(target))
    assert code == 1 and "no frame has been drawn yet" in out
    assert not target.exists()


def test_describe_with_nothing_running_reads_looks_from_the_user_folder(
        capsys, tmp_path, monkeypatch):
    from dtouch import paths, presets
    os.makedirs(paths.data_dir(), exist_ok=True)
    presets.save("mine", {"fade": 0.9}, path=paths.presets_file(),
                 mode="particles")
    monkeypatch.chdir(tmp_path)                       # not the launch folder's
    code, body = run_json(capsys, "describe")
    names = [l["name"] for l in body["modes"]["particles"]["looks"]]
    assert "mine" in names and "abstract" in names
    assert not (tmp_path / "presets.json").exists()


def test_a_data_folder_that_cannot_be_made_does_not_stop_the_launch(
        capsys, tmp_path, monkeypatch):
    from dtouch import paths

    def fail(*a, **k):
        raise OSError("read-only file system")
    monkeypatch.setattr(paths, "user_files", fail)
    monkeypatch.chdir(tmp_path)
    code, out, err = run(capsys, "run", "--headless", "--source", "synthetic",
                         "--mode", "dithergirl", "--frames", "2",
                         "--no-control", "--res", "320x180")
    assert code == 0 and "user data folder unavailable" in out
    assert (tmp_path / "state.json").is_file()        # beside the launch folder
