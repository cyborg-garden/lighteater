"""Per-user folders (dtouch.paths): where looks, state and takes live."""
import json
import os

import pytest

from dtouch import paths


# A folder for another platform is still joined with this computer's
# separator (a backslash on Windows); on a slash computer the text is exact.

def _posix(path, *parts):
    want = os.path.join(path, *parts)
    if os.sep == "/":
        assert want == "/".join((path,) + parts)
    return want


def test_macos_data_folder():
    d = paths.data_dir(environ={}, platform="darwin", home="/Users/x")
    assert d == _posix("/Users/x", "Library", "Application Support", "LightEater")


def test_windows_data_folder_uses_appdata():
    d = paths.data_dir(environ={"APPDATA": "C:\\Users\\x\\AppData\\Roaming"},
                       platform="win32", home="C:\\Users\\x")
    assert d == os.path.join("C:\\Users\\x\\AppData\\Roaming", "LightEater")


def test_linux_data_folder_follows_xdg():
    assert paths.data_dir(environ={"XDG_DATA_HOME": "/x/data"},
                          platform="linux", home="/home/x") == \
        _posix("/x/data", "lighteater")
    assert paths.data_dir(environ={}, platform="linux", home="/home/x") == \
        _posix("/home/x", ".local", "share", "lighteater")


def test_the_env_override_wins_on_every_platform(tmp_path):
    for plat in ("darwin", "win32", "linux"):
        assert paths.data_dir(environ={"LIGHTEATER_HOME": str(tmp_path)},
                              platform=plat) == str(tmp_path)
    env = {"LIGHTEATER_HOME": str(tmp_path)}
    assert paths.presets_file(env) == str(tmp_path / "presets.json")
    assert paths.state_file(env) == str(tmp_path / "state.json")
    assert paths.recordings_dir(env) == str(tmp_path / "recordings")


def test_recordings_can_move_on_their_own(tmp_path):
    env = {"LIGHTEATER_HOME": str(tmp_path / "a"),
           "LIGHTEATER_RECORDINGS": str(tmp_path / "takes")}
    assert paths.recordings_dir(env) == str(tmp_path / "takes")
    assert paths.presets_file(env) == str(tmp_path / "a" / "presets.json")


def test_tests_run_inside_a_temporary_home():
    """The autouse fixture: nothing here can resolve to the real folder."""
    real = os.path.expanduser("~")
    d = paths.data_dir()
    assert os.environ["LIGHTEATER_HOME"] == d
    assert "Application Support" not in d and ".local/share" not in d
    assert not d.startswith(os.path.join(real, "Library"))


def test_the_real_folders_are_refused_under_pytest():
    env = {"PYTEST_CURRENT_TEST": "x"}
    with pytest.raises(RuntimeError):
        paths.data_dir(environ=env)
    with pytest.raises(RuntimeError):
        paths.runtime_dir(environ=env)


def test_runtime_dir_is_per_user(tmp_path):
    assert paths.runtime_dir({"LIGHTEATER_RUNTIME": str(tmp_path)}) == str(tmp_path)
    linux = paths.runtime_dir({"XDG_RUNTIME_DIR": "/run/user/501"}, "linux")
    assert linux == _posix("/run/user/501", "lighteater")
    fallback = paths.runtime_dir({}, "darwin")
    assert os.path.basename(fallback).startswith("lighteater")


def test_launch_folder_files_are_copied_in_once(tmp_path):
    launch, dest = tmp_path / "launch", tmp_path / "data"
    launch.mkdir()
    (launch / "presets.json").write_text(json.dumps({"version": 2}))
    (launch / "state.json").write_text(json.dumps({"mode": "physarum"}))
    assert paths.adopt_launch_dir_files(str(dest), str(launch)) == [
        "presets.json", "state.json"]
    assert json.loads((dest / "state.json").read_text()) == {"mode": "physarum"}
    assert (launch / "presets.json").exists()            # a copy, not a move
    # the data folder's copy is the one in use from here on
    (dest / "state.json").write_text(json.dumps({"mode": "bender"}))
    assert paths.adopt_launch_dir_files(str(dest), str(launch)) == []
    assert json.loads((dest / "state.json").read_text()) == {"mode": "bender"}


def test_nothing_is_copied_when_launched_from_the_data_folder(tmp_path):
    (tmp_path / "presets.json").write_text("{}")
    assert paths.adopt_launch_dir_files(str(tmp_path), str(tmp_path)) == []


def test_explicit_paths_win_and_touch_nothing(tmp_path):
    got = paths.user_files(presets=str(tmp_path / "p.json"),
                           state=str(tmp_path / "s.json"),
                           rec_dir=str(tmp_path / "rec"))
    assert got == {"presets_path": str(tmp_path / "p.json"),
                   "state_path": str(tmp_path / "s.json"),
                   "rec_dir": str(tmp_path / "rec")}
    assert not os.path.exists(os.environ["LIGHTEATER_HOME"])


def test_default_paths_land_in_the_data_folder_and_adopt(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "presets.json").write_text("{}")
    got = paths.user_files()
    home = os.environ["LIGHTEATER_HOME"]
    assert got["presets_path"] == os.path.join(home, "presets.json")
    assert got["state_path"] == os.path.join(home, "state.json")
    assert got["rec_dir"] == os.path.join(home, "recordings")
    assert os.path.isfile(got["presets_path"])           # adopted


def test_the_host_writes_takes_where_it_is_told(tmp_path, monkeypatch):
    """`rec_dir` is the launcher's hook: recordings go to the per-user
    folder instead of `out/` beside the launch dir."""
    import numpy as np
    from dtouch import shell as shell_mod
    from dtouch.modes.dithergirl import DitherGirlMode
    from dtouch.shell import Host

    class Src:
        name = "synthetic"

        def read(self):
            return True, np.zeros((108, 192, 3), np.uint8)

    class Writer:
        def append_data(self, f):
            pass

        def close(self):
            pass

    monkeypatch.chdir(tmp_path)
    made = []
    monkeypatch.setattr(shell_mod.imageio, "get_writer",
                        lambda p, **kw: made.append(p) or Writer())
    rec = tmp_path / "takes"
    host = Host(DitherGirlMode(), source=Src(), res=(192, 108), show=False,
                preset=None, max_frames=2, rec_dir=str(rec),
                presets_path=str(tmp_path / "p.json"),
                state_path=str(tmp_path / "s.json"))
    host.run()
    host.ui.record = True
    host._sync_host_state()
    assert rec.is_dir() and not (tmp_path / "out").exists()
    assert made and os.path.dirname(made[0]) == str(rec)
    host.ui.record = False
    host._sync_host_state()


# ---------- when the data folder cannot be made ----------

def test_a_checkout_falls_back_to_the_launch_folder(tmp_path):
    assert paths.fallback_dir(str(tmp_path), frozen=False) == str(tmp_path)


def test_the_installed_app_never_falls_back_to_its_launch_folder(tmp_path):
    """The Finder starts an app in `/`; an AppImage sits in a read-only
    image. Neither is a place to save looks."""
    import tempfile
    got = paths.fallback_dir(str(tmp_path), frozen=True)
    assert got != str(tmp_path)
    assert got.startswith(tempfile.gettempdir())
    assert "lighteater-data" in os.path.basename(got)


def test_a_launch_folder_that_cannot_be_written_is_not_used(tmp_path):
    import tempfile
    got = paths.fallback_dir(str(tmp_path / "absent"), frozen=False)
    assert got.startswith(tempfile.gettempdir())


def test_models_live_in_the_user_data_folder():
    assert paths.models_dir() == os.path.join(paths.data_dir(), "models")
