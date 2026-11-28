"""The packaging recipe: what the installed app is built from.

The build itself (PyInstaller, the dmg, the installer, the AppImage) runs in
CI and by hand (docs/RELEASING.md); these check the parts that can go wrong
quietly: the version, the icon, the macOS wording and permissions, the
Linux launcher, and that the lock pins what the project asks for.
"""
import importlib.util
import os
import plistlib
import re
import subprocess
import sys

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PKG = os.path.join(ROOT, "packaging")


def _load(name):
    spec = importlib.util.spec_from_file_location(
        "packaging_" + name, os.path.join(PKG, name + ".py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _text(*parts):
    with open(os.path.join(ROOT, *parts), encoding="utf-8") as f:
        return f.read()


# ----- the version -----

def test_version_is_the_one_in_pyproject():
    version = _load("version")
    m = re.search(r'(?m)^version\s*=\s*"([^"]+)"', _text("pyproject.toml"))
    assert version.read(ROOT) == m.group(1)


def test_version_as_four_numbers_for_windows():
    version = _load("version")
    assert version.as_four("0.1.0") == (0, 1, 0, 0)
    assert version.as_four("1.2.3.4") == (1, 2, 3, 4)
    assert version.as_four("2.0.0+local") == (2, 0, 0, 0)
    assert version.as_four("3.1rc2") == (3, 1, 2, 0)


def test_version_ignores_a_version_outside_project(tmp_path):
    version = _load("version")
    (tmp_path / "pyproject.toml").write_text(
        '[tool.other]\nversion = "9.9.9"\n\n[project]\nname = "x"\n'
        'version = "1.2.3"\n')
    assert version.read(str(tmp_path)) == "1.2.3"


# ----- the icon -----

def test_icon_is_drawn_in_the_panel_colours():
    make_icon = _load("make_icon")
    from dtouch import hud
    # hud colours are BGR, the icon's are RGB
    assert make_icon.INK == tuple(reversed(hud.INK))
    assert make_icon.GROUND == tuple(reversed(hud.PLATE))


@pytest.mark.parametrize("size", [16, 64, 256])
def test_icon_is_ink_on_dark_inside_a_clear_margin(size):
    make_icon = _load("make_icon")
    img = make_icon.draw(size)
    assert img.shape == (size, size, 4) and img.dtype == np.uint8
    assert img[0, 0, 3] == 0                      # the corner is clear
    inside = img[..., 3] == 255
    lum = img[..., :3].astype(float).mean(axis=2)[inside]
    dark = (lum < 60).mean()
    ink = (lum > 180).mean()
    assert dark > 0.4, "the ground is mostly dark"
    assert 0.08 < ink < 0.5, "there is ink, and it does not fill the tile"


def test_icon_is_the_same_every_time():
    make_icon = _load("make_icon")
    assert np.array_equal(make_icon.draw(128), make_icon.draw(128))


def test_icon_writes_every_file_a_build_needs(tmp_path):
    make_icon = _load("make_icon")
    paths = make_icon.write_all(str(tmp_path))
    names = sorted(os.path.basename(p) for p in paths)
    assert "icon.icns" in names and "icon.ico" in names
    for s in make_icon.SIZES:
        assert "icon-%d.png" % s in names
    from PIL import Image
    with Image.open(str(tmp_path / "icon.ico")) as ico:
        assert (256, 256) in ico.info["sizes"]
        assert (16, 16) in ico.info["sizes"]
    with open(str(tmp_path / "icon.icns"), "rb") as f:
        assert f.read(4) == b"icns"


# ----- macOS: wording and permissions -----

def test_entitlements_allow_camera_and_microphone_only_as_needed():
    with open(os.path.join(PKG, "entitlements.plist"), "rb") as f:
        ent = plistlib.load(f)
    assert ent == {
        "com.apple.security.device.camera": True,
        "com.apple.security.device.audio-input": True,
        "com.apple.security.cs.allow-unsigned-executable-memory": True,
    }


def test_spec_asks_for_camera_and_microphone_in_plain_words():
    spec = _text("packaging", "LightEater.spec")
    for key in ("NSCameraUsageDescription", "NSMicrophoneUsageDescription"):
        m = re.search(r'"%s":\s*((?:\s*"[^"]*")+)' % key, spec)
        assert m, key
        words = "".join(re.findall(r'"([^"]*)"', m.group(1)))
        assert words.startswith("LightEater ")
        assert words.endswith(".") and "!" not in words
        assert len(words) < 160


def test_spec_builds_the_app_and_the_command():
    spec = _text("packaging", "LightEater.spec")
    assert 'name="LightEater"' in spec and "console=False" in spec
    assert 'name="lighteater-cli"' in spec and "console=True" in spec
    assert "_version.read(ROOT)" in spec


def test_both_entry_scripts_call_freeze_support_first():
    # Circuit Bender's worker is the frozen program started again
    app = _text("packaging", "lighteater_app.py")
    assert app.index("freeze_support()") < app.index("from dtouch.app")
    from dtouch import cli
    import inspect
    src = inspect.getsource(cli.entry)
    assert "freeze_support()" in src


# ----- Linux: the AppImage launcher -----

@pytest.mark.skipif(sys.platform == "win32", reason="a POSIX shell script")
@pytest.mark.parametrize("argv0,expect", [
    ("LightEater-0.1.0-linux-x86_64.AppImage", "LightEater"),
    ("lighteater", "lighteater-cli"),
    ("lighteater-cli", "lighteater-cli"),
])
def test_apprun_opens_the_app_or_the_command(tmp_path, argv0, expect):
    app = tmp_path / "usr" / "lib" / "lighteater"
    app.mkdir(parents=True)
    for name in ("LightEater", "lighteater-cli"):
        p = app / name
        p.write_text("#!/bin/sh\necho %s \"$@\"\n" % name)
        p.chmod(0o755)
    run = tmp_path / "AppRun"
    run.write_text(_text("packaging", "linux", "AppRun"))
    run.chmod(0o755)
    env = dict(os.environ, ARGV0=argv0)
    out = subprocess.run([str(run), "status", "--json"], env=env,
                         capture_output=True, text=True, check=True).stdout
    assert out.strip() == expect + " status --json"


def test_desktop_entry_names_the_app_and_its_icon():
    entry = dict(line.split("=", 1) for line in
                 _text("packaging", "linux", "lighteater.desktop").splitlines()
                 if "=" in line)
    assert entry["Exec"] == "LightEater"
    assert entry["Icon"] == "lighteater"
    assert entry["Terminal"] == "false"


# ----- the lock -----

def _pins():
    pins = {}
    for line in _text("packaging", "requirements-lock.txt").splitlines():
        m = re.match(r"([A-Za-z0-9_.-]+)==([^ ;\\]+)", line)
        if m:
            pins[m.group(1).lower().replace("_", "-")] = m.group(2)
    return pins


def test_lock_pins_every_dependency_with_checksums():
    pins = _pins()
    for name in ("numpy", "opencv-python", "opencv-contrib-python",
                 "moderngl", "pillow", "imageio", "imageio-ffmpeg",
                 "sounddevice", "mediapipe", "pyinstaller", "pytest",
                 "pyobjc-framework-avfoundation"):
        assert name in pins, name
    # every pinned package is followed by at least one checksum
    lock = _text("packaging", "requirements-lock.txt")
    blocks = re.split(r"(?m)^(?=[A-Za-z0-9_.-]+==)", lock)[1:]
    assert len(blocks) == len(pins)
    for block in blocks:
        assert "--hash=sha256:" in block, block.splitlines()[0]


def test_lock_keeps_opencv_below_5_for_the_panel_text():
    pins = _pins()
    for name in ("opencv-python", "opencv-contrib-python"):
        assert int(pins[name].split(".")[0]) < 5, name
    # the two ship the same cv2 module: they must be the same build
    assert pins["opencv-python"] == pins["opencv-contrib-python"]


def test_lock_is_for_python_3_12():
    assert "--python-version 3.12" in _text("packaging", "lock.sh")


# ----- Windows: the `lighteater` command on the PATH -----

def _windows_path_folder():
    """The folder under {app} the installer puts on the PATH."""
    iss = _text("packaging", "LightEater.iss")
    m = re.search(r'ValueData: "\{olddata\};\{app\}([^"]*)"', iss)
    assert m, "the installer adds no folder to the PATH"
    return m.group(1).strip("\\")


def test_windows_path_folder_holds_the_shim_and_not_the_app():
    """Windows ignores case and tries .EXE before .CMD, so a PATH folder
    holding LightEater.exe answers `lighteater` with the windowed app,
    which prints nothing in the terminal."""
    sub = _windows_path_folder()
    assert sub, "the app folder itself (it holds LightEater.exe) is on the PATH"
    iss = _text("packaging", "LightEater.iss")
    # added, checked and taken off again at the same place
    assert iss.count("ExpandConstant('{app}\\%s')" % sub) == 2, sub
    ps1 = _text("packaging", "build_windows.ps1")
    m = re.search(r'Join-Path \$Folder "([^"]*lighteater\.cmd)"', ps1)
    assert m, "build_windows.ps1 writes no lighteater.cmd"
    assert os.path.dirname(m.group(1).replace("\\", "/")) == sub
    assert "%~dp0..\\lighteater-cli.exe" in ps1


def test_windows_command_lookup_finds_the_console_program(tmp_path):
    check_app = _load("check_app")
    sub = _windows_path_folder()
    # what PyInstaller and build_windows.ps1 put in the folder
    (tmp_path / "LightEater.exe").write_bytes(b"MZ")
    (tmp_path / "lighteater-cli.exe").write_bytes(b"MZ")
    (tmp_path / sub).mkdir()
    (tmp_path / sub / "lighteater.cmd").write_text("@echo off\r\n")
    assert check_app.windows_command(str(tmp_path / sub)) == "lighteater.cmd"
    # the folder with the exes in it: the windowed app wins
    assert check_app.windows_command(str(tmp_path)) == "LightEater.exe"
