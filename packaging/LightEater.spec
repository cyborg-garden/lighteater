# -*- mode: python ; coding: utf-8 -*-
"""PyInstaller spec for LightEater on macOS, Windows and Linux.

One folder, two programs in it:

    LightEater        the app: windowed, opened with a double click
    lighteater-cli    the `lighteater` command, with a console

Build it through the script for the OS (packaging/build_macos.sh,
build_windows.ps1, build_linux.sh): they draw the icon and fetch the
person-matte model first, which this file expects to find under the build
folder. Run by hand:

    python -m PyInstaller --noconfirm packaging/LightEater.spec

Read from the environment:

    LIGHTEATER_BUILD_DIR          where icon/ and models/ are (default build/)
    LIGHTEATER_CODESIGN_IDENTITY  macOS: a "Developer ID Application: ..."
                                  name. Unset, the app gets an ad-hoc
                                  signature, which runs on the machine that
                                  built it and is blocked once downloaded.
    LIGHTEATER_WITH_PERSON        0 leaves the person matte (mediapipe) out,
                                  and Hands with it; on macOS that is about
                                  110 MB smaller
"""
import os
import sys

from PyInstaller.utils.hooks import collect_all

ROOT = os.path.abspath(os.path.join(SPECPATH, ".."))
sys.path.insert(0, os.path.join(ROOT, "packaging"))
import version as _version                                    # noqa: E402

VERSION = _version.read(ROOT)
BUILD = os.path.abspath(os.environ.get("LIGHTEATER_BUILD_DIR",
                                       os.path.join(ROOT, "build")))
IDENTITY = os.environ.get("LIGHTEATER_CODESIGN_IDENTITY") or None
WITH_PERSON = os.environ.get("LIGHTEATER_WITH_PERSON", "1") != "0"
BUNDLE_ID = "garden.cyborg.lighteater"
MODEL = "selfie_segmenter.tflite"
HAND_MODEL = "hand_landmarker.task"

# ----- the package's own read-only files: shaders, assets, the control
# page, and the docs the commands read (the recipes and the agent guide,
# found beside the package: dtouch.recipes.shipped_dir, cli.guide_path) -----
datas = []
for sub in (os.path.join("dtouch", "assets"), os.path.join("dtouch", "shaders"),
            os.path.join("dtouch", "gui_static"),
            os.path.join("docs", "recipes")):
    for dirpath, _dirs, files in os.walk(os.path.join(ROOT, sub)):
        for name in files:
            if (name.endswith((".pyc", ".tflite", ".task"))
                    or name == ".DS_Store"):
                continue
            datas.append((os.path.join(dirpath, name),
                          os.path.relpath(dirpath, ROOT)))
datas.append((os.path.join(ROOT, "docs", "AGENT.md"), "docs"))

# the version, where dtouch.app.version() reads it
os.makedirs(BUILD, exist_ok=True)
with open(os.path.join(BUILD, "VERSION"), "w", encoding="utf-8") as f:
    f.write(VERSION + "\n")
datas.append((os.path.join(BUILD, "VERSION"), "dtouch"))

# every module of the package, so nothing imported by name at run time is
# missed
hiddenimports = []
for dirpath, _dirs, files in os.walk(os.path.join(ROOT, "dtouch")):
    for name in files:
        if name.endswith(".py"):
            mod = os.path.relpath(os.path.join(dirpath, name), ROOT)[:-3]
            mod = mod.replace(os.sep, ".")
            hiddenimports.append(mod[:-9] if mod.endswith(".__init__") else mod)

# glcontext picks its backend by name at run time
hiddenimports += ["glcontext", "sounddevice"]
if sys.platform == "darwin":
    hiddenimports += ["glcontext.darwin", "AVFoundation", "AppKit"]
elif sys.platform == "win32":
    hiddenimports += ["glcontext.wgl"]
else:
    hiddenimports += ["glcontext.x11", "glcontext.egl"]

binaries = []
excludes = ["tkinter", "pytest", "_pytest", "IPython", "setuptools",
            "pip", "PyInstaller"]

# ----- the person matte: mediapipe and its model -----
if WITH_PERSON:
    try:
        import mediapipe                                       # noqa: F401
    except ImportError:
        WITH_PERSON = False
        print("LightEater.spec: mediapipe is not installed; building "
              "without the person matte")
if WITH_PERSON:
    # mediapipe has no PyInstaller hook and loads its native library by
    # path, so the whole package is collected
    mp_datas, mp_binaries, mp_hidden = collect_all("mediapipe")
    datas += mp_datas
    binaries += mp_binaries
    hiddenimports += [m for m in mp_hidden if not m.startswith("matplotlib")]
    # matplotlib is only for mediapipe's plotting helpers, which LightEater
    # never calls; dtouch.mp_import imports mediapipe without it, and
    # leaving it out skips its font scan on every launch
    excludes += ["matplotlib"]
    for candidate in (os.path.join(BUILD, "models", MODEL),
                      os.path.join(ROOT, "dtouch", "assets", MODEL)):
        if os.path.isfile(candidate):
            datas.append((candidate, os.path.join("dtouch", "assets")))
            break
    else:
        print("LightEater.spec: no person-matte model found (run "
              "packaging/fetch_model.py); the app fetches it on first use")
    # the hand model: Hands never downloads it at run time, so an app built
    # without it shows how to fetch it (lighteater hands-model)
    for candidate in (os.path.join(BUILD, "models", HAND_MODEL),
                      os.path.join(ROOT, "dtouch", "assets", HAND_MODEL)):
        if os.path.isfile(candidate):
            datas.append((candidate, os.path.join("dtouch", "assets")))
            break
    else:
        print("LightEater.spec: no hand model found (run "
              "packaging/fetch_model.py); Hands in the app says how to "
              "fetch it")
else:
    excludes += ["mediapipe", "matplotlib"]

if sys.platform == "darwin":
    ICON = os.path.join(BUILD, "icon", "icon.icns")
elif sys.platform == "win32":
    ICON = os.path.join(BUILD, "icon", "icon.ico")
else:
    ICON = None
if ICON is not None and not os.path.isfile(ICON):
    raise SystemExit("no icon at %s: run packaging/make_icon.py %s first"
                     % (ICON, os.path.join(BUILD, "icon")))
ENTITLEMENTS = (os.path.join(ROOT, "packaging", "entitlements.plist")
                if sys.platform == "darwin" else None)

a = Analysis(
    [os.path.join(ROOT, "packaging", "lighteater_app.py"),
     os.path.join(ROOT, "packaging", "lighteater_cli.py")],
    pathex=[ROOT],
    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports,
    excludes=excludes,
    noarchive=False,
)
pyz = PYZ(a.pure)

# Linux: the C++ runtime stays the host's. glcontext loads the host's
# libGL or libEGL, and Mesa's drivers behind them are built with the
# host's compiler; a copy from the older build machine, loaded first,
# makes them fail with "GLIBCXX_3.4.3x not found". The wheels that need
# it link the system copy, and every glibc 2.35 desktop has one at least
# that new.
HOST_LIBS = ("libstdc++.so", "libgcc_s.so")
if sys.platform.startswith("linux"):
    a.binaries = [b for b in a.binaries
                  if not os.path.basename(b[0]).startswith(HOST_LIBS)]


def scripts_without(name):
    """The run-time hooks and one of the two entry scripts: a program runs
    every script it is given, in order."""
    return [s for s in a.scripts if s[0] != name]


version_info = None
if sys.platform == "win32":
    from PyInstaller.utils.win32.versioninfo import (
        FixedFileInfo, StringFileInfo, StringStruct, StringTable, VarFileInfo,
        VarStruct, VSVersionInfo)
    four = _version.as_four(VERSION)
    version_info = VSVersionInfo(
        ffi=FixedFileInfo(filevers=four, prodvers=four),
        kids=[
            StringFileInfo([StringTable("040904B0", [
                StringStruct("CompanyName", "Cyborg Garden"),
                StringStruct("FileDescription", "LightEater"),
                StringStruct("FileVersion", VERSION),
                StringStruct("InternalName", "LightEater"),
                StringStruct("LegalCopyright", "AGPL-3.0-or-later"),
                StringStruct("OriginalFilename", "LightEater.exe"),
                StringStruct("ProductName", "LightEater"),
                StringStruct("ProductVersion", VERSION)])]),
            VarFileInfo([VarStruct("Translation", [0x0409, 1200])]),
        ])

common = dict(
    exclude_binaries=True,
    icon=ICON,
    version=version_info,
    target_arch=None,              # the build machine's own; no universal2
    codesign_identity=IDENTITY,
    entitlements_file=ENTITLEMENTS,
    upx=False,
)
app_exe = EXE(pyz, scripts_without("lighteater_cli"), [], name="LightEater",
              console=False, **common)
cli_exe = EXE(pyz, scripts_without("lighteater_app"), [], name="lighteater-cli",
              console=True, **common)
coll = COLLECT(app_exe, cli_exe, a.binaries, a.datas, name="LightEater",
               upx=False)

if sys.platform == "darwin":
    app = BUNDLE(
        coll,
        name="LightEater.app",
        icon=ICON,
        bundle_identifier=BUNDLE_ID,
        version=VERSION,
        info_plist={
            "CFBundleName": "LightEater",
            "CFBundleDisplayName": "LightEater",
            "CFBundleExecutable": "LightEater",
            "CFBundleShortVersionString": VERSION,
            "CFBundleVersion": VERSION,
            # what macOS shows a person the first time each is asked for
            "NSCameraUsageDescription":
                "LightEater turns what your camera sees into live visuals. "
                "The picture stays on this computer.",
            "NSMicrophoneUsageDescription":
                "LightEater listens to the room so the visuals can move "
                "with the sound. The sound is not recorded.",
            "NSHighResolutionCapable": True,
            "NSPrincipalClass": "NSApplication",
            # numpy's arm64 wheels are built for macOS 14 (they link
            # Accelerate there); packaging/check_app.py checks the bundle
            "LSMinimumSystemVersion": "14.0",
            "LSApplicationCategoryType": "public.app-category.video",
            "NSHumanReadableCopyright": "AGPL-3.0-or-later",
        },
    )
