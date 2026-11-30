#!/bin/bash
# Build LightEater for Linux x86_64: the app folder, a .tar.gz of it, and an
# AppImage.
#
#   bash packaging/build_linux.sh
#
# Run it with the build environment's Python first on PATH, or name one:
#   PYTHON=/path/to/venv/bin/python bash packaging/build_linux.sh
# The environment is Python 3.12 with packaging/requirements-lock.txt
# installed (docs/RELEASING.md). The machine needs PortAudio, the GL and
# EGL libraries the app is built against, and OpenGL ES, which MediaPipe's
# hand tracking loads:
#   sudo apt-get install libportaudio2 libgl1 libegl1 libgles2 libxcb-cursor0
# Build on the oldest Linux the app should open on: the AppImage carries this
# machine's Python, which needs this glibc or newer (Ubuntu 22.04 gives 2.35).
#
# Environment:
#   LIGHTEATER_BUILD_DIR   scratch folder (default build/)
#   LIGHTEATER_DIST_DIR    where the folder, the tarball and the AppImage
#                          land (default dist/)
#   APPIMAGETOOL           path to appimagetool. Unset, release 1.9.1 is
#                          downloaded into the build folder and checked
#                          against its published sha256.
#   APPIMAGE_RUNTIME       path to the type2 runtime, the program at the
#                          front of every AppImage. Unset, release 20251108
#                          is downloaded and checked against its sha256;
#                          appimagetool is never left to fetch the moving
#                          "continuous" one itself.
#
# An AppImage needs no signature.
set -euo pipefail
cd "$(dirname "$0")/.."

PY="${PYTHON:-python}"
BUILD="${LIGHTEATER_BUILD_DIR:-build}"
DIST="${LIGHTEATER_DIST_DIR:-dist}"
export LIGHTEATER_BUILD_DIR="$BUILD"
VERSION="$("$PY" packaging/version.py)"
ARCH="$(uname -m)"
FOLDER="$DIST/LightEater"
TARBALL="$DIST/LightEater-$VERSION-linux-$ARCH.tar.gz"
APPIMAGE="$DIST/LightEater-$VERSION-linux-$ARCH.AppImage"
TOOL_URL="https://github.com/AppImage/appimagetool/releases/download/1.9.1/appimagetool-x86_64.AppImage"
TOOL_SHA256="ed4ce84f0d9caff66f50bcca6ff6f35aae54ce8135408b3fa33abfc3cb384eb0"
RUNTIME_URL="https://github.com/AppImage/type2-runtime/releases/download/20251108/runtime-x86_64"
RUNTIME_SHA256="2fca8b443c92510f1483a883f60061ad09b46b978b2631c807cd873a47ec260d"

echo "== LightEater $VERSION for Linux $ARCH =="
"$PY" packaging/make_icon.py "$BUILD/icon" >/dev/null
if [ "${LIGHTEATER_WITH_PERSON:-1}" != "0" ]; then
  "$PY" packaging/fetch_model.py "$BUILD/models" \
    || echo "note: a model was not fetched; the app fetches the person matte on first use, and Hands says how to fetch the hand model"
fi

"$PY" -m PyInstaller --noconfirm --clean \
  --workpath "$BUILD/pyinstaller" --distpath "$DIST" packaging/LightEater.spec
# `lighteater` from the unpacked folder runs the console program
ln -sf lighteater-cli "$FOLDER/lighteater"

rm -f "$TARBALL"
tar -C "$DIST" -czf "$TARBALL" LightEater
echo "tarball: $TARBALL"

# the AppDir: the app folder, the launcher, the menu entry and the icon
APPDIR="$BUILD/AppDir"
rm -rf "$APPDIR"
mkdir -p "$APPDIR/usr/lib" "$APPDIR/usr/share/applications" \
  "$APPDIR/usr/share/icons/hicolor/256x256/apps"
cp -a "$FOLDER" "$APPDIR/usr/lib/lighteater"
install -m 755 packaging/linux/AppRun "$APPDIR/AppRun"
install -m 644 packaging/linux/lighteater.desktop "$APPDIR/lighteater.desktop"
install -m 644 packaging/linux/lighteater.desktop \
  "$APPDIR/usr/share/applications/lighteater.desktop"
install -m 644 "$BUILD/icon/icon-256.png" "$APPDIR/lighteater.png"
install -m 644 "$BUILD/icon/icon-256.png" \
  "$APPDIR/usr/share/icons/hicolor/256x256/apps/lighteater.png"
ln -sf lighteater.png "$APPDIR/.DirIcon"

TOOL="${APPIMAGETOOL:-}"
if [ -z "$TOOL" ]; then
  TOOL="$BUILD/appimagetool-1.9.1-x86_64.AppImage"
  if [ ! -x "$TOOL" ]; then
    curl -fsSL -o "$TOOL.part" "$TOOL_URL"
    echo "$TOOL_SHA256  $TOOL.part" | sha256sum -c -
    chmod +x "$TOOL.part"
    mv "$TOOL.part" "$TOOL"
  fi
fi
RUNTIME="${APPIMAGE_RUNTIME:-}"
if [ -z "$RUNTIME" ]; then
  RUNTIME="$BUILD/type2-runtime-20251108-x86_64"
  if [ ! -f "$RUNTIME" ]; then
    curl -fsSL -o "$RUNTIME.part" "$RUNTIME_URL"
    echo "$RUNTIME_SHA256  $RUNTIME.part" | sha256sum -c -
    mv "$RUNTIME.part" "$RUNTIME"
  fi
fi
rm -f "$APPIMAGE"
# --appimage-extract-and-run: the tool itself is an AppImage, and FUSE is
# not on every build machine
ARCH="$ARCH" "$TOOL" --appimage-extract-and-run --runtime-file "$RUNTIME" \
  "$APPDIR" "$APPIMAGE"
rm -rf "$APPDIR"

echo "app: $FOLDER"
echo "appimage: $APPIMAGE"
