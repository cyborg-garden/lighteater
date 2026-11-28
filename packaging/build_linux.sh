#!/bin/bash
# Build LightEater for Linux x86_64: the app folder, a .tar.gz of it, and an
# AppImage.
#
#   bash packaging/build_linux.sh
#
# Run it with the build environment's Python first on PATH, or name one:
#   PYTHON=/path/to/venv/bin/python bash packaging/build_linux.sh
# The environment is Python 3.12 with packaging/requirements-lock.txt
# installed (docs/RELEASING.md). The machine needs PortAudio and the GL and
# EGL libraries the app is built against:
#   sudo apt-get install libportaudio2 libgl1 libegl1 libxcb-cursor0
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

echo "== LightEater $VERSION for Linux $ARCH =="
"$PY" packaging/make_icon.py "$BUILD/icon" >/dev/null
if [ "${LIGHTEATER_WITH_PERSON:-1}" != "0" ]; then
  "$PY" packaging/fetch_model.py "$BUILD/models" \
    || echo "note: the person-matte model was not fetched; the app fetches it on first use"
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
rm -f "$APPIMAGE"
# --appimage-extract-and-run: the tool itself is an AppImage, and FUSE is
# not on every build machine
ARCH="$ARCH" "$TOOL" --appimage-extract-and-run "$APPDIR" "$APPIMAGE"
rm -rf "$APPDIR"

echo "app: $FOLDER"
echo "appimage: $APPIMAGE"
