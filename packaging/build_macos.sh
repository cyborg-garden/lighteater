#!/bin/bash
# Build LightEater.app and a .dmg on macOS.
#
#   bash packaging/build_macos.sh
#
# Run it with the build environment's Python first on PATH, or name one:
#   PYTHON=/path/to/venv/bin/python bash packaging/build_macos.sh
# The environment is Python 3.12 with packaging/requirements-lock.txt
# installed (docs/RELEASING.md).
#
# Environment:
#   LIGHTEATER_BUILD_DIR   scratch folder (default build/)
#   LIGHTEATER_DIST_DIR    where the app and the dmg land (default dist/)
#   LIGHTEATER_CODESIGN_IDENTITY   "Developer ID Application: NAME (TEAMID)".
#       Unset: an ad-hoc signature. The app runs on this Mac; a downloaded
#       copy is blocked by Gatekeeper until the person allows it.
#   APPLE_ID, APPLE_TEAM_ID, APPLE_APP_PASSWORD   with an identity set, the
#       dmg is sent to Apple for notarization and the ticket is stapled on.
#       Any of them unset: that step is skipped.
#
# The build folder must not be inside a folder iCloud syncs (Desktop or
# Documents with iCloud Drive on): syncing adds attributes that break the
# signature. Point LIGHTEATER_BUILD_DIR and LIGHTEATER_DIST_DIR elsewhere.
set -euo pipefail
cd "$(dirname "$0")/.."

PY="${PYTHON:-python}"
BUILD="${LIGHTEATER_BUILD_DIR:-build}"
DIST="${LIGHTEATER_DIST_DIR:-dist}"
export LIGHTEATER_BUILD_DIR="$BUILD"
VERSION="$("$PY" packaging/version.py)"
ARCH="$(uname -m)"
APP="$DIST/LightEater.app"
DMG="$DIST/LightEater-$VERSION-macos-$ARCH.dmg"

echo "== LightEater $VERSION for macOS $ARCH =="
"$PY" packaging/make_icon.py "$BUILD/icon" >/dev/null
if [ "${LIGHTEATER_WITH_PERSON:-1}" != "0" ]; then
  "$PY" packaging/fetch_model.py "$BUILD/models" \
    || echo "note: a model was not fetched; the app fetches the person matte on first use, and Hands says how to fetch the hand model"
fi

"$PY" -m PyInstaller --noconfirm --clean \
  --workpath "$BUILD/pyinstaller" --distpath "$DIST" packaging/LightEater.spec
rm -rf "$DIST/LightEater"          # the loose folder; the .app is the product

codesign --verify --deep --strict "$APP"
if [ -n "${LIGHTEATER_CODESIGN_IDENTITY:-}" ]; then
  echo "signed as: $LIGHTEATER_CODESIGN_IDENTITY"
else
  echo "signed ad hoc (no Developer ID): fine on this Mac, blocked when downloaded"
fi

# the dmg: the app beside a shortcut to Applications, to drag across
STAGE="$BUILD/dmg"
rm -rf "$STAGE" "$DMG"
mkdir -p "$STAGE"
cp -R "$APP" "$STAGE/"
ln -s /Applications "$STAGE/Applications"
hdiutil create -volname "LightEater $VERSION" -srcfolder "$STAGE" -ov \
  -format UDZO "$DMG" >/dev/null
rm -rf "$STAGE"

if [ -n "${LIGHTEATER_CODESIGN_IDENTITY:-}" ]; then
  codesign --sign "$LIGHTEATER_CODESIGN_IDENTITY" --timestamp "$DMG"
  if [ -n "${APPLE_ID:-}" ] && [ -n "${APPLE_TEAM_ID:-}" ] \
      && [ -n "${APPLE_APP_PASSWORD:-}" ]; then
    xcrun notarytool submit "$DMG" --apple-id "$APPLE_ID" \
      --team-id "$APPLE_TEAM_ID" --password "$APPLE_APP_PASSWORD" --wait
    xcrun stapler staple "$DMG"
    echo "notarized and stapled"
  else
    echo "not notarized: APPLE_ID, APPLE_TEAM_ID or APPLE_APP_PASSWORD is unset"
  fi
fi

echo "app: $APP"
echo "dmg: $DMG"
