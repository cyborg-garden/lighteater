# Releasing LightEater

LightEater ships as a regular app on three systems:

| System | What a person downloads | What is inside |
|---|---|---|
| macOS 14 or newer, Apple silicon | `LightEater-<version>-macos-arm64.dmg` | `LightEater.app`, to drag into Applications |
| Windows 10 or 11, x64 | `LightEater-<version>-windows-x64-setup.exe`, or the `.zip` | the app folder, a Start menu entry, an uninstaller |
| Linux x86_64 (glibc 2.35 or newer) | `LightEater-<version>-linux-x86_64.AppImage`, or the `.tar.gz` | one file that runs in place |

Intel Macs, Windows on ARM and Linux on ARM have no build: the graphics
library (moderngl) publishes no ready-made package for them.

Each download holds two programs. `LightEater` is the app a person opens.
`lighteater-cli` is the `lighteater` command with a console, for a terminal
or an agent (docs/AGENT.md). Both read and write the same per-user folder
(`dtouch/paths.py`), so looks saved in the app are there for the command too.

## How a build is made

Everything lives in `packaging/`:

- `LightEater.spec`: the PyInstaller recipe for all three systems (one
  folder, the two programs, the shaders and assets, the control page, the
  recipes and the agent guide, the person-matte and hand models, and on
  macOS the `.app` with its camera and microphone wording).
- `fetch_model.py`: fetches the two models the app ships, each checked
  against its sha256. This is the build's one download of them; the app
  never fetches the hand model by itself.
- `build_macos.sh`, `build_windows.ps1`, `build_linux.sh`: one per system.
  Each draws the icon, fetches the two models, runs PyInstaller and
  wraps the result: a `.dmg`; a `.zip` and an Inno Setup installer; a
  `.tar.gz` and an AppImage.
- `make_icon.py`: draws the icon from code (pale ink on the dark panel
  ground, a bitten disc breaking into dither cells) and writes `.icns`,
  `.ico` and PNGs from 16 to 1024 px.
- `requirements-lock.txt`: every package at one exact version with its
  checksums, for Python 3.12 on all three systems. `lock.sh` regenerates it.
- `check_app.py`: checks a built app headless. It draws a few frames of
  every mode, then starts a session through the installed command and runs
  the verbs an agent uses, saves a look as the person and confirms it lands
  in the user folder, runs Circuit Bender's worker, serves the Stage page,
  and confirms Hands can start from the hand model inside the app. Camera and
  microphone stay off and the user folder is a temporary one.
- `entitlements.plist`: what a signed macOS app is allowed (camera,
  microphone, and the memory rule frozen Python needs).

The version comes from `version` in `pyproject.toml` and nowhere else.

### Build on your own machine

Use a fresh Python 3.12 environment outside the repo, not the development
`.venv`:

```sh
uv venv --python 3.12 /tmp/le-build
uv pip sync --python /tmp/le-build/bin/python packaging/requirements-lock.txt
PYTHON=/tmp/le-build/bin/python \
  LIGHTEATER_BUILD_DIR=/tmp/le-build/work LIGHTEATER_DIST_DIR=/tmp/le-build/dist \
  bash packaging/build_macos.sh
/tmp/le-build/bin/python packaging/check_app.py /tmp/le-build/dist/LightEater.app
```

On macOS keep the build and dist folders out of anything iCloud syncs
(Desktop, Documents): syncing adds file attributes that break the signature.

### Build on GitHub

`.github/workflows/build.yml` runs on macOS 15, Windows Server 2025 and
Ubuntu 22.04. The `tests` jobs install the lock and run the tests
headless. Those machines have no GPU, so the Windows and Linux ones draw
OpenGL on the CPU with Mesa's llvmpipe; there the suite takes hours, and
each OS runs it as several shards at once (`LIGHTEATER_TEST_SHARD=k/n`,
shard k of n). The Mac's own software renderer is 20 to 30 times slower
again, so the Mac job sets `LIGHTEATER_REFUSE_GL` to it and the GL tests
skip there; run the whole suite on a Mac with a GPU before a release.
Once every shard passes, one `build` job per OS builds and runs
`check_app.py` on the result. The workflow runs for a pull request that
touches `dtouch/`, `tests/`, `packaging/`, `pyproject.toml` or the workflow,
for a pushed tag starting with `v`, and when started by hand from the
Actions tab. A first `changes` job reads the pull request's whole diff and
decides. GitHub's own `paths:` filter is not used: it sees at most 300
changed files, and past that it starts no run.

The installers are kept as downloadable run artifacts (30 days) only for a
tag or a run started by hand. The workflow never makes a GitHub release.

To release:

1. Change `version` in `pyproject.toml`. If a dependency changed, run
   `sh packaging/lock.sh` and read the diff.
2. Merge, then tag the commit: `git tag v0.2.0 && git push origin v0.2.0`.
3. Wait for the three `build` jobs, download the artifacts, try each one.
4. Make the GitHub release by hand and attach the files. The source is
   public under AGPL-3.0, so the release page links to it.

## Signing: what it costs and what it needs

Nothing is signed today. The builds work unsigned; signing only changes
what a person sees the first time they open a download.

### macOS: Apple Developer ID, 99 USD a year

Needed for a download that opens without a warning. Enrol as an
organisation, never as an individual: an individual account puts the
person's legal name in the certificate, and anyone can read it from the
app. Organisation enrolment needs a legal entity (a trade name is not
enough), a D-U-N-S number for it (free, about 1 to 2 weeks; list a
registered-agent address, not a home), and a website and email on the
entity's domain. Plume follows the same rule, and both apps ship unsigned
until that entity exists. The owner:

1. Enrols the entity in the Apple Developer Program
   (developer.apple.com/programs, 99 USD a year; fee waivers exist for
   nonprofits and schools).
2. Creates a "Developer ID Application" certificate in Xcode or the
   developer site, and exports it with its key as a `.p12` file with a
   password.
3. Makes an app-specific password for the Apple ID (account.apple.com,
   Sign-In and Security) for the notary service.
4. Adds these repository secrets (Settings, Secrets and variables, Actions):

| Secret | What it is |
|---|---|
| `MACOS_CERT_P12` | the `.p12` file, base64 encoded (`base64 -i cert.p12`) |
| `MACOS_CERT_PASSWORD` | the password set when exporting it |
| `MACOS_IDENTITY` | the certificate's name, `Developer ID Application: ENTITY NAME (TEAMID)` |
| `APPLE_ID` | the Apple ID email |
| `APPLE_TEAM_ID` | the ten-character team id |
| `APPLE_APP_PASSWORD` | the app-specific password |

With the first three the app and the `.dmg` are signed with the hardened
runtime and `packaging/entitlements.plist`. With all six the `.dmg` is also
sent to Apple for notarization and the ticket is stapled on. Without them
those steps are skipped and the app gets an ad-hoc signature.

### Windows: optional, buys less than it used to

`build_windows.ps1` signs with `signtool` when a `.pfx` certificate is
given (`WINDOWS_CERT_PFX`, base64 encoded, and `WINDOWS_CERT_PASSWORD` as
secrets). A certificate from a certificate authority costs a few hundred
USD a year; Azure Artifact Signing (about 10 USD a month, individuals in the
US and Canada only) works differently and would need its own step. Microsoft
says signing no longer clears the SmartScreen warning at once, extended
validation included: the warning fades as a signed app is downloaded more.
The suggestion is to spend on Apple first and leave Windows unsigned.

### Linux: nothing to buy

AppImages are not signed.

## What an unsigned download looks like

### macOS

Opening the downloaded app the first time shows "LightEater Not Opened:
Apple could not verify LightEater is free of malware" with Done and Move to
Trash. Since macOS 15 there is no right-click Open way past it. The person:

1. Clicks Done.
2. Opens System Settings, Privacy and Security, scrolls to the bottom, and
   clicks Open Anyway beside "LightEater was blocked".
3. Confirms with their password. After that it opens normally.

From a terminal the same is `xattr -dr com.apple.quarantine /Applications/LightEater.app`.

The first time a person turns the camera on, macOS asks with the app's
own words: "LightEater turns what your camera sees into live visuals. The
picture stays on this computer." The microphone asks the same way. If
either was refused, the switch is in System Settings, Privacy and Security,
Camera (or Microphone), LightEater.

To have `lighteater` in a terminal:
`sudo ln -s /Applications/LightEater.app/Contents/MacOS/lighteater-cli /usr/local/bin/lighteater`

### Windows

Opening the installer or `LightEater.exe` shows a blue "Windows protected
your PC" box naming an unknown publisher. The person clicks More info, then
Run anyway. Unzip the `.zip` before opening anything in it.

The installer needs no administrator. It adds LightEater to the Start menu,
and its "Let me type lighteater in a terminal" choice puts the install
folder's `bin` folder on that person's PATH, so `lighteater status` works
in a new terminal. `bin` holds only `lighteater.cmd`, which runs
`lighteater-cli.exe`. Without that choice, `lighteater-cli.exe` in the
install folder is the same command.

In the install folder or the unzipped folder itself, plain `lighteater`
opens the app: Windows ignores case and runs `LightEater.exe` before it
looks for a `.cmd`, and the app prints nothing in a terminal. There, type
`lighteater-cli` or `bin\lighteater`.

### Linux

No warning. The person marks the file runnable and opens it:

```sh
chmod +x LightEater-0.1.0-linux-x86_64.AppImage
./LightEater-0.1.0-linux-x86_64.AppImage
```

The AppImage mounts itself with FUSE and needs only `fusermount` or
`fusermount3`, which most desktops have (the `fuse3` package); no
`libfuse2`. Without either, add `--appimage-extract-and-run`, or use the
`.tar.gz`. Given words, the AppImage is the `lighteater` command:
`./LightEater-...AppImage status`. A symlink to it named `lighteater` on the
PATH works the same.

Sound react needs PortAudio from the system (`sudo apt install
libportaudio2`); without it the app runs with no sound input. Hands needs
OpenGL ES from the system (`sudo apt install libgles2`); without it Hands
says which library is missing and stays off. The camera
needs the person in the `video` group on most systems, and the microphone
needs PulseAudio or PipeWire.

## What has been tried, and where

The macOS build is built and checked on an Apple silicon Mac: `check_app.py`
passes every check (all four modes draw frozen, a session driven through
the installed command, looks saved to the user folder, Circuit Bender's
worker, the person matte from the bundled model). The check does not cover
the window, the camera and microphone prompts, or recording from the frozen
app: those need a person at the Mac, opening the app by double click.

The Windows and Linux builds have not been run yet. Their scripts, the
installer recipe and the workflow are written from each tool's documentation
and from which packages publish files for each system. The first workflow
run on GitHub is their first test.
