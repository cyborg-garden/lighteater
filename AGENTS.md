# AGENTS.md — working on lighteater

Guide for AI agents (and humans) developing this repo. Read this before changing code.

## What this is

A real-time, modular engine for turning **video and/or sound into flowing particle visuals** —
recreating TouchDesigner-style effects as text-first, CLI/GUI-drivable Python instead of a GUI
node graph. The headline experience is **experiment 05** (`experiments/05-live-webcam/`), now a
thin launcher over a **shell that hosts modes** (`dtouch/shell.py` + `dtouch/modes/`): a live
webcam instrument with an in-frame control panel, saved looks ("templates"), a perform key
layer, and two modes — Particles and Dither.

**[DESIGN.md](DESIGN.md) is the design authority for anything UI/UX.** Every PR that touches
the instrument cites the principle it serves; read §2 (the mode-shell contract) before adding
a control, a key, or a mode.

## Architecture

The engine is the `dtouch/` package (installable via `pip install -e .`). Each module is one
small, composable operator — the "node graph as code":

| Module             | Role                                                                |
|--------------------|---------------------------------------------------------------------|
| `sources.py`       | video/webcam/image/synthetic → luminance grids (TOP)                |
| `matte.py`         | subject-agnostic interest field: motion / saliency / edges / luma / person |
| `field.py`         | grid, luminance Z-displacement, seeded randoms, packing (TOP→POP)   |
| `particles.py`     | `ParticleFlow` — particles fill a matte, advect by optical flow + curl |
| `render.py`        | `Renderer` — headless instanced-cube GPU renderer (lights + depth)  |
| `shadow.py`        | `ShadowRenderer` — adds a depth-from-light shadow map               |
| `glow.py`          | `GlowRenderer` — additive soft-particle renderer with trail feedback |
| `audio.py`         | `analyze_block`, `SyntheticAudio`/`WavAudio`, `LiveMic` (CHOP)       |
| `fluid.py`         | `Fluid2D` — 2D stable-fluids solver                                 |
| `camera.py`        | select the built-in laptop camera by device type (macOS-safe)       |
| `flock.py`         | Reynolds boids steering on the particle cloud (MOTION section)      |
| `dither.py`        | Bayer / blue-noise / Floyd-Steinberg / Riemersma, gamma-correct     |
| `circuit_bent.py`  | `CircuitBent` — the SIGNAL post-FX rack (glitch chain + dither)     |
| `pipeline.py`      | `Op`/`Graph` — wire operators by threading a context dict           |

The instrument on top of those operators (DESIGN.md §2 — the shell owns the show,
modes rack into it):

| Module             | Role                                                                |
|--------------------|---------------------------------------------------------------------|
| `shell.py`         | `Host` — window, capture, key/mouse routing, recorder, SIGNAL rack, overlay state machine, preset CRUD, mode lifecycle |
| `modes/__init__.py`| the `Mode` protocol + `REGISTRY` (one line adds a mode)             |
| `modes/particles.py` | Particles mode: engines, panel sections, `MATTES`, per-frame image |
| `modes/dithergirl.py` | Dither mode: dithering as the primary image (§4.2)          |
| `modes/physarum.py` | Physarum mode: video-driven slime mold, trail map as the image      |
| `physarum.py`      | `PhysarumField` — Jones-model mold; matte-blended params, luma food |
| `physarum_gl.py`   | `PhysarumFieldGL` — the same mold on moderngl ping-pong (millions of agents); the mode falls back to `PhysarumField` without GL |
| `commands.py`      | `Command`/`CommandRegistry` — every action is named and bindable    |
| `hud.py`           | overlay states, toasts, OSD, status line, `?` key map, u-unit text  |
| `menu.py`          | home menu + boot cards (a shell overlay state, not a Mode)          |
| `panelspec.py`     | controls declared as data (`Slider`/`Toggle`/`Cycle`/`Section`…)    |
| `imgui.py`         | the cv2 widget toolkit the panel and menu draw with                 |
| `overlay_ui.py`    | `OverlayUI` — a generic walker over a panel spec (the sidebar)      |
| `presets.py`       | per-mode looks, banks, setlists (v2 JSON) + `state.json` autosave   |
| `live.py`          | thin shim: `live_flow` (shell + ParticlesMode) and `live` (legacy grid) |

The control surface (an agent, a script or another view drives the running instrument through
these; **[docs/AGENT.md](docs/AGENT.md)** is the guide for an agent using it):

| Module             | Role                                                                |
|--------------------|---------------------------------------------------------------------|
| `uistate.py`       | `UIState`: every control's live value + the mailboxes, no toolkit import; `OverlayUI` is this plus drawing |
| `params.py`        | a public id per control (`<mode\|signal\|global>.<key>`), read/write by value, `AgentParam` for state with no panel row |
| `control.py`       | `ControlCore`: describe/get/set/do/mode/look/status/snapshot/change/cue over a `Host`; an inbox the loop drains once per frame; no network |
| `cue.py`           | the cue file format + `Scheduler` (a timeline played on the loop thread) |
| `flashguard.py`    | `FlashLimiter`: the output flash floor (WCAG 2.3.1, general and red flashes, every pixel on overlapping tiles); always on, no switch |
| `server.py`        | the loopback HTTP server over `ControlCore` (127.0.0.1, bearer token) |
| `session.py`       | the session registry (pid, port, session token and person's token per running instrument), written and read only in a private folder |
| `cli.py`           | the `lighteater` command: the launcher and every client verb        |
| `assist.py`        | the caller's side: a near-miss id, value or name matched or the nearest named, advice per refusal, the picture-change measure in words |
| `recipes.py`       | recipes: named cue lists in `docs/recipes/*.json`, written in fractions and expanded to any length |
| `mcp.py`           | `lighteater mcp`: a stdio MCP server over the same surface, always the agent (stdlib only) |
| `framesource.py`   | camera-free frame sources: `SyntheticSource`, `FileSource`          |
| `consent.py`       | camera and microphone consent (a terminal, or `LIGHTEATER_ALLOW_CAMERA=1` / `LIGHTEATER_ALLOW_MIC=1`), and the rule for a command acting as the person (`LIGHTEATER_AS_PERSON=1`) |
| `paths.py`         | the per-user data and runtime folders                               |

Rendering is **headless moderngl** (`create_standalone_context`) → renders to an offscreen FBO,
read back as a NumPy array, then blitted to an OpenCV window. This is why it's all self-verifiable.

## The core convention: headless self-verification

See `docs/autonomy-pattern.md`. Every effect must render to a file you can inspect, and every
input has a synthetic/file fallback so it runs with no camera/mic/display. When changing visuals,
**render a frame and look at it** (read the PNG) — don't claim it works from code alone. TDD the
deterministic NumPy cores (`field`, `audio`, `fluid`, `particles`, `matte`); smoke-test rendering.

## Run & test

```bash
python -m venv .venv && source .venv/bin/activate
python -m pip install --upgrade pip   # stock macOS pip 21.2 predates PEP 660 (no -e)
pip install -e .                 # engine only
pip install -e ".[person,dev]"   # + mediapipe for the person matte, + pytest
pytest tests/ -q                 # the full suite, a few seconds, no camera needed
lighteater                                   # the live instrument (or double-click start.command)
lighteater run --mode dithergirl --still photo.jpg
lighteater run --headless --source synthetic # no window, no camera: drive it with the other verbs
lighteater run --smoke                       # a few frames of every mode, headless; exits 0
```

`experiments/05-live-webcam/run.py` is a thin shim over the same launcher (`dtouch/cli.py`).
Where the `lighteater` script is not installed, `python -m dtouch` is the same command
(`pip install -e .` installs the script).

**Never open the camera, the microphone or a window from an agent or a test.** Opening the camera
needs a terminal or `LIGHTEATER_ALLOW_CAMERA=1` and is refused otherwise (`dtouch/consent.py`); a
test drives `Host(show=False, source=<fake>, max_frames=N)`. Tests run inside temporary data and
runtime folders (an autouse fixture in `tests/conftest.py`), and `dtouch/paths.py` refuses the
real ones under pytest.

**`cv2` is pinned to 4.x, and that takes two pins.** The panel is drawn entirely with cv2
primitives, and cv2 5 rasterises Hershey text differently — enough to move every panel pixel.
`tests/test_goldens.py` skips itself (rather than failing, or inviting a `GOLDEN_REGEN` that
would break everyone else) on any other cv2 major.

`opencv-python>=4.10,<5` in `dependencies` is not sufficient on its own, because
**`opencv-contrib-python` ships the same `cv2` module**. mediapipe requires it with no upper
bound, so the documented `pip install -e ".[person]"` used to install opencv-python 4.x and
then opencv-contrib-python 5 on top of it — and the second one wins the import. Measured on a
clean py3.9 venv before the fix: opencv-python 4.14.0.94 + opencv-contrib-python 5.0.0.93 →
`cv2.__version__ == '5.0.0'`, the goldens silently skipping (526 passed, 10 skipped) and the
panel drawing with ~4.2 ROI drift from the pinned design. So the `person` extra pins
`opencv-contrib-python>=4.10,<5` as well; after it, the same install resolves both at
4.14.0.94, `cv2.__version__ == '4.14.0'`, and the suite runs 536 passed / 0 skipped.

**If you touch either bound, move both, and verify in a throwaway venv** — not in the repo's
`.venv`, which can be masking the problem with an older mediapipe. The check is one line:
`pip install -e ".[person]" && python -c "import cv2; print(cv2.__version__)"` must print 4.x,
and the goldens must run rather than skip.

## How to extend

- **New color palette:** add its name to `PALETTES` in `particles.py` and a branch in
  `ParticleFlow._colorize`. It auto-appears in the panel's color cycler.
- **New matte (subject source):** add a class with `.compute(frame_bgr) -> float (H,W) [0,1]` in
  `matte.py`, register it in `make_matte` and the `MATTES` list in `modes/particles.py`
  (re-exported from `live.py` for existing callers).
- **New template (look):** add an entry to the mode's `BUILTIN` — `presets.BUILTIN` for
  Particles, `DitherGirlMode.BUILTIN` for Dither. Users save their own to `presets.json`
  (gitignored) via the panel or the `s` key.
- **New control:** declare it once in the mode's `panel_spec()` as a `Slider`/`Toggle`/`Cycle`
  (`dtouch/panelspec.py`) — the walker draws it, the `save`/`apply` flags serialize it, and the
  `status` flag puts it on the HUD line. Then read the UI attr in the mode's `step()` and give
  it a default on `OverlayUI`. Do **not** hand-write preset capture/apply code: the spec is the
  schema authority (DESIGN.md §2.1), and hand-written per-mode preset code is how `KEYS` drifted
  the first time. Changing anything the panel draws means regenerating `tests/goldens/`
  deliberately — read that test's docstring first.
- **New key:** register a `Command` (name, label, key, run) — mode-local ones in the mode's
  `commands()`, global ones in `shell.py`. The `?` overlay is generated from the registry, so a
  registered key documents itself. Add the same name, key and label to the mode's `COMMAND_HELP`
  table: it is what `lighteater describe` prints before the mode has started, and a test holds
  the two equal.
- **New agent-only control:** state the panel should not grow a row for goes in as a
  `dtouch.params.AgentParam` from the mode's `agent_params()` (or the shell's, in
  `control.py`). It gets an id, a type, a range and a tip like any control. A new panel control
  needs nothing extra: its id comes from the spec.
- **New mode:** a class satisfying the `Mode` protocol in `modes/`, plus one line in `REGISTRY`.
  That is the whole wiring: menu card, `p`/`d`-style key, preset namespace, panel.
- **New experiment:** `experiments/NN-name/` with a `run.py` that composes `dtouch` operators and
  writes `out/*.mp4` + a `_frame0.png`; commit a sample frame under `docs/`.

## Gotchas (hard-won)

- **macOS camera:** an iPhone Continuity Camera forces the built-in camera to return **all-black**
  frames. `camera.py` selects the built-in by device type; the live app detects black frames and
  says so. The real fix is disabling Continuity Camera on the iPhone.
- **cv2 window is `WINDOW_AUTOSIZE`** (fixed at render res). Maximizing a smaller window upscales
  every frame (kills fps) and breaks mouse-coordinate mapping (controls go unresponsive). "Bigger"
  = switch the `output` resolution, not OS-maximize.
- **Overlay panel is ASCII-only.** cv2's Hershey font renders `•/■/≡/—` as `???`; use ASCII or
  draw shapes.
- **Tkinter doesn't paint** when launched headless on macOS — that's why the panel is drawn on the
  cv2 frame, not a Tk window. (`gui.py` was a drifted Tk duplicate of the instrument and is
  **deleted**; the overlay panel is the one UI — DESIGN.md §4.3.)
- **Quit** is the panel's Quit button, the window's close box (detected via
  `WND_PROP_VISIBLE < 0`, which does NOT fire on minimize), or **`q` twice within 2 s** — a
  single `q` only toasts `q again to quit`, so a mis-hit mid-set can't end the show. `Esc` never
  quits: it steps one state toward HIDDEN (DESIGN.md §6.1).
- **Nothing but the output is drawn in HIDDEN**, and the recorder writes post-FX, pre-overlay —
  recordings never contain the panel, HUD or menu (the mode-switch boot card is the one
  deliberate recorded UI frame). Both are contracts, not habits (DESIGN.md principle 2); a
  change that leaks UI into either is a release blocker.
- **`presets.json`, `state.json`, their `.bak.json` backups, and `dtouch/assets/*.tflite`** are
  gitignored (user data / downloaded model). A launch reads and writes them in the user data
  folder (`dtouch/paths.py`), not beside the checkout; `Host(...)` called directly takes plain
  paths.
- **The loop thread owns the instrument.** A control request never touches `ui`, the registry or
  GL from another thread: it goes in `ControlCore`'s inbox and the loop handles it once per
  frame. A new control op is a `_op_*` method on `ControlCore`, never a direct write from the
  server thread.
- **The flash floor has no switch.** `FlashLimiter` runs on every outgoing frame; do not add a
  flag, a setting or an environment variable that skips it. Anything written to a take goes
  through `Host._record`, which holds the same floor on the take's own clock.
- **Who is asking is the credential.** The server sets a request's actor from the token it
  carries (`dtouch/server.py`); a field in the body never makes a request the person's. Do not
  add a path that takes identity from the request.
- **The microphone is opened in one place.** `Host._open_mic` checks consent; a new way to
  switch Sound react on (a flag, a look key, a control op) needs no check of its own and must
  not open the device itself.
