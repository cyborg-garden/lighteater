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
| `matte.py`         | subject-agnostic interest field: motion / saliency / edges / luma / person / hands |
| `field.py`         | grid, luminance Z-displacement, seeded randoms, packing (TOP→POP)   |
| `particles.py`     | `ParticleFlow` — particles fill a matte, advect by optical flow + curl |
| `render.py`        | `Renderer` — headless instanced-cube GPU renderer (lights + depth)  |
| `shadow.py`        | `ShadowRenderer` — adds a depth-from-light shadow map               |
| `glow.py`          | `GlowRenderer` — additive soft-particle renderer with trail feedback |
| `audio.py`         | `analyze_block`, `SyntheticAudio`/`WavAudio`, `LiveMic` (CHOP): levels plus the spectral centroid |
| `fluid.py`         | `Fluid2D` — 2D stable-fluids solver                                 |
| `camera.py`        | select the built-in laptop camera by device type (macOS-safe)       |
| `flock.py`         | Reynolds boids steering on the particle cloud (MOTION section)      |
| `dither.py`        | Bayer / blue-noise / Floyd-Steinberg / Riemersma, gamma-correct     |
| `circuit_bent.py`  | `CircuitBent` — the SIGNAL post-FX rack (glitch chain + dither)     |
| `pipeline.py`      | `Op`/`Graph` — wire operators by threading a context dict           |
| `flow.py`          | `FlowField`: the shared flow input on numpy (flow, energy, charge) and its table of constants |
| `flow_gl.py`       | `FlowGL`: the same passes on a moderngl context, from `shaders/flow/` |
| `history.py`       | frame history: the atlas table, `HistoryRing` (which frame goes in which tile) |
| `history_gl.py`    | `HistoryGL` — the last 2 s of a texture on the GPU; `with_history()` gives a shader `hist(uv, age)` |
| `hands.py`         | hands as a shared input: landmark maths, smoothing, the published `Hands`, the GLSL uniforms |
| `hands_track.py`   | `Tracker` — hand detection on a worker thread (MediaPipe, optional) |
| `hands_knobs.py`   | `PinchKnobs` — a held pinch grabs one slider per hand               |
| `hands_model.py`   | the one explicit fetch of the hand model (`lighteater hands-model`) |
| `chrome.py`        | Chrome's tables (constants, metals, looks) and its CPU maths: body source, seam, fold fade, exposure |
| `chrome_gl.py`     | `ChromeGL`: the chrome passes in `shaders/chrome/` on one moderngl context, with its own flow unit |
| `sand.py`          | `SandField`: sand on a vibrating plate; a mass-conserving flux step on a 640x360 grid, square and round Chladni plates, the body basin, the grain render (a pixel a grain up to pebbles) |

The instrument on top of those operators (DESIGN.md §2 — the shell owns the show,
modes rack into it):

| Module             | Role                                                                |
|--------------------|---------------------------------------------------------------------|
| `shell.py`         | `Host` — window, capture, key/mouse routing, recorder, SIGNAL rack, overlay state machine, preset CRUD, mode lifecycle |
| `modes/__init__.py`| the `Mode` protocol + `REGISTRY` (one line adds a mode)             |
| `modes/particles.py` | Particles mode: engines, panel sections, `MATTES`, per-frame image |
| `modes/dithergirl.py` | Dither mode: dithering as the primary image (§4.2)          |
| `modes/physarum.py` | Physarum mode: video-driven slime mold, trail map as the image      |
| `modes/lag.py`     | Afterself mode (key `;`, id `afterself`, once Lag): each pixel shows the past by how much it moved; moving parts arrive late in colour ghosts |
| `lag.py`           | Afterself's table (`LAG`), shapes and the arithmetic its shaders keep (no GL) |
| `lag_gl.py`        | `LagGL`: Afterself's passes on its own context, with the history and flow units |
| `lag_web.py`       | Afterself's web layer (its default look): tracks moving parts (stable ids, fading boxes and lines) and draws them with OpenCV |
| `lag_roots.py`     | Afterself's roots (lines layer): tapering trees that grow from the tracked parts, then draw back |
| `renames.py`       | Old mode ids that still work after a rename (`lag` is `afterself`): mode lookups, `lag.*` ids, cues, recipes, saved looks |
| `modes/sand.py`    | Sand mode (key `n`): still bodies gather sand, motion and sound ring the plate into figures; the music's pitch and the motion pick the figure |
| `physarum.py`      | `PhysarumField` — Jones-model mold; matte-blended params, luma food |
| `modes/chrome.py`  | Chrome mode (key `u`): the performer poured as liquid metal; GPU only, it refuses to start without one |
| `physarum_gl.py`   | `PhysarumFieldGL` — the same mold on moderngl ping-pong (millions of agents); the mode falls back to `PhysarumField` without GL |
| `commands.py`      | `Command`/`CommandRegistry` — every action is named and bindable    |
| `hud.py`           | overlay states, toasts, OSD, status line, `?` key map, u-unit text  |
| `menu.py`          | home menu + boot cards (a shell overlay state, not a Mode)          |
| `panelspec.py`     | controls declared as data (`Slider`/`Toggle`/`Cycle`/`Section`…)    |
| `imgui.py`         | the cv2 widget toolkit the panel and menu draw with                 |
| `overlay_ui.py`    | `OverlayUI` — a generic walker over a panel spec (the sidebar)      |
| `presets.py`       | per-mode looks, banks, setlists (v2 JSON) + `state.json` autosave   |
| `hands_shell.py`   | `HandsRig` — the shell's side of hands: switches, per-frame tick, HUD marks |
| `live.py`          | thin shim: `live_flow` (shell + ParticlesMode) and `live` (legacy grid) |
| `flow_debug.py`    | the `flow.debug` key's HUD-only strip: flow, energy and charge as pictures |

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
| `gui.py`           | the browser control page: serves `gui_static/` under `/gui/`, the skins (Stage by default), the one-time sign-in (docs/GUI.md) |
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

## Shared inputs: flow and stillness

`dtouch/flow.py` and `dtouch/flow_gl.py` give any mode three fields at
208x117, whatever the camera or output size: `flow` (which way each part of
the picture moves, in uv per second, x right and y down), `energy` (0..1, a
decaying map of where motion was) and `charge` (0..1, how long each part of
the matte has held still; it fills in 1.5 s and collapses when that part
moves). A still scene gives exactly zero flow under sensor noise up to a
limit: 3% fresh per pixel (2% on a camera frame as small as the grid), and
noise shared by neighbouring pixels, as a denoised or compressed webcam
gives, up to 2% over 4x4 pixels and 1% over 8x8. Past that the frame moves.
The unit's shaders, uniforms, texture formats and measured working range
are in `dtouch/shaders/flow/README.md`.

What it sees, measured and held by `tests/test_flow.py`:

- Contrast times speed (fine texels a frame): from 0.3 up a body reads
  within 30% and discharges within 0.2 s; at 0.2 it reads up to half short;
  under 0.15 it is not seen and keeps charging. A slow, soft hand can creep.
- Speed: half a texel to 10 a frame reads within 20%; past 12 it reads
  short, still the right way.
- Reach: a mover moves and discharges a still body within about 10 texels
  of it (12 at 6 texels a frame). A hand passing that close to a still limb
  drains the limb's charge there. Two movers that close read each other
  (measured, no test holds it): two hands closing at 1 texel a frame each
  read about 1.6.

There is no global flow renderer (one live GL context at a time), so each
mode owns its unit, keeps it at `self.flow`, steps it once a frame, and
frees it in `stop()`:

```python
# a numpy mode (Dither, Circuit Bender)
from dtouch.flow import FlowField, flow_pixels

def start(self, host):
    self.flow = FlowField()

def step(self, frame_bgr, audio, dt):
    f = self.flow.step(frame_bgr, matte, dt)       # matte: float 0..1, or None
    f.flow, f.energy, f.charge                     # float32 (117, 208[, 2])
    px = flow_pixels(f.flow, dt, w, h)             # this frame's shift in w x h pixels
```

```python
# a GL mode: build it inside the mode's own context
from dtouch.flow_gl import FlowGL, FlowGLUnavailable, flow_include

def start(self, host):
    try:
        self.flow = FlowGL(self.ctx)
    except FlowGLUnavailable:
        self.flow = None                           # run the look without it

def step(self, frame_bgr, audio, dt):
    if self.flow is not None:
        self.flow.step(frame_bgr, matte, dt)
        unit = self.flow.bind(program, first_unit) # u_flow, u_energy, u_charge

def stop(self):
    if self.flow is not None:
        self.flow.release()
```

A consumer shader gets the samplers and `flowAt(uv)`, `flowSpeed(uv)`,
`flowEnergy(uv)`, `flowCharge(uv)` by putting `flow_include()` between its
version line and its own fragment source. `uv - flowAt(uv) * dt` is where
that part of the picture was one frame ago.

Rules for a consumer:

- Zero flow must move no pixel. Give every flow-driven effect a still-scene
  test (the suite's pattern: `tests/test_flow.py`).
- Pass the mode's own matte. Charge only builds where it is on, and the
  flat inside of a moving body (a plain shirt, which shows its motion at
  its edge only) is filled from its edges there. With no matte (`None`)
  charge builds everywhere and nothing is filled, so a big flat body's
  middle reads still.
- In a GL mode, `step()` draws with blending off and leaves it off (moderngl
  cannot read the old setting back), then binds the mode's framebuffer and
  viewport again. Turn blending back on after it if the mode's next pass
  needs it.
- Convert to whole pixels with `floor(x + 0.5)` where two hosts must agree
  byte for byte.
- The `` ` `` key (`flow.debug`) draws the three fields on the HUD. It reads
  `mode.flow.fields()` when the mode keeps a unit there, so the strip shows
  what the mode's shaders read.

Cost a frame on an M4 Max at load average 5, best and median, from a
416x234 frame: the GLSL unit 1.23 / 1.27 ms with a matte (thirteen small
draws) and 0.80 / 0.85 ms without (ten); the numpy twin 1.03 / 1.08 ms with
a matte and 0.80 / 0.83 ms without. From a raw 720p frame: GLSL 1.43 / 1.52
and 0.99 / 1.07, numpy 1.20 / 1.33 and 0.97 / 1.06. Budget about 1.5 ms,
not the 0.5 ms first estimated. The GLSL figure is mostly the wait for its
small dependent draws, which follows the GPU's clock: one run on the same
machine measured 0.59 ms with a matte.

## Run & test

```bash
python -m venv .venv && source .venv/bin/activate
python -m pip install --upgrade pip   # stock macOS pip 21.2 predates PEP 660 (no -e)
pip install -e .                 # engine only
pip install -e ".[person,dev]"   # + mediapipe for the person matte and Hands, + pytest
python -m dtouch.hands_model     # once, by hand: fetch the hand model Hands needs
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

## Shared input: frame history

The last 64 frames of a texture (2.13 s at 30 fps), kept in one RGBA8 atlas so a
fragment shader can show a different moment in each pixel. There is no global
history: only one GL context is live at a time, so a mode builds its own
`HistoryGL` on its own context and releases it in `stop()`.

```python
from dtouch.history_gl import HistoryGL, with_history

# start(), once the mode's moderngl context exists
self.hist = HistoryGL(ctx)                    # 32 slices of 480x270, 16.6 MB
self.prog = ctx.program(vertex_shader=vs,
                        fragment_shader=with_history(body))   # body: no #version

# step(), once per frame
self.hist.push(self.cam_tex, dt)              # writes every second frame
self.hist.bind(self.prog, 4)                  # atlas on unit 4, sets u_hist*
self.prog["u_age"].value = self.hist.age_of(0.5)   # half a second ago, in slices
# ... bind the mode's own framebuffer and draw

# stop()
self.hist.release()
```

In the shader, `vec4 past = hist(uv, age);`. `age` is in **slices**: 0 is the
newest stored frame, 31 the oldest, and a fractional age is the exact mix of the
two slices around it. `uv` is the uv the pushed texture was sampled with.

- **Seconds to slices.** `hist.age_of(seconds)` for one value. For a per-pixel
  delay map kept in seconds, pass `hist.slice_s` and `hist.phase` as uniforms and
  use `seconds / slice_s - phase` in the shader. `slice_s` follows the measured
  frame time slowly: a doubled or halved frame rate within 240 frames.
- **The rule.** What a pixel shows moves by at most one slice per frame, so time
  never cuts. A fixed delay through `age_of()` or the formula above keeps the
  rule by itself, a stalled frame included. A mode that changes a pixel's delay
  holds its own change to one slice per frame. History makes no picture of its
  own; the consumer owns its flash safety.
- **Input changed** (another camera, a still swapped in): call `hist.reset()`.
  The next frame fills every slice, so no age shows the old input.
- **GL state.** A write turns blending off, leaves the atlas's framebuffer
  bound, and binds the pushed texture on texture unit 0. So `push()` comes
  first: after it, bind the mode's target, re-enable blending, and bind
  textures (`hist.bind()` included). A texture the mode had on unit 0 before
  `push()` is no longer there.
- **Lost writes.** The write is one triangle drawn with the context's culling
  and polygon mode. Back-face culling is fine; front-face culling, wireframe or
  `RASTERIZER_DISCARD` lose the write and `push()` still returns True. Turn
  those off before `push()`.
- **Cost.** One write is 0.08 to 0.14 ms of GPU time (timer query, 1280x720
  into a 480x270 tile, M4 Max), and it runs every second frame.
- **Changing the layout.** Edit `HISTORY` in `dtouch/history.py`, then run
  `python -m dtouch.history_looks`. `dtouch/shaders/history/README.md` is the
  contract the browser page vendors: uniform names, tile numbering, the tiers.
## Hands: how a mode uses them

Hands is a shared input, like the audio levels: where the performer's two
hands are and how tightly each pinches. It is switched on from the panel
(**Hands**, off at boot) and tracked on a worker thread, so `step()` never
waits for it. Full field list in `dtouch/hands.py`; the shader side in
`dtouch/shaders/hands/README.md`.

**Read them in `step()`.**

```python
from dtouch import hands

h = hands.of(self.host)          # a Hands, every frame, never None
if h.R.on:                       # R / L: right / left of the mirrored picture
    x, y = h.R.x, h.R.y          # palm centre, uv: x right, y DOWN, 0..1
    size = h.R.span              # landmark box, frame heights; eases to 0 when lost
    closed = h.R.pinch           # 0 open .. 1 thumb and index touching
    made_fist = h.R.fist > 0.5   # 0 fingers straight .. 1 folded onto the palm
    tip = h.R.tips[1]            # index fingertip, uv
```

With Hands off, with mediapipe or the model missing, or with no hands in
view, both hands are simply absent (`on` False, `span` 0, position (-1, -1)).
A hand that tracking loses, or that is there when Hands is switched off,
eases out first: `span` runs down to 0 over half a second, in place.
Write the mode so that state is exactly its look without hands, and it needs
no other branch.

**Give them to a shader.** Build the fragment program with
`hands.fragment_source(body)` (it prepends the shared include, which declares
`uniform vec4 uHand[2]` and `uniform vec2 uTip[10]` plus helpers such as
`handDisc`), and call `hands.set_uniforms(prog, hands.of(self.host))` each
frame before the draw.

**Follow them with a matte.** Nothing to write: `hands` is a matte kind in
every matte cycle. It is refused with a toast while Hands is off, and a
cycle left on it when Hands goes off steps back to the matte before it.

**Offer a pinch knob.** Mark at most one `Slider` per hand in the mode's
`panel_spec()`: `Slider("Tempo", "ph_gain", 0.4, 2.5, hand="R")`. With
**Pinch knobs** on, a pinch held 0.3 s grabs it, hand height moves it, opening
lets go. The grab starts from an open hand facing the camera; a fist, a hand
turned away and a pinch that was already closed when it came into view grab
nothing. Only sliders can be hand knobs; pick ones that are safe to sweep
(no full-frame brightness jump).

Rules for anything that touches hands:

- A mode never starts tracking, loads the model or draws hand marks. The
  shell's `HandsRig` (`dtouch/hands_shell.py`) owns all three; marks go on
  the window image only, never into the output or a recording.
- Nothing downloads the model at runtime. With it absent, Hands toasts
  `hand model missing - run: python -m dtouch.hands_model` and stays off.
  `lighteater hands-model` is the same command (the app's `lighteater-cli`
  has it too). It is the one place hands touch the network at run time.
  The file lands in `dtouch/assets/` when a copy is already there
  (gitignored), else in `models/` in the user data folder. A build fetches
  it with `packaging/fetch_model.py`, so the app ships with it.
- Tests never open the camera. Feed `hands.Smoother.observe()` the synthetic
  landmarks in `tests/hand_fixture.py`, or hand the rig a scripted tracker
  (`tests/test_hands_shell.py` shows both).
- A tuning constant changed in `hands.py`, `hands_track.py` or
  `hands_knobs.py` comes with `python -m dtouch.hands_looks` (it rewrites
  `dtouch/shaders/hands/hands.json`).

## All three inputs in one shader

The three includes declare no name twice, so one fragment program can carry
all of them:

```python
src = with_history(flow_include() + "#line 1\n" + hands.glsl() + "#line 1\n" + body)

# step(), once per frame, in this order
self.hist.push(self.cam_tex, dt)       # takes unit 0, leaves its own target bound
self.flow.step(frame_bgr, matte, dt)    # also uses the low units, blending off
self.fbo.use()                          # then the mode's own target
unit = self.flow.bind(self.prog, 1)     # units 1-3; returns 4
self.hist.bind(self.prog, unit)         # unit 4
hands.set_uniforms(self.prog, hands.of(self.host))
```

Unit 0 stays the mode's own. Both steps leave blending off and other
textures on the low units, so bind unit 0 and re-enable blending after them.
`tests/test_inputs_together.py` holds the names apart and reads all three
in one draw.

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
  cv2 frame, not a Tk window. (An old Tk `gui.py` drifted from the instrument and was
  deleted; the overlay panel is the one UI in the window, DESIGN.md §4.3. Today's `gui.py`
  is something else: the browser control page, a client of the control server.)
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
