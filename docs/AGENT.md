# Driving LightEater as an agent

This page is for a coding agent. LightEater is a live video instrument: a
camera (or a file) goes in, a picture comes out, and about eighty
parameters shape it. You drive it with one command, `lighteater`, or with
the same verbs as MCP tools (`lighteater mcp`, below), and you can see what
you made.

Everything here works with no window and no camera, so you can rehearse
alone.

## The 60-second loop

```bash
lighteater sessions                      # is one running? who is flying?
lighteater describe --mode physarum      # every parameter: id, range, tip
lighteater snap                          # prints a PNG path. Read it. Look.
lighteater set physarum.exposure 5 --glide 4
lighteater snap                          # look again: did it do what you meant?
```

That is the whole method: look, change one thing, look again. `snap` saves the
clean output frame (no panel, no HUD: the same picture a recording gets) and
prints its path. Open the file and look at it before you decide the next move.
Do not describe a picture you have not looked at.

If nothing is running, start one yourself, with no window and no camera:

```bash
lighteater run --headless --source synthetic --mode physarum &
lighteater run --headless --source clip.mp4 &      # a video file, looped
```

`--mode` takes the same ids as everything else: `particles`, `dithergirl`,
`physarum`, `bender`, `chrome`, `afterself`, `sand`. Afterself was once
called Lag: `lag` and the old `lag.*` ids still work, and describe answers
with the new ones.

Stop a session you started with `lighteater stop`. Leave other people's
running.

## What each verb says back

Every verb answers in one plain sentence and an exit status: 0 done,
1 refused, 2 could not ask (nothing running, bad file). Add `--json` to any
verb for the full reply.

| Reply | Meaning |
|---|---|
| `applied: ...` | It happened. |
| `gliding: ... lands in 2.0 s` | A slider is on its way. Wait that long before you judge it. |
| `deferred: ... lands in about 0.4 s` | A full-frame change is waiting its turn. It lands by itself. |
| `refused: ...` | It did not happen. The sentence says why and what to do. |

A request the instrument does not answer in time comes back as `no answer`.
When it adds `nothing was changed` the request was withdrawn, so asking
again is safe. When it says the request `may still land`, check `status`
before you ask again.

```bash
lighteater status            # mode, look, fps, pilot, brightness, motion
lighteater get physarum.gain # one value
lighteater get               # every value in the active mode
lighteater do physarum.burst # a named command (describe lists them)
lighteater mode bender       # switch mode
lighteater look inkblot      # recall a look; its mode is switched to first
lighteater watch             # NDJSON: a status line a second, plus events
```

`status` gives you numbers so you do not need a picture for every decision:
`brightness` is the mean relative luminance of the last frame (0 to 1) and
`motion` is how much it changed from the frame before (0 to 1). A brightness
near 0 means you are looking at black. Motion near 0 means the picture froze
or the source is still.

Parameter ids are `<mode>.<name>`, `signal.<name>` (the shared glitch rack)
or `global.<name>`. Values are values: `set physarum.palette fire`, never an
index. A slider also takes `min`, `max`, `default` or a percentage of its
range (`50%`).

A near miss is matched when it can mean only one thing, and the reply says
so: `set gain 1.5` in Physarum is `physarum.gain`, `fier` is `fire`, `look
inkblt` is `inkblot`. What cannot be matched is refused with the three
nearest. The match is made before anything is sent, so only what you meant
reaches the instrument.

## The rules

**A person wins.** When someone touches a scene control (a look key, a
slider, a mode pick), you are paused: your changes are refused with
`a person is flying` until they hand back. Your glides stop where they are
and your changes still waiting their turn are dropped. They hand back with
the `T` key in the window, or by running `lighteater handback`. Do not run
`handback` yourself. Check `lighteater status`: `pilot` is `human`, `auto`
or `agent`, and you may write only when it says `agent`. While paused, wait
and watch; tell the person you are ready and how to hand back.

A person at a terminal can also drive from the command line: `--as human` on
`set`, `do`, `mode`, `look` or `cue` asks as the person. It is never refused
by this rule, it moves without the slew limit, and it takes the controls.
`handback` and `--as human` use a credential of the person's own, and the
command sends it only from a terminal or with `LIGHTEATER_AS_PERSON=1`. From
your shell they are refused before anything is sent. The only time you set
`LIGHTEATER_AS_PERSON=1` is to rehearse this rule on a session you started
yourself: `--as human` plays the person, `status` shows `human flying`, your
plain writes are refused, and `handback` returns the controls. Never use it
on a session somebody else is running.

The autopilot is a pilot too. While `global.autopilot` is on, turn it off
before you set anything else. Turning it on stops your glides and drops
your waiting changes, the same as a person's touch.

A look wins over a glide. Recalling a look stops any glide still steering a
control that look sets, so the look's values hold.

**The flash floor.** The output is limited to three flashes a second
(WCAG 2.3.1), general flashes and red flashes both. It is measured on the
frame that leaves, every pixel of it, and it cannot be turned off. A pattern
does not get round it by keeping the picture's average steady: checks or
bars that swap light for dark are measured where they are. A recording holds
the same floor at the speed the file plays. Two things follow from it:

- Full-frame changes (a look, a mode, a palette, any toggle) land at most one
  per half second. Ask for several and they queue; the reply tells you when
  yours lands.
- Sliders move no faster than their whole range in two seconds. A bigger jump
  becomes a glide and the reply says how long.

So do not try to strobe, and do not swing a slider back and forth quickly: it
will be slowed, and if the picture still flashes the output is held. Slow
moves read better anyway. A coarse error-diffusion dither over a moving
picture (`dithergirl.scale` under about 70 with Floyd-Steinberg, under about
80 with Riemersma) redraws big cells every frame, and that is held too:
raise the scale or pick an ordered algorithm (Bayer, Blue noise).

**Never open the camera unasked.** Launching with a camera needs a person: an
interactive terminal, or `LIGHTEATER_ALLOW_CAMERA=1` set because the owner
said yes. `LIGHTEATER_ALLOW_CAMERA=0` is a hard no that nothing overrides.
From an agent's shell a camera launch is refused with a message. Use
`--source synthetic` or `--source FILE`. The microphone follows the same rule
(`LIGHTEATER_ALLOW_MIC`). Without that consent `global.audio` cannot be
turned on over the control surface, by you or with `--as human`, and a look
saved with sound react on recalls everything else and leaves the microphone
closed. Sound react comes on by a person pressing `A` in the window, or in a
launch the owner allowed. `LIGHTEATER_ALLOW_MIC=0` is a no for everyone,
the `A` key included.

**Hands are the person's to fetch.** `global.hands` starts hand tracking on
the camera that is already open, and `global.hand_knobs` lets a held pinch
grab a slider; neither changes the picture. Where Hands cannot start (no
mediapipe, or no hand model), `set global.hands on` is refused with
`not_ready`, the reason, and `fix`: the command that fetches the model.
`status` carries the same as `hands` (`on`, `ready`, `why`, `fix`). Do not run
that command unasked: it downloads a file, and that is the person's call.
Physarum's air looks (`molten sigil`, `air sigil`, `air trace`) write with
the air pen (`physarum.pen`, `pen_weight`, `pen_dry`, `pen_feed`), which acts
only while Hands is on. `global.flow_debug` shows the flow strip in the
window, never in the output.

**You are slow and the picture is fast.** A reply from you takes seconds; the
loop runs thirty times a second. Anything that must land on time goes in a
cue list (below), not in a live call.

**Black is never delayed.** `lighteater set global.blackout on` cuts the
output to black at once: the flash floor never holds a frame back for getting
darker, and blackout-on takes no turn in the flash budget. It is still a
write, so it obeys the pilot rule: while a person or the autopilot is flying
it is refused like any other. Prefer it to `do output.blackout`, which is a
toggle and cannot tell you which way it went.

**Do not change what is not yours.** Output size (`global.res`) is locked.
Quitting, saving looks and the hand-back key are a person's. `describe` marks
these, and two more things worth knowing:

| Tag | Meaning |
|---|---|
| `[not for agents]` | A command only a person runs. |
| `[locked]` | A parameter you can read. Changing it is a person's call. |
| `[agent-only]` | A parameter with no row on the panel. It is set by id, by you or by a person at the command line. |
| `[idle now]` | A set is accepted and does nothing until the control it waits on is on. The reply to the set says which. |

## Where to start in each mode

Each of these is a starting point. Change one parameter, snap, and look.
`lighteater describe --mode NAME` has every range and a plain tip for each
control.

### Particles (`particles`)

A cloud of glowing dots gathers on whatever the camera sees.

- Calmer: lower `particles.spark` and `particles.curl_amp`, raise
  `particles.fade` so trails linger.
- Sharper, drawn in lines: raise `particles.damp` toward 0.98 and lower
  `particles.reseed_frac`. This is the `sigil` look.
- Denser and brighter: raise `particles.count`, then `particles.exposure`.
- Move as one body: `set particles.flock on`, then raise `particles.align`.
- See the room: `set particles.video_bg on`, then `particles.video_mix`.
- Looks to start from: `abstract`, `embers`, `aurora`, `sigil`.

### Dither (`dithergirl`)

The picture is redrawn from dots, patterns or characters.

- Change the texture: `dithergirl.algorithm` (Bayer and Blue noise are steady
  patterns, Floyd-Steinberg and Riemersma are organic, ASCII is characters).
- Chunkier or finer: `dithergirl.scale`. Low is big cells, high is fine grain.
- Harder or softer: `dithergirl.contrast`; `dithergirl.bits` 1 is pure
  two-tone, 4 keeps shades.
- Colour: `dithergirl.palette`, then `dithergirl.tint` and `dithergirl.hue` to
  steer it. `dithergirl.invert` swaps ink and paper, which is a full-frame
  brightness change, so use it rarely.
- Looks to start from: `newsprint`, `phosphor`, `ascii`, and `mosh` (Mosh
  on over a fine 1-bit dither; the look turns `signal.mosh` on and it stays
  on when you pick another look).

### Physarum (`physarum`)

A slime mold grows veins toward the light and toward movement.

- Slower and heavier: lower `physarum.gain`, raise `physarum.decay`.
- Fine lace or bold canals: `physarum.weave` (high is a dense net).
- Alive when nobody moves: raise `physarum.evolve`.
- Follow the performer harder: raise `physarum.react` and `physarum.food`.
- Change its body: `physarum.point_fg` is the style on the subject,
  `physarum.point_bg` the style in the rest of the room.
- Brighter veins: `physarum.exposure`. Raised tubes: `physarum.depth`.
- The ink: raise `physarum.fractal` above 0, then `physarum.ink_paper on`
  draws it on white paper and `physarum.ink_fold 4` mirrors it. While the
  fractal is at 0 both show `[idle now]` and a set says so. The `inkblot`
  look sets all three.
- A gesture: `do physarum.burst` pours mold onto the subject, `do
  physarum.wave` sends a ripple out.
- Looks to start from: `veinwork`, `ghost`, `lightning`, `inkblot`.

### Circuit Bender (`bender`)

The camera frame is bent as data: JPEG bytes and sensor signals.

- Pick the bend: `bender.effect`. Each look is one effect.
- How hard: `bender.amount`. Start near 0.5.
- Layer on top: `bender.split` (colour fringes), `bender.copy` (echoed
  blocks), `bender.sort` (pixel sort), `bender.long` (long exposure: still
  things stay sharp, moving things smear).
- This mode changes a lot from frame to frame. Check `status`: if
  `flash_limiter.active` is true the output is being held, so lower
  `bender.amount`.

### Chrome (`chrome`)

The performer's body poured as liquid metal; the metal exists only where
the matte finds them.

- Runny or tight: `chrome.melt`. A coloured film on the slopes:
  `chrome.sheen`. More black, only the thickest metal: `chrome.void`.
- Spines and tendrils growing out of the body: raise `chrome.grow`. They
  reach further the longer the performer stays.
- Mirror it: `chrome.fold` (`off`, `2`, `4`). Colour: `chrome.metal`.
- Looks to start from: `thorn` (where Chrome lands), `moth`, `tendril`.

### Afterself (`afterself`)

Moving parts arrive late, in colour ghosts; still parts stay live. What
lags is whatever changes in the picture (motion), not a person cut-out.

- How late, in seconds: `afterself.depth`. Colours pulled apart in time:
  `afterself.prism`.
- The shape of the delay: `afterself.shape`. `afterself.flip on` makes the
  still parts lag instead.
- One layer over the picture: `afterself.layer` (`web`, `chrome`, `lines`).
  The mode lands on `web`: a few calm brackets follow the moving parts.
- Looks to start from: `tracking web`, `liquid chrome`, `roots`,
  `time tiles`.

### Sand (`sand`)

Sand on a ringing plate: a still body gathers sand, motion and sound ring
the plate into figures.

- How hard the plate rings: `sand.ring`. Grain size in pixels:
  `sand.grain`, 1 fine sand to 8 coarse gravel.
- `sand.plate` is `square` or `round`; `sand.paper on` is black sand on
  paper; `sand.fold` mirrors it.
- With `global.audio` on, the music's pitch picks the figure too.
- Looks to start from: `white sand`, `round plate`, `paper`.

### The glitch rack (`signal`, every mode)

`signal.mosh` works with the rack on or off: `tear` or `shatter` rips the
picture along the motion and it heals block by block once the performer
holds still. `signal.melt` is how far it drags, `signal.hold` the seconds
of stillness before it heals.

For everything else, `set signal.glitch on` first: the other `signal.*`
controls do nothing until it is on, and the reply tells you so.

- Colour bleed: `signal.chroma`. Torn scan lines: `signal.drift`.
- Crushed colour: `signal.crush` in whole bits.
- A dither over the picture: `signal.dither` (`off` keeps the rack without
  it). Dither mode owns dithering, so there the rack has no dither row and
  setting it is refused; use `dithergirl.algorithm`.

## Cues: a timeline that lands on time

A cue file is a JSON list. Each cue has `at` (seconds from the start) and
exactly one action.

```json
[
  {"at": 0,  "mode": "physarum"},
  {"at": 1,  "look": "veinwork"},
  {"at": 4,  "set":  {"physarum.gain": 1.8, "signal.glitch": true}},
  {"at": 6,  "ramp": {"physarum.exposure": 4.0}, "over": 12},
  {"at": 20, "do":   "physarum.burst", "note": "the drop"}
]
```

| Action | Value | Extra |
|---|---|---|
| `set` | an object of parameter ids to values | `glide`: seconds for the sliders |
| `ramp` | an object of slider ids to targets | `over`: seconds to get there (required) |
| `look` | a look name | |
| `mode` | a mode id or title | |
| `do` | a command name | |

`note` is free text. An object `{"title": "...", "cues": [...]}` works in
place of the bare list.

```bash
lighteater cue set.json --check    # every id, value, look and command checked
lighteater cue set.json            # play it
lighteater cue - < set.json        # or from standard input
lighteater cue --stop
```

A list with any problem is refused whole, and every problem is listed in one
pass, so it fails in rehearsal and not mid-show. The check follows the list:
it starts in the mode that is running, a `mode` cue or a `look` from another
mode moves it, and a parameter or command of a mode the list is not in at
that cue is a problem. Leave a second after a switch before the first cue
for the new mode, so the switch has landed. Switching `global.audio` on is a
problem wherever the microphone may not be opened.

A cue goes through the same doors as a live call: the flash budget, the slew
limit and the pilot rule. If a person takes over while cues play, the cues
that fire meanwhile are refused and the clock keeps running; they resume
landing after the hand-back. One list plays at a time: playing another
replaces the one in progress, and the reply says where it was cut
(`replaced a list at 3.3 s, 3 of 6 fired`). `lighteater watch` shows each cue
as it fires and what happened to it.

## Recipes: timelines that ship

A recipe is a cue list with a name and a sentence on what it does, written
for any length. `--over` is the whole length in seconds, from now to its
last move, so the same recipe is a thirty-second sting or a ten-minute
build.

```bash
lighteater recipes                           # name, mode, usual length, what it does
lighteater recipe minimal-to-dense --over 300   # five minutes, sparse to dense
lighteater recipe hit-on-the-drop --over 16     # the hit lands 16 s from now
lighteater recipe creepy --check             # rehearse it; play nothing
lighteater recipe calm-paper-ink --print     # the cue list it becomes
```

| Recipe | Mode | What it does |
|---|---|---|
| `minimal-to-dense` | physarum | a few dim canals grow into a bright, dense net |
| `creepy` | physarum | a pale mold slows and lingers while the picture loses sync |
| `calm-paper-ink` | physarum | black ink on white paper, folded, settling slowly |
| `hit-on-the-drop` | physarum | a crackling build that ends on a burst and a ripple |
| `ember-shoal` | particles | loose embers gather and swim as one shoal |
| `phosphor-coarsen` | dithergirl | green phosphor dots grow chunky, then drain to two tones |
| `bend-and-heal` | bender | the frame bends hard and splits, then eases back |
| `grow-a-chrome-creature` | chrome | silver metal grows spines and folds into an insect |
| `arrive-late` | afterself | moving parts arrive later, pour as chrome, then settle |
| `ring-the-plate` | sand | the plate rings into finer figures, then the sand gathers |

A recipe switches to its mode, switches the glitch rack off (a look leaves
the rack as it was), recalls its look and then plays its timeline. It is
played as a cue list, so everything in the section above holds: `watch` to
follow it, `cue --stop` to end it. Recipes are JSON files in
`docs/recipes/`; one of your own goes in `recipes/` in the user data folder,
or a folder named in `LIGHTEATER_RECIPES`, and wins on a name clash.

## Through MCP

`lighteater mcp` serves the running instrument as MCP tools over standard
input and output, for an agent that speaks MCP instead of using a shell. It
speaks MCP 2026-07-28 and answers the older `initialize` handshake too. It
always acts as the agent: it sends only the session token, so it cannot
hand back or act as the person.

```bash
lighteater mcp --print-config    # the .mcp.json entry for this install
```

| Tool | Does |
|---|---|
| `see` | the picture now, as an image, plus the status in words |
| `describe` | short by default; `mode` for one mode's controls; `find` to search |
| `set` | one parameter, with an optional `glide` in seconds |
| `look`, `mode`, `do` | recall a look, switch mode, run a command |
| `play_cues`, `check_cues`, `stop_cues` | a cue list, as in the section above |
| `recipes`, `play_recipe` | the recipes, and one played with `over` seconds |
| `watch` | a few seconds summed up: brightness, motion, what happened since the last watch |
| `sessions` | what is running and who is flying |

`set`, `look`, `mode` and `do` wait for the change to land, then say how
much the picture changed: `did not change`, `barely changed`, `changed a
little`, `clearly changed` or `changed a lot`, set against how much the
picture moves by itself. A refusal is an ordinary answer: what happened,
why, and what to do. The rules on this page hold the same way.

`docs/agent-kit/` has a Claude Code skill (`SKILL.md`) and the general
`.mcp.json` snippet.

## Under the command

- The control server listens on `127.0.0.1` only, on a random port, and needs
  a bearer token. Both are in a session file only this user can read;
  `lighteater sessions` lists the running instruments.
- The same surface is plain HTTP and JSON (`GET /describe`, `/status`, `/get`,
  `/snapshot.jpg`, `/change`, `/watch`; `POST /set`, `/do`, `/mode`, `/look`,
  `/cue`, `/handback`, `/stop`), described in `dtouch/server.py`. The command
  and the MCP server are the easy ways in. `GET /change?over=SECONDS` says
  how far the picture now is from then, 0 to 1, twice: `change` for where
  things are and `look_change` for its colours and grain, each beside how
  far the picture moves by itself over spans of that length just before.
  The words above come from those. On a picture that moves a lot by itself
  (Particles, most of all) a small change reads as `barely changed`, so
  look with `see`.
- Who is asking is the credential, not anything in the request. The session
  file's `token` is yours: every request that carries it is the agent. The
  person has a separate one (`person_token`), which `/handback` requires. A
  body that says `"actor": "human"` under your token is refused.
- `lighteater run` starts the server by default. `--no-control` leaves it off.
- `lighteater guide` prints this page. `lighteater doctor` checks the install. `lighteater run --smoke` draws a few
  frames of every mode with no window and no camera and exits 0 if all drew.
- Looks, state and recordings live in the user data folder
  (`~/Library/Application Support/LightEater` on macOS, `%APPDATA%\LightEater`
  on Windows, `$XDG_DATA_HOME/lighteater` on Linux). `LIGHTEATER_HOME` moves
  it.
