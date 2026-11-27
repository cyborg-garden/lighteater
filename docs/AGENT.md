# Driving LightEater as an agent

This page is for a coding agent with a shell. LightEater is a live video
instrument: a camera (or a file) goes in, a picture comes out, and about
eighty parameters shape it. You drive it with one command, `lighteater`, and
you can see what you made.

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
index. A wrong id or option is refused with the nearest ones.

## The rules

**A person wins.** When someone touches a scene control (a look key, a
slider, a mode pick), you are paused: your changes are refused with
`a person is flying` until they hand back. They hand back with the `T` key in
the window, or by running `lighteater handback`. Do not run `handback`
yourself. Check `lighteater status`: `pilot` is `human`, `auto` or `agent`,
and you may write only when it says `agent`. While paused, wait and watch;
tell the person you are ready and how to hand back.

The autopilot is a pilot too. While `global.autopilot` is on, turn it off
before you set anything else.

**The flash floor.** The output is limited to three flashes a second
(WCAG 2.3.1). It is measured on the frame that leaves and it cannot be turned
off. Two things follow from it:

- Full-frame changes (a look, a mode, a palette, any toggle) land at most one
  per half second. Ask for several and they queue; the reply tells you when
  yours lands.
- Sliders move no faster than their whole range in two seconds. A bigger jump
  becomes a glide and the reply says how long.

So do not try to strobe, and do not swing a slider back and forth quickly: it
will be slowed, and if the picture still flashes the output is held. Slow
moves read better anyway.

**Never open the camera unasked.** Launching with a camera needs a person: an
interactive terminal, or `LIGHTEATER_ALLOW_CAMERA=1` set because the owner
said yes. `LIGHTEATER_ALLOW_CAMERA=0` is a hard no that nothing overrides.
From an agent's shell a camera launch is refused with a message. Use
`--source synthetic` or `--source FILE`. The microphone follows the same rule
(`LIGHTEATER_ALLOW_MIC`): you cannot turn on `global.audio`.

**You are slow and the picture is fast.** A reply from you takes seconds; the
loop runs thirty times a second. Anything that must land on time goes in a
cue list (below), not in a live call.

**Black is always allowed.** `lighteater set global.blackout on` cuts the
output to black at once. Prefer it to `do output.blackout`, which is a toggle
and cannot tell you which way it went.

**Do not change what is not yours.** Output size (`global.res`) is locked.
Quitting, saving looks and the hand-back key are a person's. `describe` marks
these `[not for agents]` or `[locked]`.

## Recipes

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
- Looks to start from: `newsprint`, `phosphor`, `ascii`.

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
  draws it on white paper and `physarum.ink_fold 4` mirrors it. The `inkblot`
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

### The glitch rack (`signal`, every mode)

`set signal.glitch on` first: every other `signal.*` control does nothing
until it is on, and the reply tells you so.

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

A list with any problem is refused whole, and every problem is listed, so it
fails in rehearsal and not mid-show. A cue goes through the same doors as a
live call: the flash budget, the slew limit and the pilot rule. If a person
takes over while cues play, the cues that fire meanwhile are refused and the
clock keeps running; they resume landing after the hand-back. `lighteater
watch` shows each cue as it fires and what happened to it.

## Under the command

- The control server listens on `127.0.0.1` only, on a random port, and needs
  a bearer token. Both are in a session file only this user can read;
  `lighteater sessions` lists the running instruments.
- The same surface is plain HTTP and JSON (`GET /describe`, `/status`, `/get`,
  `/snapshot.jpg`, `/watch`; `POST /set`, `/do`, `/mode`, `/look`, `/cue`,
  `/handback`, `/stop`), described in `dtouch/server.py`. The command is the
  easy way in.
- `lighteater run` starts the server by default. `--no-control` leaves it off.
- `lighteater doctor` checks the install. `lighteater run --smoke` draws a few
  frames of every mode with no window and no camera and exits 0 if all drew.
- Looks, state and recordings live in the user data folder
  (`~/Library/Application Support/LightEater` on macOS, `%APPDATA%\LightEater`
  on Windows, `$XDG_DATA_HOME/lighteater` on Linux). `LIGHTEATER_HOME` moves
  it.
