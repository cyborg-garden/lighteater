# The control page, and how to write a skin

The controls can live in a browser tab while the output window shows only
the picture. The page is a client of the control server, like the
`lighteater` command (docs/AGENT.md), and it acts as the person at the desk,
so opening it needs a terminal or `LIGHTEATER_AS_PERSON=1`.

    lighteater run --gui              start the instrument and open the page
    lighteater gui                    open the page for a running instrument
    lighteater gui --skin NAME        open with this skin, and remember it
    lighteater gui --list             the skins (* marks the chosen one)
    lighteater gui --print-url        a one-time link, for a browser you pick

The installed app opens the page by itself when it is opened with a double
click: that launch is the person's own. The skin is Stage, the performance
face, until another one is chosen with `--skin`.

## Addresses

| Address | What it is |
| --- | --- |
| `/gui/enter?n=NONCE` | signs a browser in, once, then sends it to `/gui/` |
| `/gui/` | sends the browser on to the chosen skin (Stage until another is chosen) |
| `/gui/skins/<name>/` | a skin: `dtouch/gui_static/skins/<name>/index.html` |
| `/gui/skins/` | the skin switcher |
| `/gui/skins.json` | the skins, and which one is chosen |
| `/gui/shared/le.js` | the client library |
| `/gui/shared/fonts/fonts.css` | two bundled typefaces |

The page also calls the routes in docs/AGENT.md (`/describe`, `/watch`...).

## A skin is a folder

    dtouch/gui_static/skins/<name>/
        index.html     required
        skin.json      optional: {"title": "...", "about": "one line"}
        *.js *.css     anything else the page loads, beside it

The name is lower case letters, digits, `-` and `_`. The choice of skin is
kept in `gui.json` in the user data folder. Start from a copy of
`skins/plain/`: it draws every mode, look, control and command, with no
styling, and its script is short enough to read.

## The rules a page lives under

Every file under `/gui/` goes out with a Content-Security-Policy that
allows this origin and nothing else. In practice:

- Scripts are files (`<script type="module" src="skin.js">`): no inline
  script, no `onclick=`, no `eval`.
- Styles are files: no `<style>` block, no `style=` in the HTML. Setting
  `node.style.x` from script is fine.
- Fonts and images come from this folder or `/gui/shared/`; a remote one
  is refused by the browser. The page cannot be put in a frame.
- Served types: html, js, mjs, css, json, txt, svg, png, jpg, webp, gif,
  ico, woff2, woff. No dot file is served and no folder is listed.
  `tests/test_gui.py` checks shipped pages for inline code and remote URLs.

## le.js

    import { connect } from '/gui/shared/le.js';
    const le = await connect();                // never throws; see le.link

| Call | What it does |
| --- | --- |
| `le.on(type, fn)` | `status`, `event`, `values`, `describe`, `reply`, `link`; returns an off switch |
| `le.describe({fresh})` | modes, parameters, commands, looks |
| `le.status()`, `le.get(id)` | one reading; with no id, every value of the mode |
| `le.set(id, value, {glide})` | set a control; `glide` is seconds to slide |
| `le.do(name)` | run a command (`le.controls().commands`) |
| `le.mode(id)`, `le.look(name)` | switch mode, recall a look |
| `le.handback()`, `le.stop()` | hand the controls to the agent; end the instrument |
| `le.cue(list, {check})`, `le.cueStop()` | play or check a cue list |
| `le.preview(img, {fps, width})` | keep an image showing the live picture |
| `le.controls({mode})` | what to draw, grouped and labelled (below) |
| `le.lookThumb(mode, look)` | a look's still, or null |
| `le.skins()`, `le.useSkin(name)` | list skins, choose one |

Writes resolve with the reply and never throw. `reply.result` is
`applied`, `gliding`, `deferred` or `refused`; show `reply.message`. A set
overtaken by a later one to the same id resolves `superseded`.

`le.link` is `connecting`, `live`, `offline` (it retries by itself),
`signed-out` (run `lighteater gui` again) or `stopped`. `le.values` and
`le.visible` hold the live state; `le.state` holds the last status, with
`pilot` (`human`, `auto` or `agent`), `look`, `recording`, `blackout`,
`flash_limiter` and `waiting_changes`.

`le.controls()` returns:

- `mode`, `modes` (`{id, title, about, active}`), `looks` (`{name,
  builtin, active, glitch, thumb}`; `glitch`: the look turns the shared
  glitch rack on), `byId` (every control by id).
- `heroes`: the three to five controls that matter most in this mode.
- `groups`: `{id, title, controls}`: the mode's sections, Signal, Output.
- `transport`: `record`, `blackout`, `autopilot`, to draw as switches.
- `commands`, `shell`: `{name, label, key, scene, personOnly}`.

A control is `{id, type, label, tip, value, text, min, max, step,
decimals, options, visible, hero, needs, needsLabel, locked}`. `type` is
`slider`, `toggle` or `cycle`. Hide a control while `visible` is false:
it does nothing until the one it `needs` is on. The helpers work with no
connection too: `groupControls(surface, opts)`, `humanLabel`, `formatValue`.

## Hints and stills

The instrument's description has no hero flag, so the heroes per mode
live in `dtouch/gui_static/shared/hints.json`, with plainer labels and
option names; `tests/test_gui_static.py` checks every id in it. A mode
missing from it gets its first three sliders. Stills of the built-in looks
(`shared/thumbs/`, mapped by `index.json`) are drawn headless from a
drawn scene by `python scripts/make_look_thumbs.py`. Run it when a
built-in look changes; `--check` says what is missing.

## Checking a skin

    uv run --no-project --with playwright python scripts/gui_check.py --skin NAME

It runs a headless instrument on the synthetic source and a headless
Chromium, and proves every control is on the page, the controls change the
picture, and another origin cannot ride the sign-in. It finds controls by
the plain skin's markers (`data-mode`, `data-look`, `data-id`,
`data-command` and the ids in `skins/plain/index.html`).
