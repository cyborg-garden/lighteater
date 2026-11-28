---
name: lighteater
description: Drive LightEater, a live video instrument, through its MCP tools (see, describe, set, look, mode, do, cues, recipes, watch). Use when someone asks you to play, change, rehearse or look at LightEater visuals, build a set, or hit a moment on time.
---

# Playing LightEater

LightEater turns a camera or a video file into a moving picture, shaped by
about eighty parameters. The `lighteater` MCP tools drive one that is
already running. You always act as the agent; the person at the window
always wins.

The full guide is `docs/AGENT.md` in the LightEater checkout
(`lighteater guide` prints it). This page is the short version and never
disagrees with it.

## When to use it

- Someone asks you to change the picture, try a look, or make it calmer,
  darker, denser, creepier.
- Someone wants a build, a set or a hit on a beat: use a recipe or a cue
  list, never a run of live calls.
- You need to see what the instrument is putting out.

## The 60-second loop

1. `sessions`: is one running, and who is flying? If none is, start one
   from a shell with no window and no camera:
   `lighteater run --headless --source synthetic --mode physarum &`
2. `see`: look at the picture before you decide anything.
3. `describe` with `find` (bright, trail, colour) or a `mode` to find the
   one control you need. `recipes` lists ready-made timelines.
4. Change one thing: `set` (with a `glide` of a few seconds), `look`,
   `mode` or `do`. The reply says whether it applied and how much the
   picture changed, in words.
5. `see` again. Did it do what you meant? Then the next move.

For anything timed, `play_recipe` (with `over` in seconds) or
`check_cues` then `play_cues`, and `watch` to follow it.

## Rules

- **A person wins.** When a person touches the controls your changes come
  back refused with "a person is flying". Wait and watch. Tell them you are
  ready and that they hand back with the T key or `lighteater handback`.
  Never hand back for them, and never set `LIGHTEATER_AS_PERSON` on a
  session someone else is running.
- **Never open the camera or the microphone unasked.** Start sessions with
  `--source synthetic` or `--source FILE`. Sound react is a person's to turn
  on.
- **The flash floor holds.** The output is held to three flashes a second.
  Full-frame changes (a look, a mode, a switch) land one per half second
  and sliders take two seconds to cross their range. Do not try to strobe.
  Slow moves and glides read better anyway.
- **Leave what is not yours.** Output size, quitting and saving looks are a
  person's. A refusal says so; do not work around it.
- Stop a session you started (`lighteater stop --session PID`); leave other
  people's running.

## Install

Put the server in your MCP config. `lighteater mcp --print-config` prints
the exact entry for this install (its Python and, for a checkout, its
folder); `docs/agent-kit/mcp.json` is the general shape:

```json
{"mcpServers": {"lighteater": {"command": "python3",
                               "args": ["-m", "dtouch", "mcp"]}}}
```

Copy this file to `.claude/skills/lighteater/SKILL.md` in the project (or
`~/.claude/skills/lighteater/SKILL.md`) so Claude Code finds it.
