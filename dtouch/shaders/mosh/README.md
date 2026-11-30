# mosh shaders: shared with the browser

MOSH, the SIGNAL rack's tear that follows the performer: move and the
picture tears along your motion and stays torn; hold still and it comes back
block by block. Nobody moving means nothing moves. The single source of truth
for the Python host (`dtouch/rack_gl.py` `SignalRackGL`, moderngl, GL 3.3
core) and for the WebGL2 page on cyborg-garden-site, which vendors this
directory **verbatim**. The numpy backend and the per-frame plan are
`dtouch/mosh.py`.

The rules are the physarum unit's (see `../physarum/README.md`): no
`#version` and no `precision` lines (each host prepends its own), the GLSL
3.30 and ES 3.00 intersection only, no integer `%`, `layout(location = 0)` on
every fragment output. `tests/test_mosh.py` lints the file, compiles it under
`#version 330 core`, and holds the GPU pass to the numpy backend pixel for
pixel.

| file | what |
|------|------|
| `mosh.frag` | one MOSH frame at output size, one ping-pong step between two RGBA8 targets |
| `mosh.json` | the constants `RackMosh.plan()` runs on and fixtures for its scalar rules, by `python -m dtouch.mosh_looks` |

The pass draws a full-screen triangle and reads only `gl_FragCoord`, so any
host vertex shader serves (the desktop uses `../rack/fullscreen.vert`).

## The pass

Texel space throughout: row 0 is the image top, as uploaded. Per block, the
shared flow (`../flow/`, uv per second, y down) under the block's centre,
times the frame time and Melt, rounded to whole pixels, is its drag. Each
block takes the longest drag within `u_reach` blocks and drags the last
output along by it. The output's alpha holds each block's still ticks; a
block still for its threshold (Hold plus its own share of `spreadS`, in
ticks) shows the live picture again. A moving block shows the live picture
on the pixels whose bleed rank is under `u_bleed`. Every pixel is the live
picture or the torn one, never a blend, so a two-tone picture stays
two-tone.

| uniform | what | host value |
|---------|------|------------|
| `u_bent` | this frame's picture | the mode's output |
| `u_prev` | the last output; `a` is the block's still ticks / 255 | the other ping-pong target |
| `u_flow` | the shared flow, RG | the flow unit's published flow |
| `u_size`, `u_flowSize` | output and flow sizes | |
| `u_block` | block size in output pixels | `block_px(h, style)`: `h / rows`, rounded, at least `minBlock` |
| `u_reach` | blocks | the style's `reach` |
| `u_dt`, `u_melt` | frame time, and Melt times the style's `melt` | `clamp_dt(dt)`; Melt held to `melt` |
| `u_ticks` | whole timer ticks this frame closed | `tickHz` ticks a second, the fraction carried |
| `u_hold`, `u_spread`, `u_tickHz` | the heal threshold | Hold held to `hold`; `spreadS`; `tickHz` |
| `u_freeze`, `u_wipe` | the hand rules (a closed pinch, an open palm) | 0 and z 0 without hands |
| `u_bleed` | 0..256 | `bleed_weight(bleed, dt)` |
| `u_salt` | this frame's scatter of bleeding streaks | the plan's sequence number, 16 bits |
| `u_dash` | a streak's length | `h / dashRows`, rounded, at least 1 |
| `u_ragged`, `u_cell`, `u_smooth`, `u_blockBleed` | the soft tear | a block, `block / softCell`, 1, 1 when soft; else 0, 1, 0, 0 |

A fresh start (a new block size, or nothing torn yet) is one pass with
`u_wipe` covering the frame and `u_ticks` 0: every block shows the live
picture with a full timer. The frame's own pass runs on it.

## The camera side

The flow reads the camera cropped to the output's aspect (`cover_crop`), so
a block's drag is the motion under it. A frame whose brightness jumps (the
flow's fitted gain off 1 by more than `jump[0]` as a ratio, or its lift off 0
by more than `jump[1]`, between the raw luma planes) starts the flow again,
so a strobe is no motion. In a dim, flat room the flow reads the luma
stretched up from the eased 2nd percentile, toward a spread of `stretch[0]`,
by at most `stretch[1]`, and never so far that the eased noise passes
`stretchNoise`; under a gain of `stretchMin` the plane passes untouched. The
eases run over `stretchTauS`. `RackMosh.stretched` is the rule; the
`fixtures.stretch` run pins it on rule-built planes.

## Fixtures

`mosh.json` `fixtures` holds the plan's scalar rules on fixed inputs, so a
port is checked against this code: `blockPx`, `dash`, `softCell`,
`bleedWeight`, `bleedOffset`, `coverCrop` (`[w, h, aspect, x0, y0, cw, ch]`),
`ticks` (a run of frame times, `"inf"` an endless gap, and the whole ticks
each closes) and `stretch` (the gain, eased low, spread and noise after each
plane of `mosh_looks.stretch_plane`).
