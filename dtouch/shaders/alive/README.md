# alive shaders: shared with the browser

The "alive" fractal step: what H's third step (depth + fractal veins) carries
on both hosts, on top of the physarum unit's fractal veins, and the molten
calligraphy that draws it. The single source of truth for the Python GPU
engine (`dtouch/physarum_alive.py`, moderngl, GL 3.3 core) and for the WebGL2
page on cyborg-garden-site (`src/scripts/physarum/alive.js`), which vendors
this directory **verbatim** with `scripts/sync-lighteater.mjs` (unit `alive`).

The rules are the physarum unit's (see `../physarum/README.md`): no
`#version` and no `precision` lines (each host prepends its own), the GLSL
3.30 and ES 3.00 intersection only, no integer `%` on a value that could be
negative, `layout(location = 0)` on every fragment output.
`tests/test_alive_shared.py` lints every file, compiles every program under
`#version 330 core`, and holds the rest of this page.

| file | pass |
|------|------|
| `quad.vert` | the alive passes' full-screen triangle, attribute-less (`gl_VertexID`); `v_uv` 0..1 |
| `video.glsl` | camera sampling (`u_video`, `u_vidScale`, `u_vidOff`, `u_mirror`), prepended to `ink.frag` and `carve.frag` |
| `scene.frag` | scene grid (320 wide, the sim's aspect): fresh motion, the matte distance, the depth the veins wrap around, the motion's skirt |
| `update.frag` | the physarum unit's `update.frag` plus marked `alive+` / `alive-` blocks: hunting the fresh motion, contour steering |
| `life.frag` | grid: trail age and the deposit memory pruning reads |
| `blur.frag` | the physarum unit's `blur.frag` plus marked blocks: pruning |
| `events.frag` | blocks of `cell` px: connection events (a thread closing onto a vein) |
| `glow.frag` | grid: the light that runs along a thread when it connects |
| `pulse.frag` | quarter grid: distance along the veins from food, for the shuttle pulse |
| `compose.frag` | the physarum unit's `compose.frag` plus marked blocks: fronts, the pulse, the glow; writes RGBA (r whole, g veins, b accents) |
| `heads.vert`, `heads.frag` | exploring tips: GL_LINES tails and GL_POINTS heads, additive into r and b |
| `ink.frag` | the display pass: molten calligraphy (three stroke tiers, broad nib, chrome) over the palette, or over the camera |
| `pen.frag` | grid: the air pen's line (r ink, g its skirt), stamped through the fold, dried and eaten by the slime |
| `carve.frag` | the browser's display over the camera with the ink off; the desktop does not run it yet |
| `alive.json` | the tuning table, `dtouch.alive.ALIVE` key for key, by `python -m dtouch.alive_looks` |

**The copies.** `update.frag`, `blur.frag` and `compose.frag` here are the
physarum unit's files byte for byte once their marked blocks are dropped,
and every addition sits behind `u_alive` (0 runs the stock step). Change the
physarum file and the copy together; the test fails when they drift.

**Pass order** with the step on: scene, pen (while it has a line), update, deposit (stock), life, blur
H and V, events, glow, pulse x2, stats (stock), fractal tonemap (stock),
compose into the alive picture, heads, then the display (`ink.frag`). Flat
and depth-only never run any of it.

**Space.** `ink.frag` and `carve.frag` draw in canvas space and flip the
image-space textures once (`uv.y = 1 - v_uv.y`); a host that reads its
target back with row 0 at the top flips the readback (the desktop does).

**The landing** (`alive.json` `landing`): boot, a first entry and panic (0)
land on the safe look's fractal step in the ink, over this palette, with
the camera's picture hidden. Every other look still lands on depth with the
fractal off, as the physarum unit's `looks.json` says. A host that cannot
build or allocate the passes keeps that shared landing.

**Style options** (`ink.frag` `u_paper`, `u_fold`, `u_foldSide`,
`u_foldAngle`; `alive.json` `fold`): paper (black ink on white, one accent
colour) and a mirror fold of 2, 4 or 6. Both are off by default, and off is
the ink above pixel for pixel (tests/test_ink_style.py holds it against a
frozen copy). Keys K (paper) and Y (fold: off, 2, 4, 6) on both hosts; a
look carries them as `ink_paper` / `ink_fold` (looks.json `inkblot`, the
one look that lands on the fractal step, with the video background on), and
any other look or panic turns them off; the landing never sets them. The
fold's source half, quadrant or wedge follows the performer (the matte's
lit centroid) through `dtouch.alive.fold_side` / alive-core.js `foldSide`:
a hysteresis past the centre lines and a 2 s `hold`, so a side change is one
cut, never a flicker. A fold that just turned on snaps to the performer's
side (`fold_snap`), and only the axes a fold reads move or stamp the hold.
Fold 6 keeps the picture's own scale (a pixel inside the source wedge maps
to itself; past the frame it reads mirrored).

**Flash floor** (`alive.json` `style`; the owner's hard limit, 3 flashes a
second, WCAG 2.3.1): paper is a white frame, so `u_paper` is 0..1 and the
host fades it over `fade` (0.3 s); what the paper shows flips at most once
per `cooldown` (0.5 s) whatever asks (a key, a look, 0); and K, Y and, over
paper, blackout take one change per cooldown, held or spammed (the web also
ignores key repeats).

**The air pen** (`pen.frag`; `alive.json` `pen`; `dtouch.alive.pen_step`
for the stroke): the host turns each hand into one tapered segment a frame
(from where the pen was to where it is, radii in frame heights: slow is
fat, fast is a hairline, a pinch puts the pen down and lifts it, a lift
flicks out to a point) and passes up to four as `u_seg` / `u_segR`.
`pen.frag` stamps them through the ink's fold (every image of a pixel is
tested), so the fold shows the whole line whichever side is the source;
the ink dries off so a line is gone Dry seconds after it was written, and
a trail eats it (Feed). The update reads the line as food and its skirt as
a landing site (`u_penOn`, `u_pen`, `u_penFood`, `u_penLand`), and the ink
draws it as one more tier (`u_penOn`, `u_pen`): a clean margin round the
wet line (`u_penClear`), a glow in the molten pool (`u_penGlow`), and on
paper the line is the accent while it lives, deepening as it dries. With no pen and
no wet line the pass does not run and `u_penOn` is 0: the ink and the
update are the shipped ones, pixel for pixel (tests/test_air_sigil.py
holds them against frozen copies). A host without hands never sets it.

Browser impact: none today. `update.frag` and `ink.frag` gain the pen's
uniforms, and a host that never sets them reads `u_penOn` 0 (the shipped
pictures). The air looks that use the pen are desktop only: the physarum
unit's `looks.json` leaves them and their `pen*` keys out, so the page's
look keys and its autopilot are unchanged. A web port of the pen would run
`pen.frag` before the update and set those uniforms.
