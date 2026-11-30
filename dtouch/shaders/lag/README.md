# lag shaders: shared with the browser

Afterself (the mode once called Lag; its files keep the lag name): every pixel looks a different distance into the past. A still body is
live; whatever moves arrives late, dimmer and cooler the older it is.
The single source of truth for the Python host (`dtouch/lag_gl.py`,
moderngl, GL 3.3 core) and for a WebGL2 page, which would vendor this
directory verbatim. No page runs it yet.

The rules are the physarum unit's (see `../physarum/README.md`): no
`#version` and no `precision` lines (each host prepends its own), the GLSL
3.30 and ES 3.00 intersection only, no integer `%`, `layout(location = 0)`
on every fragment output. `tests/test_lag.py` lints every file, compiles the
programs under `#version 330 core`, and holds `lag.json` to its exporter.

It reads two other shared units, on the same context: the flow unit's
`energy` and `charge` (`../flow/`) and the frame history (`../history/`). It
reads hands (`../hands/`) when the host has them.

| file | what |
|------|------|
| `quad.vert` | every pass's full-screen triangle, attribute-less; `v_uv` 0..1 on texel centres |
| `fresh.frag` | fresh motion: energy times one minus charge, at the flow grid |
| `reduce.frag` | the most fresh motion per block: the cell grid (16 x 9) and the bands (1 x 18) |
| `blur.frag` | one axis of a Gaussian blur on red and green; across then down gives the smooth shape's trail and the layers' small picture |
| `delay.frag` | the delay map D one frame on (240 x 135, slices). Needs `../hands/hands.glsl` in front |
| `out.frag` | the picture at the output size; its alpha marks the late body. Needs `../history/history.glsl` in front |
| `luma.frag` | the picture small (`lumaW` x `lumaH`): red its luminance, green the late body; `blur.frag` smooths both |
| `drip.frag` | the chrome's drips one frame on, at the small picture's size (ping-pong, LINEAR): red the metal, green the metal times its age |
| `ink.frag` | the chrome and lines layers over the picture: liquid metal on the late body's rim, glints inside, the drips; contour lines on the late body |
| `lag.json` | `dtouch.lag.LAG`, the shapes and the looks, by `python -m dtouch.lag_looks` |

## Per frame

1. Push the camera into the history; step the flow unit on it.
2. `fresh.frag` into a flow-sized R16F target.
3. `reduce.frag` into the cell grid and into the bands (`u_blocks` = the
   target's size). `blur.frag` across, then down, into the trail.
4. Read the cell grid back. The motion floor is its `floorPercentile`
   (what the whole frame has, as when the camera moves); it is taken off
   every motion sample. Above it, `activity` is
   `smoothstep(activityLo, activityHi, the busiest cell)`, smoothed over
   `activityTau`.
5. `delay.frag` from last frame's D into this frame's (ping-pong, LINEAR).
6. `out.frag` with `u_probe` 1 into a `probeW` x `probeH` R16F target: the
   luminance the past adds at full share, per texel. Read it back; its
   mean sets `u_keep` (`dtouch.lag.keep_step`, the brightness budget).
7. `out.frag` at the output size with `u_probe` 0, sampling D with its
   linear filter, into an RGBA target: the alpha marks the late body.
8. With the lines or the chrome layer up: `luma.frag` from the picture
   into the small two-channel target, then `blur.frag` across and down.
   With the chrome up, `drip.frag` moves the drips one frame on (cleared
   while the chrome is off). `ink.frag` from the picture into a second
   output-size target, which is read back instead.
9. With the web or the lines layer up, the host tracks the moving parts
   and draws on the read-back frame: the lines' roots
   (`dtouch/lag_roots.py`) and the web (`dtouch/lag_web.py`). Both are
   Python and OpenCV, not part of this unit; a page would port them.

## The rules a host keeps

- **No motion, no delay.** Every shape's field is 0 on a still scene: the
  smooth, tiles and rows fields are gain times fresh motion above the
  floor (tiles and rows times each block's fixed share,
  `1 - blockSpread * hash`); Flip is multiplied by `activity`. D falls to 0 and the picture is the live
  camera plus the grain.
- **Time never cuts.** `u_slew` is `(rise, fall) / (1 + 2a)` slices a frame
  (`dtouch.lag.slew`), and the host moves `a` by at most `prismMax *
  prismSlew` a frame (`dtouch.lag.step_prism`). Red's age `D * (1 + 2a)`
  then moves under one slice a frame, which is the history unit's rule.
- **Ages take the phase off.** Each channel's age is its delay in slices
  minus the history's `phase` (the history README's `age = seconds /
  slice_s - phase`), so a held delay plays the past on every frame instead
  of stepping on each write.
- **No flash of its own.** The past may move the frame's mean luminance
  off the live camera's by at most `budget`, and that offset moves by at
  most `budget` a frame: `u_keep` is the largest share of the past that
  keeps both, and it returns to 1 over `keepReturn` seconds. A delay that
  falls replays the past faster, and a strobing room replayed faster (or
  out of step across the frame) would flash; the budget cuts the past back
  there instead.
- **One moment, mostly.** Between two stored slices the past blends only
  where the age's fraction is within `sliceEdge` of a half, so a fast limb
  shows one moment, not two see-through copies.
- **Detail back on the still room.** Lag reads the `sharp` history tier
  (`historyTier`, 960 x 540 slices). Where the past matches the newest
  slice within `sameLo` in every channel (fading out by `sameHi`), the room
  has not changed over the delay, and the live frame minus the newest
  slice (the fine detail the history drops) is added back to the past. A
  late limb keeps the tier's detail only.
- **The age grade.** After the budget, a part `gradeFull` slices back or
  more is mixed `grade` of the way toward its own luminance times
  `gradeTint`, less for younger parts. It follows D alone, so it changes
  as slowly as D does; with Flip the still room turns dim and cool while
  the performer stays in full colour.
- **The layers.** Lines, web and chrome each have a strength that eases
  toward its switch over `layerTau`, and is 0 at Depth 0. The mode turns
  on at most one (its Layer cycle), so a step eases one out as the next
  eases in. A layer at 0 costs nothing and leaves the picture as it was.
- **The late body.** out.frag's alpha is how far the past that shows is
  from now (`apart`), times the past's share and `u_keep`: 0 on the
  unchanged room inside the lag, and 0 everywhere when the budget cuts
  the past. Small and blurred, it is on from `cover[0]`, fully by
  `cover[1]`. The chrome draws only there and in its drips: fully on the
  rim, where the mark still climbs by `chromeCore` a small texel, and only
  its glints (`chromeInner`) inside, so the late body reads through.
- **Drips dry.** Metal is laid down only on the late body's lower edges,
  so a still room never drips. A drip falls, slows and stops by
  `dripAge[0]` and has dried by `dripAge[1]`. From half of `dripAge[0]` on
  it trades metal with the texels beside it at `dripPool` (texels squared a
  second), and a dry texel that takes metal takes its age too, so the slow
  tip widens into a bead a few texels across. A trace under 0.004 is
  dropped. Switching the chrome off clears them.
- **Chrome keeps the light.** The metal's brightness is scaled
  `chromeKeepLight` of the way toward the late body's own blurred
  luminance over `chromeMean`, so pouring it in barely moves the frame's
  mean, and it fades in and out with its layer over `layerTau`.
- **Lines stay on the body.** The contour lines show only on the late
  body (`cover`), so the unchanged room inside the lag carries none, and a
  still room has no late body, so no lines.
- **Camera uv.** The flow fields, the history and hands are in the camera
  picture's uv (x right, y down the rows). D and the output are in output
  uv; `u_crop` maps one to the other, cover-fit (`dtouch.lag.cover_crop`).

## Uniforms

`delay.frag`: `u_prev`, `u_trail`, `u_cells`, `u_rows` (samplers), `u_crop`
(vec4), `u_floor` (the motion floor), `u_spread` (blockSpread), `u_shape` (0 smooth, 1 tiles, 2 rows), `u_flip` (0 or 1),
`u_activity`, `u_aspect` (camera w / h), `u_gain`
(smoothGain, cellGain, rowGain), `u_depth`
(slices), `u_slew` (rise, fall), `u_handRadius`, and the hands include's
`uHand`, `uTip`.

`out.frag`: `u_cam`, `u_delay` (samplers), `u_crop`, `u_prism` (a),
`u_liveBelow`, `u_grain`, `u_seed`, `u_phase` (the history's phase),
`u_keep` (0..1), `u_probe` (0 or 1), `u_sliceEdge`, `u_same` (sameLo,
sameHi), `u_grade` (gradeTint, grade), `u_gradeFull`, `u_apart`, and the
history include's
`u_hist`, `u_histGrid`, `u_histTile`, `u_histHead`.

`luma.frag`: `u_pic` (the picture, LINEAR), `u_quarter` (a quarter of the
target's texel, in uv).

`drip.frag`: `u_prev`, `u_luma` (samplers), `u_cover`, `u_dt` (s, at most
0.1), `u_fall` (dripFall), `u_age` (dripAge), `u_rate` (dripRate),
`u_runners` (dripRunners), `u_pool` (dripPool), `u_level` (the chrome
layer's strength).

`ink.frag`: `u_pic`, `u_luma`, `u_drip` (samplers), `u_chrome` (the chrome
layer's strength), `u_cover`, `u_metal` (chromeDome, chromeRelief,
chromeSlope), `u_core` (chromeCore), `u_inner` (chromeInner), `u_dripLift`,
`u_dripShow`, `u_contrast` (chromeContrast),
`u_tint`, `u_filmA`, `u_filmB`, `u_drift` (the light's drift, cycles),
`u_keepLight` (chromeKeepLight, chromeMean), `u_level` (the lines layer's
strength), `u_lift`, `u_contours`, `u_phase` (the contours' drift),
`u_ink` (contourInk), `u_pale`, `u_dark`, `u_switch` (inkSwitch).
