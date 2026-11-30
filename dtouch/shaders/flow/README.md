# flow shaders: shared with the browser

Flow and stillness: the shared input that tells a mode which way each part of
the picture is moving and how long each part of the performer has held still.
The single source of truth for the Python GPU host (`dtouch/flow_gl.py`,
moderngl, GL 3.3 core) and for any WebGL2 host that vendors this directory
verbatim. The numpy twin (`dtouch/flow.py`, `FlowField`) runs the same passes
for the modes that have no GL context; `tests/test_flow_gl.py` holds the two
together and `tests/test_flow.py` runs the behaviour checks on both.

It makes no picture. It publishes three textures, all 208x117, linear
filter, clamped at the edge:

| texture  | format | sampler    | what |
|----------|--------|------------|------|
| `flow`   | RG16F  | `u_flow`   | motion in uv per second: `r` to the right, `g` down the picture |
| `energy` | R16F   | `u_energy` | 0..1, a decaying map of where motion was |
| `charge` | R16F   | `u_charge` | 0..1, how long each part of the matte has held still |

A still scene gives exactly zero flow under sensor noise up to a stated
limit, so a consumer that moves pixels by flow does not move by itself:
noise fresh per pixel up to 3% (2% on a camera frame as small as the grid),
and noise shared by neighbouring pixels, as a denoised or compressed webcam
gives, up to 2% over 4x4 pixels and 1% over 8x8. Past that the frame moves
(`tests/test_flow.py` holds both sides). Exposure pumping, mains
flicker and a brightness step are not motion either, with or without part
of the picture clipped.

## Reading it from a shader

The host prepends `flow.glsl` to the consumer's fragment source (there is no
`#include`) and binds the three textures. On the desktop:

```python
frag = GLSL_VERSION_LINE + flow_include() + my_fragment_body
unit = flow.bind(program, first_unit)      # sets u_flow, u_energy, u_charge
```

```glsl
vec2 f = flowAt(uv);                 // uv per second
vec2 from = uv - f * u_dt;           // where this part was one frame ago
float s = flowSpeed(uv);             // grid texels per second
float e = flowEnergy(uv);            // 0..1
float c = flowCharge(uv);            // 0..1
```

**Space.** The unit works in the uv space of the picture it is given, and
its textures share it. `dtouch.flow_gl.FlowGL.step` uploads row 0 of the
camera frame at v = 0, so on the desktop +v is down the picture. A consumer
that draws with v up samples at `vec2(uv.x, 1.0 - uv.y)` and negates `f.y`.

## Files

| file         | pass |
|--------------|------|
| `flow.vert`  | the passes' full-screen triangle, attribute-less (`gl_VertexID`); `v_uv` 0..1 |
| `luma.frag`  | pass 0, texture hosts: the camera picture's Rec. 601 luma at 208x117, 4x4 taps per texel |
| `fit.frag`   | pass 0, texture hosts: the brightness fit (one gain, one lift) between the last luma plane and this one, into a 1x1 target, in two draws |
| `blur.frag`  | pass 1: one axis of a Gaussian blur of two planes at once, this frame's luma and the last frame's fitted to it; mirrored border; `u_box` reads the source through a 2x2 box (the wide scale) |
| `grad.frag`  | pass 2, per scale: Sobel gradient, the change between the two blurred planes, the evidence weight |
| `solve.frag` | pass 3, per scale: weighted least-squares flow over a 5x5 window, plus the window's evidence |
| `pick.frag`  | pass 4: one estimate per texel out of the two scales, how sure it is, and the fine scale's evidence; a 5-tap blur |
| `tensor.frag` | pass 5, only with a matte: the edges inside the matte and the flow of the ones that moved, summed onto the 52x29 fill grid, to two targets |
| `spread.frag` | pass 6, only with a matte, in two draws: the wide Gaussian over those sums (rows, then columns), and the fill solved per fill texel |
| `merge.frag` | pass 7: takes the fill inside the matte, mixes over time, floors; writes flow, energy and charge to three targets |
| `flow.glsl`  | the consumer include: the three samplers and `flowAt`, `flowSpeed`, `flowEnergy`, `flowCharge` |
| `flow.json`  | the constants, `dtouch.flow.TABLE` key for key, by `python -m dtouch.flow_looks` |

**Pass order**, ten draws a frame and thirteen with a matte: blur rows and
columns at 208x117; blur rows (through the 2x2 box) and columns at 104x58;
grad and solve at 208x117; grad and solve at 104x58; pick; with a matte,
tensor, then spread rows and columns, at 52x29; merge. This frame's luma
plane is kept for the next frame. On the first frame after a reset the last frame
is this frame, so the flow is zero.

**Inputs.** The luma plane at 208x117 in a float texture, held inside 0..1,
for this frame and the last (`u_src` and `u_prev` of the row blur); the
brightness fit in a 1x1 texture (`u_fit`: `r` the gain, `g` the lift); and
the matte (`u_mask`, sampled by uv, on where it is over one half). A host
with the camera on the CPU uploads the luma and writes the fit itself
(`FlowGL.step`, through `dtouch.flow.flow_luma` and `fit_brightness`); a host
with the camera in a texture draws them with `luma.frag` and `fit.frag`
(`FlowGL.step_texture`).

**The brightness fit.** Auto-exposure and mains flicker multiply the picture
and a lift adds to it; neither is motion. `fit.frag` finds the one gain and
lift that take the last luma plane to this one, over the texels (every
`fitStride`-th each way) that changed by less than `fitBand` and are under
`saturated` in both frames, so a mover or a blown-out window does not bend
it. The row blur then shows the last
frame at this frame's brightness, texel by texel: gain and lift, held inside
0..1 the way a sensor clips, and a saturated texel never darker than it was.
`grad.frag` takes the change against that. What the model cannot know is a
texel that was only just clipped, when the picture darkens.

**The fill.** Flow is solved where the picture changed, which on a flat
body (a plain shirt) is its edge only. With a matte (`u_fill` 1), each
texel inside it also gets the least-squares motion of the edges that moved
around it, gathered over a wide neighbourhood on the fill grid
(`tensor.frag`, `spread.frag`), and takes it as far as its own estimate is
unsure, by the share of the edge energy around it that moved (ramped over
`fillShare`). So a moving torso moves as one, a still body next to a mover
stays still because most of its own edges did not move, and a flat region
goes with the moving edges nearest it when they are most of the edges
around it. Charge collapses with the flow and with the evidence of change
itself (`evidenceStep`), so a body whose flow reads low still discharges.
With no matte (`u_fill` 0) the host skips passes 5 and 6, nothing is
filled and charge builds everywhere.

**The working range**, held by `tests/test_flow.py` on both hosts:

- Contrast and speed: a moving edge changes the picture by about a third of its
  contrast for each texel it moves in a frame, and that has to clear the
  deadband that keeps sensor noise out. Contrast (0..1) times fine texels a
  frame: from 0.3 up a body reads within 30% and discharges within 0.2 s;
  at 0.2 it is seen and reads up to half short; under 0.15 it is not seen
  and keeps charging.
- Speed: from half a fine texel to 10 a frame a mover reads within 20%;
  past 12 it reads short (a fifth short at 12, half at 16), still the
  right way.
- Reach: a mover moves and discharges a still body within about 10 texels
  of it (12 at 6 texels a frame), and leaves one further off alone. A flat
  still torso goes with an arm crossing it for about 15 texels around the
  arm. Two movers that close read each other (measured, no test holds it):
  two dots closing at 1 texel a frame each read about 1.6.

**Targets.** The working planes (luma, the fit, the blurred scales, grad,
solve, pick, the fill's sums) are float32 (`R32F` / `RG32F` / `RGBA32F`): the wide scale reads differences
of a few thousandths, which half floats round away. The three published
textures are half floats. All working reads are `texelFetch`, so nothing
needs float32 filtering.

## Uniforms

Every constant is a uniform the host sets from `flow.json`; the shaders carry
no tuning numbers of their own.

| pass | uniform | `flow.json` |
|------|---------|-------------|
| luma | `u_src`, `u_texel` (1 / 208, 1 / 117) | `size` |
| fit | `u_src`, `u_prev`, `u_stage` | |
| fit | `u_band`, `u_sat`, `u_gainLimit`, `u_stride`, `u_fitMin`, `u_fitFloor` | `fitBand`, `saturated`, `gainLimit`, `fitStride`, `fitMin`, `fitFloor` |
| blur | `u_src`, `u_prev`, `u_fit`, `u_raw`, `u_dir`, `u_box` | |
| blur | `u_sigma`, `u_radius`, `u_sat` | `blur` at `size`, `coarseBlur` at `coarse`; `saturated` |
| grad | `u_pair`, `u_deadband`, `u_sigma` | `deadband` and the `blur` sigma; the wide scale gets `deadband` times `coarseGain` and the `coarseBlur` sigma |
| solve | `u_grad`, `u_lambda`, `u_maxStep`, `u_window` | `lambda`, `maxStep`, `window`; the wide scale gets `lambda` times `coarseGain` squared, and `coarseMaxStep` |
| pick | `u_fine`, `u_coarse`, `u_select` | `select` |
| tensor | `u_grad`, `u_pick`, `u_mask`, `u_structure` | `structure`; its target is `fill` in size |
| spread | `u_src`, `u_more`, `u_stage` | |
| spread | `u_sigma`, `u_radius`, `u_fillShare`, `u_fillReg` | `fillBlur`, `fillShare`, `fillReg` |
| merge | `u_pick`, `u_fillFlow`, `u_prevFlow`, `u_prevEnergy`, `u_prevCharge`, `u_mask`, `u_fill`, `u_dt`, `u_lastDt` | |
| merge | `u_mix`, `u_floor` | `mix`, `speedFloor` |
| merge | `u_energyFull`, `u_energyDecay`, `u_refFps`, `u_energyFloor` | `energyFull`, `energyDecay`, `energyRefFps`, `energyFloor` |
| merge | `u_tau`, `u_collapse`, `u_evidenceStep` | `tau`, `collapse`, `evidenceStep` |

`u_dt` is this frame's time in seconds and `u_lastDt` the last frame's, both
held to `dt` in `flow.json` by the host (a frame time that is not a number
counts as the longest; `dtouch.flow.clamp_dt`). On the first frame after a
reset `u_lastDt` can be anything, since the last flow is zero.

## Rules

The physarum unit's (see `../physarum/README.md`): no `#version` and no
`precision` lines (each host prepends its own), the GLSL 3.30 and ES 3.00
intersection only, no integer `%`, `layout(location = 0)` on every fragment
output, `sampler2D` only. `tests/test_flow_gl.py` lints every file, compiles
every pass under `#version 330 core`, checks that this page lists every file
and that the host sets every declared uniform.

Changing a uniform name, a texture format or the shape of `flow.json` is an
API change for every host and every consumer; call it out in the PR.
