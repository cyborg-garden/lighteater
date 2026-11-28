# chrome shaders: shared with the browser

Chrome pours the performer as liquid metal: a height field that exists only
inside the matte, ripples where they move, runs where they have been, and
settles into a chrome cast when they hold still. This directory is the
single source of truth for the Python host (`dtouch/chrome_gl.py`, moderngl,
GL 3.3 core) and for a WebGL2 page that vendors it **verbatim**.

The rules are the physarum unit's (see `../physarum/README.md`): no
`#version` and no `precision` lines (each host prepends its own), the GLSL
3.30 and ES 3.00 intersection only, no integer `%`, `layout(location = 0)` on
every fragment output, plain `sampler2D` only. `tests/test_chrome.py` lints
every file and runs the passes.

| file | what |
|------|------|
| `quad.vert` | the full-screen triangle every pass draws, attribute-less; `v_uv` 0..1, y down the picture |
| `height.frag` | one sim step: pour, run, ripple, crease. The host prepends `../flow/flow.glsl` |
| `fold.frag` | the mirror fold (off, 2, 4 ways, cross-faded) and the surface the shade lights |
| `shade.frag` | the chrome at the output size: normals, two light bands, a rim, the thin-film fringe, the void |
| `chrome.json` | the tables (`dtouch.chrome`): sim size, constants, metals, looks, by `python -m dtouch.chrome_looks` |

## Targets

| target | format | size | channels |
|--------|--------|------|----------|
| source | R16F | 480x270 | the body's height this frame, uploaded by the host |
| state | RGBA16F, ping-pong | 480x270 | height, wave, wave velocity, crease |
| surface | RGBA16F | 480x270 | r the lit surface, g the folded metal height |
| output | RGBA8 | output size | the picture |

All filter linearly and clamp at the edge. Half floats filter on every
WebGL2 host; rendering into them needs `EXT_color_buffer_float`, which the
flow unit (float targets) needs too.

## A frame

1. The host computes the body source on the CPU (`dtouch.chrome.body_source`:
   the matte, a wide blur of it so limbs come up round, and the blurred luma;
   then eased over 50 ms) and uploads it, and steps the flow unit.
2. `height.frag` runs once per sim step (`substeps`: about 90 a second).
   Metal rises toward the source at most `u_rise` a step: `rise_per_s`, or
   slower while a big body pours in at once (the host keeps an estimate of
   the metal that has arrived, `dtouch.chrome.pour_step`). It runs down its
   own slope and back along the flow, and what is off the body fades by
   `keep`. Motion
   faster than `wave_deadband` pushes a damped wave down; a spring levels it.
3. `fold.frag` unions the state with its mirror about the seam (the matte's
   centroid, eased) with weights for off, 2 and 4 that fade over
   `fold_fade_s`, and writes surface = height + crease + wave.
4. `shade.frag` lights it at the output size and the host reads it back. The
   host keeps the lit pixels' mean near a target with a slow exposure gain.

## Uniforms

`height.frag`: `u_state`, `u_src`, `u_texel`, `u_dt`, `u_keep`, `u_rise`,
`u_slide`, `u_drag`, `u_c2`, `u_waveKeep`, `u_push`, `u_spring`,
`u_deadband`, `u_creaseR`, and the flow include's `u_flow`, `u_energy`,
`u_charge`.

`fold.frag`: `u_state`, `u_seam`, `u_foldW`, `u_crease`, `u_ripple`.

`shade.frag`: `u_surf`, `u_texel`, `u_relief`, `u_void`, `u_voidSoft`,
`u_sheen`, `u_tint`, `u_filmA`, `u_filmB`, `u_rainbow`, `u_room`, `u_drift`,
`u_film`, `u_expo`.

Changing a uniform name, a target's layout or the JSON's shape is an API
change for the page.

## Flash

Nothing here can cut: a body stepping in pours in over a quarter to half a
second, slower the more of the frame it fills, and it is level while it
rises, so the oil-slick edge (which needs the metal to fall away) only rings
its silhouette; a fold change fades over `fold_fade_s`, the light and film
drift at a few hundredths of a cycle a second, and the exposure gain moves
with a 1.6 s time constant. Interior metal facing the viewer is near black,
so even a body filling the frame stays dark on average.
