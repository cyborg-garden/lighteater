# chrome shaders: shared with the browser

Chrome pours the performer as liquid metal: a height field that exists only
inside the matte, ripples where they move, runs where they have been, and
settles into a chrome cast when they hold still. With Grow up, spines and
tendrils of metal reach out of it: they breathe and creep while the
performer holds still, lunge and sweep when they move, reach further the
longer they stay, and draw back once they leave. This directory is the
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
| `grow.frag` | the growth: spines and tendrils out of the body, once a frame while Grow is up. The host prepends `../flow/flow.glsl` |
| `fold.frag` | the growth joined to the metal, the mirror fold (off, 2, 4 ways, cross-faded) and the surface the shade lights |
| `shade.frag` | the chrome at the output size: normals, two light bands, a rim, the thin-film fringe, the void |
| `chrome.json` | the tables (`dtouch.chrome`): sim size, constants, metals, looks, by `python -m dtouch.chrome_looks` |

## Targets

| target | format | size | channels |
|--------|--------|------|----------|
| source | R16F | 480x270 | the body's height this frame, uploaded by the host |
| state | RGBA16F, ping-pong | 480x270 | height, wave, wave velocity, crease |
| signed distance | R16F | 240x135 | the distance to the body's rim in sim texels over `grow_sd_max`, negative inside, uploaded by the host |
| keep | R16F | 240x135 | 0 on small pieces of last frame's growth that float free of the body, 1 elsewhere, uploaded by the host |
| growth | RGBA16F, ping-pong | 480x270 | r the growth's height profile, 0..1 |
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
3. While Grow is up, `grow.frag` runs once. The host uploads the signed
   distance to the metal that has poured in (`dtouch.chrome.signed_distance`
   of `pour_step`'s estimate). Each texel within reach walks back along the
   growth's direction (out of the body, bent by a slow curl, a droop and
   the motion), stepping by the distance, until it lands on the rim. Spines
   root where the rim crosses the edges of a slowly drifting cell pattern;
   the texel is metal when it lands within the spine's half width of that
   crossing, measured along the rim and shifted unevenly by
   `grow_ragged`, so an edge lying along a straight rim grows a few points,
   not one wide flat-ended brick. The width narrows to a point at the
   spine's length and before the picture's edge, and a spine thinner than
   about 1.5 texels ends there instead of breaking into dashes. Each spine
   grows and draws back on its own slow cycle and breathes; recent motion
   (the flow's energy) lengthens it and wakes resting ones. The host reads
   last frame's growth back and uploads `keep`
   (`dtouch.chrome.loose_keep`): 0 on each piece over `grow_loose_level`
   smaller than `grow_loose_area` sim texels that touches no body, so
   rings and dashes fade out while the big outer shapes stay. The result
   changes at most `grow_rise_per_s` / `grow_fall_per_s` a second. With
   Grow at 0 the pass does not run and the metal is exactly as before.
4. `fold.frag` softens the growth over about three texels, joins it to
   the metal (a smooth union, so a spine
   meets the body in a fillet), unions that with its mirror about the seam
   (the matte's centroid, eased) with weights for off, 2 and 4 that fade
   over `fold_fade_s`, and writes surface = height + crease + wave.
5. `shade.frag` lights it at the output size and the host reads it back. The
   host keeps the lit pixels' mean near a target with a slow exposure gain.

## Uniforms

`height.frag`: `u_state`, `u_src`, `u_texel`, `u_dt`, `u_keep`, `u_rise`,
`u_slide`, `u_drag`, `u_c2`, `u_waveKeep`, `u_push`, `u_spring`,
`u_deadband`, `u_creaseR`, and the flow include's `u_flow`, `u_energy`,
`u_charge`.

`grow.frag`: `u_grow`, `u_sd`, `u_state`, `u_keep`, `u_texel`, `u_sdMax`,
`u_reach`, `u_surge`, `u_sprout`, `u_sweep`, `u_curl`, `u_droop`, `u_width`,
`u_rest`, `u_cell`, `u_breath`, `u_phase`, `u_crawl`, `u_rise`, `u_fall`,
`u_root`, `u_ragged`, and the flow include's `u_flow`, `u_energy`,
`u_charge` (this pass reads `flowAt` and `flowEnergy`).

`fold.frag`: `u_state`, `u_grow`, `u_growH`, `u_texel`, `u_seam`, `u_foldW`, `u_crease`,
`u_ripple`.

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
so even a body filling the frame stays dark on average. The growth
changes at a limited rate, so a spine fades in and draws back over a
quarter of a second or more and a fast dance cannot blink it. An empty
room stays black because there is no body: the signed distance is all
outside, so the growth has nowhere to root.
