# sand: tables shared with the browser

Sand, grains on a vibrating plate (`dtouch/sand.py`, the mode
`dtouch/modes/sand.py`). The desktop runs Sand in numpy, so this unit has no
shader: it carries the numbers. The WebGL2 page on cyborg-garden-site vendors
this directory **verbatim**, authors its own GPU passes, and holds them to
these files.

| file | what |
|------|------|
| `sand.json` | the constants the engine and the mode run on, and the blue noise |
| `sand_fixtures.json` | values the live functions give on fixed inputs; only the page's tests read it |

Both are written by `python -m dtouch.sand_looks`. Never edit them by hand:
`tests/test_sand_unit.py` fails when a file no longer matches the exporter.

## sand.json

- `sand.sand`: `SAND`, every tuned constant, with its comment in `sand.py`.
- `sand.pairs`, `sand.forms`: the square plate's ladder of figures, lowest
  first, and the sign that joins each figure's two cosine products.
- `sand.round`: the round plate's figure on each rung, `(n, k)`, with the
  k-th zero of J_n (`zero`) and the largest |J_n| inside the rim on the
  `radial` grid (`peak`). The page rebuilds `_radial` from these: J_n by the
  trapezoid rule on `radial.trapezoid` points, sampled `radial.samples`
  times over 0..`radial.max`, lifted by sqrt(r) past the rim.
- `sand.landing`, `baseH`, `shadeMax`, `canvasH`, `grainMax`, `slides`,
  `ladder`: the landing rung, the grid height the constants are tuned at,
  the brightest a lit grain gets, the grain canvas's limits, the pebble
  rows' slides and the ladder's ease and band.
- `mode`: the card (`title`, `key`, `blurb`, `accent` in RGB), the tints
  and paper colours (RGB), the looks (tint by name), the folds, the mattes
  and the matte size, the command keys, the person matte's steadying and
  the dim-room fallback.
- `blueNoise`: the static 64x64 tile as integers k (row 0 first); the
  value is k / 4096, exactly the float32 in `dtouch/assets/bluenoise64.npy`.

## sand_fixtures.json

Scalar rules (`substeps_for`, `canvas_size`, `pebble_amount`, `ink_top`,
`centroid`, `ladder_pos`, `sound_drive`, `sound_ring`, `paper_grain`), runs
of the stateful ones (`PitchRange`, `Ladder`, `FigureFade`, `paper_step`,
`Kick`), small figures on both plates and the
landing density, a four-substep flux run (`flux_faces`, `flux_apply`) and
`motion_drive`, on fields the docstrings of `flux_inputs` and
`drive_fields` in `dtouch/sand_looks.py` describe. Arrays are row-major,
row 0 at the top, float32 values in their shortest exact form.

## What the page cannot match

The render's pebble layout comes from numpy's random generator, and the
level step and the edges from OpenCV's resizes and filters. The page draws
its own layout from a hash and its own blurs, so those match in kind, not
pixel for pixel.
