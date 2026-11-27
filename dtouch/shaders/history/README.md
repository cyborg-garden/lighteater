# history shaders: shared with the browser

Frame history: the last couple of seconds of a texture (the camera, or a
mode's own output) kept on the GPU, so a shader can show a different moment
in each pixel. The single source of truth for the Python host
(`dtouch/history_gl.py`, moderngl, GL 3.3 core) and for the WebGL2 page on
cyborg-garden-site, which vendors this directory **verbatim**.

The rules are the physarum unit's (see `../physarum/README.md`): no
`#version` and no `precision` lines (each host prepends its own), the GLSL
3.30 and ES 3.00 intersection only, no integer `%`, `layout(location = 0)` on
every fragment output. The atlas is a plain `sampler2D`. `tests/test_history.py`
lints every file, compiles the programs under `#version 330 core`, and holds
the rest of this page.

| file | what |
|------|------|
| `history.glsl` | the reader: the four uniforms, `histSlice(uv, k)` and `hist(uv, age)`. The host prepends it to any fragment shader that reads history |
| `quad.vert` | the write's full-screen triangle, attribute-less (`gl_VertexID`); `v_uv` 0..1 |
| `write.frag` | the write: one frame into one tile, drawn through that tile's viewport |
| `history.json` | the atlas layout per tier, `dtouch.history.HISTORY` plus the derived sizes, by `python -m dtouch.history_looks` |

## The atlas

One RGBA8 texture, LINEAR filtered, clamped, no mip chain. It is a grid of
`cols` x `rows` tiles, each `tile_w` x `tile_h` texels, numbered row-major
from the texture origin. Each tile holds one **slice**: one stored frame.

| tier | tiles | tile | atlas | memory | stride | frames held |
|------|-------|------|-------|--------|--------|-------------|
| `full` | 8 x 4 | 480 x 270 | 3840 x 1080 | 16,588,800 B | 2 | 64 |
| `low` | 4 x 4 | 320 x 180 | 1280 x 720 | 3,686,400 B | 4 | 64 |

`stride` is frames per slice: the host writes every stride-th frame. Both
tiers hold 64 frames (2.13 s at 30 frames a second), so a delay in seconds
means the same on either; `low` holds half the slices at two thirds the
width and height, for 22% of the memory.

## Writing

`head` is the tile the next write lands in. On a write frame the host sets
the viewport to tile `head`, draws `quad.vert` + `write.frag` with `u_src`
bound, then sets `head = (head + 1) mod slices`. The very first write goes
into every tile, so no age ever reads a tile nobody wrote.

`write.frag` uniforms: `u_src` (the frame; sampled with `v_uv`, so the tile
keeps the source's orientation), `u_taps` (vec2: the bilinear taps averaged
on each axis, whole numbers 1 to 4) and `u_tapStep` (vec2: the uv between
neighbouring taps). The host sets both per axis, from `src`, the source's
length in texels, and `tile`, the tile's:

- `src <= tile`: `taps = 1`, `step = 0`. A tile-sized source is stored byte
  for byte.
- otherwise: `taps = min(max(ceil(src / (2 x tile)), 2), 4)` and
  `step = 1 / (taps x tile)`.

Each stored texel is then the plain mean of the source texels under it when
the source is 2, 4, 6 or 8 times the tile. At a ratio between those the
weights are uneven. Past 8 times the tile, four taps no longer reach every
source texel and fine detail aliases. `dtouch.history.write_taps` is the
desktop's copy of this rule.

## Reading

Prepend `history.glsl` to the fragment shader and call:

- `vec4 hist(vec2 uv, float age)`: the frame `age` slices ago at `uv`. Age 0
  is the newest slice; a fractional age is `mix()` of the slice either side
  by the fraction; an age outside `0 .. slices - 1`, an infinite one
  included, stays on the nearest end. What a NaN age returns is the GPU's
  choice.
- `vec4 histSlice(vec2 uv, float k)`: one slice. `k` is held inside
  `0 .. slices - 1` and rounded to the nearest whole number, a half going to
  the older slice.

`uv` is the uv the written texture was sampled with, 0..1; outside that it
clamps to the edge of the frame. Inside a tile the lookup stays half a texel
from the border, so a bilinear tap never reaches the neighbouring tile.

Uniforms the host sets: `u_hist` (the atlas), `u_histGrid` (vec2: `cols`,
`rows`), `u_histTile` (vec2: `tile_w`, `tile_h`), `u_histHead` (float:
`head`, a whole number).

A consumer that wants a delay in seconds divides by the seconds one slice is
worth (`stride` x the frame time; `HistoryRing.slice_s` on the desktop).

**Rule for consumers:** the age of a pixel changes by at most one slice per
frame, so time never cuts.

Changing a uniform name, the tile numbering, or the table's shape here is an
API change for the browser page: say so in the PR.
