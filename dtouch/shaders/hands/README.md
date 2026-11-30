# hands: shared with the browser

Where the performer's hands are and how tightly each one pinches, as two
uniforms and a few helper functions. `hands.glsl` is an include: the host
prepends it to a consumer's fragment shader. It is written for both hosts,
so it stays inside the intersection of GLSL 3.30 and GLSL ES 3.00 and
carries no `#version` and no `precision` line.

| file | what |
|------|------|
| `hands.glsl` | the two uniforms and the helpers below |
| `hands.json` | the constants a second host needs to publish the same hands |

## Uniforms

```glsl
uniform vec4 uHand[2];  // centre x, centre y, span, pinch
uniform vec2 uTip[10];  // hand * 5 + finger: thumb, index, middle, ring, pinky
```

- Hand 0 is the hand on the **left of the picture**, hand 1 the one on the
  right. With Mirror on, that is the performer's own left hand when they
  face the screen. A hand keeps its index while it is tracked, wherever it
  moves.
- `x`, `y` and the tips are uv with **x right, y down**, 0..1: the rows of
  the camera frame. A shader whose uv has y up passes
  `vec2(uv.x, 1.0 - uv.y)` to the helpers.
- `span` is the size of the hand's landmark box in **frame heights**. It is
  the on/off signal too: an absent hand has span 0 and sits at (-1, -1).
  A hand that tracking loses keeps its place while its span eases to zero
  over 0.5 s, and a new hand eases in over 0.1 s, so nothing pops.
- `pinch` is 0 (open) to 1 (thumb and index tips touching).

## Helpers

| function | returns |
|----------|---------|
| `handOn(i)` | 1.0 while hand `i` is there (tracked or easing out), else 0.0 |
| `handPos(i)` | palm centre, uv |
| `handSpan(i)` | span, frame heights |
| `handPinch(i)` | pinch, 0..1 |
| `handTip(i, finger)` | a fingertip, uv; finger 0 is the thumb |
| `handPinchPos(i)` | midway between thumb and index tips: where a pen would be |
| `handDist(uv, p, aspect)` | distance from `uv` to `p` in frame heights; `aspect` is width / height |
| `handDisc(uv, i, radius, aspect)` | soft disc on the palm, 1.0 at the centre, 0.0 at `radius` spans out |
| `handsDisc(uv, radius, aspect)` | both discs, the stronger one |

## Using it on the desktop

```python
from dtouch import hands

prog = ctx.program(vertex_shader=VERT,
                   fragment_shader=hands.fragment_source(BODY))  # BODY has no #version
...
hands.set_uniforms(prog, hands.of(self.host))    # once a frame, before the draw
```

`hands.fragment_source` puts the version line, this include and the body
together, each under its own `#line 1`. `hands.set_uniforms` writes both
arrays, skips one the shader never reads (the compiler drops it) and fits
one the compiler kept shorter (a shader that reads only `uHand[0]`). With
Hands off, or with no hands in view, both spans are 0 and `handOn`,
`handDisc` and `handsDisc` return 0, so a consumer needs no branch for
"no hands".

## Using it in the browser

Prepend `hands.glsl` after the ES header (`#version 300 es` and the
`precision` lines) and before the consumer's body, then upload
`uHand` with `uniform4fv` (8 floats) and `uTip` with `uniform2fv` (20
floats), in the layout above. `hands.json` holds the numbers that make a
browser tracker publish the same hands: the landmark indices, the tracker's
frame size and rate, the presence timings, the smoothing constants, the
pinch thresholds, the flat palm that facing is measured against, the fist
thresholds and the pinch-knob timings and guards (`dtouch/hands_knobs.py`).

`hands.json` is generated:

    python -m dtouch.hands_looks

`tests/test_hands_shared.py` fails when the file drifts from the Python
constants. Changing a uniform name, its layout or a key in the table is an
API change for the page and is called out in the PR.
