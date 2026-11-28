// browser-shared: dtouch/shaders/lag (README there).
// The picture: each pixel shows the camera as it was D slices ago, red a
// little further back than green and green than blue, so whatever moved
// fans into colour ghosts. Where D is under u_liveBelow the live frame
// shows, sharp and current. The past is stored smaller than the camera, so
// where a part of the room has not changed over its delay, the live frame's
// fine detail is put back on it; a late limb is softer than a live one.
// Between two stored slices the past blends only near the middle
// (u_sliceEdge), so a fast limb shows one moment, not two see-through ones.
// u_keep (the brightness budget) is the share of the past that shows. The
// older a part, the more it turns to a dim, cool monochrome (u_grade). A
// light grain covers both, so the softer history does not read as a seam.
// With u_marks up, the late copies of a body are drawn as an engraving
// (marks()), before the grade. With u_probe at 1 the pass writes, instead,
// the luminance the past (marks included) adds at full share: the host draws it small and takes
// its mean for the budget. The host prepends history.glsl (hist).
in vec2 v_uv;
layout(location = 0) out vec4 o;
uniform sampler2D u_cam;      // the live camera, RGB
uniform sampler2D u_delay;    // D, slices, linear filtered (output uv)
uniform vec4 u_crop;          // camera uv = u_crop.xy + uv * u_crop.zw
uniform float u_prism;        // a: red at D * (1 + 2a), green at D * (1 + a)
uniform float u_liveBelow;    // slices
uniform float u_grain;        // 0..1 scale
uniform float u_seed;         // changes every frame
uniform float u_phase;        // the history's phase: the newest slice's age
uniform float u_keep;         // 0..1, the share of the past that shows
uniform float u_probe;        // 1: write the past's luminance change instead
uniform float u_sliceEdge;    // half the width of the blend between slices
uniform vec2 u_same;          // past within .x of now: detail back; past .y
uniform vec4 u_grade;         // rgb: the past's tint; a: its strength
uniform float u_gradeFull;    // slices: the delay that takes the full grade
uniform float u_marks;        // 0..1, the marks layer's strength
uniform vec2 u_res;           // this target's size in pixels
uniform float u_markCells;    // mark cells down the picture
uniform float u_markMinPx;    // and at least this many pixels
uniform float u_markFrom;     // share of u_gradeFull where marks start
uniform float u_markStroke;   // a stroke's half width, in cells
uniform vec2 u_markApart;     // how far the past is from now where marks start, are full
uniform vec3 u_pale;          // the marks' ink on dark ground
uniform vec3 u_dark;          // and on light ground
uniform float u_switch;       // ground luminance where pale turns dark

// hash without sine (Dave Hoskins, MIT): 0..1 from a pixel position
float grainHash(vec2 p) {
  vec3 p3 = fract(vec3(p.xyx) * 0.1031);
  p3 += dot(p3, p3.yzx + 33.33);
  return fract((p3.x + p3.y) * p3.z);
}

// The frame `age` slices ago, mostly one slice: the two either side mix
// only where the fraction is within u_sliceEdge of a half.
vec3 histNear(vec2 uv, float age) {
  float a = clamp(age, 0.0, u_histGrid.x * u_histGrid.y - 1.0);
  float k = floor(a);
  float f = smoothstep(0.5 - u_sliceEdge, 0.5 + u_sliceEdge, a - k);
  return mix(histSlice(uv, k), histSlice(uv, k + 1.0), f).rgb;
}

// distance from p to the segment a-b
float seg(vec2 p, vec2 a, vec2 b) {
  vec2 pa = p - a;
  vec2 ba = b - a;
  return length(pa - ba * clamp(dot(pa, ba) / dot(ba, ba), 0.0, 1.0));
}

// A mark's stroke at brightness l: its half length and half width, in
// cells. Brighter cells get longer, thicker strokes, long enough to run
// into the next cell's, and never under 0.6 pixels wide; a cell near
// black gets none (length 0).
vec2 markSize(float l, float cellPx) {
  float len = l < 0.06 ? 0.0 : 0.15 + 0.4 * smoothstep(0.06, 0.6, l);
  return vec2(len, max(u_markStroke * (0.7 + 0.6 * l), 0.6 / cellPx));
}

// A mark's ink (0..1) at q (-0.5..0.5 in its cell): a stroke along dir,
// with a second beside it on the brightest cells (a double hatch).
float markInk(vec2 q, vec2 dir, float l, float cellPx) {
  float aa = 0.75 / cellPx;
  vec2 size = markSize(l, cellPx);
  if (size.x <= 0.0) {
    return 0.0;
  }
  vec2 across = vec2(-dir.y, dir.x);
  float twin = step(0.62, l);
  vec2 off = across * 0.22 * twin;
  float d = seg(q - off, -dir * size.x, dir * size.x);
  float x = seg(q + off, -dir * size.x * 0.8, dir * size.x * 0.8);
  d = min(d, mix(1.0, x, twin));
  return 1.0 - smoothstep(size.y - aa, size.y + aa, d);
}

// The share of a cell a mark inks, for the probe (which is too small to
// draw marks): the strokes' areas.
float markCover(float l, float cellPx) {
  vec2 size = markSize(l, cellPx);
  return min(4.0 * size.x * size.y * (1.0 + 0.8 * step(0.62, l)), 1.0);
}

// The marks layer on col: each cell takes the picture at its centre (one
// moment, the blue channel's) and draws one short stroke along the
// picture's edges there, sized by its brightness, in ink (pale on dark
// ground, dark on light) over the picture: the past drawn over as an
// engraving. Only where the past differs from now (the
// late copies of a body, not the unchanged room around them). Its strength
// follows the centre's delay, so a cell turns to a mark as it grows old
// and back as it catches up, and the share of the past `keep`, so the
// brightness budget holds the marks too. With `probe` at 1 each texel is
// its own cell and the mark is its average ink.
vec3 marks(vec3 col, float keep, float probe) {
  float cellPx = probe > 0.5 ? 1.0 : max(u_res.y / u_markCells, u_markMinPx);
  vec2 cell = floor(gl_FragCoord.xy / cellPx);
  vec2 cuv = probe > 0.5 ? v_uv : clamp((cell + 0.5) * cellPx / u_res, 0.0, 1.0);
  float dc = texture(u_delay, cuv).r;
  // a cell turns once its age passes its own threshold, so the edge of
  // the marked part is scattered cells, not a soft blob
  float age = smoothstep(u_markFrom * u_gradeFull, u_gradeFull, dc);
  float m = u_marks * keep * smoothstep(0.0, 0.15, age - 0.85 * grainHash(cell + 41.0));
  if (m <= 0.0) {
    return col;
  }
  vec2 cc = u_crop.xy + cuv * u_crop.zw;
  float last = u_histGrid.x * u_histGrid.y - 1.0;
  float aged = min(dc, last) - u_phase;
  float live = smoothstep(0.0, u_liveBelow, dc) * keep;
  vec3 lw = vec3(0.2126, 0.7152, 0.0722);
  vec3 nowC = texture(u_cam, cc).rgb;
  vec3 thenC = histNear(cc, aged);
  float l = dot(mix(nowC, thenC, live), lw);
  vec3 apart = abs(thenC - nowC) * live;
  m *= smoothstep(u_markApart.x, u_markApart.y, max(apart.r, max(apart.g, apart.b)));
  vec3 pen = mix(u_pale, u_dark, smoothstep(u_switch - 0.08, u_switch + 0.08, l));
  float ink;
  if (probe > 0.5) {
    ink = markCover(l, max(u_res.y / u_markCells, u_markMinPx));
  } else {
    vec2 step1 = cellPx / u_res * u_crop.zw;
    float lx = dot(mix(texture(u_cam, cc + vec2(step1.x, 0.0)).rgb,
                       histNear(cc + vec2(step1.x, 0.0), aged), live), lw);
    float ly = dot(mix(texture(u_cam, cc + vec2(0.0, step1.y)).rgb,
                       histNear(cc + vec2(0.0, step1.y), aged), live), lw);
    // the stroke runs along the picture's edges (across its gradient); on
    // flat ground it takes one shared slant, as an engraver's hatching
    // does. The two blend as angles doubled, where a line and its reverse
    // are the same.
    vec2 e = vec2(ly - l, -(lx - l));
    float el = length(e);
    float slant = 0.6 + (grainHash(cell + 7.0) - 0.5) * 0.2;
    vec2 flat2 = vec2(cos(2.0 * slant), sin(2.0 * slant));
    vec2 edge2 = el > 1e-4 ? vec2(e.x * e.x - e.y * e.y, 2.0 * e.x * e.y) / (el * el) : flat2;
    vec2 both = mix(flat2, edge2, smoothstep(0.015, 0.07, el));
    float ang = length(both) > 1e-4 ? 0.5 * atan(both.y, both.x) : slant;
    vec2 dir = vec2(cos(ang), sin(ang));
    vec2 q = (gl_FragCoord.xy - (cell + 0.5) * cellPx) / cellPx;
    ink = markInk(q, dir, l, cellPx);
  }
  vec3 drawn = mix(col, pen, 0.9 * ink);
  return mix(col, drawn, m);
}

void main() {
  vec2 c = u_crop.xy + v_uv * u_crop.zw;
  float d = texture(u_delay, v_uv).r;
  float last = u_histGrid.x * u_histGrid.y - 1.0;
  vec3 live = texture(u_cam, c).rgb;
  vec3 past = vec3(histNear(c, min(d * (1.0 + 2.0 * u_prism), last) - u_phase).r,
                   histNear(c, min(d * (1.0 + u_prism), last) - u_phase).g,
                   histNear(c, min(d, last) - u_phase).b);
  // the newest slice is the live frame at the history's size: where the
  // past matches it, the room has not changed, and the live detail is the
  // past's detail too
  vec3 newest = histSlice(c, 0.0).rgb;
  vec3 gap = abs(past - newest);
  float same = 1.0 - smoothstep(u_same.x, u_same.y, max(gap.r, max(gap.g, gap.b)));
  past = clamp(past + (live - newest) * same, 0.0, 1.0);
  float w = smoothstep(0.0, u_liveBelow, d);
  if (u_probe > 0.5) {
    vec3 full = mix(live, past, w);
    if (u_marks > 0.0) {
      full = marks(full, 1.0, 1.0);
    }
    o = vec4(dot(full - live, vec3(0.2126, 0.7152, 0.0722)), 0.0, 0.0, 1.0);
    return;
  }
  vec3 col = mix(live, past, w * u_keep);
  if (u_marks > 0.0) {
    col = marks(col, u_keep, 0.0);
  }
  // the age grade: the further back a part looks, the more it turns to a
  // dim, cool monochrome, so what lags reads as the past at a glance. It
  // follows D alone, which moves slowly, so it never cuts.
  float age = u_grade.a * smoothstep(0.0, u_gradeFull, d);
  col = mix(col, dot(col, vec3(0.2126, 0.7152, 0.0722)) * u_grade.rgb, age);
  float g = grainHash(gl_FragCoord.xy + vec2(u_seed * 17.0, u_seed * 31.0)) - 0.5;
  o = vec4(clamp(col + g * u_grain, 0.0, 1.0), 1.0);
}
