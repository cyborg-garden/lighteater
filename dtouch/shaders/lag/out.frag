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
// The alpha channel marks the late body for the layers (ink.frag): how far
// the past that shows is from now, from u_apart.x to u_apart.y in its
// most-changed channel, so the unchanged room inside the lag is 0. With
// u_probe at 1 the pass writes, instead, the luminance the past adds at
// full share: the host draws it small and takes its mean for the budget.
// The host prepends history.glsl (hist).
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
uniform vec2 u_apart;         // past this far from now: the late body starts, is full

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
    o = vec4(dot(full - live, vec3(0.2126, 0.7152, 0.0722)), 0.0, 0.0, 1.0);
    return;
  }
  vec3 col = mix(live, past, w * u_keep);
  vec3 apart = abs(past - live);
  float body = smoothstep(u_apart.x, u_apart.y, max(apart.r, max(apart.g, apart.b))) * w * u_keep;
  // the age grade: the further back a part looks, the more it turns to a
  // dim, cool monochrome, so what lags reads as the past at a glance. It
  // follows D alone, which moves slowly, so it never cuts.
  float age = u_grade.a * smoothstep(0.0, u_gradeFull, d);
  col = mix(col, dot(col, vec3(0.2126, 0.7152, 0.0722)) * u_grade.rgb, age);
  float g = grainHash(gl_FragCoord.xy + vec2(u_seed * 17.0, u_seed * 31.0)) - 0.5;
  o = vec4(clamp(col + g * u_grain, 0.0, 1.0), body);
}
