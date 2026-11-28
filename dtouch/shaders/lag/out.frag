// browser-shared: dtouch/shaders/lag (README there).
// The picture: each pixel shows the camera as it was D slices ago, red a
// little further back than green and green than blue, so whatever moved
// fans into colour ghosts. Where D is under u_liveBelow the live frame
// shows, sharp and current. u_keep (the brightness budget) is the share of
// the past that shows. A light grain covers both, so the softer history
// does not read as a seam. With u_probe at 1 the pass writes, instead, the
// luminance the past adds at full share: the host draws it small and takes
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

// hash without sine (Dave Hoskins, MIT): 0..1 from a pixel position
float grainHash(vec2 p) {
  vec3 p3 = fract(vec3(p.xyx) * 0.1031);
  p3 += dot(p3, p3.yzx + 33.33);
  return fract((p3.x + p3.y) * p3.z);
}

void main() {
  vec2 c = u_crop.xy + v_uv * u_crop.zw;
  float d = texture(u_delay, v_uv).r;
  float last = u_histGrid.x * u_histGrid.y - 1.0;
  vec3 live = texture(u_cam, c).rgb;
  vec3 past = vec3(hist(c, min(d * (1.0 + 2.0 * u_prism), last) - u_phase).r,
                   hist(c, min(d * (1.0 + u_prism), last) - u_phase).g,
                   hist(c, min(d, last) - u_phase).b);
  float w = smoothstep(0.0, u_liveBelow, d);
  if (u_probe > 0.5) {
    o = vec4(w * dot(past - live, vec3(0.2126, 0.7152, 0.0722)), 0.0, 0.0, 1.0);
    return;
  }
  vec3 col = mix(live, past, w * u_keep);
  float g = grainHash(gl_FragCoord.xy + vec2(u_seed * 17.0, u_seed * 31.0)) - 0.5;
  o = vec4(clamp(col + g * u_grain, 0.0, 1.0), 1.0);
}
