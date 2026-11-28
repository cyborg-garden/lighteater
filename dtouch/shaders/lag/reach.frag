// browser-shared: dtouch/shaders/lag (README there).
// The lines layer's reach R, one frame on, at the flow grid (camera uv).
// Fresh motion above the floor feeds it; each texel may also take
// u_grow times its brightest neighbour, so R spreads out from a moving
// part about a texel a frame and thins as it goes. Off the veins (the
// walls of a fixed warped Voronoi grid) it grows less, so the reach runs
// out along the veins and branches where they meet. R rises and falls by at most u_step a frame and is 0 under
// u_cut, so a still room comes back clean. u_on 0 lets it all fall away.
in vec2 v_uv;
layout(location = 0) out vec4 o;
uniform sampler2D u_prev;     // R last frame
uniform sampler2D u_fresh;    // fresh motion, flow grid
uniform float u_floor;        // the motion floor, taken off first
uniform float u_gain;         // R fed = gain * motion
uniform float u_grow;         // share of the brightest neighbour
uniform float u_vein;         // how much less it grows off the veins
uniform float u_veinScale;    // vein cells across the grid's height
uniform vec2 u_step;          // most R may rise, fall, this frame
uniform float u_cut;          // under this R is 0
uniform float u_on;           // 0: let R fall away

// hash without sine (Dave Hoskins, MIT)
float veinHash(vec2 p) {
  vec3 p3 = fract(vec3(p.xyx) * 0.1031);
  p3 += dot(p3, p3.yzx + 33.33);
  return fract((p3.x + p3.y) * p3.z);
}

float valueNoise(vec2 p) {
  vec2 i = floor(p);
  vec2 f = fract(p);
  vec2 u = f * f * (3.0 - 2.0 * f);
  return mix(mix(veinHash(i), veinHash(i + vec2(1.0, 0.0)), u.x),
             mix(veinHash(i + vec2(0.0, 1.0)), veinHash(i + vec2(1.0, 1.0)), u.x), u.y);
}

// The veins: the walls of a gently warped Voronoi grid (three walls meet
// at each joint, like a leaf's veins). Returns F2 - F1 in cells: 0 on a
// wall. reach.frag grows along them and ink.frag draws them; the two
// copies of this function must stay the same.
float veinWall(vec2 p) {
  p += 0.35 * vec2(valueNoise(p * 1.7), valueNoise(p * 1.7 + 5.2)) - 0.175;
  vec2 i = floor(p);
  float f1 = 9.0;
  float f2 = 9.0;
  for (int y = -1; y <= 1; y++) {
    for (int x = -1; x <= 1; x++) {
      vec2 c = i + vec2(float(x), float(y));
      vec2 pt = c + 0.5 + 0.8 * (vec2(veinHash(c), veinHash(c + 19.7)) - 0.5);
      float d = length(p - pt);
      if (d < f1) {
        f2 = f1;
        f1 = d;
      } else if (d < f2) {
        f2 = d;
      }
    }
  }
  return f2 - f1;
}

void main() {
  ivec2 sz = textureSize(u_prev, 0);
  ivec2 p = ivec2(gl_FragCoord.xy);
  float nb = 0.0;
  for (int y = -1; y <= 1; y++) {
    for (int x = -1; x <= 1; x++) {
      nb = max(nb, texelFetch(u_prev, clamp(p + ivec2(x, y), ivec2(0), sz - 1), 0).r);
    }
  }
  vec2 q = (vec2(p) + 0.5) / float(sz.y) * u_veinScale;
  float onVein = 1.0 - smoothstep(0.0, 0.12, veinWall(q));
  float grow = u_grow * (1.0 - u_vein * (1.0 - onVein));
  float src = clamp(u_gain * max(texelFetch(u_fresh, p, 0).r - u_floor, 0.0), 0.0, 1.0);
  float target = u_on * max(src, nb * grow);
  float prev = texelFetch(u_prev, p, 0).r;
  float r = prev + clamp(target - prev, -u_step.y, u_step.x);
  r = r < u_cut ? 0.0 : r;
  o = vec4(r, 0.0, 0.0, 1.0);
}
