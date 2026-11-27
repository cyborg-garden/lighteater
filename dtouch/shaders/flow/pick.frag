// browser-shared: dtouch/shaders/flow (README there).
// Pass 4: one estimate per texel out of the two scales.
//   r, g  flow in fine texels a frame: the wide scale's estimate (times its
//         own evidence here) where it reads more than about one fine texel
//         or where the fine scale has no evidence, else the fine scale's
//   b     how sure that estimate is, 0..1: the evidence of the scale it
//         came from
//   a     the fine scale's evidence, 0..1
// All four go through a 5-tap blur.
uniform sampler2D u_fine;       // solve.frag at the fine grid
uniform sampler2D u_coarse;     // solve.frag at the coarse grid
uniform vec2 u_select;          // fine texels: the wide scale takes over across this
layout(location = 0) out vec4 o;

// the wide estimate at fine texel q (r g in fine texels, b its evidence):
// bilinear over the coarse grid, whose texel (i, j) sits over fine texels
// (2i..2i+1, 2j..2j+1)
vec3 wideAt(ivec2 q) {
  ivec2 n = textureSize(u_coarse, 0) - 1;
  vec2 c = (vec2(q) + 0.5) * 0.5 - 0.5;
  ivec2 i0 = ivec2(floor(c));
  vec2 f = c - vec2(i0);
  vec3 a = texelFetch(u_coarse, clamp(i0, ivec2(0), n), 0).rgb;
  vec3 b = texelFetch(u_coarse, clamp(i0 + ivec2(1, 0), ivec2(0), n), 0).rgb;
  vec3 d = texelFetch(u_coarse, clamp(i0 + ivec2(0, 1), ivec2(0), n), 0).rgb;
  vec3 e = texelFetch(u_coarse, clamp(i0 + ivec2(1, 1), ivec2(0), n), 0).rgb;
  return vec3(2.0, 2.0, 1.0) * mix(mix(a, b, f.x), mix(d, e, f.x), f.y);
}

vec4 pick(ivec2 q) {
  q = clamp(q, ivec2(0), textureSize(u_fine, 0) - 1);
  vec4 fine = texelFetch(u_fine, q, 0);
  vec3 wide = wideAt(q);
  float w = max(smoothstep(u_select.x, u_select.y, length(wide.xy)), 1.0 - fine.b);
  return vec4(mix(fine.rg, wide.xy * wide.z, w), mix(fine.b, wide.z, w), fine.b);
}

void main() {
  ivec2 p = ivec2(gl_FragCoord.xy);
  o = 0.5 * pick(p) + 0.125 * (pick(p + ivec2(1, 0)) + pick(p - ivec2(1, 0))
                             + pick(p + ivec2(0, 1)) + pick(p - ivec2(0, 1)));
}
