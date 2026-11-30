// browser-shared: dtouch/shaders/flow (README there).
// Pass 1: one axis of a Gaussian blur, run twice per scale (rows, columns),
// on two planes at once:
//   r  this frame's luma
//   g  the last frame's luma as this frame's brightness would show it
// The row pass reads the two luma planes raw (u_raw 1) and makes g there,
// texel by texel: the fitted gain and lift, held inside 0..1 the way the
// sensor clips, and a saturated texel never darker than it was. The column
// pass reads the row pass's output.
// With u_box 1 the source is read through a 2x2 box average: the wide
// scale's row pass, straight from the full-size planes (coarse texel (i, j)
// covers fine texels (2i..2i+1, 2j..2j+1); an odd last row is left out).
// The border is mirrored (the edge texel is not repeated): a clamped border
// piles the kernel onto the edge texels and leaves them several times as
// noisy as the interior.
uniform sampler2D u_src;      // raw: this frame's luma plane. else: the row pass's output
uniform sampler2D u_prev;     // raw: the last frame's luma plane
uniform sampler2D u_fit;      // raw: 1x1, r the gain and g the lift (fit.frag)
uniform int u_raw;            // 1: the row pass
uniform float u_sat;          // luma: at or over this a texel is clipped
uniform ivec2 u_dir;          // (1, 0) along a row, (0, 1) down a column
uniform float u_sigma;        // in the target's texels
uniform int u_radius;
uniform int u_box;            // 1: the target is half the source's size
layout(location = 0) out vec4 o;

vec2 fit;                     // the gain and the lift, read once in main

vec2 pair(ivec2 q) {
  if (u_raw == 0) return texelFetch(u_src, q, 0).rg;
  float last = texelFetch(u_prev, q, 0).r;
  float shown = fit.x * last + fit.y;
  if (last >= u_sat) shown = max(shown, last);
  return vec2(texelFetch(u_src, q, 0).r, clamp(shown, 0.0, 1.0));
}

vec2 tap(ivec2 q) {
  if (u_box == 1) {
    ivec2 b = q * 2;
    return 0.25 * (pair(b) + pair(b + ivec2(1, 0)) + pair(b + ivec2(0, 1)) + pair(b + ivec2(1, 1)));
  }
  return pair(q);
}

void main() {
  ivec2 p = ivec2(gl_FragCoord.xy);
  ivec2 size = textureSize(u_src, 0);
  fit = u_raw == 1 ? texelFetch(u_fit, ivec2(0), 0).rg : vec2(1.0, 0.0);
  ivec2 n = (u_box == 1 ? size / 2 : size) - 1;
  float k = -0.5 / (u_sigma * u_sigma);
  vec2 s = vec2(0.0);
  float wsum = 0.0;
  for (int i = -u_radius; i <= u_radius; i++) {
    ivec2 q = abs(p + u_dir * i);
    q = n - abs(n - q);
    float w = exp(k * float(i * i));
    s += w * tap(q);
    wsum += w;
  }
  o = vec4(s / wsum, 0.0, 1.0);
}
