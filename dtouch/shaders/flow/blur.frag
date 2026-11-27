// browser-shared: dtouch/shaders/flow (README there).
// Pass 1: one axis of a Gaussian blur, run twice per scale (rows, columns).
// With u_box 1 the source is read through a 2x2 box average: the wide
// scale's row pass, straight from the full-size luma (coarse texel (i, j)
// covers fine texels (2i..2i+1, 2j..2j+1); an odd last row is left out).
// The border is mirrored (the edge texel is not repeated): a clamped border
// piles the kernel onto the edge texels and leaves them several times as
// noisy as the interior.
uniform sampler2D u_src;
uniform ivec2 u_dir;          // (1, 0) along a row, (0, 1) down a column
uniform float u_sigma;        // in the target's texels
uniform int u_radius;
uniform int u_box;            // 1: the target is half the source's size
layout(location = 0) out vec4 o;

float tap(ivec2 q) {
  if (u_box == 1) {
    ivec2 b = q * 2;
    return 0.25 * (texelFetch(u_src, b, 0).r + texelFetch(u_src, b + ivec2(1, 0), 0).r
                 + texelFetch(u_src, b + ivec2(0, 1), 0).r + texelFetch(u_src, b + ivec2(1, 1), 0).r);
  }
  return texelFetch(u_src, q, 0).r;
}

void main() {
  ivec2 p = ivec2(gl_FragCoord.xy);
  ivec2 size = textureSize(u_src, 0);
  ivec2 n = (u_box == 1 ? size / 2 : size) - 1;
  float k = -0.5 / (u_sigma * u_sigma);
  float s = 0.0;
  float wsum = 0.0;
  for (int i = -u_radius; i <= u_radius; i++) {
    ivec2 q = abs(p + u_dir * i);
    q = n - abs(n - q);
    float w = exp(k * float(i * i));
    s += w * tap(q);
    wsum += w;
  }
  o = vec4(s / wsum, 0.0, 0.0, 1.0);
}
