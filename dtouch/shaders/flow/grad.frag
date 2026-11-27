// browser-shared: dtouch/shaders/flow (README there).
// Pass 2, per scale: what changed and which way the picture slopes.
//   r, g  Sobel gradient of the two planes' average, luma per texel
//   b     the change: this frame's blurred luma minus the last frame's as
//         this frame's brightness would show it (blur.frag), so exposure
//         pumping, flicker and a brightness step are not motion
//   a     evidence: 0 where the change is under the deadband, 1 above twice it
// The deadband rises toward the border, where the mirrored blur lets more
// sensor noise through: by sqrt(1 + exp(-d^2 / sigma^2)) per axis, d texels
// from the border (1.41 on an edge, 2 in a corner). That is the blur's
// extra noise there for a wide kernel and an upper bound for a narrow one.
uniform sampler2D u_pair;     // blur.frag: r this frame, g the last frame fitted to it
uniform float u_deadband;     // luma
uniform float u_sigma;        // this scale's blur sigma, texels
layout(location = 0) out vec4 o;

float avg(ivec2 q, ivec2 n) {
  vec2 v = texelFetch(u_pair, clamp(q, ivec2(0), n), 0).rg;
  return 0.5 * (v.r + v.g);
}

void main() {
  ivec2 p = ivec2(gl_FragCoord.xy);
  ivec2 n = textureSize(u_pair, 0) - 1;
  vec2 here = texelFetch(u_pair, p, 0).rg;
  float it = here.r - here.g;
  float a00 = avg(p + ivec2(-1, -1), n);
  float a10 = avg(p + ivec2(0, -1), n);
  float a20 = avg(p + ivec2(1, -1), n);
  float a01 = avg(p + ivec2(-1, 0), n);
  float a21 = avg(p + ivec2(1, 0), n);
  float a02 = avg(p + ivec2(-1, 1), n);
  float a12 = avg(p + ivec2(0, 1), n);
  float a22 = avg(p + ivec2(1, 1), n);
  float gx = ((a20 + 2.0 * a21 + a22) - (a00 + 2.0 * a01 + a02)) * 0.125;
  float gy = ((a02 + 2.0 * a12 + a22) - (a00 + 2.0 * a10 + a20)) * 0.125;
  vec2 d = vec2(min(p, n - p)) / u_sigma;
  vec2 edge = sqrt(1.0 + exp(-d * d));
  float db = u_deadband * edge.x * edge.y;
  float w = smoothstep(db, 2.0 * db, abs(it));
  o = vec4(gx, gy, it, w);
}
