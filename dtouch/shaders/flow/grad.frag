// browser-shared: dtouch/shaders/flow (README there).
// Pass 2, per scale: what changed and which way the picture slopes.
//   r, g  Sobel gradient of the two frames' average, luma per texel
//   b     the change since the last frame, minus the frame mean of the
//         change (a global brightness step is not motion)
//   a     evidence: 0 where the change is under the deadband, 1 above twice it
// The deadband rises toward the border, where the mirrored blur lets more
// sensor noise through: by sqrt(1 + exp(-d^2 / sigma^2)) per axis, d texels
// from the border (1.41 on an edge, 2 in a corner). That is the blur's
// extra noise there for a wide kernel and an upper bound for a narrow one.
uniform sampler2D u_cur;      // blurred luma, this frame
uniform sampler2D u_prev;     // blurred luma, last frame
uniform sampler2D u_meanCur;  // 1x1: the luma plane's frame mean, this frame
uniform sampler2D u_meanPrev; // 1x1: the same, last frame
uniform float u_deadband;     // luma
uniform float u_sigma;        // this scale's blur sigma, texels
layout(location = 0) out vec4 o;

float avg(ivec2 q, ivec2 n) {
  q = clamp(q, ivec2(0), n);
  return 0.5 * (texelFetch(u_cur, q, 0).r + texelFetch(u_prev, q, 0).r);
}

void main() {
  ivec2 p = ivec2(gl_FragCoord.xy);
  ivec2 n = textureSize(u_cur, 0) - 1;
  float lift = texelFetch(u_meanCur, ivec2(0), 0).r - texelFetch(u_meanPrev, ivec2(0), 0).r;
  float it = texelFetch(u_cur, p, 0).r - texelFetch(u_prev, p, 0).r - lift;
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
