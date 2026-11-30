// browser-shared: dtouch/shaders/flow (README there).
// Pass 0, for a host whose camera is already a texture: the brightness fit,
// in two draws. It finds the gain and the lift that take the last frame's
// luma plane to this one's: the ratio of the two planes' spreads and the
// difference of their means, over the texels (every u_stride-th each way)
// that changed by less than u_band and are not saturated in either frame.
//
// u_stage 0, into a 1 x H target: each texel sums its row.
//   location 0: weight, weight * last, weight * this, weight * last^2
//   location 1: weight * this^2
// (luma is centred on mid grey first, which keeps the squares small.)
// u_stage 1, into a 1 x 1 target: the rows summed, then location 0 is
//   r the gain, g the lift.
// (A host that has the luma on the CPU writes the 1 x 1 texture itself.)
uniform sampler2D u_src;      // stage 0: this frame's luma plane. stage 1: the rows, location 0
uniform sampler2D u_prev;     // stage 0: last frame's luma plane. stage 1: the rows, location 1
uniform int u_stage;
uniform vec2 u_band;          // luma: weight 1 under x, 0 over y
uniform float u_sat;          // luma: at or over this a texel is clipped
uniform vec2 u_gainLimit;
uniform int u_stride;         // read every this-many-th texel each way
uniform float u_fitMin;       // of those texels: with less weight than this, gain 1 and lift 0
uniform float u_fitFloor;     // added to both variances
layout(location = 0) out vec4 o;
layout(location = 1) out vec4 o_more;
void main() {
  ivec2 size = textureSize(u_src, 0);
  vec4 s = vec4(0.0);
  float s2 = 0.0;
  if (u_stage == 0) {
    int y = int(gl_FragCoord.y);
    for (int x = 0; x < size.x; x += u_stride) {
      float c = texelFetch(u_src, ivec2(x, y), 0).r;
      float p = texelFetch(u_prev, ivec2(x, y), 0).r;
      float w = 1.0 - smoothstep(u_band.x, u_band.y, abs(c - p));
      if (max(c, p) >= u_sat) w = 0.0;
      c -= 0.5;
      p -= 0.5;
      s += w * vec4(1.0, p, c, p * p);
      s2 += w * c * c;
    }
    o = s;
    o_more = vec4(s2, 0.0, 0.0, 1.0);
    return;
  }
  for (int y = 0; y < size.y; y += u_stride) {
    s += texelFetch(u_src, ivec2(0, y), 0);
    s2 += texelFetch(u_prev, ivec2(0, y), 0).r;
  }
  float gain = 1.0;
  float lift = 0.0;
  if (s.x >= u_fitMin) {
    float mp = s.y / s.x;
    float mc = s.z / s.x;
    float vp = max(s.w / s.x - mp * mp, 0.0);
    float vc = max(s2 / s.x - mc * mc, 0.0);
    gain = clamp(sqrt((vc + u_fitFloor) / (vp + u_fitFloor)), u_gainLimit.x, u_gainLimit.y);
    lift = (mc + 0.5) - gain * (mp + 0.5);
  }
  o = vec4(gain, lift, 0.0, 1.0);
  o_more = vec4(0.0);
}
