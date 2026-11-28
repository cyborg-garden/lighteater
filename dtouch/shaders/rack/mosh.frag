#version 330 core
// The SIGNAL rack's MOSH pass, at output size: one ping-pong step, before
// the rest of the rack. The picture tears along the performer's motion and
// stays torn until they hold still, then comes back block by block. Nothing
// moves where the flow is zero. The numpy backend runs the same rule
// (dtouch/mosh.py mosh); the tables are dtouch/mosh.py.
//
// Per block: the shared flow under the block's centre (dtouch/flow.py, uv
// per second) times the frame time and Melt, rounded to whole pixels, is
// its drag. Each block takes the longest drag within u_reach blocks (itself
// first on a tie, then rows from the top, left to right) and drags the last
// output along by it; it moves if any of those centres moves. The block's
// alpha in u_prev counts the ticks it has held still; at its own threshold
// it shows the live picture again. A moving block shows the live picture
// on the pixels whose bleed rank, turned by this frame's offset, is under
// u_bleed: each pixel is live or torn, never a blend. A rank belongs to a
// streak of u_dash pixels along the row.
// Texel space throughout: row 0 is the image top, as uploaded. Kept inside
// GLSL 3.30 and ES 3.00 (tests/test_mosh.py lints it).
uniform sampler2D u_bent;    // this frame's picture (RGBA8)
uniform sampler2D u_prev;    // last output: rgb, and a = the block's still ticks / 255
uniform sampler2D u_flow;    // the shared flow (RG, uv per second, y down)
uniform ivec2 u_size;        // output size
uniform ivec2 u_flowSize;    // the flow grid
uniform int u_block;         // block size in output pixels
uniform int u_reach;         // blocks: a block takes the longest drag this near
uniform float u_dt;          // this frame's time, seconds
uniform float u_melt;        // how far motion drags, times the flow
uniform int u_ticks;         // timer ticks this frame closed
uniform float u_hold;        // seconds still before a block returns...
uniform float u_spread;      // ...plus up to this much more, per block
uniform float u_tickHz;      // timer ticks a second
uniform int u_freeze;        // 1: timers do not count (a closed pinch)
uniform vec3 u_wipe;         // uv centre and radius in frame heights; z <= 0 is off
uniform int u_bleed;         // 0..256: the share of a moving block's pixels that show live
uniform int u_salt;          // this frame's scatter of bleeding streaks (bleed_offset)
uniform int u_dash;          // output pixels: a bleed streak's length
layout(location = 0) out vec4 o;

float hash(vec3 p) {
  p = fract(p * vec3(0.1031, 0.1030, 0.0973));
  p += dot(p, p.yxz + 33.33);
  return fract((p.x + p.y) * p.z);
}

// A pixel's bleed rank, 0..255: its streak's hash (dtouch/mosh.py
// pixel_hash), in uint arithmetic that wraps as numpy's uint32 does.
uint rank(ivec2 p) {
  uint d = uint(u_dash);
  uint s = uint(p.y) * 37u;            // the row's shift, s mod d, without %
  uint x = (uint(p.x) + s - (s / d) * d) / d;
  uint v = (x * 0x8DA6B343u) ^ (uint(p.y) * 0xD8163841u);
  v ^= v >> 16u;
  v *= 0x7FEB352Du;
  v ^= v >> 15u;
  v *= 0x846CA68Bu;
  v ^= v >> 16u;
  return v >> 24u;
}

// One block's own drag in whole pixels; `moving` is whether its centre's
// flow is not zero.
ivec2 drag(ivec2 b, out bool moving) {
  ivec2 c = min(b * u_block + u_block / 2, u_size - 1);
  // the flow texel under the centre, in integers: ((2c + 1) F) / (2 W)
  ivec2 ft = ((2 * c + 1) * u_flowSize) / (2 * u_size);
  vec2 f = texelFetch(u_flow, ft, 0).rg;
  moving = f.x != 0.0 || f.y != 0.0;
  return ivec2(floor(f * vec2(u_size) * (u_dt * u_melt) + 0.5));
}

void main() {
  ivec2 p = ivec2(gl_FragCoord.xy);
  ivec2 b = p / u_block;
  ivec2 c = min(b * u_block + u_block / 2, u_size - 1);
  ivec2 nb = (u_size + u_block - 1) / u_block;
  bool moving;
  ivec2 v = drag(b, moving);
  int best = v.x * v.x + v.y * v.y;
  for (int dy = -u_reach; dy <= u_reach; dy++) {
    for (int dx = -u_reach; dx <= u_reach; dx++) {
      ivec2 n = b + ivec2(dx, dy);
      if ((dx == 0 && dy == 0) || any(lessThan(n, ivec2(0))) || any(greaterThanEqual(n, nb)))
        continue;
      bool m;
      ivec2 d = drag(n, m);
      moving = moving || m;
      int len = d.x * d.x + d.y * d.y;
      if (len > best) {
        best = len;
        v = d;
      }
    }
  }

  int t = int(floor(texelFetch(u_prev, b * u_block, 0).a * 255.0 + 0.5));
  if (u_freeze == 0) t = min(t + u_ticks, 255);
  if (moving) t = 0;
  if (u_wipe.z > 0.0) {
    float aspect = float(u_size.x) / float(u_size.y);
    vec2 d = vec2(((float(c.x) + 0.5) / float(u_size.x) - u_wipe.x) * aspect,
                  (float(c.y) + 0.5) / float(u_size.y) - u_wipe.y);
    if (d.x * d.x + d.y * d.y < u_wipe.z * u_wipe.z) t = 255;
  }
  float thr = (u_hold + u_spread * hash(vec3(float(b.x), float(b.y), 41.0))) * u_tickHz;

  vec4 live = texelFetch(u_bent, p, 0);
  vec3 rgb = live.rgb;
  if (float(t) < thr) {
    ivec2 q = clamp(p - v, ivec2(0), u_size - 1);
    rgb = texelFetch(u_prev, q, 0).rgb;
    if (moving && u_bleed > 0) {
      uint off = (uint(u_salt) * 157u) & 255u;
      if (int((rank(p) - off) & 255u) < u_bleed) rgb = live.rgb;
    }
  }
  o = vec4(rgb, float(t) / 255.0);
}
