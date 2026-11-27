// browser-shared: dtouch/shaders/bender
// Circuit Bender's MOSH pass, at the working size: one ping-pong step. The
// picture tears along the performer's motion and stays torn until they hold
// still, then comes back block by block. Nothing moves where the flow is
// zero. The desktop runs the same rule in numpy (dtouch/bender_post.py
// mosh); the tables are dtouch/bender.py MOSH_*.
//
// Per block: the shared flow under the block's centre (dtouch/shaders/flow,
// uv per second) times the frame time and Melt, rounded to whole pixels,
// drags the last output along. The block's alpha in u_prev counts the ticks
// it has held still; at its own threshold it shows the live bend again.
// Texel space throughout: row 0 is the image top, as uploaded.
uniform sampler2D u_bent;    // this frame's bend (RGBA8)
uniform sampler2D u_prev;    // last output: rgb, and a = the block's still ticks / 255
uniform sampler2D u_flow;    // the shared flow (RG, uv per second, y down)
uniform ivec2 u_size;        // working size
uniform ivec2 u_flowSize;    // the flow grid
uniform int u_block;         // block size in working pixels (8, 16, 32)
uniform float u_dt;          // this frame's time, seconds
uniform float u_melt;        // how far motion drags, times the flow
uniform int u_ticks;         // timer ticks this frame closed
uniform float u_hold;        // seconds still before a block returns...
uniform float u_spread;      // ...plus up to this much more, per block
uniform float u_tickHz;      // timer ticks a second
uniform int u_freeze;        // 1: timers do not count (a closed pinch)
uniform vec3 u_wipe;         // uv centre and radius in frame heights; z <= 0 is off
uniform int u_bleed;         // 0..256: the live bend a moving block takes
layout(location = 0) out vec4 o;

float hash(vec3 p) {
  p = fract(p * vec3(0.1031, 0.1030, 0.0973));
  p += dot(p, p.yxz + 33.33);
  return fract((p.x + p.y) * p.z);
}

void main() {
  ivec2 p = ivec2(gl_FragCoord.xy);
  ivec2 b = p / u_block;
  ivec2 c = min(b * u_block + u_block / 2, u_size - 1);
  // the flow texel under the centre, in integers: ((2c + 1) F) / (2 W)
  ivec2 ft = ((2 * c + 1) * u_flowSize) / (2 * u_size);
  vec2 f = texelFetch(u_flow, ft, 0).rg;
  bool moving = f.x != 0.0 || f.y != 0.0;
  vec2 v = floor(f * vec2(u_size) * (u_dt * u_melt) + 0.5);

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
    ivec2 q = clamp(p - ivec2(v), ivec2(0), u_size - 1);
    rgb = texelFetch(u_prev, q, 0).rgb;
    if (moving && u_bleed > 0) {
      ivec3 h = ivec3(floor(rgb * 255.0 + 0.5));
      ivec3 l = ivec3(floor(live.rgb * 255.0 + 0.5));
      rgb = vec3((h * (256 - u_bleed) + l * u_bleed + 128) >> 8) / 255.0;
    }
  }
  o = vec4(rgb, float(t) / 255.0);
}
