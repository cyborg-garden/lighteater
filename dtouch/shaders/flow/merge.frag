// browser-shared: dtouch/shaders/flow (README there).
// Pass 4: the three published textures, in one draw to three targets.
//
// flow (location 0, r g: uv per second). Per texel: the wide scale's
// estimate where it reads more than about one fine texel or where the fine
// scale has no evidence, else the fine scale's; a 5-tap blur of that; a
// temporal mix with last frame's flow; exactly zero under the speed floor.
//
// energy (location 1, r: 0..1), a decaying map of where motion was:
// max(speed / full, energy * decay), exactly zero under u_energyFloor.
//
// charge (location 2, r: 0..1), how long each part of the matte has held
// still. Where nothing moves it fills at 1 / u_tau a second inside the
// matte and drains at the same rate outside it; where something moves it
// collapses by exp(-u_collapse * fine texels moved this frame).
uniform sampler2D u_fine;       // solve.frag at the fine grid
uniform sampler2D u_coarse;     // solve.frag at the coarse grid
uniform sampler2D u_prevFlow;   // location 0, last frame
uniform sampler2D u_prevEnergy; // location 1, last frame
uniform sampler2D u_prevCharge; // location 2, last frame
uniform sampler2D u_mask;       // the matte; on where it is over one half
uniform vec2 u_select;          // fine texels: the wide scale takes over across this
uniform float u_mix;            // how much of the new estimate each frame
uniform float u_floor;          // the speed floor, fine texels a frame
uniform float u_dt;             // seconds
uniform float u_energyFull;     // fine texels per reference frame that read as 1
uniform float u_energyDecay;    // kept per reference frame
uniform float u_refFps;         // the reference frame rate
uniform float u_energyFloor;
uniform float u_tau;            // seconds for charge to go from 0 to 1
uniform float u_collapse;
in vec2 v_uv;
layout(location = 0) out vec4 o_flow;
layout(location = 1) out vec4 o_energy;
layout(location = 2) out vec4 o_charge;

// the wide estimate at fine texel q, in fine texels: bilinear over the
// coarse grid, whose texel (i, j) sits over fine texels (2i..2i+1, 2j..2j+1)
vec2 wideAt(ivec2 q) {
  ivec2 n = textureSize(u_coarse, 0) - 1;
  vec2 c = (vec2(q) + 0.5) * 0.5 - 0.5;
  ivec2 i0 = ivec2(floor(c));
  vec2 f = c - vec2(i0);
  vec2 a = texelFetch(u_coarse, clamp(i0, ivec2(0), n), 0).rg;
  vec2 b = texelFetch(u_coarse, clamp(i0 + ivec2(1, 0), ivec2(0), n), 0).rg;
  vec2 d = texelFetch(u_coarse, clamp(i0 + ivec2(0, 1), ivec2(0), n), 0).rg;
  vec2 e = texelFetch(u_coarse, clamp(i0 + ivec2(1, 1), ivec2(0), n), 0).rg;
  return 2.0 * mix(mix(a, b, f.x), mix(d, e, f.x), f.y);
}

vec2 pick(ivec2 q) {
  q = clamp(q, ivec2(0), textureSize(u_fine, 0) - 1);
  vec4 fine = texelFetch(u_fine, q, 0);
  vec2 wide = wideAt(q);
  float w = max(smoothstep(u_select.x, u_select.y, length(wide)), 1.0 - fine.b);
  return mix(fine.rg, wide, w);
}

void main() {
  ivec2 p = ivec2(gl_FragCoord.xy);
  vec2 size = vec2(textureSize(u_fine, 0));
  vec2 sel = 0.5 * pick(p) + 0.125 * (pick(p + ivec2(1, 0)) + pick(p - ivec2(1, 0))
                                    + pick(p + ivec2(0, 1)) + pick(p - ivec2(0, 1)));
  vec2 mixed = mix(texelFetch(u_prevFlow, p, 0).rg, sel / (size * u_dt), u_mix);
  float gate = smoothstep(u_floor, 2.0 * u_floor,
                          max(length(mixed * size) * u_dt, length(sel)));
  vec2 flow = mixed * gate;
  o_flow = vec4(flow, 0.0, 1.0);

  float moved = length(flow * size) * u_dt;          // fine texels, this frame
  float e = min(moved / (u_dt * u_refFps * u_energyFull), 1.0);
  e = max(e, texelFetch(u_prevEnergy, p, 0).r * pow(u_energyDecay, u_dt * u_refFps));
  if (e < u_energyFloor) e = 0.0;
  o_energy = vec4(e, 0.0, 0.0, 1.0);

  float still = 1.0 - smoothstep(0.0, 2.0 * u_floor, moved);
  float rate = (texture(u_mask, v_uv).r > 0.5 ? 1.0 : -1.0) * u_dt / u_tau;
  float c = texelFetch(u_prevCharge, p, 0).r * exp(-u_collapse * moved) + rate * still;
  o_charge = vec4(clamp(c, 0.0, 1.0), 0.0, 0.0, 1.0);
}
