// browser-shared: dtouch/shaders/flow (README there).
// Pass 7: the three published textures, in one draw to three targets.
//
// flow (location 0, r g: uv per second). Per texel: pick.frag's estimate;
// inside the matte, as far as that estimate is unsure, the fill (below); a
// temporal mix with last frame's flow, as distances (texels a frame) so one
// odd frame time scales one frame only; exactly zero under the speed floor.
//
// The fill, only with a matte (u_fill 1): the least-squares motion of the
// edges that moved around this texel, taken by the share of the edges
// around it that moved at all (spread.frag, bilinear from the fill grid).
// It carries a body's motion from its edge into its flat inside and leaves
// a still body next to a mover alone.
//
// energy (location 1, r: 0..1), a decaying map of where motion was:
// max(speed / full, energy * decay), exactly zero under u_energyFloor.
//
// charge (location 2, r: 0..1), how long each part of the matte has held
// still. Where nothing stirs it fills at 1 / u_tau a second inside the
// matte and drains at the same rate outside it; where something stirs it
// collapses by exp(-u_collapse * stir). Stir is the fine texels moved this
// frame, or u_evidenceStep times the evidence of change (the fine scale's,
// or the fill's share), whichever is more.
uniform sampler2D u_pick;       // pick.frag
uniform sampler2D u_fillFlow;   // spread.frag
uniform sampler2D u_prevFlow;   // location 0, last frame
uniform sampler2D u_prevEnergy; // location 1, last frame
uniform sampler2D u_prevCharge; // location 2, last frame
uniform sampler2D u_mask;       // the matte; on where it is over one half
uniform int u_fill;             // 1: there is a matte. 0: none, everywhere counts as on
uniform float u_mix;            // how much of the new estimate each frame
uniform float u_floor;          // the speed floor, fine texels a frame
uniform float u_dt;             // seconds
uniform float u_lastDt;         // the last frame's, seconds
uniform float u_energyFull;     // fine texels per reference frame that read as 1
uniform float u_energyDecay;    // kept per reference frame
uniform float u_refFps;         // the reference frame rate
uniform float u_energyFloor;
uniform float u_tau;            // seconds for charge to go from 0 to 1
uniform float u_collapse;
uniform float u_evidenceStep;   // fine texels: what full evidence of change counts as
in vec2 v_uv;
layout(location = 0) out vec4 o_flow;
layout(location = 1) out vec4 o_energy;
layout(location = 2) out vec4 o_charge;

void main() {
  ivec2 p = ivec2(gl_FragCoord.xy);
  vec2 size = vec2(textureSize(u_pick, 0));
  vec4 pk = texelFetch(u_pick, p, 0);
  vec2 sel = pk.rg;
  float evidence = pk.a;
  bool on = u_fill == 0 || texture(u_mask, v_uv).r > 0.5;
  if (u_fill == 1 && on) {
    // bilinear over the fill grid, whose texel (i, j) sits over fine texels
    // (4i..4i+3, 4j..4j+3)
    ivec2 n = textureSize(u_fillFlow, 0) - 1;
    vec2 c = (vec2(p) + 0.5) * 0.25 - 0.5;
    ivec2 i0 = ivec2(floor(c));
    vec2 f = c - vec2(i0);
    vec3 fill = mix(mix(texelFetch(u_fillFlow, clamp(i0, ivec2(0), n), 0).rgb,
                        texelFetch(u_fillFlow, clamp(i0 + ivec2(1, 0), ivec2(0), n), 0).rgb, f.x),
                    mix(texelFetch(u_fillFlow, clamp(i0 + ivec2(0, 1), ivec2(0), n), 0).rgb,
                        texelFetch(u_fillFlow, clamp(i0 + ivec2(1, 1), ivec2(0), n), 0).rgb, f.x), f.y);
    sel = mix(sel, fill.rg, (1.0 - pk.b) * fill.b);
    evidence = max(evidence, fill.b);
  }
  vec2 mixed = mix(texelFetch(u_prevFlow, p, 0).rg * (u_lastDt / u_dt),
                   sel / (size * u_dt), u_mix);
  float gate = smoothstep(u_floor, 2.0 * u_floor,
                          max(length(mixed * size) * u_dt, length(sel)));
  vec2 flow = mixed * gate;
  o_flow = vec4(flow, 0.0, 1.0);

  float moved = length(flow * size) * u_dt;          // fine texels, this frame
  float e = min(moved / (u_dt * u_refFps * u_energyFull), 1.0);
  e = max(e, texelFetch(u_prevEnergy, p, 0).r * pow(u_energyDecay, u_dt * u_refFps));
  if (e < u_energyFloor) e = 0.0;
  o_energy = vec4(e, 0.0, 0.0, 1.0);

  float stir = max(moved, u_evidenceStep * evidence);
  float still = 1.0 - smoothstep(0.0, 2.0 * u_floor, stir);
  float rate = (on ? 1.0 : -1.0) * u_dt / u_tau;
  float c = texelFetch(u_prevCharge, p, 0).r * exp(-u_collapse * stir) + rate * still;
  o_charge = vec4(clamp(c, 0.0, 1.0), 0.0, 0.0, 1.0);
}
