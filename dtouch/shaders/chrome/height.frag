// browser-shared: dtouch/shaders/chrome (README there).
// One step of the metal at the sim size, RGBA16F ping-pong:
//   r  the metal's height, 0..1 (0 is the void)
//   g  the wave's height, b its velocity (motion ripples)
//   a  the crease: how far the height sits from its ring average
// The host prepends flow.glsl (u_flow, flowAt, flowSpeed).
in vec2 v_uv;
layout(location = 0) out vec4 o_state;

uniform sampler2D u_state;   // the last step
uniform sampler2D u_src;     // r: the body's height this frame, 0..1
uniform vec2 u_texel;        // one sim texel in uv
uniform float u_dt;          // this step, s
uniform float u_keep;        // what metal off the body keeps this step
uniform float u_rise;        // the most the height rises this step
uniform float u_slide;       // texels the metal runs along its own slope
uniform float u_drag;        // how much the flow carries the metal
uniform float u_c2;          // wave speed squared, texels per step (< 0.5)
uniform float u_waveKeep;    // what a ripple keeps this step
uniform float u_push;        // motion's push, per flow texel a second, per step
uniform float u_spring;      // pulls a dent back level, per step
uniform float u_deadband;    // motion under this (flow texels a second) pushes nothing
uniform float u_creaseR;     // the crease ring's radius, texels

vec4 at(vec2 uv) { return texture(u_state, uv); }

void main() {
  vec2 t = u_texel;
  vec4 c = at(v_uv);
  vec4 l = at(v_uv - vec2(t.x, 0.0));
  vec4 r = at(v_uv + vec2(t.x, 0.0));
  vec4 u = at(v_uv - vec2(0.0, t.y));
  vec4 d = at(v_uv + vec2(0.0, t.y));

  // where this texel's metal comes from: up its own slope (the metal runs
  // downhill), and back along the flow (it travels with the performer)
  vec2 slope = vec2(r.r - l.r, d.r - u.r) * 0.5;
  vec2 from = v_uv + slope * u_slide * t - flowAt(v_uv) * u_dt * u_drag;
  vec4 a = 0.5 * at(from)
         + 0.125 * (at(from + vec2(t.x, 0.0)) + at(from - vec2(t.x, 0.0))
                  + at(from + vec2(0.0, t.y)) + at(from - vec2(0.0, t.y)));

  // pour: the body's height, reached at a limited rate; off the body the
  // metal it left behind fades by u_keep
  float src = texture(u_src, v_uv).r;
  float h = max(a.r * u_keep, min(src, a.r + u_rise));

  // ripple: a damped wave the motion pushes down where it moves; the
  // spring levels the dent once the motion stops, which sends the last ring
  float lap = l.g + r.g + u.g + d.g - 4.0 * c.g;
  float vel = (c.b + u_c2 * lap - u_spring * c.g - u_push * max(flowSpeed(v_uv) - u_deadband, 0.0))
            * u_waveKeep;
  float w = clamp(c.g + vel, -1.0, 1.0);

  // crease: the last height against its ring average, turns smooth blobs
  // into folded ridges in the shade
  float ring = 0.0;
  for (int k = 0; k < 8; k++) {
    float ang = float(k) * 0.7853982;
    ring += at(v_uv + vec2(cos(ang), sin(ang)) * u_creaseR * t).r;
  }
  float crease = abs(c.r - ring * 0.125);

  o_state = vec4(h, w, clamp(vel, -1.0, 1.0), crease);
}
