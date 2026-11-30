// browser-shared: dtouch/shaders/history (README there).
// The write: one frame into one tile of the atlas. The host sets the
// viewport to the tile's rectangle and draws quad.vert, so v_uv spans the
// source. u_taps.x by u_taps.y bilinear taps (whole numbers held in floats,
// 1 to 4 on each axis), u_tapStep apart and centred on v_uv, are averaged.
// The host picks both per axis from the source's size over the tile's
// (README, Writing). textureLod at level 0: the taps are placed for the
// source's full-size level.
uniform sampler2D u_src;
uniform vec2 u_taps;
uniform vec2 u_tapStep;
in vec2 v_uv;
layout(location = 0) out vec4 o;

// The sum of one row of taps, starting at p.
vec4 tapRow(vec2 p) {
  vec4 s = textureLod(u_src, p, 0.0);
  if (u_taps.x > 1.5) s += textureLod(u_src, p + vec2(u_tapStep.x, 0.0), 0.0);
  if (u_taps.x > 2.5) s += textureLod(u_src, p + vec2(2.0 * u_tapStep.x, 0.0), 0.0);
  if (u_taps.x > 3.5) s += textureLod(u_src, p + vec2(3.0 * u_tapStep.x, 0.0), 0.0);
  return s;
}

void main() {
  vec2 first = v_uv - 0.5 * (u_taps - 1.0) * u_tapStep;
  vec4 sum = tapRow(first);
  if (u_taps.y > 1.5) sum += tapRow(first + vec2(0.0, u_tapStep.y));
  if (u_taps.y > 2.5) sum += tapRow(first + vec2(0.0, 2.0 * u_tapStep.y));
  if (u_taps.y > 3.5) sum += tapRow(first + vec2(0.0, 3.0 * u_tapStep.y));
  o = sum / (u_taps.x * u_taps.y);
}
