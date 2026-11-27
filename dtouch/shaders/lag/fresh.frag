// browser-shared: dtouch/shaders/lag (README there).
// Fresh motion: where things moved lately and have not held still since.
// The flow unit's energy (where motion was) times one minus its charge (how
// long that part has held still), so a body that stops comes back to now
// as its charge fills, in about 1.5 s, not when the energy has decayed.
// Same size as the flow grid.
in vec2 v_uv;
layout(location = 0) out vec4 o;
uniform sampler2D u_energy;
uniform sampler2D u_charge;
void main() {
  ivec2 p = ivec2(v_uv * vec2(textureSize(u_energy, 0)));
  float e = texelFetch(u_energy, p, 0).r;
  float c = texelFetch(u_charge, p, 0).r;
  o = vec4(e * (1.0 - c), 0.0, 0.0, 1.0);
}
