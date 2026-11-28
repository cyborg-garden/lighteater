// browser-shared: dtouch/shaders/lag (README there).
// One axis of a Gaussian blur on the red and green channels, same size in
// and out. The host draws it across, then down: to spread the motion energy
// wide for the smooth shape (red only), and to smooth the small picture for
// the layers (red and green). Taps past the edge read the edge texel.
in vec2 v_uv;
layout(location = 0) out vec4 o;
uniform sampler2D u_src;
uniform vec2 u_dir;           // (1, 0) across, (0, 1) down
uniform float u_sigma;        // texels
void main() {
  ivec2 sz = textureSize(u_src, 0);
  ivec2 p = ivec2(v_uv * vec2(sz));
  ivec2 dir = ivec2(u_dir);
  int r = int(ceil(2.5 * u_sigma));
  vec2 acc = vec2(0.0);
  float wsum = 0.0;
  for (int i = -r; i <= r; i++) {
    ivec2 q = clamp(p + dir * i, ivec2(0), sz - 1);
    float w = exp(-0.5 * float(i * i) / (u_sigma * u_sigma));
    acc += w * texelFetch(u_src, q, 0).rg;
    wsum += w;
  }
  o = vec4(acc / wsum, 0.0, 1.0);
}
