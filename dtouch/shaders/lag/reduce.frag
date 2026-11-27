// browser-shared: dtouch/shaders/lag (README there).
// The most motion energy over a block of the flow grid: one output texel per
// block. The host draws it twice: into the cell grid (tiles, and the centre
// of motion for rings) and into the bands (rows).
in vec2 v_uv;
layout(location = 0) out vec4 o;
uniform sampler2D u_src;      // the flow unit's energy, 0..1
uniform vec2 u_blocks;        // the target's size in texels
void main() {
  vec2 sz = vec2(textureSize(u_src, 0));
  vec2 cell = floor(v_uv * u_blocks);
  ivec2 lo = ivec2(floor(cell * sz / u_blocks));
  ivec2 hi = ivec2(ceil((cell + 1.0) * sz / u_blocks));
  float m = 0.0;
  for (int y = lo.y; y < hi.y; y++) {
    for (int x = lo.x; x < hi.x; x++) {
      m = max(m, texelFetch(u_src, ivec2(x, y), 0).r);
    }
  }
  o = vec4(m, 0.0, 0.0, 1.0);
}
