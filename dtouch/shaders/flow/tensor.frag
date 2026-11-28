// browser-shared: dtouch/shaders/flow (README there).
// Pass 5, only with a matte: the edges inside the matte, summed onto the
// fill grid (each fill texel covers 4x4 fine texels; an odd last fine row
// is left out). An edge is a texel whose gradient clears u_structure; its
// energy is the outer product of its gradient.
//   location 0  r g b  the energy (xx, xy, yy) of the edges that moved,
//                      each by how sure its flow is
//               a      the energy (xx + yy) of every edge
//   location 1  r g    the moving edges' energy applied to their own flow
uniform sampler2D u_grad;       // grad.frag at the fine grid
uniform sampler2D u_pick;       // pick.frag
uniform sampler2D u_mask;       // the matte; on where it is over one half
uniform vec2 u_structure;       // luma per texel: no edge under x, a full one over y
layout(location = 0) out vec4 o;
layout(location = 1) out vec4 o_flow;
void main() {
  ivec2 base = ivec2(gl_FragCoord.xy) * 4;
  vec2 size = vec2(textureSize(u_grad, 0));
  vec4 s = vec4(0.0);
  vec2 t = vec2(0.0);
  for (int j = 0; j < 4; j++) {
    for (int i = 0; i < 4; i++) {
      ivec2 q = base + ivec2(i, j);
      if (textureLod(u_mask, (vec2(q) + 0.5) / size, 0.0).r > 0.5) {
        vec2 g = texelFetch(u_grad, q, 0).rg;
        vec4 pk = texelFetch(u_pick, q, 0);
        vec3 e = smoothstep(u_structure.x, u_structure.y, length(g))
               * vec3(g.x * g.x, g.x * g.y, g.y * g.y);
        vec3 m = pk.b * e;
        s += vec4(m, e.x + e.z);
        t += vec2(m.x * pk.r + m.y * pk.g, m.y * pk.r + m.z * pk.g);
      }
    }
  }
  o = s * 0.0625;
  o_flow = vec4(t * 0.0625, 0.0, 1.0);
}
