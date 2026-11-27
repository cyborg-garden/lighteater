// browser-shared: dtouch/shaders/history (README there).
// The write: one frame into one tile of the atlas. The host sets the
// viewport to the tile's rectangle and draws quad.vert, so v_uv spans the
// source. Four taps, u_tap away from the centre on each axis, average the
// source down; the host sets u_tap to a quarter of a tile texel on an axis
// where the source is larger than the tile, and to zero where it is not.
uniform sampler2D u_src;
uniform vec2 u_tap;
in vec2 v_uv;
layout(location = 0) out vec4 o;
void main() {
  o = 0.25 * (texture(u_src, v_uv + vec2(-u_tap.x, -u_tap.y))
            + texture(u_src, v_uv + vec2(u_tap.x, -u_tap.y))
            + texture(u_src, v_uv + vec2(-u_tap.x, u_tap.y))
            + texture(u_src, v_uv + vec2(u_tap.x, u_tap.y)));
}
