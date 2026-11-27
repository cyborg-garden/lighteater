// browser-shared: dtouch/shaders/history (README there).
// The history write's full-screen triangle (attribute-less, by gl_VertexID).
// One oversized triangle covers the viewport; v_uv is 0..1 over the visible
// area, so drawn through a tile's viewport it spans that tile.
out vec2 v_uv;
void main() {
  vec2 p = vec2(float((gl_VertexID << 1) & 2), float(gl_VertexID & 2));
  v_uv = p;
  gl_Position = vec4(p * 2.0 - 1.0, 0.0, 1.0);
}
