// browser-shared: dtouch/shaders/chrome (README there).
// The full-screen triangle every chrome pass draws (attribute-less, by
// gl_VertexID). v_uv is 0..1 over the target, y down the picture: the
// hosts upload and read back with row 0 at uv.y = 0.
out vec2 v_uv;
void main() {
  vec2 p = vec2(float((gl_VertexID << 1) & 2), float(gl_VertexID & 2));
  v_uv = p;
  gl_Position = vec4(p * 2.0 - 1.0, 0.0, 1.0);
}
