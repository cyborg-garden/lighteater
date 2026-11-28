// browser-shared: dtouch/shaders/lag (README there).
// The picture small, for the layers: four linear taps of the output picture
// across each texel's footprint. Red is its luminance, green its alpha
// (out.frag's mark of the late body). blur.frag smooths both after.
in vec2 v_uv;
layout(location = 0) out vec4 o;
uniform sampler2D u_pic;      // the picture at the output size, RGBA, linear
uniform vec2 u_quarter;       // a quarter of this target's texel, in uv
void main() {
  vec3 w = vec3(0.2126, 0.7152, 0.0722);
  vec2 h = u_quarter;
  vec4 a = texture(u_pic, v_uv + vec2(-h.x, -h.y));
  vec4 b = texture(u_pic, v_uv + vec2(h.x, -h.y));
  vec4 c = texture(u_pic, v_uv + vec2(-h.x, h.y));
  vec4 d = texture(u_pic, v_uv + vec2(h.x, h.y));
  float l = dot(a.rgb, w) + dot(b.rgb, w) + dot(c.rgb, w) + dot(d.rgb, w);
  o = vec4(0.25 * l, 0.25 * (a.a + b.a + c.a + d.a), 0.0, 1.0);
}
