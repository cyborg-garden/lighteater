// browser-shared: dtouch/shaders/lag (README there).
// The picture's luminance, small: four linear taps of the output picture
// across each texel's footprint, for the lines layer's height field.
// blur.frag smooths it after.
in vec2 v_uv;
layout(location = 0) out vec4 o;
uniform sampler2D u_pic;      // the picture at the output size, RGB, linear
uniform vec2 u_quarter;       // a quarter of this target's texel, in uv
void main() {
  vec3 w = vec3(0.2126, 0.7152, 0.0722);
  vec2 h = u_quarter;
  float l = dot(texture(u_pic, v_uv + vec2(-h.x, -h.y)).rgb, w)
          + dot(texture(u_pic, v_uv + vec2(h.x, -h.y)).rgb, w)
          + dot(texture(u_pic, v_uv + vec2(-h.x, h.y)).rgb, w)
          + dot(texture(u_pic, v_uv + vec2(h.x, h.y)).rgb, w);
  o = vec4(0.25 * l, 0.0, 0.0, 1.0);
}
