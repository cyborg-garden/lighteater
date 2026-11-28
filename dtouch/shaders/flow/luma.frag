// browser-shared: dtouch/shaders/flow (README there).
// Pass 0, for a host whose camera is already a texture: the picture's
// Rec. 601 luma at the flow grid. 4x4 bilinear taps spread evenly over each
// output texel's footprint, so sensor noise is averaged, not point sampled.
uniform sampler2D u_src;      // the camera picture, linear filter, any size
uniform vec2 u_texel;         // one output texel in uv: 1 / target size
in vec2 v_uv;
layout(location = 0) out vec4 o;
void main() {
  float s = 0.0;
  for (int j = 0; j < 4; j++) {
    for (int i = 0; i < 4; i++) {
      vec2 off = (vec2(float(i), float(j)) + 0.5) * 0.25 - 0.5;
      s += dot(texture(u_src, v_uv + off * u_texel).rgb, vec3(0.299, 0.587, 0.114));
    }
  }
  o = vec4(s * 0.0625, 0.0, 0.0, 1.0);
}
