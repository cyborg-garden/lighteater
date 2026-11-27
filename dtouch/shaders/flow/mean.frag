// browser-shared: dtouch/shaders/flow (README there).
// Pass 0, for a host whose camera is already a texture: the frame mean of
// the luma plane, in two draws. With u_axis (1, 0) each texel of a 1 x H
// target averages its row; with (0, 1) a 1 x 1 target averages that column.
// (A host that has the luma on the CPU writes the mean into the 1 x 1
// texture itself.)
uniform sampler2D u_src;
uniform ivec2 u_axis;
layout(location = 0) out vec4 o;
void main() {
  ivec2 size = textureSize(u_src, 0);
  int n = u_axis.x * size.x + u_axis.y * size.y;
  ivec2 p = ivec2(gl_FragCoord.xy) * (ivec2(1) - u_axis);
  float s = 0.0;
  for (int i = 0; i < n; i++) {
    s += texelFetch(u_src, p + u_axis * i, 0).r;
  }
  o = vec4(s / float(n), 0.0, 0.0, 1.0);
}
