// browser-shared: dtouch/shaders/flow (README there).
// Pass 3, per scale: least-squares flow over a square window, weighted by
// the evidence and regularised by u_lambda (with one texel in the window
// this is -it * g / (dot(g, g) + lambda)).
//   r, g  flow in this scale's texels a frame
//   b     the window's evidence, 0..1
// A window with no evidence sums to exactly zero flow.
uniform sampler2D u_grad;     // grad.frag
uniform float u_lambda;
uniform float u_maxStep;      // clamp, this scale's texels a frame
uniform int u_window;         // radius: 2 is 5x5
layout(location = 0) out vec4 o;
void main() {
  ivec2 p = ivec2(gl_FragCoord.xy);
  ivec2 n = textureSize(u_grad, 0) - 1;
  float sxx = 0.0;
  float sxy = 0.0;
  float syy = 0.0;
  float sxt = 0.0;
  float syt = 0.0;
  float sw = 0.0;
  for (int j = -u_window; j <= u_window; j++) {
    for (int i = -u_window; i <= u_window; i++) {
      vec4 g = texelFetch(u_grad, clamp(p + ivec2(i, j), ivec2(0), n), 0);
      vec2 wg = g.a * g.rg;
      sxx += wg.x * g.r;
      sxy += wg.x * g.g;
      syy += wg.y * g.g;
      sxt += wg.x * g.b;
      syt += wg.y * g.b;
      sw += g.a;
    }
  }
  float a = sxx + u_lambda;
  float c = syy + u_lambda;
  float det = a * c - sxy * sxy;
  vec2 f = vec2(sxy * syt - c * sxt, sxy * sxt - a * syt) / det;
  f *= min(1.0, u_maxStep / max(length(f), 1e-6));
  o = vec4(f, min(sw, 1.0), 1.0);
}
