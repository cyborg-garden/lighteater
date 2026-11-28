// browser-shared: dtouch/shaders/flow (README there).
// Pass 6, only with a matte, in two draws: the fill, solved per fill texel.
// It gathers tensor.frag's two targets over the texel's neighbourhood with
// a wide Gaussian (one axis a draw, mirrored at the border like blur.frag)
// and solves.
//
// u_stage 0, rows: both of tensor.frag's targets, blurred along x, to two
//   targets laid out as tensor.frag's.
// u_stage 1, columns: stage 0's two targets, blurred along y, then solved:
//   r g  the least-squares motion of the edges that moved around it, in
//        fine texels a frame
//   b    the share of the edge energy around it that moved, ramped over
//        u_fillShare (0..1)
uniform sampler2D u_src;      // tensor.frag (or stage 0), location 0
uniform sampler2D u_more;     // tensor.frag (or stage 0), location 1
uniform int u_stage;
uniform float u_sigma;        // in fill texels
uniform int u_radius;
uniform vec2 u_fillShare;     // share of the edges that moved: 0 under x, 1 over y
uniform float u_fillReg;      // the least-squares floor, as a share of the moving edge energy
layout(location = 0) out vec4 o;
layout(location = 1) out vec4 o_more;
void main() {
  ivec2 p = ivec2(gl_FragCoord.xy);
  ivec2 n = textureSize(u_src, 0) - 1;
  ivec2 dir = u_stage == 0 ? ivec2(1, 0) : ivec2(0, 1);
  float k = -0.5 / (u_sigma * u_sigma);
  vec4 s = vec4(0.0);
  vec2 t = vec2(0.0);
  float wsum = 0.0;
  for (int i = -u_radius; i <= u_radius; i++) {
    ivec2 q = abs(p + dir * i);
    q = n - abs(n - q);
    float w = exp(k * float(i * i));
    s += w * texelFetch(u_src, q, 0);
    t += w * texelFetch(u_more, q, 0).rg;
    wsum += w;
  }
  s /= wsum;
  t /= wsum;
  if (u_stage == 0) {
    o = s;
    o_more = vec4(t, 0.0, 1.0);
    return;
  }
  float moving = s.r + s.b;
  float lam = moving * u_fillReg + 1e-12;
  float a = s.r + lam;
  float d = s.b + lam;
  vec2 fit = vec2(d * t.x - s.g * t.y, a * t.y - s.g * t.x) / (a * d - s.g * s.g);
  float share = smoothstep(u_fillShare.x, u_fillShare.y, moving / (max(s.a, moving) + 1e-12));
  o = vec4(fit, share, 1.0);
  o_more = vec4(0.0);
}
