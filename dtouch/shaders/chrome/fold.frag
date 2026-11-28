// browser-shared: dtouch/shaders/chrome (README there).
// The mirror fold and the surface, at the sim size, RGBA16F:
//   r  the surface the shade lights: height + crease + ripple
//   g  the metal's height after the fold (what the void cuts)
// A fold is a union: the metal and its mirror about the seam, so both
// sides of the performer show and a raised arm raises its twin. The
// growth (grow.frag) joins the metal first, blended in at its root, so it
// folds with it.
in vec2 v_uv;
layout(location = 0) out vec4 o_surf;

uniform sampler2D u_state;
uniform vec2 u_seam;         // the fold's centre, uv (the performer's centroid)
uniform vec3 u_foldW;        // weights of off, 2-way and 4-way, summing to 1
uniform float u_crease;      // how much the crease folds the surface
uniform float u_ripple;      // how much the wave moves the surface
uniform sampler2D u_grow;    // r: the growth's height profile, 0..1
uniform float u_growH;       // the growth's height; 0 leaves the metal as it is
uniform vec2 u_texel;        // one sim texel in uv

// the growth softened over about three texels: each texel of it lands on
// the rim on its own, so unsoftened its edges crumble under the shade
float growAt(vec2 uv) {
  vec2 o = 1.25 * u_texel;
  float g = 0.25 * texture(u_grow, uv).r;
  g += 0.125 * (texture(u_grow, uv + vec2(o.x, 0.0)).r + texture(u_grow, uv - vec2(o.x, 0.0)).r
              + texture(u_grow, uv + vec2(0.0, o.y)).r + texture(u_grow, uv - vec2(0.0, o.y)).r);
  g += 0.0625 * (texture(u_grow, uv + o).r + texture(u_grow, uv - o).r
               + texture(u_grow, uv + vec2(o.x, -o.y)).r + texture(u_grow, uv - vec2(o.x, -o.y)).r);
  return g;
}

vec4 at(vec2 uv) {
  if (uv.x < 0.0 || uv.x > 1.0 || uv.y < 0.0 || uv.y > 1.0) return vec4(0.0);
  vec4 s = texture(u_state, uv);
  if (u_growH > 0.0) {
    // a smooth union: where a spine meets the body the two blend into a
    // fillet, as poured metal would; only where both are metal
    float g = growAt(uv) * u_growH;
    float k = 0.12;
    float w = max(k - abs(s.r - g), 0.0) / k;
    s.r = max(s.r, g) + w * w * k * 0.25 * smoothstep(0.02, 0.15, min(s.r, g));
  }
  return s;
}

// a sample fades out near the picture's edge, so metal cut by the frame
// (a head above the top, a twin past the side) ends round, not in a hard
// straight line along it
vec4 faded(vec2 uv) {
  vec2 e = min(uv, 1.0 - uv);
  return at(uv) * smoothstep(0.0, 0.08, min(e.x, e.y));
}

// the higher of two metals, blended over a narrow band so the seam where
// they meet is a soft ridge, not a step
vec4 union2(vec4 a, vec4 b) {
  float k = smoothstep(-0.05, 0.05, b.r - a.r);
  vec4 m = mix(a, b, k);
  m.r = max(a.r, b.r) + 0.05 * k * (1.0 - k);
  return m;
}

void main() {
  vec2 mx = vec2(2.0 * u_seam.x - v_uv.x, v_uv.y);
  vec2 my = vec2(v_uv.x, 2.0 * u_seam.y - v_uv.y);
  vec4 f0 = faded(v_uv);
  vec4 f2 = f0;
  vec4 f4 = f0;
  if (u_foldW.y + u_foldW.z > 0.0) f2 = union2(f0, faded(mx));
  if (u_foldW.z > 0.0) f4 = union2(f2, union2(faded(my), faded(2.0 * u_seam - v_uv)));
  vec4 s = f0 * u_foldW.x + f2 * u_foldW.y + f4 * u_foldW.z;
  float surface = s.r + u_crease * s.a + u_ripple * s.g;
  o_surf = vec4(surface, s.r, 0.0, 1.0);
}
