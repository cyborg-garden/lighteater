// browser-shared: dtouch/shaders/chrome (README there).
// The growth: spines and tendrils of metal reaching out of the body, at
// the sim size, RGBA16F ping-pong:
//   r  the grown metal's height profile, 0..1, changing at a limited rate
// Each texel walks back along the growth's direction (out of the body,
// bent by a slow curl, a droop and the motion) toward the body, stepping
// by its signed distance, so it lands on the rim. Spines root where the
// rim crosses the edges of a slowly drifting cell pattern: a texel is
// metal when it lands within the spine's half width of that crossing,
// measured along the rim, and the width narrows to a point at the spine's
// length and before the picture's edge. Each spine has its own length,
// which grows and draws back slowly. Small pieces the host finds floating
// free of the body (u_keep) fade out. The host prepends flow.glsl (its
// samplers u_flow, u_energy and u_charge; this pass reads flowAt and
// flowEnergy).
in vec2 v_uv;
layout(location = 0) out vec4 o_grow;

uniform sampler2D u_grow;    // the last frame's growth
uniform sampler2D u_sd;      // r: signed distance to the body / u_sdMax, < 0 inside
uniform sampler2D u_state;   // r: the metal's height; spines root only in metal
uniform sampler2D u_keep;    // r: 0 where a small piece of last frame's growth floats free
uniform vec2 u_texel;        // one sim texel in uv
uniform float u_sdMax;       // texels the signed distance spans
uniform float u_reach;       // the longest spine, texels; 0 grows nothing
uniform float u_surge;       // how much recent motion lengthens a spine
uniform float u_sprout;      // how much recent motion wakes a resting spine
uniform float u_sweep;       // how far motion bends the spines, s
uniform float u_curl;        // how far the slow curl bends them
uniform float u_droop;       // how far they hang down
uniform float u_width;       // a spine's half width at its root, texels
uniform float u_rest;        // the share of spines resting (not grown) at a time
uniform float u_cell;        // the cell pattern's size, texels: about the spacing of spines
uniform float u_breath;      // each spine's breathing, a share of its length
uniform float u_phase;       // the breathing's clock, cycles
uniform float u_crawl;       // the crawl's clock, cycles
uniform float u_rise;        // the most the growth rises this frame
uniform float u_fall;        // the most it falls this frame
uniform float u_root;        // the metal height a spine needs to root in (the void's)
uniform float u_ragged;      // how unevenly a spine's width runs along the rim, a share of u_width

const float TAU = 6.2831853;
const int STEPS = 18;
const float SHEET = 0.35;

float sdAt(vec2 uv) { return texture(u_sd, uv).r * u_sdMax; }

vec2 hash2(vec2 p) {
  p = vec2(dot(p, vec2(127.1, 311.7)), dot(p, vec2(269.5, 183.3)));
  return fract(sin(p) * 43758.5453);
}

// a slow, smooth swirl: the curl of three drifting waves
vec2 curl(vec2 p) {
  vec2 c = vec2(0.0);
  vec2 k0 = vec2(0.071, 0.043);
  vec2 k1 = vec2(-0.052, 0.067);
  vec2 k2 = vec2(0.029, -0.083);
  c += cos(dot(k0, p) + TAU * u_crawl * 0.3) * vec2(k0.y, -k0.x) / length(k0);
  c += cos(dot(k1, p) + TAU * u_crawl * 0.4 + 2.0) * vec2(k1.y, -k1.x) / length(k1);
  c += cos(dot(k2, p) + TAU * u_crawl * 0.25 + 4.0) * vec2(k2.y, -k2.x) / length(k2);
  return c * 0.577;
}

// the unit direction out of the body at uv
vec2 outward(vec2 uv) {
  vec2 t = u_texel;
  vec2 n = vec2(sdAt(uv + vec2(t.x, 0.0)) - sdAt(uv - vec2(t.x, 0.0)),
                sdAt(uv + vec2(0.0, t.y)) - sdAt(uv - vec2(0.0, t.y)));
  return n / max(length(n), 1e-4);
}

// smooth value noise, 0..1, about one feature per unit
float vnoise(vec2 p) {
  vec2 i = floor(p);
  vec2 f = fract(p);
  f = f * f * (3.0 - 2.0 * f);
  return mix(mix(hash2(i).x, hash2(i + vec2(1.0, 0.0)).x, f.x),
             mix(hash2(i + vec2(0.0, 1.0)).x, hash2(i + vec2(1.0, 1.0)).x, f.x), f.y);
}

// a cell's point, drifting slowly about the cell's middle
vec2 cellPoint(vec2 cell) {
  vec2 h = hash2(cell);
  return cell + 0.5 + 0.35 * vec2(sin(TAU * (u_crawl * (0.5 + h.x) + h.y)),
                                  cos(TAU * (u_crawl * (0.5 + h.y) + h.x)));
}

void main() {
  vec2 t = u_texel;
  float prev = texture(u_grow, v_uv).r;
  float sd0 = sdAt(v_uv);
  float g = 0.0;
  float most = min(u_reach * (1.0 + u_surge), u_sdMax);
  if (u_reach > 0.5 && sd0 < most) {
    // walk back toward the body; px is the position in texels, s the way
    // walked
    vec2 px = v_uv / t;
    float s = 0.0;
    float d = sd0;
    for (int i = 0; i < STEPS; i++) {
      if (d < 0.4 || s > most) break;
      vec2 uv = px * t;
      vec2 n = outward(uv);
      vec2 v = n + u_curl * curl(px) + vec2(0.0, u_droop) - u_sweep * flowAt(uv) * vec2(1.0, t.x / t.y);
      // never walk back away from the body
      float lv = max(length(v), 1e-4);
      v += n * max(0.5 * lv - dot(v, n), 0.0);
      float stp = max(d * 0.85, 0.5);
      px -= normalize(v) * stp;
      s += stp;
      d = sdAt(px * t);
    }
    if (d < 1.5) {
      // the cell edge nearest where it lands: the two nearest points, and
      // the distance to the line halfway between them
      vec2 c = px / u_cell;
      vec2 ci = floor(c);
      vec2 a = vec2(0.0);
      vec2 b = vec2(0.0);
      vec2 ca = vec2(0.0);
      vec2 cb = vec2(0.0);
      float fa = 1e9;
      float fb = 1e9;
      for (int j = -1; j <= 1; j++) {
        for (int k = -1; k <= 1; k++) {
          vec2 cell = ci + vec2(float(j), float(k));
          vec2 p = cellPoint(cell);
          float dd = dot(c - p, c - p);
          if (dd < fa) {
            fb = fa; b = a; cb = ca;
            fa = dd; a = p; ca = cell;
          } else if (dd < fb) {
            fb = dd; b = p; cb = cell;
          }
        }
      }
      float across = abs(dot(c - 0.5 * (a + b), normalize(b - a))) * u_cell;
      vec2 root = px * t;
      vec2 nr = outward(root);
      // the spine's own nature, the same from either side of its edge
      vec2 h = hash2(ca + cb + 0.37 * abs(ca - cb));
      float surge = flowEnergy(root);
      // each spine grows and draws back on its own slow cycle; recent
      // motion wakes it
      float wake = 0.5 + 0.5 * sin(TAU * (0.6 * u_crawl * (0.5 + h.y) + h.x));
      float grown = clamp((wake - u_rest) / (1.0 - u_rest) + u_sprout * surge, 0.0, 1.0);
      float len = u_reach * (0.35 + 0.65 * h.y) * sqrt(grown)
                * (1.0 + u_breath * sin(TAU * (u_phase + h.x)))
                * (1.0 + u_surge * surge);
      float q = s / max(len, 1e-3);
      // the spine narrows to a point at its length, and to a point before
      // the picture's edge too, so fold.frag's fade at the edge never
      // slices it into a flat-ended stub
      vec2 e0 = min(v_uv, 1.0 - v_uv);
      float w = u_width * (0.75 + 0.5 * h.x) * sqrt(max(1.0 - q, 0.0))
              * smoothstep(0.02, 0.12, min(e0.x, e0.y));
      // the distance from the spine's middle along the rim: the distance
      // to the edge, shifted unevenly along the rim, over the sine of the
      // angle between edge and rim (at least SHEET). An edge lying along
      // a straight rim would otherwise grow one wide sheet that ends in a
      // flat line, a brick; this way it grows a few uneven points
      float along = abs(across + u_ragged * u_width * (vnoise(px / 5.0) - 0.5))
                  / max(abs(dot(normalize(b - a), vec2(-nr.y, nr.x))), SHEET);
      float r = along / max(w, 1e-3);
      float tube = sqrt(max(1.0 - r * r, 0.0));
      // the metal a few texels in from where it lands (the rim itself is
      // where the metal thins out): spines root only in metal that shows,
      // so none floats free of a limb too thin to see. They fade a few
      // texels into the body, so they never stud its middle, and away
      // from the picture's edge, where fold.frag fades the metal out
      float metal = texture(u_state, root - nr * 5.0 * t).r;
      vec2 e = min(root, 1.0 - root);
      // a spine thinner than about 1.5 texels ends there rather than
      // crumbling into dashes under the shade
      g = tube * mix(1.0, 0.8, min(q, 1.0)) * step(0.001, len)
        * smoothstep(u_root, u_root + 0.08, metal)
        * (1.0 - smoothstep(2.0, 6.0, -sd0))
        * smoothstep(0.05, 0.11, min(e.x, e.y))
        * smoothstep(1.0, 2.0, w);
      // a small piece the host found floating free of the body last
      // frame (where neighbouring walks land on different edges) fades
      // out instead of drifting about as a ring or a dash
      g *= texture(u_keep, v_uv).r;
    }
  }
  // a spine fades in and draws back over a few frames at least, so a
  // fast dance cannot blink it
  o_grow = vec4(prev + clamp(g - prev, -u_fall, u_rise), 0.0, 0.0, 1.0);
}
