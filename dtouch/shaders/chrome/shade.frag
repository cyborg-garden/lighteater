// browser-shared: dtouch/shaders/chrome (README there).
// The chrome, at the output size: the surface's slope as a normal, two
// soft light bands seen in its reflection, a fresnel rim, and a thin-film
// fringe; black wherever the metal is under the void.
in vec2 v_uv;
layout(location = 0) out vec4 o_color;

uniform sampler2D u_surf;    // r surface, g metal height (fold.frag)
uniform vec2 u_texel;        // one sim texel in uv
uniform float u_relief;      // slope to normal
uniform float u_void;        // metal height below which it is black
uniform float u_voidSoft;    // the width of the edge above it
uniform float u_sheen;       // 0 black chrome .. 1 oil slick
uniform vec3 u_tint;         // the chrome's colour
uniform vec3 u_filmA;        // the fringe's two colours
uniform vec3 u_filmB;
uniform float u_rainbow;     // 0 two-colour fringe .. 1 rainbow film
uniform float u_room;        // the room seen head on: 0 black chrome .. a mirror
uniform float u_drift;       // the light's slow drift, cycles
uniform float u_film;        // the film's slow drift, cycles
uniform float u_expo;        // exposure gain

const float TAU = 6.2831853;

float surf(vec2 uv) { return texture(u_surf, uv).r; }
float depth(vec2 uv) { return texture(u_surf, uv).g; }

float band(float y, float at, float width) {
  float z = (y - at) / width;
  return exp(-z * z);
}

void main() {
  vec2 t = u_texel;
  // a central difference one sim texel wide: continuous across texels,
  // so the highlights do not facet when the surface is upscaled
  vec2 g = vec2(surf(v_uv + vec2(t.x, 0.0)) - surf(v_uv - vec2(t.x, 0.0)),
                surf(v_uv + vec2(0.0, t.y)) - surf(v_uv - vec2(0.0, t.y))) * 0.5;
  vec3 n = normalize(vec3(-g * u_relief, 1.0));
  float metal = texture(u_surf, v_uv).g;
  float body = smoothstep(u_void, u_void + u_voidSoft, metal);

  // the room seen in the metal: dark straight on, a soft sky above, a
  // sharp bright horizon, a key band over it and a dim floor below; the
  // bands bow with r.x like a studio's lights. Sheen warms the upper light
  // toward film A and cools the lower toward film B.
  vec3 r = reflect(vec3(0.0, 0.0, -1.0), n);
  float y = r.y + 0.3 * r.x * r.x + 0.08 * sin(TAU * u_drift);
  float upper = 0.5 * (1.0 - smoothstep(-0.9, 0.1, y)) + 2.2 * band(y, -0.5, 0.12);
  // the horizon is a sharp line on a slope. On metal facing the viewer it
  // is wide and dim, so a flat chest the drift carries it over takes a
  // soft glow, not speckle from the grain of its surface
  float slope = 1.0 - n.z;
  float sloped = smoothstep(0.002, 0.02, slope);
  float horizon = mix(0.15, 3.0, sloped) * band(y, -0.05, mix(0.2, 0.03, sloped));
  float lower = 0.45 * band(y, 0.45, 0.25);
  vec3 warm = mix(u_tint, u_filmA, u_sheen);
  vec3 cool = mix(u_tint, u_filmB, u_sheen);
  // the room head on is lit from above, so a polished metal keeps its form
  vec3 light = u_room * (0.3 + 1.4 * (1.0 - smoothstep(-0.7, 0.7, y))) * u_tint + upper * warm + lower * cool + horizon * u_tint;

  // thin film: the phase runs with the angle, so the fringes ring the
  // slopes and the silhouette; Sheen spreads them inward from the rim
  float ph = 0.15 + (3.0 + 9.0 * u_sheen) * slope + u_film + 0.5 * metal;
  vec3 two = mix(u_filmA, u_filmB, 0.5 + 0.5 * cos(TAU * ph));
  vec3 rain = 0.5 + 0.5 * cos(TAU * (ph + vec3(0.0, 0.33, 0.67)));
  vec3 film = mix(two, rain, u_rainbow);
  float rim = pow(slope, 1.5);
  float fringe = clamp((0.25 + 0.75 * u_sheen) * rim * 3.0 + u_sheen * 0.35, 0.0, 1.0);
  float lum = dot(light, vec3(0.2126, 0.7152, 0.0722));
  vec3 col = mix(light, (lum + 0.9 * rim) * 1.6 * film, fringe) * body;

  // the oil-slick edge: a band of film just inside where the metal meets
  // the void, its phase running with the metal's depth. Only where the
  // metal falls away: metal still pouring in is level, so a body stepping
  // in does not wash over with the film while it rises through the band
  vec2 dg = vec2(depth(v_uv + vec2(t.x, 0.0)) - depth(v_uv - vec2(t.x, 0.0)),
                 depth(v_uv + vec2(0.0, t.y)) - depth(v_uv - vec2(0.0, t.y))) * 0.5;
  float edge = smoothstep(u_void, u_void + 0.5 * u_voidSoft, metal)
             * (1.0 - smoothstep(u_void + 0.4 * u_voidSoft, u_void + 1.6 * u_voidSoft, metal))
             * smoothstep(0.002, 0.012, length(dg));
  vec3 edgeFilm = mix(mix(u_filmA, u_filmB, 0.5 + 0.5 * cos(TAU * (ph + 4.0 * metal))),
                      rain, u_rainbow);
  col += edge * (0.35 + 0.9 * u_sheen) * edgeFilm;
  o_color = vec4(1.0 - exp(-col * u_expo), 1.0);
}
