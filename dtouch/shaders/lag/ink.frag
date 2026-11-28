// browser-shared: dtouch/shaders/lag (README there).
// The layers drawn over the finished picture: the chrome layer, then the
// lines layer.
// Chrome: on the late body (u_luma's green, out.frag's mark, small and
// blurred), the picture turns to polished metal. Its height is a dome over
// the late body's cover plus the picture's blurred luminance; its slope is
// the normal, and the metal reflects a soft studio (a dark front, a sky
// above, a sharp horizon, a key band, a dim floor) with a thin-film fringe
// at its rim. The metal keeps most of the picture's light (u_keepLight),
// so pouring it in barely moves the frame's brightness.
// Lines, two things:
//  - on what lags, the picture read as a height field (its luminance,
//    smoothed, plus u_lift where it lags) carries thin contour lines (one
//    per 1 / u_contours of height, drifting slowly) and fainter draped
//    lines (u_drape across the frame, each raised by the height, like
//    terrain seen from the side). They show where D is up;
//  - roots: thin lines along the veins (veinWall, the walls reach.frag
//    grows along), drawn where the reach R is up, thicker near the moving
//    part and thinning toward the tips; finer veins (the same walls at
//    u_fine times the scale) branch off them nearer the moving part.
// A line that bunches tighter than about two pixels fades out instead of
// turning to mush. The ink is pale on dark ground and dark on light.
in vec2 v_uv;
layout(location = 0) out vec4 o;
uniform sampler2D u_pic;      // the picture, output size, RGB
uniform sampler2D u_luma;     // r its luminance, g the late body; small, blurred
uniform sampler2D u_reach;    // R, flow grid, camera uv
uniform sampler2D u_delay;    // D, slices, output uv
uniform vec4 u_crop;          // camera uv = u_crop.xy + uv * u_crop.zw
uniform float u_depth;        // slices: D at the full depth
uniform float u_lift;         // height a full-depth lag adds
uniform float u_contours;     // contour lines per unit of height
uniform float u_phase;        // the contours' slow drift
uniform float u_drape;        // draped lines across the height
uniform float u_drapeLift;    // line spacings a full height raises them
uniform vec3 u_ink;           // contour, drape, root ink at full strength
uniform vec2 u_onLag;         // D / depth where body lines start, are full
uniform vec2 u_rootSpan;      // R where roots start, are full width
uniform vec2 u_veinGrid;      // the reach grid's (width / height, 1) * veinScale
uniform float u_fine;         // finer veins: this many times the veins' scale
uniform float u_level;        // the lines layer's strength, 0..1
uniform float u_chrome;       // the chrome layer's strength, 0..1
uniform vec2 u_cover;         // u_luma.g where the late body starts, is full
uniform vec3 u_metal;         // the metal's dome, relief, slope
uniform vec3 u_tint;          // the metal's colour
uniform vec3 u_filmA;         // the thin film's warm colour
uniform vec3 u_filmB;         // and its cool one
uniform float u_drift;        // the light's slow drift, cycles
uniform vec2 u_keepLight;     // share toward the picture's light; the metal's own mean
uniform vec3 u_pale;          // ink on dark ground
uniform vec3 u_dark;          // ink on light ground
uniform float u_switch;       // ground luminance where pale turns dark

// hash without sine (Dave Hoskins, MIT)
float veinHash(vec2 p) {
  vec3 p3 = fract(vec3(p.xyx) * 0.1031);
  p3 += dot(p3, p3.yzx + 33.33);
  return fract((p3.x + p3.y) * p3.z);
}

float valueNoise(vec2 p) {
  vec2 i = floor(p);
  vec2 f = fract(p);
  vec2 u = f * f * (3.0 - 2.0 * f);
  return mix(mix(veinHash(i), veinHash(i + vec2(1.0, 0.0)), u.x),
             mix(veinHash(i + vec2(0.0, 1.0)), veinHash(i + vec2(1.0, 1.0)), u.x), u.y);
}

// The veins: the walls of a gently warped Voronoi grid (three walls meet
// at each joint, like a leaf's veins). Returns F2 - F1 in cells: 0 on a
// wall. reach.frag grows along them and ink.frag draws them; the two
// copies of this function must stay the same.
float veinWall(vec2 p) {
  p += 0.35 * vec2(valueNoise(p * 1.7), valueNoise(p * 1.7 + 5.2)) - 0.175;
  vec2 i = floor(p);
  float f1 = 9.0;
  float f2 = 9.0;
  for (int y = -1; y <= 1; y++) {
    for (int x = -1; x <= 1; x++) {
      vec2 c = i + vec2(float(x), float(y));
      vec2 pt = c + 0.5 + 0.8 * (vec2(veinHash(c), veinHash(c + 19.7)) - 0.5);
      float d = length(p - pt);
      if (d < f1) {
        f2 = f1;
        f1 = d;
      } else if (d < f2) {
        f2 = d;
      }
    }
  }
  return f2 - f1;
}

const float TAU = 6.2831853;

float metalHeight(vec2 uv) {
  vec2 s = texture(u_luma, uv).rg;
  return u_metal.x * smoothstep(0.0, 1.0, s.g) + u_metal.y * s.r;
}

float band(float y, float at, float width) {
  float z = (y - at) / width;
  return exp(-z * z);
}

// The chrome at uv, from the small picture: the slope one small texel each
// way as the normal, the studio seen in it, the film at the rim.
vec3 chromeAt(vec2 uv) {
  vec2 t = 1.0 / vec2(textureSize(u_luma, 0));
  vec2 g = vec2(metalHeight(uv + vec2(t.x, 0.0)) - metalHeight(uv - vec2(t.x, 0.0)),
                metalHeight(uv + vec2(0.0, t.y)) - metalHeight(uv - vec2(0.0, t.y))) * 0.5;
  vec3 n = normalize(vec3(-g * u_metal.z, 1.0));
  vec3 r = reflect(vec3(0.0, 0.0, -1.0), n);
  float y = r.y + 0.3 * r.x * r.x + 0.08 * sin(TAU * u_drift);
  float slope = 1.0 - n.z;
  float sloped = smoothstep(0.002, 0.02, slope);
  float sky = 0.5 * (1.0 - smoothstep(-0.9, 0.1, y)) + 2.2 * band(y, -0.5, 0.12);
  float horizon = mix(0.15, 3.0, sloped) * band(y, -0.05, mix(0.2, 0.03, sloped));
  float floor0 = 0.45 * band(y, 0.45, 0.25);
  float front = 0.25 * (0.3 + 1.4 * (1.0 - smoothstep(-0.7, 0.7, y)));
  vec3 light = (front + horizon) * u_tint + sky * mix(u_tint, u_filmA, 0.15)
             + floor0 * mix(u_tint, u_filmB, 0.25);
  float ph = 0.15 + 3.0 * slope + 0.5 * u_drift;
  vec3 film = mix(u_filmA, u_filmB, 0.5 + 0.5 * cos(TAU * ph));
  float rim = pow(slope, 1.5);
  float lum = dot(light, vec3(0.2126, 0.7152, 0.0722));
  vec3 col = mix(light, (lum + 0.9 * rim) * 1.6 * film, clamp(0.75 * rim, 0.0, 1.0));
  col = 1.0 - exp(-col);
  // keep the picture's light
  float own = texture(u_luma, uv).r;
  float k = mix(1.0, (own + 0.04) / (u_keepLight.y + 0.04), u_keepLight.x);
  return clamp(col * clamp(k, 0.25, 2.5), 0.0, 1.0);
}

// 1 on a line of s (at its integers), about a pixel wide;
// fading where lines come closer than about two pixels
float lineOf(float s) {
  float fw = max(fwidth(s), 1e-5);
  float d = abs(fract(s + 0.5) - 0.5) / fw;
  return (1.0 - smoothstep(0.3, 1.1, d)) * (1.0 - smoothstep(0.22, 0.45, fw));
}

void main() {
  vec3 pic = texelFetch(u_pic, ivec2(gl_FragCoord.xy), 0).rgb;
  if (u_chrome > 0.0) {
    float on = u_chrome * smoothstep(u_cover.x, u_cover.y, texture(u_luma, v_uv).g);
    pic = mix(pic, chromeAt(v_uv), on);
  }
  vec2 c = u_crop.xy + v_uv * u_crop.zw;
  // every derivative first: a quad runs them together
  float d = texture(u_delay, v_uv).r;
  float lag = clamp(d / max(u_depth, 1.0), 0.0, 1.0);
  float h = texture(u_luma, v_uv).r + u_lift * lag;
  float contour = lineOf(h * u_contours + u_phase);
  float drape = lineOf(v_uv.y * u_drape + h * u_drapeLift);
  vec2 vq = c * u_veinGrid;
  float wall = veinWall(vq);
  float fine = veinWall(vq * u_fine + 7.3);
  float px = wall / max(fwidth(wall), 1e-5);
  float fpx = fine / max(fwidth(fine), 1e-5);
  float r = texture(u_reach, c).r;
  float grow = smoothstep(u_rootSpan.x, u_rootSpan.y, r);
  float width = 0.25 + 0.8 * grow;
  float root = (1.0 - smoothstep(width, width + 1.0, px)) * step(u_rootSpan.x, r)
             * (0.3 + 0.7 * grow);
  float fineGrow = smoothstep(u_rootSpan.y * 0.6, u_rootSpan.y * 1.6, r);
  root = max(root, 0.6 * fineGrow * (1.0 - smoothstep(0.25 + 0.6 * fineGrow, 1.25 + 0.6 * fineGrow, fpx)));
  float body = smoothstep(u_onLag.x, u_onLag.y, lag);
  float a = body * (u_ink.x * contour + u_ink.y * drape) + u_ink.z * root;
  a = clamp(a, 0.0, 1.0) * u_level;
  float g = dot(pic, vec3(0.2126, 0.7152, 0.0722));
  vec3 ink = mix(u_pale, u_dark, smoothstep(u_switch - 0.08, u_switch + 0.08, g));
  o = vec4(a > 0.0 ? mix(pic, ink, a) : pic, 1.0);
}
