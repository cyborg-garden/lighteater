// browser-shared: dtouch/shaders/lag (README there).
// The layers drawn over the finished picture: the chrome layer, then the
// lines layer.
// Chrome: on the late body (u_luma's green, out.frag's mark, small and
// blurred), the picture turns to polished metal at the body's rim, where
// the mark still climbs; its inside takes only the metal's glints, so the
// late body reads through. The drips (drip.frag) are metal too. Its height
// is a dome over the late body's cover plus the picture's blurred
// luminance plus the drips; its slope is the normal, and the metal
// reflects a soft studio (a dark front, a sky above, a sharp horizon, a
// key band, a dim floor) with a thin-film fringe at its rim. The metal
// keeps most of the picture's light (u_keepLight), so pouring it in barely
// moves the frame's brightness, and u_contrast deepens its darks and
// brightens its glints about that light.
// Lines: the late body read as a surface (the picture's blurred
// luminance, raised by u_lift inside the late body's outline) carries thin
// contour lines, one per 1 / u_contours of height, drifting slowly. They
// crowd round the outline like a relief's and follow the body's shading
// inside it, and show only on the late body. A line that bunches tighter
// than about two pixels fades out instead of turning to mush. The ink is
// pale on dark ground and dark on light. The roots that branch out from
// the moving parts are drawn by the host (dtouch/lag_roots.py).
in vec2 v_uv;
layout(location = 0) out vec4 o;
uniform sampler2D u_pic;      // the picture, output size, RGB
uniform sampler2D u_luma;     // r its luminance, g the late body; small, blurred
uniform sampler2D u_drip;     // the chrome's drips (drip.frag): r amount, g age
uniform float u_lift;         // height the late body adds
uniform float u_contours;     // contour lines per unit of height
uniform float u_phase;        // the contours' slow drift
uniform float u_ink;          // the lines' ink at full strength
uniform float u_level;        // the lines layer's strength, 0..1
uniform float u_chrome;       // the chrome layer's strength, 0..1
uniform vec2 u_cover;         // u_luma.g where the late body starts, is full
uniform vec3 u_metal;         // the metal's dome, relief, slope
uniform vec2 u_core;          // the mark's slope a small texel where the rim starts, is full
uniform float u_inner;        // the metal's share on the late body's inside
uniform float u_dripLift;     // the height a full drip adds
uniform vec2 u_dripShow;      // drip amount where it starts to show, is full
uniform float u_contrast;     // the metal's contrast about the picture's light
uniform vec3 u_tint;          // the metal's colour
uniform vec3 u_filmA;         // the thin film's warm colour
uniform vec3 u_filmB;         // and its cool one
uniform float u_drift;        // the light's slow drift, cycles
uniform vec2 u_keepLight;     // share toward the picture's light; the metal's own mean
uniform vec3 u_pale;          // ink on dark ground
uniform vec3 u_dark;          // ink on light ground
uniform float u_switch;       // ground luminance where pale turns dark

const float TAU = 6.2831853;

float metalHeight(vec2 uv) {
  vec2 s = texture(u_luma, uv).rg;
  return u_metal.x * smoothstep(0.0, 1.0, s.g) + u_metal.y * s.r
       + u_dripLift * texture(u_drip, uv).r;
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
  col *= clamp(k, 0.25, 2.5);
  // deeper darks and brighter glints about the picture's own light
  return clamp(vec3(own) + (col - vec3(own)) * u_contrast, 0.0, 1.0);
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
  vec2 shape = texture(u_luma, v_uv).rg;
  float body = smoothstep(u_cover.x, u_cover.y, shape.g);
  // the contours' derivatives first, in uniform control flow
  float contour = lineOf((shape.r + u_lift * body) * u_contours + u_phase);
  if (u_chrome > 0.0) {
    // the metal leads at the late body's edges; its inside keeps only a
    // share, so the late body still reads through; a drip is metal too
    vec3 metalCol = chromeAt(v_uv);
    // the rim: where the late body's mark still climbs (its slope, per
    // small texel), not its flat inside
    vec2 lt = 1.0 / vec2(textureSize(u_luma, 0));
    vec2 slope = vec2(texture(u_luma, v_uv + vec2(lt.x, 0.0)).g - texture(u_luma, v_uv - vec2(lt.x, 0.0)).g,
                      texture(u_luma, v_uv + vec2(0.0, lt.y)).g - texture(u_luma, v_uv - vec2(0.0, lt.y)).g);
    float rim = smoothstep(u_core.x, u_core.y, 0.5 * length(slope));
    // inside, only the metal's glints: what it reflects brighter than the
    // picture there, so the late body looks wet and still reads
    float glint = smoothstep(0.15, 0.4, dot(metalCol - pic, vec3(0.2126, 0.7152, 0.0722)));
    float metal = body * mix(u_inner * glint, 1.0, rim);
    float drip = smoothstep(u_dripShow.x, u_dripShow.y, texture(u_drip, v_uv).r)
               * (1.0 - 0.4 * body);
    pic = mix(pic, metalCol, u_chrome * max(metal, drip));
  }
  float a = clamp(u_ink * contour * body, 0.0, 1.0) * u_level;
  float g = dot(pic, vec3(0.2126, 0.7152, 0.0722));
  vec3 ink = mix(u_pale, u_dark, smoothstep(u_switch - 0.08, u_switch + 0.08, g));
  o = vec4(a > 0.0 ? mix(pic, ink, a) : pic, 1.0);
}
