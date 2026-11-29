// browser-shared: dtouch/shaders/lag (README there).
// The chrome layer's drips, one frame on, at the small picture's size.
// Red is how much liquid metal a texel holds, green that amount times how
// long ago it left the body (seconds), so the linear filter averages ages
// by metal and an empty texel (0, 0) does not make a drip look young.
// Metal leaves the late body's lower edges in thin runners (one in a few
// columns, each its own speed), falls, slows as it ages and stops by
// u_age.x. From half that age on it shares its metal with the texels beside
// it, wet or dry, and they take its age with it, so the slow old tip of a
// runner widens into a bead and then a small pool. Then it dries away.
// Nothing is laid down where the late body is not, so a still room holds no
// drips, and the ones that fell dry within u_age.y seconds.
in vec2 v_uv;
layout(location = 0) out vec4 o;
uniform sampler2D u_prev;     // last frame's drips: r amount, g amount x age (s)
uniform sampler2D u_luma;     // r luminance, g the late body; small, blurred
uniform vec2 u_cover;         // u_luma.g where the late body starts, is full
uniform float u_dt;           // s
uniform float u_fall;         // uv a second a fresh drip falls
uniform vec2 u_age;           // s: a drip stops falling by .x, has dried by .y
uniform float u_rate;         // metal laid down a second at a full edge
uniform float u_runners;      // columns per runner (texels)
uniform float u_pool;         // texels^2 a second an old drip spreads by
uniform float u_level;        // the chrome layer's strength, 0..1

// hash without sine (Dave Hoskins, MIT): 0..1 from a number
float colHash(float p) {
  p = fract(p * 0.1031);
  p *= p + 33.33;
  p *= p + p;
  return fract(p);
}

void main() {
  vec2 sz = vec2(textureSize(u_prev, 0));
  vec2 t = 1.0 / sz;
  // a runner is one column in every u_runners, each with its own pace
  float across = v_uv.x * sz.x / u_runners;
  float col = floor(across);
  float h = colHash(col + 7.0);
  // a runner is round across: full at its middle, nothing at its sides
  float runner = smoothstep(0.45, 0.75, h)
               * (1.0 - smoothstep(0.12, 0.42, abs(fract(across) - 0.5)));
  float pace = 0.55 + 0.9 * colHash(col + 91.0);
  // where this texel's metal was a frame ago: above it, by its fall
  vec2 here = texture(u_prev, v_uv).rg;
  float hereAge = here.g / max(here.r, 1e-4);
  float speed = u_fall * pace * (1.0 - smoothstep(0.0, u_age.x, hereAge));
  vec2 from = v_uv - vec2(0.0, speed * u_dt);
  vec2 prev = texture(u_prev, from).rg;
  // an old drip spreads sideways into a pool. Each pair of side-by-side
  // texels trades metal at the pace of the wetter one's age, the same pace
  // seen from either side, so the trade moves metal and makes none. Red and
  // green trade alike,
  // so a dry texel that takes metal takes the sender's age with it.
  vec2 left = texture(u_prev, from - vec2(t.x, 0.0)).rg;
  vec2 right = texture(u_prev, from + vec2(t.x, 0.0)).rg;
  vec2 wetL = left.r > prev.r ? left : prev;
  vec2 wetR = right.r > prev.r ? right : prev;
  float k = min(u_pool * u_dt, 0.25);    // 0.25 a side keeps the trade stable
  float gL = smoothstep(0.5 * u_age.x, u_age.x, wetL.g / max(wetL.r, 1e-4));
  float gR = smoothstep(0.5 * u_age.x, u_age.x, wetR.g / max(wetR.r, 1e-4));
  prev += k * (gL * (left - prev) + gR * (right - prev));
  float amount = prev.r;
  float age = prev.g / max(prev.r, 1e-4);
  // dry away over the last part of its life
  amount *= 1.0 - smoothstep(u_age.x, u_age.y, age);
  age += u_dt;
  // new metal from the late body's lower edge: the body is above, not below
  float above = smoothstep(u_cover.x, u_cover.y, texture(u_luma, v_uv - vec2(0.0, 2.0 * t.y)).g);
  float below = smoothstep(u_cover.x, u_cover.y, texture(u_luma, v_uv + vec2(0.0, 2.0 * t.y)).g);
  float edge = smoothstep(0.25, 0.75, above - below) * runner * u_level;
  float add = min(edge * u_rate * u_dt, 1.0);
  float total = min(amount + add, 1.0);
  // a fresh deposit is young; mixing it in keeps the age of the metal there
  age = total > 0.0 ? mix(age, 0.0, add / max(total, 1e-4)) : 0.0;
  // a trace too thin to see is dropped, so nothing lingers young forever
  if (total < 0.004) {
    total = 0.0;
    age = 0.0;
  }
  o = vec4(total, total * age, 0.0, 1.0);
}
