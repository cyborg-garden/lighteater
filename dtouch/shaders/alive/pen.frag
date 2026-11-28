// browser-shared: dtouch/shaders/alive (README there).
// The air pen: the line a fingertip writes, at the sim grid, ping-pong.
// r is the ink: 1 on a fresh centre line, 0.5 on its edge (the ink draws
// where r > 0.5), falling with the square of the distance so the edge
// holds and then closes in as it dries. g is the line's soft skirt (its
// glow, a landing site for the slime). Image space: v_uv is x right, y
// down, the rows of the frame.
//   - stamp: up to four tapered capsules this frame (u_seg from, to in uv;
//     u_segR the radii at each end, frame heights), each written with the
//     ink's mirror fold already applied (every image of the pixel under the
//     fold is tested), so the fold shows the whole line whichever side its
//     source is on, and the slime follows every copy;
//   - dry: every texel loses u_dry a frame, so a line is gone Dry seconds
//     after it was written (dtouch.alive.pen_dry);
//   - eat: where the slime has gathered (its trail, over the per-level
//     bright ends) the line goes faster, u_eat a frame at a full trail.
// A stamp keeps the larger value (max), never adds: a line drawn over
// itself is not darker or wider.
uniform sampler2D u_prev;
uniform sampler2D u_trail;   // the trail (r trunks, g veins, b threads), grid size
uniform float u_reset;
uniform vec4 u_seg[4];       // from xy, to zw, uv (+y down)
uniform vec2 u_segR[4];      // radius at from, at to, frame heights
uniform int u_nseg;
uniform float u_aspect;      // frame width over height
uniform float u_fold;        // the ink's fold: 0 off, 2, 4, 6
uniform float u_foldAngle;   // the 6-fold's source wedge, rad (image space)
uniform float u_dry;         // ink lost per frame
uniform float u_eat;         // ink lost per frame under a full trail
uniform vec3 u_inv_nl;       // 1 / the per-level bright ends
uniform float u_skirt;       // the glow's radius, frame heights
uniform float u_skirtDry;    // glow lost per frame
in vec2 v_uv;
layout(location = 0) out vec4 o;

// distance (frame heights) from q to the segment, and the radius there
vec2 capsule(vec2 q, vec2 a, vec2 b, vec2 r) {
  vec2 qa = q - a, ba = b - a;
  float h = clamp(dot(qa, ba) / max(dot(ba, ba), 1e-12), 0.0, 1.0);
  return vec2(length(qa - ba * h), mix(r.x, r.y, h));
}

// image k (0..5) of uv under the fold, in frame heights; k past the fold's
// order returns the first image
vec2 image(vec2 uv, int k) {
  vec2 asp = vec2(u_aspect, 1.0);
  if (u_fold < 1.5 || k == 0) return uv * asp;
  if (u_fold < 3.0) return vec2(1.0 - uv.x, uv.y) * asp;
  if (u_fold < 5.0) {
    vec2 m = vec2(k == 1 || k == 3 ? 1.0 - uv.x : uv.x, k >= 2 ? 1.0 - uv.y : uv.y);
    return m * asp;
  }
  // 6: the wedge's kaleidoscope is three turns of 120 degrees, each also
  // mirrored across the wedge's edge (ink.frag foldUv)
  vec2 p = (uv - 0.5) * asp;
  float w = 3.14159265 / 3.0;
  float rad = length(p);
  float th = atan(p.y, p.x);
  float turn = float(k / 2) * 2.0 * w;
  float a = (k == 1 || k == 3 || k == 5) ? 2.0 * (u_foldAngle + 0.5 * w) - th + turn : th + turn;
  return vec2(cos(a), sin(a)) * rad + 0.5 * asp;
}

void main() {
  vec4 prev = u_reset > 0.5 ? vec4(0.0) : texture(u_prev, v_uv);
  vec3 t = texture(u_trail, v_uv).rgb * u_inv_nl;
  float mass = clamp(dot(t, vec3(0.5, 0.3, 0.2)), 0.0, 1.0);
  float ink = max(prev.r - u_dry - u_eat * mass, 0.0);
  float glow = max(prev.g - u_skirtDry, 0.0);
  int n = u_fold < 1.5 ? 1 : u_fold < 3.0 ? 2 : u_fold < 5.0 ? 4 : 6;
  for (int i = 0; i < 4; i++) {
    if (i >= u_nseg) break;
    vec2 a = u_seg[i].xy * vec2(u_aspect, 1.0);
    vec2 b = u_seg[i].zw * vec2(u_aspect, 1.0);
    for (int k = 0; k < 6; k++) {
      if (k >= n) break;
      vec2 dr = capsule(image(v_uv, k), a, b, u_segR[i]);
      if (dr.y > 1e-5) {
        float q = dr.x / dr.y;
        ink = max(ink, clamp(1.0 - 0.5 * q * q, 0.0, 1.0));
      }
      float s = dr.x / max(u_skirt, 1e-5);
      glow = max(glow, exp(-0.5 * s * s) * smoothstep(0.0, 0.004, dr.y));
    }
  }
  o = vec4(ink, glow, 0.0, 1.0);
}
