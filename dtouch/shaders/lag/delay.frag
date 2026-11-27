// browser-shared: dtouch/shaders/lag (README there).
// The delay map, one frame on. Each texel holds how far back that part of
// the picture looks, in history slices (0 is now). The shape turns the
// motion into a field (0..1, how much of the full depth this texel wants);
// D moves toward depth * field by at most u_slew a frame, so time never
// cuts. No motion gives a field of 0 in every shape, and D falls to 0.
// The host prepends hands.glsl (uHand, handDisc).
in vec2 v_uv;
layout(location = 0) out vec4 o;
uniform sampler2D u_prev;     // D last frame, slices
uniform sampler2D u_trail;    // motion energy blurred wide (camera uv)
uniform sampler2D u_cells;    // most motion per cell (camera uv)
uniform sampler2D u_rows;     // most motion per band (camera uv)
uniform vec4 u_crop;          // camera uv = u_crop.xy + uv * u_crop.zw
uniform float u_shape;        // 0 smooth, 1 tiles, 2 rows, 3 rings
uniform float u_flip;         // 1: still parts sink into the past instead
uniform float u_activity;     // 0..1, someone is moving
uniform vec2 u_centre;        // the centre of motion (camera uv)
uniform float u_aspect;       // camera width over height
uniform vec3 u_gain;          // smooth, cell, row: field = gain * energy
uniform vec2 u_ring;          // reach (frame heights), bands
uniform float u_depth;        // slices a field of 1 asks for
uniform vec2 u_slew;          // most D may rise, fall, in slices this frame
uniform float u_handRadius;   // spans: an open palm's disc

float ringField(vec2 c) {
  float r = clamp(length((c - u_centre) * vec2(u_aspect, 1.0)) / u_ring.x, 0.0, 1.0);
  float x = r * u_ring.y;
  float b = floor(x);
  return (b + smoothstep(0.8, 1.0, x - b)) / u_ring.y;
}

void main() {
  vec2 c = u_crop.xy + v_uv * u_crop.zw;
  float f;
  if (u_shape < 0.5) {
    f = clamp(u_gain.x * texture(u_trail, c).r, 0.0, 1.0);
  } else if (u_shape < 1.5) {
    f = clamp(u_gain.y * texture(u_cells, c).r, 0.0, 1.0);
  } else if (u_shape < 2.5) {
    f = clamp(u_gain.z * texture(u_rows, c).r, 0.0, 1.0);
  } else {
    f = ringField(c);
  }
  if (u_shape > 2.5) {
    // rings are drawn from where the motion is, scaled by how much there is
    f = u_activity * mix(f, 1.0 - f, u_flip);
  } else if (u_flip > 0.5) {
    f = u_activity * (1.0 - f);
  }
  // an open palm shows the past inside its disc; a pinch closes it to now
  for (int i = 0; i < 2; i++) {
    f = max(f, handDisc(c, i, u_handRadius, u_aspect) * (1.0 - handPinch(i)));
  }
  float prev = texelFetch(u_prev, ivec2(gl_FragCoord.xy), 0).r;
  float d = prev + clamp(u_depth * f - prev, -u_slew.y, u_slew.x);
  o = vec4(max(d, 0.0), 0.0, 0.0, 1.0);
}
