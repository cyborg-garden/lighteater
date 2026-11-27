// browser-shared: dtouch/shaders/hands (README there).
// Prepended to a consumer's fragment shader by the host.
// Two hands as uniforms, plus small helpers to read them.
//
// uv here is x right, y DOWN, both 0..1: the rows of the mirrored camera
// frame. A shader whose uv has y up passes vec2(uv.x, 1.0 - uv.y).
// Hand 0 is the hand on the left of the picture, hand 1 the one on the right.
// An absent hand has span 0 and sits at (-1, -1); a lost hand keeps its
// place while its span eases to zero.
uniform vec4 uHand[2];  // centre x, centre y, span (frame heights), pinch 0..1
uniform vec2 uTip[10];  // hand * 5 + finger: thumb, index, middle, ring, pinky

// 1.0 while the hand is there (tracked, or easing out), else 0.0.
float handOn(int i) { return step(0.00001, uHand[i].z); }
vec2 handPos(int i) { return uHand[i].xy; }
float handSpan(int i) { return uHand[i].z; }
// 0.0 open .. 1.0 thumb and index tips touching.
float handPinch(int i) { return uHand[i].w; }
vec2 handTip(int i, int finger) { return uTip[i * 5 + finger]; }
// Where the pinch happens: midway between the thumb and index tips.
vec2 handPinchPos(int i) { return 0.5 * (uTip[i * 5] + uTip[i * 5 + 1]); }

// Distance from uv to p in frame heights. aspect is width over height.
float handDist(vec2 uv, vec2 p, float aspect) {
  return length((uv - p) * vec2(aspect, 1.0));
}

// A soft disc on the palm: 1.0 at the centre, 0.0 at `radius` spans out.
// It shrinks to nothing as a lost hand's span eases to zero.
float handDisc(vec2 uv, int i, float radius, float aspect) {
  float r = max(radius * uHand[i].z, 0.00001);
  return handOn(i) * (1.0 - smoothstep(0.0, r, handDist(uv, uHand[i].xy, aspect)));
}

// Both hands' discs, whichever is stronger here.
float handsDisc(vec2 uv, float radius, float aspect) {
  return max(handDisc(uv, 0, radius, aspect), handDisc(uv, 1, radius, aspect));
}
