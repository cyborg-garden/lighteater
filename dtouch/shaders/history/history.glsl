// browser-shared: dtouch/shaders/history (README there).
// Prepended by the host to any fragment shader that reads the frame history.
// The atlas holds the last slices of a texture, one per tile, row-major.
// u_histHead is the tile the next write lands in: the newest slice is the
// tile before it, and age counts slices back from there.
uniform sampler2D u_hist;
uniform vec2 u_histGrid;
uniform vec2 u_histTile;
uniform float u_histHead;

// The slice k back from the newest, at uv in the frame. k is held inside
// the ring, then rounded to the nearest whole slice, so it always names one
// tile. Tile indices are whole numbers held in floats; the half added
// before each divide keeps the quotient away from a whole number, so a
// divide that is slightly off cannot move floor() to the next one.
vec4 histSlice(vec2 uv, float k) {
  float n = u_histGrid.x * u_histGrid.y;
  float i = u_histHead - 1.0 - floor(clamp(k, 0.0, n - 1.0) + 0.5);
  i -= n * floor((i + 0.5) / n);
  float row = floor((i + 0.5) / u_histGrid.x);
  float col = i - row * u_histGrid.x;
  // half a texel inside the tile, so the bilinear tap never reaches a
  // neighbouring tile
  vec2 p = clamp(uv * u_histTile, vec2(0.5), u_histTile - 0.5);
  return texture(u_hist, (vec2(col, row) * u_histTile + p) / (u_histGrid * u_histTile));
}

// The frame `age` slices ago at uv: the two slices either side of age,
// mixed by its fraction. Age 0 is the newest slice. The age is held inside
// the ring before its fraction is taken: an infinite age has no fraction.
vec4 hist(vec2 uv, float age) {
  float a = clamp(age, 0.0, u_histGrid.x * u_histGrid.y - 1.0);
  float k = floor(a);
  return mix(histSlice(uv, k), histSlice(uv, k + 1.0), a - k);
}
