// browser-shared: dtouch/shaders/flow (README there).
// The consumer include: prepended by the host to a fragment shader that
// reads the flow unit. uv is the picture's own (the unit's source picture
// and its three textures share one uv space).
uniform sampler2D u_flow;     // RG16F: motion in uv per second
uniform sampler2D u_energy;   // R16F: 0..1, where motion was
uniform sampler2D u_charge;   // R16F: 0..1, how long this part has held still

// motion at uv, in uv per second: uv - flowAt(uv) * dt is where this part
// of the picture was one frame ago
vec2 flowAt(vec2 uv) { return texture(u_flow, uv).rg; }

// speed at uv in the flow grid's texels per second (the grid's texels are
// square; uv is not)
float flowSpeed(vec2 uv) { return length(flowAt(uv) * vec2(textureSize(u_flow, 0))); }

float flowEnergy(vec2 uv) { return texture(u_energy, uv).r; }

float flowCharge(vec2 uv) { return texture(u_charge, uv).r; }
