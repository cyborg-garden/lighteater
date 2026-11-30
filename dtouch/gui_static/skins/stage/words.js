// Every sentence the Stage skin says, and the few choices it makes for the
// person: which modes and looks come first, and what the mode moves are
// called. A mode or a command missing here still shows, under the name the
// instrument gives it.

// Modes on the first screen, in this order. Each tile shows a still of the
// look named here.
export const MODES = {
  chrome: { blurb: 'Your body poured as liquid metal', still: 'thorn' },
  bender: { blurb: 'Your camera, bent like broken hardware', still: 'bent cam' },
  physarum: { blurb: 'Living ink that grows toward you', still: 'inkblot' },
  afterself: { blurb: 'You arrive late wherever you move', still: 'tracking web' },
  particles: { blurb: 'A swarm of light that follows you', still: 'aurora' },
  sand: { blurb: 'Sand on a plate that rings with you', still: 'white sand' },
  dithergirl: { blurb: 'Print and pixel textures, live', still: 'mosh' },
};

export const AUTO_TILE = {
  title: 'Let it play',
  blurb: 'It picks the looks and keeps changing',
};

// The owner's favourite looks lead their row.
export const FAVOURITES = {
  bender: ['bent cam', 'thermal'],
  physarum: ['veinwork', 'inkblot'],
  dithergirl: ['mosh', 'mosh phosphor'],
};

// The knobs on the stage: the first three of these the stage can draw (a
// list whose choices are the looks is the look row already). The rest of
// a mode's main controls wait under Fine tuning. A mode missing here
// shows the first three the instrument names.
export const STAGE_HEROES = {
  physarum: ['physarum.weave', 'physarum.react', 'physarum.exposure'],
  particles: ['particles.fade', 'particles.curl_amp', 'particles.spark'],
  dithergirl: ['dithergirl.algorithm', 'dithergirl.palette', 'dithergirl.scale'],
  bender: ['bender.effect', 'bender.amount', 'bender.sort', 'bender.long'],
  chrome: ['chrome.melt', 'chrome.grow', 'chrome.sheen'],
  afterself: ['afterself.depth', 'afterself.prism', 'afterself.layer'],
  sand: ['sand.ring', 'sand.grain', 'sand.plate'],
};

// The mode's own commands, as moves on the More sheet. A command that does
// what a control on the sheet already does is not a move: the same id, or
// the control named in REPEATS.
export const MOVES = {
  'physarum.burst': 'Burst from you',
  'physarum.wave': 'Ripple out',
  'physarum.swap': 'Swap body and field',
  'physarum.random': 'Shuffle the growth',
};
export const REPEATS = {
  'layer.flock': 'flock',
  'video_bg.toggle': 'video_bg',
};

// Plainer names, where the instrument's are terse: a knob says what it
// changes.
export const LABELS = {
  'physarum.gain': 'Speed', 'physarum.weave': 'Vein density',
  'physarum.react': 'Reacts to you', 'physarum.exposure': 'Brightness',
  'physarum.evolve': 'Changes by itself',
  'particles.fade': 'Trail length', 'particles.exposure': 'Glow',
  'particles.curl_amp': 'Swirl', 'particles.spark': 'Sparks',
  'particles.count': 'How many',
  'dithergirl.algorithm': 'Dot pattern', 'dithergirl.scale': 'Detail',
  'dithergirl.palette': 'Colours',
  'bender.effect': 'Bend', 'bender.amount': 'How broken',
  'bender.sort': 'Pixel sort', 'bender.long': 'Motion smear',
  'particles.matte': 'Cut out', 'physarum.matte': 'Cut out', 'dithergirl.matte': 'Cut out',
  'particles.video_bg': 'Camera behind', 'physarum.video_bg': 'Camera behind',
  'particles.video_mix': 'Camera mix', 'physarum.video_mix': 'Camera mix',
  'dithergirl.matte_black': 'Black behind the cut out',
  'dithergirl.input': 'Picture from',
  'dithergirl.bits': 'Shades',
  'particles.reseed_frac': 'Renew',
  'signal.glitch': 'Glitch', 'signal.dither': 'Dots', 'signal.chroma': 'Colour bleed',
  'signal.drift': 'Scan slip', 'signal.crush': 'Bit crush', 'signal.pixel': 'Dot size',
  'signal.bits': 'Dot shades', 'signal.bias': 'Dots lean', 'signal.gamma': 'Even tones',
  'global.hand_knobs': 'Pinch knobs',
  'physarum.pen': 'Air pen', 'physarum.pen_weight': 'Pen weight',
  'physarum.pen_dry': 'Line lasts', 'physarum.pen_feed': 'Growth eats the line',
  'signal.mosh': 'Mosh', 'signal.melt': 'Mosh drag', 'signal.hold': 'Mosh heals after',
  'chrome.matte': 'Cut out', 'chrome.melt': 'Melt', 'chrome.sheen': 'Sheen',
  'chrome.grow': 'Grow', 'chrome.fold': 'Mirror', 'chrome.void': 'Black',
  'chrome.metal': 'Metal',
  'afterself.depth': 'How late', 'afterself.prism': 'Colour split',
  'afterself.shape': 'Shape', 'afterself.flip': 'Still parts lag',
  'afterself.layer': 'Layer',
  'sand.matte': 'Cut out', 'sand.ring': 'Ring', 'sand.grain': 'Grain size',
  'sand.plate': 'Plate', 'sand.paper': 'Paper', 'sand.fold': 'Mirror',
  'sand.tint': 'Colour',
};

// Group titles on the More sheet.
export const GROUPS = {
  signal: 'Glitch rack',
};

// Looks whose names read like something else on the stage.
export const LOOK_NAMES = {
  menu: 'Fine grain',
};

// Controls drawn under one of the sheet's switches instead of in a group.
export const UNDER = { 'global.sens': 'global.audio', 'global.hand_knobs': 'global.hands' };

// Controls that the sheet draws as its own switches, not in a group.
export const SWITCHES = ['global.record', 'global.audio', 'global.mirror',
  'global.hands', 'global.autopilot'];

// Looks that write with your hands (physarum's air looks): picking one
// with Hands off says where Hands is.
export const HAND_LOOKS = ['molten sigil', 'air sigil', 'air trace'];

// Controls the person never needs from this page: the window's own overlay.
export const UNSHOWN = ['global.overlay', 'global.blackout'];

export const SAY = {
  heading: 'Choose how it plays',
  firstRun: 'Each one turns the camera into a different picture. Switch any time from the name at the top.',
  playingNow: 'Playing now',
  close: 'Back to the stage',
  more: 'More',
  blackout: 'Blackout',
  panic: 'Panic',
  panicName: 'Panic: back to a safe picture',
  pilot: {
    human: 'You are playing',
    agent: 'The agent has the controls',
    agentBusy: 'The agent is playing',
    auto: 'Playing by itself',
  },
  takeOverHint: 'Touch anything to take over',
  handback: 'Hand back',
  handbackLong: 'Hand back to agent',
  takeOver: 'Take over',
  record: 'Record',
  recordHint: 'Saves the clean picture to your recordings folder',
  audio: 'Sound react',
  audioHint: 'The microphone moves the picture',
  audioNo: 'Sound react needs the microphone on the computer running LightEater. Allow it there: press A in its window, or start it with the microphone allowed.',
  mirror: 'Mirror',
  mirrorHint: 'Flip the camera like a mirror',
  hands: 'Hands',
  handsHint: 'Follow your hands with the camera. The air looks write with them',
  handsNoModel: (fix) => 'Hands needs a hand-tracking file first (about 8 MB). LightEater never downloads it by itself. Run this once in Terminal on the computer running LightEater, then turn Hands on: ' + fix,
  handsNoAddOn: 'Hands needs the person add-on (mediapipe), which this copy of LightEater does not have.',
  handsNo: (why) => 'Hands cannot start here: ' + why,
  handLook: 'This look writes with your hands. Turn on Hands under More.',
  autopilot: 'Let it play',
  autopilotHint: 'New looks on their own, until you touch something',
  moves: 'Moves',
  fine: 'Fine tuning',
  appearance: 'Appearance',
  themes: { auto: 'System', light: 'Light', dark: 'Dark' },
  skins: 'Other skins',
  stop: 'Stop LightEater',
  stopSure: 'Tap again to stop',
  keys: 'B or Space blackout, 0 panic, Esc closes',
  glitchOn: 'Glitch rack on',
  glitchOff: 'Turn off',
  why: 'Why',
  holding: 'Easing in so the picture does not flash',
  source: {
    synthetic: 'Picture from the test pattern',
    none: 'No camera',
    noneYet: 'No camera yet',
    noneWhy: 'LightEater opens the camera only when it starts from a terminal, or once camera access is allowed. It keeps checking.',
    file: (name) => 'Picture from ' + name,
    camera: (name) => 'Picture from ' + name,
  },
  away: {
    connecting: ['Finding LightEater', ''],
    offline: ['Lost touch with LightEater', 'Trying again. Nothing on this page is lost.'],
    stopped: ['LightEater is not running', 'Start it again with "lighteater run --gui", or open the app.'],
    'signed-out': ['This page is not signed in', 'Run "lighteater gui" in a terminal for a fresh link.'],
  },
};

/** A look's name for the page: "bent cam" is "Bent cam", "menu" is
 *  "Fine grain"; "CCCCCC" stays as it is. */
export function lookName(name) {
  return nice(LOOK_NAMES[name] || name);
}

/** "bent cam" is "Bent cam"; "CCCCCC" stays as it is. */
export function nice(name) {
  const s = String(name == null ? '' : name);
  return s && s[0] === s[0].toLowerCase() ? s[0].toUpperCase() + s.slice(1) : s;
}

/** A reply from the instrument in words fit for the page, or '' for one
 *  that needs no words (it worked). */
export function replyWords(reply) {
  if (!reply || reply.ok && reply.result !== 'deferred') return '';
  if (reply.result === 'superseded') return '';
  if (reply.result === 'deferred') return SAY.holding;
  const why = String(reply.reason || reply.message || '').replace(/^refused:\s*/, '');
  return why ? why[0].toUpperCase() + why.slice(1).replace(/\.?$/, '') : '';
}
