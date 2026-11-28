// Every sentence the Stage skin says, and the few choices it makes for the
// person: which modes and looks come first, and what the mode moves are
// called. A mode or a command missing here still shows, under the name the
// instrument gives it.

// Modes on the first screen, in this order. Each tile shows a still of the
// look named here.
export const MODES = {
  bender: { blurb: 'Your camera, bent like broken hardware', still: 'bent cam' },
  physarum: { blurb: 'Living ink that grows toward you', still: 'inkblot' },
  particles: { blurb: 'A swarm of light that follows you', still: 'aurora' },
  dithergirl: { blurb: 'Print and pixel textures, live', still: 'classic' },
};

export const AUTO_TILE = {
  title: 'Let it play',
  blurb: 'It picks the looks and keeps changing',
};

// The owner's favourite looks lead their row.
export const FAVOURITES = {
  bender: ['bent cam', 'thermal'],
  physarum: ['veinwork', 'inkblot'],
};

// The mode's own commands, as moves on the More sheet.
export const MOVES = {
  'physarum.burst': 'Burst',
  'physarum.wave': 'Wave',
  'physarum.swap': 'Swap',
  'physarum.random': 'Surprise me',
  'physarum.depth': 'Depth',
  'physarum.ink_paper': 'Paper ink',
  'physarum.ink_fold': 'Mirror fold',
  'layer.flock': 'Flock',
  'video_bg.toggle': 'Camera behind',
  'bender.effect': 'Next bend',
  'bender.amount': 'Bite',
  'bender.split': 'Split',
  'bender.copy': 'Copy runs',
  'bender.sort': 'Pixel sort',
  'bender.long': 'Long exposure',
};

// Plainer names, where the instrument's are terse.
export const LABELS = {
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
};

// Group titles on the More sheet.
export const GROUPS = {
  signal: 'Glitch rack',
  output: 'Output',
};

// Controls that the sheet draws as its own switches, not in a group.
export const SWITCHES = ['global.record', 'global.audio', 'global.mirror',
  'global.autopilot'];

// Controls the person never needs from this page: the window's own overlay.
export const UNSHOWN = ['global.overlay', 'global.blackout'];

export const SAY = {
  heading: 'Choose how it plays',
  firstRun: 'Each one turns the camera into a different picture. Switch any time from the name at the top.',
  playingNow: 'Playing now',
  close: 'Back to the stage',
  more: 'More',
  blackout: 'Blackout',
  blackoutOn: 'Blackout on',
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
  handbackLong: 'Hand back to the agent',
  takeOver: 'Take over',
  record: 'Record',
  recordHint: 'Saves the clean picture to your recordings folder',
  audio: 'Sound react',
  audioHint: 'The microphone moves the picture',
  audioNo: 'Needs the microphone. Press A in the LightEater window, or start LightEater with the microphone allowed.',
  mirror: 'Mirror',
  mirrorHint: 'Flip the camera like a mirror',
  autopilot: 'Let it play',
  autopilotHint: 'New looks on their own, until you touch something',
  moves: 'Moves',
  fine: 'Fine tuning',
  appearance: 'Appearance',
  themes: { auto: 'System', light: 'Light', dark: 'Dark' },
  skins: 'Other skins',
  stop: 'Stop LightEater',
  stopSure: 'Tap again to stop',
  keys: 'Space blackout, 0 panic, Esc closes',
  holding: 'Easing in so the picture does not flash',
  source: {
    synthetic: 'Picture from the test pattern',
    none: 'No camera',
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
