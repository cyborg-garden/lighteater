// Stage: a performance face for LightEater. The live picture fills the
// page; on it sit the look tiles, the few knobs that matter for the mode,
// and Blackout and Panic. Everything else is behind More. NOTES.md says why.

import { connect } from '/gui/shared/le.js';
import { el, icon, sliderStrip, cycleStrip, switchRow, choiceRow, lookTile,
  namePlainStills, steadyTap } from './parts.js';
import { MODES, AUTO_TILE, FAVOURITES, STAGE_HEROES, MOVES, REPEATS, GROUPS, LABELS,
  SWITCHES, UNDER, UNSHOWN, HAND_LOOKS, SAY, nice, lookName, replyWords } from './words.js';

const $ = (id) => document.getElementById(id);
const body = document.body;
const store = {
  get(key) { try { return localStorage.getItem(key); } catch (e) { return null; } },
  set(key, v) { try { localStorage.setItem(key, v); } catch (e) { /* private window */ } },
};

// After a sheet opens or closes, the page ignores Blackout and Panic for a
// moment: a finger still on the glass is not a decision.
let quietUntil = 0;
const settle = (ms = 450) => { quietUntil = performance.now() + ms; };
const quiet = () => quietUntil;

// ------------------------------------------------------------ fixed words

$('more').append(icon('more'), el('span', null, SAY.more));
$('blackout').append(icon('blackout'), el('span', 'blackout-words', SAY.blackout));
$('panic').append(icon('panic'), el('span', null, SAY.panic));
$('panic').setAttribute('aria-label', SAY.panicName);
$('drawer-close').append(icon('close'));
$('home-close').append(icon('close'));
$('home-title').textContent = SAY.heading;
$('home-first').textContent = SAY.firstRun;
$('handback').append(el('span', 'handback-short', SAY.handback),
  el('span', 'handback-long', SAY.handbackLong));
$('handback').setAttribute('aria-label', SAY.handbackLong);
$('glitch-words').textContent = SAY.glitchOn;
$('glitch-off').textContent = SAY.glitchOff;
$('notice-why').textContent = SAY.why;
$('takeover').textContent = SAY.takeOver;
$('keys-line').textContent = SAY.keys;
$('skins-link').textContent = SAY.skins;
$('stop').textContent = SAY.stop;

const scrim = el('div', 'scrim');
scrim.hidden = true;
document.body.append(scrim);

// ------------------------------------------------------------ the picture

const canvas = $('picture');
const paint = canvas.getContext('2d', { alpha: false });
let lastFrame = null;

function drawFrame(img) {
  if (img) lastFrame = img;
  const f = lastFrame;
  const cw = canvas.width, ch = canvas.height;
  paint.fillStyle = '#000';
  paint.fillRect(0, 0, cw, ch);
  if (!f || !f.naturalWidth) return;
  const iw = f.naturalWidth, ih = f.naturalHeight;
  // fill the screen, but never cut away more than a quarter of the
  // picture's width or height; what is left over shows a dim copy
  const fit = Math.min(cw / iw, ch / ih), fill = Math.max(cw / iw, ch / ih);
  const k = Math.min(fill, fit * 1.33);
  const w = iw * k, h = ih * k;
  paint.imageSmoothingQuality = 'high';
  if (k < fill - 1e-6) {
    paint.globalAlpha = 0.28;
    paint.drawImage(f, (cw - iw * fill) / 2, (ch - ih * fill) / 2, iw * fill, ih * fill);
    paint.globalAlpha = 1;
  }
  paint.drawImage(f, (cw - w) / 2, (ch - h) / 2, w, h);
}

// on the home screen, the tile of the mode that is playing shows it live
function drawLive(img) {
  if (body.dataset.view !== 'home') return;
  const live = document.querySelector('.mode-tile[aria-pressed="true"] .mode-live');
  if (!live || !img.naturalWidth) return;
  const box = live.getBoundingClientRect();
  const w = Math.round(box.width * 2), h = Math.round(box.height * 2);
  if (live.width !== w || live.height !== h) { live.width = w; live.height = h; }
  const g = live.getContext('2d', { alpha: false });
  const k = Math.max(w / img.naturalWidth, h / img.naturalHeight);
  g.drawImage(img, (w - img.naturalWidth * k) / 2, (h - img.naturalHeight * k) / 2,
    img.naturalWidth * k, img.naturalHeight * k);
  live.classList.add('lit');
}

let feed = null, feedWidth = 0;
function sizeCanvas() {
  const box = canvas.getBoundingClientRect();
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  const w = Math.max(1, Math.round(box.width * dpr));
  const h = Math.max(1, Math.round(box.height * dpr));
  if (canvas.width !== w || canvas.height !== h) {
    canvas.width = w; canvas.height = h;
    drawFrame();
  }
  const want = [480, 640, 960, 1280].find((x) => x >= Math.min(w, 1280)) || 1280;
  if (le && want !== feedWidth) startFeed(want);
}

function startFeed(width) {
  if (feed) feed.stop();
  feedWidth = width;
  feed = le.preview($('preview'), {
    fps: 12, width, quality: 78,
    onframe: (img) => { drawFrame(img); drawLive(img); body.dataset.frames = 'yes'; },
  });
}

// ------------------------------------------------------------ connect

const le = await connect();
new ResizeObserver(sizeCanvas).observe(canvas);
sizeCanvas();

const set = (id, value) => le.set(id, value);

// ------------------------------------------------------------ building

let shown = { key: '' };
let pieces = new Map();        // control id -> [piece]
let lookTiles = new Map();     // look name -> tile
let modeTiles = new Map();     // mode id -> tile
const openGroups = new Set();

function keep(id, piece) {
  if (!pieces.has(id)) pieces.set(id, []);
  pieces.get(id).push(piece);
  return piece.node;
}

function ordered(modeId, looks) {
  const fav = FAVOURITES[modeId] || [];
  const rank = (l) => { const i = fav.indexOf(l.name); return i < 0 ? fav.length : i; };
  return looks.map((l, i) => [l, i]).sort((a, b) => rank(a[0]) - rank(b[0]) || a[1] - b[1])
    .map(([l]) => l);
}

function build() {
  const model = le.controls();
  if (!model) return;
  for (const c of Object.values(model.byId)) if (LABELS[c.id]) c.label = LABELS[c.id];
  // the picture's own controls first, where it comes from after them
  const mine = (g) => g.id.startsWith(model.mode.id + '.');
  const weight = (g) => (mine(g) ? (g.id.endsWith('.source') ? 1 : 0) : 2);
  model.groups.sort((a, b) => weight(a) - weight(b));
  const key = [model.mode.id, model.looks.map((l) => l.name).join('|'),
    model.heroes.map((c) => c.id).join('|'), model.commands.length].join('/');
  body.dataset.mode = model.mode.id;
  buildModes(model);
  if (key !== shown.key) {
    shown.key = key;
    pieces = new Map();
    buildLooks(model);
    buildHeroes(model);
    buildSheet(model);
  }
  values();
  if (le.state) status(le.state);
}

function buildModes(model) {
  const known = Object.keys(MODES).filter((id) => model.modes.some((m) => m.id === id));
  const rest = model.modes.map((m) => m.id).filter((id) => !known.includes(id));
  const ids = known.concat(rest);
  if (modeTiles.size && ids.every((id) => modeTiles.has(id))) return;
  modeTiles = new Map();
  const tiles = ids.map((id) => {
    const m = model.modes.find((x) => x.id === id);
    const words = MODES[id] || { blurb: nice(m.about), still: null };
    const pic = el('span', 'mode-pic');
    const thumb = words.still && le.lookThumb(id, words.still);
    const first = thumb || (le.thumbs.looks && le.thumbs.looks[id]
      && Object.values(le.thumbs.looks[id])[0]
      && '/gui/shared/thumbs/' + Object.values(le.thumbs.looks[id])[0]);
    if (first) { const img = el('img'); img.alt = ''; img.src = first; pic.append(img); }
    const live = el('canvas', 'mode-live');
    live.setAttribute('aria-hidden', 'true');
    pic.append(live);
    return modeTile(id, m.title, words.blurb, pic, () => pickMode(id));
  });
  // the instrument playing itself, pictured by a still from each mode
  const mosaic = el('span', 'mode-pic mosaic');
  for (const id of known.slice(0, 4)) {
    const src = le.lookThumb(id, MODES[id].still);
    if (src) { const img = el('img'); img.alt = ''; img.src = src; mosaic.append(img); }
  }
  const auto = modeTile('auto', AUTO_TILE.title, AUTO_TILE.blurb, mosaic, pickAuto);
  $('modes').replaceChildren(...tiles, auto);
}

function modeTile(id, title, blurb, pic, act) {
  const b = el('button', 'mode-tile');
  b.type = 'button';
  if (id === 'auto') b.dataset.auto = 'true'; else b.dataset.mode = id;
  b.setAttribute('aria-pressed', 'false');
  const words = el('span', 'mode-words-tile');
  const now = el('span', 'mode-now', SAY.playingNow);
  now.hidden = true;
  words.append(el('span', 'mode-title', title), el('span', 'mode-blurb', blurb), now);
  b.append(pic, words);
  b.addEventListener('click', act);
  modeTiles.set(id, { node: b, now });
  return b;
}

function buildLooks(model) {
  lookTiles = new Map();
  const tiles = ordered(model.mode.id, model.looks).map((l) => {
    const t = lookTile(model.mode.id, l, lookName(l.name), pickLook);
    lookTiles.set(l.name, t);
    return t;
  });
  $('looks').replaceChildren(...tiles);
  $('looks').scrollLeft = 0;
  rowEnds();
  namePlainStills(tiles);
}

// the look row says when there is more of it either side
function rowEnds() {
  const row = $('looks');
  const more = row.scrollWidth - row.clientWidth > 2;
  row.dataset.left = String(more && row.scrollLeft > 2);
  row.dataset.right = String(more && row.scrollLeft < row.scrollWidth - row.clientWidth - 2);
  $('looks-prev').hidden = row.dataset.left !== 'true';
  $('looks-next').hidden = row.dataset.right !== 'true';
}
$('looks').addEventListener('scroll', rowEnds, { passive: true });
new ResizeObserver(rowEnds).observe($('looks'));
for (const [id, d] of [['looks-prev', -1], ['looks-next', 1]]) {
  $(id).append(icon(d < 0 ? 'prev' : 'next'));
  $(id).addEventListener('click', () => {
    const row = $('looks');
    row.scrollBy({ left: d * row.clientWidth * 0.8, behavior: 'smooth' });
  });
}

function heroPiece(c, compact) {
  if (c.type === 'slider') return sliderStrip(c, set, { compact });
  if (c.type === 'toggle') {
    return cycleStrip({ ...c, options: [{ value: false, label: 'off' }, { value: true, label: 'on' }] },
      set, { compact });
  }
  return cycleStrip(c, set, { compact });
}

function buildHeroes(model) {
  const lookNames = new Set(model.looks.map((l) => l.name));
  // a list whose choices are the looks themselves is already the tile row
  const usable = (c) => c && !c.locked && !(c.options && c.options.length
    && c.options.every((o) => lookNames.has(String(o.value))));
  const chosen = (STAGE_HEROES[model.mode.id] || []).map((id) => model.byId[id]);
  const heroes = (chosen.some(usable) ? chosen : model.heroes).filter(usable).slice(0, 3);
  $('heroes').replaceChildren(...heroes.map((c) => keep(c.id, heroPiece(c, false))));
}

function buildSheet(model) {
  // the four switches a performer reaches for
  const rows = [];
  const words = {
    'global.record': [SAY.record, SAY.recordHint, 'record'],
    'global.audio': [SAY.audio, SAY.audioHint, 'audio'],
    'global.mirror': [SAY.mirror, SAY.mirrorHint, 'mirror'],
    'global.hands': [SAY.hands, SAY.handsHint, 'hands'],
    'global.autopilot': [SAY.autopilot, SAY.autopilotHint, 'autopilot'],
  };
  for (const id of SWITCHES) {
    if (!model.byId[id]) continue;
    const [label, hint, name] = words[id];
    const row = switchRow(id, label, hint, set);
    row.input.id = name;
    row.baseHint = hint;
    rows.push(keep(id, row));
    // a control that belongs to this switch sits right under it
    for (const [under, of] of Object.entries(UNDER)) {
      const c = model.byId[under];
      if (of === id && c && c.type === 'slider' && !c.locked) {
        rows.push(keep(c.id, sliderStrip(c, set, { compact: true })));
      } else if (of === id && c && c.type === 'toggle' && !c.locked) {
        rows.push(keep(c.id, switchRow(c.id, c.label, '', set)));
      }
    }
  }
  $('switches').replaceChildren(...rows);
  handsNote(handsWhy);

  // the mode's moves; a command that repeats a control on the sheet is not one
  const repeats = (c) => model.byId[c.name]
    || (REPEATS[c.name] && model.byId[model.mode.id + '.' + REPEATS[c.name]]);
  const moves = model.commands.filter((c) => !repeats(c)).map((c) => {
    const b = el('button', 'move', MOVES[c.name] || nice(c.label));
    b.type = 'button';
    b.dataset.command = c.name;
    b.addEventListener('click', () => le.do(c.name));
    return b;
  });
  $('commands').replaceChildren(...moves);
  $('moves-part').hidden = moves.length === 0;

  // everything else, folded away
  const heroIds = new Set([...$('heroes').querySelectorAll('[data-id]')].map((n) => n.dataset.id));
  const skip = new Set([...SWITCHES, ...Object.keys(UNDER), ...UNSHOWN, ...heroIds]);
  const groups = [];
  for (const g of model.groups) {
    const controls = g.controls.filter((c) => !skip.has(c.id) && !c.locked);
    if (!controls.length) continue;
    const d = el('details', 'group');
    d.dataset.group = g.id;
    d.open = openGroups.has(g.id);
    d.addEventListener('toggle', () => { if (d.open) openGroups.add(g.id); else openGroups.delete(g.id); });
    const sum = el('summary', null);
    sum.append(el('span', null, GROUPS[g.id] || g.title), icon('down'));
    const inner = el('div', 'group-body');
    for (const c of controls) {
      if (c.type === 'slider') inner.append(keep(c.id, sliderStrip(c, set, { compact: true })));
      else if (c.type === 'toggle') inner.append(keep(c.id, switchRow(c.id, c.label, '', set)));
      else inner.append(keep(c.id, choiceRow(c, set)));
    }
    d.append(sum, inner);
    groups.push(d);
  }
  $('groups').replaceChildren(...groups);
}

// ------------------------------------------------------------ live values

function values() {
  for (const [id, list] of pieces) {
    const v = le.values[id];
    const vis = le.visible[id];
    for (const p of list) p.update(v, vis);
  }
  glitchFlag();
}

// ------------------------------------------------------------ status

let agentAt = 0;
let recordingSince = 0;
let homeWasOpen = false;
let lastMode = null;
let micNote = '';
let handsWhy = '';

function status(s) {
  if (!s) return;
  body.dataset.mode = s.mode;
  const title = (le.surface && le.surface.modes[s.mode] && le.surface.modes[s.mode].title) || s.mode_title;
  $('mode-name').textContent = title || 'LightEater';
  $('look-name').textContent = s.look ? lookName(s.look) : '';
  $('mode-button').setAttribute('aria-label', 'Mode: ' + title + '. Look: ' + lookName(s.look) + '. Choose another mode');

  for (const [name, t] of lookTiles) {
    const on = name === s.look;
    t.setAttribute('aria-pressed', String(on));
    if (on) t.removeAttribute('data-pending');
  }
  if (s.mode !== lastMode) {
    lastMode = s.mode;
    const t = lookTiles.get(s.look);
    if (t) t.scrollIntoView({ block: 'nearest', inline: 'nearest' });
  }

  const auto = s.pilot === 'auto';
  for (const [id, t] of modeTiles) {
    const on = id === 'auto' ? auto : (!auto && id === s.mode);
    t.node.setAttribute('aria-pressed', String(on));
    t.now.hidden = !on;
  }

  pilot(s);

  const black = !!s.blackout;
  body.dataset.blackout = black ? 'on' : 'off';
  $('blackout').setAttribute('aria-checked', String(black));

  if (s.recording && !recordingSince) recordingSince = Date.now();
  if (!s.recording) recordingSince = 0;
  $('rec').hidden = !s.recording;
  tick();

  // what the picture is made from, and the camera's consent
  const src = String(s.source || '');
  let line = SAY.source.camera(src), warn = false;
  if (src === 'synthetic') line = SAY.source.synthetic;
  else if (src === 'no camera' || src === '?') { line = SAY.source.none + '. ' + SAY.source.noneWhy; warn = true; }
  else if (/\.[a-z0-9]{2,4}$/i.test(src)) line = SAY.source.file(src);
  $('source-line').textContent = line;
  $('source-line').dataset.warn = String(warn);

  const holding = (s.waiting_changes && s.waiting_changes.length)
    || (s.flash_limiter && s.flash_limiter.active);
  notice(holding ? SAY.holding : warn ? SAY.source.noneYet : '',
    !holding && warn ? SAY.source.noneWhy : '');

  landed(s);
  glitchFlag();
  const hw = handsWords(s.hands);
  if (hw !== handsWhy) handsNote(hw);

  // the window's own home menu opened: this page shows its home too
  if (s.menu_open && !homeWasOpen && body.dataset.view !== 'home') openHome();
  homeWasOpen = !!s.menu_open;
}

function pilot(s) {
  const p = $('pilot');
  const busy = s.pilot === 'agent' && (Date.now() - agentAt < 20000
    || Object.keys(s.glides || {}).length > 0);
  p.dataset.pilot = s.pilot;
  p.dataset.busy = String(busy || s.pilot === 'auto');
  const words = s.pilot === 'human' ? SAY.pilot.human
    : s.pilot === 'auto' ? SAY.pilot.auto
    : busy ? SAY.pilot.agentBusy : SAY.pilot.agent;
  $('pilot-words').textContent = words;
  $('pilot-hint').textContent = s.pilot === 'agent' ? SAY.takeOverHint : '';
  $('handback').hidden = s.pilot !== 'human';
  $('takeover').hidden = s.pilot !== 'auto';
}

function tick() {
  if (!recordingSince) return;
  const t = Math.floor((Date.now() - recordingSince) / 1000);
  $('rec-time').textContent = Math.floor(t / 60) + ':' + String(t % 60).padStart(2, '0');
}
setInterval(tick, 1000);

// a short line on the picture; `why`, when given, is one tap away
let noticeText = '', noticeWhy = '';
function notice(text, why = '') {
  if (text === noticeText && why === noticeWhy) return;
  const n = $('notice');
  if (why !== noticeWhy || !text) n.dataset.open = 'false';
  noticeText = text;
  noticeWhy = why;
  if (text) {
    $('notice-words').textContent = n.dataset.open === 'true' ? text + '. ' + why : text;
    $('notice-why').hidden = !why || n.dataset.open === 'true';
  }
  n.classList.toggle('shown', !!text);
}
$('notice-why').addEventListener('click', () => {
  $('notice').dataset.open = 'true';
  $('notice-words').textContent = noticeText + '. ' + noticeWhy;
  $('notice-why').hidden = true;
});

// ------------------------------------------------------------ the glitch rack
// The rack is shared by every mode, and a look that does not name it leaves
// it as it was, so after a look that turns it on, every other look would
// come out through it. A look or mode picked here brings the rack with it:
// on for a look that asks for it, off for any other. When something else
// leaves it on where the look did not ask, the stage says so.

let wanted = null;               // { mode, look (null: whatever it opens on), at }

function asks(mode, look) {
  const m = le.surface && le.surface.modes[mode];
  const row = m && (m.looks || []).find((l) => l.name === look);
  return !!(row && row.glitch);
}

function landed(s) {
  if (!wanted) return;
  if (performance.now() - wanted.at > 8000) { wanted = null; return; }
  if (s.mode !== wanted.mode || (wanted.look !== null && s.look !== wanted.look)) return;
  wanted = null;
  if (!le.surface || !le.surface.shared || !le.surface.shared.params
      || !le.surface.shared.params['signal.glitch']) return;
  const want = asks(s.mode, s.look);
  if (!!le.values['signal.glitch'] !== want) le.set('signal.glitch', want);
}

function glitchFlag() {
  const s = le.state;
  const on = !!le.values['signal.glitch'] && !!s && !asks(s.mode, s.look);
  $('glitch').hidden = !on;
}
$('glitch-off').addEventListener('click', () => le.set('signal.glitch', false));

let saidTimer = null;
function say(text) {
  if (!text) return;
  const n = $('said');
  n.textContent = text;
  n.classList.add('shown');
  clearTimeout(saidTimer);
  saidTimer = setTimeout(() => n.classList.remove('shown'), 4200);
}

// Hands: when it cannot start here, its row says why and what to do,
// before anyone reaches for it. Nothing on this page fetches anything.
function handsWords(h) {
  if (!h || h.ready) return '';
  if (h.missing === 'model' && h.fix) return SAY.handsNoModel(h.fix);
  if (h.missing === 'mediapipe') return SAY.handsNoAddOn;
  return SAY.handsNo(h.why || '');
}
function handsNote(text) {
  handsWhy = text;
  for (const row of pieces.get('global.hands') || []) {
    if (!row.hint) continue;
    row.hint.textContent = text || row.baseHint;
    row.node.dataset.warn = String(!!text);
  }
}

function mic(text) {
  micNote = text;
  for (const row of pieces.get('global.audio') || []) {
    if (!row.hint) continue;
    row.hint.textContent = text || row.baseHint;
    row.node.dataset.warn = String(!!text);
  }
}

// ------------------------------------------------------------ the instrument's link

let failedStarts = 0;
function link(state) {
  $('link').dataset.link = state;
  $('link').textContent = state;
  let view = state;
  if (state === 'offline' && failedStarts >= 2 && !le.surface) view = 'stopped';
  body.dataset.link = view;
  const away = view !== 'live';
  const [title, words] = SAY.away[view] || SAY.away.offline;
  $('away-title').textContent = title;
  $('away-words').textContent = words;
  $('away').hidden = !away;
  $('home-close').hidden = away;
  if (feed && view === 'stopped') feed.stop();
}

// connect() gives up quietly when nothing answers; keep asking while the
// page is only out of touch, not told the instrument has gone
async function retry() {
  while (le.link === 'offline' && !le.surface) {
    failedStarts += 1;
    link(le.link);
    await new Promise((r) => setTimeout(r, 2500));
    await le.start();
  }
}

// ------------------------------------------------------------ choosing

function pickLook(name) {
  if (le.state) wanted = { mode: le.state.mode, look: name, at: performance.now() };
  const t = lookTiles.get(name);
  if (t && t.getAttribute('aria-pressed') !== 'true') {
    t.dataset.pending = 'true';
    setTimeout(() => t.removeAttribute('data-pending'), 4000);
  }
  le.look(name);
  if (HAND_LOOKS.includes(name) && !le.values['global.hands']) say(SAY.handLook);
}

function pickMode(id) {
  closeHome();
  const s = le.state;
  if (s && s.pilot === 'auto') le.set('global.autopilot', false);
  wanted = { mode: id, look: null, at: performance.now() };
  if (s && s.mode === id) landed(s);
  if (!s || s.mode !== id) le.mode(id);
}

function pickAuto() {
  closeHome();
  if (!le.state || le.state.pilot !== 'auto') le.set('global.autopilot', true);
}

// ------------------------------------------------------------ home

const app = $('app');
function openHome() {
  body.dataset.view = 'home';
  $('home').hidden = false;
  $('home').classList.remove('closing');
  app.inert = true;
  $('home-first').hidden = !!store.get('stage.seen');
  $('home-title').focus({ preventScroll: true });
}

function closeHome() {
  if (body.dataset.view !== 'home') return;
  store.set('stage.seen', '1');
  // the window's own home menu goes with this one: the page replaces it
  if (le.state && le.state.menu_open) le.do('menu.open');
  body.dataset.view = 'stage';
  app.inert = false;
  settle();
  const h = $('home');
  h.classList.add('closing');
  setTimeout(() => { if (body.dataset.view !== 'home') h.hidden = true; }, 240);
  $('mode-button').focus({ preventScroll: true });
}

$('mode-button').addEventListener('click', openHome);

// a mouse wheel scrolls the look row sideways
$('looks').addEventListener('wheel', (e) => {
  const row = $('looks');
  if (Math.abs(e.deltaY) <= Math.abs(e.deltaX) || row.scrollWidth <= row.clientWidth) return;
  row.scrollLeft += e.deltaY;
  e.preventDefault();
}, { passive: false });
$('home-close').addEventListener('click', closeHome);

// ------------------------------------------------------------ the More sheet

const drawer = $('drawer');
// the layouts where the picture fills the page (stage.css says the same)
const filled = window.matchMedia('(min-width: 900px) and (min-height: 560px), '
  + '(orientation: landscape) and (max-height: 559px)');

// On a phone held upright the sheet starts under the picture, so what it
// changes stays in sight; a picture too tall for that leaves the sheet half
// the screen.
function placeDrawer() {
  if (filled.matches) { drawer.style.top = ''; return; }
  // the picture's height with the sheet open: stage.css, body[data-sheet="open"] .screen
  const picture = Math.min(window.innerWidth * 0.5625, window.innerHeight * 0.42);
  const under = document.querySelector('.top').getBoundingClientRect().bottom + picture;
  drawer.style.top = Math.round(Math.min(under, window.innerHeight * 0.5)) + 'px';
}

function openDrawer() {
  body.dataset.sheet = 'open';
  placeDrawer();
  drawer.hidden = false;
  scrim.hidden = false;
  drawer.classList.add('opening');
  requestAnimationFrame(() => requestAnimationFrame(() => drawer.classList.remove('opening')));
  app.inert = true;
  $('more').setAttribute('aria-expanded', 'true');
  $('drawer-close').focus({ preventScroll: true });
  settle();
}

function closeDrawer() {
  if (drawer.hidden) return;
  drawer.classList.add('closing');
  scrim.hidden = true;
  app.inert = body.dataset.view === 'home';
  $('more').setAttribute('aria-expanded', 'false');
  body.dataset.sheet = '';
  settle();
  setTimeout(() => { drawer.hidden = true; drawer.classList.remove('closing'); }, 260);
  $('more').focus({ preventScroll: true });
}

$('more').addEventListener('click', openDrawer);
window.addEventListener('resize', () => { if (!drawer.hidden) placeDrawer(); });
$('drawer-close').addEventListener('click', closeDrawer);
scrim.addEventListener('click', closeDrawer);

// appearance
const themes = Object.entries(SAY.themes).map(([name, label]) => {
  const b = el('button', 'segment', label);
  b.type = 'button';
  b.setAttribute('role', 'radio');
  b.dataset.theme = name;
  b.addEventListener('click', () => theme(name));
  return b;
});
$('theme').replaceChildren(...themes);
function theme(name) {
  if (name === 'auto') delete document.documentElement.dataset.theme;
  else document.documentElement.dataset.theme = name;
  store.set('stage.theme', name);
  for (const b of themes) {
    const on = b.dataset.theme === name;
    b.setAttribute('aria-checked', String(on));
    b.tabIndex = on ? 0 : -1;
  }
}
theme(store.get('stage.theme') || 'auto');

// stop, in two taps
let sureTimer = null;
$('stop').addEventListener('click', () => {
  const b = $('stop');
  if (b.dataset.sure === 'true') { clearTimeout(sureTimer); le.stop(); return; }
  b.dataset.sure = 'true';
  b.textContent = SAY.stopSure;
  sureTimer = setTimeout(() => { b.dataset.sure = 'false'; b.textContent = SAY.stop; }, 3000);
});

// ------------------------------------------------------------ the safety pair

function blackout() {
  const on = $('blackout').getAttribute('aria-checked') !== 'true';
  $('blackout').setAttribute('aria-checked', String(on));
  body.dataset.blackout = on ? 'on' : 'off';
  le.set('global.blackout', on);
}
function panic() { le.do('preset.panic'); }

steadyTap($('blackout'), quiet, blackout);
steadyTap($('panic'), quiet, panic);
steadyTap($('rec'), quiet, () => le.set('global.record', false));
$('handback').addEventListener('click', () => le.handback());
$('takeover').addEventListener('click', () => le.set('global.autopilot', false));

// how focus last moved: a pointer pressing something, or keys walking to it
let movedBy = 'pointer';
document.addEventListener('pointerdown', () => { movedBy = 'pointer'; }, true);
document.addEventListener('keydown', (e) => {
  if (/^(Tab|Arrow)/.test(e.key)) movedBy = 'keys';
}, true);

document.addEventListener('keydown', (e) => {
  if (e.key === 'Escape') {
    if (!drawer.hidden) { closeDrawer(); e.preventDefault(); } else if (body.dataset.view === 'home') { closeHome(); e.preventDefault(); }
    return;
  }
  if (e.metaKey || e.ctrlKey || e.altKey || e.repeat || body.dataset.view === 'home'
      || !drawer.hidden) return;
  const t = e.target;
  // typing means a field that takes letters: a knob, a switch or a button
  // with focus is not one
  const typing = t && (t.tagName === 'TEXTAREA' || t.tagName === 'SELECT' || t.isContentEditable
    || (t.tagName === 'INPUT' && !/^(range|checkbox|radio|button)$/.test(t.type)));
  if (typing) return;
  // Space still presses a button the keyboard went to; one a pointer
  // pressed has done its job, and Space is Blackout again
  const pressable = t && t.closest && t.closest('button, a, summary, [role="switch"]');
  const keyed = pressable && movedBy === 'keys';
  if (e.key === '0') { panic(); e.preventDefault(); }
  else if (e.key === 'b' || e.key === 'B' || (e.key === ' ' && !keyed)) { blackout(); e.preventDefault(); }
});

// ------------------------------------------------------------ a quiet stage (wide screens)

const wide = window.matchMedia('(hover: hover) and (min-width: 900px)');
let idleTimer = null, overChrome = false;
function wake() {
  body.classList.remove('idle');
  clearTimeout(idleTimer);
  idleTimer = setTimeout(() => {
    const focused = document.activeElement && document.activeElement !== document.body;
    if (wide.matches && !overChrome && !focused && body.dataset.view === 'stage'
        && drawer.hidden && le.link === 'live') body.classList.add('idle');
  }, 4500);
}
for (const type of ['pointermove', 'pointerdown', 'keydown', 'focusin']) {
  document.addEventListener(type, wake, { passive: true });
}
for (const sel of ['.top', '.deck', '.safety', '.more-button', '.flags']) {
  for (const n of document.querySelectorAll(sel)) {
    n.addEventListener('pointerenter', () => { overChrome = true; });
    n.addEventListener('pointerleave', () => { overChrome = false; });
  }
}

// ------------------------------------------------------------ follow the instrument

le.on('describe', build);
le.on('values', values);
le.on('status', status);
le.on('link', link);
le.on('event', (e) => {
  if (e.by === 'agent' || (e.event === 'glide' && le.state && le.state.pilot === 'agent')) {
    agentAt = Date.now();
    if (le.state) pilot(le.state);
  }
  if (e.event === 'refused' && e.id === 'global.audio') mic(SAY.audioNo);
  if (e.event === 'set' && e.id === 'global.audio' && e.value) mic('');
});
le.on('reply', ({ op, body: sent, reply }) => {
  if (op === 'set' && sent && sent.id === 'global.audio') {
    if (!reply.ok) { mic(SAY.audioNo); return; }
    mic('');
  }
  if (op === 'set' && sent && sent.id === 'global.hands' && !reply.ok) {
    handsNote(handsWords({ ready: false, missing: reply.fix ? 'model' : '',
      fix: reply.fix, why: reply.reason }));
    for (const row of pieces.get('global.hands') || []) row.input.checked = false;
    return;
  }
  if (op === 'set' && sent && sent.id === 'global.blackout' && !reply.ok) {
    $('blackout').setAttribute('aria-checked', String(!sent.value));
  }
  say(replyWords(reply));
});

link(le.link);
build();
if (le.link !== 'live') retry();
sizeCanvas();
if (body.dataset.view === 'home') openHome();
wake();
