// le.js: the LightEater control surface, for a page the instrument serves.
//
//   import { connect } from '/gui/shared/le.js';
//   const le = await connect();
//   le.on('status', (s) => ...);            // about once a second
//   await le.set('physarum.gain', 1.8);     // every write answers in words
//   le.preview(document.querySelector('img'));
//   const model = le.controls();            // grouped, labelled controls
//
// One file, no dependencies, no build step. The page signs in with a cookie
// the instrument gave the browser (`lighteater gui`), so every request here
// acts as the person at the desk. docs/GUI.md is the guide.

const ORIGIN = new URL(import.meta.url).origin;
const TRANSPORT = { 'global.record': 'record', 'global.blackout': 'blackout',
                    'global.autopilot': 'autopilot' };
const sleep = (ms) => new Promise((done) => setTimeout(done, ms));

function refusal(error, reason) {
  return { ok: false, result: 'refused', error, reason, message: 'refused: ' + reason };
}

// ---------------------------------------------------------------------------
// plain helpers: no network, no document. A skin may use them on their own.
// ---------------------------------------------------------------------------

/** A panel row name as a label: "matte" is "Matte", "Record (R)" is "Record". */
export function humanLabel(text) {
  const s = String(text == null ? '' : text).replace(/\s*\([^)]{1,2}\)\s*$/, '')
    .replace(/_/g, ' ').trim();
  return s ? s[0].toUpperCase() + s.slice(1) : s;
}

/** "SOURCE" is "Source". */
export function sectionTitle(text) {
  const s = String(text || '').toLowerCase();
  return s ? s[0].toUpperCase() + s.slice(1) : s;
}

/** How many decimals show a slider's value: enough for about a hundred
 *  steps across its range, none for a control that moves in whole steps. */
export function decimalsFor(p) {
  if (p.step) {
    const text = String(p.step);
    return text.includes('.') ? Math.min(text.split('.')[1].length, 4) : 0;
  }
  const range = Number(p.max) - Number(p.min);
  if (!(range > 0)) return 2;
  return Math.max(0, Math.min(4, Math.ceil(-Math.log10(range / 100))));
}

/** A value in words: "on", "fire", "0.0125". `control` is one from
 *  `groupControls`. */
export function formatValue(control, value) {
  if (value === undefined || value === null) return '';
  if (control.type === 'toggle') return value ? 'on' : 'off';
  if (control.type === 'cycle') {
    const hit = (control.options || []).find((o) => o.value === value);
    return hit ? hit.label : String(value);
  }
  const n = Number(value);
  return Number.isFinite(n) ? n.toFixed(control.decimals) : String(value);
}

/** Turn the instrument's description into what a page draws.
 *
 *  `surface` is the reply to describe(). Options: `mode` (default: the
 *  active one), `values` and `visible` (id to value, id to bool: the live
 *  state, when the page has it), `look` (the active look's name), `hints`
 *  (shared/hints.json) and `thumbs` (shared/thumbs/index.json).
 *
 *  Returns { mode, modes, looks, heroes, groups, transport, commands,
 *  shell, byId }. See docs/GUI.md for each field. */
export function groupControls(surface, opts = {}) {
  const hints = opts.hints || {};
  const values = opts.values || {};
  const shown = opts.visible || {};
  const modeId = opts.mode || (surface.active && surface.active.mode)
    || Object.keys(surface.modes)[0];
  const m = surface.modes[modeId];
  const sharedIds = new Set(m.shared_params || []);
  const raw = [];
  for (const [id, p] of Object.entries(m.params)) raw.push([id, p]);
  for (const [id, p] of Object.entries(surface.shared.params)) {
    // while running, the shared list is the active mode's own; for any
    // other mode it is the ones that mode has, plus the shell's
    if (m.active || sharedIds.has(id) || p.agent_only) raw.push([id, p]);
  }

  const byId = {};
  for (const [id, p] of raw) {
    const type = p.type === 'number' ? 'slider' : p.type;
    const c = {
      id, scope: id.split('.')[0], type,
      label: (hints.labels && hints.labels[id]) || humanLabel(p.label),
      tip: p.tip || '',
      section: (hints.sections && hints.sections[id]) || p.section || null,
      value: id in values ? values[id] : ('value' in p ? p.value : p.default),
      default: p.default,
      needs: p.needs || null, needsLabel: null,
      locked: p.locked || null, agentOnly: !!p.agent_only,
      gated: !!p.gated, scene: !!p.scene_change, hero: false,
    };
    if (type === 'slider') {
      c.min = p.min; c.max = p.max;
      c.decimals = decimalsFor(p);
      c.step = p.step || Math.pow(10, -c.decimals);
    }
    if (p.options) {
      const names = (hints.options && hints.options[id]) || {};
      c.options = p.options.map((value) => ({
        value, label: names[String(value)] || String(value) }));
    }
    byId[id] = c;
  }
  for (const [id, p] of raw) {
    const c = byId[id];
    if (c.needs && byId[c.needs]) c.needsLabel = byId[c.needs].label;
    if (id in shown) c.visible = !!shown[id];
    else if ('visible' in p) c.visible = !!p.visible;
    // not running: a gated control shows when the one it waits on is on
    else c.visible = !(c.gated && c.needs && byId[c.needs]) || !!byId[c.needs].value;
    c.text = formatValue(c, c.value);
  }

  const groups = [];
  const groupFor = (id, title) => {
    let g = groups.find((x) => x.id === id);
    if (!g) { g = { id, title, controls: [] }; groups.push(g); }
    return g;
  };
  const transport = {};
  const later = [];
  for (const [id] of raw) {
    const c = byId[id];
    if (TRANSPORT[id]) transport[TRANSPORT[id]] = c;
    else if (c.scope === modeId) {
      const s = c.section || 'MORE';
      groupFor(modeId + '.' + s.toLowerCase(), sectionTitle(s)).controls.push(c);
    } else later.push(c);
  }
  for (const c of later) {
    if (c.scope === 'signal') groupFor('signal', 'Signal').controls.push(c);
    else groupFor('output', 'Output').controls.push(c);
  }

  const own = raw.map(([id]) => byId[id]).filter((c) => c.scope === modeId);
  const heroes = ((hints.hero && hints.hero[modeId]) || [])
    .map((id) => byId[id]).filter(Boolean);
  for (const c of own) {
    // a mode with no hints still gets a few: its first sliders
    if (heroes.length >= 3) break;
    if (c.type === 'slider' && !heroes.includes(c)) heroes.push(c);
  }
  for (const c of heroes) c.hero = true;

  const look = opts.look !== undefined ? opts.look
    : (surface.active && m.active ? surface.active.look : null);
  const files = (opts.thumbs && opts.thumbs.looks && opts.thumbs.looks[modeId]) || {};
  const command = ([name, c]) => ({
    name, label: c.help, key: c.key || null, scene: !!c.takes_flash_budget,
    personOnly: c.agent === false });
  return {
    mode: { id: modeId, title: m.title, about: m.about, active: !!m.active },
    modes: Object.entries(surface.modes).map(([id, x]) => ({
      id, title: x.title, about: x.about, active: !!x.active })),
    looks: (m.looks || []).map((l) => ({
      name: l.name, builtin: !!l.builtin, active: l.name === look, glitch: !!l.glitch,
      thumb: files[l.name] ? '/gui/shared/thumbs/' + files[l.name] : null })),
    heroes, groups, transport,
    commands: Object.entries(m.commands || {}).map(command),
    shell: Object.entries(surface.shared.commands || {}).map(command),
    byId,
  };
}

// ---------------------------------------------------------------------------
// the client
// ---------------------------------------------------------------------------

export class LightEater {
  /** `every`: seconds between status lines. `poll`: seconds between reads
   *  of the live values. `base`: the instrument's origin (this file's own). */
  constructor({ base = ORIGIN, every = 1, poll = 0.5 } = {}) {
    this.base = base;
    this.every = every;
    this.poll = poll;
    this.link = 'connecting';   // connecting | live | offline | signed-out | stopped
    this.surface = null;        // the last describe()
    this.state = null;          // the last status
    this.values = {};           // id -> value, live
    this.visible = {};          // id -> does it act right now
    this.hints = {};
    this.thumbs = {};
    this._seq = 0;
    this._listeners = {};
    this._sets = new Map();     // id -> the set in flight and the one waiting
    this._touched = new Map();  // id -> when this page last set it
    this._watching = false;
  }

  /** Listen: 'status', 'event', 'values', 'describe', 'reply', 'link'.
   *  Returns a function that stops listening. */
  on(type, fn) {
    (this._listeners[type] = this._listeners[type] || new Set()).add(fn);
    return () => this._listeners[type].delete(fn);
  }

  _emit(type, data) {
    for (const fn of this._listeners[type] || []) {
      try { fn(data); } catch (e) { console.error(e); }
    }
  }

  _setLink(link) {
    if (link === this.link) return;
    this.link = link;
    this._emit('link', link);
  }

  async _ask(method, path, body) {
    let r;
    try {
      r = await fetch(this.base + path, {
        method, cache: 'no-store', credentials: 'same-origin',
        headers: body === undefined ? {} : { 'Content-Type': 'application/json' },
        body: body === undefined ? undefined : JSON.stringify(body),
      });
    } catch (e) {
      if (this.link !== 'stopped') this._setLink('offline');
      return refusal('unreachable', 'the instrument did not answer; it may have stopped');
    }
    if (r.status === 401) {
      this._setLink('signed-out');
      return refusal('signed_out', 'this page is not signed in; run `lighteater gui` again');
    }
    try {
      const reply = await r.json();
      if (reply && reply.error === 'not_running') this._setLink('stopped');
      return reply;
    } catch (e) {
      return refusal('bad_reply', 'the instrument sent something that is not JSON');
    }
  }

  async _file(path) {
    try {
      const r = await fetch(this.base + path, { cache: 'no-store', credentials: 'same-origin' });
      return r.ok ? await r.json() : {};
    } catch (e) { return {}; }
  }

  /** Read the surface, then follow the instrument. Never throws: look at
   *  `link` ('live', or 'signed-out', 'offline', 'stopped'). */
  async start() {
    [this.hints, this.thumbs] = await Promise.all([
      this._file('/gui/shared/hints.json'),
      this._file('/gui/shared/thumbs/index.json')]);
    const st = await this.status();
    if (st.ok) { this._seq = st.seq || 0; this.state = st; }
    const d = await this.describe({ fresh: true });
    if (d.ok) { this._setLink('live'); this.watch(); }
    return this;
  }

  // ----- reads -----

  /** Everything the instrument does: modes, parameters, commands, looks. */
  async describe({ fresh = false } = {}) {
    if (this.surface && !fresh) return this.surface;
    const d = await this._ask('GET', '/describe');
    if (!d.ok) return d;
    this.surface = d;
    const values = {}, visible = {};
    const take = (params) => {
      for (const [id, p] of Object.entries(params)) {
        if ('value' in p) values[id] = p.value;
        if ('visible' in p) visible[id] = p.visible;
      }
    };
    for (const m of Object.values(d.modes)) take(m.params);
    take(d.shared.params);
    this.values = values;
    this.visible = visible;
    this._emit('describe', d);
    this._emit('values', this.values);
    return d;
  }

  /** One status reading (the stream delivers them to on('status')). */
  status() { return this._ask('GET', '/status'); }

  /** One value, or with no id every value of the active mode. */
  get(id) { return this._ask('GET', '/get' + (id ? '?id=' + encodeURIComponent(id) : '')); }

  /** Start the status stream (start() already has). It reconnects by
   *  itself. Returns a function that stops it. */
  watch() {
    if (!this._watching) {
      this._watching = true;
      this._follow();
      this._pollValues();
    }
    return () => this.unwatch();
  }

  unwatch() {
    this._watching = false;
    if (this._abort) this._abort.abort();
  }

  async _follow() {
    let wait = 500, refused = 0;
    while (this._watching) {
      const t0 = Date.now();
      const ended = await this._stream();
      if (!this._watching || ended === 'signed-out') return;
      // nothing listens on the port any more: on the loopback that means
      // the instrument has ended (a new one is on a new port, with a new
      // sign-in), so twice in a row is enough to say so
      refused = ended === 'refused' ? refused + 1 : 0;
      if (ended === 'stopped' || refused >= 2) { this._setLink('stopped'); return; }
      this._setLink('offline');
      // a stream that ran for a while earns a quick retry; one that fails
      // at once backs off, up to five seconds
      wait = Date.now() - t0 > 5000 ? 500 : Math.min(wait * 2, 5000);
      await sleep(wait);
    }
  }

  async _stream() {
    this._abort = new AbortController();
    let r;
    try {
      r = await fetch(`${this.base}/watch?every=${this.every}&since=${this._seq}`, {
        cache: 'no-store', credentials: 'same-origin', signal: this._abort.signal });
    } catch (e) { return 'refused'; }
    if (r.status === 401) { this._setLink('signed-out'); return 'signed-out'; }
    if (r.status === 503) return 'stopped';
    if (!r.ok || !r.body) return 'lost';
    const reader = r.body.getReader();
    const text = new TextDecoder();
    let buf = '';
    try {
      for (;;) {
        const { value, done } = await reader.read();
        if (done) return 'lost';
        buf += text.decode(value, { stream: true });
        let cut;
        while ((cut = buf.indexOf('\n')) >= 0) {
          const line = buf.slice(0, cut).trim();
          buf = buf.slice(cut + 1);
          if (!line) continue;
          const ended = this._line(JSON.parse(line));
          if (ended) return ended;
        }
      }
    } catch (e) { return 'lost'; }
  }

  _line(msg) {
    if (msg.type === 'end') {
      return msg.reason === 'time' ? 'lost' : 'stopped';
    }
    this._setLink('live');
    if (msg.type === 'status') {
      this.state = msg;
      this._emit('status', msg);
      const active = this.surface && this.surface.active;
      const looks = active && this.surface.modes[msg.mode]
        ? this.surface.modes[msg.mode].looks.map((l) => l.name) : [];
      // a new mode, or a look this page has not heard of (one just saved
      // in the window): describe again, once per such look
      const strange = msg.look && !looks.includes(msg.look) && msg.look !== this._strange;
      if (active && (active.mode !== msg.mode || strange)) {
        if (strange) this._strange = msg.look;
        this.describe({ fresh: true });
      } else if (active) active.look = msg.look;
    } else if (msg.type === 'event') {
      this._seq = Math.max(this._seq, msg.seq || 0);
      this._emit('event', msg);
      this._soon();
    }
    return null;
  }

  async _pollValues() {
    while (this._watching) {
      await sleep(this.poll * 1000);
      const hidden = typeof document !== 'undefined' && document.hidden;
      if (this._watching && !hidden && this.link === 'live') await this.refresh();
    }
  }

  _soon() {
    clearTimeout(this._soonTimer);
    this._soonTimer = setTimeout(() => this.refresh(), 60);
  }

  /** Read the live values now (the page does this by itself twice a
   *  second and after every change). */
  async refresh() {
    if (this._refreshing) return;
    this._refreshing = true;
    try {
      const r = await this.get();
      if (!r.ok) return;
      if (this.surface && this.surface.active && r.mode !== this.surface.active.mode) {
        await this.describe({ fresh: true });
        return;
      }
      const now = Date.now();
      let changed = false;
      for (const [id, v] of Object.entries(r.values)) {
        // a control this page is moving keeps the page's value until the
        // instrument has had a moment to catch up
        const mine = this._sets.has(id) || now - (this._touched.get(id) || 0) < 400;
        if (!mine && this.values[id] !== v) { this.values[id] = v; changed = true; }
      }
      for (const [id, v] of Object.entries(r.visible || {})) {
        if (this.visible[id] !== v) { this.visible[id] = v; changed = true; }
      }
      if (changed) this._emit('values', this.values);
    } finally { this._refreshing = false; }
  }

  // ----- writes: each resolves with the instrument's reply, never throws.
  // reply.result is applied | gliding | deferred | refused, and
  // reply.message says it in words. -----

  async _write(op, path, body) {
    const reply = await this._ask('POST', path, body);
    this._emit('reply', { op, body, reply });
    this._soon();
    return reply;
  }

  /** Set a parameter by id. `glide`: seconds to slide there (sliders).
   *  Sets to one id never pile up: while one is on its way only the
   *  latest value waits, and an overtaken call resolves 'superseded'. */
  set(id, value, { glide = 0 } = {}) {
    this.values[id] = value;
    this._touched.set(id, Date.now());
    this._emit('values', this.values);
    const slot = this._sets.get(id);
    if (slot) {
      if (slot.next) {
        slot.next.done({ ok: true, result: 'superseded', id,
                         message: 'superseded: a later set took its place' });
      }
      return new Promise((done) => { slot.next = { value, glide, done }; });
    }
    return this._send(id, value, glide);
  }

  async _send(id, value, glide) {
    const slot = { next: null };
    this._sets.set(id, slot);
    const reply = await this._ask('POST', '/set', { id, value, glide });
    this._emit('reply', { op: 'set', body: { id, value, glide }, reply });
    this._touched.set(id, reply.ok ? Date.now() : 0);
    this._sets.delete(id);
    if (slot.next) {
      const { value: v, glide: g, done } = slot.next;
      this._send(id, v, g).then(done);
    } else this._soon();
    return reply;
  }

  /** Run a named command (describe lists them). */
  do(command) { return this._write('do', '/do', { command }); }

  /** Switch mode by id. */
  mode(name) { return this._write('mode', '/mode', { name }); }

  /** Recall a look by name; its mode is switched to first. */
  look(name) { return this._write('look', '/look', { name }); }

  /** Hand the controls to the agent. */
  handback() { return this._write('handback', '/handback', {}); }

  /** Play a cue list (docs/AGENT.md), or only check it. */
  cue(cues, { check = false } = {}) {
    return this._write('cue', '/cue', { cues, action: check ? 'check' : 'play' });
  }

  cueStop() { return this._write('cue', '/cue', { action: 'stop' }); }

  /** End the instrument. The page stays, and says it has stopped. */
  async stop() {
    const reply = await this._write('stop', '/stop', {});
    if (reply.ok) { this.unwatch(); this._setLink('stopped'); }
    return reply;
  }

  // ----- the picture -----

  /** The URL of the clean output frame, scaled to `width` pixels. */
  snapshotUrl({ width = 480, quality = 70, format = 'jpg' } = {}) {
    const q = format === 'png' ? `w=${width}` : `w=${width}&q=${quality}`;
    return `${this.base}/snapshot.${format === 'png' ? 'png' : 'jpg'}?${q}`;
  }

  /** Keep an <img> showing the live picture, at most `fps` times a second
   *  and never with two requests in flight. It rests while the tab is
   *  hidden. With no image it makes one: draw `handle.image` from
   *  `onframe`. Returns { image, stop() }. */
  preview(image, { fps = 8, width = 480, quality = 70, onframe = null } = {}) {
    const img = image || new Image();
    const period = 1000 / Math.min(Math.max(fps, 0.2), 30);
    let stopped = false, timer = null, started = 0, n = 0;
    const next = () => {
      if (stopped) return;
      if (document.hidden || this.link === 'stopped' || this.link === 'signed-out') {
        timer = setTimeout(next, 500);
        return;
      }
      started = performance.now();
      img.src = this.snapshotUrl({ width, quality }) + '&n=' + (++n);
    };
    const loaded = () => {
      if (onframe) onframe(img);
      timer = setTimeout(next, Math.max(0, period - (performance.now() - started)));
    };
    const failed = () => { timer = setTimeout(next, 1000); };
    img.addEventListener('load', loaded);
    img.addEventListener('error', failed);
    next();
    return {
      image: img,
      stop() {
        stopped = true;
        clearTimeout(timer);
        img.removeEventListener('load', loaded);
        img.removeEventListener('error', failed);
      },
    };
  }

  // ----- what to draw -----

  /** The controls of a mode (default: the active one), grouped and
   *  labelled, with their live values. See `groupControls`. */
  controls({ mode } = {}) {
    if (!this.surface) return null;
    return groupControls(this.surface, {
      mode, values: this.values, visible: this.visible, hints: this.hints,
      thumbs: this.thumbs,
      look: this.state && (!mode || mode === this.state.mode) ? this.state.look : undefined,
    });
  }

  /** The still for a built-in look, or null when there is none. */
  lookThumb(mode, look) {
    const files = (this.thumbs.looks && this.thumbs.looks[mode]) || {};
    return files[look] ? this.base + '/gui/shared/thumbs/' + files[look] : null;
  }

  // ----- skins -----

  /** { skins: [{name, title, about, url}], current }. */
  skins() { return this._ask('GET', '/gui/skins.json'); }

  /** Choose a skin and remember it. The reply carries its `url`. */
  useSkin(name) { return this._ask('POST', '/gui/skin', { name }); }
}

// ---------------------------------------------------------------------------
// one client per page, by name
// ---------------------------------------------------------------------------

let current = null;

function client() {
  if (!current) throw new Error('call connect() first');
  return current;
}

/** Connect this page to the instrument that served it. Resolves with the
 *  client once the surface is read and the status stream is running. It
 *  does not throw when there is nothing to reach: check `le.link`. */
export async function connect(options) {
  if (current) current.unwatch();
  current = new LightEater(options);
  return current.start();
}

export const describe = (o) => client().describe(o);
export const status = () => client().status();
export const get = (id) => client().get(id);
export const on = (type, fn) => client().on(type, fn);
export const onStatus = (fn) => client().on('status', fn);
export const set = (id, value, o) => client().set(id, value, o);
// `do` is a reserved word: the method is le.do(); the bare function is
// `run`, also exported under the name `do` (import { do as run }).
export const run = (command) => client().do(command);
export { run as do };
export const mode = (name) => client().mode(name);
export const look = (name) => client().look(name);
export const handback = () => client().handback();
export const stop = () => client().stop();
export const preview = (image, o) => client().preview(image, o);
export const controls = (o) => client().controls(o);
