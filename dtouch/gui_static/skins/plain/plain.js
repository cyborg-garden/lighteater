// The plain skin: every mode, look, control and command, with no styling.
// It exists to prove that le.js covers the whole surface, and to be read:
// a new skin starts as a copy of this file. docs/GUI.md is the guide.

import { connect } from '/gui/shared/le.js';

const $ = (id) => document.getElementById(id);
const el = (tag, text) => {
  const node = document.createElement(tag);
  if (text !== undefined) node.textContent = text;
  return node;
};

const LINK = {
  connecting: 'Connecting.',
  live: 'Connected.',
  offline: 'The instrument is not answering. Trying again.',
  'signed-out': 'This page is not signed in. Run "lighteater gui" in a terminal.',
  stopped: 'The instrument has stopped.',
};
const PILOT = {
  human: 'You are flying. The agent is paused until you hand back.',
  agent: 'The agent has the controls. Touch any control to take them.',
  auto: 'The autopilot is flying. Switch Autopilot off to take over.',
};

const le = await connect();
let drawn = new Map();        // control id -> every row that shows it
let lookButtons = new Map();  // look name -> its button
let modeButtons = new Map();  // mode id -> its button

function button(label, act) {
  const b = el('button', label);
  b.type = 'button';
  b.addEventListener('click', act);
  return b;
}

// One control as a row: a label, the input for its type, its value in
// words and its tip. The same control can be drawn more than once (a hero
// knob is also in its group), so every row is kept by id.
function row(c) {
  const p = el('p');
  p.dataset.id = c.id;
  const label = el('label', c.label + ' ');
  let input;
  if (c.type === 'slider') {
    input = el('input');
    input.type = 'range';
    input.min = c.min; input.max = c.max; input.step = c.step;
    input.addEventListener('input', () => le.set(c.id, Number(input.value)));
  } else if (c.type === 'toggle') {
    input = el('input');
    input.type = 'checkbox';
    input.addEventListener('change', () => le.set(c.id, input.checked));
  } else {
    input = el('select');
    for (const o of c.options) input.append(el('option', o.label));
    input.addEventListener('change',
      () => le.set(c.id, c.options[input.selectedIndex].value));
  }
  const out = el('output');
  label.append(input);
  p.append(label, ' ', out, ' ', el('small', c.tip));
  if (!drawn.has(c.id)) drawn.set(c.id, []);
  drawn.get(c.id).push({ p, input, out, c });
  return p;
}

// Build the page from the instrument's description. Runs at the start and
// again whenever the mode changes.
function build() {
  const model = le.controls();
  if (!model) return;
  drawn = new Map(); lookButtons = new Map(); modeButtons = new Map();

  $('modes').replaceChildren(...model.modes.map((m) => {
    const b = button(m.title, () => le.mode(m.id));
    b.dataset.mode = m.id;
    modeButtons.set(m.id, b);
    return b;
  }));
  $('about').textContent = model.mode.about;

  $('looks').replaceChildren(...model.looks.map((l) => {
    const b = button('', () => le.look(l.name));
    b.dataset.look = l.name;
    if (l.thumb) {
      const img = el('img');
      img.src = l.thumb; img.alt = ''; img.width = 160; img.height = 90;
      b.append(img, el('br'));
    }
    b.append(l.name);
    lookButtons.set(l.name, b);
    return b;
  }));

  $('heroes').replaceChildren(...model.heroes.map(row));
  $('groups').replaceChildren(...model.groups.map((g) => {
    const set = el('fieldset');
    set.dataset.group = g.id;
    set.append(el('legend', g.title), ...g.controls.map(row));
    return set;
  }));

  const command = (c) => {
    const b = button(c.label, () => le.do(c.name));
    b.dataset.command = c.name;
    return b;
  };
  $('commands').replaceChildren(...model.commands.map(command));
  $('shell').replaceChildren(...model.shell.map(command));
  values();
  status(le.state);
}

// Put the live values into the rows, and hide a control that does nothing
// right now (its row comes back when the control it waits on is on).
function values() {
  for (const [id, rows] of drawn) {
    const v = le.values[id];
    for (const { p, input, out, c } of rows) {
      p.hidden = le.visible[id] === false;
      if (v === undefined) continue;
      if (c.type === 'toggle') input.checked = !!v;
      else if (c.type === 'slider') {
        // a slider under the pointer keeps the pointer's value
        if (!input.matches(':active')) input.value = v;
      } else input.selectedIndex = c.options.findIndex((o) => o.value === v);
      out.textContent = c.type === 'slider' ? Number(v).toFixed(c.decimals) : '';
    }
  }
  $('autopilot').checked = !!le.values['global.autopilot'];
}

function status(s) {
  if (!s) return;
  const notes = [
    `${s.mode_title} / ${s.look}`, `${s.fps} fps`,
    `brightness ${s.brightness}`, `motion ${s.motion}`];
  if (s.recording) notes.push('recording');
  if (s.blackout) notes.push('blackout is on');
  if (s.flash_limiter && s.flash_limiter.active) {
    notes.push('the flash limiter is holding the output');
  }
  if (s.waiting_changes.length) notes.push('waiting: ' + s.waiting_changes.join(', '));
  $('status').textContent = notes.join(', ') + '.';
  $('pilot').textContent = PILOT[s.pilot] || '';
  $('pilot').dataset.pilot = s.pilot;
  $('handback').disabled = s.pilot !== 'human';
  $('record').checked = !!s.recording;
  $('blackout').checked = !!s.blackout;
  for (const [name, b] of lookButtons) b.setAttribute('aria-pressed', name === s.look);
  for (const [id, b] of modeButtons) b.setAttribute('aria-pressed', id === s.mode);
}

function link(state) {
  $('link').textContent = LINK[state] || state;
  $('link').dataset.link = state;
}

$('handback').addEventListener('click', () => le.handback());
$('record').addEventListener('change', (e) => le.set('global.record', e.target.checked));
$('blackout').addEventListener('change', (e) => le.set('global.blackout', e.target.checked));
$('autopilot').addEventListener('change', (e) => le.set('global.autopilot', e.target.checked));
$('panic').addEventListener('click', () => le.do('preset.panic'));
$('stop').addEventListener('click', () => le.stop());

le.on('describe', build);
le.on('values', values);
le.on('status', status);
le.on('link', link);
// every write is answered in words: show the last answer
le.on('reply', ({ reply }) => {
  if (reply.result === 'superseded') return;
  $('said').textContent = reply.message + (reply.hint ? '. ' + reply.hint : '');
});

link(le.link);
build();
le.preview($('preview'), { fps: 8, width: 480 });
