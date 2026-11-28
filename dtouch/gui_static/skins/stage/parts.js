// The pieces the Stage skin is made of: strips (the big knobs), switches,
// choices, tiles and icons. Each piece is a DOM node plus an update(value)
// that puts a live value into it without rebuilding it. None of them talks
// to the instrument: they call back with the value the person chose.

export function el(tag, cls, text) {
  const node = document.createElement(tag);
  if (cls) node.className = cls;
  if (text !== undefined && text !== null) node.textContent = text;
  return node;
}

const SVG = 'http://www.w3.org/2000/svg';
const PATHS = {
  prev: 'M14.5 5.5 8 12l6.5 6.5',
  next: 'M9.5 5.5 16 12l-6.5 6.5',
  down: 'M6 9.5 12 15.5l6-6',
  close: 'M6.5 6.5l11 11M17.5 6.5l-11 11',
  more: 'M5 12h.01M12 12h.01M19 12h.01',
  panic: 'M12 4.5 21 19.5H3L12 4.5ZM12 10v4.2M12 16.9v.1',
  moon: 'M19 14.5A7.5 7.5 0 0 1 9.5 5a7.5 7.5 0 1 0 9.5 9.5Z',
};

/** A small line icon. */
export function icon(name, cls) {
  const svg = document.createElementNS(SVG, 'svg');
  svg.setAttribute('viewBox', '0 0 24 24');
  svg.setAttribute('aria-hidden', 'true');
  svg.setAttribute('class', 'icon icon-' + name + (cls ? ' ' + cls : ''));
  if (name === 'blackout') {
    const c = document.createElementNS(SVG, 'circle');
    c.setAttribute('cx', '12'); c.setAttribute('cy', '12'); c.setAttribute('r', '7.5');
    const h = document.createElementNS(SVG, 'path');
    h.setAttribute('d', 'M12 4.5a7.5 7.5 0 0 1 0 15Z');
    h.setAttribute('class', 'fill');
    svg.append(c, h);
    return svg;
  }
  const p = document.createElementNS(SVG, 'path');
  p.setAttribute('d', PATHS[name] || '');
  svg.append(p);
  return svg;
}

const clamp = (x, a, b) => Math.min(b, Math.max(a, x));

function snap(c, v) {
  const step = c.step || 0;
  let x = clamp(v, c.min, c.max);
  if (step >= 1) x = Math.round((x - c.min) / step) * step + c.min;
  return Number(x.toFixed(Math.max(c.decimals || 0, 0) + 2));
}

/** What a slider says while it is held: a whole number for a control that
 *  moves in whole steps, else how far along it is. */
function sliderText(c, v) {
  if ((c.step || 0) >= 1) return String(Math.round(v));
  const p = (v - c.min) / (c.max - c.min || 1);
  return Math.round(p * 100) + '%';
}

/** A slider as a wide strip. A drag, by finger or mouse, moves the value
 *  from where it is, so a stray tap or click never jumps it. A double tap
 *  or double click puts it back to its default. The range input inside
 *  carries the keyboard and the name for assistive technology; the
 *  control's tip shows on hover. */
export function sliderStrip(c, onSet, { compact = false } = {}) {
  const root = el('div', 'strip' + (compact ? ' compact' : ''));
  root.dataset.id = c.id;
  root.dataset.type = 'slider';
  const fill = el('div', 'strip-fill');
  const label = el('span', 'strip-label', c.label);
  const value = el('span', 'strip-value');
  const input = el('input', 'strip-input');
  input.type = 'range';
  input.min = c.min; input.max = c.max;
  input.step = (c.step || 0) >= 1 ? c.step : (c.max - c.min) / 100;
  input.setAttribute('aria-label', c.label);
  if (c.tip) { root.title = c.tip; input.setAttribute('aria-description', c.tip); }
  root.append(fill, label, value, input);

  let current = Number(c.value);
  let holding = false, keyedAt = 0, lastTap = 0;

  const draw = (v) => {
    const p = clamp((v - c.min) / (c.max - c.min || 1), 0, 1);
    root.style.setProperty('--p', p.toFixed(4));
    value.textContent = sliderText(c, v);
    input.setAttribute('aria-valuetext', sliderText(c, v));
  };
  const choose = (v) => {
    current = snap(c, v);
    input.value = current;
    draw(current);
    onSet(c.id, current);
  };

  input.addEventListener('input', () => { keyedAt = performance.now(); choose(Number(input.value)); });
  input.addEventListener('focus', () => root.classList.add('active'));
  input.addEventListener('blur', () => { if (!holding) root.classList.remove('active'); });

  let start = null;
  root.addEventListener('pointerdown', (e) => {
    if (e.button !== 0) return;
    const box = root.getBoundingClientRect();
    start = { x: e.clientX, v: current, w: box.width, moved: false, id: e.pointerId };
    root.setPointerCapture(e.pointerId);
    holding = true;
    root.classList.add('active');
    if (e.pointerType === 'mouse') input.focus({ preventScroll: true });
    e.preventDefault();
  });
  root.addEventListener('pointermove', (e) => {
    if (!start || e.pointerId !== start.id) return;
    const dx = e.clientX - start.x;
    if (!start.moved && Math.abs(dx) < 6) return;
    start.moved = true;
    choose(start.v + (dx / start.w) * (c.max - c.min));
  });
  const release = (e) => {
    if (!start || e.pointerId !== start.id) return;
    const tapped = !start.moved && e.type === 'pointerup';
    start = null;
    holding = false;
    if (document.activeElement !== input) root.classList.remove('active');
    if (tapped) {
      const now = performance.now();
      if (now - lastTap < 320) { choose(Number(c.default)); lastTap = 0; } else lastTap = now;
    }
  };
  root.addEventListener('pointerup', release);
  root.addEventListener('pointercancel', release);

  draw(current);
  input.value = current;
  return {
    node: root, focus: input,
    update(v, visible) {
      root.hidden = visible === false;
      if (v === undefined || holding || performance.now() - keyedAt < 500) return;
      current = Number(v);
      if (document.activeElement !== input) input.value = current;
      draw(current);
    },
  };
}

/** A list control as a strip: the choice in the middle, a step either way
 *  at the ends. */
export function cycleStrip(c, onSet, { compact = false } = {}) {
  const root = el('div', 'strip cycle' + (compact ? ' compact' : ''));
  root.dataset.id = c.id;
  root.dataset.type = 'cycle';
  root.setAttribute('role', 'group');
  root.setAttribute('aria-label', c.label);
  if (c.tip) root.title = c.tip;
  const prev = el('button', 'cycle-step prev');
  prev.type = 'button';
  prev.setAttribute('aria-label', 'Previous ' + c.label.toLowerCase());
  prev.append(icon('prev'));
  const next = el('button', 'cycle-step next');
  next.type = 'button';
  next.setAttribute('aria-label', 'Next ' + c.label.toLowerCase());
  next.append(icon('next'));
  const mid = el('span', 'cycle-mid');
  const label = el('span', 'strip-label', c.label);
  const value = el('output', 'cycle-value');
  value.setAttribute('aria-live', 'polite');
  mid.append(label, value);
  root.append(prev, mid, next);

  let index = Math.max(0, c.options.findIndex((o) => o.value === c.value));
  const draw = () => { value.textContent = c.options[index] ? niceOption(c.options[index].label) : ''; };
  const step = (d) => {
    index = (index + d + c.options.length) % c.options.length;
    draw();
    onSet(c.id, c.options[index].value);
  };
  prev.addEventListener('click', () => step(-1));
  next.addEventListener('click', () => step(1));
  draw();
  return {
    node: root, focus: next,
    update(v, visible) {
      root.hidden = visible === false;
      const i = c.options.findIndex((o) => o.value === v);
      if (i >= 0 && i !== index) { index = i; draw(); }
    },
  };
}

function niceOption(text) {
  const s = String(text);
  return s && s[0] === s[0].toLowerCase() ? s[0].toUpperCase() + s.slice(1) : s;
}

/** An on/off control as a row with a switch: the whole row is the target. */
export function switchRow(id, labelText, hintText, onSet) {
  const root = el('label', 'switch-row');
  if (id) root.dataset.id = id;
  const words = el('span', 'switch-words');
  const label = el('span', 'switch-label', labelText);
  words.append(label);
  const hint = el('span', 'switch-hint', hintText || '');
  if (hintText) words.append(hint);
  const input = el('input', 'switch-input');
  input.type = 'checkbox';
  input.setAttribute('role', 'switch');
  const knob = el('span', 'switch');
  knob.setAttribute('aria-hidden', 'true');
  root.append(words, input, knob);
  input.addEventListener('change', () => onSet(id, input.checked));
  return {
    node: root, input, hint,
    update(v, visible) {
      root.hidden = visible === false;
      if (v !== undefined) input.checked = !!v;
    },
  };
}

/** A list control on the More sheet: a row of choices when there are a few,
 *  a native list when there are many (a phone shows its own picker). */
export function choiceRow(c, onSet) {
  const root = el('div', 'choice-row');
  root.dataset.id = c.id;
  const label = el('span', 'choice-label', c.label);
  root.append(label);
  if (c.options.length <= 4) {
    const group = el('div', 'segments');
    group.setAttribute('role', 'radiogroup');
    group.setAttribute('aria-label', c.label);
    const buttons = c.options.map((o) => {
      const b = el('button', 'segment', niceOption(o.label));
      b.type = 'button';
      b.setAttribute('role', 'radio');
      b.addEventListener('click', () => { mark(o.value); onSet(c.id, o.value); });
      group.append(b);
      return b;
    });
    const mark = (v) => buttons.forEach((b, i) => {
      const on = c.options[i].value === v;
      b.setAttribute('aria-checked', String(on));
      b.tabIndex = on ? 0 : -1;
    });
    group.addEventListener('keydown', (e) => {
      const d = { ArrowRight: 1, ArrowDown: 1, ArrowLeft: -1, ArrowUp: -1 }[e.key];
      if (!d) return;
      e.preventDefault();
      const at = buttons.indexOf(document.activeElement);
      const b = buttons[(at + d + buttons.length) % buttons.length];
      b.focus();
      b.click();
    });
    root.append(group);
    mark(c.value);
    return {
      node: root,
      update(v, visible) { root.hidden = visible === false; if (v !== undefined) mark(v); },
    };
  }
  const select = el('select', 'choice-select');
  select.setAttribute('aria-label', c.label);
  for (const o of c.options) select.append(el('option', null, niceOption(o.label)));
  select.addEventListener('change', () => onSet(c.id, c.options[select.selectedIndex].value));
  const wrap = el('span', 'select-wrap');
  wrap.append(select, icon('down'));
  root.append(wrap);
  return {
    node: root,
    update(v, visible) {
      root.hidden = visible === false;
      const i = c.options.findIndex((o) => o.value === v);
      if (i >= 0 && document.activeElement !== select) select.selectedIndex = i;
    },
  };
}

/** A look as a picture with its name under it. A look with no still shows
 *  its name on the tile instead; so does one `namePlainStills` finds too
 *  dark or too like a neighbour's to tell apart. */
export function lookTile(mode, look, name, onPick) {
  const b = el('button', 'look');
  b.type = 'button';
  b.dataset.look = look.name;
  b.dataset.lookMode = mode;
  b.setAttribute('aria-label', name);
  b.title = name;
  const pic = el('span', 'look-pic');
  if (look.thumb) {
    const img = el('img');
    img.alt = '';
    img.decoding = 'async';
    img.width = 160; img.height = 90;
    img.src = look.thumb;
    pic.append(img);
  } else {
    b.classList.add('named');
  }
  pic.append(el('span', 'look-name', name));
  b.append(pic, el('span', 'look-cap', name));
  b.addEventListener('click', () => onPick(look.name));
  return b;
}

/** Give the name, not the picture, to each tile in a row whose still is
 *  nearly black, or nearly the same as one earlier in the row: the first of
 *  two alike keeps its picture. Both tests run on a 32x18 colour copy, with
 *  the numbers scripts/make_look_thumbs.py reports by (DARK, SAME). */
export async function namePlainStills(tiles) {
  const imgs = await Promise.all(tiles.map((t) => {
    const img = t.querySelector('img');
    return img ? img.decode().then(() => img, () => null) : null;
  }));
  const seen = [];
  imgs.forEach((img, i) => {
    const v = img && smallPrint(img);
    if (!v) return;
    const mean = v.reduce((a, x) => a + x, 0) / v.length;
    const alike = seen.some((p) => p.reduce((a, x, k) => a + Math.abs(x - v[k]), 0) / v.length < 6);
    seen.push(v);
    if (mean < 12 || alike) tiles[i].classList.add('named');
  });
}

function smallPrint(img) {
  try {
    const c = document.createElement('canvas');
    c.width = 32; c.height = 18;
    const g = c.getContext('2d', { willReadFrequently: true });
    g.imageSmoothingQuality = 'high';
    g.drawImage(img, 0, 0, 32, 18);
    const d = g.getImageData(0, 0, 32, 18).data;
    const v = [];
    for (let i = 0; i < d.length; i += 4) v.push(d[i], d[i + 1], d[i + 2]);
    return v;
  } catch (e) { return null; }
}

/** A button that ignores a tap that was really a scroll or a drag, or one
 *  that lands while the page is still settling after a sheet moved. For
 *  Blackout and Panic: one tap, never an accident. */
export function steadyTap(button, quietUntil, act) {
  let down = null;
  button.addEventListener('pointerdown', (e) => { down = { x: e.clientX, y: e.clientY }; });
  button.addEventListener('pointercancel', () => { down = null; });
  button.addEventListener('click', (e) => {
    const moved = down && e.detail > 0 &&
      Math.hypot(e.clientX - down.x, e.clientY - down.y) > 14;
    down = null;
    if (moved || performance.now() < quietUntil()) return;
    act(e);
  });
}
