// The skin switcher at /gui/skins/: lists every skin and remembers the
// one that is picked.

import { LightEater } from '/gui/shared/le.js';

const le = new LightEater();
const list = document.getElementById('skins');
const said = document.getElementById('said');

const reply = await le.skins();
if (!reply.ok) {
  said.textContent = reply.message;
} else {
  for (const skin of reply.skins) {
    const item = document.createElement('li');
    const pick = document.createElement('button');
    pick.type = 'button';
    pick.dataset.skin = skin.name;
    pick.textContent = skin.title + (skin.name === reply.current ? ' (in use)' : '');
    pick.addEventListener('click', async () => {
      const r = await le.useSkin(skin.name);
      if (r.ok) window.location.href = r.url;
      else said.textContent = r.message;
    });
    item.append(pick, ' ', skin.about);
    list.append(item);
  }
}
