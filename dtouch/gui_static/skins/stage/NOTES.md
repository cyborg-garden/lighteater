# Stage: why it looks like this

1. The picture is the product. It fills the screen; every control floats on it or sits under it, never beside it.
2. The first screen asks one question: how do you want to play. Four modes and "Let it play" as big picture tiles.
3. On stage there are only three kinds of thing: look tiles, the few knobs that matter, and the safety pair.
4. A look is a picture, not a name. Favourites come first: bent cam, thermal, molten ink (veinwork), paper ink with the mirror fold (inkblot).
5. Hero knobs are wide strips you drag anywhere along. A tap never jumps a value; a drag nudges it from where it is.
6. A double tap puts a knob back where it started. Values show only while you hold them: the fill says enough.
7. Everything else lives behind one "More" sheet: switches first, then moves, then fine tuning folded away.
8. Blackout and Panic are the biggest buttons and live apart from everything else, at the thumb's corner.
9. They take one tap. A tap that began as a scroll or a drag, or lands just as a sheet moves, does nothing.
10. One accent at a time, taken from the mode. No borders on containers, no pills, no caps, no mono type.
11. Phone first: on a phone the picture sits on top and the controls stack under the thumb, so it works as a remote.
12. Who is playing is one line of words: you, the agent, or LightEater by itself, with the one action that changes it.
13. Camera and microphone say plainly when they are off and why; nothing here can open either one.
14. When the instrument is gone the page says so, calmly, over the last picture, and how to start it again.
15. Light and dark follow the system unless you pick one; motion stops when you ask for less; nothing flashes.

## How it is built

- `index.html` is the frame; `stage.js` wires it to `le.js`; `parts.js` draws the strips, switches and tiles; `words.js` holds every sentence and the favourites; `theme.js` picks light or dark before the first paint.
- The picture is drawn into a canvas from a hidden `#preview` image, so a new frame never blanks the old one.
- It keeps the plain skin's markers (`data-mode`, `data-look`, `data-id`, `data-command`, `#link`, `#pilot`, `#record`, `#blackout`, `#panic`, `#said`) so `scripts/gui_check.py` can find things.
- No change to `shared/`.
