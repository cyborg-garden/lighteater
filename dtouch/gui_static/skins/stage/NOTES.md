# Stage: why it looks like this

1. The picture is the product. It fills the screen; every control floats on it or sits under it, never beside it. On a phone it takes all the height the controls leave, cropping at most a quarter, with a dim copy in the bars.
2. The first screen asks one question: how do you want to play. Four modes and "Let it play" as big picture tiles.
3. On stage there are only three kinds of thing: look tiles, at most three knobs, and the safety pair. Each knob is named for what it changes.
4. A look is a picture with its name under it. Favourites come first: bent cam, thermal, molten ink (veinwork), paper ink with the mirror fold (inkblot). A still too dark or too like a neighbour's shows the name on the tile instead.
5. Knobs are wide strips you drag anywhere along. A tap or a click never jumps a value; a drag, by finger or mouse, nudges it from where it is.
6. A double tap puts a knob back where it started. Values show only while you hold them: the fill says enough.
7. Everything else lives behind one "More" sheet: switches first, then moves, then fine tuning folded away. On a phone the sheet starts under the picture, and nothing dims the picture, so a change stays in sight. A move that repeats a control is left out.
8. Blackout and Panic are the biggest buttons and live apart from everything else, at the thumb's corner.
9. They take one tap. A tap that began as a scroll or a drag, or lands just as a sheet moves, does nothing. B or Space is Blackout and 0 is Panic wherever focus is, except in a text field; Space still presses a button the keyboard went to.
10. One accent at a time, taken from the mode. No borders on containers, no pills, no caps, no mono type.
11. Phone first: on a phone the picture sits on top and the controls stack under the thumb, so it works as a remote.
12. Who is playing is one line of words: you, the agent, or LightEater by itself, with the one action that changes it.
13. Camera and microphone say plainly when they are off and why (the reason is one tap away on the picture); nothing here can open either one.
14. When the instrument is gone the page says so, calmly, over the last picture, and how to start it again.
15. Light and dark follow the system unless you pick one; motion stops when you ask for less; nothing flashes.
16. The glitch rack goes with the look. A look or mode picked here turns it on only for a look that asks for it. When it is on anyway, the picture says so with a Turn off.

## How it is built

- `index.html` is the frame; `stage.js` wires it to `le.js`; `parts.js` draws the strips, switches and tiles; `words.js` holds every sentence and the favourites; `theme.js` picks light or dark before the first paint.
- The picture is drawn into a canvas from a hidden `#preview` image, so a new frame never blanks the old one.
- It keeps the plain skin's markers (`data-mode`, `data-look`, `data-id`, `data-command`, `#link`, `#pilot`, `#record`, `#blackout`, `#panic`, `#said`) so `scripts/gui_check.py` can find things.
- Nothing in `shared/` is the skin's own; it reads the stills, the hints and `le.js` like any skin.
