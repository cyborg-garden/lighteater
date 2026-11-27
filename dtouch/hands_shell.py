"""The shell's side of hands: one object the Host holds and calls.

`HandsRig` owns the tracker thread, the smoother and the pinch knobs, and it
is everything `dtouch/shell.py` knows about hands:

    self.hand_rig = HandsRig(self)                 # __init__; sets self.hands
    rows = self.hand_rig.panel_rows(rows)          # compose_spec
    self.hand_rig.register(self.reg)               # the named commands
    self.hand_rig.tick(frame)                      # once a frame, before step()
    self.hand_rig.draw_hud(bgr, self.overlay)      # on the window image only
    self.hand_rig.stop()                           # teardown

Two panel switches, both off at boot and never saved in a look:

- **Hands** starts the tracker. While it is on, `host.hands` (and
  `hands.latest()`) is the smoothed pair of hands for the frame about to be
  drawn; once it is off and they have eased out they are `NO_HANDS`.
- **Pinch knobs** (shown only while Hands is on) lets a held pinch grab the
  mode's hand sliders (dtouch.hands_knobs).

When Hands goes off, by the switch or because the tracker died, the tracker
stops at once and the hands a mode reads ease out over `LOST_S` where they
were (with `enabled` False, so the marks go with the switch), and then they
are `NO_HANDS`. A slider a pinch was holding is let go at once.

While Hands is off, no matte cycle on the panel may sit on `hands`: the
matte would be empty. The rig steps such a cycle back to the option it was
on before, with the amber toast a refused matte gets. That covers a mode
left on the hands matte when Hands goes off (after the fade, so the matte
fades with the hands) and a look that names the hands matte in a session
where Hands is off.

DESIGN.md §6.4 applies throughout. A missing extra or model is one amber
toast naming the fix, and the Hands switch flips itself back off, so the
panel never says hands are on when they are not; the `hands.toggle`
command checks before it flashes ON. A tracker that dies mid-show does the
same. Nothing here may raise into the frame loop: `tick` and `draw_hud`
contain their own failures, switch Hands off and say so, because hands are
an input and the picture is the show.

`tick` never waits for the detector (dtouch.hands_track). The marks
`draw_hud` paints go on the window image, after the recorder has taken the
frame, and not at all in the HIDDEN overlay state: they are chrome, and the
output is sacred (DESIGN.md principle 2).
"""
from __future__ import annotations

import time

import cv2

from . import hands as _hands
from . import hands_track
from .commands import Command
from .hands import LOST_S, NO_HANDS, SIDES, Smoother
from .hands_knobs import GRAB_HOLD_S, PINCH_ON, PinchKnobs
from .hud import AMBER, INK, OverlayState, put_outlined, u as _u
from .matte import HANDS_OFF_HINT
from .panelspec import Cycle, Toggle, display_fmt, walk_spec

HANDS_ATTR = "hands"            # UI attr: the Hands switch
KNOBS_ATTR = "hand_knobs"       # UI attr: the Pinch knobs switch
HANDS_MATTE = "hands"           # the matte kind that needs Hands on
TOGGLE = "hands.toggle"         # named commands (unbound: no free key)
KNOBS_TOGGLE = "hands.knobs"
TOAST_S = 4.0
# Tracker results further apart than this leave fewer than two inside a
# pinch's hold: the knobs still work, on old news.
SLOW_RESULT_S = GRAB_HOLD_S / 2.0
SLOW_FOR_S = 2.0                # ...for this long before saying so
SLOW_HINT = "hand tracking is slow here - pinch knobs will lag"
STOP_WAIT_S = 1.0               # teardown gives a detection in flight this long


def _hands_on(state):
    return bool(getattr(state, HANDS_ATTR, False))


def build_rows():
    """The two global rows. Neither is saved in a look (they are rig
    switches, like Mirror), and Pinch knobs draws only while Hands is on:
    with no hands tracked it could do nothing."""
    return [
        Toggle("Hands", HANDS_ATTR, save=False,
               tip="Track your hands with the camera. Modes and the hands "
                   "matte can follow them."),
        Toggle("Pinch knobs", KNOBS_ATTR, save=False, gap=4,
               show_when=_hands_on,
               tip="Show an open hand to the camera, then pinch and hold "
                   "to grab a slider in the air, one per hand. Raise or "
                   "lower the hand to move it; open to let go."),
    ]


class HandsRig:
    """See the module docstring. `available`, `make_tracker` and `clock`
    are plain attributes so a test (or another host) can swap them."""

    def __init__(self, host, clock=time.monotonic):
        self.host = host
        self.clock = clock
        self.available = hands_track.availability     # () -> None | sentence
        self.make_tracker = hands_track.Tracker       # () -> a tracker
        self.tracker = None
        self.smoother = Smoother()
        self.knobs = PinchKnobs()
        self._bound = None                  # the panel spec the knobs hold
        self._shown = {}                    # side -> last value put on the OSD
        self._slow_since = None             # when results were first too far apart
        self._slow_said = False             # the slow hint, once per tracker
        self._fade_until = None             # hands ease out until this time
        self._matte_spec = None             # the panel spec _matte_rows is from
        self._matte_rows = []               # its cycles that offer the hands matte
        self._matte_before = {}             # attr -> index it held before hands
        self._publish(NO_HANDS)

    # ----- panel and commands ---------------------------------------------
    def panel_rows(self, rows):
        """The shell's global rows with the two hands rows placed ahead of
        Record. Also where the UI attrs get their defaults: a spec that
        carries the rows is never set on a UI state without them."""
        ui = getattr(self.host, "ui", None)
        if ui is not None:
            self._seed(ui)
        rows = list(rows)
        at = next((i for i, r in enumerate(rows)
                   if getattr(r, "attr", None) == "record"), len(rows))
        return rows[:at] + build_rows() + rows[at:]

    def register(self, reg):
        """`hands.toggle` and `hands.knobs`: the same two switches as named
        commands, so a key map, a controller or an agent can flip them."""
        reg.register(self._toggle_command(TOGGLE, "Hands on/off",
                                          HANDS_ATTR, "Hands"))
        reg.register(self._toggle_command(KNOBS_TOGGLE, "Pinch knobs on/off",
                                          KNOBS_ATTR, "Pinch knobs"))

    def _toggle_command(self, name, label, attr, flash):
        def run():
            ui = self.host.ui
            if ui is None:
                return
            self._seed(ui)
            v = not getattr(ui, attr)
            if v and attr == HANDS_ATTR:
                why = self.available()
                if why is not None:
                    self._refuse(why)       # the fix in amber, and no "ON"
                    return
            setattr(ui, attr, v)
            self.host.hud.toasts.flash(
                "%s ON" % flash if v else "%s off" % flash.lower())
        return Command(name, label, None, run)

    @staticmethod
    def _seed(ui):
        for attr in (HANDS_ATTR, KNOBS_ATTR):
            if not hasattr(ui, attr):
                setattr(ui, attr, False)

    # ----- one frame ----------------------------------------------------------
    def tick(self, frame_bgr):
        """Once a frame, before the mode steps: follow the Hands switch,
        hand the tracker a frame if it wants one, publish the hands for this
        frame, run the pinch knobs. Never waits and never raises."""
        try:
            self._tick(frame_bgr)
        except Exception as e:                  # noqa: BLE001 - DESIGN.md §6.4
            self._fail("hands stopped: %s" % (str(e)[:60] or type(e).__name__))

    def _tick(self, frame_bgr):
        ui = getattr(self.host, "ui", None)
        if ui is None:
            return
        self._seed(ui)
        want = bool(getattr(ui, HANDS_ATTR))
        if want and self.tracker is None:
            why = self.available()
            if why is not None:
                self._refuse(why)
            else:
                if self._fade_until is None:
                    self.smoother.reset()
                # else: hands still easing out stay, for the tracker to
                # pick up where they are
                self._fade_until = None
                self._slow_since, self._slow_said = None, False
                self.tracker = self.make_tracker()
                self.tracker.start()
        elif not want and self.tracker is not None:
            self._drop_tracker()
            self._begin_fade()
        tr = self.tracker
        if tr is not None and tr.error is not None:
            self._drop_tracker()
            self._begin_fade()
            self._refuse(tr.error)
            tr = None
        if tr is None:
            self._let_go(ui)
            self._publish(self._fading())
            if self._fade_until is None:
                self._keep_mattes_off_hands(ui)
            return
        now = self.clock()
        tr.offer(frame_bgr, now)
        h, w = frame_bgr.shape[:2]
        for t, dets in tr.poll():
            self.smoother.observe(dets, t, aspect=w / float(h))
        hands = self.smoother.sample(now)
        self._publish(hands)
        self._note_mattes(ui)
        if getattr(ui, KNOBS_ATTR):
            self._say_if_slow(now)
            self._run_knobs(ui, hands)
        else:
            self._let_go(ui)

    # ----- going off -----------------------------------------------------------
    def _begin_fade(self):
        """The tracker has just gone. Its hands are lost as of now and ease
        out over LOST_S."""
        now = self.clock()
        self.smoother.release(now)
        self._fade_until = now + LOST_S

    def _fading(self):
        """The hands to publish with no tracker: the last ones easing out
        (not `enabled`: the switch is off), then NO_HANDS."""
        if self._fade_until is None:
            return NO_HANDS
        now = self.clock()
        if now < self._fade_until:
            hands = self.smoother.sample(now)
            if hands.count:
                hands.enabled = False
                return hands
        self._fade_until = None
        return NO_HANDS

    # ----- the hands matte needs Hands -----------------------------------------
    def _matte_cycles(self, ui):
        spec = getattr(ui, "spec", None)
        if spec is not self._matte_spec:
            self._matte_spec = spec
            self._matte_rows = [w for _s, w in walk_spec(spec or [])
                                if isinstance(w, Cycle)
                                and HANDS_MATTE in w.options]
        return self._matte_rows

    def _note_mattes(self, ui):
        """Remember what each matte cycle holds while it is not on hands:
        where to step back to."""
        for w in self._matte_cycles(ui):
            i = int(getattr(ui, w.attr, 0)) % len(w.options)
            if w.options[i] != HANDS_MATTE:
                self._matte_before[w.attr] = i

    def _keep_mattes_off_hands(self, ui):
        """Hands is off and nothing is easing out: a matte cycle sitting on
        `hands` steps back to what it held before, with the toast."""
        stepped = False
        for w in self._matte_cycles(ui):
            i = int(getattr(ui, w.attr, 0)) % len(w.options)
            if w.options[i] != HANDS_MATTE:
                self._matte_before[w.attr] = i
                continue
            back = self._matte_before.get(w.attr)
            if back is None or back >= len(w.options) \
                    or w.options[back] == HANDS_MATTE:
                back = next(k for k, o in enumerate(w.options)
                            if o != HANDS_MATTE)
            setattr(ui, w.attr, back)
            stepped = True
        if stepped:
            self.host.hud.toasts.flash(HANDS_OFF_HINT, AMBER)
            print("matte unavailable:", HANDS_OFF_HINT)

    def _say_if_slow(self, now):
        """One amber hint per tracker when its results stay too far apart
        for the pinch knobs to feel direct."""
        every = self.smoother.result_interval
        if every is None or every <= SLOW_RESULT_S:
            self._slow_since = None
        elif self._slow_since is None:
            self._slow_since = now
        elif not self._slow_said and now - self._slow_since >= SLOW_FOR_S:
            self._slow_said = True
            self.host.hud.toasts.hint(SLOW_HINT, AMBER, ttl=TOAST_S)

    def _publish(self, hands):
        self.host.hands = hands
        _hands.publish(hands)

    def _refuse(self, why):
        """Hands cannot run: say why once, in amber, and flip the switch
        back so the panel tells the truth."""
        ui = getattr(self.host, "ui", None)
        if ui is not None:
            setattr(ui, HANDS_ATTR, False)
        self.host.hud.toasts.hint(why, AMBER, ttl=TOAST_S)
        print("hands unavailable:", why)

    def _fail(self, why):
        """The rig itself broke. No easing out here: what broke may be the
        smoother. The next tick steps any matte cycle off `hands`."""
        try:
            self._drop_tracker()
            self._fade_until = None
            self._publish(NO_HANDS)
            self._refuse(why)
        except Exception:                       # noqa: BLE001 - last resort
            pass

    def _drop_tracker(self, wait=0.0):
        tr, self.tracker = self.tracker, None
        if tr is not None:
            tr.stop(wait)

    def stop(self):
        """Teardown: end the tracker thread and publish no hands. Unlike a
        switch-off mid-show, this waits (up to STOP_WAIT_S) for a detection
        in flight, so the worker is not left running into interpreter
        exit."""
        self._drop_tracker(wait=STOP_WAIT_S)
        self._fade_until = None
        self._publish(NO_HANDS)

    # ----- pinch knobs ----------------------------------------------------------
    def _run_knobs(self, ui, hands):
        host = self.host
        spec = getattr(ui, "spec", None)
        if spec is not self._bound:
            self.knobs.bind(spec or [])
            self._bound = spec
        for kind, side, _w, _value in self.knobs.update(hands, ui):
            self._shown.pop(side, None)
            if kind == "grab":
                # a person took a control: the autopilot stands down, as it
                # does for a scene key or a click on the panel
                auto = getattr(host, "auto", None)
                if auto is not None and auto.interrupt():
                    host.hud.toasts.hint("auto off - you took over")
        if getattr(host, "overlay", None) is OverlayState.HIDDEN:
            return                              # HIDDEN stays clean
        for side in SIDES:
            w = self.knobs.held(side)
            if w is None:
                continue
            value = float(getattr(ui, w.attr))
            if self._shown.get(side) != value:
                self._shown[side] = value
                host.hud.osd.show(w.label, value, w.lo, w.hi,
                                  fmt="{:%s}" % display_fmt(w, value))

    def _let_go(self, ui):
        if any(self.knobs.held(s) is not None for s in SIDES):
            self.knobs.release_all(ui)
        self._shown.clear()

    # ----- HUD marks (the window image only) ---------------------------------------
    def draw_hud(self, bgr, state):
        """A ring on each tracked palm, its hand letter and knob name, a dot
        where the pinch closes, an arc while a pinch is arming. Drawn on the
        window image in the HUD and PANEL states; never in HIDDEN."""
        if state is OverlayState.HIDDEN:
            return
        hands = getattr(self.host, "hands", NO_HANDS)
        if not hands.enabled:
            return
        try:
            self._draw(bgr, hands)
        except Exception as e:                  # noqa: BLE001 - chrome only
            self._fail("hands stopped: %s" % (str(e)[:60] or type(e).__name__))

    def _draw(self, bgr, hands):
        h, w = bgr.shape[:2]
        uu = _u(h)
        ui = getattr(self.host, "ui", None)
        knobs_on = bool(ui is not None and getattr(ui, KNOBS_ATTR, False))
        accent = tuple(int(c) for c in getattr(ui, "accent", INK))
        thin = max(1, int(round(0.08 * uu)))
        for hand in hands:
            if not hand.on:
                continue
            c = (int(round(hand.x * w)), int(round(hand.y * h)))
            r = max(int(round(0.5 * hand.span * h)), int(0.6 * uu))
            held = knobs_on and self.knobs.held(hand.side) is not None
            color = accent if held else INK
            cv2.circle(bgr, c, r, (0, 0, 0), thin + 2, cv2.LINE_AA)
            cv2.circle(bgr, c, r, color, thin * (3 if held else 1), cv2.LINE_AA)
            if knobs_on and not held:
                k = self.knobs.arming(hand.side)
                if k > 0.0:
                    cv2.ellipse(bgr, c, (r, r), -90.0, 0.0, 360.0 * k, AMBER,
                                thin * 3, cv2.LINE_AA)
            if hand.pinch >= PINCH_ON:
                tip = 0.5 * (hand.tips[0] + hand.tips[1])
                cv2.circle(bgr, (int(round(float(tip[0]) * w)),
                                 int(round(float(tip[1]) * h))),
                           max(2, int(0.25 * uu)), color, -1, cv2.LINE_AA)
            label = hand.side
            knob = self.knobs.knob(hand.side) if knobs_on else None
            if knob is not None:
                label = "%s %s" % (hand.side, knob.label)
            put_outlined(bgr, label, (c[0] + r + int(0.3 * uu), c[1]),
                         max(6, int(0.75 * uu)), color)
