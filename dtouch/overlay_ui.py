"""In-frame control panel — a generic walker over a panel spec, one window.

The widget primitives (rows, sliders, section headers, cycles, rename box,
manage buttons, tooltip, scrollbar) live in dtouch.imgui; the controls
themselves are declared as data in a panel spec (dtouch.panelspec, DESIGN.md
§2.3). OverlayUI walks the spec and draws it with the toolkit — today's spec
is `build_particles_spec`, reproducing the shipped Particles panel exactly
(pinned by tests/test_goldens.py); a future `Mode.panel_spec()` returns pieces
of the same thing.

Immediate-mode GUI drawn with cv2 primitives (Tk won't paint when launched
headless on macOS; cv2 windows do). Everything is a drawn, boxed,
hover-highlighting control with click feedback, and aligned hit-testing via
setMouseCallback. Because it's just pixels, it can be rendered headless and
inspected.

Every pixel dimension is authored at a 1080p baseline and multiplied by a scale
factor derived from the output resolution (self._s, set each draw from the
frame height). The factor floors at 1.0 — so 720p/1080p render exactly as
authored — and grows to 2x at 4K, keeping the panel the same fraction of the
frame instead of shrinking to a tiny fixed pixel box (issue #3).
"""
from __future__ import annotations

import cv2
import numpy as np

from . import imgui
from .imgui import (PANEL, BTN, HOVER, INK, DIM, ACC, TRACK, HANDLE, RED, DARK,
                    in_rect as _in)
from .panelspec import (Slider, Toggle, Cycle, Action, Param, Readout,
                        PresetList, Section, display_fmt, nudge_to, quantise,
                        visible)
# The parameter state, the panel specs and the SIGNAL sync live in
# dtouch.uistate (no toolkit import); every name is re-exported here.
from .uistate import (DITHERS, SIGNAL_BIASES, SIGNAL_BIAS_INVERT,  # noqa: F401
                      RES_OPTIONS, UIState, _QUANTISED, _RANGES, _SAVE_KEYS,
                      _SLIDERS, _sig_dither_name, _sig_dither_on, _sig_on,
                      _sig_ordered_on, _slider_spec, build_global_rows,
                      build_particles_sections, build_particles_spec,
                      build_signal_section, sync_signal)

BASE_H = 1080   # resolution the layout literals are authored against


class OverlayUI(UIState):
    """The cv2 sidebar: `UIState` plus drawing, hit-testing and the rename
    box. The state half is inherited untouched, so a value written here and
    a value written through the control core are the same attribute."""

    def __init__(self, w, h, presets, palettes, mattes,
                 preset="abstract", matte="auto", palette="ice"):
        super().__init__(w, h, presets, palettes, mattes,
                         preset=preset, matte=matte, palette=palette)
        self.scroll = 0          # panel scroll offset (px) — content taller than the window
        self._content_h = 0      # measured column height from the last draw
        self._scroll_drag = None
        self._thumb_drag = None  # grabbed the scrollbar thumb (not the content)
        self._tooltip = None
        self._rename_drawn = False   # the box reached the screen on the last draw
        self._rename_reveal = False  # box just opened: scroll it into view if hidden
        self._reveal_scroll = None   # queued scroll correction (applied next draw)
        self._rename_grace = False   # one-frame token: a reveal was queued THIS draw
        self._del_armed = None       # first x-click arms; second confirms
        self._blink = 0
        self.panel_w = 290           # base (1080p) panel width; scaled by self._s when drawn
        self._s = 1.0                # current UI scale (set each draw from the frame height)
        self._panel_px = 290         # actual drawn panel width in frame px (panel_w * self._s)
        self.mouse = (-1, -1)
        self._hot = []
        self._drag = None
        self._flash = 0          # frames of click feedback left
        self._flash_key = None   # (kind, payload-identity) — re-located each draw
        self._scrim = None       # cached PANEL-colored blend buffer (perf)
        self._gui = imgui.Gui()

    # ----- scaling -----
    def _S(self, n):
        """Scale a baseline pixel value by the current resolution factor (int for cv2)."""
        return self._gui.S(n)

    # ----- keyboard (rename typing) -----
    def begin_rename(self, name, buf=None):
        """Open the rename box on `name` (the pencil click, and the shell's
        save flow). The reveal flag covers the box that opens BELOW the fold:
        save appends the new look's row, and with enough saved looks that row
        is off-screen — the next draw scrolls it into view instead of letting
        `expire_offscreen_rename` silently cancel a rename the operator just
        asked for."""
        self.renaming = name
        self.rename_buf = name if buf is None else buf
        self._rename_reveal = True

    def cancel_rename(self):
        """Drop the rename without committing it — what Esc does."""
        self.renaming = None
        self.rename_buf = ""
        self._rename_reveal = False
        self._reveal_scroll = None

    def expire_offscreen_rename(self):
        """A rename box that did not reach the screen loses the keyboard.

        `on_key` below gives the box EVERY key by design — `q` must not quit
        mid-typing (DESIGN.md §6.2) — and that contract is only safe while the
        box is visible. It was not. Four routes left `renaming` set with
        nothing drawn: collapse the sidebar with the chevron, open the menu
        from the panel's own `Menu (M)` row, hide the overlay, or scroll the
        box off the top of the column. The screen then looked like a
        completely normal instrument, bottom hint and all (`m menu - TAB
        panel - ? keys` — three dead keys), while TAB, `m`, `?`, space, `0`
        and both presses of `q` were typed into a field nobody could see.
        Measured buffer for exactly that sequence: `"classicm? 0qq"`, with
        quit still False. Only Esc got out, and nothing on screen said so.

        The rule is visibility, not a list of routes: **the box may hold the
        keyboard only for as long as it is being painted.** Painted means
        PIXELS: cv2 clips an off-frame draw silently, so `_rename_drawn` is
        earned only when the box's rect actually intersects the frame (see
        `_draw_preset_list`), never merely because the draw walk reached the
        row. The shell calls this once per composed frame, right after the
        draw, so the flag is the just-rendered truth — a collapsed sidebar, an
        open menu, a hidden overlay, a mode switch that retired the name, or a
        wheel that scrolled the row away all cancel it for the same reason and
        without being enumerated here. Any future way to take the panel off
        screen is covered the day it is written.

        One deliberate grace: a box that just OPENED off-screen (save appends
        the new look's row, which can sit below the fold) has a scroll
        correction queued (`_reveal_scroll`) — the next draw paints it, so it
        is not cancelled in the gap. The grace is a one-frame token granted
        only by the draw walk that queued the reveal: a frame that never runs
        the walk grants nothing, so a menu or a hidden overlay still expires
        the box even mid-reveal.

        Cancelling is silent on purpose: the click that hid the box is its own
        feedback (the panel visibly collapsed / the menu opened), so a toast
        would be noise, and the rename was never committed — the look keeps
        the name it already had.
        """
        if self.renaming is not None and not self._rename_drawn \
                and not self._rename_grace:
            self.cancel_rename()
        # consumed, not merely read: on the frames where the panel is not drawn
        # at all — menu open, overlay HIDDEN or HUD — `draw()` never runs, so
        # this is the only place the flags can go stale, and a stale True is
        # exactly the deaf keyboard this exists to prevent.
        self._rename_drawn = False
        self._rename_grace = False

    def on_key(self, key):
        """Feed a cv2.waitKey code. Returns True if consumed (a rename box is open),
        so the caller knows not to treat 'q' as quit while the user is typing.

        Contract (DESIGN.md §6.2): rename-typing consumes EVERY key — while
        renaming, no global keys fire. Esc is consumed too, and cancels the
        rename only (it must not also step the overlay state or anything else);
        `Esc` then `0` is the two-press panic escape hatch."""
        if self.renaming is None:
            return False
        if key in (13, 10):              # enter — commit
            new = self.rename_buf.strip()
            if new and new != self.renaming:
                self.pending_rename = (self.renaming, new)
            self.renaming = None
            self._rename_reveal, self._reveal_scroll = False, None
        elif key == 27:                  # esc — cancel
            self.cancel_rename()
        elif key in (8, 127):            # backspace / delete
            self.rename_buf = self.rename_buf[:-1]
        elif 32 <= key <= 126 and len(self.rename_buf) < 22:
            self.rename_buf += chr(key)
        return True

    # ----- layout -----
    def draw(self, frame, info):
        g = self._gui
        self._tooltip = None
        h, w = frame.shape[:2]
        # scale the whole panel by the output resolution, floored at the 1080p baseline so
        # 720p/1080p are unchanged and 4K renders at 2x (same fraction of the frame).
        self._s = max(1.0, h / BASE_H)
        # cleared here and set again only if the rename box actually gets
        # painted below — see expire_offscreen_rename()
        self._rename_drawn = False
        self._hot = g.begin(self._s, self.mouse, self.accent)
        pw = g.S(self.panel_w)
        self._panel_px = pw
        if not self.open:
            # the same handle the HUD draws (imgui.panel_handle): one
            # affordance for "open the panel", wherever you meet it
            r = imgui.panel_handle(
                frame, hover=_in(imgui.panel_handle_rect(w, h), self.mouse))
            self._hot.append((r, "collapse", None))
            self._draw_status(frame, info)
            return frame

        px = w - pw
        # panel scrim restricted to the panel ROI (perf: the full-frame
        # copy+addWeighted was an identity op outside the panel — pixels
        # elsewhere are untouched, so the result is unchanged). The blend
        # runs on a contiguous copy of the ROI (cv2 on a column-sliced view
        # is slower than copying), against a cached PANEL-colored buffer.
        sx = max(px, 0)                # a frame narrower than the panel clamps
        roi = np.ascontiguousarray(frame[:, sx:])
        if self._scrim is None or self._scrim.shape != roi.shape:
            self._scrim = np.empty_like(roi)
            self._scrim[:] = PANEL
        cv2.addWeighted(self._scrim, 0.86, roi, 0.14, 0, dst=roi)
        frame[:, sx:] = roi
        # the column can be taller than the window (e.g. 720p) — scroll, clamped so it's
        # a no-op when everything fits. content height comes from the previous draw.
        if self._reveal_scroll is not None:
            # a rename box opened off-screen last draw: bring its row into
            # view (queued there, applied here, so the walk below paints it)
            self.scroll = self._reveal_scroll
            self._reveal_scroll = None
        self.scroll = imgui.clamp_scroll(self.scroll, self._content_h, h)
        x, cw, y = px + g.S(16), pw - g.S(32), g.S(30) - self.scroll
        # the title keeps clear of the close handle (drawn last, on top):
        # where its glyphs would reach into the handle's rows (at 720p the
        # 'LES' of 'PARTICLES' sat under the '>'; 1080p and up clear it
        # vertically), it shrinks to end S(8) left of the handle. Shrunk,
        # not ellipsized, so the mode's name still reads in full (the same
        # choice hud.fit_px makes for the containment flash).
        hx0, hy0, _, hy1 = imgui.panel_handle_rect(w, h)
        t_scale, t_thick = 0.62, 2
        (tw, th), tb = cv2.getTextSize(
            self.panel_title, cv2.FONT_HERSHEY_SIMPLEX, t_scale * g.s,
            max(1, int(round(t_thick * g.s))))
        max_w = hx0 - g.S(8) - x
        # the title's ink spans rows y-th-1 .. y+tb-1 (measured on
        # 'lighteater - PARTICLES' at 720p, 1080p and 4K: getTextSize's
        # baseline is one row past the lowest ink, its height one row short
        # of the highest)
        if y - th - 1 <= hy1 and y + tb - 1 >= hy0 and tw > max_w > 0:
            t_scale *= max_w / tw
            # Hershey advance is not linear in the scale: step down until
            # the rendered width really fits
            while t_scale > 0.2 and cv2.getTextSize(
                    self.panel_title, cv2.FONT_HERSHEY_SIMPLEX, t_scale * g.s,
                    max(1, int(round(t_thick * g.s))))[0][0] > max_w:
                t_scale -= 0.01
        g.text(frame, self.panel_title, x, y, self.accent, t_scale, t_thick)
        y += g.S(16)
        # the column starts below the close button (the 2.75u panel handle,
        # drawn last at a fixed spot), so at scroll 0 no row, section header
        # or slot badge sits under it: collapse wins every click on its rect,
        # which would leave whatever lay beneath unreachable. Scrolled rows
        # still pass under it, as they always did under the old close box.
        y = max(y + self.scroll,
                imgui.panel_handle_rect(w, h)[3] + g.S(6)) - self.scroll
        self._blink += 1

        # ----- the generic walk: sections, then the shell's global rows -----
        for item in self.spec:
            if isinstance(item, Section):
                y, sec_open = g.section(frame, item.title,
                                        self.sections.get(item.title, True), x, y, cw,
                                        key_hint=item.key_hint)
                if sec_open:
                    for wdg in item.widgets:
                        y = self._draw_widget(frame, wdg, x, y, cw, px)
                y += g.S(item.gap)
            else:
                y = self._draw_widget(frame, item, x, y, cw, px)
        self._content_h = y + self.scroll + g.S(8)   # column bottom incl. margin, unscrolled

        # collapse button drawn last so it stays fixed and clickable above
        # scrolled content. It is the panel handle itself, on the handle's
        # rect (imgui.panel_handle): a second click where the handle was
        # closes the panel instead of landing on the row under it.
        cr = imgui.panel_handle(
            frame, hover=_in(imgui.panel_handle_rect(w, h), self.mouse),
            glyph=">")
        self._hot.append((cr, "collapse", None))
        g.scrollbar(frame, px, h, self._content_h, self.scroll,
                    step=g.S(imgui.SCROLL_STEP))

        # click feedback: flash the last-clicked control — border-only (a fill
        # would hide the row's own content, e.g. the armed delete's 'sure?'),
        # re-located against THIS draw's hit rects so a res change, section
        # reflow, or scroll never leaves the flash on a stale rectangle. A
        # control that left the screen simply loses its flash.
        if self._flash > 0:
            rect = next((r for r, k, p in self._hot
                         if self._flash_id(k, p) == self._flash_key), None)
            if rect is not None:
                x0, y0, x1, y1 = rect
                cv2.rectangle(frame, (x0, y0), (x1, y1), (255, 255, 255),
                              max(1, g.S(1)))   # crisp non-AA flash border
            self._flash -= 1
        self._tooltip = g.tooltip
        g.draw_tooltip(frame, self.h)
        self._draw_status(frame, info)
        return frame

    def _draw_widget(self, frame, wdg, x, y, cw, px):
        """Draw one spec widget at y; return the next y (the shipped rhythm:
        rows advance S(28+gap) in one rounding, sliders/cycles advance their own
        height then add S(gap) — exactly the shipped two-step literals)."""
        g = self._gui
        if not visible(self, wdg):
            # gated off (panelspec.visible): no row, no pixels, no hit rect —
            # the control's value is untouched and still captures into looks
            return y
        if isinstance(wdg, Slider):
            val = getattr(self, wdg.attr)
            # display_fmt, not wdg.fmt: a stored legacy fraction on an
            # engine-continuous slider is really rendering, so ".0f" would
            # print "46" over a 45.55-row grid (panelspec.display_fmt)
            y = g.slider(frame, wdg.label, wdg.attr, val, wdg.lo, wdg.hi, x, y, cw,
                         info=wdg.tip or None, fmt=display_fmt(wdg, val))
            return y + g.S(wdg.gap) if wdg.gap else y
        if isinstance(wdg, Toggle):
            val = bool(getattr(self, wdg.attr))
            label = (wdg.label_fn(val) if wdg.label_fn else
                     f"{wdg.label}: {wdg.on_text if val else wdg.off_text}")
            g.row(frame, label, wdg.attr, x, y, cw, active=val)
            return y + g.S(28 + wdg.gap)
        if isinstance(wdg, Cycle):
            idx = getattr(self, wdg.attr) % len(wdg.options)
            y = g.cycle(frame, wdg.label, wdg.options[idx], wdg.hit_key, x, y, cw,
                        info=wdg.tip or None)
            return y + g.S(wdg.gap) if wdg.gap else y
        if isinstance(wdg, Action):
            g.row(frame, wdg.label, wdg.command, x, y, cw)
            return y + g.S(28 + wdg.gap)
        if isinstance(wdg, PresetList):
            return self._draw_preset_list(frame, x, y, cw, px)
        if isinstance(wdg, Readout):
            return wdg.render(frame, g, x, y, cw)
        if isinstance(wdg, Param):
            return y                # captured, never drawn (no row, no pixels)
        raise TypeError(f"unknown panel-spec widget {wdg!r}")

    def _draw_preset_list(self, frame, x, y, cw, px):
        """TEMPLATES rows (slot badges, rename box, hover manage buttons) +
        Save current look. Badge hits go to the FRONT of `hot` (like the manage
        buttons) so they win over the full-row rect they sit on."""
        g = self._gui
        slots = {n: s for s, n in (self.bank or {}).items()}
        for i, name in enumerate(self.presets):
            if name == self.renaming:
                g.rename_box(frame, self.rename_buf, self._blink, x, y, cw, px)
                # "painted" means PIXELS, not "the walk got here": cv2 clips an
                # off-frame draw silently, so a box scrolled past the top was
                # "drawn" every frame while an invisible field kept the whole
                # keyboard (TAB - s - a few wheel notches was enough). The
                # flag — and with it the keyboard (expire_offscreen_rename) —
                # is earned only when the box's rect intersects the frame.
                if 0 < y + g.S(24) and y < frame.shape[0]:
                    self._rename_drawn = True
                    self._rename_reveal = False
                elif self._rename_reveal:
                    # just opened, below the fold (save appends the row):
                    # queue a scroll that shows it rather than letting the
                    # rename the operator just asked for silently expire.
                    # `ty` is the row's unscrolled column offset; the grace
                    # token buys exactly the one frame the queue needs.
                    ty = y + self.scroll
                    self._reveal_scroll = max(
                        ty - g.S(4) if y < 0
                        else ty + g.S(28) - frame.shape[0], 0)
                    self._rename_grace = True
                y += g.S(28)
                continue
            r = g.row(frame, name, "preset", x, y, cw,
                      active=(i == self.preset_idx), payload=i)
            br = g.slot_badge(frame, slots.get(name), x, y, cw)
            self._hot.insert(0, (br, "slot", name))
            if name in self.user_presets and (_in(r, self.mouse) or name == self._del_armed):
                g.manage_buttons(frame, name, x, y, cw, self._del_armed == name)
            y += g.S(28)
        g.row(frame, "+ Save current look", "save", x, y, cw)
        return y + g.S(30)

    def _draw_status(self, frame, info):
        g = self._gui
        g.text(frame, info.get("status", ""), g.S(12), g.S(24), self.accent, 0.5)
        if info.get("black"):
            h, w = frame.shape[:2]
            g.text(frame, "CAMERA IS BLACK - disable iPhone Continuity Camera",
                   g.S(12), h // 2, RED, 0.8, 2)
            g.text(frame, "iPhone: Settings > General > AirPlay & Handoff > Continuity Camera > Off",
                   g.S(12), h // 2 + g.S(28), (140, 140, 240), 0.5)
        if self.record:
            h, w = frame.shape[:2]
            if self.open:
                cv2.circle(frame, (w - self._panel_px - g.S(22), g.S(24)),
                           g.S(7), RED, -1)
            else:
                # beside the handle, not on it: the handle is title-safe inset
                # and 2.75u tall, and at 720p the old (w-70, 24) dot landed
                # inside it
                hx0, hy0, _, hy1 = imgui.panel_handle_rect(w, h)
                cv2.circle(frame, (hx0 - g.S(16), (hy0 + hy1) // 2),
                           g.S(7), RED, -1)

    # ----- mouse -----
    @staticmethod
    def _flash_id(kind, payload):
        """Stable identity for the click-flash relocation: a slider's payload
        carries track geometry that changes with res/reflow, so key on its
        attr; everything else's payload is already stable."""
        if kind == "slider":
            return (kind, payload[0])
        return (kind, payload)

    def on_mouse(self, event, x, y, flags, param=None):
        if event in (cv2.EVENT_MOUSEWHEEL, cv2.EVENT_MOUSEHWHEEL):
            # NOT a cursor position: on the Cocoa backend (x, y) IS the wheel
            # delta, so assigning it to self.mouse teleports every hover
            # highlight to the top-left corner mid-scroll. Decode and return.
            if event == cv2.EVENT_MOUSEWHEEL and self.open:
                self.scroll = imgui.wheel_scroll(
                    self.scroll, self._S(imgui.SCROLL_STEP),
                    imgui.wheel_delta(x, y, flags))
            return
        self.mouse = (x, y)
        if event == cv2.EVENT_LBUTTONDOWN:
            # Fixed chrome first: the collapse button floats ABOVE scrolled
            # content, so a row that scrolled underneath it (including a
            # hovered preset's delete button, which front-inserts its hit)
            # must never steal its click — that click-theft could arm and
            # confirm a preset delete in two presses (data loss).
            for rect, kind, payload in self._hot:
                if kind == "collapse" and _in(rect, (x, y)):
                    self._flash_key, self._flash = self._flash_id(kind, payload), 4
                    self._activate(kind, payload, x, y)
                    return
            for rect, kind, payload in self._hot:
                if kind == "collapse":
                    continue
                if _in(rect, (x, y)):
                    self._flash_key, self._flash = self._flash_id(kind, payload), 4
                    self._activate(kind, payload, x, y)
                    return
            if self.open and x >= self.w - self._panel_px:
                self._scroll_drag = (y, self.scroll)   # empty panel area: drag to scroll
        elif event == cv2.EVENT_MOUSEMOVE and (flags & cv2.EVENT_FLAG_LBUTTON):
            if self._drag:
                self._set_from_track(self._drag, x)
            elif self._thumb_drag:
                # the THUMB follows the finger (imgui's convention block)
                y0, s0, travel, span = self._thumb_drag
                self.scroll = imgui.thumb_scroll(s0, y0, y, travel, span)
            elif self._scroll_drag:
                # the CONTENT follows the finger (imgui's convention block)
                y0, s0 = self._scroll_drag
                self.scroll = imgui.drag_scroll(s0, y0, y)
        elif event == cv2.EVENT_LBUTTONUP:
            self._drag = None
            self._scroll_drag = None
            self._thumb_drag = None

    def _set_from_track(self, payload, x):
        """Turn a mouse x on a slider's track into that slider's value.

        Quantised the EXACT way (`quantise`, not `nudge_to`): a drag is a
        request for the value under the finger, so it must land on the nearest
        step and stay there while the finger wanders inside it — a drag that
        ratcheted a step per mouse-move event would be unusable. It is also
        what keeps the nudge rule honest: this write arrives already on the
        grid, so "the write did not move it" can only mean the finger is still
        inside the same step.
        """
        attr, x0, x1, lo, hi = payload
        t = min(max((x - x0) / max(x1 - x0, 1), 0.0), 1.0)
        val = lo + t * (hi - lo)
        wdg = self._quant.get(attr)
        setattr(self, attr, quantise(wdg, val) if wdg is not None else val)

    def _activate(self, kind, payload, x, y=0):
        """Generic activation: toggles flip their attr, cycles rotate through
        their options, sliders set their attr from the track position, actions
        post to their mailbox. Routing comes from the spec (set_spec's maps)."""
        if kind != "del" and self._del_armed:
            self._del_armed = None       # any other click disarms a pending delete
        if kind == "scroll":
            # a scrollbar arrow: payload is the signed step (down = positive =
            # show me what is below — imgui's convention block). draw() clamps.
            self.scroll += payload
            return
        if kind == "scrolltrack":
            ty0, track_h, thumb_h, span, page = payload
            travel = track_h - thumb_h
            top = ty0 + int(travel * (min(max(self.scroll, 0), span) / span))
            if top <= y <= top + thumb_h:
                self._thumb_drag = (y, self.scroll, travel, span)
            else:
                self.scroll += page if y > top else -page
            return
        if kind == "del":
            self._del_armed, confirmed = imgui.arm_delete(self._del_armed, payload)
            if confirmed:
                self.pending_delete = confirmed
            return
        if kind == "ren":
            self.begin_rename(payload)   # prefill with the current name
            return
        if kind == "slot":
            self.pending_slot = payload  # the shell assigns/clears + persists
            return
        if kind in ("preset", "cycle") or kind in self._toggles:
            # a look, a cycle row or a toggle switches the whole picture: the
            # shell's shared flash budget (refused clicks land when it frees)
            budget = getattr(self, "scene_budget", None)
            if budget is not None and not budget(
                    defer=lambda: self._activate(kind, payload, x, y)):
                return
        if kind == "collapse":
            self.open = not self.open
        elif kind == "preset":
            self.preset_idx = payload
            self.pending_preset = self.presets[payload]
        elif kind == "cycle":
            key, d = payload
            wdg = self._cycles[key]
            setattr(self, wdg.attr, (getattr(self, wdg.attr) + d) % len(wdg.options))
        elif kind == "slider":
            self._drag = payload
            self._set_from_track(payload, x)
        elif kind == "section":
            self.sections[payload] = not self.sections.get(payload, True)
        elif kind in self._toggles:
            attr = self._toggles[kind].attr
            setattr(self, attr, not getattr(self, attr))
        elif kind == "save":
            self.pending_save = True
        elif kind == "quit":
            self.quit = True
        else:
            self.pending_commands.append(kind)   # Action with no dedicated mailbox
