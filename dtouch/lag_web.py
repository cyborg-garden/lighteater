"""Lag's web layer: thin boxes on the parts that move, joined by fading lines.

The look is TouchDesigner's blob-tracking plexus: small corner brackets
around each moving part, a tiny id beside each, and thin curved lines
between near ones that fade in and out as the parts come and go. It reads
the same fresh motion the delay map reads (dtouch.lag_gl, the flow grid),
weighted by the flow's speed, and again by that speed's share of the
frame's fastest, so a body's fastest parts (its leading hands, feet,
head) stand out over the trail it leaves, and the web sits on whatever
is arriving late.

Calm by design:
  - a part needs `birthFrames` frames of motion in a row before its box
    shows, so a flicker of noise never draws one;
  - every box and line fades in and out over `alphaRise`, `alphaFall`,
    `edgeRise` and `edgeFall` seconds; nothing pops;
  - a box follows its part through two exponential smoothings, so it
    glides instead of jittering, and keeps its id while it is matched;
  - the motion floor (what the whole frame has, as when the camera moves)
    is taken off first, as for the delay map;
  - boxes never stack: a detection inside or over a stronger one is
    dropped, a new part over a box already shown starts no box of its
    own, and of two shown boxes that drift onto each other the younger
    fades out quickly (`alphaMerge`);
  - at most `maxShown` boxes show at once, the oldest first, so a busy
    picture still gets a sparse web.

Python only: the tracker is numpy, the drawing is OpenCV on the read-back
frame. A browser page would port this file, not vendor it.
"""
from __future__ import annotations

import math

import cv2
import numpy as np

WEB = {
    # flow texels a frame that weigh 1 in the motion map
    "speedFull": 1.5,
    # the motion map above the floor that counts as a moving part, after a
    # small blur (flow texels)
    "threshold": 0.025,
    "blurSigma": 2.0,
    # peaks closer than this many flow texels are one part: at least
    # minBox, so two neighbouring parts' boxes cannot overlap from the start
    "peakRadius": 6,
    # a box over a kept one by more than this IoU (or with its centre inside
    # it) is the same part, and dropped
    "overlap": 0.1,
    # a part weaker than this share of the strongest is the trail a faster
    # part leaves (motion_map puts a trail at half speed at a quarter), and
    # gets no box
    "peakShare": 0.35,
    # at most this many parts at once, the strongest first
    "maxParts": 22,
    # a box spans the part's texels above this share of its peak, inside a
    # window this many texels from the peak, and is at least minBox wide
    "boxShare": 0.45,
    "boxWindow": 8,
    "minBox": 6,
    # a detection matches a track within this distance (height units, so
    # x is scaled by the aspect)
    "gate": 0.12,
    # frames of motion in a row before a box shows
    "birthFrames": 4,
    # at most this many boxes show at once
    "maxShown": 7,
    # s: a box fades in over alphaRise, out over alphaFall, and over
    # alphaMerge when it has drifted onto an older box
    "alphaRise": 0.25,
    "alphaFall": 0.5,
    "alphaMerge": 0.12,
    # s: the smoothing of a box's centre and size
    "posTau": 0.09,
    "velTau": 0.15,           # s: the smoothing of a part's speed
    "sizeTau": 0.25,
    # a box joins its `links` nearest boxes within linkDist (height units)
    "links": 3,
    "linkDist": 0.42,
    # s: a line fades in over edgeRise, out over edgeFall
    "edgeRise": 0.6,
    "edgeFall": 0.7,
    # the drawing, at a 720-line output; thinner sizes scale with it
    "bracket": 0.28,          # each corner's arm, as a share of the side
    "bow": 0.14,              # a line's bow, as a share of its length
    "lineInk": 0.8,          # a line's ink at full alpha (0..1)
    "boxInk": 1.0,
    "labelInk": 0.9,
    "labelScale": 0.62,       # Hershey plain, at 720 lines
    # the inks: pale on dark ground, dark on light; the id's own colour
    "paleInk": (236, 228, 212),
    "darkInk": (28, 22, 20),
    "idInk": (226, 92, 64),
    "inkSwitch": 0.62,        # ground luminance where pale gives way to dark
}


class Track:
    """One moving part: its id, its drawn box (x, y, w, h in camera uv,
    smoothed), its alpha, and where its last detection was (rx, ry) and
    how fast those move (vx, vy, uv a second), which the next match is
    looked for from."""
    __slots__ = ("id", "x", "y", "w", "h", "alpha", "hits", "seen", "rx", "ry", "vx", "vy")

    def __init__(self, tid, x, y, w, h):
        self.id = tid
        self.x, self.y, self.w, self.h = x, y, w, h
        self.rx, self.ry, self.vx, self.vy = x, y, 0.0, 0.0
        self.alpha = 0.0
        self.hits = 1
        self.seen = True


class Edge:
    __slots__ = ("a", "b", "alpha")

    def __init__(self, a, b):
        self.a, self.b, self.alpha = a, b, 0.0


def _ease(current, target, dt, tau):
    if tau <= 0:
        return target
    return current + (target - current) * (1.0 - math.exp(-dt / tau))


def _toward(current, target, dt, rise, fall):
    if target > current:
        return min(target, current + dt / rise)
    return max(target, current - dt / fall)


def motion_map(fresh, floor, flow, dt, width):
    """What the web tracks, at the flow grid: fresh motion above the
    motion floor (as the delay map takes it; 0..1, it saturates over a
    moving body and lingers on the trail it leaves) times the flow's speed
    in units of `speedFull` flow texels a frame (held under 2), times that
    speed over the fastest moving texel's. So a body's fastest, leading
    parts stand out as peaks (hands, feet, a head), a trail at half their
    speed weighs a quarter of them, and a slow scene keeps its level."""
    speed = np.hypot(flow[..., 0], flow[..., 1]) * max(float(dt), 1e-6) * width
    above = np.maximum(np.asarray(fresh, np.float32) - float(floor), 0.0)
    r = np.minimum(speed / WEB["speedFull"], 2.0)
    top = float((r * (above > 0.0)).max()) if above.size else 0.0
    return above * r * (r / top) if top > 1e-6 else above * 0.0


def _box_iou(a, b):
    """IoU of two (cx, cy, w, h) boxes."""
    iw = max(0.0, min(a[0] + a[2] / 2, b[0] + b[2] / 2) - max(a[0] - a[2] / 2, b[0] - b[2] / 2))
    ih = max(0.0, min(a[1] + a[3] / 2, b[1] + b[3] / 2) - max(a[1] - a[3] / 2, b[1] - b[3] / 2))
    inter = iw * ih
    union = a[2] * a[3] + b[2] * b[3] - inter
    return inter / union if union > 0 else 0.0


def _inside(a, b):
    """Whether box a's centre lies inside box b, or b's inside a."""
    return ((abs(a[0] - b[0]) <= b[2] / 2 and abs(a[1] - b[1]) <= b[3] / 2)
            or (abs(b[0] - a[0]) <= a[2] / 2 and abs(b[1] - a[1]) <= a[3] / 2))


def overlaps(a, b):
    """Whether two (cx, cy, w, h) boxes are one part: over WEB["overlap"]
    IoU, or either centre inside the other."""
    return _box_iou(a, b) > WEB["overlap"] or _inside(a, b)


def detect(field, floor):
    """The moving parts in one frame of a motion map (rows down, flow grid):
    a list of (x, y, w, h, strength) in camera uv, strongest first. Peaks
    closer than peakRadius are one part; ties go to the first in raster
    order, so a flat patch gives one part, not many. A peak under peakShare
    of the strongest is a trail and is left out, and so is a box over one
    already kept (`overlaps`)."""
    e = np.maximum(np.asarray(field, np.float32) - float(floor), 0.0)
    if not e.any():
        return []
    e = cv2.GaussianBlur(e, (0, 0), WEB["blurSigma"])
    r = WEB["peakRadius"]
    peak = cv2.dilate(e, np.ones((2 * r + 1, 2 * r + 1), np.uint8))
    ys, xs = np.nonzero((e >= peak) & (e > WEB["threshold"]))
    if not len(xs):
        return []
    order = np.lexsort((xs, ys, -e[ys, xs]))
    hgt, wid = e.shape
    out, kept, k = [], [], WEB["boxWindow"]
    top = float(e[ys[order[0]], xs[order[0]]])
    for i in order:
        x, y = int(xs[i]), int(ys[i])
        if e[y, x] < WEB["peakShare"] * top:
            break
        if any((x - a) ** 2 + (y - b) ** 2 <= r * r for a, b in kept):
            continue
        kept.append((x, y))
        x0, x1, y0, y1 = max(0, x - k), min(wid, x + k + 1), max(0, y - k), min(hgt, y + k + 1)
        win = e[y0:y1, x0:x1] >= e[y, x] * WEB["boxShare"]
        cols, rows = np.nonzero(win.any(0))[0], np.nonzero(win.any(1))[0]
        bw = max(WEB["minBox"], cols[-1] - cols[0] + 1)
        bh = max(WEB["minBox"], rows[-1] - rows[0] + 1)
        cx = x0 + (cols[0] + cols[-1] + 1) / 2.0
        cy = y0 + (rows[0] + rows[-1] + 1) / 2.0
        box = (cx / wid, cy / hgt, bw / float(wid), bh / float(hgt))
        if any(overlaps(box, o[:4]) for o in out):
            continue
        out.append(box + (float(e[y, x]),))
        if len(out) >= WEB["maxParts"]:
            break
    return out


class WebTracker:
    """Tracks (stable ids, smoothed boxes, fading alphas) and the lines
    between them, one frame at a time. `aspect` is the camera's width over
    height, so distances are round on the picture."""

    def __init__(self, aspect=16 / 9.0):
        self.aspect = float(aspect)
        self.tracks = []
        self.edges = []
        self._next = 1

    def reset(self):
        self.tracks, self.edges, self._next = [], [], 1

    def _dist(self, ax, ay, bx, by):
        return math.hypot((ax - bx) * self.aspect, ay - by)

    def step(self, energy, floor, dt):
        dt = max(float(dt), 0.0)
        dets = detect(energy, floor)
        # greedy match, closest pairs first, from where each part should be
        # now (its last detection moved on at its own speed)
        pairs = sorted((self._dist(t.rx + t.vx * dt, t.ry + t.vy * dt, d[0], d[1]), ti, di)
                       for ti, t in enumerate(self.tracks) for di, d in enumerate(dets))
        used_t, used_d = set(), set()
        for dist, ti, di in pairs:
            if dist > WEB["gate"] or ti in used_t or di in used_d:
                continue
            used_t.add(ti)
            used_d.add(di)
            t, (x, y, w, h, _s) = self.tracks[ti], dets[di]
            if dt > 0:
                t.vx = _ease(t.vx, (x - t.rx) / dt, dt, WEB["velTau"])
                t.vy = _ease(t.vy, (y - t.ry) / dt, dt, WEB["velTau"])
            t.rx, t.ry = x, y
            t.x = _ease(t.x, x, dt, WEB["posTau"])
            t.y = _ease(t.y, y, dt, WEB["posTau"])
            t.w = _ease(t.w, w, dt, WEB["sizeTau"])
            t.h = _ease(t.h, h, dt, WEB["sizeTau"])
            t.hits += 1
        for ti, t in enumerate(self.tracks):
            t.seen = ti in used_t
            if not t.seen:
                t.hits = 0 if t.alpha <= 0.0 else t.hits
        self._choose(dt)
        self.tracks = [t for t in self.tracks if t.seen or t.alpha > 0.0]
        shown = [(t.x, t.y, t.w, t.h) for t in self.tracks if t.alpha > 0.0]
        for di, d in enumerate(dets):
            # a new part over a box already shown is that box's part
            if di not in used_d and not any(overlaps(d[:4], b) for b in shown):
                self.tracks.append(Track(None, *d[:4]))
        # ids only for boxes that show, so the numbers count real parts
        for t in self.tracks:
            if t.id is None and t.alpha > 0.0:
                t.id, self._next = self._next, self._next + 1
        self._link(dt)
        return self.tracks

    def _choose(self, dt):
        """Which boxes show, and each one's alpha one frame on. The boxes
        already showing come first, oldest first, then the new ones with
        the longest run of motion. A box shows when its part is seen, has
        been for birthFrames frames, sits on no box chosen before it and
        leaves room under maxShown; a box over an earlier one fades out
        over alphaMerge. A box still fading out keeps its place in the
        count, so the shown boxes never pass maxShown."""
        order = sorted(self.tracks, key=lambda t: (t.alpha <= 0.0,
                                                   t.id if t.id is not None else 0, -t.hits))
        kept, count = [], 0
        for t in order:
            box = (t.x, t.y, t.w, t.h)
            ready = t.seen and t.hits >= WEB["birthFrames"]
            over = ready and any(overlaps(box, b) for b in kept)
            want = 1.0 if ready and not over and (t.alpha > 0.0 or count < WEB["maxShown"]) else 0.0
            fall = WEB["alphaMerge"] if over else WEB["alphaFall"]
            t.alpha = _toward(t.alpha, want, dt, WEB["alphaRise"], fall)
            if want > 0.0:
                kept.append(box)
            if t.alpha > 0.0:
                count += 1

    def _link(self, dt):
        shown = [t for t in self.tracks if t.alpha > 0.0]
        want = set()
        for t in shown:
            near = sorted((self._dist(t.x, t.y, u.x, u.y), u.id) for u in shown if u is not t)
            for dist, uid in near[:WEB["links"]]:
                if dist <= WEB["linkDist"]:
                    want.add((min(t.id, uid), max(t.id, uid)))
        alive = {t.id for t in shown}
        have = {(e.a, e.b): e for e in self.edges}
        for key in want - set(have):
            have[key] = Edge(*key)
        kept = []
        for key, e in have.items():
            target = 1.0 if key in want else 0.0
            e.alpha = _toward(e.alpha, target, dt, WEB["edgeRise"], WEB["edgeFall"])
            if (e.alpha > 0.0 or key in want) and e.a in alive and e.b in alive:
                kept.append(e)
        self.edges = sorted(kept, key=lambda e: (e.a, e.b))


def _bow(p, q, sign, n=14):
    """Points along a gentle arc from p to q."""
    p, q = np.asarray(p, np.float32), np.asarray(q, np.float32)
    d = q - p
    normal = np.array([-d[1], d[0]], np.float32) * WEB["bow"] * sign
    t = np.linspace(0.0, 1.0, n, dtype=np.float32)[:, None]
    pts = p + d * t + normal * (4.0 * t * (1.0 - t))
    return np.round(pts * 16).astype(np.int32)        # 4 fractional bits


def draw(rgb, tracker, crop, gain=1.0):
    """Draw the web onto `rgb` (uint8, h x w x 3, output size) in place.
    `crop` maps output uv to camera uv: cam = crop.xy + uv * crop.zw;
    `gain` (0..1, the layer's strength) scales every alpha."""
    h, w = rgb.shape[:2]
    shown = {t.id: t for t in tracker.tracks if t.alpha > 0.0}
    if not shown:
        return rgb
    ox, oy, sx, sy = crop
    s = h / 720.0
    ink = np.zeros((h, w), np.uint8)
    ids = np.zeros((h, w), np.uint8)

    def px(t):
        return ((t.x - ox) / sx * w, (t.y - oy) / sy * h)

    for e in tracker.edges:
        a, b = shown.get(e.a), shown.get(e.b)
        if a is None or b is None:
            continue
        v = int(255 * gain * WEB["lineInk"] * e.alpha * min(a.alpha, b.alpha))
        if v > 0:
            pts = _bow(px(a), px(b), 1.0 if (e.a + e.b) % 2 else -1.0)
            cv2.polylines(ink, [pts], False, v, 1, cv2.LINE_AA, 4)
    for t in shown.values():
        cx, cy = px(t)
        bw, bh = t.w / sx * w, t.h / sy * h
        x0, y0, x1, y1 = cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2
        arm = WEB["bracket"] * min(bw, bh)
        v = int(255 * gain * WEB["boxInk"] * t.alpha)
        for (X, Y, dx, dy) in ((x0, y0, 1, 1), (x1, y0, -1, 1), (x0, y1, 1, -1), (x1, y1, -1, -1)):
            pts = np.round(np.array([[X + dx * arm, Y], [X, Y], [X, Y + dy * arm]]) * 16).astype(np.int32)
            cv2.polylines(ink, [pts], False, v, 1, cv2.LINE_AA, 4)
        r = max(1.0, 1.6 * s)
        cv2.circle(ink, (int(cx * 16), int(cy * 16)), int(r * 16), v, -1, cv2.LINE_AA, 4)
        # under about 400 lines the id keeps a legible size
        scale = WEB["labelScale"] * max(s, 0.55)
        cv2.putText(ids, f"{t.id:04d}", (int(x1 + 3 * s), int(y0 + 8 * s)),
                    cv2.FONT_HERSHEY_PLAIN, scale, int(255 * gain * WEB["labelInk"] * t.alpha),
                    1, cv2.LINE_AA)
    _composite(rgb, ink, None)
    _composite(rgb, ids, WEB["idInk"])
    return rgb


def _composite(rgb, cover, colour):
    """Lay `cover` (0..255 ink) onto rgb: pale ink on dark ground, dark ink
    on light ground, or `colour` when given."""
    ys, xs = np.nonzero(cover)
    if not len(ys):
        return
    a = (cover[ys, xs].astype(np.float32) / 255.0)[:, None]
    ground = rgb[ys, xs].astype(np.float32)
    if colour is None:
        lum = (ground[:, 0] * 0.2126 + ground[:, 1] * 0.7152 + ground[:, 2] * 0.0722) / 255.0
        dark = np.clip((lum - WEB["inkSwitch"] + 0.08) / 0.16, 0.0, 1.0)[:, None]
        inkc = (np.array(WEB["paleInk"], np.float32) * (1.0 - dark)
                + np.array(WEB["darkInk"], np.float32) * dark)
    else:
        inkc = np.array(colour, np.float32)[None, :]
    rgb[ys, xs] = np.clip(ground * (1.0 - a) + inkc * a + 0.5, 0, 255).astype(np.uint8)
