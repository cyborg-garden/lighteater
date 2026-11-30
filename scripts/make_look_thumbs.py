"""Render a small still of every built-in look, for the control page.

    python scripts/make_look_thumbs.py            # every mode, every look
    python scripts/make_look_thumbs.py --mode physarum --look inkblot
    python scripts/make_look_thumbs.py --check    # are any missing or stale?

Output: ``dtouch/gui_static/shared/thumbs/<mode>/<look>.jpg`` (320x180)
and ``index.json`` beside them, which maps each mode's look names to their
files. le.js reads the index (`lookThumb`, and `thumb` on every look in
`controls()`), so a skin can show a look as a picture. A look with no
still is shown by name.

Each still is drawn the way the instrument draws: the real mode, headless,
with no window, no camera and no microphone, in a temporary folder so no
saved look of the owner's is read. The source is `Scene`, a drawn room with
a person in it who sways and waves: the plain synthetic blob gave the
bending and dither looks nothing to work on, and the looks that key on a
person drew a black frame. The picture is the frame after `--frames`
frames, by which time the slow modes have grown in. A still that comes out
nearly black, or nearly the same as another still of its mode, is named at
the end so it can be looked at. This is a build step, run when a built-in
look is added or changed; nothing is rendered while the instrument runs.
"""
import argparse
import json
import os
import re
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)              # this checkout, not an installed copy
os.environ["LIGHTEATER_ALLOW_CAMERA"] = "0"
os.environ["LIGHTEATER_ALLOW_MIC"] = "0"

OUT = os.path.join(ROOT, "dtouch", "gui_static", "shared", "thumbs")
SIZE = (320, 180)
RENDER = (640, 360)
FRAMES = 300
# Looks that need longer than FRAMES before their still shows what they
# are. Chrome's thorn grows its spines slowly; at 300 frames it is still
# the bare mirrored torso and reads as moth.
LOOK_FRAMES = {("chrome", "thorn"): 600}
QUALITY = 80
# The same two tests the Stage skin runs on a still before it shows one
# (parts.js plainStill): a still is "nearly black" under a mean level of
# DARK, and two "look alike" under a mean difference of SAME, both on a
# 32x18 colour copy, 0-255.
DARK = 12
SAME = 6.0


class Scene:
    """A drawn picture with something in it for every look: a person (head,
    shoulders and a waving hand, which the person matte finds) in front of
    a warm wall, a bright window with bars, and shelves of colour blocks.
    The person sways and a soft light circles the room, so the looks that
    follow motion have some. The same
    frame N on every run; cv2-style `read()` like the instrument's sources."""

    def __init__(self, size=RENDER, seed=7):
        import numpy as np
        self.w, self.h = int(size[0]), int(size[1])
        self.name = "scene"
        self.i = 0
        w, h = self.w, self.h
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        room = np.zeros((h, w, 3), np.float32)             # BGR
        room[..., 0] = 60 + 90 * (xx / w)
        room[..., 1] = 70 + 40 * (yy / h)
        room[..., 2] = 150 - 70 * (xx / w)
        window = (xx > w * 0.66) & (xx < w * 0.94) & (yy > h * 0.08) & (yy < h * 0.55)
        room[window] = (235, 240, 245)
        room[(np.abs(xx - w * 0.80) < 3) & window] = (40, 40, 50)
        room[(np.abs(yy - h * 0.31) < 3) & window] = (40, 40, 50)
        blocks = [(40, 60, 220), (40, 200, 230), (60, 190, 60),
                  (210, 120, 40), (180, 60, 170), (30, 30, 30)]
        for row in range(3):
            y = int(h * (0.15 + 0.22 * row)) + 30
            room[y:y + 4, int(w * 0.03):int(w * 0.3)] = (30, 40, 60)
            for k, colour in enumerate(blocks):
                x = int(w * 0.04) + k * int(w * 0.042) + row * 5
                tall = 18 + (k * 7 + row * 5) % 12
                room[y - tall:y, x:x + int(w * 0.034)] = colour
        room[yy > h * 0.86] = (50, 70, 95)
        rng = np.random.default_rng(seed)
        self._room = room + rng.normal(0, 5, (h, w, 1)).astype(np.float32)
        self._xx, self._yy = xx, yy

    def read(self):
        import cv2
        import numpy as np
        t = self.i / 30.0
        self.i += 1
        w, h = self.w, self.h
        # a soft light that circles the room, as the synthetic source's does
        lx = w * (0.5 + 0.34 * np.cos(t * 0.9))
        ly = h * (0.5 + 0.3 * np.sin(t * 1.3))
        r = 0.16 * min(w, h)
        glow = 170.0 * np.exp(-((self._xx - lx) ** 2 + (self._yy - ly) ** 2)
                              / (2.0 * r * r))
        img = self._room + glow[..., None]
        skin, shirt, hair = (120, 150, 205), (150, 112, 74), (30, 35, 45)
        aa = cv2.LINE_AA

        def oval(x, y, rx, ry, angle, colour):
            cv2.ellipse(img, (int(x), int(y)), (int(rx), int(ry)), angle,
                        0, 360, colour, -1, aa)

        cx = w * (0.5 + 0.1 * np.sin(t * 0.8))
        top = h * 0.62
        body = np.array([[cx - w * 0.21, h], [cx - w * 0.19, top + h * 0.08],
                         [cx - w * 0.08, top], [cx + w * 0.08, top],
                         [cx + w * 0.19, top + h * 0.08], [cx + w * 0.21, h]],
                        np.int32)
        cv2.fillPoly(img, [body], shirt, aa)
        cv2.rectangle(img, (int(cx - w * 0.03), int(h * 0.5)),
                      (int(cx + w * 0.03), int(top) + 6), (102, 128, 174), -1)
        hx, hy = cx + w * 0.02 * np.sin(t * 0.6), h * 0.38
        tilt = float(np.degrees(0.06 * np.sin(t * 0.6)))
        oval(hx, hy - h * 0.03, w * 0.085, h * 0.2, tilt, hair)
        oval(hx, hy, w * 0.07, h * 0.165, tilt, skin)
        for side in (-1, 1):
            oval(hx + side * w * 0.027, hy - h * 0.02, w * 0.009, h * 0.009, 0,
                 (40, 30, 30))
            cv2.line(img, (int(hx + side * w * 0.015), int(hy - h * 0.055)),
                     (int(hx + side * w * 0.04), int(hy - h * 0.06)),
                     (40, 40, 50), 2, aa)
        cv2.ellipse(img, (int(hx), int(hy + h * 0.07)),
                    (int(w * 0.02), int(h * 0.012)), 0, 0, 180, (60, 60, 150), 2, aa)
        hand_x = cx + w * (0.25 + 0.03 * np.sin(t * 2.0))
        hand_y = h * (0.5 + 0.06 * np.cos(t * 2.0))
        cv2.line(img, (int(cx + w * 0.17), int(top + h * 0.1)),
                 (int(hand_x), int(hand_y + h * 0.08)), shirt, int(w * 0.04), aa)
        oval(hand_x, hand_y, w * 0.025, h * 0.06, 10, skin)
        return True, np.clip(img, 0, 255).astype(np.uint8)

    def release(self):
        pass


def slug(name):
    return re.sub(r"[^a-z0-9]+", "-", str(name).lower()).strip("-") or "look"


def builtin_looks():
    """{mode id: [look names]} for every mode, from the modes themselves."""
    from dtouch.modes import REGISTRY
    return {cls.id: list(getattr(cls, "BUILTIN", {})) for cls in REGISTRY}


def render(mode_id, look, frames=FRAMES):
    """The output frame of `look` after `frames` frames, as an RGB array."""
    from dtouch.modes import mode_by_id
    from dtouch.shell import Host
    cls = mode_by_id(mode_id)
    mode = cls()
    with tempfile.TemporaryDirectory(prefix="lighteater-thumbs-") as tmp:
        try:
            host = Host(mode, source=Scene(RENDER), res=RENDER,
                        show=False, preset=look, max_frames=frames,
                        fps_cap=30.0,
                        presets_path=os.path.join(tmp, "presets.json"),
                        state_path=os.path.join(tmp, "state.json"),
                        rec_dir=os.path.join(tmp, "rec"))
            host.run()
            if host.ui.preset_name != look:
                raise RuntimeError("booted %r, not %r"
                                   % (host.ui.preset_name, look))
            return host.last_out
        finally:
            (getattr(mode, "really_stop", None) or mode.stop)()


def save(frame, path):
    from PIL import Image
    import numpy as np
    img = Image.fromarray(np.ascontiguousarray(frame)).convert("RGB")
    img = img.resize(SIZE, Image.LANCZOS)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    img.save(path, "JPEG", quality=QUALITY, optimize=True)


def read_index():
    try:
        with open(os.path.join(OUT, "index.json"), encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return {"looks": {}}


def write_index(looks):
    data = {"about": "Stills of the built-in looks, drawn headless from the "
                     "synthetic source by scripts/make_look_thumbs.py.",
            "size": list(SIZE), "looks": looks}
    with open(os.path.join(OUT, "index.json"), "w", encoding="utf-8") as f:
        json.dump(data, f, indent=1, sort_keys=True)
        f.write("\n")


def problems():
    """Looks with no still, and index entries whose file or look is gone."""
    index = read_index().get("looks", {})
    want = builtin_looks()
    out = []
    for mode_id, names in want.items():
        for name in names:
            rel = index.get(mode_id, {}).get(name)
            if rel is None:
                out.append("no still for %s / %s" % (mode_id, name))
            elif not os.path.isfile(os.path.join(OUT, rel)):
                out.append("missing file %s" % rel)
    for mode_id, entries in index.items():
        for name in entries:
            if name not in want.get(mode_id, []):
                out.append("a still for %s / %s, which is not a built-in "
                           "look" % (mode_id, name))
    return out


def doubtful():
    """Stills a person could not tell apart: nearly black, or nearly the
    same as another still of the same mode. Lines of words; none is good."""
    import numpy as np
    from PIL import Image
    out = []
    for mode_id, entries in sorted(read_index().get("looks", {}).items()):
        small = {}
        for name, rel in sorted(entries.items()):
            try:
                img = Image.open(os.path.join(OUT, rel)).convert("RGB")
            except OSError:
                continue
            small[name] = np.asarray(img.resize((32, 18), Image.BILINEAR),
                                     np.float32)
            if small[name].mean() < DARK:
                out.append("nearly black: %s / %s" % (mode_id, name))
        names = list(small)
        for i, a in enumerate(names):
            for b in names[i + 1:]:
                if np.abs(small[a] - small[b]).mean() < SAME:
                    out.append("look alike: %s / %s and %s"
                               % (mode_id, a, b))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--mode", default=None, help="only this mode")
    ap.add_argument("--look", default=None, help="only this look")
    ap.add_argument("--frames", type=int, default=None,
                    help="frames to run before the still (default %d, or "
                         "the look's own count in LOOK_FRAMES)" % FRAMES)
    ap.add_argument("--check", action="store_true",
                    help="render nothing; exit 1 if a still is missing or stale")
    args = ap.parse_args()
    if args.check:
        found = problems()
        for line in found:
            print(line)
        print("thumbs: %s" % ("%d to fix; run scripts/make_look_thumbs.py"
                              % len(found) if found else "all there"))
        return 1 if found else 0

    want = builtin_looks()
    index = read_index().get("looks", {})
    # entries for looks that are gone go, and their files with them
    for mode_id in list(index):
        for name in list(index[mode_id]):
            if name not in want.get(mode_id, []):
                rel = index[mode_id].pop(name)
                try:
                    os.remove(os.path.join(OUT, rel))
                except OSError:
                    pass
        if not index[mode_id]:
            del index[mode_id]
    failed = 0
    for mode_id, names in want.items():
        if args.mode and mode_id != args.mode:
            continue
        taken = set()
        for name in names:
            # two looks never share a file, whatever their names slug to
            base, n = slug(name), 2
            rel = "%s/%s.jpg" % (mode_id, base)
            while rel in taken:
                rel, n = "%s/%s-%d.jpg" % (mode_id, base, n), n + 1
            taken.add(rel)
            if args.look and name != args.look:
                continue
            try:
                frames = args.frames or LOOK_FRAMES.get((mode_id, name), FRAMES)
                frame = render(mode_id, name, frames)
                save(frame, os.path.join(OUT, rel))
            except Exception as e:                       # noqa: BLE001
                failed += 1
                print("FAIL  %s / %s: %s: %s" % (mode_id, name,
                                                 type(e).__name__, e))
                continue
            index.setdefault(mode_id, {})[name] = rel
            print("ok    %s" % rel, flush=True)
            write_index(index)
    write_index(index)
    for line in doubtful():
        print("look  " + line)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
