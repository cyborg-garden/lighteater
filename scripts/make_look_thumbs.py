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
on the synthetic source, with no window, no camera and no microphone, in a
temporary folder so no saved look of the owner's is read. The picture is
the frame after `--frames` frames, by which time the slow modes have
grown in. This is a build step, run when a built-in look is added or
changed; nothing is rendered while the instrument runs.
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
FRAMES = 240
QUALITY = 80


def slug(name):
    return re.sub(r"[^a-z0-9]+", "-", str(name).lower()).strip("-") or "look"


def builtin_looks():
    """{mode id: [look names]} for every mode, from the modes themselves."""
    from dtouch.modes import REGISTRY
    return {cls.id: list(getattr(cls, "BUILTIN", {})) for cls in REGISTRY}


def render(mode_id, look, frames=FRAMES):
    """The output frame of `look` after `frames` frames, as an RGB array."""
    from dtouch.framesource import SyntheticSource
    from dtouch.modes import mode_by_id
    from dtouch.shell import Host
    cls = mode_by_id(mode_id)
    mode = cls()
    with tempfile.TemporaryDirectory(prefix="lighteater-thumbs-") as tmp:
        try:
            host = Host(mode, source=SyntheticSource(RENDER), res=RENDER,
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


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--mode", default=None, help="only this mode")
    ap.add_argument("--look", default=None, help="only this look")
    ap.add_argument("--frames", type=int, default=FRAMES,
                    help="frames to run before the still (default %d)" % FRAMES)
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
                frame = render(mode_id, name, args.frames)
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
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
