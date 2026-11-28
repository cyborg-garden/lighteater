"""Fetch the hand model. The one place hands touch the network.

Hand tracking needs MediaPipe's hand landmarker model, a 7.8 MB file the
mediapipe wheel does not ship. The show never downloads it: with the file
absent, Hands toasts how to get it and stays off. Getting it is this
command, run once, by a person:

    python -m dtouch.hands_model            fetch, verify, install
    python -m dtouch.hands_model --where    print where the model goes
    python -m dtouch.hands_model --check    say whether Hands can run here

`lighteater hands-model` is the same command, and the one an installed app
has (its `lighteater-cli`).

The download is pinned to one published version and checked against its
sha256 before it is moved into place, so a truncated or altered file is
refused. A file already in place is checked against the same sha256: when
it does not match (damaged, partial, or another model) the command fetches
the model again and replaces it, and `--check` reports it instead of
"ready". The model is the float16 hand landmarker Google publishes with
MediaPipe (its licence is on that model card). It lands where
`hands_track.model_path` says: `$LIGHTEATER_HAND_MODEL` when that is set,
the copy in `dtouch/assets/` (which git ignores) when there is one, else
``models/`` in the user data folder. A build fetches it with
`packaging/fetch_model.py`, so the app ships with it.
"""
from __future__ import annotations

import argparse
import hashlib
import os
import sys
import urllib.request

from . import hands_track

MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
             "hand_landmarker/float16/1/hand_landmarker.task")
MODEL_SHA256 = "fbc2a30080c3c557093b5ddfc334698132eb341044ccee322ccf8bcf3607cde1"
MODEL_BYTES = 7819105


class FetchError(RuntimeError):
    """The download did not produce the expected file."""


def fetch(dest=None, url=MODEL_URL, sha256=MODEL_SHA256, opener=None):
    """Download the model to `dest` (default: `hands_track.model_path()`),
    verified against `sha256`. Returns the path. Nothing is left at `dest`
    unless the hash matched. `opener(url)` defaults to urllib's urlopen."""
    opener = opener or urllib.request.urlopen
    dest = dest or hands_track.model_path()
    folder = os.path.dirname(os.path.abspath(dest))
    os.makedirs(folder, exist_ok=True)
    part = dest + ".part"
    digest = hashlib.sha256()
    try:
        with opener(url) as resp, open(part, "wb") as out:
            while True:
                chunk = resp.read(1 << 16)
                if not chunk:
                    break
                digest.update(chunk)
                out.write(chunk)
        if digest.hexdigest() != sha256:
            raise FetchError("sha256 mismatch: got %s, expected %s"
                             % (digest.hexdigest(), sha256))
        os.replace(part, dest)
    finally:
        if os.path.exists(part):
            os.remove(part)
    return dest


def verify(path, sha256=None):
    """Whether the file at `path` is the pinned model (default: its sha256
    is `MODEL_SHA256`). False for a missing or unreadable file."""
    digest = hashlib.sha256()
    try:
        with open(path, "rb") as fh:
            for chunk in iter(lambda: fh.read(1 << 16), b""):
                digest.update(chunk)
    except OSError:
        return False
    return digest.hexdigest() == (sha256 or MODEL_SHA256)


NOT_PINNED = "the file there is not the pinned model (damaged or partial)"


def main(argv=None, opener=None, prog="python -m dtouch.hands_model"):
    """The command. `opener` is passed to `fetch` (tests serve the bytes)."""
    ap = argparse.ArgumentParser(
        prog=prog,
        description="Fetch the MediaPipe hand model that Hands needs.")
    ap.add_argument("--where", action="store_true",
                    help="print where the model goes and exit")
    ap.add_argument("--check", action="store_true",
                    help="say whether Hands can run here and exit")
    args = ap.parse_args(argv)
    path = hands_track.model_path()
    if args.where:
        print(path)
        return 0
    if args.check:
        why = hands_track.availability()
        if why is None and not verify(path):
            why = "%s - run: %s" % (NOT_PINNED, hands_track.fetch_command())
        print("hands: ready (%s)" % path if why is None else "hands: " + why)
        return 0 if why is None else 1
    if os.path.isfile(path):
        if verify(path):
            print("already installed:", path)
            return 0
        print("%s: %s" % (NOT_PINNED, path))
    print("fetching %s\n  (%.1f MB) -> %s" % (MODEL_URL, MODEL_BYTES / 1e6,
                                              path))
    try:
        fetch(path, sha256=MODEL_SHA256, opener=opener)
    except (FetchError, OSError) as e:
        print("could not fetch the hand model:", e)
        return 1
    print("installed:", path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
