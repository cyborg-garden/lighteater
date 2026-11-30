#!/usr/bin/env python3
"""Fetch the models a build ships, so the app has them from the start.

    python packaging/fetch_model.py [OUT_DIR]      (default: build/models)

Two files, each from a numbered release and checked against its sha256
before it is kept, with the address and checksum the app itself uses:

- the person-matte model (`dtouch.matte`). A build with no network still
  works; the app then fetches it into the user data folder the first time
  a person look is used.
- the hand model (`dtouch.hands_model`). Hands never downloads it at run
  time: an app built without it says on its Stage page how to fetch it
  (`lighteater hands-model`).

The spec file picks both up from OUT_DIR. Exit status 1 when either one
could not be fetched; the build script carries on without it.
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

if __name__ == "__main__":
    from dtouch import hands_model, hands_track, matte
    out = sys.argv[1] if len(sys.argv) > 1 else os.path.join(
        os.path.dirname(HERE), "build", "models")
    status = 0
    try:
        print(matte.ensure_person_model(os.path.join(out, matte.MODEL_NAME)))
    except OSError as e:
        print("could not fetch the person-matte model: %s" % e,
              file=sys.stderr)
        status = 1
    hand = os.path.join(out, hands_track.MODEL_NAME)
    try:
        if not hands_model.verify(hand):
            hands_model.fetch(hand)
        print(hand)
    except (hands_model.FetchError, OSError) as e:
        print("could not fetch the hand model: %s" % e, file=sys.stderr)
        status = 1
    sys.exit(status)
