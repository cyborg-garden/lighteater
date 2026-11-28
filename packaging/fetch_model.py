#!/usr/bin/env python3
"""Fetch the person-matte model for a build, so the app ships with it.

    python packaging/fetch_model.py [OUT_DIR]      (default: build/models)

The address and the checksum are the app's own (`dtouch.matte`): a numbered
release, checked before it is kept. The spec file picks the model up from
OUT_DIR. A build with no network still works; the app then fetches the
model into the user data folder the first time a person look is used.
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

if __name__ == "__main__":
    from dtouch import matte
    out = sys.argv[1] if len(sys.argv) > 1 else os.path.join(
        os.path.dirname(HERE), "build", "models")
    path = matte.ensure_person_model(os.path.join(out, matte.MODEL_NAME))
    print(path)
