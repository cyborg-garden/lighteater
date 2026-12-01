"""dtouch.mp_import: mediapipe loads without matplotlib, and nothing the
render loop asks imports mediapipe at all.

Each case runs in a fresh interpreter: what is under test is which modules
an import pulls in, and this test process may already hold them.
"""
import os
import subprocess
import sys
import textwrap

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
HAS_MP = subprocess.run(
    [sys.executable, "-c", "import importlib.util, sys; "
     "sys.exit(importlib.util.find_spec('mediapipe') is None)"],
    capture_output=True).returncode == 0


def _run(code, env=None):
    done = subprocess.run(
        [sys.executable, "-c", textwrap.dedent(code)], cwd=ROOT,
        capture_output=True, text=True, timeout=120,
        env=dict(os.environ, PYTHONPATH=ROOT, **(env or {})))
    assert done.returncode == 0, done.stdout + done.stderr
    return done.stdout


@pytest.mark.skipif(not HAS_MP, reason="mediapipe not installed")
def test_load_imports_mediapipe_without_matplotlib():
    out = _run("""
        import sys
        from dtouch import mp_import
        mp = mp_import.load()
        from mediapipe.tasks.python import vision
        assert hasattr(vision, "HandLandmarker")
        assert hasattr(vision, "ImageSegmenter")
        assert hasattr(mp, "Image")
        # the stand-in is gone again and the real one was never loaded
        assert "matplotlib" not in sys.modules, sys.modules.get("matplotlib")
        assert "matplotlib.font_manager" not in sys.modules
        print("ok")
    """)
    assert out.strip().endswith("ok")


@pytest.mark.skipif(not HAS_MP, reason="mediapipe not installed")
def test_a_later_real_matplotlib_import_is_the_real_one():
    out = _run("""
        import importlib.util, sys
        from dtouch import mp_import
        mp_import.load()
        if importlib.util.find_spec("matplotlib") is None:
            print("ok"); raise SystemExit
        import matplotlib
        assert not getattr(matplotlib, "__lighteater_stand_in__", False)
        assert hasattr(matplotlib, "__version__")
        print("ok")
    """)
    assert out.strip().endswith("ok")


@pytest.mark.skipif(not HAS_MP, reason="mediapipe not installed")
def test_load_twice_and_from_threads_is_one_import():
    out = _run("""
        import threading
        from dtouch import mp_import
        got = []
        ts = [threading.Thread(target=lambda: got.append(mp_import.load()))
              for _ in range(4)]
        for t in ts: t.start()
        for t in ts: t.join(60)
        assert len(got) == 4 and all(m is got[0] for m in got)
        assert mp_import.load() is got[0]
        print("ok")
    """)
    assert out.strip().endswith("ok")


def test_person_ready_imports_nothing(tmp_path):
    # the render loop asks this when Chrome or Sand starts: it must not
    # import mediapipe (inside the app that froze the instrument)
    model = tmp_path / "selfie.tflite"
    model.write_bytes(b"x")
    out = _run("""
        import sys
        from dtouch import matte
        matte.person_model_path = lambda: %r
        ready = matte.person_ready()
        assert "mediapipe" not in sys.modules
        assert "matplotlib" not in sys.modules
        print("ready", ready)
    """ % str(model))
    assert out.strip() == "ready %s" % HAS_MP


def test_hands_availability_imports_nothing():
    out = _run("""
        import sys
        from dtouch import hands_track
        hands_track.availability()
        assert "mediapipe" not in sys.modules
        print("ok")
    """)
    assert out.strip().endswith("ok")


def test_no_module_imports_mediapipe_but_the_loader():
    # every import of mediapipe goes through mp_import, so none of them
    # loads matplotlib
    bad = []
    pkg = os.path.join(ROOT, "dtouch")
    for dirpath, _dirs, files in os.walk(pkg):
        for name in files:
            if not name.endswith(".py") or name == "mp_import.py":
                continue
            path = os.path.join(dirpath, name)
            with open(path, encoding="utf-8") as fh:
                for i, line in enumerate(fh, 1):
                    s = line.strip()
                    if s.startswith("import mediapipe") and "noqa: mp-import" not in s:
                        bad.append("%s:%d" % (os.path.relpath(path, ROOT), i))
    assert bad == []


def test_the_app_leaves_matplotlib_out():
    with open(os.path.join(ROOT, "packaging", "LightEater.spec"),
              encoding="utf-8") as fh:
        spec = fh.read()
    assert 'excludes += ["matplotlib"]' in spec
    assert 'not m.startswith("matplotlib")' in spec
