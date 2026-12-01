"""Import mediapipe without matplotlib.

`import mediapipe` pulls in `mediapipe.tasks.python.vision.drawing_utils`,
which imports `matplotlib.pyplot` at the top of the file for two plotting
helpers LightEater never calls. Importing pyplot loads matplotlib's font
manager, and the first time on a machine that scans every system font to
build a cache. Inside the built app PyInstaller points matplotlib at a fresh
temporary folder on every launch, so the scan runs on every launch: 10 to
45 seconds on a slow machine, holding the interpreter while the render loop
and the control server wait (the Hands switch and the person matte froze the
instrument, and agent requests in that window were withdrawn unanswered).

`load()` imports mediapipe with a stand-in `matplotlib.pyplot` in place for
that one import, so no font is scanned, then takes the stand-in out again so
anything that later imports matplotlib for real gets the real one. The app
does not ship matplotlib at all (packaging/LightEater.spec).
"""

import importlib.util
import sys
import threading
import types

_lock = threading.Lock()

# the names the stand-in covers, outermost first
_STUBS = ("matplotlib", "matplotlib.pyplot")


def available():
    """True when mediapipe is installed. Imports nothing: cheap enough for
    the render loop."""
    return importlib.util.find_spec("mediapipe") is not None


def _stand_in():
    pkg = types.ModuleType("matplotlib")
    pkg.__path__ = []                       # a package, so the submodule resolves
    pkg.__lighteater_stand_in__ = True
    plt = types.ModuleType("matplotlib.pyplot")
    plt.__lighteater_stand_in__ = True

    def _unavailable(*_a, **_k):
        raise RuntimeError("matplotlib is not part of LightEater")

    for name in ("figure", "axes", "show", "plot", "subplots"):
        setattr(plt, name, _unavailable)
    pkg.pyplot = plt
    return {"matplotlib": pkg, "matplotlib.pyplot": plt}


def load():
    """Import and return the mediapipe package, without loading matplotlib.
    Raises ImportError as `import mediapipe` would. Safe from any thread."""
    mp = sys.modules.get("mediapipe")
    if mp is not None and getattr(mp, "tasks", None) is not None:
        return mp
    with _lock:
        if "matplotlib" in sys.modules:
            # the real one is already loaded (paid for): use it as is
            import mediapipe
            return mediapipe
        stubs = _stand_in()
        sys.modules.update(stubs)
        try:
            import mediapipe
            import mediapipe.tasks.python.vision  # noqa: F401 - the part we use
        finally:
            for name in _STUBS:
                if sys.modules.get(name) is stubs[name]:
                    del sys.modules[name]
        return mediapipe
