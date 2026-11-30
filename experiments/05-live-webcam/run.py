#!/usr/bin/env python3
"""Experiment 05 — real-time live preview (interactive).

Default mode 'flow': camera -> subject-agnostic matte (whatever moves/stands out) -> a smoothly
flowing cloud of glowing particles. Works for a dancer, a crowd, a boat — not person-only.
Mode 'grid' is the older luminance-displaced grid.

    python run.py                       # the HOME MENU, last-used mode selected
    python run.py --mode flow           # skip the menu: straight into flow
    python run.py --matte motion        # key on motion only (great for a dancer)
    python run.py --matte person        # multi-person segmentation
    python run.py --device 1            # a specific camera index
    python run.py --mode grid           # the old displacement-grid effect

    python run.py --flock               # start with the particle cloud flocking
    python run.py --glitch              # start with the circuit-bent signal chain on

    python run.py --mode dithergirl     # boot into Dither (live dithering)
    python run.py --mode physarum       # boot into Physarum (slime-mold veins eat the light)
    python run.py --mode bender         # boot into Circuit Bender (live JPEG databending)
    python run.py --mode chrome         # boot into Chrome (your body poured as liquid metal)
    python run.py --mode afterself      # boot into Afterself (moving parts arrive late; lag also works)
    python run.py --mode sand           # boot into Sand (still bodies gather sand; motion rings the plate)
    python run.py --still photo.jpg     # load a still and imply dithergirl

Launching with no mode-implying flag opens the home menu with the live camera
behind it and the last-used mode already selected — Enter (or Esc) starts it.
Any mode-implying flag skips the menu entirely.

Controls: press `?` for the live key map — it is generated from the command
registry, so it is the only listing that cannot go stale.

    TAB overlay (hidden / HUD / panel)   Esc step back toward hidden
    q q quit (twice)                     m menu        ? keys
    space BLACKOUT (hard black, and it IS recorded)    0 panic reset
    r record        a sound react        g glitch      i debug readout
    1-9 recall a bank slot               [ ] walk the setlist
    , . select a control                 - = nudge it  (_ + nudge x5)
    s save the current look (panel only)

The control panel groups everything into collapsible sections: TEMPLATES, SOURCE, LOOK,
MOTION (flocking) and SIGNAL (glitch + dithering). Click a header to open it.

This file is a thin shim. The launcher lives in the package (`dtouch.cli`)
and is installed as the `lighteater` command; `lighteater run` takes the same
flags. Launched from here the control server is off unless `--control` is
given; `lighteater run` starts it by default.
"""
from __future__ import annotations

import multiprocessing
import sys

# Re-exported so this module stays the launcher's public face: the names a
# caller (and the launcher's tests) reach for live here, and `main` looks the
# heavy ones up on THIS module, so a stand-in set here is the one that runs.
from dtouch.camera import list_cameras                          # noqa: F401
from dtouch.cli import (ENGINE_DEFAULTS, MODE_ARG, MODE_ID,     # noqa: F401
                        boot_mode_name, engine_flags_given, parse_wh,
                        preset_owners, resolve_preset, run_instrument)
from dtouch.live import live                                    # noqa: F401
from dtouch.modes.bender import BenderMode                      # noqa: F401
from dtouch.modes.chrome import ChromeMode                      # noqa: F401
from dtouch.modes.dithergirl import DitherGirlMode              # noqa: F401
from dtouch.modes.lag import LagMode                            # noqa: F401
from dtouch.modes.particles import ParticlesMode                # noqa: F401
from dtouch.modes.physarum import PhysarumMode                  # noqa: F401
from dtouch.modes.sand import SandMode                          # noqa: F401
from dtouch.shell import Host                                   # noqa: F401


class _Here:
    """This module's names, read at call time (it may be loaded by path and
    so not be in sys.modules under any name)."""

    def __getattr__(self, name):
        return globals()[name]


def main():
    """Parse sys.argv and run the instrument; returns an exit status."""
    return run_instrument(sys.argv[1:], deps=_Here(),
                          control_default=False, prog="run.py")


if __name__ == "__main__":
    # Circuit Bender bends in a spawned worker process; a frozen build must
    # not re-run the launcher in it
    multiprocessing.freeze_support()
    sys.exit(main())
