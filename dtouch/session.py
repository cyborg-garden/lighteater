"""The session registry: which instruments are running, and how to reach them.

A running instrument with a control server writes one small JSON file,
``<runtime dir>/sessions/<pid>.json``, readable by this user only:

    {"pid": 4242, "port": 51873, "token": "...", "started": 1795750000.0,
     "mode": "physarum", "window": true, "source": "camera", "version": "0.1.0"}

`lighteater sessions` lists them and every client verb reads one to find
its port and token. A file whose process has gone is removed when it is
seen. The runtime folder is per user (`dtouch.paths.runtime_dir`).

Standard library only.
"""
from __future__ import annotations

import json
import os
import secrets
import sys
import time

from . import paths


def new_token():
    return secrets.token_urlsafe(32)


def sessions_dir(runtime_dir=None):
    return os.path.join(runtime_dir or paths.runtime_dir(), "sessions")


def write(port, token, runtime_dir=None, info=None, pid=None):
    """Write this process's session file; returns its path."""
    d = paths.ensure_dir(sessions_dir(runtime_dir), private=True)
    paths.ensure_dir(os.path.dirname(d), private=True)
    pid = os.getpid() if pid is None else pid
    data = {"pid": pid, "port": int(port), "token": token,
            "started": time.time()}
    data.update(info or {})
    path = os.path.join(d, "%d.json" % pid)
    # created private from the first byte: the token is the only key
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        json.dump(data, f)
    return path


def remove(path):
    try:
        os.remove(path)
    except OSError:
        pass


def pid_alive(pid):
    """Is a process with this pid running? Never signals it."""
    try:
        pid = int(pid)
    except (TypeError, ValueError):
        return False
    if pid <= 0:
        return False
    if sys.platform.startswith("win"):
        import ctypes
        handle = ctypes.windll.kernel32.OpenProcess(0x1000, False, pid)
        if not handle:
            return False
        ctypes.windll.kernel32.CloseHandle(handle)
        return True
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True                      # it exists, it is someone else's
    except OSError:
        return False
    return True


def list_sessions(runtime_dir=None, prune=True):
    """Every live session, oldest first. Files left by a process that has
    gone are removed (`prune`)."""
    d = sessions_dir(runtime_dir)
    out = []
    try:
        names = sorted(os.listdir(d))
    except OSError:
        return out
    for name in names:
        if not name.endswith(".json"):
            continue
        path = os.path.join(d, name)
        try:
            with open(path, encoding="utf-8") as f:
                data = json.load(f)
            if not isinstance(data, dict):
                raise ValueError("not an object")
            int(data["port"]), str(data["token"]), int(data["pid"])
        except (OSError, ValueError, KeyError, TypeError):
            continue                       # half-written or foreign: skip
        if not pid_alive(data.get("pid")):
            if prune:
                remove(path)
            continue
        data["file"] = path
        out.append(data)
    out.sort(key=lambda s: s.get("started", 0))
    return out


def find(pid=None, runtime_dir=None):
    """The session to talk to: the one with `pid`, or the only one running.
    Returns (session, problem): one of them is None."""
    live = list_sessions(runtime_dir)
    if pid is not None:
        for s in live:
            if str(s["pid"]) == str(pid):
                return s, None
        return None, "no running instrument with pid %s" % pid
    if not live:
        return None, ("no instrument is running; start one with "
                      "`lighteater run` (add --headless --source synthetic "
                      "for no window and no camera)")
    if len(live) > 1:
        return None, ("%d instruments are running (pids %s); pick one with "
                      "--session PID" % (len(live),
                                         ", ".join(str(s["pid"]) for s in live)))
    return live[0], None
