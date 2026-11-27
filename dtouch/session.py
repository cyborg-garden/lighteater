"""The session registry: which instruments are running, and how to reach them.

A running instrument with a control server writes one small JSON file,
``<runtime dir>/sessions/<pid>.json``, readable by this user only:

    {"pid": 4242, "port": 51873, "token": "...", "person_token": "...",
     "started": 1795750000.0, "mode": "physarum", "window": true,
     "source": "camera"}

`token` is the session token (whoever sends it is the agent) and
`person_token` is the person's credential (`dtouch.server`).

`lighteater sessions` lists them and every client verb reads one to find
its port and token. A file whose process has gone is removed when it is
seen. The runtime folder is per user (`dtouch.paths.runtime_dir`).

Both directions are a trust boundary. Writing: the file holds the only keys
to the instrument, so it is created new and private, never written through
a link or into a file or folder that was already there for someone else.
Reading: a session file names a port that commands and a token are sent to,
so files are only believed from a private folder this user owns, and a
link is not a session.

Standard library only.
"""
from __future__ import annotations

import json
import os
import secrets
import stat
import sys
import time

from . import paths


def new_token():
    return secrets.token_urlsafe(32)


def sessions_dir(runtime_dir=None):
    return os.path.join(runtime_dir or paths.runtime_dir(), "sessions")


def write(port, token, runtime_dir=None, info=None, pid=None,
          person_token=None):
    """Write this process's session file; returns its path. Raises OSError
    when it cannot be written privately (see `paths.ensure_dir`)."""
    d = sessions_dir(runtime_dir)
    # the runtime folder first, then the sessions folder inside it: each
    # must be this user's own before the next thing is made in it
    paths.ensure_dir(os.path.dirname(d), private=True)
    paths.ensure_dir(d, private=True)
    pid = os.getpid() if pid is None else pid
    data = {"pid": pid, "port": int(port), "token": token,
            "started": time.time()}
    if person_token is not None:
        data["person_token"] = person_token
    data.update(info or {})
    path = os.path.join(d, "%d.json" % pid)
    # Whatever is at that name goes first (a stale file from an old pid, a
    # link somebody planted): O_CREAT alone would keep an existing file's
    # mode and would write through a link. Then the file is created new,
    # private from the first byte, and never through a link.
    try:
        os.unlink(path)
    except FileNotFoundError:
        pass
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0)
    fd = os.open(path, flags, 0o600)
    try:
        if hasattr(os, "fchmod"):
            os.fchmod(fd, 0o600)             # whatever the umask said
    except OSError:
        os.close(fd)
        raise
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


def folder_problem(runtime_dir=None):
    """Why the sessions folder cannot be believed, or None. A folder that
    is not there yet is not a problem: nothing is running."""
    d = sessions_dir(runtime_dir)
    if not os.path.lexists(d):
        return None
    problem = paths.private_dir_problem(d)
    if problem is None:
        return None
    return ("the session folder is not private (%s); not reading sessions "
            "from it" % problem)


def _read(path):
    """A session file's contents, or None. Only a regular file this user
    owns is read: a link is not followed."""
    fd = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
    with os.fdopen(fd, encoding="utf-8") as f:
        st = os.fstat(f.fileno())
        if not stat.S_ISREG(st.st_mode):
            return None
        if hasattr(os, "getuid") and st.st_uid != os.getuid():
            return None
        return json.load(f)


def list_sessions(runtime_dir=None, prune=True):
    """Every live session, oldest first. Files left by a process that has
    gone are removed (`prune`). Nothing is read from a folder that is not
    this user's own private one (`folder_problem`)."""
    d = sessions_dir(runtime_dir)
    out = []
    if folder_problem(runtime_dir) is not None:
        return out
    try:
        names = sorted(os.listdir(d))
    except OSError:
        return out
    for name in names:
        if not name.endswith(".json"):
            continue
        path = os.path.join(d, name)
        try:
            data = _read(path)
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
    problem = folder_problem(runtime_dir)
    if problem is not None:
        return None, problem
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
