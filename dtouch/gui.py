"""The GUI host: the control surface as a local web page.

The page is one more client of the control server (`dtouch.server`). The
output window stays a clean picture; the controls live in a browser tab
that the instrument serves from ``dtouch/gui_static/``:

    gui_static/shared/           le.js (the client library), hints.json,
                                 fonts, look thumbnails
    gui_static/skins/<name>/     one skin: a folder with an index.html
    gui_static/skins/index.html  the skin switcher

This module holds what the server and the command need and nothing of the
network: resolving a URL path to a file safely, the skin list and the
chosen skin, the one-time sign-in for a browser, and opening the browser.

How a browser signs in
----------------------
A browser cannot send the bearer token that every other client sends, and
a token in a URL would sit in its history. So `lighteater gui` asks the
server for a nonce (with the person's credential), and opens the browser
at ``/gui/enter?n=<nonce>``. The server trades the nonce, once, for a
cookie that only this server reads (HttpOnly, SameSite=Strict) and
redirects to a clean URL. The cookie stands for the person at the desk:
the page acts as the person, the same as `--as human` from a terminal.

A nonce works once and for `NONCE_TTL_S` seconds. The cookie's value is
made by this server, lives in its memory and dies with it; it is not the
person's token.

Standard library only.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import secrets
import threading
import time
from urllib.parse import unquote

from . import paths

STATIC_ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                           "gui_static")
DEFAULT_SKIN = "stage"         # the performance face; --skin picks another
SKIN_NAME = re.compile(r"^[a-z0-9][a-z0-9_-]{0,39}$")
# one path segment: a plain file or folder name. No dot files, no
# separators, nothing a file system reads as a way up or out.
SEGMENT = re.compile(r"^[A-Za-z0-9_][A-Za-z0-9._-]{0,99}$")
CHOICE_FILE = "gui.json"

# The only files that are served, by extension. Anything else is not found.
TYPES = {
    ".html": "text/html; charset=utf-8",
    ".js": "text/javascript; charset=utf-8",
    ".mjs": "text/javascript; charset=utf-8",
    ".css": "text/css; charset=utf-8",
    ".json": "application/json",
    ".txt": "text/plain; charset=utf-8",
    ".svg": "image/svg+xml",
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".webp": "image/webp",
    ".gif": "image/gif",
    ".ico": "image/x-icon",
    ".woff2": "font/woff2",
    ".woff": "font/woff",
}

# What a page served from here may load: its own origin and nothing else.
# No inline script or style, no remote origin, no frame around it.
CSP = ("default-src 'none'; script-src 'self'; style-src 'self'; "
       "img-src 'self'; font-src 'self'; connect-src 'self'; "
       "media-src 'self'; base-uri 'none'; form-action 'self'; "
       "frame-ancestors 'none'")

NONCE_TTL_S = 60.0
MAX_NONCES = 16
MAX_COOKIES = 32
ENV_OPEN = "LIGHTEATER_OPEN_BROWSER"


# ----------------------------------------------------------------------
# static files
# ----------------------------------------------------------------------

def resolve(rel, root=None):
    """Turn the part of a URL path after ``/gui/`` into a file to serve.

    Returns ``("file", path, content_type)``, ``("redirect", rel + "/")``
    for a folder asked for without its slash (so the page's relative links
    resolve), or None for anything that is not served: a name with a
    separator or a dot file in it, a way out of the folder (by ``..`` or by
    a link), a folder with no index.html (there is no listing), or a file
    whose type is not in `TYPES`.
    """
    root = os.path.realpath(root or STATIC_ROOT)
    if not isinstance(rel, str) or "\x00" in rel or "\\" in rel:
        return None
    wants_dir = rel == "" or rel.endswith("/")
    parts = [unquote(p) for p in rel.split("/")]
    if wants_dir:
        parts = parts[:-1]
    if any(SEGMENT.match(p) is None or ".." in p for p in parts):
        return None

    def inside(path):
        return path == root or path.startswith(root + os.sep)

    # realpath follows every link, so a link that leads outside the folder
    # shows up here as a path that is not inside it
    target = os.path.realpath(os.path.join(root, *parts))
    if not inside(target):
        return None
    if os.path.isdir(target):
        if not wants_dir:
            return ("redirect", rel + "/")
        target = os.path.realpath(os.path.join(target, "index.html"))
        if not inside(target):
            return None
    elif wants_dir:
        return None
    if not os.path.isfile(target):
        return None
    ctype = TYPES.get(os.path.splitext(target)[1].lower())
    if ctype is None:
        return None
    return ("file", target, ctype)


# ----------------------------------------------------------------------
# skins
# ----------------------------------------------------------------------

def list_skins(root=None):
    """Every skin, by name: a folder under ``skins/`` with an index.html.
    An optional ``skin.json`` gives it a ``title`` and an ``about`` line."""
    base = os.path.join(root or STATIC_ROOT, "skins")
    out = []
    try:
        names = sorted(os.listdir(base))
    except OSError:
        return out
    for name in names:
        folder = os.path.join(base, name)
        if SKIN_NAME.match(name) is None or os.path.islink(folder):
            continue
        if not os.path.isfile(os.path.join(folder, "index.html")):
            continue
        row = {"name": name, "title": name, "about": "",
               "url": "/gui/skins/%s/" % name}
        try:
            with open(os.path.join(folder, "skin.json"), encoding="utf-8") as f:
                meta = json.load(f)
            if isinstance(meta, dict):
                row["title"] = str(meta.get("title") or name)[:80]
                row["about"] = " ".join(str(meta.get("about") or "").split())[:240]
        except (OSError, ValueError):
            pass
        out.append(row)
    return out


def skin_names(root=None):
    return [s["name"] for s in list_skins(root)]


def choice_path():
    return os.path.join(paths.data_dir(), CHOICE_FILE)


def chosen_skin(root=None):
    """The skin the owner last picked, when it still exists; else the
    default; else the first one there is; else None (no skins at all)."""
    names = skin_names(root)
    try:
        with open(choice_path(), encoding="utf-8") as f:
            name = json.load(f).get("skin")
    except (OSError, ValueError, AttributeError, RuntimeError):
        name = None
    if name in names:
        return name
    if DEFAULT_SKIN in names:
        return DEFAULT_SKIN
    return names[0] if names else None


def choose_skin(name, root=None):
    """Remember `name` as the skin to open. Raises ValueError with the
    skins there are when it is not one of them, OSError when the choice
    cannot be written."""
    names = skin_names(root)
    if name not in names:
        raise ValueError("no skin %r; the skins are: %s"
                         % (name, ", ".join(names) or "(none)"))
    path = choice_path()
    paths.ensure_dir(os.path.dirname(path))
    tmp = "%s.%d.tmp" % (path, os.getpid())
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump({"skin": name}, f)
    os.replace(tmp, path)
    return name


# ----------------------------------------------------------------------
# the browser's way in
# ----------------------------------------------------------------------

def _digest(value):
    return hashlib.sha256(str(value).encode("utf-8")).hexdigest()


class Entry:
    """Nonces that are traded once for a browser cookie, and the cookies
    that were handed out. Only digests are kept."""

    def __init__(self, clock=time.monotonic):
        self._clock = clock
        self._lock = threading.Lock()
        self._nonces = {}                 # digest -> the time it stops working
        self._cookies = []                # digests, oldest first

    def mint(self):
        """A new nonce, good once, for `NONCE_TTL_S` seconds."""
        nonce = secrets.token_urlsafe(32)
        now = self._clock()
        with self._lock:
            self._forget_old(now)
            while len(self._nonces) >= MAX_NONCES:
                del self._nonces[min(self._nonces, key=self._nonces.get)]
            self._nonces[_digest(nonce)] = now + NONCE_TTL_S
        return nonce

    def redeem(self, nonce):
        """Trade a nonce for a cookie value: None when the nonce was never
        made, has been used, or is too old."""
        if not nonce:
            return None
        now = self._clock()
        with self._lock:
            self._forget_old(now)
            if self._nonces.pop(_digest(nonce), None) is None:
                return None
            cookie = secrets.token_urlsafe(32)
            self._cookies.append(_digest(cookie))
            del self._cookies[:-MAX_COOKIES]
        return cookie

    def knows(self, cookie):
        """Is this a cookie value this server handed out?"""
        if not cookie:
            return False
        with self._lock:
            return _digest(cookie) in self._cookies

    def _forget_old(self, now):
        for d in [d for d, until in self._nonces.items() if until <= now]:
            del self._nonces[d]


def cookie_name(port):
    """One name per port: cookies are shared by every port of a host, and
    two instruments must not take each other's."""
    return "le_gui_%d" % int(port)


def read_cookie(header, name):
    """The value of cookie `name` in a Cookie header, or None. Other local
    servers' cookies arrive in the same header, in any shape; they are
    stepped over, never parsed."""
    for part in str(header or "").split(";"):
        key, sep, value = part.strip().partition("=")
        if sep and key == name:
            return value.strip()
    return None


def open_browser(url, environ=None):
    """Open the default browser at `url`. False when it may not be opened
    here (a test run, or ``LIGHTEATER_OPEN_BROWSER=0``) or could not be."""
    environ = os.environ if environ is None else environ
    if "PYTEST_CURRENT_TEST" in environ:
        return False                      # a test never opens a real window
    if str(environ.get(ENV_OPEN, "")).strip() == "0":
        return False
    try:
        import webbrowser
        return bool(webbrowser.open(url, new=1, autoraise=True))
    except Exception:                                # noqa: BLE001
        return False
