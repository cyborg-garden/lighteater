"""The loopback control server: ControlCore as JSON over HTTP on 127.0.0.1.

    GET  /describe                 the whole surface
    GET  /status                   mode, look, fps, pilot, brightness, motion
    GET  /get[?id=ID]              one value, or all of the active mode's
    GET  /snapshot.jpg | .png      the clean output frame  [?w=640&q=85]
    GET  /change?over=SECONDS      how far the picture is from then, 0..1
    GET  /watch[?every=1&since=0]  NDJSON: a status line each interval, and
                                   every event as it happens
    POST /set      {"id": ..., "value": ..., "glide": seconds}
    POST /do       {"command": ...}
    POST /mode     {"name": ...}
    POST /look     {"name": ...}
    POST /cue      {"cues": [...]}  |  {"action": "stop" | "check", ...}
    POST /handback {}              (the person's credential only)
    POST /stop     {}

Every request needs ``Authorization: Bearer <token>``. The token and the
port are written to a session file only this user can read
(`dtouch.session`); `lighteater sessions` lists them.

Who is asking
-------------
A session has two credentials. ``token`` is the session token: whoever
sends it is the agent. ``person_token`` is the person's: a request that
carries it acts as the person at the controls (never refused by the pilot
lease, and the only way to hand the controls back). Identity is the
credential and nothing else. A body that says ``"actor": "human"`` under
the session token is refused (403 ``not_a_person``); it is never quietly
taken as true or quietly ignored.

Neither credential is consent to a device. Sound react opens the
microphone, and that is refused for every remote caller unless the launch
itself allowed it (`dtouch.consent`).

What it will and will not do
----------------------------
- It binds 127.0.0.1 and nothing else. There is no option for another
  address.
- It only enqueues. A handler thread puts the request in the core's inbox
  and waits for the loop to answer; it never touches the instrument, cv2 or
  a GL context itself.
- A reply that says ``"ok": false`` is still HTTP 200: it is the
  instrument's answer, in words. HTTP errors are for the transport (401 no
  token, 403 wrong host or a claim the credential does not back, 404 no
  such path, 400 bad JSON, 503 not running, 504 no answer).
- A connection that sends nothing, or stops part way through a request, is
  dropped after `SOCKET_TIMEOUT_S`.
- It is off unless the instrument was started with a control surface
  (`lighteater run` starts one; the legacy launcher needs ``--control``).

Standard library only.
"""
from __future__ import annotations

import hmac
import json
import math
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlsplit

from . import session as _session

LOOPBACK = "127.0.0.1"
MAX_BODY = 2 * 1024 * 1024        # a cue list fits; nothing larger is read
WATCH_MIN_EVERY = 0.1
SOCKET_TIMEOUT_S = 10.0           # an idle or stalled connection is dropped
POSTS = {"/set": "set", "/do": "do", "/mode": "mode", "/look": "look",
         "/cue": "cue", "/handback": "handback", "/stop": "stop"}
GETS = {"/describe": "describe", "/status": "status", "/get": "get"}


class _Handler(BaseHTTPRequestHandler):
    server_version = "LightEater"
    protocol_version = "HTTP/1.0"      # one request per connection
    # applied to the socket by StreamRequestHandler.setup: a client that
    # connects and says nothing does not hold a thread
    timeout = SOCKET_TIMEOUT_S

    def log_message(self, fmt, *args):  # no access log on the show's stdout
        pass

    # ----- transport helpers -----
    def _send(self, code, body, ctype="application/json"):
        if isinstance(body, (dict, list)):
            body = (json.dumps(body) + "\n").encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _fail(self, code, error, reason):
        self._send(code, {"ok": False, "result": "refused", "error": error,
                          "reason": reason, "message": "refused: " + reason})

    def _authorised(self):
        """Who the request's credential says is asking: ``"agent"`` for the
        session token, ``"human"`` for the person's; None (and the refusal
        is sent) for anything else."""
        srv = self.server
        # the Host header must be this loopback server: a page on another
        # origin cannot aim a browser here by a DNS trick
        host = (self.headers.get("Host") or "").strip().lower()
        if host not in ("%s:%d" % (LOOPBACK, srv.server_port),
                        "localhost:%d" % srv.server_port):
            self._fail(403, "bad_host", "this server answers on 127.0.0.1 only")
            return None
        auth = self.headers.get("Authorization") or ""
        token = auth[7:].strip() if auth.lower().startswith("bearer ") else ""
        sent = token.encode("utf-8")
        # both are always compared, so the time taken says nothing about
        # which one a guess was closer to
        agent = hmac.compare_digest(sent, srv.token.encode("utf-8"))
        person = hmac.compare_digest(sent, srv.person_token.encode("utf-8"))
        if token and person:
            return "human"
        if token and agent:
            return "agent"
        self._fail(401, "unauthorized",
                   "send the session token: Authorization: Bearer <token>")
        return None

    def _reply(self, reply):
        """An instrument reply as HTTP: 200 unless the instrument itself
        could not be reached."""
        err = reply.get("error") if isinstance(reply, dict) else None
        code = {"not_running": 503, "timeout": 504}.get(err, 200)
        self._send(code, reply)

    # ----- GET -----
    def do_GET(self):                                    # noqa: N802
        if self._authorised() is None:
            return
        url = urlsplit(self.path)
        q = {k: v[-1] for k, v in parse_qs(url.query).items()}
        core = self.server.core
        path = url.path.rstrip("/") or "/"
        if path in GETS:
            params = {"id": q["id"]} if path == "/get" and "id" in q else {}
            return self._reply(core.call(GETS[path], **params))
        if path == "/change":
            return self._reply(core.call("change", over=q.get("over", 2.0)))
        if path in ("/snapshot.jpg", "/snapshot.jpeg", "/snapshot.png"):
            fmt = "png" if path.endswith(".png") else "jpeg"
            try:
                width = int(q["w"]) if "w" in q else None
                quality = int(q.get("q", 85))
            except ValueError:
                return self._fail(400, "bad_request", "w and q are whole numbers")
            snap = core.snapshot(format=fmt, max_width=width, quality=quality)
            if not snap.get("ok"):
                return self._reply(snap)
            data = snap.pop("data")
            self.send_response(200)
            self.send_header("Content-Type",
                             "image/png" if fmt == "png" else "image/jpeg")
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            # what the picture is of, for a client that wants it
            self.send_header("X-LightEater-Mode", str(snap.get("mode")))
            self.send_header("X-LightEater-Look",
                             str(snap.get("look") or "").encode(
                                 "ascii", "replace").decode("ascii"))
            self.send_header("X-LightEater-Frame",
                             str(snap.get("frame_number")))
            self.end_headers()
            self.wfile.write(data)
            return
        if path == "/watch":
            return self._watch(q)
        self._fail(404, "not_found", "no such path; GET /describe lists "
                   "what the instrument does")

    def _watch(self, q):
        """NDJSON until the client leaves, the instrument stops, or the
        asked-for time is up."""
        core = self.server.core
        try:
            every = float(q.get("every", 1.0))
            since = int(q.get("since", 0))
            seconds = float(q["seconds"]) if "seconds" in q else None
            if not math.isfinite(every) or (
                    seconds is not None and not math.isfinite(seconds)):
                raise ValueError("not finite")       # nan and inf parse
        except ValueError:
            return self._fail(400, "bad_request",
                              "every, since and seconds are numbers")
        every = max(every, WATCH_MIN_EVERY)
        self.send_response(200)
        self.send_header("Content-Type", "application/x-ndjson")
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        t_end = None if seconds is None else time.monotonic() + seconds
        next_status = 0.0
        try:
            while not self.server.closing.is_set():
                reply = core.call("watch", since=since)
                if not reply.get("ok"):
                    self._line({"type": "end", "reason": reply.get("error")})
                    return
                for e in reply["events"]:
                    self._line(dict(e, type="event"))
                since = reply["seq"]
                now = time.monotonic()
                if now >= next_status:
                    self._line(dict(reply["status"], type="status"))
                    next_status = now + every
                if t_end is not None and now >= t_end:
                    self._line({"type": "end", "reason": "time"})
                    return
                # events are picked up several times a second; the status
                # line keeps its own, slower beat
                time.sleep(min(every, 0.2))
            self._line({"type": "end", "reason": "stopped"})
        except (BrokenPipeError, ConnectionResetError, OSError):
            return                                    # the client left

    def _line(self, obj):
        self.wfile.write((json.dumps(obj) + "\n").encode("utf-8"))
        self.wfile.flush()

    # ----- POST -----
    def do_POST(self):                                   # noqa: N802
        actor = self._authorised()
        if actor is None:
            return
        path = urlsplit(self.path).path.rstrip("/")
        op = POSTS.get(path)
        if op is None:
            return self._fail(404, "not_found", "no such path")
        try:
            n = int(self.headers.get("Content-Length") or 0)
        except ValueError:
            n = -1
        if n < 0 or n > MAX_BODY:
            return self._fail(400, "bad_request", "body too large or unsized")
        try:
            raw = self.rfile.read(n) if n else b""
        except OSError:
            return                 # the body never arrived (socket timeout)
        if len(raw) < n:
            return self._fail(400, "bad_request", "the body stopped short "
                              "of its Content-Length")
        try:
            body = json.loads(raw.decode("utf-8")) if raw.strip() else {}
        except (ValueError, UnicodeDecodeError, RecursionError):
            # RecursionError: JSON nested deeper than the parser will go
            return self._fail(400, "bad_json", "the body is not JSON")
        if not isinstance(body, dict):
            return self._fail(400, "bad_json", "the body is a JSON object")
        # who is asking is the credential. A body may not claim otherwise.
        if body.get("actor") == "human" and actor != "human":
            return self._fail(
                403, "not_a_person",
                "this request carries the session token, which is the "
                "agent's; acting as the person takes the person's credential "
                "(`lighteater handback`, or --as human, from a terminal)")
        core = self.server.core
        if op == "set":
            if "id" not in body or "value" not in body:
                return self._fail(400, "bad_request", "set needs id and value")
            reply = core.call("set", id=body["id"], value=body["value"],
                              glide_seconds=body.get("glide", 0.0), actor=actor)
        elif op == "do":
            reply = core.call("do", command=body.get("command"), actor=actor)
        elif op == "mode":
            reply = core.call("mode", name=body.get("name"), actor=actor)
        elif op == "look":
            reply = core.call("look", name=body.get("name"), actor=actor)
        elif op == "cue":
            cues = body.get("cues")
            if isinstance(cues, list) and body.get("title"):
                cues = {"title": body["title"], "cues": cues}
            reply = core.call("cue", cues=cues,
                              action=body.get("action", "play"), actor=actor)
        elif op == "handback":
            # the person's verb: with the session token it is the agent
            # asking, and the core refuses it
            reply = core.call("handback", actor=actor)
        else:
            reply = core.call("stop")
        self._reply(reply)


class ControlServer:
    """Serves one ControlCore on 127.0.0.1 with a bearer token.

        server = ControlServer(core).start()
        ...
        server.close()

    `start` binds an ephemeral port (or `port`), writes the session file and
    serves on a daemon thread. There is no host argument: it is loopback.
    `token` is the session's (the agent's); `person_token` is the person's.
    """

    def __init__(self, core, port=0, token=None, runtime_dir=None, info=None,
                 person_token=None):
        self.core = core
        self._port_wanted = int(port)
        self.token = token or _session.new_token()
        self.person_token = person_token or _session.new_token()
        self._runtime_dir = runtime_dir
        self._info = dict(info or {})
        self._httpd = None
        self._thread = None
        self.session_file = None

    @property
    def port(self):
        return self._httpd.server_port if self._httpd is not None else None

    @property
    def address(self):
        return LOOPBACK

    @property
    def url(self):
        return "http://%s:%d" % (LOOPBACK, self.port)

    def start(self):
        httpd = ThreadingHTTPServer((LOOPBACK, self._port_wanted), _Handler)
        httpd.daemon_threads = True
        httpd.core = self.core
        httpd.token = self.token
        httpd.person_token = self.person_token
        httpd.closing = threading.Event()
        self._httpd = httpd
        self._thread = threading.Thread(target=httpd.serve_forever,
                                        name="lighteater-control", daemon=True)
        self._thread.start()
        try:
            self.session_file = _session.write(
                self.port, self.token, runtime_dir=self._runtime_dir,
                info=self._info, person_token=self.person_token)
        except OSError:
            # no session file means no client can find the token: a server
            # nobody can reach is not left listening
            self.close()
            raise
        return self

    def close(self):
        if self.session_file is not None:
            _session.remove(self.session_file)
            self.session_file = None
        if self._httpd is not None:
            self._httpd.closing.set()
            self._httpd.shutdown()
            self._httpd.server_close()
            self._httpd = None
        if self._thread is not None:
            self._thread.join(5)
            self._thread = None

    def __enter__(self):
        return self.start()

    def __exit__(self, *exc):
        self.close()
