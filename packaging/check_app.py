#!/usr/bin/env python3
"""Check a built LightEater app the way a person and an agent would use it.

    python packaging/check_app.py dist/LightEater.app      (macOS)
    python packaging/check_app.py dist/LightEater          (Windows, Linux)
    python packaging/check_app.py LightEater-x86_64.AppImage

It never opens a window, a camera or a microphone: every run is headless on
the built-in synthetic picture, and the camera and microphone are switched
off outright for the check (``LIGHTEATER_ALLOW_CAMERA=0``,
``LIGHTEATER_ALLOW_MIC=0``). The user data and runtime folders are
temporary ones, so a person's real looks are never touched.

What it proves about the built app:

1. ``LightEater --smoke`` draws a few frames of every mode and exits 0.
2. ``lighteater-cli --smoke`` and ``doctor`` do the same with a console.
3. A headless session started from the installed command answers every
   verb an agent uses: sessions, status, describe, get, set, look, mode,
   snap, stop.
4. Circuit Bender's worker starts as a worker, not as a second instrument.
5. A look saved by the person lands in the per-user data folder, beside
   the autosaved state.
6. The person-matte model is read from inside the app (when it ships one).
7. On Windows, ``lighteater`` typed in a terminal with the installer's
   PATH folder runs the console program and prints its answer.
8. On macOS, Info.plist's LSMinimumSystemVersion is at least the newest
   minimum any binary in the bundle asks for.
9. On Linux, the folder carries no C++ runtime (libstdc++, libgcc_s):
   the host's Mesa drivers need the host's own.
10. The control page ships and is served: Stage is the skin it opens on,
    and a one-time link signs a client in to it.
11. The recipes and the agent guide ship beside the package.
12. Hands can start from the hand model inside the app, with nothing
    downloaded (when the app ships the person extra).

It never opens a browser: the page is fetched over loopback by this
script.

Standard library only. Exit status 0 when everything held.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request

PNG = b"\x89PNG\r\n\x1a\n"


def programs(target):
    """(app, cli) command lists for a built folder, a .app or an AppImage."""
    target = os.path.abspath(target)
    if target.endswith(".AppImage"):
        # FUSE is not there on every CI box: unpack-and-run needs none
        base = [target, "--appimage-extract-and-run"]
        return base, base
    if target.endswith(".app"):
        folder = os.path.join(target, "Contents", "MacOS")
    else:
        folder = target
    exe = ".exe" if os.name == "nt" else ""
    return ([os.path.join(folder, "LightEater" + exe)],
            [os.path.join(folder, "lighteater-cli" + exe)])


# ----- macOS: the oldest system every binary in the bundle opens on -----

_LC_BUILD_VERSION = 0x32
_LC_VERSION_MIN_MACOSX = 0x24
_PLATFORM_MACOS = 1


def _version(v):
    """A Mach-O packed version (xxxx.yy.zz) as (major, minor)."""
    return (v >> 16, (v >> 8) & 0xFF)


def _thin_min_macos(data, start):
    """The macOS minimum one Mach-O slice at `start` asks for, or None."""
    import struct
    head = data[start:start + 4]
    if head == b"\xcf\xfa\xed\xfe":
        end, size = "<", 32                         # 64-bit, little-endian
    elif head == b"\xce\xfa\xed\xfe":
        end, size = "<", 28
    elif head == b"\xfe\xed\xfa\xcf":
        end, size = ">", 32
    elif head == b"\xfe\xed\xfa\xce":
        end, size = ">", 28
    else:
        return None
    ncmds = struct.unpack_from(end + "I", data, start + 16)[0]
    at = start + size
    best = None
    for _ in range(ncmds):
        if at + 8 > len(data):
            break
        cmd, cmdsize = struct.unpack_from(end + "2I", data, at)
        found = None
        if cmd == _LC_BUILD_VERSION and at + 16 <= len(data):
            platform, minos = struct.unpack_from(end + "2I", data, at + 8)
            if platform == _PLATFORM_MACOS:
                found = _version(minos)
        elif cmd == _LC_VERSION_MIN_MACOSX and at + 12 <= len(data):
            found = _version(struct.unpack_from(end + "I", data, at + 8)[0])
        if found and (best is None or found > best):
            best = found
        if cmdsize < 8:
            break
        at += cmdsize
    return best


def macho_min_macos(path):
    """``(major, minor)``: the newest macOS minimum among the slices of the
    Mach-O file at `path`, or None when it is not Mach-O or names none."""
    import struct
    try:
        with open(path, "rb") as f:
            magic = f.read(8)
            if len(magic) < 8 or magic[:4] not in (
                    b"\xcf\xfa\xed\xfe", b"\xce\xfa\xed\xfe",
                    b"\xfe\xed\xfa\xcf", b"\xfe\xed\xfa\xce",
                    b"\xca\xfe\xba\xbe", b"\xca\xfe\xba\xbf"):
                return None
            f.seek(0)
            data = f.read()
    except OSError:
        return None
    if data[:4] in (b"\xca\xfe\xba\xbe", b"\xca\xfe\xba\xbf"):
        wide = data[3] == 0xBF
        nfat = struct.unpack_from(">I", data, 4)[0]
        if not 0 < nfat <= 16:                      # a Java class file
            return None
        best = None
        for i in range(nfat):
            if wide:
                offset = struct.unpack_from(">Q", data, 8 + i * 32 + 8)[0]
            else:
                offset = struct.unpack_from(">I", data, 8 + i * 20 + 8)[0]
            found = _thin_min_macos(data, offset)
            if found and (best is None or found > best):
                best = found
        return best
    return _thin_min_macos(data, 0)


def bundle_min_macos(root):
    """``((major, minor), path)`` for the binary under `root` that needs
    the newest macOS, or ``(None, None)`` when none names one."""
    worst, where = None, None
    for dirpath, _dirs, files in os.walk(root):
        for name in files:
            path = os.path.join(dirpath, name)
            if os.path.islink(path):
                continue
            found = macho_min_macos(path)
            if found and (worst is None or found > worst):
                worst, where = found, path
    return worst, where


# ----- Linux: what the host must bring -----

HOST_LIBS = ("libstdc++.so", "libgcc_s.so")


def said_about(text, word, last=20):
    """The session's last `last` lines that mention `word` (any case)."""
    lines = [ln.strip() for ln in (text or "").splitlines()
             if word.lower() in ln.lower()]
    return lines[-last:]


def carried_host_libs(root):
    """The libraries under `root` that should be the host's, relative to
    it (packaging/LightEater.spec says why)."""
    out = []
    for dirpath, _dirs, files in os.walk(root):
        for name in files:
            if name.startswith(HOST_LIBS):
                out.append(os.path.relpath(os.path.join(dirpath, name), root))
    return sorted(out)


# what Windows tries, in order, for a command typed with no ending
PATHEXT = (".COM", ".EXE", ".BAT", ".CMD")


def windows_command(folder, name="lighteater", pathext=PATHEXT):
    """The file in `folder` that Windows runs for `name` typed at a prompt:
    it ignores case and tries each ending in `pathext` in order. None when
    nothing there answers."""
    try:
        have = {f.lower(): f for f in os.listdir(folder)}
    except OSError:
        return None
    for ext in pathext:
        hit = have.get((name + ext).lower())
        if hit:
            return hit
    return None


class Check:
    def __init__(self, target):
        self.target = os.path.abspath(target)
        self.app, self.cli = programs(target)
        self.tmp = tempfile.mkdtemp(prefix="lighteater-check-")
        self.home = os.path.join(self.tmp, "home")
        self.env = dict(os.environ)
        self.env.update(
            LIGHTEATER_HOME=self.home,
            LIGHTEATER_RUNTIME=os.path.join(self.tmp, "run"),
            LIGHTEATER_ALLOW_CAMERA="0", LIGHTEATER_ALLOW_MIC="0")
        self.env.pop("LIGHTEATER_SESSION", None)
        self.rows = []
        self.session = None
        self.explain = []       # subjects of failed session checks

    def note(self, name, ok, detail=""):
        self.rows.append({"check": name, "ok": bool(ok), "detail": str(detail)})
        print("%s  %-34s %s" % ("ok  " if ok else "FAIL", name, detail),
              flush=True)
        return ok

    def run(self, cmd, timeout=300, person=False):
        env = dict(self.env)
        if person:
            env["LIGHTEATER_AS_PERSON"] = "1"
        return subprocess.run(cmd, env=env, capture_output=True, text=True,
                              timeout=timeout, stdin=subprocess.DEVNULL)

    def verb(self, *words, **kw):
        """Run a client verb with --json; returns (exit status, reply)."""
        done = self.run(self.cli + list(words) + ["--json"], timeout=60, **kw)
        try:
            return done.returncode, json.loads(done.stdout.strip() or "{}")
        except ValueError:
            return done.returncode, {"raw": done.stdout, "err": done.stderr}

    # ----- 1 and 2: the smoke runs -----
    def smoke(self):
        done = self.run(self.app + ["--smoke"])
        log = os.path.join(self.home, "lighteater.log")
        said = done.stdout.strip() or (open(log, encoding="utf-8").read().strip()
                                       if os.path.isfile(log) else "")
        self.note("app --smoke", done.returncode == 0,
                  said.splitlines()[-1] if said else "exit %d" % done.returncode)
        if done.returncode != 0:
            print(done.stdout, done.stderr, said, sep="\n")

        done = self.run(self.cli + ["--smoke", "--json"])
        try:
            body = json.loads(done.stdout.strip().splitlines()[-1])
        except (ValueError, IndexError):
            body = {"ok": False, "modes": []}
        drew = [m["mode"] for m in body.get("modes", []) if m.get("ok")]
        self.note("cli --smoke", done.returncode == 0 and body.get("ok"),
                  "drew: " + ", ".join(drew))
        if not body.get("ok"):
            print(done.stdout, done.stderr, sep="\n")

        code, body = self.verb("doctor")
        failed = [c["check"] for c in body.get("checks", [])
                  if c.get("required") and not c.get("ok")]
        gl = next((c["detail"] for c in body.get("checks", [])
                   if c["check"] == "gl context"), "?")
        self.note("cli doctor", code == 0 and not failed,
                  "missing: %s" % failed if failed else "graphics: %s" % gl)
        person = next((c for c in body.get("checks", [])
                       if c["check"] == "mediapipe"), None)
        if person is not None:
            self.note("person matte packaged", True, person["detail"])

    # ----- 3 to 5: a session driven through the command -----
    def start(self, mode="dithergirl"):
        self.session = subprocess.Popen(
            self.cli + ["run", "--headless", "--source", "synthetic", "--mode",
                        mode, "--res", "640x360", "--json"],
            env=self.env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            stdin=subprocess.DEVNULL, text=True)
        line = self.session.stdout.readline()
        try:
            info = json.loads(line)
        except ValueError:
            info = {}
        self.note("headless session starts", "port" in info,
                  "pid %s, port %s" % (info.get("pid"), info.get("port"))
                  if info else line.strip())
        return bool(info)

    def wait_for(self, what, test, timeout=30.0):
        end = time.time() + timeout
        last = None
        while time.time() < end:
            code, last = self.verb("status")
            if code == 0 and test(last):
                return True, last
            time.sleep(0.5)
        return False, last

    def drive(self):
        ok, st = self.wait_for("frames", lambda s: s.get("frame", 0) > 5)
        self.note("status", ok, st.get("message", st))

        code, body = self.verb("sessions")
        self.note("sessions", code == 0 and len(body.get("sessions", [])) == 1,
                  "%d running" % len(body.get("sessions", [])))

        code, body = self.verb("describe")
        modes = list(body.get("modes", {}))
        self.note("describe", code == 0 and len(modes) >= 4,
                  "modes: " + ", ".join(modes))
        looks = [l["name"] for l in
                 body.get("modes", {}).get("dithergirl", {}).get("looks", [])]

        code, body = self.verb("get", "signal.chroma")
        before = body.get("value")
        code, body = self.verb("set", "signal.chroma", "14")
        code2, after = self.verb("get", "signal.chroma")
        self.note("set and get", code == 0 and after.get("value") == 14.0,
                  "signal.chroma %s -> %s (%s)" % (before, after.get("value"),
                                                   body.get("result")))

        if len(looks) > 1:
            code, body = self.verb("look", looks[1])
            self.note("look", code == 0, body.get("message", body))

        snap = os.path.join(self.tmp, "snap.png")
        done = self.run(self.cli + ["snap", snap], timeout=60)
        head = open(snap, "rb").read(8) if os.path.isfile(snap) else b""
        size = os.path.getsize(snap) if os.path.isfile(snap) else 0
        self.note("snap", done.returncode == 0 and head == PNG and size > 2000,
                  "%d bytes of PNG" % size)

        # the person saves a look: the panel is where saving happens, and
        # saving is the person's to do, so both carry the person's credential
        self.verb("set", "global.overlay", "panel", "--as", "human",
                  person=True)
        code, body = self.verb("do", "preset.save", "--as", "human",
                               person=True)
        presets = os.path.join(self.home, "presets.json")
        saved = []
        end = time.time() + 15
        while time.time() < end and not saved:
            try:
                with open(presets, encoding="utf-8") as f:
                    store = json.load(f)
                saved = [name for m in store.get("modes", {}).values()
                         for name in m.get("looks", {})]
            except (OSError, ValueError):
                pass
            time.sleep(0.3)
        self.note("a saved look is in the user folder", bool(saved),
                  "%s in %s" % (", ".join(saved) or "nothing", presets))
        self.note("state is autosaved there too",
                  os.path.isfile(os.path.join(self.home, "state.json")),
                  os.path.join(self.home, "state.json"))
        code, body = self.verb("do", "preset.save")
        self.note("an agent cannot save a look", code == 1,
                  body.get("reason", body.get("message", body)))

        # the person's writes above took the controls; they hand back, as
        # the rule says, before the agent moves again
        code, body = self.verb("handback", person=True)
        ok, st = self.wait_for("handback", lambda s: s.get("pilot") == "agent",
                               timeout=10.0)
        self.note("the person hands back", code == 0 and ok,
                  "pilot: %s" % st.get("pilot"))

        # Circuit Bender bends in a spawned worker: the frozen program is
        # started a second time and must become the worker, not an app
        code, body = self.verb("mode", "bender")
        if code != 0:
            print("mode bender:", body)
        ok, st = self.wait_for("bender", lambda s: s.get("mode") == "bender")
        time.sleep(4.0)
        code, body = self.verb("sessions")
        code2, st = self.verb("status")
        self.note("bender runs, one instrument",
                  ok and len(body.get("sessions", [])) == 1
                  and st.get("mode") == "bender" and st.get("fps", 0) > 1,
                  "%s, %d session(s)" % (st.get("message", st),
                                         len(body.get("sessions", []))))

    # ----- 10 to 12: the page, the docs, Hands -----
    def page(self):
        """Stage is the chosen skin, and the running instrument serves it to
        a client that signed in with a one-time link."""
        code, body = self.verb("gui", "--list")
        names = [k.get("name") for k in body.get("skins", [])]
        self.note("control page ships", code == 0 and "stage" in names
                  and body.get("current") == "stage",
                  "skins: %s; opens on %s" % (", ".join(names),
                                              body.get("current")))
        code, body = self.verb("gui", "--print-url", person=True)
        url = body.get("url", "")
        got, cookie = None, None

        class _Stay(urllib.request.HTTPRedirectHandler):
            def redirect_request(self, *a, **k):
                return None
        try:
            urllib.request.build_opener(_Stay).open(url, timeout=10)
        except urllib.error.HTTPError as e:
            if e.code == 303:
                cookie = (e.headers.get("Set-Cookie") or "").split(";")[0]
        except (OSError, ValueError):
            pass
        if cookie:
            base = url.split("/gui/")[0]
            req = urllib.request.Request(base + "/gui/skins/stage/",
                                         headers={"Cookie": cookie})
            try:
                with urllib.request.urlopen(req, timeout=10) as r:
                    got = r.read().decode("utf-8", "replace")
            except (OSError, ValueError):
                got = None
        self.note("Stage is served", bool(got) and "stage.js" in got,
                  "%d bytes of page" % len(got or ""))

    def docs(self):
        code, body = self.verb("recipes")
        n = len(body.get("recipes", []))
        self.note("recipes ship", code == 0 and n > 0, "%d recipes" % n)
        done = self.run(self.cli + ["guide", "--path"], timeout=60)
        self.note("agent guide ships", done.returncode == 0,
                  done.stdout.strip() or done.stderr.strip())

    def hands(self):
        """Hands from the model inside the app: `hands-model --check` says
        ready, and switching Hands on in a running session is taken, with
        nothing fetched into the user folder."""
        code, body = self.verb("doctor")
        has = any(c["check"] == "mediapipe" and c["ok"]
                  for c in body.get("checks", []))
        if not has:
            self.note("hands", True, "not packaged (optional)")
            return
        done = self.run(self.cli + ["hands-model", "--check"], timeout=60)
        self.note("hand model ships", done.returncode == 0,
                  done.stdout.strip() or done.stderr.strip())
        code, st = self.verb("status")
        hands = st.get("hands", {})
        code, body = self.verb("set", "global.hands", "true", "--as", "human",
                               person=True)
        ok, st = self.wait_for("hands", lambda s: s.get("hands", {}).get("on"),
                               timeout=10.0)
        time.sleep(2.0)
        code2, st = self.verb("status")
        fetched = os.path.isdir(os.path.join(self.home, "models"))
        started = self.note("Hands starts in the app",
                            code == 0 and ok and hands.get("ready")
                            and st.get("hands", {}).get("on") and not fetched,
                            "ready %s, on %s, fps %s%s" % (
                                hands.get("ready"), st.get("hands", {}).get("on"),
                                st.get("fps"), ", downloaded a model" if fetched else ""))
        if not started:
            self.explain.append("hands")
            # say why: the reply to the switch and what status gives as the reason
            print("      hands set: %s" % json.dumps(body)[:400])
            print("      hands now: %s" % json.dumps(st.get("hands", {}))[:400])
            for name in sorted(os.listdir(self.home)):
                if name.endswith(".log"):
                    with open(os.path.join(self.home, name), encoding="utf-8",
                              errors="replace") as fh:
                        tail = fh.read().splitlines()[-25:]
                    print("      %s:\n        %s" % (name, "\n        ".join(tail)))
        self.verb("set", "global.hands", "false", "--as", "human",
                  person=True)
        self.verb("handback", person=True)

    def stop(self):
        if self.session is None:
            return
        code, body = self.verb("stop")
        try:
            rc = self.session.wait(timeout=30)
        except subprocess.TimeoutExpired:
            rc = None
        self.note("stop ends the session", code == 0 and rc == 0,
                  "exit %s" % rc)
        if rc is not None and self.explain:
            said = self.session.stdout.read()
            for word in self.explain:
                for line in said_about(said, word):
                    print("      the session said: %s" % line)
        self.kill()

    def kill(self):
        if self.session is not None and self.session.poll() is None:
            self.session.kill()
            self.session.wait(timeout=10)
        self.session = None

    # ----- 9: Linux, the C++ runtime is the host's -----
    def linux_host_libs(self):
        if not sys.platform.startswith("linux") \
                or not os.path.isdir(self.target):
            return
        carried = carried_host_libs(self.target)
        self.note("C++ runtime left to the host", not carried,
                  ", ".join(carried) or "none carried")

    # ----- 8: macOS, the system the bundle says it opens on -----
    def macos_minimum(self):
        """Info.plist's LSMinimumSystemVersion is at least what every
        binary inside asks for: below that, the Finder opens the app on a
        system where a library then fails to load."""
        if not self.target.endswith(".app"):
            return
        import plistlib
        with open(os.path.join(self.target, "Contents", "Info.plist"),
                  "rb") as f:
            said = plistlib.load(f).get("LSMinimumSystemVersion", "0")
        said_v = tuple(int(x) for x in str(said).split(".")[:2])
        worst, where = bundle_min_macos(self.target)
        self.note("Info.plist covers every binary",
                  worst is None or said_v >= worst,
                  "says %s; %s needs %s" % (
                      said, os.path.relpath(where, self.target) if where
                      else "nothing",
                      ".".join(map(str, worst)) if worst else "-"))

    # ----- 7: Windows, `lighteater` typed in a terminal -----
    def windows_path(self):
        """The folder the installer puts on the PATH answers `lighteater`
        with the console program: the windowed app would print nothing."""
        if os.name != "nt" or not os.path.isdir(self.target):
            return
        folder = os.path.join(self.target, "bin")
        found = windows_command(folder)
        self.note("bin answers `lighteater`", found == "lighteater.cmd",
                  "%s in %s" % (found, folder))
        env = dict(self.env, PATH=folder + os.pathsep + self.env.get("PATH", ""))
        done = subprocess.run(["cmd", "/d", "/c", "lighteater", "sessions",
                               "--json"], env=env, cwd=self.tmp,
                              capture_output=True, text=True, timeout=60,
                              stdin=subprocess.DEVNULL)
        try:
            body = json.loads(done.stdout.strip().splitlines()[-1])
        except (ValueError, IndexError):
            body = {}
        self.note("`lighteater` prints in the terminal",
                  done.returncode == 0 and "sessions" in body,
                  "exit %d, %d bytes out" % (done.returncode, len(done.stdout)))

    def person_matte(self):
        """The person matte from inside the app: mediapipe loads and reads
        the model that ships in the app, with nothing downloaded."""
        code, body = self.verb("doctor")
        has = any(c["check"] == "mediapipe" and c["ok"]
                  for c in body.get("checks", []))
        if not has:
            self.note("person matte", True, "not packaged (optional)")
            return
        done = self.run(self.cli + ["run", "--headless", "--source",
                                    "synthetic", "--mode", "particles",
                                    "--matte", "person", "--frames", "6",
                                    "--res", "640x360", "--no-control"],
                        timeout=180)
        fetched = os.path.isdir(os.path.join(self.home, "models"))
        said = (done.stdout + done.stderr).strip()
        bad = "unavailable" in said or "Traceback" in said
        self.note("person matte runs from the app's own model",
                  done.returncode == 0 and not bad and not fetched,
                  "exit %d%s" % (done.returncode,
                                 ", downloaded a model" if fetched else ""))
        if done.returncode != 0 or bad:
            print(said)

    def main(self):
        try:
            self.smoke()
            self.docs()
            if self.start():
                self.page()
                self.hands()
                self.drive()
            self.stop()
            self.windows_path()
            self.macos_minimum()
            self.linux_host_libs()
            self.person_matte()
        finally:
            self.kill()
        ok = all(r["ok"] for r in self.rows)
        print("check: %s (%d of %d)" % (
            "the built app works" if ok else "FAILED",
            sum(r["ok"] for r in self.rows), len(self.rows)))
        return 0 if ok else 1


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    sys.exit(Check(sys.argv[1]).main())
