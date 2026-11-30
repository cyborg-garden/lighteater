"""Drive a skin in a real (headless) browser against a real instrument.

    uv run --with playwright python scripts/gui_check.py [--skin plain]

(once, first: ``uv run --with playwright playwright install chromium``)

It starts its own instrument with no window, no camera and no microphone
(`lighteater run --headless --source synthetic`) in temporary data and
runtime folders, signs a headless Chromium in the way `lighteater gui`
does, and then uses the page the way a person would. It checks that:

- the page loads under its Content-Security-Policy with no error, and the
  sign-in leaves a clean address and an HttpOnly, SameSite=Strict cookie;
- every mode, look, parameter and command the instrument describes is on
  the page (the plain skin's markers: data-mode, data-look, data-id,
  data-command; another skin is checked for these where it has them);
- the controls change the picture: a slider, a look, blackout and panic
  are read back from the output frame itself;
- gating, the pilot state and hand-back, record, the autopilot and stop
  all work from the page;
- a page on another local origin cannot ride the browser's cookie.

Playwright is not a dependency of the instrument, so this is a script and
not part of the test suite. It exits 0 when every check passes. Nothing it
starts is left running.
"""
import argparse
import glob
import http.server
import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Runs in the page: what the output frame looks like, in four numbers
# (mean red, green, blue, and how much it varies across the frame), read
# from /snapshot.png through a canvas.
FRAME_JS = """
async () => {
  const blob = await (await fetch('/snapshot.png?w=96', {cache: 'no-store'})).blob();
  const bmp = await createImageBitmap(blob);
  const c = document.createElement('canvas');
  c.width = bmp.width; c.height = bmp.height;
  const g = c.getContext('2d');
  g.drawImage(bmp, 0, 0);
  const d = g.getImageData(0, 0, c.width, c.height).data;
  const n = d.length / 4;
  let r = 0, gr = 0, b = 0, sum = 0, sq = 0;
  for (let i = 0; i < d.length; i += 4) {
    const v = (d[i] + d[i + 1] + d[i + 2]) / 3;
    r += d[i]; gr += d[i + 1]; b += d[i + 2]; sum += v; sq += v * v;
  }
  const mean = sum / n;
  return {mean, r: r / n, g: gr / n, b: b / n,
          spread: Math.sqrt(Math.max(sq / n - mean * mean, 0))};
}
"""

# The slider whose effect on the picture is plain to measure, per mode. A
# mode not listed here uses its first hero slider.
PICTURE_KNOB = {"particles": "particles.exposure", "physarum": "physarum.exposure",
                "dithergirl": "dithergirl.contrast", "bender": "bender.amount"}

HOSTILE = """<!doctype html><meta charset="utf-8"><title>elsewhere</title>
<img id="pic" src="http://127.0.0.1:%(port)d/snapshot.jpg?w=64">
<form id="f" method="post" action="http://127.0.0.1:%(port)d/stop" target="sink"></form>
<iframe name="sink"></iframe>
<iframe id="framed" src="http://127.0.0.1:%(port)d/gui/skins/%(skin)s/"></iframe>
<script src="hostile.js"></script>
"""

HOSTILE_JS = """
const base = 'http://127.0.0.1:%(port)d';
window.results = {};
const body = JSON.stringify({id: 'global.blackout', value: true});
const tries = {
  set_json: () => fetch(base + '/set', {method: 'POST', credentials: 'include',
      headers: {'Content-Type': 'application/json'}, body}),
  set_plain: () => fetch(base + '/set', {method: 'POST', credentials: 'include',
      mode: 'no-cors', body}),
  read_status: () => fetch(base + '/status', {credentials: 'include'}).then((r) => r.text()),
  read_blind: () => fetch(base + '/status', {credentials: 'include', mode: 'no-cors'}),
};
(async () => {
  for (const [name, go] of Object.entries(tries)) {
    try { const r = await go(); window.results[name] = String(r && r.type || r); }
    catch (e) { window.results[name] = 'blocked'; }
  }
  document.getElementById('f').submit();
  await new Promise((r) => setTimeout(r, 800));
  const pic = document.getElementById('pic');
  window.results.picture = pic.complete && pic.naturalWidth > 0 ? 'loaded' : 'blocked';
  window.done = true;
})();
"""


class Check:
    def __init__(self):
        self.passed, self.failed = [], []

    def ok(self, cond, what, detail=""):
        (self.passed if cond else self.failed).append(what)
        print("%s  %s%s" % ("ok  " if cond else "FAIL", what,
                            (" (%s)" % detail) if detail and not cond else ""),
              flush=True)
        return bool(cond)


def cli(py, env, *argv, timeout=60):
    r = subprocess.run([py, "-m", "dtouch"] + list(argv), cwd=ROOT, env=env,
                       capture_output=True, text=True, timeout=timeout)
    return r.returncode, r.stdout.strip(), r.stderr.strip()


KEYS = ("r", "g", "b", "spread")


def apart(a, b):
    """How far two sets of frame readings are from each other, against how
    much each set wanders by itself. The source moves, and a glitch look
    jumps from frame to frame, so two frames always differ; a control has
    changed the picture when, on one reading, the means at its two settings
    sit several standard errors apart (Welch's t) and a visible distance.
    Returns (distance of 0..255, t) for the reading that moved most."""
    def mean(rows, k):
        return sum(r[k] for r in rows) / len(rows)

    def var(rows, k):
        m = mean(rows, k)
        return sum((r[k] - m) ** 2 for r in rows) / max(len(rows) - 1, 1)

    rows = []
    for k in KEYS:
        d = abs(mean(a, k) - mean(b, k))
        se = (var(a, k) / len(a) + var(b, k) / len(b)) ** 0.5
        rows.append((d, d / max(se, 0.05)))
    # the strongest reading among those that moved visibly at all
    return max(rows, key=lambda r: (r[0] > 2.0, r[1]))


def wait_for(fn, timeout=20.0, every=0.2):
    end = time.time() + timeout
    while time.time() < end:
        v = fn()
        if v:
            return v
        time.sleep(every)
    return fn()


def serve_hostile(port, skin):
    """A page on another local origin that tries to use the cookie."""
    pages = {"/": ("text/html", HOSTILE % {"port": port, "skin": skin}),
             "/hostile.js": ("text/javascript", HOSTILE_JS % {"port": port})}

    class Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def do_GET(self):                                # noqa: N802
            ctype, text = pages.get(self.path, ("text/plain", ""))
            data = text.encode()
            self.send_response(200 if self.path in pages else 404)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

    httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    return httpd


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--skin", default="plain")
    ap.add_argument("--python", default=None,
                    help="the Python that runs the instrument (default: "
                         "the checkout's .venv, else this one)")
    ap.add_argument("--mode", default="physarum",
                    help="the mode the instrument boots in")
    ap.add_argument("--shots", default=None, metavar="DIR",
                    help="save screenshots of the page here")
    ap.add_argument("--quick", action="store_true",
                    help="one look per mode instead of every look")
    args = ap.parse_args()

    from playwright.sync_api import sync_playwright

    py = args.python
    if py is None:
        venv = os.path.join(ROOT, ".venv", "bin", "python")
        main_venv = os.path.join(ROOT, "..", "..", ".venv", "bin", "python")
        py = next((p for p in (venv, main_venv) if os.path.exists(p)),
                  sys.executable)
    tmp = tempfile.mkdtemp(prefix="lighteater-gui-check-")
    env = dict(os.environ,
               LIGHTEATER_HOME=os.path.join(tmp, "home"),
               LIGHTEATER_RUNTIME=os.path.join(tmp, "run"),
               LIGHTEATER_ALLOW_CAMERA="0", LIGHTEATER_ALLOW_MIC="0",
               LIGHTEATER_OPEN_BROWSER="0",
               # a rehearsal on a session this script starts itself
               LIGHTEATER_AS_PERSON="1")
    env.pop("LIGHTEATER_SESSION", None)
    check = Check()
    proc = subprocess.Popen(
        [py, "-m", "dtouch", "run", "--headless", "--source", "synthetic",
         "--mode", args.mode, "--res", "640x360", "--json"],
        cwd=ROOT, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        text=True)
    hostile = None
    try:
        line = json.loads(proc.stdout.readline())
        pid, port = str(line["pid"]), int(line["port"])
        base = "http://127.0.0.1:%d" % port
        print("instrument: pid %s on %s" % (pid, base))
        wait_for(lambda: cli(py, env, "status", "--json")[0] == 0, 90)
        code, url, err = cli(py, env, "gui", "--print-url", "--skin", args.skin)
        if not check.ok(code == 0 and "/gui/enter?n=" in url,
                        "lighteater gui --print-url gives a link", err or url):
            return 1

        with sync_playwright() as pw:
            browser = pw.chromium.launch(headless=True)
            ctx = browser.new_context(viewport={"width": 1100, "height": 900})
            page = ctx.new_page()
            problems = []
            page.on("console", lambda m: problems.append(m.text)
                    if m.type == "error" else None)
            page.on("pageerror", lambda e: problems.append(str(e)))
            page.on("response", lambda r: problems.append(
                "%d %s" % (r.status, r.url)) if r.status >= 400 else None)

            def api(path):
                return page.evaluate(
                    "async (p) => (await fetch(p, {cache: 'no-store'})).json()",
                    path)

            def status():
                return api("/status")

            def frame():
                return page.evaluate(FRAME_JS)

            def frames(n=5, gap=0.4):
                out = []
                for _ in range(n):
                    out.append(frame())
                    time.sleep(gap)
                return out

            def shot(name):
                if args.shots:
                    os.makedirs(args.shots, exist_ok=True)
                    page.screenshot(path=os.path.join(
                        args.shots, "%s-%s.png" % (args.skin, name)),
                        full_page=True)

            # ----- signing in
            page.goto(url)
            page.wait_for_selector('#link[data-link="live"]', timeout=30000)
            check.ok(page.url == "%s/gui/skins/%s/" % (base, args.skin),
                     "the sign-in ends on a clean address", page.url)
            cookies = [c for c in ctx.cookies() if c["name"].startswith("le_gui_")]
            check.ok(len(cookies) == 1 and cookies[0]["httpOnly"]
                     and cookies[0]["sameSite"] == "Strict",
                     "one cookie, HttpOnly and SameSite=Strict", cookies)
            check.ok(page.evaluate("document.cookie") == "",
                     "the page's own script cannot read the cookie")
            again = ctx.request.get(url, max_redirects=0)
            check.ok(again.status == 403, "the link does not work twice",
                     again.status)
            page.wait_for_function(
                "() => document.querySelector('#preview').naturalWidth > 0",
                timeout=20000)
            check.ok(True, "the preview shows the live picture")
            shot("start")

            # ----- the whole surface is on the page
            d = api("/describe")
            thumbs = api("/gui/shared/thumbs/index.json").get("looks", {})
            for mode_id in d["modes"]:
                page.click('[data-mode="%s"]' % mode_id)
                page.wait_for_selector(
                    '[data-mode="%s"][aria-pressed="true"]' % mode_id,
                    timeout=20000)
                wait_for(lambda: api("/describe")["active"]["mode"] == mode_id)
                page.wait_for_function(
                    "(m) => [...document.querySelectorAll('[data-id]')]"
                    ".some((n) => n.dataset.id.startsWith(m + '.'))", arg=mode_id,
                    timeout=20000)
                d = api("/describe")
                m = d["modes"][mode_id]
                want_ids = set(m["params"]) | set(d["shared"]["params"])
                # the three the plain skin draws as its own switches
                want_ids -= {"global.record", "global.blackout",
                             "global.autopilot"}
                have_ids = set(page.eval_on_selector_all(
                    "[data-id]", "(ns) => ns.map((n) => n.dataset.id)"))
                check.ok(want_ids <= have_ids,
                         "%s: every parameter has a control" % mode_id,
                         sorted(want_ids - have_ids))
                have_looks = set(page.eval_on_selector_all(
                    "[data-look]", "(ns) => ns.map((n) => n.dataset.look)"))
                check.ok({l["name"] for l in m["looks"]} <= have_looks,
                         "%s: every look has a button" % mode_id)
                have_cmds = set(page.eval_on_selector_all(
                    "[data-command]", "(ns) => ns.map((n) => n.dataset.command)"))
                want_cmds = set(m["commands"]) | set(d["shared"]["commands"])
                check.ok(want_cmds <= have_cmds,
                         "%s: every command has a button" % mode_id,
                         sorted(want_cmds - have_cmds))

                # a look changes the picture (and is what status says)
                looks = [l["name"] for l in m["looks"]]
                for name in (looks[:1] if args.quick else looks):
                    page.click('[data-look="%s"]' % name)
                    got = wait_for(lambda: status()["look"] == name, 15)
                    check.ok(got, "%s: look %s is recalled" % (mode_id, name),
                             status()["look"])
                stills = len(thumbs.get(mode_id, {}))
                shown = page.eval_on_selector_all(
                    "[data-look] img",
                    "(ns) => ns.filter((n) => n.complete && n.naturalWidth > 0).length")
                check.ok(shown == stills, "%s: %d looks show their still"
                         % (mode_id, stills), shown)

                # a slider moves the picture
                page.click('[data-look="%s"]' % m["safe_look"])
                wait_for(lambda: status()["look"] == m["safe_look"], 15)
                hero = PICTURE_KNOB.get(mode_id) or page.evaluate(
                    "() => { const n = document.querySelector("
                    "'#heroes [data-id] input[type=range]');"
                    " return n && n.closest('[data-id]').dataset.id; }")
                sel = '#heroes [data-id="%s"] input[type=range]' % hero
                if check.ok(bool(hero) and page.query_selector(sel) is not None,
                            "%s: %s is one of the main controls"
                            % (mode_id, hero)):
                    seen = []
                    for edge in ("min", "max"):
                        page.eval_on_selector(sel, """(n, edge) => {
                            n.value = n[edge];
                            n.dispatchEvent(new Event('input', {bubbles: true}));
                        }""", edge)
                        want = float(page.eval_on_selector(sel, "(n, e) => n[e]", edge))
                        wait_for(lambda: abs(api("/get?id=" + hero)["value"] - want)
                                 < 1e-6, 10)
                        time.sleep(2.0)
                        seen.append(frames(8, 0.3))
                    distance, t = apart(seen[0], seen[1])
                    check.ok(distance > 2.0 and t > 4.0,
                             "%s: %s changes the picture" % (mode_id, hero),
                             "moved %.1f of 255, %.1f standard errors"
                             % (distance, t))
                shot(mode_id)

            # ----- gating: a control that does nothing is not shown
            # (a predicate is a function: the page's policy forbids eval,
            # which is how Playwright runs a bare expression)
            row = "document.querySelector('[data-id=\"signal.chroma\"]').hidden"
            hidden, shown = "() => " + row, "() => !" + row
            page.uncheck('[data-id="signal.glitch"] input')
            page.wait_for_function(hidden, timeout=10000)
            page.check('[data-id="signal.glitch"] input')
            page.wait_for_function(shown, timeout=10000)
            check.ok(api("/get?id=signal.glitch")["value"] is True,
                     "Glitch on shows the rack's controls")
            page.uncheck('[data-id="signal.glitch"] input')
            page.wait_for_function(hidden, timeout=10000)
            check.ok(True, "Glitch off hides them again")

            # ----- a cycle
            cyc = page.evaluate(
                "() => { const n = document.querySelector('[data-id] select');"
                " return n.closest('[data-id]').dataset.id; }")
            page.select_option('[data-id="%s"] select' % cyc, index=1)
            want = d["modes"][d["active"]["mode"]]["params"].get(
                cyc, d["shared"]["params"].get(cyc))["options"][1]
            check.ok(wait_for(lambda: api("/get?id=" + cyc)["value"] == want, 10),
                     "a list control sets its option", cyc)

            # ----- who is flying
            page.wait_for_selector('#pilot[data-pilot="human"]', timeout=10000)
            code, out, _ = cli(py, dict(env, LIGHTEATER_AS_PERSON="0"),
                               "set", "global.mirror", "off")
            check.ok(code == 1 and "a person is flying" in out,
                     "after a touch on the page the agent is paused", out)
            page.click("#handback")
            page.wait_for_selector('#pilot[data-pilot="agent"]', timeout=10000)
            code, out, _ = cli(py, dict(env, LIGHTEATER_AS_PERSON="0"),
                               "set", "global.mirror", "on")
            check.ok(code == 0, "Hand back returns the controls to the agent", out)

            # ----- a mode command
            names = list(d["modes"][d["active"]["mode"]]["commands"])
            if names:
                page.eval_on_selector("#said", "(n) => { n.textContent = ''; }")
                page.click('#commands [data-command="%s"]' % names[0])
                page.wait_for_function(
                    "() => document.querySelector('#said').textContent.length > 0")
                said = page.text_content("#said")
                check.ok(said.startswith(("applied", "deferred")),
                         "a command button runs its command", said)

            # ----- record
            page.check("#record")
            check.ok(wait_for(lambda: status()["recording"], 10),
                     "Record starts a take")
            time.sleep(1.5)
            page.uncheck("#record")
            check.ok(wait_for(lambda: not status()["recording"], 10),
                     "Record again ends it")
            takes = glob.glob(os.path.join(tmp, "home", "recordings", "*.mp4"))
            check.ok(len(takes) == 1 and os.path.getsize(takes[0]) > 0,
                     "the take is a file in the recordings folder", takes)

            # ----- blackout and panic, read from the picture
            lit = frame()
            page.check("#blackout")
            wait_for(lambda: status()["blackout"], 10)
            time.sleep(0.5)
            dark = frame()
            check.ok(dark["mean"] < 1.0 and lit["mean"] > dark["mean"] + 1.0,
                     "Blackout makes the picture black",
                     "mean %.2f of 255, was %.2f" % (dark["mean"], lit["mean"]))
            time.sleep(0.6)                 # blackout holds for half a second
            page.click("#panic")
            check.ok(wait_for(lambda: not status()["blackout"], 10),
                     "Panic lifts the blackout")
            time.sleep(1.0)
            back = frame()
            check.ok(back["mean"] > 1.0, "and the picture is back",
                     "mean %.2f" % back["mean"])
            safe = d["modes"][d["active"]["mode"]]["safe_look"]
            check.ok(status()["look"] == safe, "on the safe look", status()["look"])

            # ----- the autopilot
            page.check("#autopilot")
            page.wait_for_selector('#pilot[data-pilot="auto"]', timeout=10000)
            page.uncheck("#autopilot")
            page.wait_for_function(
                "() => document.querySelector('#pilot').dataset.pilot !== 'auto'",
                timeout=10000)
            check.ok(True, "Autopilot goes on and off")
            shot("end")

            # ----- the skin switcher
            page.goto(base + "/gui/skins/")
            page.wait_for_selector('[data-skin="%s"]' % args.skin, timeout=10000)
            page.click('[data-skin="%s"]' % args.skin)
            page.wait_for_url("%s/gui/skins/%s/" % (base, args.skin))
            page.wait_for_selector('#link[data-link="live"]', timeout=30000)
            check.ok(True, "the switcher lists the skin and opens it")

            # ----- a page on another origin, in the same browser
            hostile = serve_hostile(port, args.skin)
            before = status()
            other = ctx.new_page()
            other.goto("http://127.0.0.1:%d/" % hostile.server_port)
            other.wait_for_function("() => window.done === true", timeout=20000)
            results = other.evaluate("window.results")
            time.sleep(0.5)
            after = status()
            check.ok(proc.poll() is None and not after["blackout"]
                     and after["pilot"] == before["pilot"],
                     "a page on another origin changes nothing", results)
            check.ok(results.get("read_status") == "blocked",
                     "and cannot read the instrument's state", results)
            check.ok(results.get("picture") == "blocked",
                     "and cannot show the instrument's picture", results)
            framed = other.frames[-1] if len(other.frames) > 1 else None
            in_frame = any(f.url.startswith(base + "/gui/") and
                           f.query_selector("#link") for f in other.frames[1:])
            check.ok(not in_frame, "and cannot put the page in a frame",
                     framed.url if framed else "")
            other.close()

            # ----- nothing went wrong on the way
            check.ok(not problems, "no console error, failed request or "
                     "policy violation on the page", problems[:5])

            # ----- stop
            page.click("#stop")
            page.wait_for_selector('#link[data-link="stopped"]', timeout=20000)
            check.ok(True, "Stop ends the instrument, and the page says so")
            browser.close()
        check.ok(proc.wait(30) == 0, "the instrument exited cleanly")
    finally:
        if hostile is not None:
            hostile.shutdown()
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(10)
            except subprocess.TimeoutExpired:
                proc.kill()
        shutil.rmtree(tmp, ignore_errors=True)       # its data and the take
    print("\n%d checks passed, %d failed" % (len(check.passed), len(check.failed)))
    for what in check.failed:
        print("  failed: " + what)
    return 1 if check.failed else 0


if __name__ == "__main__":
    sys.exit(main())
