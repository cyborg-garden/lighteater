"""Shared test helpers — today, the perf-budget machinery.

A perf test has one job: fail when the code gets slower, and only then. The
suite's budgets were absolute milliseconds, which fails that on both sides —
they encode the development machine's speed, and they fire when the box is
merely busy. `test_ordered_dither_720p_within_budget` failed under machine
load on a laptop it passes on when idle, which teaches the reader to re-run
the suite until it is green: the worst thing a test can teach.

The fix is to stop measuring milliseconds and start measuring RATIOS. Every
budget here is a multiple of `reference_ms()` — a fixed, dtouch-free numpy
workload timed in the same process, moments before, on the same cores. A
faster machine speeds up both sides; a busy machine slows down both sides;
an algorithmic regression moves only one of them, which is the whole point.

Two more things keep it honest:

- **best-of-N, not mean-of-N.** A mean is a measure of the machine's spare
  capacity as much as of the code. The minimum over enough runs is the cost
  when nothing else got in the way, which is the number a budget is about.
- **a documented margin.** Budgets are set at 2x the measured ratio, so a 2x
  blowup fails and ordinary scheduling noise does not. The ratios themselves
  are recorded next to each budget, so a drift is visible in the diff rather
  than hidden inside a round number.
"""
import os
import platform
import re
import sys
import time

import numpy as np
import pytest

# Runs to take the minimum over. Enough that at least one lands in a quiet
# slot on a loaded box; cheap enough that the whole perf set stays under a
# second (the workloads are single-digit ms).
PERF_RUNS = 15

# Every budget in the suite is `MARGIN x the ratio measured on a quiet
# machine`. 2.0 is deliberate: the regressions worth catching here are
# algorithmic (the ASCII renderer's rejected per-cell putText path was 17x),
# and nothing this side of 2x is distinguishable from a scheduler.
#
# Checked against a real load rather than argued. With the box TWICE
# oversubscribed (load average 46 on 14 cores), the measured ratios moved:
#
#   ascii 720p/45    2.10x ->  2.08x     rock stable
#   HUD draw         0.73x ->  0.86x
#   ordered dither  16.40x -> 21.24x
#   flocking 200k   12.30x -> 48.83x     see test_flock.py
#
# The first three stayed inside a x2 budget, while the absolute 12 ms budget
# this replaced measured 15.1 ms and failed. Flocking did not, and that is a
# real property rather than a tuning problem: it scatters into a spatial grid,
# so it is bound by memory LATENCY where the reference is bound by bandwidth,
# and the two do not slow down together. It passes an explicit wider margin
# and says why — which is the point of making the margin a parameter instead
# of quietly raising the default for everyone.
PERF_MARGIN = 2.0

_REF_SHAPE = (720, 1280, 3)


def best_ms(fn, runs=PERF_RUNS):
    """Minimum wall-clock ms over *runs* calls. Warm the caches yourself."""
    best = np.inf
    for _ in range(runs):
        t0 = time.perf_counter()
        fn()
        best = min(best, time.perf_counter() - t0)
    return best * 1000.0


def reference_ms(runs=PERF_RUNS):
    """Cost of a fixed float32 pass over a 720p RGB plane, in ms.

    Deliberately memory-bandwidth-bound and deliberately nothing to do with
    dtouch: it is the unit every perf budget in the suite is denominated in,
    so it must move with the machine and never with the code under test.
    """
    a = np.full(_REF_SHAPE, 0.5, np.float32)
    out = np.empty_like(a)

    def _pass():
        np.multiply(a, np.float32(1.7), out=out)
        np.add(out, np.float32(0.3), out=out)

    _pass()                                   # warm
    return best_ms(_pass, runs)


def skip_if_contended():
    """Skip when the machine is oversubscribed — for latency-bound work only.

    A ratio budget already absorbs a busy box for anything bandwidth-bound.
    It does not for a kernel dominated by memory LATENCY: flocking's ratio to
    the reference went 12.3x -> 76.2x as the load average passed 45 on 14
    cores, because cache-miss cost explodes under contention while the
    reference's streaming cost does not. There is no margin that both survives
    that and still means something, so the honest move is to decline to
    measure. Load average against core count is the direct question — "is
    anything else running?" — and a lagging one-minute EMA is fine here
    because it is a second line of defence, not the only one.
    """
    try:
        load = os.getloadavg()[0]
    except (OSError, AttributeError):        # not POSIX; assume quiet
        return
    cpus = os.cpu_count() or 1
    if load > cpus:
        pytest.skip("load average %.1f on %d cores: a latency-bound timing "
                    "here would measure the box, not the code" % (load, cpus))


# GL renderers that draw on the CPU: Mesa's llvmpipe and softpipe (the
# Linux and Windows CI machines), SwiftShader, Windows' own fallbacks, and
# the Mac's when it has no GPU (GitHub's macOS machines)
SOFTWARE_GL = ("llvmpipe", "softpipe", "swiftshader",
               "microsoft basic render", "gdi generic",
               "apple software renderer")


_GL_HERE = []


def gl_here():
    """Whether this computer gives a graphics context at all (asked once)."""
    if not _GL_HERE:
        from dtouch import oscompat
        _GL_HERE.append(oscompat.gl_probe()[0])
    return _GL_HERE[0]


def _for_want_of_gl(exc):
    """The GLUnavailable somewhere in `exc`'s chain, else None."""
    from dtouch.oscompat import GLUnavailable
    seen = set()
    while exc is not None and id(exc) not in seen:
        if isinstance(exc, GLUnavailable):
            return exc
        seen.add(id(exc))
        exc = exc.__cause__ or exc.__context__
    return None


def skip_for_want_of_gl(exc):
    """Skip when `exc` failed for want of a graphics context on a computer
    that has none, as every GPU test does where none can be made. Where GL
    works the same error is a real failure, and this does nothing."""
    why = _for_want_of_gl(exc)
    if why is not None and not gl_here():
        pytest.skip("no GL context available (CI): %s" % why)


@pytest.hookimpl(wrapper=True)
def pytest_runtest_setup(item):
    try:
        return (yield)
    except Exception as e:                     # noqa: BLE001
        skip_for_want_of_gl(e)
        raise


@pytest.hookimpl(wrapper=True)
def pytest_runtest_call(item):
    try:
        return (yield)
    except Exception as e:                     # noqa: BLE001
        skip_for_want_of_gl(e)
        raise


def is_software_gl(ctx):
    """Whether `ctx` draws on the CPU (SOFTWARE_GL)."""
    name = str(ctx.info.get("GL_RENDERER", "")).lower()
    return any(s in name for s in SOFTWARE_GL)


def skip_if_software_gl(ctx):
    """Skip a GPU timing on a renderer that draws on the CPU.

    The GL budgets are measured against a graphics card: on llvmpipe one
    frame of a shader costs what the processor takes to rasterise it, many
    times the card's, so the number says nothing about the shader. Every
    other test of the same code still runs there."""
    if is_software_gl(ctx):
        pytest.skip("a GPU timing on %s, which draws on the CPU: it would "
                    "measure the processor, not the shader"
                    % ctx.info.get("GL_RENDERER", ""))


def assert_gpu_matches_cpu(cpu, gpu, software, err_msg=""):
    """The GPU's uint8 frame against the CPU's: bit for bit on a graphics
    card. llvmpipe turns an 8-bit texel into a float as k * (1/255), one
    float32 step under k / 255, so a value exactly on a rounding or dither
    threshold can fall the other way: with `software`, at most 0.2% of the
    values may differ by more than one level, and the picture blurred at
    sigma 4 by under half a level on average. A wrong stage moves far more."""
    if not software:
        np.testing.assert_array_equal(cpu, gpu, err_msg=err_msg)
        return
    import cv2
    a, b = cpu.astype(np.float32), gpu.astype(np.float32)
    d = np.abs(a - b)
    assert float((d > 1).mean()) < 0.002, (err_msg, float((d > 1).mean()))
    mae = float(np.abs(cv2.GaussianBlur(a, (0, 0), 4)
                       - cv2.GaussianBlur(b, (0, 0), 4)).mean())
    assert mae < 0.5, (err_msg, mae)


def perf_budgets_skip_here():
    """Why the ratio budgets do not apply on this computer, else ''."""
    if os.environ.get("GITHUB_ACTIONS") == "true":
        return "a shared GitHub machine (%s %s)" % (sys.platform,
                                                   platform.machine())
    if not (sys.platform == "darwin" and platform.machine() == "arm64"):
        return "%s %s" % (sys.platform, platform.machine())
    return ""


def assert_within(measured_ms, ratio, reference, what, margin=PERF_MARGIN):
    """Assert *measured_ms* is inside `margin * ratio * reference` ms.

    Raise *margin* only for a workload whose RATIO is itself load-sensitive —
    a kernel dominated by memory latency rather than bandwidth does not slow
    down in step with the reference — and say so where you raise it. The
    default is the point of the whole exercise; a per-call margin is a claim
    that this workload's ratio was measured under load and found to drift.

    The ratios were measured on a quiet Mac with Apple Silicon, and they
    hold there. On GitHub's machines the reference pass and the workloads
    do not move together: on the x86 ones the reference ran in 0.25-0.55 ms
    on Windows and mosh came out at 50x it, against 5x on the Mac, and on
    the shared 3-core Mac it came out at 10.2x against a budget of 10.
    There, and on any other kind of computer, the budget skips and its
    reason gives the ratio it measured.
    """
    budget = margin * ratio * reference
    where = perf_budgets_skip_here()
    if where:
        pytest.skip(
            "%s: %.1fx the reference pass, budget %.1fx; the ratios are "
            "measured on a quiet Mac with Apple Silicon, not %s"
            % (what, measured_ms / reference, margin * ratio, where))
    assert measured_ms < budget, (
        "%s: %.2f ms = %.1fx the reference pass (%.3f ms); budget is %.1fx "
        "(%.1fx measured on a quiet machine, x%.1f margin)"
        % (what, measured_ms, measured_ms / reference, reference,
           margin * ratio, ratio, margin))


@pytest.fixture
def perf_reference():
    """The reference pass, timed fresh for EVERY perf test.

    Function-scoped on purpose, and it was session-scoped first: a reference
    measured once at the start of a run and compared against a workload timed
    two minutes later is exactly the mismatch this whole file exists to
    remove. On a box whose load was ramping through the run (average 25 -> 59)
    the stale reference made healthy code look like a regression. It costs
    ~6 ms per perf test to re-time it, which is nothing next to being wrong.
    """
    return reference_ms()


# CI runs the suite on each OS as several jobs at once: there the GL tests
# draw on the CPU and the whole suite takes hours. "k/n" runs shard k of n.
SHARD_ENV = "LIGHTEATER_TEST_SHARD"


def shard_items(items, spec):
    """(kept, dropped) for shard "k/n" of `items`: every n-th one from the
    k-th, so neighbouring tests (a slow test's parametrisations) are dealt
    out over the shards rather than heaped into one."""
    m = re.fullmatch(r"\s*(\d+)\s*/\s*(\d+)\s*", spec)
    if not m or not 1 <= int(m.group(1)) <= int(m.group(2)):
        raise ValueError("%s must be k/n with 1 <= k <= n, not %r"
                         % (SHARD_ENV, spec))
    k, n = int(m.group(1)), int(m.group(2))
    kept = [it for i, it in enumerate(items) if i % n == k - 1]
    dropped = [it for i, it in enumerate(items) if i % n != k - 1]
    return kept, dropped


def pytest_collection_modifyitems(config, items):
    spec = os.environ.get(SHARD_ENV)
    if not spec:
        return
    kept, dropped = shard_items(items, spec)
    if dropped:
        config.hook.pytest_deselected(items=dropped)
    items[:] = kept


@pytest.fixture(scope="session", autouse=True)
def _private_user_folders_for_shared_fixtures(tmp_path_factory):
    """Data and runtime folders for what runs before a test's own.

    A module-scoped fixture is set up before the per-test folders below,
    and building a mode there can read a user folder path (Chrome looks
    for the person model). Those fixtures get a folder for the whole run;
    every test still gets its own on top of it."""
    base = tmp_path_factory.mktemp("lighteater-shared")
    mp = pytest.MonkeyPatch()
    mp.setenv("LIGHTEATER_HOME", str(base / "home"))
    mp.setenv("LIGHTEATER_RUNTIME", str(base / "run"))
    yield
    mp.undo()


@pytest.fixture(autouse=True)
def _private_user_folders(tmp_path_factory, monkeypatch):
    """Every test gets its own data and runtime folders.

    The entry point resolves looks, state, recordings and session files to
    per-user folders (dtouch.paths). A test must never read or write the
    real ones, so both are pointed at a fresh temporary folder for every
    test, and the consent switches for the camera, the microphone and
    acting as the person are cleared: no test opens a device or stands in
    for the person unless it says so. Opening a browser is switched off.
    """
    base = tmp_path_factory.mktemp("lighteater")
    monkeypatch.setenv("LIGHTEATER_HOME", str(base / "home"))
    monkeypatch.setenv("LIGHTEATER_RUNTIME", str(base / "run"))
    monkeypatch.delenv("LIGHTEATER_RECORDINGS", raising=False)
    monkeypatch.delenv("LIGHTEATER_ALLOW_CAMERA", raising=False)
    monkeypatch.delenv("LIGHTEATER_ALLOW_MIC", raising=False)
    monkeypatch.delenv("LIGHTEATER_AS_PERSON", raising=False)
    # a test never opens a real browser, and neither does a process it
    # starts (which does not carry PYTEST_CURRENT_TEST)
    monkeypatch.setenv("LIGHTEATER_OPEN_BROWSER", "0")
    yield
