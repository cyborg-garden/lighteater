"""The sand unit shared with the browser (dtouch/shaders/sand/): the two
JSON files match the exporter, read back to the live module, and carry the
fixtures the page's port is checked against."""
import json

import numpy as np

from dtouch import sand as S
from dtouch.modes import sand as SM
from dtouch.sand_looks import (FIXTURES_JSON_PATH, SAND_JSON_PATH, dumps, dumps_fixtures,
                               fixtures_payload, flux_inputs, payload)


def _close(a, b, where="fixtures"):
    """Same shape and strings, numbers within float32 noise: the fixtures run
    float32 sin and cos, whose last digit differs between systems."""
    if isinstance(a, dict):
        assert isinstance(b, dict) and a.keys() == b.keys(), where
        for k in a:
            _close(a[k], b[k], f"{where}.{k}")
    elif isinstance(a, list):
        assert isinstance(b, list) and len(a) == len(b), where
        for i, (x, y) in enumerate(zip(a, b)):
            _close(x, y, f"{where}[{i}]")
    elif isinstance(a, float) or isinstance(b, float):
        assert abs(a - b) <= 1e-5 + 1e-5 * abs(b), f"{where}: {a} vs {b}"
    else:
        assert a == b, where


def test_files_match_the_exporter():
    # the table the page ships is exact on every system
    with open(SAND_JSON_PATH, "r", encoding="utf-8") as fh:
        assert fh.read() == dumps(), f"{SAND_JSON_PATH} is stale: python -m dtouch.sand_looks"
    with open(FIXTURES_JSON_PATH, "r", encoding="utf-8") as fh:
        on_disk = json.load(fh)
    try:
        _close(on_disk, json.loads(dumps_fixtures()))
    except AssertionError as e:
        raise AssertionError(
            f"{FIXTURES_JSON_PATH} is stale ({e}): python -m dtouch.sand_looks") from None
    assert dumps() == dumps() and dumps_fixtures() == dumps_fixtures()


def test_the_fixture_check_catches_a_real_change():
    j = json.loads(dumps_fixtures())
    _close(j, json.loads(dumps_fixtures()))
    bumped = json.loads(dumps_fixtures())
    bumped["flux"]["total"] *= 1.001
    try:
        _close(j, bumped)
    except AssertionError:
        return
    raise AssertionError("a 0.1% change slipped through")


def test_tables_read_back_to_the_module():
    j = payload()
    assert j["sand"]["sand"]["grid"] == list(S.SAND["grid"])
    assert j["sand"]["sand"]["gain"] == S.SAND["gain"]
    assert [tuple(p) for p in j["sand"]["pairs"]] == list(S.PAIRS)
    assert j["sand"]["forms"] == [S.FORMS[p] for p in S.PAIRS]
    assert [(r["n"], r["k"]) for r in j["sand"]["round"]] == list(S.ROUND)
    assert j["mode"]["lookOrder"][0] == "white sand" == j["mode"]["safeLook"]
    assert j["mode"]["looks"]["dune"]["tint"] == "ochre"
    assert j["mode"]["accent"] == [240, 218, 170]
    noise = np.asarray(j["blueNoise"], np.float32) / np.float32(4096.0)
    assert np.array_equal(noise, S.blue_noise())


def test_bessel_zeros_sit_on_the_rim():
    for r in payload()["sand"]["round"]:
        assert abs(S.bessel_j(r["n"], np.array([r["zero"]]))[0]) < 1e-6
        assert 0.0 < r["peak"] <= 1.0


def test_flux_fixture_conserves_and_moves():
    f = fixtures_payload()["flux"]
    w, h = f["grid"]
    start = np.asarray(f["start"], np.float64)
    end = np.asarray(f["end"], np.float64)
    assert abs(end.sum() - start.sum()) < 1e-3 * start.sum()
    assert np.abs(end - start).max() > 1e-3
    d = flux_inputs(w, h)[0]
    assert np.array_equal(d.ravel(), start.astype(np.float32))


def test_fixtures_cover_the_rules():
    fx = fixtures_payload()
    assert {g for *_, g, _cw, _ch in fx["canvasSize"]} >= {1.0, 8.0}
    assert len({r for r in fx["runs"]["ladder"]["rung"]}) >= 3
    assert any(0.0 < o[2] < 1.0 for o in fx["runs"]["fade"]["out"])
    pos = fx["runs"]["pitch"]["pos"]
    assert min(pos) < 0.3 and max(pos) > 0.7
    assert json.loads(json.dumps(fx)) == fx
