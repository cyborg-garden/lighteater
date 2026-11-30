"""The sand unit shared with the browser (dtouch/shaders/sand/): the two
JSON files match the exporter, read back to the live module, and carry the
fixtures the page's port is checked against."""
import json

import numpy as np

from dtouch import sand as S
from dtouch.modes import sand as SM
from dtouch.sand_looks import (FIXTURES_JSON_PATH, SAND_JSON_PATH, dumps, dumps_fixtures,
                               fixtures_payload, flux_inputs, payload)


def test_files_match_the_exporter():
    for path, text in ((SAND_JSON_PATH, dumps()), (FIXTURES_JSON_PATH, dumps_fixtures())):
        with open(path, "r", encoding="utf-8") as fh:
            assert fh.read() == text, f"{path} is stale: python -m dtouch.sand_looks"
    assert dumps() == dumps() and dumps_fixtures() == dumps_fixtures()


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
