"""Tests for the subject-agnostic matte operators (no person assumption)."""
import numpy as np

from dtouch.matte import SaliencyMatte, EdgeMatte, LumaMatte, MotionMatte, make_matte


def _frame_with_square():
    img = np.zeros((180, 320, 3), np.uint8)
    img[60:120, 130:190] = 230          # a bright square on black
    return img


def test_luma_matte_highlights_bright_region():
    m = LumaMatte().compute(_frame_with_square())
    assert m.shape == (180, 320) and m.dtype == np.float32
    assert 0.0 <= m.min() and m.max() <= 1.0
    assert m[90, 160] > 0.5 and m[10, 10] < 0.2


def test_saliency_matte_shape_range_and_structure():
    m = SaliencyMatte().compute(_frame_with_square())
    assert m.shape == (180, 320) and m.dtype == np.float32
    assert 0.0 <= m.min() and m.max() <= 1.0 + 1e-6
    # spectral-residual saliency responds to content: not a flat/constant field
    assert m.std() > 0.01
    # the square's boundary (novelty) is more salient than its uniform interior
    assert m[60, 160] > m[90, 160]


def test_edge_matte_fires_on_borders_not_interior():
    m = EdgeMatte().compute(_frame_with_square())
    assert m.shape == (180, 320)
    assert m[60, 160] > m[90, 160]      # top border brighter than flat interior


def test_motion_matte_detects_a_moving_square():
    mm = MotionMatte()
    bg = np.zeros((180, 320, 3), np.uint8)
    for _ in range(15):                 # warm up on static background
        mm.compute(bg)
    moved = bg.copy()
    moved[60:120, 130:190] = 255        # square appears -> motion
    m = mm.compute(moved)
    assert mm.warm
    assert m[90, 160] > m[10, 10]


def test_make_matte_factory():
    for kind in ["auto", "saliency", "motion", "edges", "luma"]:
        assert make_matte(kind) is not None


# ---------- the person-matte model: where it lives ----------

def test_the_model_is_never_fetched_into_the_package_folder(tmp_path,
                                                            monkeypatch):
    """A bundled copy is read where it ships. Without one the model lives
    in the user data folder, and that is where a download lands."""
    import os
    from dtouch import matte, oscompat, paths
    pkg = tmp_path / "app" / "dtouch"
    (pkg / "assets").mkdir(parents=True)
    monkeypatch.setattr(oscompat, "package_dir", lambda: str(pkg))

    want = os.path.join(paths.data_dir(), "models", matte.MODEL_NAME)
    assert matte.person_model_path() == want
    assert not want.startswith(str(pkg))

    shipped = pkg / "assets" / matte.MODEL_NAME
    shipped.write_bytes(b"model")
    assert matte.person_model_path() == str(shipped)
    fetched = []
    assert matte.ensure_person_model(fetch=lambda *a: fetched.append(a)) == \
        str(shipped)
    assert fetched == []                         # a shipped model is not fetched


def test_a_download_is_checked_before_it_is_used(tmp_path, monkeypatch):
    import hashlib
    import os
    import pytest
    from dtouch import matte
    target = tmp_path / "models" / matte.MODEL_NAME

    def good(url, part):
        assert url == matte.MODEL_URL and "/latest/" not in url
        with open(part, "wb") as f:
            f.write(b"the model")
    monkeypatch.setattr(matte, "MODEL_SHA256",
                        hashlib.sha256(b"the model").hexdigest())
    assert matte.ensure_person_model(str(target), fetch=good) == str(target)
    assert target.read_bytes() == b"the model"

    other = tmp_path / "models" / "second.tflite"

    def broken(url, part):
        with open(part, "wb") as f:
            f.write(b"half a mod")
    with pytest.raises(OSError):
        matte.ensure_person_model(str(other), fetch=broken)
    assert os.listdir(str(tmp_path / "models")) == [matte.MODEL_NAME]


def test_a_model_that_cannot_be_fetched_says_to_go_online(monkeypatch):
    import pytest
    from dtouch import matte

    class Offline:
        def __init__(self):
            raise OSError("no route to host")
    monkeypatch.setitem(matte.KINDS, "person", Offline)
    with pytest.raises(matte.MatteUnavailable) as e:
        matte.make_matte("person")
    assert "go online" in str(e.value)
