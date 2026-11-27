"""Camera-free frame sources (dtouch.framesource)."""
import cv2
import numpy as np
import pytest

from dtouch.framesource import FileSource, SyntheticSource, make_source


def test_the_synthetic_picture_moves_and_repeats_exactly():
    a, b = SyntheticSource((320, 180)), SyntheticSource((320, 180))
    frames = [a.read()[1] for _ in range(5)]
    again = [b.read()[1] for _ in range(5)]
    for f, g in zip(frames, again):
        assert f.shape == (180, 320, 3) and f.dtype == np.uint8
        assert np.array_equal(f, g)                 # the same every run
    assert not np.array_equal(frames[0], frames[4])  # and it moves
    assert 20 < frames[0].mean() < 200 and frames[0].std() > 10


def test_a_still_image_is_held(tmp_path):
    p = str(tmp_path / "s.png")
    img = np.full((40, 60, 3), (10, 120, 240), np.uint8)
    cv2.imwrite(p, img)
    src = make_source(p)
    assert isinstance(src, FileSource) and src.name == "s.png"
    for _ in range(3):
        ok, f = src.read()
        assert ok and np.array_equal(f, img)
    src.release()


def test_a_video_file_loops(tmp_path):
    p = str(tmp_path / "v.avi")
    wr = cv2.VideoWriter(p, cv2.VideoWriter_fourcc(*"MJPG"), 10, (64, 48))
    if not wr.isOpened():
        pytest.skip("this OpenCV build cannot write a test video")
    for i in range(4):
        wr.write(np.full((48, 64, 3), 40 + 50 * i, np.uint8))
    wr.release()
    src = FileSource(p)
    means = []
    for _ in range(10):
        ok, f = src.read()
        assert ok and f.shape == (48, 64, 3)
        means.append(round(float(f.mean()) / 50))
    src.release()
    assert means[:4] == means[4:8]                   # it came round again
    assert len(set(means[:4])) == 4


def test_a_missing_or_unreadable_file_says_so(tmp_path):
    with pytest.raises(FileNotFoundError):
        make_source(str(tmp_path / "nope.mp4"))
    bad = tmp_path / "bad.png"
    bad.write_text("not an image")
    with pytest.raises(ValueError):
        make_source(str(bad))


def test_make_source_synthetic_takes_a_size():
    src = make_source("synthetic", (128, 72))
    assert src.read()[1].shape == (72, 128, 3)
