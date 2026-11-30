"""A test that fails for want of a graphics context skips only on a computer
that has none (tests/conftest.py, skip_for_want_of_gl)."""
import pytest

import conftest
from dtouch.oscompat import GLUnavailable


def _chained():
    """A mode's own error raised while handling GLUnavailable, the way
    ChromeGLUnavailable and PhysarumGLUnavailable wrap it."""
    try:
        try:
            raise GLUnavailable("no context")
        except GLUnavailable as e:
            raise RuntimeError("GPU chrome unavailable") from e
    except RuntimeError as e:
        return e


@pytest.fixture
def gl(monkeypatch):
    def set_to(here):
        monkeypatch.setattr(conftest, "_GL_HERE", [here])
    return set_to


def test_no_gl_here_turns_the_failure_into_a_skip(gl):
    gl(False)
    for exc in (GLUnavailable("no context"), _chained()):
        with pytest.raises(pytest.skip.Exception) as e:
            conftest.skip_for_want_of_gl(exc)
        assert "no GL context available" in str(e.value)


def test_where_gl_works_the_failure_stands(gl):
    gl(True)
    conftest.skip_for_want_of_gl(GLUnavailable("no context"))
    conftest.skip_for_want_of_gl(_chained())


def test_any_other_failure_stands_even_with_no_gl(gl):
    gl(False)
    conftest.skip_for_want_of_gl(AssertionError("wrong picture"))
    conftest.skip_for_want_of_gl(RuntimeError("cannot open camera"))
