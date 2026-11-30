"""Where the perf budgets apply (tests/conftest.py, assert_within).

The ratios were measured on a quiet Mac with Apple Silicon. On GitHub's
machines the reference pass and the workloads do not move together: on
Windows the reference ran in 0.25-0.55 ms and mosh came out at 50x it
against 5x on the Mac, and on the shared 3-core Mac at 10.2x against a
budget of 10. There a budget measures the machine, so it skips and says
what it measured."""
import pytest

import conftest


@pytest.fixture
def machine(monkeypatch):
    def set_to(platform, arch, github=False):
        monkeypatch.setattr(conftest.sys, "platform", platform)
        monkeypatch.setattr(conftest.platform, "machine", lambda: arch)
        if github:
            monkeypatch.setenv("GITHUB_ACTIONS", "true")
        else:
            monkeypatch.delenv("GITHUB_ACTIONS", raising=False)
    return set_to


def test_on_an_apple_silicon_mac_a_budget_holds_and_fails(machine):
    machine("darwin", "arm64")
    conftest.assert_within(1.0, 2.0, 1.0, "fits")
    with pytest.raises(AssertionError, match="over: 9.00 ms"):
        conftest.assert_within(9.0, 2.0, 1.0, "over")


@pytest.mark.parametrize("platform,arch", [("linux", "x86_64"),
                                           ("win32", "AMD64"),
                                           ("darwin", "x86_64")])
def test_elsewhere_a_budget_skips_and_says_what_it_measured(machine, platform, arch):
    machine(platform, arch)
    with pytest.raises(pytest.skip.Exception) as e:
        conftest.assert_within(9.0, 2.0, 1.0, "over")
    assert "over: 9.0x the reference pass, budget 4.0x" in str(e.value)
    assert "Apple Silicon" in str(e.value)


def test_on_a_shared_github_mac_a_budget_skips_too(machine):
    machine("darwin", "arm64", github=True)
    with pytest.raises(pytest.skip.Exception) as e:
        conftest.assert_within(1.0, 2.0, 1.0, "fits")
    assert "fits: 1.0x the reference pass, budget 4.0x" in str(e.value)
    assert "shared GitHub machine" in str(e.value)
