"""Where the perf budgets apply (tests/conftest.py, assert_within).

The ratios were measured on a Mac with Apple Silicon. On CI's x86
machines the reference pass and the workloads do not move together: on
Windows the reference ran in 0.25-0.55 ms and mosh came out at 50x it
against 5x on the Mac. There a budget measures the machine, so it skips
and says what it measured."""
import pytest

import conftest


@pytest.fixture
def machine(monkeypatch):
    def set_to(platform, arch):
        monkeypatch.setattr(conftest.sys, "platform", platform)
        monkeypatch.setattr(conftest.platform, "machine", lambda: arch)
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
