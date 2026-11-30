"""The suite split into shards for CI (LIGHTEATER_TEST_SHARD="k/n").

On the CI machines the GL tests draw on the CPU and the whole suite runs
for hours, so each OS runs it as several jobs at once. The shards must
cover every test exactly once, whatever the count."""
import os
import re

import pytest

from conftest import SHARD_ENV, shard_items


@pytest.mark.parametrize("n", [1, 2, 3, 4, 5, 7])
def test_the_shards_cover_every_test_once(n):
    items = ["t%03d" % i for i in range(103)]
    seen = []
    for k in range(1, n + 1):
        keep, drop = shard_items(items, "%d/%d" % (k, n))
        assert sorted(keep + drop) == sorted(items)
        seen += keep
    assert sorted(seen) == sorted(items)


def test_neighbours_land_in_different_shards():
    """A slow test's parametrisations sit side by side; dealt round, they
    spread over the shards instead of piling into one."""
    items = list(range(12))
    assert shard_items(items, "1/4")[0] == [0, 4, 8]
    assert shard_items(items, "4/4")[0] == [3, 7, 11]


@pytest.mark.parametrize("spec", ["", "0/3", "4/3", "3", "a/b", "1/0", "-1/2"])
def test_a_bad_shard_is_an_error_not_an_empty_run(spec):
    with pytest.raises(ValueError):
        shard_items([1, 2, 3], spec)


def test_the_workflow_runs_every_shard_of_each_os():
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    with open(os.path.join(root, ".github", "workflows", "build.yml"),
              encoding="utf-8") as fh:
        wf = fh.read()
    assert SHARD_ENV + ": ${{ matrix.shard }}/${{ matrix.shards }}" in wf
    rows = re.findall(r"\{ os: (\S+), name: \S+, shard: (\d+), shards: (\d+) \}", wf)
    assert rows, "no test shards in the workflow"
    by_os = {}
    for os_name, k, n in rows:
        by_os.setdefault(os_name, []).append((int(k), int(n)))
    assert set(by_os) == {"macos-15", "windows-2025", "ubuntu-22.04"}
    for os_name, got in by_os.items():
        n = got[0][1]
        assert sorted(got) == [(k, n) for k in range(1, n + 1)], os_name
