"""`--shard I/N` splits the real suite into disjoint, complete shards of whole files."""
from itertools import chain

import pytest

from tests.conftest import assign_shards, file_weights


class Collector:
    def __init__(self):
        self.nodeids = []

    def pytest_collection_finish(self, session):
        self.nodeids = [item.nodeid for item in session.items]


@pytest.fixture
def collect(monkeypatch):
    monkeypatch.delenv("PYTEST_ADDOPTS", raising=False)     # a user's addopts must not start a nested xdist run

    def run(*args):
        collector = Collector()
        assert pytest.main(["--collect-only", "-q", "-p", "no:cacheprovider", "-p", "no:xdist", *args],
                           plugins=[collector]) == 0
        return collector.nodeids
    return run


def files_of(nodeids):
    return {nodeid.split("::", 1)[0] for nodeid in nodeids}


@pytest.mark.parametrize("count", [1, 3])
@pytest.mark.parametrize("selection", [[], ["-m", "not slow"]])
def test_shards_partition_the_collection_into_whole_files(collect, count, selection):
    full = collect(*selection)
    shards = [collect(*selection, "--shard", f"{index}/{count}") for index in range(1, count + 1)]
    assert sorted(chain.from_iterable(shards)) == sorted(full)
    shard_files = [files_of(shard) for shard in shards]
    assert sum(map(len, shard_files)) == len(files_of(full))
    assert all(shard_files)


def test_balancing_is_longest_processing_time_with_path_tie_break():
    weights = {"a": 5, "b": 4, "c": 3, "d": 3, "e": 1}
    assert assign_shards(weights, 2) == {"a": 0, "b": 1, "c": 1, "d": 0, "e": 1}
    assert assign_shards({"x": 2, "y": 2, "z": 2}, 2) == {"x": 0, "y": 1, "z": 0}


def test_a_missing_file_weighs_the_median_and_a_stale_entry_is_ignored():
    assert file_weights({"a": 10, "b": 2, "gone": 1000}, ["a", "b", "c"]) == {"a": 10, "b": 2, "c": 6}
    assert file_weights({}, ["a", "b"]) == {"a": 1.0, "b": 1.0}
