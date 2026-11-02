"""`tests/disk_cache.py`: a hit is the built value, any change to a keyed input misses, a damaged entry is rebuilt, and
concurrent callers build once."""
import os
import threading
from pathlib import Path

import pytest

from tests import disk_cache
from tests import rulecheck_differential_shared as shared


@pytest.fixture
def root(tmp_path, monkeypatch):
    monkeypatch.setattr(disk_cache, "ROOT", tmp_path)
    return tmp_path


RANDOM = "os:urandom"          # a build that differs every time: a hit is the first build, a rebuild is visible


def test_a_hit_returns_the_built_bytes_without_building(root):
    first = bytes(disk_cache.payload("n", "k", RANDOM, (16,)))
    assert bytes(disk_cache.payload("n", "k", RANDOM, (16,))) == first


def test_another_name_key_or_argument_misses(root):
    built = {bytes(disk_cache.payload(name, key, RANDOM, (16,))) for name, key in (("n", "k"), ("m", "k"), ("n", "j"))}
    assert len(built) == 3


def test_without_a_root_every_call_builds(monkeypatch):
    monkeypatch.setattr(disk_cache, "ROOT", None)
    assert disk_cache.payload("n", "k", RANDOM, (16,)) != disk_cache.payload("n", "k", RANDOM, (16,))


@pytest.mark.parametrize("damage", ["flip", "truncate", "empty"])
def test_a_damaged_entry_is_rebuilt(root, damage):
    first = bytes(disk_cache.payload("n", "k", RANDOM, (100,)))
    entry = next((root / "disk_cache").glob("n-k.bin"))
    data = entry.read_bytes()
    entry.write_bytes({"flip": data[:-1] + b"y", "truncate": data[:-10], "empty": b""}[damage])
    rebuilt = bytes(disk_cache.payload("n", "k", RANDOM, (100,)))
    assert len(rebuilt) == 100 and rebuilt != first
    assert bytes(disk_cache.payload("n", "k", RANDOM, (100,))) == rebuilt


def test_concurrent_callers_build_once(root):
    results = []
    threads = [threading.Thread(target=lambda: results.append(bytes(disk_cache.payload("n", "k", RANDOM, (16,)))))
               for _ in range(4)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert len(results) == 4 and len(set(results)) == 1


def test_a_failing_builder_leaves_no_entry(root):
    with pytest.raises(RuntimeError, match="building n with os:urandom failed"):
        disk_cache.payload("n", "k", "os:urandom", (-1,))
    assert not [p for p in (root / "disk_cache").glob("*") if p.suffix != ".lock"]


def _edit_content(a, b, tmp):
    a.write_text("3")
    return [a, b]


def _edit_other_file(a, b, tmp):
    b.write_text("3")
    return [a, b]


def _rename(a, b, tmp):
    renamed = tmp / "renamed.py"
    renamed.write_text("1")
    return [renamed, b]


def _extra_file(tmp):
    (tmp / "c.py").write_text("")
    return tmp / "c.py"


@pytest.mark.parametrize("change", [
    _edit_content, _edit_other_file, _rename,
    lambda a, b, tmp: [a],
    lambda a, b, tmp: [a, b, _extra_file(tmp)]], ids=["content", "other file", "renamed", "dropped", "added"])
def test_the_key_changes_with_any_file_its_path_or_the_file_set(tmp_path, change):
    a, b = tmp_path / "a.py", tmp_path / "b.py"
    a.write_text("1")
    b.write_text("2")
    base = disk_cache.build_key([a, b], tmp_path)
    assert disk_cache.build_key([b, a], tmp_path) == base
    assert disk_cache.build_key(change(a, b, tmp_path), tmp_path) != base


def test_a_fresh_entry_that_fails_its_checksum_is_an_error(root, monkeypatch):
    real = os.replace

    def corrupting(source, destination):
        Path(source).write_bytes(Path(source).read_bytes()[:-1] + b"\0")
        real(source, destination)

    monkeypatch.setattr(disk_cache.os, "replace", corrupting)
    with pytest.raises(RuntimeError, match="does not match its checksum"):
        disk_cache.payload("n", "k", RANDOM, (16,))


def test_the_default_sources_are_the_package_the_helpers_and_the_rulecheck_module(tmp_path, monkeypatch):
    for name in ("tensor_engine/rules.py", "tensor_engine/claims/core.py", "tensor_engine/data.json",
                 "tensor_engine/__pycache__/rules.pyc", "tests/helper.py", "tests/conftest.py",
                 "tests/test_rulecheck.py", "tests/test_other.py", "docs/note.py"):
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / name).write_text("")
    monkeypatch.setattr(disk_cache, "REPO", tmp_path)
    assert {p.relative_to(tmp_path).as_posix() for p in disk_cache.default_sources()} == {
        "tensor_engine/rules.py", "tensor_engine/claims/core.py", "tensor_engine/data.json", "tests/helper.py",
        "tests/test_rulecheck.py"}


def test_the_real_default_sources_include_the_known_modules_the_corpus_reads():
    names = {p.relative_to(disk_cache.REPO).as_posix() for p in disk_cache.default_sources()}
    assert {"tensor_engine/rules.py", "tensor_engine/claims/core.py", "tests/rulecheck_differential_shared.py",
            "tests/test_rulecheck.py", "tests/branch_coverage.py", "tests/cached.py"} <= names
    assert not {n for n in names if n.startswith("tests/test_") and n != "tests/test_rulecheck.py"}
    assert "tests/conftest.py" not in names


def canonical(payloads):
    """Everything the corpus' consumers read, in comparable form."""
    summary, calls = payloads
    queries, failed, arms, rule_arms = shared._loaded(summary)
    return (sorted((q, repr(a)) for q, a in queries.items()), failed, sorted(map(repr, arms)), sorted(rule_arms),
            [(shared._call(*args)[0],
              sorted((repr(sorted(o.attrs.items())), sorted(attrs)) for o, attrs in reads.items()))
             for args, reads in shared._calls_of(calls)])


def test_a_corpus_hit_equals_a_fresh_build(root):
    fresh = shared._split_corpus_payloads(shared._build_corpus_payloads(["frontier_stop_gradient"], False))
    builder = f"{shared.__name__}:_build_corpus_payloads"
    built = shared._split_corpus_payloads(
        disk_cache.payload("corpus-test", "k", builder, (["frontier_stop_gradient"], False)))
    hit = shared._split_corpus_payloads(disk_cache.payload("corpus-test", "k", "os:getcwd"))
    assert canonical(hit) == canonical(built) == canonical(fresh)
    assert len(canonical(fresh)[0]) > 1000


def test_chunked_calls_stream_the_same_calls_with_shared_sources(monkeypatch):
    monkeypatch.setattr(shared, "CALLS_PER_CHUNK", 10 ** 9)
    whole = shared._split_corpus_payloads(shared._build_corpus_payloads(["frontier_stop_gradient"], False))
    monkeypatch.setattr(shared, "CALLS_PER_CHUNK", 50)
    chunked = shared._split_corpus_payloads(shared._build_corpus_payloads(["frontier_stop_gradient"], False))
    assert len(whole[1]) == 1 and len(chunked[1]) > 5
    assert canonical(chunked) == canonical(whole)

    def sources(payloads):
        return {id(args[2].output.source) for args, _ in shared._calls_of(payloads[1])}

    ids = sources(chunked)
    assert len(ids) == len(sources(whole)) < sum(1 for _ in shared._calls_of(chunked[1]))


def exact(payloads):
    """`canonical`, with the order of the queries and of the branch arms kept and the answers' Lean readings."""
    queries, failed, arms, rule_arms = shared._loaded(payloads[0])
    return ([(q, repr(a), repr(getattr(a, "lean", None))) for q, a in queries.items()], failed, arms, rule_arms,
            canonical(payloads)[4])


@pytest.mark.parametrize("graphs, builtin", [(["frontier_stop_gradient", "frontier_keymask"], False),
                                             (["frontier_mix", "frontier_delta_rule"], True)])
def test_a_parallel_build_equals_the_serial_build(graphs, builtin):
    """The second case runs the extras: a frontier unit, the frontier variants, the builtin sweeps and helper grid."""
    units = shared._units(graphs, builtin)
    assert ({*shared._BUILTIN_SWEEPS, "helper_queries"} <= set(units)) == builtin
    assert ({"frontier_mix", "frontier_variants"} <= set(units)) == builtin
    serial = shared._split_corpus_payloads(shared._build_corpus_payloads(graphs, builtin, workers=1, per_task=10 ** 6))
    parallel = shared._split_corpus_payloads(shared._build_corpus_payloads(graphs, builtin, workers=2, per_task=2))
    assert len(units) > 2 * 2          # several runs per worker
    assert exact(parallel) == exact(serial)
    assert len(exact(serial)[0]) > 1000 and any(taken for _, taken in exact(serial)[2])

    def sources(payloads):
        return {id(args[2].output.source) for args, _ in shared._calls_of(payloads[1])}

    assert len(sources(parallel)) == len(sources(serial))
