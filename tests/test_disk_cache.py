"""`tests/disk_cache.py`: a hit is the built value, any change to a keyed input misses, a damaged entry is rebuilt, and
concurrent callers build once."""
import os
import subprocess
import sys
import threading
from pathlib import Path

import pytest

from tests import disk_cache
from tests import rulecheck_differential_shared as shared


@pytest.fixture
def root(tmp_path, monkeypatch):
    monkeypatch.setattr(disk_cache, "ROOT", tmp_path)
    return tmp_path


@pytest.fixture
def sources(tmp_path):
    files = [tmp_path / "a.py", tmp_path / "b.py"]
    for file in files:
        file.write_text(file.name)
    return files


RANDOM = "os:urandom"          # a build that differs every time: a hit is the first build, a rebuild is visible


def test_a_hit_returns_the_built_bytes_without_building(root, sources):
    first = bytes(disk_cache.payload("n", RANDOM, (16,), sources))
    assert bytes(disk_cache.payload("n", RANDOM, (16,), sources)) == first


def test_another_name_builder_argument_or_source_misses(root, sources):
    def build(name="n", builder=RANDOM, args=(16,)):
        return bytes(disk_cache.payload(name, builder, args, sources))

    base = build()
    built = [build("m"), build(builder="secrets:token_bytes"), build(args=(17,))]
    sources[0].write_text("edited")
    built.append(build())
    assert len({base, *built}) == 5 and build() == built[-1]


def test_without_a_root_every_call_builds(monkeypatch, sources):
    monkeypatch.setattr(disk_cache, "ROOT", None)
    assert disk_cache.payload("n", RANDOM, (16,), sources) != disk_cache.payload("n", RANDOM, (16,), sources)


@pytest.mark.parametrize("damage", ["flip", "truncate", "empty"])
def test_a_damaged_entry_is_rebuilt(root, sources, damage):
    first = bytes(disk_cache.payload("n", RANDOM, (100,), sources))
    [entry] = (root / "disk_cache").glob("n-*.bin")
    data = entry.read_bytes()
    entry.write_bytes({"flip": data[:-1] + b"y", "truncate": data[:-10], "empty": b""}[damage])
    rebuilt = bytes(disk_cache.payload("n", RANDOM, (100,), sources))
    assert len(rebuilt) == 100 and rebuilt != first
    assert bytes(disk_cache.payload("n", RANDOM, (100,), sources)) == rebuilt


def test_concurrent_callers_build_once(root, sources):
    results = []
    threads = [threading.Thread(target=lambda: results.append(bytes(disk_cache.payload("n", RANDOM, (16,), sources))))
               for _ in range(4)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert len(results) == 4 and len(set(results)) == 1


def test_a_failing_builder_leaves_no_entry(root, sources):
    with pytest.raises(RuntimeError, match="building n with os:urandom failed"):
        disk_cache.payload("n", "os:urandom", (-1,), sources)
    assert not [p for p in (root / "disk_cache").glob("*") if p.suffix != ".lock"]


def _load_a_tool() -> bytes:
    import tools.lean_cache  # noqa: F401  (a repository module outside the default sources)
    return b"built"


def test_a_build_that_loads_an_unkeyed_repository_module_fails(root):
    builder = f"{__name__}:_load_a_tool"
    keyed = [*disk_cache.default_sources(), Path(__file__)]
    with pytest.raises(RuntimeError, match=r"not keyed on: \[.*tools.lean_cache\.py"):
        disk_cache.payload("n", builder, (), keyed)
    tool = disk_cache.REPO / "tools" / "lean_cache.py"
    assert bytes(disk_cache.payload("n", builder, (), [*keyed, tool])) == b"built"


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


def test_a_fresh_entry_that_fails_its_checksum_is_an_error(root, sources, monkeypatch):
    real = os.replace

    def corrupting(source, destination):
        Path(source).write_bytes(Path(source).read_bytes()[:-1] + b"\0")
        real(source, destination)

    monkeypatch.setattr(disk_cache.os, "replace", corrupting)
    with pytest.raises(RuntimeError, match="does not match its checksum"):
        disk_cache.payload("n", RANDOM, (16,), sources)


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


def test_the_controller_fixes_one_source_key_that_its_processes_read(monkeypatch):
    """conftest computes the sources' key once, at configure, in the controller (or a serial run); this process, the
    workers and the build processes they start inherit it and read it instead of hashing the sources again."""
    assert os.environ["DISK_CACHE_SOURCE_KEY"] == disk_cache.source_key()
    monkeypatch.delenv("DISK_CACHE_SOURCE_KEY")
    monkeypatch.setenv("PYTEST_ADDOPTS", "")
    assert pytest.main(["--collect-only", "-q", "-p", "no:xdist", "-p", "no:cacheprovider", __file__,
                        "-k", "no_such_test"]) == pytest.ExitCode.NO_TESTS_COLLECTED
    assert os.environ["DISK_CACHE_SOURCE_KEY"] == disk_cache.build_key(disk_cache.default_sources())
    monkeypatch.setenv("DISK_CACHE_SOURCE_KEY", "fixed")
    read = subprocess.run([sys.executable, "-c", "from tests import disk_cache; print(disk_cache.source_key())"],
                          cwd=disk_cache.REPO, env=disk_cache.child_env(), capture_output=True, text=True, check=True)
    assert read.stdout.strip() == "fixed"


def canonical(payloads):
    """Everything the corpus' consumers read, in comparable form."""
    summary, calls = payloads
    queries, failed, arms, rule_arms = shared._loaded(summary)
    return (sorted((q, repr(a)) for q, a in queries.items()), failed, sorted(map(repr, arms)), sorted(rule_arms),
            [(shared._call(*args)[0],
              sorted((repr(sorted(o.attrs.items())), sorted(attrs)) for o, attrs in reads.items()))
             for args, reads in shared._calls_of(calls)])


def test_a_corpus_hit_equals_a_fresh_build(root, monkeypatch):
    fresh = shared._split_corpus_payloads(shared._build_corpus_payloads(["frontier_stop_gradient"], False))
    builder = f"{shared.__name__}:_build_corpus_payloads"
    built = shared._split_corpus_payloads(disk_cache.payload("corpus-test", builder, (["frontier_stop_gradient"], False)))
    monkeypatch.setattr(disk_cache.subprocess, "run", None)     # a second build would fail: this must be a hit
    hit = shared._split_corpus_payloads(disk_cache.payload("corpus-test", builder, (["frontier_stop_gradient"], False)))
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
