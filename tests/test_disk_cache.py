"""`tests/disk_cache.py`: a hit is the built value, any change to a keyed input misses, a damaged entry is rebuilt, and
concurrent callers build once."""
import ast
import importlib.metadata
import os
import subprocess
import sys
import threading
import time
from functools import cache
from pathlib import Path

import pytest

from tests import disk_cache
from tests.child_process import child_env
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
    entry.write_bytes({"flip": data[:-1] + bytes([data[-1] ^ 0xFF]), "truncate": data[:-10], "empty": b""}[damage])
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


def _slow(started: str, release: str) -> bytes:
    """Marks ``started`` (its caller holds the entry's lock), then holds it until ``release`` exists."""
    import time
    Path(started).touch()
    while not os.path.exists(release):
        time.sleep(0.01)
    return b"built"


def test_a_caller_not_waiting_gets_none_while_another_builds(root, tmp_path):
    """``wait=False`` while another caller builds the entry: None; afterwards the built bytes."""
    builder, keyed = f"{__name__}:_slow", [*disk_cache.default_sources(), Path(__file__)]
    started, release = tmp_path / "started", tmp_path / "go"
    args = (str(started), str(release))
    results = []
    building = threading.Thread(target=lambda: results.append(bytes(disk_cache.payload("n", builder, args, keyed))))
    building.start()
    deadline = time.monotonic() + 300
    while not started.exists():
        assert building.is_alive() and time.monotonic() < deadline, "the build never started"
        building.join(0.01)
    assert disk_cache.payload("n", builder, args, keyed, wait=False) is None
    release.touch()
    building.join()
    assert results == [b"built"]
    assert bytes(disk_cache.payload("n", builder, args, keyed, wait=False)) == b"built"


def test_a_failing_builder_leaves_no_entry(root, sources):
    with pytest.raises(RuntimeError, match="building n with os:urandom failed"):
        disk_cache.payload("n", "os:urandom", (-1,), sources)
    assert not [p for p in (root / "disk_cache").glob("*") if p.suffix != ".lock"]


def _load_a_tool() -> bytes:
    import tools.lean_cache  # noqa: F401  (a repository module outside the default sources)
    return b"built"


def _environment(name):
    return os.environ.get(name, "").encode()


def test_a_build_runs_in_its_env_which_keys_its_entry(root, monkeypatch):
    """``env`` is set in the build's process over the caller's (None unsets the caller's) and keys its entry; with
    one, a build runs in its own process even without a root (the caller's environment lacks the variable); it cannot
    set the cache's own."""
    builder, keyed = f"{__name__}:_environment", [*disk_cache.default_sources(), Path(__file__)]

    def build(value):
        return bytes(disk_cache.payload("n", builder, ("TE_PROBE",), keyed, {"TE_PROBE": value}))

    monkeypatch.setenv("TE_PROBE", "caller")       # the build's env wins over the caller's
    assert [build("a"), build("b"), build("a")] == [b"a", b"b", b"a"]
    assert len(list((root / "disk_cache").glob("n-*.bin"))) == 2
    unset = bytes(disk_cache.payload("n", builder, ("TE_PROBE",), keyed, {"TE_PROBE": None}))
    assert unset == b"" and len(list((root / "disk_cache").glob("n-*.bin"))) == 3      # unset, and keyed so
    monkeypatch.delenv("TE_PROBE")
    monkeypatch.setattr(disk_cache, "ROOT", None)
    assert build("c") == b"c"
    with pytest.raises(ValueError, match="DISK_CACHE_ROOT"):
        disk_cache.payload("n", builder, ("TE_PROBE",), keyed, {"DISK_CACHE_ROOT": "elsewhere"})


def test_a_build_that_loads_an_unkeyed_repository_module_fails(root):
    builder = f"{__name__}:_load_a_tool"
    keyed = [*disk_cache.default_sources(), Path(__file__)]
    with pytest.raises(RuntimeError, match=r"not keyed on: \[.*tools.lean_cache\.py"):
        disk_cache.payload("n", builder, (), keyed)
    tools = [disk_cache.REPO / "tools" / name for name in ("lean_artifact.py", "lean_cache.py", "lean_identity.py", "lean_import_closure.py")]
    assert bytes(disk_cache.payload("n", builder, (), [*keyed, *tools])) == b"built"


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


def test_the_keyed_third_party_modules_are_those_the_default_sources_import():
    names = set()
    for file in disk_cache.default_sources():
        if file.suffix == ".py":
            for node in ast.walk(ast.parse(file.read_bytes())):
                if isinstance(node, ast.Import):
                    names.update(alias.name.split(".")[0] for alias in node.names)
                elif isinstance(node, ast.ImportFrom) and not node.level:
                    names.add(node.module.split(".")[0])
    repository = {path.name.removesuffix(".py") for path in disk_cache.REPO.iterdir()}
    assert set(disk_cache.THIRD_PARTY) == names - set(sys.stdlib_module_names) - repository
    assert list(disk_cache.THIRD_PARTY) == sorted(disk_cache.THIRD_PARTY)


KEY_OF = ("import importlib.metadata, sys\nfrom pathlib import Path\nfrom tests import disk_cache\n"
          "print(disk_cache.build_key([Path(sys.argv[1])], Path(sys.argv[1]).parent),\n"
          "      sorted(d.metadata['Name'] for d in importlib.metadata.distributions() if d.metadata['Name'] == 'stray'))\n")


def test_a_stray_distribution_on_one_process_path_leaves_the_key_and_a_source_byte_changes_it(tmp_path):
    """The case that built the corpus twice: a stale ``tensor_engine.egg-info`` in one process' working directory."""
    source = tmp_path / "source.py"
    source.write_text("import torch\n")
    stray = tmp_path / "stray"
    for info, name in (("tensor_engine.egg-info/PKG-INFO", "tensor-engine"), ("stray-1.0.dist-info/METADATA", "stray")):
        (stray / info).parent.mkdir(parents=True)
        (stray / info).write_text(f"Metadata-Version: 2.1\nName: {name}\nVersion: 9.9\n")

    def key(cwd):
        done = subprocess.run([sys.executable, "-c", KEY_OF, str(source)], cwd=cwd, env=child_env(),
                              capture_output=True, text=True, check=True)
        return done.stdout.strip().split(maxsplit=1)

    assert key(stray) == [disk_cache.build_key([source], tmp_path), "['stray']"]    # it sees the stray distribution
    assert key(tmp_path) == [disk_cache.build_key([source], tmp_path), "[]"]
    base = disk_cache.build_key([source], tmp_path)
    source.write_text("import torch \n")
    assert disk_cache.build_key([source], tmp_path) != base


def test_a_module_without_a_version_attribute_is_keyed_on_its_distribution_version():
    import highspy
    assert not hasattr(highspy, "__version__")
    assert disk_cache.module_version("highspy") == importlib.metadata.version("highspy")
    assert disk_cache.module_version("numpy") == __import__("numpy").__version__


def test_a_fresh_entry_that_fails_its_checksum_is_an_error(root, sources, monkeypatch):
    real = os.replace

    def corrupting(source, destination):
        data = Path(source).read_bytes()
        Path(source).write_bytes(data[:-1] + bytes([data[-1] ^ 0xFF]))      # always a changed byte (the body is random)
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
    """conftest hashes the sources once, at configure, in the controller (or a serial run), never taking an inherited
    key; the workers and the build processes they start inherit it and read it instead of hashing again."""
    assert os.environ["DISK_CACHE_SOURCE_KEY"] == disk_cache.source_key()
    monkeypatch.setenv("DISK_CACHE_SOURCE_KEY", "stale")      # a controller hashes the sources, whatever it inherited
    disk_cache.source_key.cache_clear()
    monkeypatch.setenv("PYTEST_ADDOPTS", "")
    assert pytest.main(["--collect-only", "-q", "-p", "no:xdist", "-p", "no:cacheprovider", __file__,
                        "-k", "no_such_test"]) == pytest.ExitCode.NO_TESTS_COLLECTED
    assert os.environ["DISK_CACHE_SOURCE_KEY"] == disk_cache.build_key(disk_cache.default_sources())
    monkeypatch.setenv("DISK_CACHE_SOURCE_KEY", "fixed")
    read = subprocess.run([sys.executable, "-c", "from tests import disk_cache; print(disk_cache.source_key())"],
                          cwd=disk_cache.REPO, env=child_env(), capture_output=True, text=True, check=True)
    assert read.stdout.strip() == "fixed"


def canonical(payloads):
    """Everything the corpus' consumers read, in comparable form."""
    summary, calls = payloads
    queries, failed, arms, rule_arms, (reads, moves) = shared._loaded(summary)
    return (sorted((q, repr(a)) for q, a in queries.items()), failed, sorted(map(repr, arms)), sorted(rule_arms),
            sorted(map(repr, reads)), sorted(map(repr, moves)),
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
    queries, failed = shared.collect(["frontier_stop_gradient"], False)      # the corpus is the graph's whole grid
    assert queries and not failed
    assert canonical(fresh)[:2] == (sorted((q, repr(a)) for q, a in queries.items()), failed)


def test_chunked_calls_stream_the_same_calls_with_shared_sources(monkeypatch):
    # Both encodings share a recording whose determinism is checked by test_a_corpus_hit_equals_a_fresh_build.
    record = cache(shared._build_attribute_corpus)
    monkeypatch.setattr(shared, "_build_attribute_corpus", lambda units: record(tuple(units)))

    def payloads(chunk_size):
        monkeypatch.setattr(shared, "CALLS_PER_CHUNK", chunk_size)
        return shared._split_corpus_payloads(shared._build_corpus_payloads(["frontier_stop_gradient"], False))

    try:
        whole, chunked = payloads(10 ** 9), payloads(50)
    finally:
        record.cache_clear()
    assert len(whole[1]) == 1 and len(chunked[1]) > 5
    assert canonical(chunked) == canonical(whole)

    def sources(payloads):
        return {id(args[2].output.source) for args, _ in shared._calls_of(payloads[1])}

    ids = sources(chunked)
    assert len(ids) == len(sources(whole)) < sum(1 for _ in shared._calls_of(chunked[1]))


def exact(payloads):
    """`canonical`, with the order of the queries and of the branch arms kept and the answers' Lean readings."""
    queries, failed, arms, rule_arms, _ = shared._loaded(payloads[0])
    return ([(q, repr(a), repr(getattr(a, "lean", None))) for q, a in queries.items()], failed, arms, rule_arms,
            canonical(payloads)[-1])


@pytest.mark.parametrize("graphs, builtin", [(["frontier_pool", "frontier_keymask"], False),
                                             (["frontier_mix", "frontier_delta_rule"], True)])
def test_a_build_in_runs_equals_one_run(graphs, builtin):
    """The second case runs the extras: a frontier unit, the frontier variants, the builtin sweeps and helper grid."""
    units = shared._units(graphs, builtin)
    assert ({*shared._BUILTIN_SWEEPS, "helper_queries"} <= set(units)) == builtin
    assert ({"frontier_mix", "frontier_variants"} <= set(units)) == builtin
    serial = shared._split_corpus_payloads(shared._build_corpus_payloads(graphs, builtin, per_task=10 ** 6))
    parallel = shared._split_corpus_payloads(shared._build_corpus_payloads(graphs, builtin, per_task=2))
    assert len(units) > 2 * 2          # several runs
    assert exact(parallel) == exact(serial)
    assert len(exact(serial)[0]) > 1000 and any(taken for _, taken in exact(serial)[2])

    def sources(payloads):
        return {id(args[2].output.source) for args, _ in shared._calls_of(payloads[1])}

    assert len(sources(parallel)) == len(sources(serial))
