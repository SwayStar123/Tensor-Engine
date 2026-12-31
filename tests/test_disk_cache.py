"""`tests/disk_cache.py`: a hit is the built value, any change to a keyed input or to a file the build read misses, an
edit to a file it did not read does not, a damaged entry is rebuilt, and concurrent callers build once."""
import importlib.metadata
import os
import threading
import time
from functools import cache
from pathlib import Path

import pytest

from tensor_engine import core
from tests import disk_cache, read_stamp
from tests.child_process import child_env
from tests import rulecheck_differential_shared as shared


@pytest.fixture
def root(tmp_path, monkeypatch):
    monkeypatch.setattr(disk_cache, "ROOT", tmp_path)
    return tmp_path


RANDOM = "os:urandom"          # a build that differs every time: a hit is the first build, a rebuild is visible


def test_a_hit_returns_the_built_bytes_without_building(root):
    first = bytes(disk_cache.payload("n", RANDOM, (16,)))
    assert bytes(disk_cache.payload("n", RANDOM, (16,))) == first


def test_another_name_builder_or_argument_misses(root):
    def build(name="n", builder=RANDOM, args=(16,)):
        return bytes(disk_cache.payload(name, builder, args))

    base = build()
    built = [build("m"), build(builder="secrets:token_bytes"), build(args=(17,))]
    assert len({base, *built}) == 4 and build() == base


def test_without_a_root_every_call_builds(monkeypatch):
    monkeypatch.setattr(disk_cache, "ROOT", None)
    assert disk_cache.payload("n", RANDOM, (16,)) != disk_cache.payload("n", RANDOM, (16,))


@pytest.mark.parametrize("damage", ["flip", "truncate", "empty"])
def test_a_damaged_entry_is_rebuilt(root, damage):
    first = bytes(disk_cache.payload("n", RANDOM, (100,)))
    [entry] = (root / "disk_cache").glob("n-*.bin")
    data = entry.read_bytes()
    entry.write_bytes({"flip": data[:-1] + bytes([data[-1] ^ 0xFF]), "truncate": data[:-10], "empty": b""}[damage])
    rebuilt = bytes(disk_cache.payload("n", RANDOM, (100,)))
    assert len(rebuilt) == 100 and rebuilt != first
    assert bytes(disk_cache.payload("n", RANDOM, (100,))) == rebuilt


def test_concurrent_callers_build_once(root):
    results = []
    threads = [threading.Thread(target=lambda: results.append(bytes(disk_cache.payload("n", RANDOM, (16,)))))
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
    builder = f"{__name__}:_slow"
    started, release = tmp_path / "started", tmp_path / "go"
    args = (str(started), str(release))
    results = []
    building = threading.Thread(target=lambda: results.append(bytes(disk_cache.payload("n", builder, args))))
    building.start()
    deadline = time.monotonic() + 300
    while not started.exists():
        assert building.is_alive() and time.monotonic() < deadline, "the build never started"
        building.join(0.01)
    assert disk_cache.payload("n", builder, args, wait=False) is None
    release.touch()
    building.join()
    assert results == [b"built"]
    assert bytes(disk_cache.payload("n", builder, args, wait=False)) == b"built"


def test_a_failing_builder_leaves_no_entry(root):
    with pytest.raises(RuntimeError, match="building n with os:urandom failed"):
        disk_cache.payload("n", "os:urandom", (-1,))
    assert not [p for p in (root / "disk_cache").glob("*") if p.suffix != ".lock"]


def _environment(name):
    return os.environ.get(name, "").encode()


def test_a_build_runs_in_its_env_which_keys_its_entry(root, monkeypatch):
    """``env`` is set in the build's process over the caller's (None unsets the caller's) and keys its entry; with
    one, a build runs in its own process even without a root (the caller's environment lacks the variable); it cannot
    set the cache's own."""
    builder = f"{__name__}:_environment"

    def build(value):
        return bytes(disk_cache.payload("n", builder, ("TE_PROBE",), {"TE_PROBE": value}))

    monkeypatch.setenv("TE_PROBE", "caller")       # the build's env wins over the caller's
    assert [build("a"), build("b"), build("a")] == [b"a", b"b", b"a"]
    assert len(list((root / "disk_cache").glob("n-*.bin"))) == 2
    unset = bytes(disk_cache.payload("n", builder, ("TE_PROBE",), {"TE_PROBE": None}))
    assert unset == b"" and len(list((root / "disk_cache").glob("n-*.bin"))) == 3      # unset, and keyed so
    monkeypatch.delenv("TE_PROBE")
    monkeypatch.setattr(disk_cache, "ROOT", None)
    assert build("c") == b"c"
    with pytest.raises(ValueError, match="DISK_CACHE_ROOT"):
        disk_cache.payload("n", builder, ("TE_PROBE",), {"DISK_CACHE_ROOT": "elsewhere"})


BUILDER = """import glob, os, subprocess, sys
import used
def build():
    open("data.txt").read()
    glob.glob("other/*")
    subprocess.run(["./tool.sh"], check=True)
    subprocess.run([sys.executable, "-c", "open('child.txt').read()"], check=True)
    return os.urandom(16)
def unregistered():
    import importlib.util
    spec = importlib.util.spec_from_file_location("aux", "aux.py")
    spec.loader.exec_module(importlib.util.module_from_spec(spec))
    return os.urandom(16)
def hidden():
    return open(".hidden", "rb").read()
def listing():
    os.listdir(".")
    return os.urandom(16)
def rewrite():
    text = open("data.txt").read()
    open("data.txt", "w").write(text)
    return os.urandom(16)
"""


@pytest.fixture
def repo(tmp_path, monkeypatch):
    """A tiny repository whose builder imports ``used``, opens ``data.txt``, lists ``other/``, runs ``tool.sh`` and a
    process that opens ``child.txt``; ``unread.py`` is read by nothing."""
    for name, text in (("builder.py", BUILDER), ("used.py", "1"), ("data.txt", "1"), ("child.txt", "1"),
                       ("unread.py", "1"), ("tool.sh", "#!/bin/sh\n"), ("other/m.py", "1")):
        (tmp_path / name).parent.mkdir(exist_ok=True)
        (tmp_path / name).write_text(text)
    (tmp_path / "tool.sh").chmod(0o755)
    (tmp_path / "__pycache__").mkdir()      # (a first import creating it would modify the listed directory)
    monkeypatch.setattr(disk_cache, "ROOT", tmp_path / "root")
    monkeypatch.setattr(disk_cache, "REPO", tmp_path)
    monkeypatch.setattr(core, "LIBRARY", tmp_path / "lib.so")
    return tmp_path


def _build(repo, builder="builder:build"):
    path = os.pathsep.join([str(repo), child_env()["PYTHONPATH"]])
    return bytes(disk_cache.payload("n", builder, env={"PYTHONPATH": path}))


READ = pytest.mark.parametrize("edit", ["used.py", "data.txt", "child.txt", "builder.py", "other/new.py", "tool.sh",
                                        "lib.so"],
                               ids=["imported module", "opened file", "a descendant's file", "the builder",
                                    "a new file in a listed directory", "a started executable",
                                    "the core's library appearing"])


@READ
def test_an_edit_to_a_file_the_build_read_invalidates_its_entry(repo, edit):
    """The edit is longer, valid Python and shell, and (for the library) the file's first appearance."""
    first = _build(repo)
    assert _build(repo) == first
    (repo / edit).write_text({"builder.py": BUILDER + "\n#\n", "tool.sh": "#!/bin/sh\n#\n"}.get(edit, "x = 22\n"))
    assert _build(repo) != first


@pytest.mark.parametrize("edit", ["unread.py", "tests/new.py", "elsewhere/m.py"])
def test_an_edit_outside_the_read_set_leaves_its_entry_valid(repo, edit):
    """An unread file, or a new file in a directory nothing listed."""
    first = _build(repo)
    (repo / edit).parent.mkdir(exist_ok=True)
    (repo / edit).write_text("x = 22\n")
    assert _build(repo) == first


def test_an_explicit_listing_of_a_directory_on_the_path_is_an_input_but_the_import_machinery_s_is_not(repo):
    first = _build(repo, "builder:listing")
    assert _build(repo, "builder:listing") == first
    (repo / "new_top.py").write_text("x = 22\n")
    assert _build(repo, "builder:listing") != first
    other = _build(repo)         # imports ``used`` from the same directory: no listing of it is an input
    (repo / "new_top_2.py").write_text("x = 22\n")
    assert _build(repo) == other


def test_a_bytecode_hit_on_an_unregistered_module_still_stamps_its_source(repo):
    import py_compile
    source = repo / "aux.py"
    source.write_text("first = True")
    py_compile.compile(str(source), doraise=True)
    first = _build(repo, "builder:unregistered")
    assert _build(repo, "builder:unregistered") == first
    source.write_text("first = False")
    assert _build(repo, "builder:unregistered") != first


def test_hidden_inputs_remain_in_disk_stamps(repo):
    first = _build(repo, "builder:listing")
    hidden = repo / ".hidden"
    hidden.write_bytes(b"a")
    assert _build(repo, "builder:listing") != first
    assert _build(repo, "builder:hidden") == b"a"
    before = hidden.stat()
    hidden.write_bytes(b"b")
    os.utime(hidden, ns=(before.st_atime_ns, before.st_mtime_ns))
    assert _build(repo, "builder:hidden") == b"b"


def test_a_build_that_modifies_a_file_it_read_is_not_stored(repo):
    assert _build(repo, "builder:rewrite") != _build(repo, "builder:rewrite")
    assert not list((repo / "root" / "disk_cache").glob("n-*.bin"))


def test_an_entry_read_counts_as_read_by_the_process_that_used_it(repo):
    _build(repo)
    _build(repo)
    assert str(repo / "data.txt") in read_stamp.record()["files"]


def test_a_stamp_holds_while_the_third_party_versions_it_recorded_do(tmp_path):
    version = read_stamp.module_version("numpy")
    assert read_stamp.holds(tmp_path, {"files": {}, "versions": {"numpy": version}})
    assert not read_stamp.holds(tmp_path, {"files": {}, "versions": {"numpy": version + ".1"}})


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


def test_a_module_without_a_version_attribute_is_versioned_by_its_distribution():
    import highspy
    assert not hasattr(highspy, "__version__")
    assert read_stamp.module_version("highspy") == importlib.metadata.version("highspy")
    assert read_stamp.module_version("numpy") == importlib.metadata.version("numpy")


def test_a_fresh_entry_that_fails_its_checksum_is_an_error(root, monkeypatch):
    real = os.replace

    def corrupting(source, destination):
        data = Path(source).read_bytes()
        Path(source).write_bytes(data[:-1] + bytes([data[-1] ^ 0xFF]))      # always a changed byte (the body is random)
        real(source, destination)

    monkeypatch.setattr(disk_cache.os, "replace", corrupting)
    with pytest.raises(RuntimeError, match="does not match its checksum"):
        disk_cache.payload("n", RANDOM, (16,))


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
    fresh = shared._split_corpus_payloads(shared._build_corpus_payloads(["frontier_zero"], False))
    builder = f"{shared.__name__}:_build_corpus_payloads"
    built = shared._split_corpus_payloads(disk_cache.payload("corpus-test", builder, (["frontier_zero"], False)))
    monkeypatch.setattr(disk_cache.subprocess, "run", None)     # a second build would fail: this must be a hit
    hit = shared._split_corpus_payloads(disk_cache.payload("corpus-test", builder, (["frontier_zero"], False)))
    assert canonical(hit) == canonical(built) == canonical(fresh)
    queries, failed = shared.collect(["frontier_zero"], False)      # the corpus is the graph's whole grid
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


def test_the_builtin_sweeps_and_helper_grid_are_units_only_when_built():
    extras = {*shared._BUILTIN_SWEEPS, "helper_queries"}
    graphs = ["frontier_delta_rule", "frontier_hyper_residual"]
    assert not extras & set(shared._units(graphs, False)) and extras <= set(shared._units(graphs, True))


def test_a_build_in_runs_equals_one_run(monkeypatch):
    """Building one task per unit equals building one run, over units of every kind: graph cells, builtin sweeps and the
    helper grid (cheap ones: the partition reads no unit's content)."""
    monkeypatch.setattr(shared, "_BUILTIN_SWEEPS", {name: shared._BUILTIN_SWEEPS[name]
                                                    for name in ("mlp2_relu_adam", "cat_norm_adam")})
    graphs = ["frontier_zero", "frontier_mix_keyed", "frontier_stop_gradient", "frontier_depth_read"]
    units = shared._units(graphs, True)
    assert len(units) > 2 * 2          # several runs
    assert {"cell" if isinstance(u, tuple) else "frontier" if u in shared._FRONTIER_UNITS else
            "helpers" if u == "helper_queries" else "builtin" for u in units} == {"cell", "frontier", "builtin", "helpers"}
    serial = shared._split_corpus_payloads(shared._build_corpus_payloads(graphs, True, per_task=10 ** 6))
    parallel = shared._split_corpus_payloads(shared._build_corpus_payloads(graphs, True, per_task=1))
    whole = exact(serial)
    assert exact(parallel) == whole
    assert len(whole[0]) > 1000 and any(taken for _, taken in whole[2])

    def sources(payloads):
        return {id(args[2].output.source) for args, _ in shared._calls_of(payloads[1])}

    assert len(sources(parallel)) == len(sources(serial))
