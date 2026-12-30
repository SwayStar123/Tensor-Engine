"""A real cached derivation in test_premerge's isolated map run, including a hit stripped of its dependencies."""
import _thread
import functools
import gc
import os
import runpy
import subprocess
import threading
import sys
import tempfile
import weakref
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path

import pytest

from tensor_engine.defn import memo

from tests import cached, derive_cache, disk_cache, read_stamp, slope_null

PLANTS = {}     # the differential oracle is the uncached unit, not a verdict in test_plants.SOURCES


@cached.cache
def reading():
    return slope_null.log_slope((1.0, 2.0), (1.0, 2.0))


@functools.cache
def indirect():
    return reading()


class Input:
    def __init__(self):
        self.depth = 0

    @functools.cached_property
    def pair(self):
        return [self.depth, self.depth]

    @functools.cached_property
    def size(self):
        read_stamp.merge(read_stamp.REPO, {"files": ["docs/todo.md"], "versions": {}})
        return self.depth


_table = {}


def lookup():
    if not _table:
        _table["read"] = (read_stamp.REPO / "README.md").read_text()
    return _table["read"]


def compute(data):
    from tensor_engine import ADAM, derive_for
    from tensor_engine.model_zoo.models import mlp
    compute.calls += 1
    assert indirect() > 0 and lookup()
    return len(derive_for(mlp(depth=data.size), ADAM).params)


compute.calls = 0


def probe(mode, monkeypatch):
    from tests import map_mode
    monkeypatch.setattr(disk_cache, "ROOT", map_mode.DIR.parent / "cache")
    monkeypatch.setattr(derive_cache, "MIN_SECONDS", 0)
    data = Input()
    if mode == "cold":
        assert lookup()
        assert data.size == 0    # producer has a filled argument memo; consumer doesn't
    if mode == "off":
        monkeypatch.setattr(disk_cache, "ROOT", None)
    if mode == "plant":
        monkeypatch.setattr(map_mode, "replay", lambda record: None)
    if mode == "no_lines":
        replay = map_mode.replay

        def paths_only(record):
            record.lines = dict.fromkeys(record.lines, 0)
            replay(record)
        monkeypatch.setattr(map_mode, "replay", paths_only)
    before = compute.calls
    assert derive_cache.wrap(compute)(data) > 0
    assert compute.calls - before == int(mode in ("cold", "off")), mode
    # Compare line observations before projection to paths in the worker JSON.
    bucket = map_mode._stack[-1]
    map_mode._pause(bucket)      # include any import-time cache fills on the uncached path too
    bucket.start()
    lines = bucket.record.lines.get("tensor_engine/solve.py", 0)
    (map_mode.DIR.parent / mode).write_text(hex(lines))


def read(path):
    with open(os.fsencode(path), "rb") as file:
        return file.read().decode()


def child_read(path):
    return subprocess.check_output([sys.executable, "-c", "import sys; print(open(sys.argv[1]).read())", str(path)]).strip()


def child(path):
    value = child_read(path)
    path.write_text("changed by parent")
    return value


def disk_build(path):
    return bytes(disk_cache.payload("edit", "builder:rewrite", (str(path),), {"PYTHONPATH": str(path.parent)}))


def deleted_input(path):
    return bytes(disk_cache.payload("delete", "builder:delete", (str(path),), {"PYTHONPATH": str(path.parent)}))


def invalidations(tmp_path, monkeypatch):
    monkeypatch.setattr(disk_cache, "ROOT", tmp_path)
    monkeypatch.setattr(derive_cache, "MIN_SECONDS", 0)
    shared = derive_cache.wrap(read)
    with tempfile.TemporaryDirectory(dir=read_stamp.REPO) as folder:
        path = Path(folder) / "data"
        path.write_text("before")
        assert shared(path) == "before"
        entry, = tmp_path.rglob("*.pkl")
        derive_cache.store(entry, False, "without attribution", ())
        assert shared(path) == "before"
        assert entry.read_bytes().startswith(derive_cache.MAPPED)
        path.write_text("changed")
        assert shared(path) == "changed"
        path.with_name("builder.py").write_text(
            "from pathlib import Path\ndef rewrite(path):\n    value = Path(path).read_bytes()\n"
            "    Path(path).write_text('disk edit')\n    return value\n"
            "def fail(path):\n    raise ValueError(Path(path).read_text())\n"
            "def delete(path):\n    value = Path(path).read_bytes()\n    Path(path).unlink()\n    return value\n")
        through_disk = derive_cache.wrap(disk_build)
        assert through_disk(path) == b"changed"
        assert not list(tmp_path.rglob("*.bin"))
        assert through_disk(path) == b"disk edit"
        through_delete = derive_cache.wrap(deleted_input)
        assert through_delete(path) == b"disk edit"
        assert not list(tmp_path.rglob("*.bin"))
        with pytest.raises(RuntimeError, match="FileNotFoundError"):
            through_delete(path)
        path.write_text("disk edit")
        through_child = derive_cache.wrap(child)
        assert through_child(path) == b"disk edit"
        assert through_child(path) == b"changed by parent"
        with pytest.raises(RuntimeError, match="changed by parent"):
            disk_cache.payload("failure", "builder:fail", (str(path),), {"PYTHONPATH": str(path.parent)})


def fork():
    sys.audit("os.fork")    # the event, not a second pytest process


def forked(tmp_path, monkeypatch):
    monkeypatch.setattr(disk_cache, "ROOT", tmp_path)
    monkeypatch.setattr(derive_cache, "MIN_SECONDS", 0)
    derive_cache.wrap(fork)()
    assert not list(tmp_path.rglob("*.pkl"))


class File:
    def __init__(self, path):
        self.path = path

    def read(self):
        return self.path.read_text()

    text = functools.cached_property(functools.partial(read))


def text(data):
    return data.text


imported = functools.cache(functools.partial(text))


def lazy(data):
    return imported(data)


from_child = functools.cache(child_read)


def collection_hit(tmp_path, monkeypatch, data):
    monkeypatch.setattr(disk_cache, "ROOT", tmp_path)
    monkeypatch.setattr(derive_cache, "MIN_SECONDS", 0)
    shared = derive_cache.wrap(lazy)
    assert shared(data) == "a"
    assert list(tmp_path.rglob("*.pkl"))
    data.path.write_text("changed")
    assert shared(File(data.path)) == "changed"
    data.path.write_text("a")


def delayed(path):
    return from_child(path)


def collection_child(tmp_path, monkeypatch, path):
    monkeypatch.setattr(disk_cache, "ROOT", tmp_path)
    monkeypatch.setattr(derive_cache, "MIN_SECONDS", 0)
    assert derive_cache.wrap(delayed)(path) == b"a"
    assert not list(tmp_path.rglob("*.pkl"))


@memo.fact
def fact(path):
    return read(path)


@functools.cache
def scoped(path):
    return fact(path)


threaded = functools.cache(read)
other = functools.cache(read)


@functools.cache
def delegated(path):
    with ThreadPoolExecutor(1) as pool:
        return pool.submit(path.read_text).result()


def prewarm(path):
    with memo.scope():
        assert fact(path) == scoped(path) == "a"
    with ThreadPoolExecutor(1) as pool:
        assert pool.submit(threaded, path).result() == "a"
    assert other(path.with_name("second")) == "b"
    assert delegated(path) == "a"


def root_listing(name):
    return name in os.listdir(read_stamp.REPO)


def inherited(name):
    read_stamp.merge(read_stamp.REPO, {"files": ["."], "versions": {}})
    return (read_stamp.REPO / name).exists()


def root_change(tmp_path, monkeypatch):
    monkeypatch.setattr(disk_cache, "ROOT", tmp_path)
    monkeypatch.setattr(derive_cache, "MIN_SECONDS", 0)
    with tempfile.TemporaryDirectory(dir=read_stamp.REPO) as folder:
        name = Path(folder).name
        readers = [derive_cache.wrap(f) for f in (root_listing, inherited)]
        assert all(reader(name) for reader in readers)
    assert not any(reader(name) for reader in readers)


def use_reader(path):
    return use_reader.reader(path)


def library_reader(tmp_path, monkeypatch):
    monkeypatch.setattr(disk_cache, "ROOT", tmp_path)
    monkeypatch.setattr(derive_cache, "MIN_SECONDS", 0)
    use_reader.reader = functools.cache(Path.read_text)
    with tempfile.TemporaryDirectory(dir=read_stamp.REPO) as folder:
        path = Path(folder) / "data"
        path.write_text("a")
        assert use_reader.reader(path) == "a"
        shared = derive_cache.wrap(use_reader)
        assert shared(path) == "a"
        path.write_text("changed")
        use_reader.reader.cache_clear()
        assert shared(path) == "changed"


def uncached_worker():
    return "on worker"


def joined():
    with ThreadPoolExecutor(1) as pool:
        return pool.submit(uncached_worker).result()


@functools.cache
def from_table(data):
    return lookup()


def collection_lookup(data):
    return from_table(data)


def prefix_hit(tmp_path, monkeypatch, data):
    monkeypatch.setattr(disk_cache, "ROOT", tmp_path)
    monkeypatch.setattr(derive_cache, "MIN_SECONDS", 0)
    assert derive_cache.wrap(collection_lookup)(data)


_resident = OrderedDict()


def listing(data):
    if data not in _resident:
        _resident[data] = os.listdir(data.path.parent)
    return _resident[data]


def populate(data):
    with ThreadPoolExecutor(1) as pool:
        _resident[data] = pool.submit(os.listdir, data.path.parent).result()


def from_disk(data, root):
    data.path.with_name("__pycache__").mkdir()     # avoid modifying the listed directory on import
    data.path.with_name("list_builder.py").write_text(
        "import os\nos.chdir(os.path.dirname(__file__))\nnames = os.listdir()\n"
        "def listing(directory): return ' '.join(names).encode()\n")
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(disk_cache, "ROOT", root)
        env = {"PYTHONPATH": str(data.path.parent)}
        args = "list", "list_builder:listing", (str(data.path.parent),), env
        disk_cache.payload(*args)
        assert list(root.rglob("*.bin"))
        _resident[data] = bytes(disk_cache.payload(*args)).decode().split()


def resident_hit(tmp_path, monkeypatch, data):
    monkeypatch.setattr(disk_cache, "ROOT", tmp_path)
    monkeypatch.setattr(derive_cache, "MIN_SECONDS", 0)
    shared = derive_cache.wrap(listing)
    assert "added" not in shared(data)
    assert list(tmp_path.rglob("*.pkl"))
    data.path.with_name("added").touch()
    # Same owner: the stale dictionary survives the outer miss. Even restoring the
    # directory before teardown must not leave the consumer with an exact record.
    if "added" in shared(data):
        (read_stamp.REPO / "AGENTS.md").read_bytes()
    assert "added" in shared(File(data.path))
    data.path.with_name("added").unlink()


def raw_worker(event):
    event.set()


def lifetime(held=[functools.cache(read)]):
    wrapper = weakref.ref(held.pop())
    data = Input()
    assert data.pair == [0, 0]
    ref = weakref.ref(data)
    del data
    gc.collect()
    if ref() is None and wrapper() is None:
        (read_stamp.REPO / "AGENTS.md").read_text()


def child_memo(data):
    if data not in _resident:
        _resident[data] = from_child(data.path)
    return _resident[data]


def child_resident(tmp_path, monkeypatch, data):
    monkeypatch.setattr(disk_cache, "ROOT", tmp_path)
    monkeypatch.setattr(derive_cache, "MIN_SECONDS", 0)
    shared = derive_cache.wrap(child_memo)
    assert shared(data) == b"a"
    assert not list(tmp_path.rglob("*.pkl"))
    data.path.write_text("changed")
    from_child.cache_clear()
    assert shared(File(data.path)) == b"changed"


def populate_from_worker(data):
    from tests import map_mode
    assert map_mode._prefix.complete
    with ThreadPoolExecutor(1) as pool:
        command = [sys.executable, "-c", "import sys; print(open(sys.argv[1]).read())", str(data.path)]
        _resident[data] = pool.submit(subprocess.check_output, command).result().strip()
    assert not map_mode._prefix.complete


_prior = {}


class Deferred:
    def __init__(self, path):
        self.path = path

    @functools.cached_property
    def text(self):
        if self.path not in _prior:
            _prior[self.path] = self.path.read_text()
        return _prior[self.path]


def before_fixture(request):
    path = Path(tempfile.mkdtemp(dir=read_stamp.REPO)) / "source"
    path.write_text("before")
    _prior[path] = path.read_text()
    assert request.getfixturevalue("held").text == "before"


@pytest.fixture(scope="session")
def held():
    data = Deferred(next(iter(_prior)))
    assert data.text == "before"     # fill inside the wider fixture, not in its caller
    yield data
    data.path.unlink()
    data.path.parent.rmdir()


def after_fixture(held, tmp_path, monkeypatch):
    assert not _prior
    monkeypatch.setattr(disk_cache, "ROOT", tmp_path)
    monkeypatch.setattr(derive_cache, "MIN_SECONDS", 0)
    shared = derive_cache.wrap(text)
    assert shared(held) == "before"
    assert list(tmp_path.rglob("*.pkl"))
    held.path.write_text("after")
    assert shared(Deferred(held.path)) == "after"


def failed_import(path, root):
    from tests import map_mode
    path.with_name("bad_builder.py").write_text(
        "from pathlib import Path\ndef fail(path): raise ValueError(Path(path).read_text())\n")
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(disk_cache, "ROOT", root)
        with pytest.raises(RuntimeError, match="bad input"):
            disk_cache.payload("bad", "bad_builder:fail", (str(path),), {"PYTHONPATH": str(path.parent)})
    assert path.relative_to(read_stamp.REPO).as_posix() in map_mode._prefix.reads
    _prior[path] = "caught"


def opposite(held, tmp_path, monkeypatch):
    monkeypatch.setattr(disk_cache, "ROOT", tmp_path)
    monkeypatch.setattr(derive_cache, "MIN_SECONDS", 0)
    shared = derive_cache.wrap(text)
    assert shared(Deferred(held.path)) == "after"
    assert list(tmp_path.rglob("*.pkl"))
    assert shared(held) == "before"     # its retained property did not change when the file changed


def items(path):
    return os.listdir(path)


def optional(path):
    try:
        return read(path)
    except FileNotFoundError:
        return None


def replacements(tmp_path, monkeypatch):
    monkeypatch.setattr(disk_cache, "ROOT", tmp_path)
    monkeypatch.setattr(derive_cache, "MIN_SECONDS", 0)
    contents, children = derive_cache.wrap(read), derive_cache.wrap(items)
    with tempfile.TemporaryDirectory(dir=read_stamp.REPO) as folder:
        file, directory = Path(folder) / "file", Path(folder) / "dir"
        file.touch()
        directory.mkdir()
        assert contents(file) == "" and children(directory) == []
        absent = derive_cache.wrap(optional)
        assert absent(directory / "absent") is None
        assert len(list(tmp_path.rglob("*.pkl"))) == 3
        file.unlink()
        file.mkdir()
        directory.rmdir()
        directory.touch()
        with pytest.raises(OSError):
            contents(file)
        with pytest.raises(OSError):
            children(directory)
        with pytest.raises(NotADirectoryError):
            absent(directory / "absent")


def stage_helper():
    """Create the source and input before the unit that imports them (no writer in that unit)."""
    folder = tempfile.TemporaryDirectory(dir=read_stamp.REPO)
    path = Path(folder.name) / "late_helper.py"
    path.with_name("input").write_text("a")
    path.write_text("from tests.plants.map_mode import File, Path, Input, compute, derive_cache\n"
                    "data = File(Path(__file__).with_name('input'))\ntable = {data: data.path.read_text()}\n"
                    "enabled = False\nassert derive_cache.wrap(compute)(Input()) > 0\nenabled = True\n"
                    "def read(x): return table[x] if x in table else x.path.read_text()\n")
    return folder


def load_helper(folder, tmp_path, monkeypatch):
    import importlib
    import tests
    monkeypatch.setattr(sys, "dont_write_bytecode", True)
    monkeypatch.setattr(disk_cache, "ROOT", tmp_path)
    monkeypatch.setattr(tests, "__path__", [folder.name, *tests.__path__])
    module = importlib.import_module("tests.late_helper")
    module.folder = folder
    monkeypatch.setattr(module, "enabled", False)
    assert derive_cache.wrap(compute)(Input()) > 0      # not a restoration baseline


def use_helper(tmp_path, monkeypatch):
    monkeypatch.setattr(disk_cache, "ROOT", tmp_path)
    monkeypatch.setattr(derive_cache, "MIN_SECONDS", 0)
    module = sys.modules["tests.late_helper"]
    shared = derive_cache.wrap(module.read)
    try:
        assert module.enabled
        assert shared(module.data) == "a"
        assert list(tmp_path.rglob("*.pkl"))
        module.data.path.write_text("changed")
        assert shared(File(module.data.path)) == "changed"
    finally:
        module.folder.cleanup()


def retain(data):
    import types
    data = File(data.path)
    module = types.ModuleType("tests.retained")
    data.path.write_text("during import")
    module.table = {data: data.path.read_text()}
    sys.modules[module.__name__] = module
    data.path.write_text("a")


def retained(data):
    table = sys.modules["tests.retained"].table
    return table[data] if data in table else data.path.read_text()


def conflict(tmp_path, monkeypatch):
    monkeypatch.setattr(disk_cache, "ROOT", tmp_path)
    monkeypatch.setattr(derive_cache, "MIN_SECONDS", 0)
    shared = derive_cache.wrap(retained)
    data, = sys.modules["tests.retained"].table
    assert shared(data) == "during import"
    assert not list(tmp_path.rglob("*.pkl"))
    assert shared(File(data.path)) == "a"


class Payload(list):
    @functools.cached_property
    def text(self):
        return self[0].read_text()


class Parent(File):
    @functools.cached_property
    def child(self):
        return File(self.path)


def child_text(data):
    return data.child.text


class Slotted(File):
    __slots__ = ("path",)


class Nested(File):
    @functools.cached_property
    def again(self):
        return self.text


def again(data):
    return data.again


def moved_owner(tmp_path, monkeypatch):
    monkeypatch.setattr(disk_cache, "ROOT", tmp_path)
    monkeypatch.setattr(derive_cache, "MIN_SECONDS", 0)
    shared = derive_cache.wrap(text)
    with tempfile.TemporaryDirectory(dir=read_stamp.REPO) as folder:
        first, second = Path(folder) / "a", Path(folder) / "b"
        first.write_text("first")
        second.write_text("second")
        held = File(first)
        assert held.text == "first"
        held.path = second
        assert shared(held) == "first"
        for path in (first, second):
            slotted = Slotted(path)
            assert slotted.text == shared(slotted) == path.read_text()
        for path in (first, second, first):
            payload = Payload([path])
            assert payload.text == shared(payload) == path.read_text()
        assert not list(tmp_path.rglob("*.pkl"))
        assert shared(File(second)) == "second"
        assert list(tmp_path.rglob("*.pkl"))
        assert shared(held) == "first"

        nested = Nested(first)
        assert nested.text == "first"
        nested.path = second
        assert nested.again == "first"
        del nested.text
        other = derive_cache.wrap(again)
        assert other(nested) == "first"
        assert other(Nested(second)) == "second"



def returned_child(tmp_path, monkeypatch):
    monkeypatch.setattr(disk_cache, "ROOT", tmp_path)
    monkeypatch.setattr(derive_cache, "MIN_SECONDS", 0)
    with tempfile.TemporaryDirectory(dir=read_stamp.REPO) as folder:
        first, second = Path(folder) / "a", Path(folder) / "b"
        first.write_text("first")
        second.write_text("second")
        parent = Parent(second)
        parent.child.path = first
        assert parent.child.text == "first"
        parent.child.path = second
        indirect = derive_cache.wrap(child_text)
        assert indirect(parent) == "first"
        assert indirect(Parent(second)) == "second"


@pytest.fixture(scope="module")
def patched_late():
    import types
    module = types.ModuleType("tests.during_fixture")
    module.enabled = True
    sys.modules[module.__name__] = module
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(module, "enabled", False)
        yield module


def build_child_errors(tmp_path, monkeypatch):
    monkeypatch.setattr(disk_cache, "ROOT", tmp_path)
    monkeypatch.setattr(derive_cache, "MIN_SECONDS", 0)
    with tempfile.TemporaryDirectory(dir=read_stamp.REPO) as folder:
        path = Path(folder) / "nested_builder.py"
        path.write_text(
            "import os\nfrom pathlib import Path\nfrom tests import disk_cache\n"
            "def read(key): return Path(key).read_bytes()\n"
            "def inner(key): raise ValueError(Path(key).read_text())\n"
            "def outer(key):\n    try: disk_cache.payload('inner', 'nested_builder:inner', (key,))\n"
            "    except RuntimeError: return b'caught'\n"
            "def fork(key):\n    pid = os.fork()\n    if not pid:\n        Path(key).read_text()\n"
            "        os._exit(0)\n    os.waitpid(pid, 0)\n    return b'fork'\n")
        for case in ("outer", "fork") if hasattr(os, "fork") else ("outer",):
            value = disk_cache.payload(case, f"nested_builder:{case}", (str(path),), {"PYTHONPATH": folder})
            assert bytes(value) == (b"caught" if case == "outer" else b"fork")
            assert not list(tmp_path.rglob("*.bin"))

        if os.name == "posix":
            link = path.with_name("link")
            first, second = path.with_name("first"), path.with_name("second")
            first.write_bytes(b"a")
            second.write_bytes(b"b")

            def through_link():
                return bytes(disk_cache.payload("link", "nested_builder:read", (str(link),), {"PYTHONPATH": folder}))

            link.symlink_to(first)
            assert through_link() == b"a"
            assert list(tmp_path.rglob("*.bin"))
            link.unlink()
            link.symlink_to(second)
            assert through_link() == b"b"
            link.unlink()
            with pytest.raises(RuntimeError, match="FileNotFoundError"):
                through_link()

            parent = path.with_name("sub")
            (parent / "deeper").mkdir(parents=True)
            link.symlink_to(parent / "deeper")
            path.with_name("input").write_text("lexical")
            (parent / "input").write_text("actual")
            route = link / ".." / "input"
            shared = derive_cache.wrap(read)

            def built():
                return bytes(disk_cache.payload("route", "nested_builder:read", (str(route),), {"PYTHONPATH": folder}))

            assert shared(route) == "actual" and built() == b"actual"
            (parent / "input").write_text("edited target")
            assert shared(route) == "edited target" and built() == b"edited target"


@functools.cache
def make(path):
    return File(path)


def via_factory(path):
    return make(path).text


def factory(tmp_path, monkeypatch):
    monkeypatch.setattr(disk_cache, "ROOT", tmp_path)
    monkeypatch.setattr(derive_cache, "MIN_SECONDS", 0)
    with tempfile.TemporaryDirectory(dir=read_stamp.REPO) as folder:
        first, second = Path(folder) / "a", Path(folder) / "b"
        first.write_text("first")
        second.write_text("second")
        data = make(second)
        data.path = first
        assert data.text == "first"
        data.path = second
        shared = derive_cache.wrap(via_factory)
        assert shared(second) == "first"
        assert not list(tmp_path.rglob("*.pkl"))
        make.cache_clear()
        assert shared(second) == "second"


def aliases(tmp_path, monkeypatch):
    if os.name != "posix":
        return
    monkeypatch.setattr(disk_cache, "ROOT", tmp_path)
    monkeypatch.setattr(derive_cache, "MIN_SECONDS", 0)
    with tempfile.TemporaryDirectory(dir=read_stamp.REPO) as folder:
        first, second = Path(folder) / "a", Path(folder) / "b"
        first.write_text("first")
        second.write_text("second")
        link = tmp_path / "outside"
        link.symlink_to(first)
        shared = derive_cache.wrap(read)
        assert shared(second) == "second"
        assert len(list(tmp_path.rglob("*.pkl"))) == 1
        assert shared(link) == "first"
        first.write_text("edited")
        assert shared(link) == "edited"
        link.unlink()
        link.symlink_to(second)
        assert shared(link) == "second"
        assert len(list(tmp_path.rglob("*.pkl"))) == 1
        (Path(folder) / "alias_reader.py").write_text("from pathlib import Path\ndef read(key): return Path(key).read_bytes()\n")
        assert bytes(disk_cache.payload("alias", "alias_reader:read", (str(link),), {"PYTHONPATH": folder})) == b"second"
        assert not list(tmp_path.rglob("*.bin"))


def factory_before_restore(tmp_path, monkeypatch):
    monkeypatch.setattr(disk_cache, "ROOT", tmp_path)
    monkeypatch.setattr(derive_cache, "MIN_SECONDS", 0)
    with tempfile.TemporaryDirectory(dir=read_stamp.REPO) as folder:
        first, second = Path(folder) / "a", Path(folder) / "b"
        first.write_text("first")
        second.write_text("second")
        data = make(second)
        data.path = first
        assert data.text == "first"
        assert derive_cache.wrap(via_factory)(second) == "first"
        assert not list(tmp_path.rglob("*.pkl"))
        data.path = second
        make.cache_clear()


def build_key(data):
    if data not in _resident:
        _resident[data] = disk_cache.build_key([data.path])
    return _resident[data]


def key_hit(tmp_path, monkeypatch, data):
    monkeypatch.setattr(disk_cache, "ROOT", tmp_path)
    monkeypatch.setattr(derive_cache, "MIN_SECONDS", 0)
    shared = derive_cache.wrap(build_key)
    before = shared(data)
    assert list(tmp_path.rglob("*.pkl"))
    data.path.write_text("changed")
    assert shared(File(data.path)) != before
    data.path.write_text("a")


def through_scope(path):
    return scoped(path)


cached_key = functools.cache(disk_cache.build_key)


def through_key(path):
    return cached_key((path,))


def machinery_hit(tmp_path, monkeypatch, path):
    from tests import map_mode
    monkeypatch.setattr(disk_cache, "ROOT", tmp_path)
    monkeypatch.setattr(derive_cache, "MIN_SECONDS", 0)
    shared = derive_cache.wrap(through_key)
    before = shared(path)
    assert list(tmp_path.rglob("*.pkl"))
    assert path.relative_to(read_stamp.REPO).as_posix() in map_mode._stack[-1].record.reads
    path.write_text("changed")
    cached_key.cache_clear()
    assert shared(path) != before


def warm_list(directory):
    args = "list", "list_builder:listing", (str(directory),), {"PYTHONPATH": str(directory)}
    return bytes(disk_cache.payload(*args)).decode().split()


def list_hit(root, monkeypatch, path):
    monkeypatch.setattr(disk_cache, "ROOT", root)
    monkeypatch.setattr(derive_cache, "MIN_SECONDS", 0)
    shared = derive_cache.wrap(warm_list)
    assert "added" not in shared(path.parent)
    assert list(root.rglob("*.pkl"))    # a real disk hit inside a published entry
    path.with_name("added").touch()
    assert "added" in shared(path.parent)
    path.with_name("added").unlink()


def implicit():
    implicit.calls += 1
    with os.scandir() as entries:
        return sorted(item.name for item in entries)


def byte_names():
    return sorted(os.listdir(b"."))


def spellings(tmp_path, monkeypatch):
    from tests import map_mode
    monkeypatch.setattr(disk_cache, "ROOT", tmp_path)
    monkeypatch.setattr(derive_cache, "MIN_SECONDS", 0)
    implicit.calls = 0
    folder = Path.cwd()
    assert folder.parent == read_stamp.REPO
    scan, names = derive_cache.wrap(implicit), derive_cache.wrap(byte_names)
    assert scan() == names() == []
    assert scan() == names() == [] and implicit.calls == 1
    assert len(list(tmp_path.rglob("*.pkl"))) == 2
    assert Path(folder).relative_to(read_stamp.REPO).as_posix() in map_mode._stack[-1].record.reads
    Path("added").touch()
    assert scan() == ["added"] and names() == [b"added"]


def relative(directory):
    base = os.open(directory, os.O_RDONLY)
    try:
        fd = os.open("value", os.O_RDONLY, dir_fd=base)
        try:
            return os.read(fd, 16)
        finally:
            os.close(fd)
    finally:
        os.close(base)


def via_disk(directory):
    return bytes(disk_cache.payload("fd", "by_fd:relative", (directory,), {"PYTHONPATH": directory}))


def dirfd(tmp_path, monkeypatch):
    import inspect
    if os.open not in os.supports_dir_fd:
        return
    monkeypatch.setattr(disk_cache, "ROOT", tmp_path)
    monkeypatch.setattr(derive_cache, "MIN_SECONDS", 0)
    with tempfile.TemporaryDirectory(dir=read_stamp.REPO) as folder:
        Path(folder, "by_fd.py").write_text("import os\n" + inspect.getsource(relative))
        direct, built = derive_cache.wrap(relative), derive_cache.wrap(via_disk)
        for value in (b"before", b"edited"):
            Path(folder, "value").write_bytes(value)
            assert direct(folder) == built(folder) == value
            assert not list(tmp_path.rglob("*.pkl")) and not list(tmp_path.rglob("*.bin"))


def open_result(path):
    try:
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW)
    except OSError as error:
        return str(error.errno).encode()
    os.close(fd)
    return b"opened"


def disk_result(path):
    return bytes(disk_cache.payload("result", "reader:open_result", (str(path),), {"PYTHONPATH": str(path.parent)}))


def seed_link(path, root):
    import inspect
    if hasattr(os, "O_NOFOLLOW"):
        path.with_name("reader.py").write_text("import os\n" + inspect.getsource(open_result))
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(disk_cache, "ROOT", root)
            assert disk_result(path) == open_result(path)
            assert list(root.rglob("*.bin"))


def dangling(path, root, monkeypatch):
    if not hasattr(os, "O_NOFOLLOW"):
        return
    monkeypatch.setattr(disk_cache, "ROOT", root)
    monkeypatch.setattr(derive_cache, "MIN_SECONDS", 0)
    direct, via = derive_cache.wrap(open_result), derive_cache.wrap(disk_result)
    missing = direct(path)
    assert via(path) == missing
    assert len(list(root.rglob("*.pkl"))) == 2
    path.symlink_to(path.with_name("absent"))
    assert direct(path) == via(path) == open_result(path) != missing
    path.unlink()


@contextmanager
def isolated_collection_fault():
    """Each plant must independently flip a clean prefix; still publish their real union."""
    from tests import map_mode
    prior = map_mode._prefix
    with pytest.MonkeyPatch.context() as patch:
        fault = map_mode._Record()
        patch.setattr(map_mode, "_prefix", fault)
        yield
        assert not fault.complete
    prior.merge(fault)


def load_untraced():
    from tests import map_mode
    done = threading.Event()
    loaded = []

    def load():
        loaded.append(runpy.run_path("tests/plants/map_mode.py"))
        done.set()

    assert not map_mode._late_exec
    _thread.start_new_thread(load, ())
    assert done.wait(20) and loaded and map_mode._late_exec
    return loaded
