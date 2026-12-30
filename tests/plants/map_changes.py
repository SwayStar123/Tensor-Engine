"""Path-changing inputs observed inside the installed derive_for boundary (test_premerge)."""
import errno
import functools
import os
import pkgutil
import sys

import pytest
from pathlib import Path

from tensor_engine import ADAM, Graph
from tensor_engine.model_zoo.models import mlp
from tests import cached, derive_cache, disk_cache, read_stamp
from tests.plants.map_mode import File, listing, read, threaded

PLANTS = {}
TRANSIENT = ("link", "hop", "loop", "missing", "plain")
CROSS = ("hidden", "discovery", "entry_type")
LOCAL = ("bytes", "memo", "cwd", "absolute")
SAME = ("same", "restore", "property", "ephemeral", "rename", "handle", "replace")

# Distinct wrappers: one stale history must not make a different fault pass.
@functools.cache
def absolute(path):
    return read(path.absolute())


directories = {"cwd": functools.cache(read), "absolute": absolute}
within = {case: functools.cache(read) for case in SAME}


def configure():
    global resident
    resident = File(relative(Path(os.environ["INPUT"])))
    assert "added" not in listing(resident)
    derive_cache.install("same-run")
    derive_cache.MIN_SECONDS = 0
    disk_cache.ROOT = None if os.environ["PHASE"] == "off" else Path(os.environ["ENTRIES"])


def relative(root):
    # The consumer runs from REPO, the filler from a/. Same relative name in both.
    return Path(root.name) / "b/data"


def is_directory(path):
    with os.scandir(path) as entries:
        return next(entries).is_dir()


def read_link(path):
    try:
        return read(path)
    except OSError as error:
        if error.errno not in (errno.ELOOP, errno.ENOENT):
            raise
        return None


scan = cached.cache(is_directory)
readers = {case: functools.cache(read_link) for case in TRANSIENT if case != "link"}


def transient_change(case, root):
    """The off worker performs the same temporary change, bypassing only the memos."""
    off = os.environ["PHASE"] == "off"
    if case == "link":
        inspect = is_directory if off else scan
        assert not inspect(root / "flags")
        target = root / "target"
        target.rename(root / "save")
        target.mkdir()
        try:
            return inspect(root / "flags")
        finally:
            target.rmdir()
            (root / "save").rename(target)
    reader = read_link if off else readers[case]
    path = root / ("view" if case == "hop" else case)
    assert reader(path) == (None if case in ("loop", "missing") else "a")
    if case != "plain":
        (root / "links").rename(root / "old")
        (root / "new").rename(root / "links")
        try:
            return reader(path) == "b"
        finally:
            (root / "links").rename(root / "new")
            (root / "old").rename(root / "links")
    path.write_text("b")
    try:
        return reader(path) == "b"
    finally:
        path.write_text("a")


def changed(case, root):
    if case in TRANSIENT:
        return transient_change(case, root / "alias")
    if case == "control":
        return False
    if case == "hidden":
        return ".ready" in os.listdir(root / "flags")
    if case == "discovery":
        directory = str(root / "pkg")
        sys.path.append(directory)
        try:
            return bool(list(pkgutil.iter_modules([directory])))
        finally:
            sys.path.pop()
    if case == "entry_type":
        with os.scandir(root / "entries") as entries:
            return any(entry.is_dir() for entry in entries)
    if case == "bytes":
        return read(root / "raw") == "b"
    reader = directories.get(case, threaded)
    if os.environ["PHASE"] == "off":
        reader = read
    return reader(relative(root) if case in directories else root / "data") == "b"


class Probe(Graph):
    def reaching(self, *args, **kwargs):
        case = self.case
        print("EXEC", case)
        second = changed(case, Path(os.environ["INPUT"]))
        assert (read_stamp.REPO / ("AGENTS.md" if second else "CLAUDE.md")).read_bytes()
        return super().reaching(*args, **kwargs)


def derive(case):
    from tensor_engine import derive_for
    graph = mlp(depth=0)
    graph.__class__ = Probe
    graph.case = case
    assert derive_for(graph, ADAM).params


def transient_probe(case):
    cache = disk_cache.ROOT
    before = set(cache.rglob("*.pkl")) if cache else None
    derive(case)
    if cache:
        assert set(cache.rglob("*.pkl")) == before    # no ambiguous capture may escape


def prime(monkeypatch):
    # Populate ubiquitous solver memos before the first changing input, in every worker.
    monkeypatch.setattr(disk_cache, "ROOT", None)
    derive("control")


def prepare(case, monkeypatch):
    root = Path(os.environ["INPUT"])
    if case in directories:
        monkeypatch.chdir(root / "a")
        assert directories[case](relative(root)) == "a"
    else:
        derive(case)


def consume(case, monkeypatch):
    root = Path(os.environ["INPUT"])
    if os.environ["PHASE"] == "off":
        pass    # the fresh oracle starts with the new bytes
    elif case == "bytes":
        path = root / "raw"
        before = path.stat()
        path.write_text("b")
        os.utime(path, ns=(before.st_atime_ns, before.st_mtime_ns))
    elif case == "memo":
        (root / "data").write_text("b")
    print("CONSUME", case)
    derive(case)


def same_bucket(case):
    root = Path(os.environ["INPUT"])
    path = root / ("a/data" if case == "rename" else case)
    warm = os.environ["PHASE"] != "off"
    if not warm:
        reader = read     # independent worker begins at the point of consumption
    elif case == "property":
        owner = File(path)

        def reader(path):
            return owner.text
    elif case == "ephemeral":
        reader = functools.cache(read)
    else:
        reader = within[case]
    if warm and case in ("handle", "replace"):
        stage = path if case == "handle" else path.with_name("stage")
        with stage.open("wb", buffering=0) as writer:
            writer.write(b"a")
            if stage != path:
                stage.replace(path)
            assert reader(path) == "a"
            writer.seek(0)
            writer.write(b"b")
            if reader(path) == "b":
                assert (read_stamp.REPO / "AGENTS.md").read_bytes()
            writer.seek(0)
            writer.write(b"a")
        return
    if warm:
        assert reader(path) == "a"
        if case == "rename":
            path.parent.rename(root / "away")
        else:
            path.write_text("b")
    try:
        changed = reader(path) == "b"
    except FileNotFoundError:
        assert case == "rename"
        changed = True
    if changed:
        assert (read_stamp.REPO / "AGENTS.md").read_bytes()
    del reader
    if warm and case == "restore":
        path.write_text("a")
    if warm and case == "rename":
        (root / "away").rename(path.parent)


def clean():
    directory = Path(os.environ["INPUT"]) / "b"
    assert read(directory / "data") == "b"
    directory.mkdir(exist_ok=True)   # like an import ensuring its bytecode directory
    assert read(read_stamp.REPO / "README.md")


def late():
    import types
    module = types.ModuleType("tests.after_collection")
    module.__file__ = __file__
    sys.modules[module.__name__] = module
    exec(compile("memo = {}", __file__, "exec"), vars(module))


@pytest.fixture(scope="module")
def transient():
    return [functools.cache(read)]


def release(transient):
    reader = transient.pop()
    path = Path(os.environ["INPUT"]) / "short"
    assert reader(path) == "a"
    path.write_text("b")
    if reader(path) == "b":
        assert (read_stamp.REPO / "AGENTS.md").read_bytes()
    del reader


def local_table():
    root = Path(os.environ["INPUT"])
    data = File(root / "entries/node")
    assert "added" not in listing(data)
    path = root / "entries/added"
    path.touch()
    if "added" in listing(data):
        assert (read_stamp.REPO / "AGENTS.md").read_bytes()
    path.unlink()


def shifted_table(monkeypatch):
    monkeypatch.chdir(Path(os.environ["INPUT"]) / "a")
    if "added" in listing(resident):
        assert (read_stamp.REPO / "AGENTS.md").read_bytes()


def via_fd():
    root = Path(os.environ["INPUT"])
    path = root / "a/data"
    reader = functools.cache(read)
    assert reader(path) == "a"
    fd = os.open(root, os.O_RDONLY)
    try:
        os.rename("a", "away", src_dir_fd=fd, dst_dir_fd=fd)
        try:
            reader(path)
        except FileNotFoundError:
            assert (read_stamp.REPO / "AGENTS.md").read_bytes()
        os.rename("away", "a", src_dir_fd=fd, dst_dir_fd=fd)
    finally:
        os.close(fd)
