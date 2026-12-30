"""Path-changing inputs observed inside the installed derive_for boundary (test_premerge)."""
import functools
import os
import pkgutil
import sys
from pathlib import Path

from tensor_engine import ADAM, Graph
from tensor_engine.model_zoo.models import mlp
from tests import derive_cache, disk_cache, read_stamp
from tests.plants.map_mode import File, read, threaded

PLANTS = {}
CROSS = ("hidden", "discovery", "entry_type")
LOCAL = ("bytes", "memo", "cwd", "absolute")
SAME = ("same", "restore", "property", "ephemeral", "rename")

# Distinct wrappers: one stale history must not make a different fault pass.
@functools.cache
def absolute(path):
    return read(path.absolute())


directories = {"cwd": functools.cache(read), "absolute": absolute}
within = {case: functools.cache(read) for case in SAME}


def configure():
    derive_cache.install("same-run")
    derive_cache.MIN_SECONDS = 0
    disk_cache.ROOT = None if os.environ["PHASE"] == "off" else Path(os.environ["ENTRIES"])


def relative(root):
    # The consumer runs from REPO, the filler from a/. Same relative name in both.
    return Path(root.name) / "b/data"


def changed(case, root):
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
    path = Path(os.environ["INPUT"]) / case
    if os.environ["PHASE"] == "off":
        reader = read
    elif case == "property":
        owner = File(path)
        def reader(path):
            return owner.text
    elif case == "ephemeral":
        reader = functools.cache(read)
    else:
        reader = within[case]
    if case == "rename":
        live, saved = path.parent / "a", path.parent / "away"
        assert reader(live / "data") == "a"
        live.rename(saved)
        try:
            reader(live / "data")
        except FileNotFoundError:
            assert (read_stamp.REPO / "AGENTS.md").read_bytes()
        finally:
            saved.rename(live)
        return
    assert reader(path) == "a"
    path.write_text("b")
    if reader(path) == "b":
        assert (read_stamp.REPO / "AGENTS.md").read_bytes()
    del reader
    if case == "restore":
        path.write_text("a")


def late():
    import types
    module = types.ModuleType("tests.after_collection")
    module.__file__ = __file__
    sys.modules[module.__name__] = module
    exec(compile("memo = {}", __file__, "exec"), vars(module))
