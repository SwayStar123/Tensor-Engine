"""A real cached derivation in test_premerge's isolated map run, including a hit stripped of its dependencies."""
import functools
import sys
import tempfile
from pathlib import Path

from tests import cached, derive_cache, disk_cache, read_stamp

PLANTS = {}     # the differential oracle is the uncached unit, not a verdict in test_plants.SOURCES


@cached.cache
def reading():
    from tests import slope_null
    return slope_null.log_slope((1.0, 2.0), (1.0, 2.0))


@functools.cache
def indirect():
    return reading()


def compute():
    from tensor_engine import ADAM, derive_for
    from tensor_engine.model_zoo.models import mlp
    compute.calls += 1
    assert indirect() > 0
    read_stamp.merge(read_stamp.REPO, {"files": ["docs/todo.md"], "versions": {}})
    return len(derive_for(mlp(depth=0), ADAM).params)


compute.calls = 0


def probe(mode, monkeypatch):
    from tests import map_mode
    monkeypatch.setattr(disk_cache, "ROOT", map_mode.DIR.parent / "cache")
    monkeypatch.setattr(derive_cache, "MIN_SECONDS", 0)
    if mode == "off":
        monkeypatch.setattr(disk_cache, "ROOT", None)
        indirect.cache_clear()
        cached.clear()
    if mode == "plant":
        monkeypatch.setattr(map_mode, "replay", lambda record: None)
    before = compute.calls
    assert derive_cache.wrap(compute)() > 0
    assert compute.calls - before == int(mode in ("cold", "off")), mode


def read(path):
    return path.read_text()


def invalidations(tmp_path, monkeypatch):
    monkeypatch.setattr(disk_cache, "ROOT", tmp_path)
    monkeypatch.setattr(derive_cache, "MIN_SECONDS", 0)
    shared = derive_cache.wrap(read)
    with tempfile.TemporaryDirectory(dir=read_stamp.REPO) as folder:
        path = Path(folder) / "data"
        path.write_text("before")
        assert shared(path) == "before"
        entry, = tmp_path.rglob("*.pkl")
        path.write_text("changed")
        assert shared(path) == "changed"
        derive_cache.store(entry, False, "without attribution", ())
        assert shared(path) == "changed"
        assert entry.read_bytes().startswith(derive_cache.MAPPED)


def fork():
    sys.audit("os.fork")    # the event, not a second pytest process


def forked(tmp_path, monkeypatch):
    monkeypatch.setattr(disk_cache, "ROOT", tmp_path)
    monkeypatch.setattr(derive_cache, "MIN_SECONDS", 0)
    derive_cache.wrap(fork)()
    assert not list(tmp_path.rglob("*.pkl"))
