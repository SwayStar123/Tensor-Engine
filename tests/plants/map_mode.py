"""A real cached derivation in test_premerge's isolated map run, including a hit stripped of its dependencies."""
import functools
from pathlib import Path

from tests import derive_cache, disk_cache, read_stamp

PLANTS = {}     # the differential oracle is the uncached unit, not a verdict in test_plants.SOURCES


@functools.cache
def reading():
    from tests import slope_null
    return slope_null.log_slope((1.0, 2.0), (1.0, 2.0))


def compute():
    from tensor_engine import ADAM, derive_for
    from tensor_engine.model_zoo.models import mlp
    compute.calls += 1
    assert reading() > 0
    read_stamp.merge(read_stamp.REPO, {"files": ["docs/todo.md"], "versions": {}})
    return len(derive_for(mlp(depth=0), ADAM).params)


compute.calls = 0


def probe(mode, monkeypatch):
    from tests import map_mode
    monkeypatch.setattr(disk_cache, "ROOT", Path(map_mode.DIR).parent / "cache")
    monkeypatch.setattr(derive_cache, "MIN_SECONDS", 0)
    if mode == "off":
        monkeypatch.setattr(disk_cache, "ROOT", None)
    if mode == "plant":
        monkeypatch.setattr(map_mode, "replay", lambda record: None, raising=False)
    before = compute.calls
    assert derive_cache.wrap(compute)() > 0
    assert compute.calls - before == int(mode in ("cold", "off")), mode
