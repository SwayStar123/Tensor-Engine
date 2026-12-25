"""pytest plugin: run only the scheduling unit named by PROFILE_UNIT (`tests/schedule.py`'s `unit_of`)."""
import os


def pytest_collection_modifyitems(config, items):
    from tests import schedule
    unit = os.environ["PROFILE_UNIT"]
    keep = [item for item in items if schedule.unit_of(item.nodeid) == unit]
    dropped = [item for item in items if item not in keep]
    assert keep, f"no test in unit {unit}"
    config.hook.pytest_deselected(items=dropped)
    items[:] = keep
