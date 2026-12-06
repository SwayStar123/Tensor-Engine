"""On-change selection: under `--changed-since` an `on_change` test runs only when the change touches its own file or
a key path (`tools.test_select.touches`, `tests.conftest.deselect_untriggered`)."""
from types import SimpleNamespace

import pytest

from tests import conftest
from tools.test_select import touches


def test_a_file_key_matches_only_that_file_and_a_directory_key_everything_under_it():
    assert touches(("tensor_engine/validate.py",), {"tensor_engine/validate.py"})
    assert not touches(("tensor_engine/validate.py",), {"tensor_engine/validate_extra.py"})
    assert touches(("tensor_engine/tp/",), {"tensor_engine/tp/kappa.py"})
    assert not touches(("tensor_engine/tp",), {"tensor_engine/tp/kappa.py"})     # a directory key ends in '/'
    assert not touches(("tensor_engine/tp/",), {"tensor_engine/tpx.py", "README.md"})


def _item(nodeid, *paths):
    marker = pytest.mark.on_change(*paths).mark if paths else None
    return SimpleNamespace(nodeid=nodeid, get_closest_marker=lambda name: marker if name == conftest.ON_CHANGE else None)


def test_an_on_change_test_is_dropped_unless_the_change_touches_its_file_or_keys():
    dropped = []
    config = SimpleNamespace(stash={conftest.CHANGED_SELECTION: {"changed": ["tensor_engine/tp/kappa.py"]}},
                             hook=SimpleNamespace(pytest_deselected=lambda items: dropped.extend(items)))
    per_change = _item("tests/test_a.py::t")
    keyed = _item("tests/test_b.py::t", "tensor_engine/tp/")
    untouched = _item("tests/test_c.py::t", "tensor_engine/validate.py")
    own_file = _item("tests/test_d.py::t", "tensor_engine/validate.py")
    config.stash[conftest.CHANGED_SELECTION]["changed"].append("tests/test_d.py")
    items = [per_change, keyed, untouched, own_file]
    conftest.deselect_untriggered(config, items)
    assert items == [per_change, keyed, own_file] and dropped == [untouched]


def test_an_on_change_test_is_its_own_time_class_outside_the_change_tier():
    assert conftest.time_class(_item("tests/test_b.py::t", "tensor_engine/tp/")) == conftest.ON_CHANGE
    assert conftest.CLASS_SELECTIONS["not on_change"] == conftest.TIME_CLASSES - {"release", conftest.ON_CHANGE}
