"""A test that leaves an attribute on a registered primitive instance fails (`conftest`'s leak check)."""
import pytest

from tensor_engine import primitives
from tests import primitive_leaks


def test_a_leaked_instance_patch_is_reported_and_reset():
    act = primitives.PRIMITIVES["act"]
    before = primitive_leaks.snapshot()
    patch = pytest.MonkeyPatch()
    patch.setattr(act, "forward", act.forward)
    patch.undo()
    assert primitive_leaks.restored(before) == ["act.forward"]
    assert "forward" not in vars(act)


def test_a_patch_through_the_instance_dict_leaves_nothing():
    act = primitives.PRIMITIVES["act"]
    before = primitive_leaks.snapshot()
    patch = pytest.MonkeyPatch()
    patch.setitem(vars(act), "forward", act.forward)
    patch.undo()
    assert primitive_leaks.restored(before) == []
