"""`tests/cached.py`: the key binds arguments with defaults applied, `copied` hands out independent copies, a
signature the key cannot be built from is refused, a fill in a freezing run freezes after collecting, and a module
boundary collects frozen garbage once it holds `conftest.FULL_COLLECT_GIB`."""
import copy
import gc
import weakref

import pytest

from tests import cached, conftest


def test_default_and_explicit_arguments_share_an_entry():
    calls = []

    @cached.cache
    def build(a, b=2):
        calls.append((a, b))
        return a + b

    assert [build(1), build(1, 2), build(1, b=2), build(a=1)] == [3, 3, 3, 3]
    assert calls == [(1, 2)]


def test_copied_results_are_independent():
    @cached.copied
    def build():
        return {"items": []}

    build()["items"].append(1)
    assert build() == {"items": []}


class _Node:
    pass


def test_a_freezing_fill_collects_then_freezes(monkeypatch):
    monkeypatch.setattr(cached, "freezing", True)
    frozen = []         # a recorded freeze: the run's own freezes stay the run's (`conftest.FREEZING`)
    cycle = _Node()
    cycle.me = cycle
    dropped = weakref.ref(cycle)
    monkeypatch.setattr(gc, "freeze", lambda: frozen.append(dropped() is None))

    @cached.cache
    def build():
        return _Node()

    enabled = gc.isenabled()
    gc.disable()        # only the fill collects
    try:
        del cycle
        build()
    finally:
        if enabled:
            gc.enable()
    assert frozen == [True]


def frozen_cycle(payload):
    """A weak reference to a dropped, frozen reference cycle holding ``payload``."""
    cycle = _Node()
    cycle.me, cycle.payload = cycle, payload
    gc.freeze()
    return weakref.ref(cycle)


def test_a_boundary_collects_the_frozen_heap_only_once_its_garbage_holds_the_threshold(pytestconfig):
    if not pytestconfig.stash[conftest.FREEZING]:
        pytest.skip("the run does not own its freezes: a boundary here would freeze its caller's heap")
    config = type("Config", (), {"stash": pytest.Stash()})()
    config.stash[conftest.FREEZING] = True
    conftest.module_boundary(config)
    small = frozen_cycle(b"x" * 2**10)
    conftest.module_boundary(config)
    assert small() is not None, "a boundary walked the frozen heap for garbage below the threshold"
    large = frozen_cycle(b"x" * int(2 * conftest.FULL_COLLECT_GIB * 2**30))
    conftest.module_boundary(config)
    assert (small(), large()) == (None, None)


@pytest.mark.parametrize("variadic", ["*args", "**kwargs"])
def test_variadic_signatures_are_refused(variadic):
    namespace = {}
    exec(f"def build(a, {variadic}): pass", namespace)
    with pytest.raises(TypeError, match="named parameters"):
        cached.cache(namespace["build"])


class _Plain:
    def __init__(self, **kw):
        self.__dict__.update(kw)


class _Custom:
    def __init__(self, items):
        self.items = items

    def __deepcopy__(self, memo):
        return _Custom([*self.items, "copied"])


def _walk_alike(original, ours, theirs, seen):
    """``ours`` and ``theirs`` (copies of ``original``) are alike: same types and atomic values, and the same sharing
    (each original object maps to one object of each copy, the original itself exactly where both kept it), down to
    the objects both copy with `copy.deepcopy` itself."""
    assert type(ours) is type(theirs)
    if type(original) in cached._ATOMIC:
        assert ours is original and theirs is original
        return
    if id(original) in seen:
        assert seen[id(original)] == (id(ours), id(theirs))
        return
    seen[id(original)] = (id(ours), id(theirs))
    assert (ours is original) == (theirs is original)
    if isinstance(original, dict):
        assert list(map(type, ours)) == list(map(type, theirs))
        if not ours and original:   # a memo whose copies start empty (`solve.IdMemo`)
            assert type(original).__reduce__ is not dict.__reduce__
            return
        assert list(map(type, ours)) == list(map(type, original))
        for k, a, b in zip(original, ours, theirs):
            _walk_alike(k, a, b, seen)
        for k, a, b in zip(original.values(), ours.values(), theirs.values()):
            _walk_alike(k, a, b, seen)
    elif isinstance(original, (list, tuple)):
        assert len(ours) == len(theirs) == len(original)
        for k, a, b in zip(original, ours, theirs):
            _walk_alike(k, a, b, seen)
    elif cached._plain(type(original)):
        _walk_alike(original.__dict__, vars(ours), vars(theirs), seen)


def _sample():
    from fractions import Fraction
    shared = {1: Fraction(1, 3), 2: "a"}
    row = (shared, Fraction(2))
    plain = _Plain(rows=[row, row], atoms=(1, "x", None, 2.5, True), nested=((1, 2), (shared,)))
    cycle = []
    cycle.append(cycle)
    knot = _Plain()
    knot.me = (knot, [knot])
    return {"plain": plain, "again": plain, "shared": shared, "cycle": cycle, "knot": knot, "custom": _Custom([shared]),
            "frozen": frozenset({1, 2}), ("key", 1): [row, shared], "set": {3}}


def test_deepcopy_equals_the_standard_deepcopy_in_values_and_sharing():
    original = _sample()
    ours, theirs = cached.deepcopy(original), copy.deepcopy(original)
    _walk_alike(original, ours, theirs, {})
    assert ours["custom"].items[-1] == "copied"           # a type's own __deepcopy__ is used
    ours["plain"].rows[0][0][3] = 0                        # independent of the original, sharing kept
    assert 3 not in original["shared"] and ours["shared"][3] == 0


def test_deepcopy_of_a_derivation_equals_the_standard_deepcopy():
    from tensor_engine import ADAM, derive_for
    from tensor_engine.model_zoo.models import deep_transformer
    derivation = derive_for(deep_transformer(), ADAM, init_independent_of=("depth",))
    assert derivation.certificates
    _walk_alike(derivation, cached.deepcopy(derivation), copy.deepcopy(derivation), {})


def test_deepcopy_honours_an_instance_deepcopy_hook_as_the_standard_one_does():
    class Plain:
        pass

    hooked = Plain()
    hooked.__deepcopy__ = lambda memo: "copied by the hook"
    assert cached.deepcopy(hooked) == copy.deepcopy(hooked) == "copied by the hook"
