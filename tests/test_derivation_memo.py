"""A derivation's caches live in one `solve.Memo`, which no copy of the derivation carries over."""
import dataclasses
import inspect

import pytest

from tensor_engine import ADAM, SGD, derive_for, measurable, parameterize, solve, validate
from tensor_engine.crossover import CROSSOVER_PROBE, REACH_STATED
from tensor_engine.readings import step_one_orders
from tests.test_crossovers import COPIES, head

CACHES = [field.name for field in dataclasses.fields(solve.Memo)]


def _read(d) -> None:
    """Every reader of ``d``: its properties, its methods that take no argument, its reach along width, the readers
    memoised on it from other modules, its rules and its eps sized for another optimizer."""
    for name in dir(type(d)):
        member = inspect.getattr_static(type(d), name)
        if isinstance(member, property):
            getattr(d, name)
        elif inspect.isfunction(member) and not name.startswith("__") and all(
                parameter.default is not parameter.empty
                for parameter in list(inspect.signature(member).parameters.values())[1:]):
            getattr(d, name)()
    d.crossover_reach("width")
    step_one_orders(d, ADAM)
    measurable.rows(d)
    validate.compared_reading(d, ADAM, first_pass=True)
    parameterize(d, ADAM)
    solve.eps_sized_for(d, SGD)


def _evaluated():
    """The head's derivation evaluated again at its scales, holding no `reads` (`DesiderataReport.structure`)."""
    d = derive_for(head(), ADAM)
    return solve.evaluate_resolved(d.graph, d.scales, d.assumptions, d.evaluated_factors)


def test_readers_write_the_memo_alone():
    """`_read` fills every `Memo` field, sets no attribute that is no field, and leaves every other field of the
    derivation as it was, but for the premises a reach probe states on it (`solve._reach`): no cache sits outside the
    memo."""
    d = _evaluated()
    before = solve._own_copy(d)
    _read(d)
    fresh = solve.Memo()
    assert set(vars(d)) == {field.name for field in dataclasses.fields(d)}
    assert [cache for cache in CACHES if getattr(d.memo, cache) == getattr(fresh, cache)] == []
    assert set(d.stated) - set(before.stated) == {CROSSOVER_PROBE} <= set(REACH_STATED)
    assert [field.name for field in dataclasses.fields(d)
            if field.init and field.name != "stated" and getattr(d, field.name) != getattr(before, field.name)] == []


@pytest.mark.parametrize("copied", COPIES.values(), ids=COPIES)
def test_no_copy_carries_a_cache_over(copied):
    """A copy made before the readers run is not filled by them, and one made after starts every `Memo` field empty;
    the memo is the derivation's one field `dataclasses.replace` cannot be given."""
    d = _evaluated()
    early = copied(d)
    _read(d)
    fresh = solve.Memo()
    for twin in (early, copied(d)):
        assert twin.memo is not d.memo
        assert [cache for cache in CACHES if getattr(twin.memo, cache) != getattr(fresh, cache)] == []
    assert [field.name for field in dataclasses.fields(d) if not field.init] == ["memo"]
