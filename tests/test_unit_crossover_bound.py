"""A row reached by a crossover located only by a unit constant (`Crossover.unit_located`) is bounded between its
exponent and its dropped term's (`validate.unit_reach`), not judged two-sided at the exponent: on the MoE block's
router, whose change is its own step (n^0) beside its input's change through the init weight (n^-1/2), their
constants' ratio not derived."""
from dataclasses import replace
from fractions import Fraction
from types import SimpleNamespace

import pytest

from tensor_engine import ADAM
from tensor_engine.bounds import LOWER, UNDETERMINED, UPPER
from tensor_engine.crossover import LOWERS, MIXED, RAISES, UNIT_CROSSOVER_CONSTANT, Reach
from tensor_engine.exponents import Mono
from tensor_engine.primitives.route import MOE_BASE, moe_block
from tensor_engine.solve import derive_for
from tensor_engine.validate import SMALL_SIZES, at_measurement, conformance, first_step_reading, gate, unit_reach
from tests.cached import cache

SETTINGS = {"base": MOE_BASE, "batch": 2, "seq": 16}
ROUTER, EXPERT = ("delta", "W_router"), ("delta", "W_gate")


def _graph():
    return moe_block("sqrt_softplus", shared_act="softplus")


@cache
def _rows() -> dict:
    """The MoE block's change rows along the width, by (quantity, name)."""
    checks = conformance(_graph(), ADAM, "width", seeds=4, ratios=(1, 2, 4), gradient_scale="init", **SETTINGS)
    return {(c.quantity, c.name): c for c in checks if c.quantity == "delta"}


@cache
def _reading():
    """The block's first-step change reading (what conformance compares its change rows with)."""
    return first_step_reading(derive_for(at_measurement(_graph(), MOE_BASE, {}, batch=2, seq=16), ADAM), ADAM)[1]


def _reach(direction: str = LOWERS, coefficient=Fraction(1), **changes) -> Reach:
    """The router's own propagation split's reach of its change row, with ``changes`` of the crossover's fields."""
    (found,) = (r for r in _reading().crossover_reach("width")[ROUTER] if r.crossover.unit_located)
    why = "planted" if direction == MIXED or coefficient is None else None
    return Reach(replace(found.crossover, **changes), direction, coefficient, why)


def test_the_routers_change_is_an_upper_bound_floored_at_its_input_s_change():
    """The router's change row is reached by its own propagation split, placed by a unit share: an upper bound at its
    exponent 0 stating `UNIT_CROSSOVER_CONSTANT`, floored at the dropped term's -1/2; an expert's row, reached by no
    such crossover, stays two-sided."""
    router, expert = _rows()[ROUTER], _rows()[EXPERT]
    assert router.bound.side == UPPER and router.bound.stated is UNIT_CROSSOVER_CONSTANT, router
    assert (router.engine, router.floor) == (0.0, -0.5), router
    assert expert.bound is None and expert.floor is None, expert


def test_a_row_at_its_dropped_term_passes_floored_and_fails_two_sided():
    """A router row measured at the DeepSeek-V4.1 replica's slope (-0.449 +- 0.018: its input's change leads at the
    measured widths, findings 2026-12-01) passes the floored reading; the two-sided reading at the leading exponent
    alone, the check as it was, fails it. The floored reading still fails a row above its exponent or below its floor
    by more than the allowance."""
    row = replace(_rows()[ROUTER], measured=-0.449, se=0.018, seeds=8)
    assert gate([row], SMALL_SIZES) == ([], [])
    assert gate([replace(row, bound=None, floor=None)], SMALL_SIZES)[0]
    for measured in (0.45, -0.95):
        assert gate([replace(row, measured=measured)], SMALL_SIZES)[0], measured


@pytest.mark.parametrize("reaches, side, floor", [
    ((), None, None),
    ((_reach,), UPPER, Fraction(-1, 2)),
    ((_reach, lambda: _reach(coefficient=Fraction(2))), UPPER, Fraction(-3, 2)),
    ((lambda: _reach(RAISES),), LOWER, None),
    ((_reach, lambda: _reach(RAISES)), UNDETERMINED, None),
    ((lambda: _reach(MIXED, None),), UNDETERMINED, None),
    ((lambda: _reach(unit=(), constant=Fraction(1)),), None, None),
    ((lambda: _reach(conservative=True),), None, None),
    ((lambda: _reach(regime="past step one"),), None, None),
], ids=["none", "lowers", "two lower", "raises", "both ways", "mixed", "derived constant", "upper bound", "later steps"])
def test_unit_reach_bounds_the_side_its_unit_located_crossovers_move(reaches, side, floor):
    """`unit_reach` over planted reaches of a row of exponent 0: none or only located ones (a derived constant, an
    upper bound on its place, another step's) leave it two-sided; lowering ones floor it at the sum of their gaps
    times their coefficients; raising ones leave it a lower bound; both directions, or a mixed one, undetermined."""
    d = SimpleNamespace(crossover_reach=lambda axis: {ROUTER: tuple(build() for build in reaches)})
    bound = unit_reach(d, ROUTER, Mono(), "width", 1)
    assert (None if bound is None else bound.side) == side
    if side is not None:
        assert bound.stated is UNIT_CROSSOVER_CONSTANT
        assert (None if bound.floor is None else bound.floor.get("width")) == floor
