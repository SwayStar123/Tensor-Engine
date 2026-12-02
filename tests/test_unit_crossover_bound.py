"""A parameter use's change row is its class's own step plus the rest (its input's change through the init weight);
where the rule's crossover between them is placed only by a unit constant (`Crossover.unit_located`) and the measured
own step carries too little of the row's energy, the row is bounded between its exponent and its dropped term's
(`validate.dropped_term_led`), not judged two-sided at the exponent. On three stacked MoE blocks, whose head reads a
stream many classes move, as the DeepSeek-V4.1 replica's router does (findings 2026-12-01)."""
from dataclasses import replace
from fractions import Fraction
from types import SimpleNamespace

import pytest

from tensor_engine import ADAM
from tensor_engine.bounds import UPPER
from tensor_engine.crossover import UNIT_CROSSOVER_CONSTANT
from tensor_engine.exponents import Mono
from tensor_engine.primitives.route import MOE_BASE, moe_block
from tensor_engine.solve import derive_for
from tensor_engine.validate import SMALL_SIZES, at_measurement, conformance, dropped_term_led, gate
from tests.cached import cache

RATIOS = (1, 2, 4)
FIRST, LATER, HEAD = "W_router", ("W_router1", "W_router2"), "unembed"


def _graph():
    return moe_block("sqrt_softplus", shared_act="softplus", layers=3)


@cache
def _rows() -> dict:
    """Three stacked MoE blocks' change rows along the width, by name."""
    checks = conformance(_graph(), ADAM, "width", seeds=8, ratios=RATIOS, base=MOE_BASE, batch=2, seq=16,
                         gradient_scale="init")
    return {c.name: c for c in checks if c.quantity == "delta"}


@cache
def _derived():
    return derive_for(at_measurement(_graph(), MOE_BASE, {}, batch=2, seq=16), ADAM)


def _led(planted=None, own: float = 0.36, name: str = FIRST, decided: bool = True):
    """`dropped_term_led` of ``name``'s row of exponent 0 along the width, its own step's RMS ``own`` of the row's 1
    at every ratio (the replica's router: 0.36), with ``planted`` crossovers of the row (default: the derivation's);
    ``decided``: whether its own row is."""
    d = _derived()
    if planted is not None:
        d = SimpleNamespace(graph=d.graph, crossovers_along=lambda axis, step: {("delta", name): tuple(planted)})
    param = d.graph.tensors[name].producer.param.name
    data = {r: {("delta", name): [1.0, 1.0], ("own", param): [own, own]} for r in RATIOS}
    return dropped_term_led(d, name, Mono(), "width", RATIOS, 1, data, {param} if decided else ())


def _split(**changes):
    """The first router's own propagation split along the width, with ``changes`` of its fields."""
    (found,) = (c for c in _derived().crossovers_along("width", step=1)["delta", FIRST]
                if c.tensor == FIRST and c.unit_located)
    return replace(found, **changes)


def test_a_head_led_by_its_inputs_change_is_floored_and_a_router_led_by_its_own_step_stays_two_sided():
    """The head reads a stream every block moves: its own step carries under a tenth of its change row's energy, and
    the row is an upper bound stating `UNIT_CROSSOVER_CONSTANT`, floored at the dropped term's -1/2. The first block's
    router, led by its own step, stays two-sided and still fails an exponent 1/2 off on either side. The later
    routers' rows, upper bounds already (an unattained part), keep no floor: the merged bound claims none."""
    rows = _rows()
    head, first = rows[HEAD], rows[FIRST]
    assert head.bound.side == UPPER and head.bound.stated is UNIT_CROSSOVER_CONSTANT, head
    assert (head.engine, head.floor) == (0.0, -0.5), head
    assert first.bound is None and gate([head, first], SMALL_SIZES) == ([], []), (head, first)
    for shift in (0.5, -0.5):
        assert gate([replace(first, engine=first.engine + shift)], SMALL_SIZES)[0], shift
    assert all(rows[name].bound.side == UPPER and rows[name].floor is None for name in LATER)


def test_a_floored_row_passes_at_its_dropped_term_where_the_two_sided_reading_fails():
    """A floored row measured at the replica router's slope (-0.449 +- 0.018, 8 seeds: its input's change leads at
    the measured widths) passes; the two-sided reading at the leading exponent alone, the check as it was, fails it.
    The floored reading still fails a row above its exponent by more than the allowance, and one below its floor by
    more than its margin alone: the floor is the rule's lowest term (`Check.lowest`)."""
    row = replace(_rows()[HEAD], measured=-0.449, se=0.018)
    assert row.lowest and gate([row], SMALL_SIZES) == ([], [])
    assert gate([replace(row, bound=None, floor=None)], SMALL_SIZES)[0]
    for measured in (0.45, -0.65):
        assert gate([replace(row, measured=measured)], SMALL_SIZES)[0], measured
    assert gate([replace(row, measured=-0.65, lowest=False)], SMALL_SIZES) == ([], [])


def test_the_floor_needs_a_unit_located_crossover_of_the_rows_own_rule_and_a_measured_own_step_that_does_not_lead():
    """`dropped_term_led` on the first router's row with planted own steps and reaches: an own step at the replica's
    0.36 of the row's RMS (energy share 0.13) floors it a gap below; an own step carrying half the energy keeps the
    slope within the allowance (share x gap = `SMALL_SIZES`), just less does not; no floor where its own row is
    not decided, or the crossover is located (a derived constant, an upper bound on its place), another op's or
    another row's; nor on a row with no such crossover (an expert's)."""
    bound = _led()
    assert bound.side == UPPER and bound.stated is UNIT_CROSSOVER_CONSTANT
    assert bound.floor.get("width") == Fraction(-1, 2)
    assert _led(own=0.5 ** 0.5) is None and _led(own=0.7) is not None
    assert _led(decided=False) is None
    for located in (_split(unit=(), constant=Fraction(1)), _split(conservative=True), _split(tensor="W_gate"),
                    _split(quantity="forward")):
        assert _led([located]) is None, located
    assert _led([_split(), _split()]).floor.get("width") == -1
    assert _led(name="W_gate") is None


def test_a_weight_another_use_reads_carries_no_floor():
    """The own row pools a weight's uses, so a use's share of it is not read: a shared weight's rows stay two-sided."""
    assert _led(name=HEAD) is not None
    d = _derived()
    twice = SimpleNamespace(graph=SimpleNamespace(tensors=d.graph.tensors, ops=[*d.graph.ops, d.graph.tensors[
        HEAD].producer]), crossovers_along=d.crossovers_along)
    data = {r: {("delta", HEAD): [1.0], ("own", HEAD): [0.36]} for r in RATIOS}
    assert dropped_term_led(twice, HEAD, Mono(), "width", RATIOS, 1, data, {HEAD}) is None
