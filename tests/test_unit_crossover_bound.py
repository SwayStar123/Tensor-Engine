"""A parameter use's change row is its class's own step plus the rest (its input's change through the init weight);
where the rule's crossover between them is placed only by a unit constant (`Crossover.unit_located`) and the measured
own step carries too little of the row's energy, the row is bounded between its exponent and its dropped term's
(`validate.dropped_term_led`), not judged two-sided at the exponent. On three stacked MoE blocks, whose head reads a
stream many classes move (findings 2026-12-03 'A change row led by its input's change is floored at its dropped
term')."""
from dataclasses import replace
from fractions import Fraction

import pytest

from tensor_engine import ADAM
from tensor_engine.assumptions import NONCANCELLING_CHANGE_TERMS
from tensor_engine.bounds import UPPER, Bound
from tensor_engine.crossover import UNIT_CROSSOVER_CONSTANT
from tensor_engine.exponents import Mono
from tensor_engine.graph import Graph
from tensor_engine.objectives import CROSS_ENTROPY
from tensor_engine.primitives.route import MOE_BASE, moe_block
from tensor_engine.solve import derive_for
from tensor_engine.validate import (SMALL_SIZES, Check, at_measurement, conformance, dropped_term_led, fired,
                                    first_step_reading, gate)
from tests.cached import cache

RATIOS = (1, 2, 4)
FIRST, LATER, HEAD = "W_router", ("W_router1", "W_router2"), "unembed"
MOE = {"base": MOE_BASE, "batch": 2, "seq": 16}


def _graph():
    return moe_block("sqrt_softplus", shared_act="softplus", layers=3)


@cache
def _rows() -> dict:
    """Three stacked MoE blocks' change rows along the width, by name."""
    checks = conformance(_graph(), ADAM, "width", seeds=8, ratios=RATIOS, gradient_scale="init", **MOE)
    return {c.name: c for c in checks if c.quantity == "delta"}


def _unit_split(d, name: str):
    """The one unit-located crossover of ``d``'s change row ``name`` (its own propagation split)."""
    (found,) = (c for c in d.crossovers_along("width", step=1)["delta", name] if c.tensor == name and c.unit_located)
    return found


@cache
def _derived(shared: bool = False):
    """Two vocab heads on a token embedding, one behind a hidden layer, sharing their weight or not."""
    g = Graph()
    vocab, width = g.dim("vocab"), g.dim("n", width=1)
    x = g.norm(g.linear(g.input("tokens", vocab), width, "embed"), "ln")
    deep = g.linear(g.norm(g.linear(x, width, "hidden"), "ln2"), vocab, HEAD)
    g.loss(g.add(deep, g.linear(x, vocab, "second", **({"shared": HEAD} if shared else {})), "sum"), CROSS_ENTROPY)
    return derive_for(at_measurement(g, {"vocab": 64, "n": 32}, {}, batch=2, seq=16), ADAM)


def _gap() -> Fraction:
    split = _unit_split(_derived(), HEAD)
    return split.leading - split.dropped


def _led(planted=None, own: float = 0.36, name: str = HEAD, own_row: Check | None | bool = True, step: int = 1,
         shared: bool = False):
    """`dropped_term_led` of the two heads' row ``name`` at its derived exponent along the width, its own step's RMS
    ``own`` of the row's 1 at every ratio, with ``planted`` crossovers of the row (default: the derivation's) and its
    parameter's own row ``own_row`` (True: decided, two-sided, at the row's exponent; None: none)."""
    d = _derived(shared)
    if planted is not None:
        d = replace(d, crossovers={**d.crossovers, ("delta", name): tuple(planted)})
    m, param = d.delta[name], d.graph.tensors[name].producer.param.name
    if own_row is True:
        own_row = Check("own", param, float(m.get("width")), 0.0, 0.01, 8)
    data = {r: {("delta", name): [1.0, 1.0], ("own", param): [own, own]} for r in RATIOS}
    return dropped_term_led(d, name, m, "width", RATIOS, step, data, {} if own_row is None else {param: own_row})


def _split(**changes):
    """The head's own propagation split along the width, with ``changes`` of its fields."""
    return replace(_unit_split(_derived(), HEAD), **changes)


@pytest.mark.slow
def test_a_head_led_by_its_inputs_change_is_floored_and_a_router_led_by_its_own_step_stays_two_sided():
    """The head reads a stream every block moves: its change row is an upper bound stating `UNIT_CROSSOVER_CONSTANT`
    and `NONCANCELLING_CHANGE_TERMS`, floored at the dropped term of its first-step reading. The first block's router,
    led by its own step, stays two-sided and still fails an exponent 1/2 off on either side. The later routers' rows,
    upper bounds already (an unattained part), keep no floor: the merged bound claims none."""
    rows = _rows()
    head, first = rows[HEAD], rows[FIRST]
    reading = first_step_reading(derive_for(at_measurement(_graph(), MOE_BASE, {}, batch=2, seq=16), ADAM), ADAM)[1]
    split = _unit_split(reading, HEAD)
    assert head.bound.side == UPPER and head.bound.stated is UNIT_CROSSOVER_CONSTANT, head
    assert NONCANCELLING_CHANGE_TERMS in head.stated
    assert head.floor == float(reading.delta[HEAD].get("width") - (split.leading - split.dropped)), head
    assert first.bound is None and gate([head, first], SMALL_SIZES) == ([], []), (head, first)
    for shift in (0.5, -0.5):
        assert gate([replace(first, engine=first.engine + shift)], SMALL_SIZES)[0], shift
    assert all(rows[name].bound.side == UPPER and rows[name].floor is None for name in LATER)


def test_a_floored_row_passes_between_its_terms_where_the_two_sided_reading_fails():
    """A floored row measured at the replica's decoder routers' slope (-0.454 +- 0.023, 8 seeds: their input's change
    leads at the measured widths) passes; the two-sided reading at the leading exponent fails it. The floored reading
    still fails a row above its exponent or below its floor by more than the allowance."""
    m, gap = float(_derived().delta[HEAD].get("width")), float(_gap())
    row = Check("delta", HEAD, m, m - 0.454, 0.023, 8, bound=_led(), floor=m - gap)
    assert gate([row], SMALL_SIZES) == ([], [])
    assert gate([replace(row, bound=None, floor=None)], SMALL_SIZES)[0]
    for measured in (m + 2 * SMALL_SIZES, m - gap - 2 * SMALL_SIZES):
        assert gate([replace(row, measured=measured)], SMALL_SIZES)[0], measured


def test_the_floor_needs_a_unit_located_crossover_of_the_rows_own_rule_and_a_measured_own_step_that_does_not_lead():
    """`dropped_term_led` on a head's row with planted own steps and crossovers: an own step at 0.36 of the row's RMS
    floors it a gap below its exponent; an own step whose rest's share times the gap is just within `SMALL_SIZES` does
    not, just beyond does; of two such crossovers with one leading term the lower dropped term is the floor, with two
    leading terms none; no floor where the crossover is located (a derived constant, an upper bound on its place),
    another op's or another row's; nor on a row with no such crossover (the hidden layer's)."""
    bound = _led()
    assert bound.side == UPPER and bound.stated is UNIT_CROSSOVER_CONSTANT
    assert bound.floor == _derived().delta[HEAD] + Mono.of(width=-_gap())
    edge = (1 - SMALL_SIZES / float(_gap())) ** 0.5     # the own RMS at which share x gap is the allowance
    assert _led(own=edge + 0.02) is None and _led(own=edge - 0.02) is not None
    for located in (_split(unit=(), constant=Fraction(1)), _split(conservative=True), _split(tensor="hidden"),
                    _split(quantity="forward")):
        assert _led([located]) is None, located
    lower = _split(dropped=_split().dropped - Fraction(1, 2))
    assert _led([_split(), lower]).floor == _derived().delta[HEAD] + Mono.of(width=-_gap() - Fraction(1, 2))
    assert _led([_split(), replace(lower, leading=_split().leading - Fraction(1, 4))]) is None
    assert _led(name="hidden") is None


def test_the_floor_needs_a_two_sided_decided_own_row_at_the_rows_exponent_at_the_first_step():
    """The own row is what tests the step once the change row is floored: no floor where it is missing, undetermined,
    itself one-sided, or below the row's exponent (the own step is then the dropped term, the leading one propagated:
    the planted wrong decomposition, as at a zero-init branch's readout and delta_rule's W_out), nor past the first
    step (the own row is the class probe's, step one's)."""
    m = float(_derived().delta[HEAD].get("width"))
    own = Check("own", HEAD, m, 0.0, 0.01, 8)
    assert _led(own_row=own) is not None
    for own_row in (None, replace(own, undetermined="measured across a crossover"),
                    replace(own, bound=Bound(UPPER, "an unattained claim")), replace(own, engine=m - float(_gap()))):
        assert _led(own_row=own_row) is None, own_row
    assert _led(step=2) is None


def test_an_opposed_rest_is_not_floored_and_a_rest_past_the_dropped_term_fails_the_floor():
    """The planted wrong decompositions: an own step carrying more energy than its row (a rest anticorrelated with it,
    against `NONCANCELLING_CHANGE_TERMS`) keeps the row two-sided; a row falling past the dropped term (a rest not led
    by it) fails the floor."""
    assert _led(own=1.2) is None
    m, gap = float(_derived().delta[HEAD].get("width")), float(_gap())
    row = Check("delta", HEAD, m, m - gap - 2 * SMALL_SIZES, 0.02, 8, bound=_led(), floor=m - gap)
    assert gate([row], SMALL_SIZES)[0] and gate([replace(row, measured=m - gap)], SMALL_SIZES) == ([], [])


def test_a_weight_another_use_reads_carries_no_floor():
    """The own row pools a weight's uses, so one use's share of it is not read: a head sharing its weight with a second
    head stays two-sided where the same head alone is floored."""
    for shared in (False, True):
        crossovers = _derived(shared).crossovers_along("width", step=1)["delta", HEAD]
        assert any(c.tensor == HEAD and c.unit_located for c in crossovers)
        assert (_led(shared=shared) is None) == shared


@pytest.mark.slow
@pytest.mark.parametrize("coefficient, shift, row", [("lr", Fraction(1, 2), "own"), ("lr", Fraction(-1, 2), "own"),
                                                     ("init_std", Fraction(-1, 2), "forward"),
                                                     ("init_std", Fraction(1, 2), "forward")])
def test_a_planted_coefficient_of_the_floored_head_fails_another_row(coefficient, shift, row):
    """The planted faults: the floored head run with its lr half a power of the width off either way fails its own
    row, and with its init half a power off either way its forward row (a larger init lets the rest lead more, toward
    the floor); the floor hides none."""
    def planted(rules):
        moved = getattr(rules[HEAD], coefficient) + Mono.of(width=shift)
        return {**rules, HEAD: replace(rules[HEAD], **{coefficient: moved})}
    checks = conformance(_graph(), ADAM, "width", seeds=8, ratios=RATIOS, gradient_scale="init", edit_rules=planted,
                         **MOE)
    failing = fired(checks, SMALL_SIZES)
    assert any(f.split()[:2] == [row, HEAD] for f in failing), failing
