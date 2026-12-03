"""A parameter use's change row is its class's own step plus the rest (its input's change through the init weight);
where the rule's crossover between them is placed only by a unit constant (`Crossover.unit_located`) and the measured
own step carries too little of the row's energy, the row is bounded between its exponent and its dropped term's
(`validate.dropped_term_led`), not judged two-sided at the exponent. On three stacked MoE blocks, whose head reads a
stream many classes move, as the DeepSeek-V4.1 replica's routers do (findings 2026-12-02)."""
from dataclasses import replace
from fractions import Fraction

import pytest

from tensor_engine import ADAM
from tensor_engine.bounds import UPPER, Bound
from tensor_engine.crossover import UNIT_CROSSOVER_CONSTANT
from tensor_engine.exponents import Mono
from tensor_engine.graph import Graph
from tensor_engine.objectives import CROSS_ENTROPY
from tensor_engine.primitives.route import MOE_BASE, moe_block
from tensor_engine.solve import derive_for
from tensor_engine.validate import SMALL_SIZES, Check, at_measurement, conformance, dropped_term_led, fired, gate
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
def _derived(shared: bool = False):
    """Two vocab heads on a token embedding, one behind a hidden layer, sharing their weight or not."""
    g = Graph()
    vocab, width = g.dim("vocab"), g.dim("n", width=1)
    x = g.norm(g.linear(g.input("tokens", vocab), width, "embed"), "ln")
    deep = g.linear(g.norm(g.linear(x, width, "hidden"), "ln2"), vocab, HEAD)
    g.loss(g.add(deep, g.linear(x, vocab, "second", **({"shared": HEAD} if shared else {})), "sum"), CROSS_ENTROPY)
    return derive_for(at_measurement(g, {"vocab": 64, "n": 32}, {}, batch=2, seq=16), ADAM)


OWN = Check("own", "", 0.0, 0.0, 0.01, 8)     # a decided two-sided own row


def _led(planted=None, own: float = 0.36, name: str = HEAD, own_row: Check | None = OWN, step: int = 1,
         shared: bool = False):
    """`dropped_term_led` of the two heads' row ``name`` of exponent 0 along the width, its own step's RMS ``own`` of
    the row's 1 at every ratio (the replica's decoder routers: 0.33 to 0.44), with ``planted`` crossovers of the row
    (default: the derivation's) and its parameter's own row ``own_row`` (None: none), at optimizer step ``step``."""
    d = _derived(shared)
    if planted is not None:
        d = replace(d, crossovers={**d.crossovers, ("delta", name): tuple(planted)})
    param = d.graph.tensors[name].producer.param.name
    data = {r: {("delta", name): [1.0, 1.0], ("own", param): [own, own]} for r in RATIOS}
    return dropped_term_led(d, name, Mono(), "width", RATIOS, step, data, {} if own_row is None else {param: own_row})


def _split(**changes):
    """The head's own propagation split along the width, with ``changes`` of its fields."""
    (found,) = (c for c in _derived().crossovers_along("width", step=1)["delta", HEAD]
                if c.tensor == HEAD and c.unit_located)
    return replace(found, **changes)


@pytest.mark.slow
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


@pytest.mark.slow
def test_a_floored_row_passes_at_its_dropped_term_where_the_two_sided_reading_fails():
    """A floored row measured at the replica's decoder routers' slope (-0.454 +- 0.023, 8 seeds: their input's change
    leads at the measured widths) passes; the two-sided reading at the leading exponent alone, the check as it was,
    fails it. The floored reading still fails a row above its exponent or below its floor by more than the allowance."""
    row = replace(_rows()[HEAD], measured=-0.454, se=0.023)
    assert gate([row], SMALL_SIZES) == ([], [])
    assert gate([replace(row, bound=None, floor=None)], SMALL_SIZES)[0]
    for measured in (0.45, -0.95):
        assert gate([replace(row, measured=measured)], SMALL_SIZES)[0], measured


def test_the_floor_needs_a_unit_located_crossover_of_the_rows_own_rule_and_a_measured_own_step_that_does_not_lead():
    """`dropped_term_led` on a head's row with planted own steps and crossovers: an own step at 0.36 of the row's RMS
    (energy share 0.13) floors it a gap below; an own step carrying half the energy keeps the slope within the
    allowance (share x gap = `SMALL_SIZES`), just less does not; of two such crossovers the lower dropped term is the
    floor; no floor where the crossover is located (a derived constant, an upper bound on its place), another op's or
    another row's; nor on a row with no such crossover (the hidden layer's)."""
    bound = _led()
    assert bound.side == UPPER and bound.stated is UNIT_CROSSOVER_CONSTANT
    assert bound.floor.get("width") == Fraction(-1, 2)
    assert _led(own=0.5 ** 0.5) is None and _led(own=0.7) is not None
    for located in (_split(unit=(), constant=Fraction(1)), _split(conservative=True), _split(tensor="hidden"),
                    _split(quantity="forward")):
        assert _led([located]) is None, located
    assert _led([_split(), _split(dropped=_split().dropped - Fraction(1, 2))]).floor.get("width") == -1
    assert _led(name="hidden") is None


def test_the_floor_needs_a_two_sided_decided_own_row_at_the_first_step():
    """The own row is what tests the step once the change row is floored: no floor where it is missing, undetermined,
    itself one-sided, or below the row's exponent (the own step is then the dropped term, the leading one propagated:
    the planted wrong decomposition of the zero-init branch's readout and delta_rule's W_out), nor past the first step
    (the own row is the class probe's, step one's)."""
    assert _led() is not None
    for own_row in (None, replace(OWN, undetermined="measured across a crossover"),
                    replace(OWN, bound=Bound(UPPER, "an unattained claim")), replace(OWN, engine=-0.5)):
        assert _led(own_row=own_row) is None, own_row
    assert _led(step=2) is None


def test_a_wrong_decomposition_is_not_floored_or_fails_the_floor():
    """The planted wrong decompositions: an own step carrying more energy than its row (a rest opposing it, so the
    slope is not bracketed by the two exponents) keeps the row two-sided; a row falling past the dropped term (the rest
    not led by it) fails the floor."""
    assert _led(own=1.2) is None and _led(own=1.0) is None
    row = replace(Check("delta", HEAD, 0.0, -0.95, 0.02, 8), bound=_led(), floor=-0.5)
    assert gate([row], SMALL_SIZES)[0] and gate([replace(row, measured=-0.6)], SMALL_SIZES) == ([], [])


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
    row, and with its init half a power off its forward row; the floor hides neither."""
    def planted(rules):
        moved = getattr(rules[HEAD], coefficient) + Mono.of(width=shift)
        return {**rules, HEAD: replace(rules[HEAD], **{coefficient: moved})}
    checks = conformance(_graph(), ADAM, "width", seeds=8, ratios=RATIOS, base=MOE_BASE, batch=2, seq=16,
                         gradient_scale="init", edit_rules=planted)
    failing = fired(checks, SMALL_SIZES)
    assert any(f.split()[:2] == [row, HEAD] for f in failing), failing
