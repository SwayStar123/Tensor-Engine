"""A floored divisor's crossover bracket (`solve._eps_crossovers`, `parameterization.PastCrossover.verdict`): the near
end read over the upstream divisors that bound it, the far end from the moment's suffix lines, and what each refuses."""
import pytest

from tensor_engine import Graph, Mono, derive, parameterize
from tensor_engine.calculus import ADAM
from tensor_engine.crossover import FLOORED_DIVISOR
from tensor_engine.objectives import CROSS_ENTROPY
from tensor_engine.primitives import of
from tensor_engine.primitives.base import AT_LEAST, declared_base
from tests.test_mixture_base import _stack

FIRST, SECOND, FACTOR = 1e-2, 1e-6, 0.1


def _chain(link="linear", first=FIRST, second=Mono.of(width=-1), early=Mono.of(width=-1)):
    """x -> W_in -> width^-1 -> norm A -> ``link`` -> 0.1 width^-1 -> norm B -> W_out: both moments fall as width^-2."""
    g = Graph()
    d_in, n, d_out = g.dim("in", base_size=16), g.dim("hidden", base_size=32, width=1), g.dim("out", base_size=8)
    a = g.norm(g.scale(g.linear(g.input("x", d_in), n, "W_in"), early, "s1"), "A", eps=first)
    mid = {"linear": lambda: g.linear(a, n, "W_mid"), "act": lambda: g.act(g.linear(a, n, "W_mid"), "tanh", "bent"),
           "sum": lambda: g.add(g.linear(a, n, "W_mid"), g.linear(a, n, "W_side"), "summed")}[link]()
    b = g.norm(g.scale(mid, second, "s2", base_factor=FACTOR), "B", eps=SECOND)
    g.loss(g.linear(b, d_out, "W_out"), CROSS_ENTROPY)
    return g


def _own(d, name):
    """(the record of ``name``'s own divisor, eps over its moment's declared base value, the value's side)."""
    op = d.graph.tensors[name].producer
    record, = [c for c in d.crossovers["forward", name] if c.claim == FLOORED_DIVISOR and c.tensor == name]
    _, eps, side = of(op).eps_moment(op, [d.forward[t.name] for t in op.inputs],
                                     [declared_base(t, d.graph) for t in op.inputs])
    return record, eps, side


def test_a_norm_behind_a_zero_query_read_is_located_though_the_reads_key_floor_is_not():
    d = derive(_stack())
    assert _own(d, "read1")[0].crossover is None
    for norm in ("n0", "n1", "n_out"):
        record, eps, side = _own(d, norm)
        assert side == AT_LEAST
        assert (record.axis, record.holds, record.leading) == ("depth", "below", -2)
        assert record.crossover == pytest.approx(eps ** (1 / record.leading)) and record.far is None
        assert not record.premised


def test_a_read_whose_weights_read_the_floor_bounds_the_norm_behind_it():
    d = derive(_stack(zero_init=False))
    assert _own(d, "n_out")[0].crossover is None


def test_the_far_end_is_the_least_suffix_line_and_the_near_end_the_upstream_region():
    d = derive(_chain())
    first, eps_a, _ = _own(d, "A")
    second, eps_b, _ = _own(d, "B")
    assert first.crossover == pytest.approx(eps_a ** (1 / first.leading))
    assert first.far == pytest.approx(first.crossover)
    # B's own line, and the one with A eps-dominated too: the orders add
    own, suffix = eps_b ** (1 / second.leading), (eps_a * eps_b) ** (1 / (first.leading + second.leading))
    assert suffix < own and second.far == pytest.approx(suffix)
    assert second.crossover == pytest.approx(first.crossover) and second.crossover < second.far


def test_the_own_line_binds_where_the_upstream_divisor_fades_later():
    d = derive(_chain(first=SECOND))
    second, eps_b, _ = _own(d, "B")
    assert second.far == pytest.approx(eps_b ** (1 / second.leading)) and second.crossover < second.far


@pytest.mark.parametrize("link", ("act", "sum"))
def test_no_far_end_is_read_through_an_output_not_proportional_to_the_faded_input(link):
    second, _, _ = _own(derive(_chain(link)), "B")
    assert second.far is None


def test_a_build_is_on_the_branch_bracketed_or_past_it():
    d = derive(_chain())
    past, = [p for p in parameterize(d, ADAM)["W_out"].past_crossover if p.tensor == "B"]
    record, _, _ = _own(d, "B")
    assert (past.at, past.far) == (record.crossover, record.far)
    confirmed = frozenset(past.premise)
    between = (past.at * past.far) ** 0.5
    verdicts = {r: past.verdict({"width": r}, confirmed) for r in (1.0, past.at / 2, between, past.far, 2 * past.far)}
    assert list(verdicts.values()) == ["on", "on", "bracket", "past", "past"]
    assert [past.excludes({"width": r}, confirmed) for r in verdicts] == [False, False, True, True, True]
    # an unconfirmed premise leaves the near end underived; the far end rests on none
    assert past.premise and past.verdict({"width": past.at / 2}) == "bracket"
    assert past.verdict({"width": 2 * past.far}) == "past"
    assert f"(left by ~{past.far:.3g}x)" in str(past)


def test_a_joint_move_is_never_past_the_far_end():
    """The upstream line moves along width only: a move along heads reaches B's width far end on B's own orders
    with A unfaded, so only a move along width alone is read against it."""
    d = derive(_chain(second=Mono.of(width=-1, heads=-1)))
    past, = [p for p in parameterize(d, ADAM)["W_out"].past_crossover if (p.tensor, p.axis) == ("B", "width")]
    confirmed = frozenset(past.premise)
    assert past.verdict({"width": 2 * past.far, "heads": 1.0}, confirmed) == "past"
    assert past.verdict({"width": 1.0, "heads": 2 * past.far}, confirmed) == "bracket"


def test_a_move_along_an_axis_only_the_upstream_moment_reads_is_never_past_the_far_end():
    d = derive(_chain(early=Mono.of(width=-1, heads=1)))
    past, = [p for p in parameterize(d, ADAM)["W_out"].past_crossover if (p.tensor, p.axis) == ("B", "width")]
    assert dict(past.orders).keys() == {"width"}
    assert past.verdict({"width": 2 * past.far, "heads": 1.0}, frozenset(past.premise)) == "past"
    assert past.verdict({"width": 2 * past.far, "heads": 4.0}, frozenset(past.premise)) == "bracket"
