"""A LayerNorm after an exact shift (todo O27): centring removes an offset or a summand broadcast along every centred
entry, so the norm divides by the deviation of the tensor before them (`rules.read_inputs`). Executed through
`GraphModel`, the slopes meet the derived exponents at eps 0 and on the floored divisor's branch; its crossover, read
off that tensor, is recorded and the rows past it are undetermined. Negative control: a nonlinearity after the offset
keeps a common part no exact shift separates: the derivation still states `LAYER_NORM_UNCORRELATED`, the executed
slopes miss its exponents, and the premise's module check (`validate.layer_norm_uncorrelated`) refutes it."""
from functools import cache

import pytest
from scipy import stats

from tensor_engine import ADAM, Graph, derive_for, rules, validate
from tensor_engine.assumptions import LAYER_NORM_UNCORRELATED
from tensor_engine.crossover import FLOORED_DIVISOR
from tensor_engine.exponents import Mono
from tensor_engine.objectives import CROSS_ENTROPY
from tensor_engine.validate import ERROR_RATE, SMALL_SIZES

BASE = {"din": 8, "d": 64, "e": 4, "one": 8}
RATIOS = (1, 2, 4, 8, 16)
SEEDS = 8
# the rows whose reading the shift decides: the norm's change and the gradients through its divisor
THROUGH = (("grad", "moved"), ("grad", "embed"), ("param", "embed"), ("delta", "ln"))


def shifted(eps: float, how: str = "offset", base_factor: float | None = None, kind: str = "layer") -> Graph:
    """x -> embed -> width^-1 -> + a dominating Theta(1) part -> norm -> head. ``how``: a scalar offset, a summand
    broadcast along every feature (a mean of a fixed input), or an offset then tanh (a common part no exact shift
    separates)."""
    g = Graph()
    din, d, one = g.dim("din", base_size=8), g.dim("d", width=1, base_size=64), g.dim("one", base_size=8)
    small = g.scale(g.linear(g.input("x", din, encoding="dense"), d, "embed"), Mono.of(width=-1), "small",
                    base_factor=base_factor)
    if how == "broadcast":
        e = g.dim("e", base_size=4)
        common = g.feature_reduce(g.input("c", e, encoding="dense"), e, (), "common", "mean", (-1,), False)
        moved = g.add(small, g.expand(common, (d,), "spread", new=(0,)), "moved")
    else:
        moved = g.offset(small, "moved", value=1.0)
    if how == "tanh":
        moved = g.act(moved, "tanh", "bent")
    g.loss(g.linear(g.norm(moved, "ln", gain=False, kind=kind, eps=eps), one, "head"), CROSS_ENTROPY)
    return g


def _norm(graph: Graph):
    return next(op for op in graph.ops if op.kind == "norm")


@cache
def _checked(eps: float, how: str, base_factor: float | None = None) -> dict:
    checks = validate.conformance(shifted(eps, how, base_factor), ADAM, "width", ratios=RATIOS, base=BASE,
                                  seeds=SEEDS)
    return {(c.quantity, c.name): c for c in checks}


@cache
def _shipped(how: str) -> validate.ShippedModel:
    return validate.ShippedModel(derive_for(shifted(0.0, how), ADAM), ADAM, BASE, {}, inputs_are_data=True)


def _module_check(how: str, first_seed: int = 0) -> validate.CheckReading:
    return validate.layer_norm_uncorrelated(_shipped(how), first_seed=first_seed)


@pytest.mark.parametrize("how", ["offset", "broadcast"])
def test_a_centred_norm_reads_the_tensor_before_the_shift(how):
    graph = shifted(0.0, how)
    d = derive_for(graph, ADAM)
    assert rules.read_inputs(_norm(graph)) == (graph.tensors["small"],)
    # its gradient divides by that tensor's scale, not by the shifted input's
    assert d.grad["moved"] == d.grad["ln"] - d.forward["small"] != d.grad["ln"] - d.forward["moved"]


@pytest.mark.parametrize("graph", [shifted(0.0, kind="rms"), shifted(0.0, "tanh")], ids=["rms", "tanh"])
def test_a_norm_not_invariant_to_the_shift_reads_its_input(graph):
    assert rules.read_inputs(_norm(graph)) == _norm(graph).inputs


@pytest.mark.slow
@pytest.mark.parametrize("eps", [0.0, 1e-6])
@pytest.mark.parametrize("how", ["offset", "broadcast"])
def test_executed_slopes_meet_the_derivation_through_the_shift(how, eps):
    """On master the norm read the shifted input's Theta(1): grad embed derived -1.5 against -0.52 measured, the norm's
    change -1 against -0.01. At eps 1e-6 the base moment (1e-0) keeps every run on the eps-free branch."""
    checks = _checked(eps, how)
    assert all(checks[key].undetermined is None for key in THROUGH)
    assert validate.off(list(checks.values()), SMALL_SIZES) == []


def test_the_floored_divisors_crossover_is_read_off_the_tensor_before_the_shift():
    """Its moment is that tensor's: base value 1e-2 (base factor), so the eps 1e-6 branch ends at width ratio ~10."""
    graph = shifted(1e-6, base_factor=1e-2)
    d = derive_for(graph, ADAM)
    (crossing,) = d.crossovers_along("width", step=1)["forward", "ln"]
    assert crossing.claim == FLOORED_DIVISOR and crossing.leading == 2 * d.forward["small"].get("width")


@pytest.mark.slow
def test_past_the_recorded_crossover_the_rows_are_undetermined():
    """On master no crossover was recorded (the moment read the offset's Theta(1)) and the executed forward of ln moved
    at slope -0.22 against the derived 0."""
    checks = _checked(1e-6, "offset", 1e-2)
    assert all(checks[key].undetermined for key in (("forward", "ln"), *THROUGH))
    assert validate.off([c for c in checks.values() if c.undetermined is None], SMALL_SIZES) == []


@pytest.mark.slow
def test_a_common_part_after_a_nonlinearity_states_the_premise_and_misses():
    """Negative control: tanh(small + 1) keeps a Theta(1) common part; the rules read the bent input whole."""
    assert LAYER_NORM_UNCORRELATED in derive_for(shifted(0.0, "tanh"), ADAM).stated
    fired = validate.fired(list(_checked(0.0, "tanh").values()), SMALL_SIZES)
    assert any(line.startswith("grad    embed ") for line in fired), fired


@pytest.mark.parametrize("how", ["offset", "broadcast"])
def test_the_module_check_confirms_the_read_tensor(how):
    assert _module_check(how).confirmed


def test_the_module_check_refutes_a_common_part_it_reads():
    assert _module_check("tanh").refuted == ("ln",)


def test_the_module_check_is_calibrated_on_its_null():
    """Over 200 disjoint seed blocks of the clean read (E share = 1), the check fires at most at its level (one op: the
    whole `ERROR_RATE`) to the binomial band; the tanh control fires in every one of 20 blocks."""
    blocks = 200
    fires = sum(not _module_check("offset", 5 * k).confirmed for k in range(blocks))
    assert fires <= stats.binom.isf(ERROR_RATE, blocks, ERROR_RATE)
    assert all(_module_check("tanh", 5 * k).refuted for k in range(20))
