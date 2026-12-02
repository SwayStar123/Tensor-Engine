"""A LayerNorm after an exact shift (todo O27): centring removes an offset or a summand broadcast along every centred
entry, so the norm divides by the deviation of the tensor before them (`rules.read_inputs`). Executed through
`GraphModel`, the slopes meet the derived exponents at eps 0 and on the floored divisor's branch; its crossover, read
off that tensor, is recorded and the rows past it are undetermined. Negative control: a nonlinearity after the offset
keeps a common part no exact shift separates: the derivation still states `LAYER_NORM_UNCORRELATED`, the executed
slopes miss its exponents, and the premise's module check (`validate.layer_norm_uncorrelated`) refutes it."""
from functools import cache

import pytest
import torch
from scipy import stats

from tensor_engine import ADAM, Graph, derive_for, parameterize, rules, validate
from tensor_engine.assumptions import LAYER_NORM_UNCORRELATED, LAYER_NORM_UNCORRELATED_BEYOND_SAMPLE
from tensor_engine.crossover import FLOORED_DIVISOR
from tensor_engine.errors import DerivationError
from tensor_engine.exponents import Mono
from tensor_engine.graph import Count, Reduction
from tensor_engine.objectives import CROSS_ENTROPY
from tensor_engine.torch_model import GraphModel, Shape
from tensor_engine.validate import ERROR_RATE, SMALL_SIZES
from tests import bands

BASE = {"din": 8, "d": 64, "e": 4, "k": 4, "one": 8}
RATIOS = (1, 2, 4, 8, 16)
SEEDS = 8
# the rows whose reading the shift decides: the norm's change and the gradients through its divisor
ACTS = ("tanh", "relu", "gelu")
THROUGH = (("grad", "moved"), ("grad", "embed"), ("param", "embed"), ("delta", "ln"))


def shifted(eps: float, how: str = "offset", base_factor: float | None = None, kind: str = "layer",
            decay: bool = True) -> Graph:
    """x -> embed -> width^-1 (``decay``) -> + a dominating Theta(1) part -> norm -> head. ``how``: a scalar offset, a
    summand broadcast along every feature (a mean of a fixed input), or an offset then an activation (a common part
    no exact shift separates)."""
    g = Graph()
    din, d, one = g.dim("din", base_size=8), g.dim("d", width=1, base_size=64), g.dim("one", base_size=8)
    small = g.scale(g.linear(g.input("x", din, encoding="dense"), d, "embed"), Mono.of(width=-1 if decay else 0),
                    "small", base_factor=base_factor)
    if how == "broadcast":
        e = g.dim("e", base_size=4)
        common = g.feature_reduce(g.input("c", e, encoding="dense"), e, (), "common", "mean", (-1,), False)
        moved = g.add(small, g.expand(common, (d,), "spread", new=(0,)), "moved")
    else:
        moved = g.offset(small, "moved", value=1.0)
    if how in ACTS:
        moved = g.act(moved, how, "bent")
    g.loss(g.linear(g.norm(moved, "ln", gain=False, kind=kind, eps=eps), one, "head"), CROSS_ENTROPY)
    return g


def _norm(graph: Graph):
    return next(op for op in graph.ops if op.kind == "norm")


@cache
def _checked(eps: float, how: str, base_factor: float | None = None) -> dict:
    checks = validate.conformance(shifted(eps, how, base_factor), ADAM, "width", ratios=RATIOS, base=BASE,
                                  seeds=SEEDS)
    return {(c.quantity, c.name): c for c in checks}


def _model(graph: Graph, base: dict = BASE) -> validate.ShippedModel:
    return validate.ShippedModel(derive_for(graph, ADAM), ADAM, base, {}, inputs_are_data=True)


@cache
def _shipped(how: str, base_factor: float | None = None, width: int = 64) -> validate.ShippedModel:
    """An activation's graph keeps its shift from dominating (no width^-1): else the derivation refuses it."""
    return _model(shifted(0.0, how, base_factor, decay=how not in ACTS), {**BASE, "d": width})


def _module_check(how: str, first_seed: int = 0, base_factor: float | None = None, width: int = 64):
    return validate.layer_norm_uncorrelated(_shipped(how, base_factor, width), first_seed=first_seed)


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


@pytest.mark.parametrize("how", ACTS)
def test_a_shift_outgrowing_its_operand_before_a_map_is_refused(how):
    """tanh(small + 1) with small ~ width^-1: the common part dominates the deviation the norm's rules read whole
    (on master 8 conformance rows missed, e.g. grad embed derived -1.5 against -0.87 executed)."""
    with pytest.raises(DerivationError, match=rf"ln: its input bent maps moved, the output of offset,.*along width "
                                              rf"\(n\^-1 below 1\).*{LAYER_NORM_UNCORRELATED.name}"):
        derive_for(shifted(0.0, how), ADAM)


@pytest.mark.parametrize("how", ACTS)
def test_a_shift_not_below_its_operand_before_a_map_derives_and_states_both_statements(how):
    d = derive_for(shifted(0.0, how, 20.0, decay=False), ADAM)
    assert {LAYER_NORM_UNCORRELATED, LAYER_NORM_UNCORRELATED_BEYOND_SAMPLE} <= set(d.stated)


@pytest.mark.parametrize("base_factor", [None, 20.0])
def test_the_check_reads_the_sampled_share_of_a_mapped_common_part(base_factor):
    """tanh(20 z + 1) is nearly linear (share ~ 1, confirmed); tanh(z + 1) keeps a common part (refuted): the verdict is
    the margin's, the bound on the mean share against 1."""
    reading = _module_check("tanh", base_factor=base_factor)
    (margin,) = reading.margins["ln"]
    assert reading.confirmed == (margin >= 1)
    assert (margin >= 1) == (base_factor is not None)


@pytest.mark.slow
def test_a_mapped_common_part_not_outgrowing_the_deviation_keeps_the_exponents():
    """The derivation's exponents are exact where the common part's share is below 1 by a constant: tanh(z + 1)."""
    d = derive_for(shifted(0.0, "tanh", decay=False), ADAM)
    assert LAYER_NORM_UNCORRELATED in d.stated
    checks = validate.conformance(shifted(0.0, "tanh", decay=False), ADAM, "width", ratios=RATIOS, base=BASE,
                                  seeds=SEEDS)
    assert validate.off(list(checks), SMALL_SIZES) == []


@pytest.mark.parametrize("how", ["offset", "broadcast"])
def test_the_module_check_confirms_the_read_tensor(how):
    assert _module_check(how).confirmed


def test_the_module_check_refutes_a_common_part_it_reads():
    assert _module_check("tanh").refuted == ("ln",)


def test_the_module_check_is_calibrated_on_its_null():
    """Over 200 disjoint seed blocks of the clean read (E share = 1), at width 64 and at 16, the check fires at most
    at its level (one op: the whole `ERROR_RATE`) to the proportion band; the tanh control fires in every one of 20
    blocks."""
    blocks = 200
    for width in (64, 16):
        fires = sum(not _module_check("offset", 5 * k, width=width).confirmed for k in range(blocks))
        assert fires / blocks <= ERROR_RATE + bands.proportion(blocks, ERROR_RATE), width
    assert all(_module_check("tanh", 5 * k).refuted for k in range(20))


def test_the_module_check_leaves_a_one_entry_statistic_unmeasured():
    g = Graph()
    din, d, one = g.dim("din", base_size=8), g.dim("d", base_size=1), g.dim("one", base_size=8)
    moved = g.offset(g.linear(g.input("x", din, encoding="dense"), d, "embed"), "moved", value=1.0)
    g.loss(g.linear(g.norm(moved, "ln", gain=False, kind="layer", eps=0.0), one, "head"), CROSS_ENTROPY)
    reading = validate.layer_norm_uncorrelated(_model(g, {**BASE, "d": 1}))
    assert "one entry" in reading.unmeasured["ln"] and not reading.margins
    assert not reading.confirmed and not reading.refuted


def test_the_module_check_leaves_an_exactly_zero_read_tensor_unmeasured():
    g = Graph()
    din, d, one = g.dim("din", base_size=8), g.dim("d", width=1, base_size=64), g.dim("one", base_size=8)
    moved = g.offset(g.linear(g.input("x", din, encoding="dense"), d, "zero", zero_init=True), "moved", value=1.0)
    g.loss(g.linear(g.norm(moved, "ln", gain=False, kind="layer", eps=1e-6), one, "head"), CROSS_ENTROPY)
    reading = validate.layer_norm_uncorrelated(_model(g))
    assert "exactly zero" in reading.unmeasured["ln"] and not reading.margins


def test_the_module_check_leaves_a_graph_input_shift_source_unmeasured():
    g = Graph()
    d, one = g.dim("d", width=1, base_size=64), g.dim("one", base_size=8)
    moved = g.offset(g.input("xin", d, encoding="dense"), "moved", value=1.0)
    g.loss(g.linear(g.norm(moved, "ln", gain=False, kind="layer", eps=0.0), one, "head"), CROSS_ENTROPY)
    assert rules.read_inputs(_norm(g)) == (g.tensors["xin"],)
    reading = validate.layer_norm_uncorrelated(_model(g))
    assert "graph input xin" in reading.unmeasured["ln"] and not reading.margins


def test_a_centred_norm_over_batch_and_positions_reads_the_tensor_before_a_scalar_offset():
    """BatchNorm's statistic (one per feature): a shift the same at every position is removed."""
    g = Graph()
    din, d, one = g.dim("din", base_size=8), g.dim("d", width=1, base_size=64), g.dim("one", base_size=8)
    h = g.linear(g.input("x", din, encoding="dense"), d, "embed")
    over = Reduction.of(g, (Count(Mono.of(batch=1), "batch"), Count(g.seq)), "nrm", ((0, 1), 3))
    g.loss(g.linear(g.norm(g.offset(h, "moved", value=1.0), "ln", gain=False, kind="layer", over=over, eps=0.0), one,
                    "head"), CROSS_ENTROPY)
    d = derive_for(g, ADAM)
    assert rules.read_inputs(_norm(g)) == (h,)
    assert d.grad["moved"] == d.grad["ln"] - d.forward["embed"]


def _broadcast_graph(streamed: bool = False) -> Graph:
    """x -> embed -> width^-1 (-> a residual block, when ``streamed``) + the broadcast of a trained mean of a fixed
    input -> norm -> head."""
    g = Graph()
    din, d, one, e = (g.dim("din", base_size=8), g.dim("d", width=1, base_size=64), g.dim("one", base_size=8),
                      g.dim("e", base_size=4))
    k = g.dim("k", base_size=4)
    small = g.scale(g.linear(g.input("x", din, encoding="dense"), d, "embed"), Mono.of(width=-1), "small")
    if streamed:
        s = g.stream(small, "s", depth=Mono.of(depth=1))
        small = g.residual(s, g.linear(g.norm(s, "ln0", gain=False, kind="layer", eps=0.0), d, "W"), "res")
    mean = g.feature_reduce(g.linear(g.input("c", e, encoding="dense"), k, "tw"), k, (), "common", "mean", (-1,), False)
    moved = g.add(small, g.expand(mean, (d,), "spread", new=(0,)), "moved")
    g.loss(g.linear(g.norm(moved, "ln", gain=False, kind="layer", eps=0.0), one, "head"), CROSS_ENTROPY)
    return g


@pytest.mark.slow
def test_a_broadcast_summands_own_gradient_is_zero_in_the_derivation_and_at_rounding_when_executed():
    """The norm annihilates a shift the same at every feature, so the mean before the expand gets no gradient."""
    graph = _broadcast_graph()
    d = derive_for(graph, ADAM)
    assert d.grad["common"] is None and d.grad["spread"] is not None
    torch.manual_seed(0)
    model = GraphModel(graph, d, parameterize(d, ADAM), Shape(BASE, {"width": 1}, {})).double()
    inputs = {"x": torch.randn(2, 4, 8).double(), "c": torch.randn(2, 4, 4).double()}
    (out,), recorded = model(None, record=True, retain_grad=True, inputs=inputs)
    out.sum().backward()
    own, spread = (recorded[name][0].grad.abs().max().item() for name in ("common", "spread"))
    assert spread > 0 and own <= 100 * torch.finfo(torch.float64).eps * BASE["d"] * spread


@pytest.mark.slow
def test_a_broadcast_summand_on_a_residual_stream_derives_and_conforms_through_the_shift():
    """The norm reads the stream's end `res` (`rules.read_inputs`); the rows through the shift meet their exponents."""
    graph = _broadcast_graph(streamed=True)
    assert [t.name for t in rules.read_inputs(graph.tensors["ln"].producer)] == ["res"]
    checks = {(c.quantity, c.name): c for c in validate.conformance(
        graph, ADAM, "width", ratios=RATIOS, base=BASE, base_depth={"s": 2}, seeds=SEEDS,
        init_independent_of=("depth",))}
    through = [checks[key] for key in (("grad", "embed"), ("grad", "res"), ("grad", "s"), ("delta", "ln"))]
    assert all(c.undetermined is None for c in through)
    assert validate.off(through, SMALL_SIZES) == []
