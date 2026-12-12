"""Sums whose terms may share a nonzero mean (no flip makes them odd: relu, abs, a square), executed through the shipped
ops (`GraphModel`, float64) against the engine's derivation.

* Over a dim growing along a scaling axis other than width: the sum is coherent, so its executed RMS slope along that
  axis is the derived exponent (a CLT reading would derive half an exponent less). The zero-mean map (odd under its
  weight's flip) is the control: there the CLT exponent is the executed one, so the check can fire both ways.
* Over a fixed dim (`Dependence.uncorrelated`): the exponent is unaffected, but its terms' cross moment is executed
  nonzero, so `UNCORRELATED_COORDINATES` is stated; the zero-mean control executes a null cross moment and states
  nothing.
* A matrix after its own transpose (W^T W h): its input carries the weight's rows, so the sum has the mean f s^2 h
  beside its CLT part; with f growing faster than d the mean leads (the Z-dot term). An untied U is the control."""
import math
from fractions import Fraction

import pytest
import torch
from scipy.stats import t as student_t

from tensor_engine import ADAM, Graph, parameterize
from tensor_engine.graph import total_size
from tensor_engine import provenance
from tensor_engine.provenance import UNCORRELATED_COORDINATES, dilution_extent
from tensor_engine.solve import derive_for
from tensor_engine.torch_model import AxisRatios, GraphModel, Shape
from tensor_engine.validate import draw_inputs
from tests.slope_null import Mean

AXIS, RATIOS, SEEDS = "fx", (4, 16), 64
DRAWS, LEVEL = 32, 1e-3
T_NULL = student_t.ppf(1 - LEVEL / 2, DRAWS - 1)
BASE = {"vocab": 8, "d_model": 16, "heads": 4, "f": 8, "one": 1}
CHAINS = {"zero mean": lambda g, x, c: x, "relu": lambda g, x, c: g.act(x, "relu", c),
          "abs": lambda g, x, c: g.act(x, "abs", c), "square": lambda g, x, c: g.mul(x, x, c)}
HALF = 0.5      # the CLT and coherent readings of a sum lie half an exponent apart


def _embedded(g: Graph):
    vocab, d = g.dim("vocab"), g.dim("d_model", width=1)
    return vocab, g.norm(g.linear(g.input("tokens", vocab), d, "embed"), "ln")


def _contract(chain, f_size: dict) -> Graph:
    """q . k over F, each operand ``chain`` of a fresh map of the normed embedding."""
    g = Graph()
    vocab, h = _embedded(g)
    heads, f = g.dim("heads", width=1), g.dim("f", **f_size)
    q, k = (chain(g, g.linear(h, (heads, f), f"W_{c}"), c) for c in "qk")
    g.loss(g.linear(g.contract(q, k, over=f, name="sum", scale=None, free_axes=("width",)), vocab, "unembed"))
    return g


def _reduce(chain, f_size: dict) -> Graph:
    """The sum over F of ``chain`` of a fresh map of the normed embedding."""
    g = Graph()
    vocab, h = _embedded(g)
    f, one = g.dim("f", **f_size), g.dim("one", base_size=1)
    x = chain(g, g.linear(h, f, "W_q"), "q")
    g.loss(g.linear(g.feature_reduce(x, f, one, "sum", "sum", (-1,), True), vocab, "unembed"))
    return g


def _run(d, ratio: float, seed: int) -> dict:
    torch.manual_seed(seed)
    model = GraphModel(d.graph, d, parameterize(d, ADAM), Shape(BASE, AxisRatios({AXIS: ratio}), {})).double()
    torch.manual_seed(100 + seed)
    return model(None, record=True, inputs=draw_inputs(model, 4, 3))[1]


def _slope(d, seed: int) -> float:
    """One seed's executed RMS slope of the sum along AXIS."""
    small, large = (_run(d, r, seed)["sum"][0].pow(2).mean().sqrt().item() for r in RATIOS)
    return math.log(large / small) / math.log(RATIOS[1] / RATIOS[0])


@pytest.mark.parametrize("build", (_contract, _reduce), ids=("contract", "feature_reduce"))
@pytest.mark.parametrize("name", CHAINS)
def test_sum_over_a_non_width_axis_grows_as_derived(build, name):
    d = derive_for(build(CHAINS[name], {AXIS: 1}), ADAM)
    derived = float(d.forward["sum"].get(AXIS))
    executed = Mean.of([_slope(d, seed) for seed in range(SEEDS)])
    assert all(executed.resolves(derived, derived + s * HALF) for s in (-1, 1)), (name, derived, executed)


def _cross_t(d) -> float:
    """t over independent draws (one unit per seed: its heads and positions share the draw) of the mean of the
    operands' cross moments z_i z_j, i < j along F."""
    upper = torch.triu_indices(BASE["f"], BASE["f"], 1)
    operands = [t.name for t in d.graph.tensors["sum"].producer.inputs]
    units = torch.tensor([sum((z := run[name][0].reshape(-1, BASE["f"]))[:, upper[0]].mul(z[:, upper[1]]).mean().item()
                              for name in operands) for run in (_run(d, 1, seed) for seed in range(DRAWS))])
    return (units.mean() / (units.std() / units.numel() ** 0.5)).item()


@pytest.mark.parametrize("name", CHAINS)
def test_fixed_dim_shared_mean_is_stated(name):
    """A shared mean is stated exactly where the operands' cross moments along F are executed beyond their null (|t|
    past its two-sided LEVEL quantile)."""
    d = derive_for(_contract(CHAINS[name], {"base_size": BASE["f"]}), ADAM)
    stated = any(s.name == UNCORRELATED_COORDINATES.name for s in d.stated)
    t = _cross_t(d)
    assert stated == (abs(t) > T_NULL), (name, stated, t)


def test_dilution_is_credited_only_where_every_summed_dim_grows_along_width_alone():
    """`lineage.diluted` is width-measured: a dim growing along another axis too gets no credit."""
    g = Graph()
    wide, mixed, other = g.dim("wide", width=1), g.dim("mixed", width=1, fx=1), g.dim("other", fx=1)
    assert dilution_extent((wide,)) == 1 and dilution_extent((wide, wide)) == 2
    assert dilution_extent((wide, mixed)) == dilution_extent((other,)) == 0


def _rereads(c_size: dict, summed_by_s: bool) -> Graph:
    """s = sum of Q(e) K(e), then out = sum over d of x s (K x), re-reading K through s's sum (as in test_lineage's
    diluted mix), with one more summed dim c: in s's sum (`summed_reads` dilutes K by its extent) or in out's, beside
    s's second width dim a that out keeps (`product_coherence`)."""
    g = Graph()
    d, h, c = g.dim("d", width=1), g.dim("h"), g.dim("c", **c_size)
    x, e = g.input("x", d, encoding="dense"), g.act(g.input("z", d, encoding="dense"), "relu", name="e")
    if summed_by_s:
        k = g.linear(x, (d, c), "K")
        s = g.mix(g.linear(e, (d, c, h), "Q"), g.linear(e, (d, c), "K_e", shared="K"), (d, c), "s")
        w = g.mul(g.expand(x, (d, c, h), "x2", new=(1, 2)), g.expand(s, (d, c, h), "s2", new=(0, 1)), "w")
        out = g.mix(w, k, d, "out")
    else:
        a = g.dim("a", width=1)
        k = g.linear(x, (d, a), "K")
        s = g.mix(g.linear(e, (d, a, h), "Q"), g.linear(e, (d, a), "K_e", shared="K"), (d, a), "s")
        w = g.mul(g.expand(x, (d, c, a, h), "x2", new=(1, 2, 3)), g.expand(s, (d, c, a, h), "s2", new=(0, 1, 2)), "w")
        out = g.mix(w, g.expand(k, (d, c, a), "k2", new=(1,)), (d, c), "out")
    g.loss(g.linear(out, g.dim("logits"), "head"))
    return g


@pytest.mark.parametrize("summed_by_s", (True, False), ids=("summed_reads", "product_coherence"))
def test_a_reread_through_a_sum_over_a_dim_growing_along_another_axis_is_not_diluted(summed_by_s):
    """Each `dilution_extent` site alone: out reads K diluted (CLT, `DILUTED_READS`) where c grows along width alone,
    and coherent along d (the conservative over-statement) where c also grows along fx."""
    def read(c_size):
        (verdict,) = [r for r in provenance.init_coherence(_rereads(c_size, summed_by_s)) if r.op == "out"]
        return [dim.name for dim in verdict.diluted], "d" in {dim.name for dim in verdict.coherent}
    assert read({"width": 1}) == (["d"], False)
    assert read({"width": 1, "fx": 1}) == ([], True)


def _transposed(kind: str, d_size: dict, k_size: dict | None = None, normed: bool = False) -> Graph:
    """sum = W^T (W h) ("tied"), W^T ((W h) (V h)) ("gated": the own row's factor V h varies over f, so its mean is a
    CLT sum; "copied": W over (k, f), V h copied along k, still apart along f) or U (W h) ("untied"): W maps d to
    f ~ fx; `normed` reads sum through a norm."""
    g = Graph()
    vocab, d, f, k = g.dim("vocab"), g.dim("d", **d_size), g.dim("f", fx=1), g.dim("k", **(k_size or {}))
    h = g.norm(g.linear(g.input("tokens", vocab), d, "embed"), "ln")
    y = g.linear(h, (k, f) if kind == "copied" else f, "W")
    if kind == "gated":
        y = g.mul(y, g.linear(h, f, "V"), "gated")
    if kind == "copied":
        y = g.mul(y, g.expand(g.linear(h, f, "V"), (k, f), "copies", new=(0,)), "gated")
    out = g.linear(y, d, "sum") if kind == "untied" else g.linear(y, d, "sum", shared="W", parameter_transpose=True)
    if normed:
        out = g.norm(out, "ln2")
    g.loss(g.linear(out, vocab, "unembed"))
    return g


@pytest.mark.parametrize("d_size", ({"fx": Fraction(1, 2)}, {}), ids=("both_sides_grow", "fixed_side"))
@pytest.mark.parametrize("kind", ("tied", "gated", "copied", "untied"))
def test_a_matrix_after_its_transpose_reads_its_mean_where_the_summed_side_outgrows_the_other(kind, d_size):
    """The executed slope along fx is the derived one, resolved against the readings half the fan ratio's exponent off
    either way (the tied sum's CLT reading below, the gated sum's coherent one above). Finite size: ms = s^4 f (f + d +
    1) puts the tied slope at most ~0.07 below its exponent at these sizes, under the half gap."""
    g = _transposed(kind, d_size)
    d = derive_for(g, ADAM)
    derived = float(d.forward["sum"].get(AXIS))
    gap = float((total_size((g.dims["f"],)) - total_size((g.dims["d"],))).get(AXIS)) / 2
    sizes = {"vocab": 8, "d": 32, "f": 32, "k": 4}
    rules = parameterize(d, ADAM)

    def slope(seed):
        rms = []
        for ratio in RATIOS:
            torch.manual_seed(seed)
            model = GraphModel(g, d, rules, Shape(sizes, AxisRatios({AXIS: ratio}), {})).double()
            torch.manual_seed(100 + seed)
            rms.append(model(None, record=True, inputs=draw_inputs(model, 4, 3))[1]["sum"][0].pow(2).mean().sqrt())
        return math.log(rms[1] / rms[0]) / math.log(RATIOS[1] / RATIOS[0])
    executed = Mean.of([slope(seed) for seed in range(SEEDS)])
    assert all(executed.resolves(derived, derived + s * gap) for s in (-1, 1)), (derived, executed)


@pytest.mark.parametrize("d_size", ({"fx": Fraction(1, 2)}, {}), ids=("both_sides_grow", "fixed_side"))
@pytest.mark.parametrize("kind, k_size, partial", (("copied", {"fx": 1}, True), ("tied", None, False)))
def test_a_sum_read_through_a_norm_is_attained_only_where_coherent_along_its_whole_summed_side(kind, k_size, partial,
                                                                                                d_size):
    """Copied along a growing k, the sum is coherent along k and CLT along f, so its slice means' sum is not shown
    attained; the tied sum is coherent along all of f and its coherent claim is a lower bound. A norm reading either
    classifies it (no refusal) and leaves its derived scale unchanged."""
    graphs = [_transposed(kind, d_size, k_size, normed) for normed in (False, True)]
    dims = graphs[1].dims
    (verdict,) = [c for c in provenance.init_coherence(graphs[1]) if c.op == "sum"]
    assert set(verdict.over) - set(verdict.coherent) == ({dims["f"]} if partial else set())
    derived = [derive_for(g, ADAM) for g in graphs]
    assert derived[0].forward["sum"] == derived[1].forward["sum"]
    divisors = [s.statement for s in derived[1].stated if s.name == "attained divisors"]
    assert any("scales of sum," in s for s in divisors) == partial, divisors
