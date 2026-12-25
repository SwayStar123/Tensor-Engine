"""`measurable.radial_free`, which discharges a norm's `BOUNDED_RADIAL_SHARE_BEYOND_SAMPLE`: where it holds the
executed output gradient is orthogonal to the output on every statistic; a bias, a residual, a statistic over part of
a position and a floored reader each have a control whose executed gradient is not (the discharge would be false
there) and which it refuses."""
import pytest
import torch

from tensor_engine import ADAM, derive_for, measurable
from tensor_engine.assumptions import (BOUNDED_RADIAL_SHARE, BOUNDED_RADIAL_SHARE_BEYOND_SAMPLE, NORM_EPS_NEGLIGIBLE,
                                       Decision)
from tensor_engine.graph import Graph
from tensor_engine.objectives import CROSS_ENTROPY
from tensor_engine.validate import ShippedModel, radial_floor

BASE = {"in": 16, "hidden": 32, "mid": 24, "out": 8, "pairs": 2, "half": 16, "flat": 256}
SEEDS = 3


def _graph(case: str) -> Graph:
    """x -> W_in -> norm -> W_mid (no bias) -> next (an eps-free norm) -> W_out, and one departure per ``case``."""
    g = Graph()
    d_in, n, m, d_out = g.dim("in"), g.dim("hidden", width=1), g.dim("mid", width=1), g.dim("out")
    x = g.input("x", d_in, encoding="dense")
    if case == "slice":             # the producer's statistics are halves of a position's features
        pairs, half = g.dim("pairs"), g.dim("half", width=1)
        split = g.reshape(g.linear(x, n, "W_in"), (pairs, half), "split")
        y = g.reshape(g.norm(split, "norm", gain=False, eps=0., over=(half,)), (n,), "joined")
    elif case == "rows":            # and the rows of a square of one repeated dim
        half = g.dim("half", width=1)
        y = g.norm(g.linear(x, (half, half), "W_in"), "norm", gain=False, eps=0., over=(half,))
        y = g.reshape(y, (g.dim("flat", width=2),), "joined")
    else:
        y = g.norm(g.linear(x, n, "W_in"), "norm", gain=case == "gain", eps=0.)
    z = g.linear(y, n if case == "residual" else m, "W_mid")
    if case == "bias":
        z = g.bias(z, "b_mid")
    if case == "relu":
        z = g.act(z, "relu", name="rectified")
    z = g.norm(z, "next", gain=False, eps={"eps": 0.5, "floor": 1e6}.get(case, 0.))
    if case == "residual":          # the output also passes the next norm
        z = g.add(z, y, "skip")
    g.loss(g.linear(z, d_out, "W_out"), CROSS_ENTROPY)
    return g


class _Biased(ShippedModel):
    """The shipped model with its biases set to one (a trained value: at their zero init a bias is absent)."""

    def _taped(self, seed, run, dtype=None):
        def edited(model, inputs):
            with torch.no_grad():
                for key, p in model.params.items():
                    if key.startswith("b_"):
                        p.fill_(1.)
            run(model, inputs)
        return super()._taped(seed, edited, dtype)


def _radial_cosine(d) -> tuple[float, float]:
    """The largest |<g, y>| / (|g| |y|) over the norm's executed statistics and seeds, and its rounding floor."""
    model = _Biased(d, ADAM, BASE)
    op = next(op for op in d.graph.ops if op.output.name == "norm")
    entries = BASE[op.attrs["over"].extents[0].name]
    worst = 0.0
    for seed in range(SEEDS):
        (use,) = model.gradients([op], (), seed).uses[op]
        y, g = (t.double().reshape(-1, entries) for t in (use.run(list(use.inputs)).detach(), use.grad))
        worst = max(worst, ((g * y).sum(-1).abs() / (g.norm(dim=-1) * y.norm(dim=-1))).max().item())
    return worst, radial_floor(entries, use.grad.dtype)


def _read(case: str):
    """(the derivation, the norm, its premises as stated at this use, the remainder's decided entries)."""
    d = derive_for(_graph(case), ADAM)
    op = next(op for op in d.graph.ops if op.output.name == "norm")
    decided = [x for x in d.decided if x.name == BOUNDED_RADIAL_SHARE_BEYOND_SAMPLE.name]
    return d, op, d.stated_at(op, measurable.analyse(d.graph)), decided


@pytest.mark.parametrize("case", ["exact", "gain", "relu"])
def test_a_degree_zero_reader_discharges_the_remainder_and_the_executed_gradient_is_tangential(case):
    d, op, stated, decided = _read(case)
    assert BOUNDED_RADIAL_SHARE in stated and BOUNDED_RADIAL_SHARE_BEYOND_SAMPLE not in stated
    assert NORM_EPS_NEGLIGIBLE not in stated
    assert [x.outcome for x in decided] == [Decision.DERIVED] and "radial_free" in decided[0].reason
    cosine, floor = _radial_cosine(d)
    assert cosine <= floor


@pytest.mark.parametrize("case", ["bias", "residual", "slice", "rows", "floor"])
def test_each_condition_has_a_control_with_a_radial_gradient_that_is_refused(case):
    d, op, stated, decided = _read(case)
    assert BOUNDED_RADIAL_SHARE_BEYOND_SAMPLE in stated and not decided
    assert _radial_cosine(d)[0] > 0.1


def test_a_floored_reader_leaves_its_eps_premise_in_place_of_the_remainder():
    """With eps > 0 the radial pairing is eps / (m + eps) of the reader's own: zero only in that reading."""
    d, op, stated, decided = _read("eps")
    assert NORM_EPS_NEGLIGIBLE in stated and BOUNDED_RADIAL_SHARE_BEYOND_SAMPLE not in stated
    assert decided[0].reason.endswith(f"under {NORM_EPS_NEGLIGIBLE.name}")
    assert _radial_cosine(d)[0] > 0.1
