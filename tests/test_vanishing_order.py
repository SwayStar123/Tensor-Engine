"""`Primitive.vanishing_order` against the executed op: the measured k of P(|y| <= rho) ~ rho^k over a normaliser's
statistic, near 0, at the order the rule declares; a Gaussian image of the statistic's size (no declared order)
vanishes far faster, so the measurement can tell them apart."""
import math
from types import SimpleNamespace

import torch
import torch.nn.functional as F

from tensor_engine import Graph
from tensor_engine.primitives.norm import Orders
from tensor_engine.torch_ops import delta_rule
from tests import bands

N, DK, DV = 400_000, 8, 8


def order(norms: torch.Tensor, quantile: float, shrink: float) -> tuple[float, float]:
    """(k, its standard error) from the counts below rho and rho / shrink, rho the norms' ``quantile`` (so the outer
    count is fixed and the inner one binomial: Var log = 1 / inner - 1 / outer)."""
    rho = norms.quantile(quantile).item()
    near, nearer = (norms <= rho).sum().item(), (norms <= rho / shrink).sum().item()
    return math.log(near / nearer) / math.log(shrink), math.sqrt(1 / nearer - 1 / near) / math.log(shrink)


def delta_op():
    g = Graph()
    heads, dk, dv = g.dim("heads", width=1), g.dim("dk"), g.dim("dv")
    q, k = (g.input(name, (heads, dk), encoding="dense") for name in ("q", "k"))
    o = g.delta_rule(q, k, g.input("v", (heads, dv), encoding="dense"), None, None, "o")
    return o.producer


def test_the_delta_rules_output_vanishes_with_its_declared_order():
    """o_0 = beta_0 (q_0 . k_0) v_0 from the zero state, q and k unit and independent: order 1, as declared."""
    gen = torch.Generator().manual_seed(0)
    q, k = (F.normalize(torch.randn(N, 1, 1, DK, generator=gen, dtype=torch.float64), dim=-1) for _ in range(2))
    v = torch.randn(N, 1, 1, DV, generator=gen, dtype=torch.float64)
    beta = torch.sigmoid(torch.randn(N, 1, 1, generator=gen, dtype=torch.float64))
    norms = delta_rule(q, k, v, None, beta)[:, 0, 0].norm(dim=-1)
    measured, se = order(norms, 1e-2, 4.0)
    assert abs(measured - Orders(None).of(delta_op().output, DV)) <= bands.z() * se, (measured, se)


def test_a_gaussian_image_of_the_statistics_size_vanishes_with_order_above_four():
    """Negative control: a linear map's Gaussian output over 8 entries has order 8 (no declaration), far above the
    delta rule's 1 and the tail guard's 4."""
    norms = torch.randn(N, DV, generator=torch.Generator().manual_seed(1), dtype=torch.float64).norm(dim=-1)
    measured, se = order(norms, 0.1, 2.0)
    assert measured - bands.z() * se > 4, (measured, se)


def _sizes(dv: int):
    """A build's sizes as `Primitive.vanishing_rows` reads them (``ctx.numel``)."""
    sizes = {"heads": 2, "dk": DK, "dv": dv}
    return SimpleNamespace(numel=lambda dims: math.prod(sizes[d.name] for d in dims))


def test_the_delta_rule_declares_exactly_its_order_one_positions_vanishing():
    """`DeltaRule.vanishing_rows` against the executed scan: position t's read has order min(t + 1, dk, dv), so only
    the declared leading positions measure order 1 and the next one order 2; a one-entry value makes every position
    order 1, all declared."""
    from tensor_engine.primitives import of
    op = delta_op()
    carried = [0] * len(op.inputs)
    rows = of(op).vanishing_rows(op, carried)
    assert rows == of(op).vanishing_rows(op, carried, _sizes(DV)) == 1
    assert math.isinf(of(op).vanishing_rows(op, carried, _sizes(1)))
    gen = torch.Generator().manual_seed(2)
    q, k = (F.normalize(torch.randn(N, rows + 1, 1, DK, generator=gen, dtype=torch.float64), dim=-1) for _ in range(2))
    v = torch.randn(N, rows + 1, 1, DV, generator=gen, dtype=torch.float64)
    beta = torch.sigmoid(torch.randn(N, rows + 1, 1, generator=gen, dtype=torch.float64))
    norms = delta_rule(q, k, v, None, beta)[:, :, 0].norm(dim=-1)
    for t in range(rows + 1):
        measured, se = order(norms[:, t], 1e-2, 4.0)
        assert abs(measured - min(t + 1, DK, DV)) <= bands.z(rows + 1) * se, (t, measured, se)



def test_a_rows_vanishing_count_carries_through_a_map_and_not_through_a_dense_sum():
    """`norm.leading_vanishing_rows` along producers: a linear map of the delta rule's read keeps its vanishing first
    row (W o_0 vanishes on the same hyperplane); a sum with a dense input does not (its row 0 is the input's)."""
    from tensor_engine.primitives.norm import leading_vanishing_rows
    g = Graph()
    heads, dk, dv = g.dim("heads", width=1), g.dim("dk"), g.dim("dv")
    q, k = (g.input(name, (heads, dk), encoding="dense") for name in ("q", "k"))
    o = g.delta_rule(q, k, g.input("v", (heads, dv), encoding="dense"), None, None, "o")
    mapped = g.linear(o, dv, "w")
    summed = g.add(mapped, g.input("x", mapped.dims, encoding="dense"))
    assert (leading_vanishing_rows(o), leading_vanishing_rows(mapped), leading_vanishing_rows(summed)) == (1, 1, 0)
