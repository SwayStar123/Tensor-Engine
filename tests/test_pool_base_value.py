"""The pool's base-value lower bound (`Pool.base_value`, claims.POOLED_BASE_LOWER): the engine's value against the
claim's formula, the shipped torch pool against it on adversarial inputs, and the guards that keep it true."""
import math
from types import SimpleNamespace
from unittest import mock

import pytest
import torch

from tensor_engine import Graph
from tensor_engine.primitives.base import AT_LEAST, declared_base
from tensor_engine.primitives.pool import pool, tail_mean

D_IN, CHANNELS, BATCH, POSITIONS, SEEDS = 32, 8, 64, 64, 6
KINDS = ("iid", "alternating", "copies", "rank_one_zero_sum")
CASES = ((2, False), (4, True), (16, False))


def _graph(ratio, overlap=False, bias=True, zero_init=True, other_logit_input=False, tie=False, act=False):
    """input -> RMSNorm -> values and logits maps -> pool; returns (graph, pool output, values map, logits map)."""
    g = Graph()
    feats, d, d2 = g.dim("feats", base_size=D_IN), g.dim("d", base_size=CHANNELS), g.dim("d2", base_size=2 * CHANNELS)
    h = g.norm(g.input("x", feats, encoding="dense"), "h", gain=False, eps=0)
    h_z = g.norm(g.input("y", g.dim("feats_z", base_size=D_IN), encoding="dense"), "h_z", gain=False,
                 eps=0) if other_logit_input else h
    width = d2 if overlap else d
    values = g.linear(h, width, "Wv")
    if act:
        values = g.act(values, "tanh", name="v_act")
    logits = g.linear(h_z, width, "Wz", shared="Wv" if tie else None)
    out = g.pool(values, logits, g.dim("block", base_size=ratio), "p", overlap=overlap, bias=bias,
                 out=(d,) if overlap else None, zero_init=zero_init)
    return g, out, values, logits


def _expected(ratio, overlap, logits_base, factor_v=1.0, factor_z=1.0):
    """The claim's bound on the pooled output's RMS from the logits' base value, in the engine's terms."""
    n = ratio * (2 if overlap else 1)
    return abs(factor_v) / abs(factor_z) * tail_mean(logits_base, math.log(n)) / math.sqrt(n)


def _rows(kind, ratio, gen):
    u = torch.randn(BATCH, 1, D_IN, generator=gen, dtype=torch.float64)
    sign = (-1.0) ** torch.arange(POSITIONS).view(1, -1, 1)
    if kind == "iid":
        x = torch.randn(BATCH, POSITIONS, D_IN, generator=gen, dtype=torch.float64)
    elif kind == "alternating":
        x = u * sign
    elif kind == "copies":
        x = u.expand(BATCH, POSITIONS, D_IN)
    else:
        rank = torch.rand(BATCH, POSITIONS // ratio, ratio, generator=gen).argsort(-1).argsort(-1)
        x = u * torch.where(rank < ratio // 2, 1.0, -1.0).reshape(BATCH, POSITIONS, 1).double()
    return x / x.pow(2).mean(-1, keepdim=True).sqrt()


def _executed(rows_v, rows_z, ratio, overlap, scale, gen):
    """(executed E out^2, claim bound (s_v / s_z) f(Z) / n from the executed logits) for one weight draw."""
    width = CHANNELS * (2 if overlap else 1)
    w_v, w_z = (torch.randn(width, D_IN, generator=gen, dtype=torch.float64) / math.sqrt(D_IN) for _ in range(2))
    w_z = scale * w_z
    logits = rows_z @ w_z.T
    out = pool(rows_v @ w_v.T, logits, ratio, overlap=overlap)
    n = ratio * (2 if overlap else 1)
    pooled = logits[:, :POSITIONS // ratio * ratio]
    bound = (1 / scale ** 2) * tail_mean(pooled.pow(2).mean().sqrt().item(), math.log(n)) ** 2 / n
    return out.pow(2).mean().item(), bound


def _averaged(kind_v, kind_z, ratio, overlap, scale):
    gen = torch.Generator().manual_seed(7)
    runs = []
    for _ in range(SEEDS):
        rows_v = _rows(kind_v, ratio, gen)
        rows_z = rows_v if kind_z is None else _rows(kind_z, ratio, gen)
        runs.append(_executed(rows_v, rows_z, ratio, overlap, scale, gen))
    return tuple(sum(r[i] for r in runs) / SEEDS for i in range(2))


@pytest.mark.parametrize("ratio,overlap,bias,factors", [(2, False, True, (1, 1)), (4, True, True, (1, 1)),
                                                        (2, False, False, (1, 1)), (4, True, True, (2.0, 0.5))])
def test_a_pools_lower_base_is_the_claims_bound(ratio, overlap, bias, factors):
    """A pool of fresh maps of one normed input (zero-init bias or none) gets the claim's lower bound, AT_LEAST."""
    g, out, values, logits = _graph(ratio, overlap, bias)
    values.producer.attrs["base_factor"], logits.producer.attrs["base_factor"] = factors
    base = declared_base(out, g)
    z = declared_base(logits, g)
    assert base.side == AT_LEAST
    assert base.value == pytest.approx(_expected(ratio, overlap, z.value, *factors), rel=1e-12)


@pytest.mark.parametrize("scale", (0.3, 1.0, 3.0))
@pytest.mark.parametrize("ratio,overlap", CASES)
@pytest.mark.parametrize("kind", KINDS)
def test_the_executed_pool_meets_its_lower_base(kind, ratio, overlap, scale):
    """The shipped pool's output power on adversarial inputs is at least the claim's bound from its logits."""
    power, bound = _averaged(kind, None, ratio, overlap, scale)
    assert power >= bound


@pytest.mark.parametrize("ratio", (2, 16))
def test_logits_of_another_input_break_the_bound_and_the_engine_declines(ratio):
    """Logits reading another input (constant over a block) pool alternating values to zero, below the formula; None."""
    power, bound = _averaged("alternating", "copies", ratio, False, 0.3)
    assert power < bound
    g, out, _, _ = _graph(ratio, other_logit_input=True)
    assert declared_base(out, g) is None


@pytest.mark.parametrize("variant", ({"tie": True}, {"bias": True, "zero_init": False}, {"act": True}))
def test_unfresh_producers_or_a_nonzero_bias_get_no_bound(variant):
    """Tied maps, a constant-initialised bias and values through a nonlinearity each get no bound."""
    g, out, _, _ = _graph(2, **variant)
    assert declared_base(out, g) is None


def test_a_planted_shared_input_check_makes_the_engine_claim_what_the_executed_pool_violates():
    """Dropping the shared-input requirement, the engine claims a bound the executed pool falls below."""
    g, out, _, _ = _graph(2, other_logit_input=True)

    def lax(t):
        op = t.producer
        return None if op is None or op.kind != "linear" else SimpleNamespace(inputs=(None,), attrs=op.attrs)

    with mock.patch("tensor_engine.primitives.pool._fresh_map", lax):
        claimed = declared_base(out, g)
    assert claimed is not None and claimed.side == AT_LEAST
    power, _ = _averaged("alternating", "copies", 2, False, 1.0)
    assert math.sqrt(power) < claimed.value


def test_a_one_slot_pool_keeps_its_values_base():
    """With one slot a block the pool's output is its values: the same base."""
    g, out, values, _ = _graph(1)
    assert declared_base(out, g) == declared_base(values, g)
