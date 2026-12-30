"""A plain softmax attention block over token ids derives, builds and predicts its init moments in every optimizer x gauge
of the execution grid (`tools.behaviour_dump`): its weights and values meet across positions through the ids' Gram, which
attend's init moment carries through the values' position correlation (`Dependence.across_moment`,
`provenance.GRAM_ACROSS_POSITIONS`); the unit constant set from it is unit in execution, and dropping that term is not."""
from tensor_engine.objectives import CROSS_ENTROPY
import math
from itertools import product
from dataclasses import replace

import pytest
import torch

from tensor_engine import Graph, derive_for, parameterize
from tensor_engine.calculus import ADAM
from tensor_engine.model_zoo import models as M
from tensor_engine.parameterization import UnitInit
from tensor_engine.provenance import GRAM_ACROSS_POSITIONS, correlated_operands
from tensor_engine.torch_model import GraphModel, Shape
from tests import bands
from tests.derivation_grid import BASE
from tools.behaviour_dump import UNIT_GAUGE_OPTIMIZERS, _optimizers


BLOCKS = {"plain": lambda: M.attention_block(), "scaled": lambda: M.attention_block("scaled"),
          "norm_unit": lambda: M.attention_block("norm", unit=True)}
GRID = [pytest.param(case, gauge, id=f"{case[1]}-{gauge}-{case[0]}")
        for case in product(BLOCKS, _optimizers())
        for gauge in (("mup", "unit") if case[1] in UNIT_GAUGE_OPTIMIZERS else ("mup",))]
SHAPE = Shape(BASE, {"width": 2.0, "depth": 1.5}, {})


def _derived(block, optimizer):
    graph = BLOCKS[block]()
    d = derive_for(graph, optimizer, init_independent_of=("depth",))
    return graph, d


def _model(graph, d, rules, gauge, shape=SHAPE):
    unit = gauge == "unit"
    return GraphModel(graph, d, rules, shape, unit=unit, seq_len=8 if unit else None)


@pytest.fixture(scope="module")
def block_derivation(request):
    block, name = request.param
    optimizer = _optimizers()[name]
    graph, d = _derived(block, optimizer)
    return graph, d, optimizer


@pytest.mark.parametrize("block_derivation, gauge", GRID, indirect=["block_derivation"], scope="module")
def test_an_attention_block_derives_in_every_gauge_and_optimizer(block_derivation, gauge):
    graph, d, optimizer = block_derivation
    rules = parameterize(d, optimizer, UnitInit()) if gauge == "unit" else parameterize(d, optimizer)
    model = _model(graph, d, rules, gauge)
    attn = next(op.output.name for op in graph.ops if op.kind == "attend")
    rms, rho = model.predicted_rms(8, with_rho=True)[attn][0]
    assert math.isfinite(rms) and rms > 0 and 0 <= rho <= 1
    tokens = torch.randint(0, SHAPE.size(graph, "vocab"), (2, 8), generator=torch.Generator().manual_seed(1))
    (logits,), _ = model(tokens, record=True)
    assert torch.isfinite(logits).all()


@pytest.mark.parametrize("own_values", [False, True], ids=["shared input", "values of their own"])
def test_the_shared_input_meeting_is_detected_and_stated(own_values):
    """What the grid's derivations rest on: the attend over one token input keeps an across-only record
    (`Correlated.across`) and states `GRAM_ACROSS_POSITIONS` with its init-moment clause; values of tokens of their
    own are independent of the weights across positions, but ids share a mean: their average is read coherent, and its
    init moment carries that mean through the ids' rho, so it states the same clause."""
    graph = M.attention_block("norm", unit=True, own_values=own_values)
    found = [c for c in correlated_operands(graph)[0] if c.op == "attn"]
    assert [(c.across, bool(c.growing)) for c in found] == [(not own_values, True)]
    stated = [s for s in derive_for(graph, ADAM).stated if s.name == GRAM_ACROSS_POSITIONS.name]
    assert stated == [replace(GRAM_ACROSS_POSITIONS, at=("attn",))]


def _pool_over_tokens() -> Graph:
    """Values and logits of one normed token input pooled over a block growing along compression."""
    g = Graph()
    vocab, d = g.dim("vocab"), g.dim("d", width=1)
    h = g.norm(g.linear(g.input("tokens", vocab), d, "embed"), "h")
    pooled = g.pool(g.linear(h, d, "W_v"), g.linear(h, d, "W_z"), g.dim("block", compression=1), "pooled", bias=False)
    g.loss(g.linear(pooled, vocab, "W_out"), CROSS_ENTROPY)
    return g


@pytest.mark.parametrize("gauge", ["mup", "unit"])
def test_a_pool_whose_values_and_logits_meet_only_across_positions_predicts_its_init_moment(gauge):
    """pool's across-only meeting (`Dependence.across_moment`) leaves its init moment a rule, as attend's: an across
    record, no refusal, and a finite moment in both gauges."""
    graph = _pool_over_tokens()
    assert [c.across for c in correlated_operands(graph)[0] if c.op == "pooled"] == [True]
    d = derive_for(graph, ADAM)
    rules = parameterize(d, ADAM, UnitInit()) if gauge == "unit" else parameterize(d, ADAM)
    model = GraphModel(graph, d, rules, Shape({"vocab": 32, "d": 16, "block": 4}, {"width": 2.0, "compression": 1.0},
                                              {}), unit=gauge == "unit", seq_len=8 if gauge == "unit" else None)
    assert "pooled" not in model.unpredicted
    rms, rho = model.predicted_rms(8, with_rho=True)["pooled"][0]
    assert math.isfinite(rms) and rms > 0 and 0 <= rho <= 1


def test_the_unit_constant_carries_the_ids_gram_across_positions():
    """attend's unit constant at width x4 (vocab 32, T = 8): executed RMS 1 within the band of the mean square over 300 seeds; the
    same constants predicted without the across term (input rho 0) sit outside it."""
    shape = Shape(BASE, {"width": 4.0, "depth": 1.5}, {})
    graph, d = _derived("norm_unit", ADAM)
    rules = parameterize(d, ADAM, UnitInit())
    model = _model(graph, d, rules, "unit", shape)
    attn = next(op.output.name for op in graph.ops if op.kind == "attend")
    vocab = shape.size(graph, "vocab")
    ms = []
    for seed in range(300):
        torch.manual_seed(seed)
        # The constructor samples these same parameters in graph order. Unit scales depend only on the rules and shape.
        for key, value in model.initial_params().items():
            model.params[key] = value
        tokens = torch.randint(0, vocab, (8, 8), generator=torch.Generator().manual_seed(10_000 + seed))
        with torch.no_grad():
            _, rec = model(tokens, record=True)
        ms.append(float(rec[attn][0].pow(2).mean()))
    ms = torch.tensor(ms, dtype=torch.float64)
    band = bands.mean(ms.numpy(), tests=2)                    # the mean square's band; the RMS is its monotone image
    without = model.predicted_rms(8, input_rho=0.0)[attn][0]
    assert model.predicted_rms(8)[attn][0] == pytest.approx(1.0)
    assert abs(ms.mean().item() - 1.0) < band
    assert abs(ms.mean().item() - without ** 2) > band
