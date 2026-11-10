"""A plain softmax attention block over token ids derives, builds and predicts its init moments in every optimizer x gauge
of the execution grid (`tools.behaviour_dump`): its weights and values meet across positions through the ids' Gram, which
attend's init moment carries through the values' position correlation (`Dependence.across_moment`,
`provenance.GRAM_ACROSS_POSITIONS`); the unit constant set from it is unit in execution, and dropping that term is not."""
import math

import pytest
import torch

from tensor_engine import derive_for, parameterize
from tensor_engine.calculus import ADAM
from tensor_engine.model_zoo import models as M
from tensor_engine.parameterization import UnitInit
from tensor_engine.torch_model import GraphModel, Shape
from tests.derivation_grid import BASE
from tools.behaviour_dump import UNIT_GAUGE_OPTIMIZERS, _optimizers

BLOCKS = {"plain": lambda: M.attention_block(), "scaled": lambda: M.attention_block("scaled"),
          "norm_unit": lambda: M.attention_block("norm", unit=True)}
GRID = [(o, gauge) for o in _optimizers() for gauge in (("mup", "unit") if o in UNIT_GAUGE_OPTIMIZERS else ("mup",))]
SHAPE = Shape(BASE, {"width": 2.0, "depth": 1.5}, {})


def _model(block, optimizer, gauge, shape=SHAPE):
    graph = BLOCKS[block]()
    d = derive_for(graph, optimizer, init_independent_of=("depth",))
    rules = parameterize(d, optimizer, UnitInit()) if gauge == "unit" else parameterize(d, optimizer)
    unit = gauge == "unit"
    return graph, GraphModel(graph, d, rules, shape, unit=unit, seq_len=8 if unit else None)


@pytest.mark.parametrize("block", BLOCKS)
@pytest.mark.parametrize("name, gauge", GRID)
def test_an_attention_block_derives_in_every_gauge_and_optimizer(block, name, gauge):
    graph, model = _model(block, _optimizers()[name], gauge)
    attn = next(op.output.name for op in graph.ops if op.kind == "attend")
    rms, rho = model.predicted_rms(8, with_rho=True)[attn][0]
    assert math.isfinite(rms) and rms > 0 and 0 <= rho <= 1
    tokens = torch.randint(0, SHAPE.size(graph, "vocab"), (2, 8), generator=torch.Generator().manual_seed(1))
    (logits,), _ = model(tokens, record=True)
    assert torch.isfinite(logits).all()


@pytest.mark.slow
def test_the_unit_constant_carries_the_ids_gram_across_positions():
    """attend's unit constant at width x4 (vocab 32, T = 8): executed RMS 1 within 3 standard errors over 300 seeds; the
    same constants predicted without the across term (input rho 0) sit more than 5 standard errors away."""
    shape = Shape(BASE, {"width": 4.0, "depth": 1.5}, {})
    graph, model = _model("norm_unit", ADAM, "unit", shape)
    attn = next(op.output.name for op in graph.ops if op.kind == "attend")
    vocab = shape.size(graph, "vocab")
    ms = []
    for seed in range(300):
        torch.manual_seed(seed)
        _, executed = _model("norm_unit", ADAM, "unit", shape)
        tokens = torch.randint(0, vocab, (8, 8), generator=torch.Generator().manual_seed(10_000 + seed))
        _, rec = executed(tokens, record=True)
        ms.append(float(rec[attn][0].pow(2).mean()))
    ms = torch.tensor(ms, dtype=torch.float64)
    rms, se = math.sqrt(ms.mean()), float(ms.std()) / math.sqrt(len(ms)) / (2 * math.sqrt(ms.mean()))
    without = model.predicted_rms(8, input_rho=0.0)[attn][0]
    assert model.predicted_rms(8)[attn][0] == pytest.approx(1.0)
    assert abs(rms - 1.0) < 3 * se
    assert abs(rms - without) > 5 * se
