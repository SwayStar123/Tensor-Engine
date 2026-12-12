"""Sinkhorn's first step is refused: the executed map's moments over the logits' Gaussian law have no closed form."""
import pytest

from tensor_engine import ADAM, Graph, derive_for, parameterize
from tensor_engine.objectives import CROSS_ENTROPY
from tensor_engine.primitives.base import UnsupportedFirstStepError
from tensor_engine.step_constants import step_constants
from tensor_engine.torch_model import GraphModel, Shape
from tensor_engine.torch_optim import DEFAULT_BETAS
from tensor_engine.validate import _ratios_of


def test_the_first_step_refuses_random_logits():
    g = Graph()
    vocab, d, n = g.dim("vocab"), g.dim("d", width=1), g.dim("n")
    x = g.norm(g.linear(g.input("tokens", vocab), d, "embed"), "ln", gain=False)
    g.loss(g.linear(g.sinkhorn(g.linear(x, (n, n), "W"), n, n, "B", eps=0), vocab, "head"), CROSS_ENTROPY)
    derivation = derive_for(g, ADAM, init_independent_of=("depth",))
    model = GraphModel(g, derivation, parameterize(derivation, ADAM),
                       Shape({"vocab": 16, "d": 16, "n": 4}, _ratios_of({"width": 1}), {}))
    with pytest.raises(UnsupportedFirstStepError, match="no closed form or certified enclosure"):
        step_constants(model, ADAM, batch=2, seq_len=2, betas=DEFAULT_BETAS)
