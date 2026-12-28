"""Weight sharing: one parameter used in several places (tied input/output embeddings)."""
import pytest
import torch

from tensor_engine import ADAM, Graph, derive, parameterize

from tensor_engine.model_zoo.models import deep_transformer


def test_shared_parameter_must_fit_the_use():
    g = Graph()
    a, b, c = g.dim("a"), g.dim("b", width=1), g.dim("c")
    x = g.input("x", a)
    g.linear(x, b, "W")
    with pytest.raises(ValueError):
        g.linear(g.input("y", c), b, "W2", shared="W")


def test_tied_model_runs_with_one_shared_tensor():
    from tensor_engine.torch_model import GraphModel, Shape, loss_fn
    graph = deep_transformer(tied=True)
    d = derive(graph, init_independent_of=("depth",))
    base = {"vocab": 32, "d_model": 16, "heads": 2, "head_dim": 8, "d_ff": 32}
    model = GraphModel(graph, d, parameterize(d, ADAM), Shape(base, {"width": 1.0, "depth": 1.0}, {"stream": 2}))
    assert sum(1 for k in model.params if k.startswith("embed")) == 1
    tokens = torch.randint(0, 32, (2, 8))
    logits, _ = model(tokens)
    loss_fn(logits, torch.randint(0, 32, (2, 8))).backward()
    assert model.params["embed__0"].grad is not None
