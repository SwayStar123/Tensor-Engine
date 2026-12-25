"""Weight sharing: one parameter used in several places (tied input/output embeddings)."""
import pytest
import torch

from tensor_engine import ADAM, Graph, Mono, derive_for, parameterize

from tensor_engine.model_zoo.models import deep_transformer


def test_tied_embeddings_get_mup_head_multiplier():
    """Shared embedding / transposed head: the engine derives the head's 1/width multiplier and
    keeps the embedding's init and Adam lr width-independent (the muP answer for tied weights)."""
    d = derive_for(deep_transformer(tied=True), ADAM, init_independent_of=("depth",))
    rules = parameterize(d, ADAM)
    assert d.issues == [] and d.lazy() == {}
    assert d.factors["unembed"] == Mono.of(width=-1)
    # O(1) at init: the tied head reads its own embedding, a coherent sum (provenance.init_coherence,
    # claims.LINEAR_INIT_COHERENT; round 2: was n^-1/2 under the CLT reading, which the TP limit contradicts)
    assert d.forward["unembed"] == Mono()
    assert rules["embed"].init_std == Mono() and rules["embed"].lr == Mono()
    assert rules["embed"].eps == Mono.of(width=-1)                # largest gradient over both uses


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
    d = derive_for(graph, ADAM, init_independent_of=("depth",))
    base = {"vocab": 32, "d_model": 16, "heads": 2, "head_dim": 8, "d_ff": 32}
    model = GraphModel(graph, d, parameterize(d, ADAM), Shape(base, {"width": 1.0, "depth": 1.0}, {"stream": 2}))
    assert sum(1 for k in model.params if k.startswith("embed")) == 1
    tokens = torch.randint(0, 32, (2, 8))
    logits, _ = model(tokens)
    loss_fn(logits, torch.randint(0, 32, (2, 8))).backward()
    assert model.params["embed__0"].grad is not None
