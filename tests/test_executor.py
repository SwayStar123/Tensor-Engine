"""GraphModel's execution of a graph (`torch_ops.EXECUTIONS`, `roles`): structure read from the graph, not
from names or fixed axes."""
import torch

from tensor_engine import Graph, Mono, derive_for, parameterize
from tensor_engine.calculus import ADAM
from tensor_engine.torch_model import GraphModel, Shape


def _stack(depth: Mono) -> Graph:
    """Embedding, one stream of pre-norm MLP blocks with ``depth``, head."""
    g = Graph()
    vocab, d = g.dim("vocab"), g.dim("d", width=1)
    h = g.stream(g.linear(g.input("tokens", vocab), d, "embed"), "s", depth=depth)
    u = g.act(g.linear(g.norm(h, "ln"), d, "W_up"), "relu", name="act")
    h = g.residual(h, g.linear(u, d, "W_down"), "res")
    g.loss(g.linear(g.norm(h, "ln_f"), vocab, "head"))
    return g


def _model(graph: Graph, shape: Shape) -> GraphModel:
    d = derive_for(graph, ADAM, init_independent_of=tuple(a for a in shape.ratios if a.startswith("depth")))
    return GraphModel(graph, d, parameterize(d, ADAM), shape)


def test_blocks_follow_the_streams_own_depth_axis():
    graph = _stack(Mono.of(depth_outer=1))
    shape = Shape({"vocab": 8, "d": 8}, {"width": 1.0, "depth": 1.0, "depth_outer": 2.0}, {"s": 2})
    assert shape.blocks(graph, "s") == 4
    model = _model(graph, shape)
    assert sorted(k for k in model.params if k.startswith("W_up")) == [f"W_up__{i}" for i in range(4)]
    (logits,), rec = model(torch.randint(0, 8, (2, 5)), record=True)
    assert len(rec["act"]) == 4 and logits.shape == (2, 5, 8)
