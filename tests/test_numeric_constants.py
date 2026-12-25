from types import SimpleNamespace

import torch

from tensor_engine.exponents import Mono
from tensor_engine.calculus import ADAM
from tensor_engine.parameterization import parameterize
from tensor_engine.primitives import of
from tensor_engine.primitives.hyper_residual import conformance_graph
from tensor_engine.primitives.sinkhorn import Sinkhorn
from tensor_engine.rules_data import export_rules, load_rules
from tensor_engine.solve import derive_for
from tensor_engine.torch_model import GraphModel, Shape
from tensor_engine.torch_ops import sinkhorn as project_logits


def test_sinkhorn_eps_scale_follows_composed_depth_and_executes():
    graph = conformance_graph(eps=1e-6)
    sinkhorn = next(op for op in graph.ops if op.kind == "sinkhorn")
    scales = of(sinkhorn).numeric_scales(sinkhorn, graph)
    assert scales["eps"][0] == Mono.of(depth=-1)
    assert "eps * depth stays fixed" in scales["eps"][1]

    ctx = SimpleNamespace(numeric=lambda op, attribute: op.attrs[attribute] / 4)
    logits = torch.zeros(4, 4, dtype=torch.float64)
    actual = Sinkhorn().run(sinkhorn, [logits], None, ctx)
    expected = torch.softmax(logits, -1) + 0.25e-6
    expected = expected / (expected.sum(-2, keepdim=True) + 0.25e-6)
    for _ in range(sinkhorn.attrs["iters"] - 1):
        expected = expected / (expected.sum(-1, keepdim=True) + 0.25e-6)
        expected = expected / (expected.sum(-2, keepdim=True) + 0.25e-6)
    torch.testing.assert_close(actual, expected)


def test_numeric_scale_exports_and_graph_model_executes_it():
    graph = conformance_graph(eps=1e-6)
    derivation = derive_for(graph, ADAM)
    sinkhorn = next(op for op in graph.ops if op.kind == "sinkhorn")
    assert derivation.numeric_scales[(sinkhorn.output.name, "eps")][0] == Mono.of(depth=-1)
    rules = parameterize(derivation, ADAM)

    data = export_rules(derivation, rules, optimizer=ADAM,
                        base_sizes={"width": 32, "depth": 2})
    loaded = load_rules(data)
    assert loaded.numeric_scales == derivation.numeric_scales

    base = {"vocab": 64, "d": 32, "n": 4, "d_ff": 64}
    model = GraphModel(graph, derivation, rules,
                       Shape(base, {"width": 1, "depth": 4}, {"stream": 2}))
    assert model.numeric_constant(sinkhorn, "eps") == 0.25e-6


def test_sinkhorn_surface_traces_its_epsilon_through_the_numeric_law():
    from tensor_engine import trace

    class Project(torch.nn.Module):
        def __init__(self, width):
            super().__init__()
            self.width = width
            self.up = torch.nn.Linear(4, width)
            self.down = torch.nn.Linear(width, 16)

        def forward(self, x):
            logits = self.down(self.up(x)).reshape(x.shape[0], x.shape[1], 4, 4)
            return project_logits(logits, eps=1 / self.width)

    traced = trace(Project, lambda m: (torch.randn(2, 3, 4),), (8, 16), {"x": "BTF"})
    op = next(op for op in traced.graph.ops if op.kind == "sinkhorn")
    assert of(op).surface.numeric == ("eps",)
    assert op.attrs["eps"] == 1 / 8 and traced.numeric_laws[op.output.name, "eps"] == {"width": -1}
