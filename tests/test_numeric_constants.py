from types import SimpleNamespace

import torch

from tensor_engine.exponents import Mono
from tensor_engine.calculus import ADAM
from tensor_engine.codegen import Generated
from tensor_engine.parameterize import parameterize
from tensor_engine.primitives import of
from tensor_engine.primitives.hyper_residual import conformance_graph
from tensor_engine.primitives.sinkhorn import Sinkhorn
from tensor_engine.rules_data import export_rules, load_rules
from tensor_engine.solve import derive
from tensor_engine.torch_model import GraphModel, Shape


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
    derivation = derive(graph)
    sinkhorn = next(op for op in graph.ops if op.kind == "sinkhorn")
    reason = derivation.numeric_scales[(sinkhorn.output.name, "eps")][1]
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

    generated = Generated((), numeric_constants={"B.eps": {
        "value": 0.25e-6, "scale": "L^-1", "reason": reason}})
    namespace = generated.load()
    assert namespace["NUMERIC_CONSTANTS"]["B.eps"]["value"] == 0.25e-6
