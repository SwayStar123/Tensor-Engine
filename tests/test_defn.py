"""A primitive's term (`Primitive.defn`) against its kernel: the term interpreted (`defn.run.interpret`) gives the
output its `executes_as` kernel does, on every op of a kind with a term in the zoo's graphs and every primitive's
conformance graph, at float64 (rounding of a different summation order only: 1e-12 of the output's scale)."""
from dataclasses import replace

import pytest

torch = pytest.importorskip("torch")

from tensor_engine import trace
from tensor_engine.defn.run import interpret
from tensor_engine.graph import DENSE, Graph
from tensor_engine.model_zoo import models
from tensor_engine.objectives import CROSS_ENTROPY, MSE
from tensor_engine.primitives import conformance_cases, of
from tensor_engine.validate import draw_inputs
from tests.frontend_cases_layout import AXES, MaskedAttention, attention_example
from tests.lipschitz_harness import build
from tests.test_batch_norm_statistics import CASES as STATISTICS

ZOO = {"mlp": models.mlp, "transformer": lambda: models.transformer(qk_norm=True, glu=True),
       "attention": models.attention_block, "deep": models.deep_transformer,
       "moe": lambda: models.topk_moe(False, normalize=True, top=2), "moe_unnormalized": lambda: models.topk_moe(True),
       "lookup": models.lookup_mlp, "tied": lambda: models.lookup_mlp(tied=True), "gpt": models.gpt}


def delta_rule(decay, beta, erase):
    """A delta-rule read (`delta_rule.conformance_graph`'s) with a per-channel, per-head or no decay, with or without a
    write strength, erasing or not."""
    g = Graph()
    d, heads, dk, dv, out = g.dim("d", width=1), g.dim("heads"), g.dim("dk", width=1), g.dim("dv", width=1), g.dim("out")
    h = g.norm(g.linear(g.input("x", g.dim("in"), encoding=DENSE), d, "W_in"), "h")
    q = g.norm(g.linear(h, (heads, dk), "W_q"), "q", gain=False, over=(dk,), kind="l2")
    k = g.norm(g.linear(h, (heads, dk), "W_k"), "k", gain=False, over=(dk,), kind="l2")
    v = g.linear(h, (heads, dv), "W_v")
    b = g.act(g.linear(h, (heads,), "W_beta"), "sigmoid", "beta") if beta else None
    a = None if decay is None else g.act(g.linear(h, (heads, dk) if decay == "channel" else (heads,), "W_decay"),
                                         "bounded_decay", "decay")
    o = g.delta_rule(q, k, v, a, b, "o", erase=erase)
    g.loss(g.linear(g.reshape(o, (g.dim("hv", width=1),), "merge"), out, "W_out"), CROSS_ENTROPY)
    return g


def route(selection_bias, eps):
    """`models.topk_moe`'s routing with a selection bias or a normaliser's eps."""
    g = Graph()
    d, experts, ff = g.dim("d_model", width=1), g.dim("experts", base_size=4), g.dim("ff", width=1)
    vocab = g.dim("vocab")
    x = g.norm(g.linear(g.input("tokens", vocab), d, "embed"), "ln")
    scores = g.act(g.linear(x, experts, "gate"), "sigmoid", "scores")
    values = g.grouped(g.act(g.grouped(x, experts, ff, "up"), "relu", "hidden"), experts, d, "down")
    routed = g.route(scores, values, experts, g.dim("topk", base_size=2), "routed", selection_bias=selection_bias,
                     eps=eps, buffer="routed_bias" if selection_bias else None)
    g.loss(g.linear(routed, vocab, "head"), CROSS_ENTROPY)
    return g


def drawn(seq):
    return lambda model: draw_inputs(model, 2, seq)


def biased(model):
    """`drawn` with every fixed buffer (a selection bias) loaded with draws."""
    for (name, _), storage in model._fixed_buffer_names.items():
        op = next(op for op in model.graph.ops if op.attrs.get("buffer") == name)
        setattr(model, storage, torch.randn(model.ctx.size(op.inputs[0].dims[0]), dtype=torch.float64))
    return draw_inputs(model, 2, 5)


def traced(build_, example, widths, layout, objective):
    """A traced module's case: its graph at its own base sizes, run on its example input."""
    module = build_((widths or AXES["width"])[0])
    return (lambda: trace(build_, example, widths, {"x": layout}, axes=AXES if widths is None else None,
                          objective=objective).graph, None, lambda model: {"x": example(module)[0].double()})


VARIANTS = {**{f"delta_rule_{decay}_{beta}_{erase}": (lambda decay=decay, beta=beta, erase=erase: delta_rule(
                   decay, beta, erase), {"heads": 2, "dk": 4, "dv": 3, "hv": 6}, drawn(5))
               for decay, beta, erase in (("channel", True, True), ("head", False, True), (None, True, False),
                                          ("channel", False, False))},
            "route_bias": (lambda: route(True, 0.0), {}, biased), "route_eps": (lambda: route(False, 1e-6), {}, drawn(5)),
            "attention_window": traced(lambda width: MaskedAttention(width, "sdpa", "window"), attention_example, None,
                                       "BTF", MSE),
            **{f"traced_{name}": traced(*STATISTICS[name][:2], (16, 32), STATISTICS[name][2], CROSS_ENTROPY)
               for name in ("batch_norm_1d", "batch_norm_2d", "l2_over_batch", "layer_norm", "group_norm")}}
"""name -> (graph, base sizes (None: the graph's own), its inputs for the model)."""


def _graph(make):
    graph = make()
    return graph[0] if isinstance(graph, tuple) else graph


def _cases():
    """The zoo's graphs, the variants, and each conformance graph with an op of a kind with a term."""
    cases = [pytest.param(make, {"heads": 3, "head_dim": 2}, drawn(5), id=name) for name, make in ZOO.items()]
    cases += [pytest.param(*case, id=name) for name, case in VARIANTS.items()]
    for kind, case in sorted(conformance_cases().items()):
        kwargs = dict(case.kwargs)
        if any(of(op).defn(op) is not None for op in _graph(case.graph).ops):
            cases.append(pytest.param(case.graph, kwargs.get("base", {}), drawn(kwargs.get("seq", 5)),
                                      id=f"conformance_{kind}"))
    return cases


@pytest.mark.parametrize("make,base,inputs", _cases())
def test_term_runs_as_its_kernel(make, base, inputs):
    graph = _graph(make)
    own = {name: dim.base_size for name, dim in graph.dims.items() if dim.base_size is not None}
    model = build(graph, base=own if base is None else base)
    model.tape = []
    torch.manual_seed(1)
    model(None, inputs=inputs(model))
    checked = 0
    for op, layer, xs, out in model.tape:
        defn = of(op).defn(op)
        if defn is None:
            continue
        w = None if op.param is None else model.used_parameter(op, layer)
        ctx = replace(model.ctx, buffer=lambda n, layer=layer: model.fixed_buffer(n, layer))
        y = interpret(defn, op, xs, w, ctx)
        torch.testing.assert_close(y, out, rtol=0, atol=1e-12 * max(out.abs().max().item(), 1.0),
                                   msg=lambda m, op=op: f"{op.kind} {op.output.name}: {m}")
        checked += 1
    assert checked, "the model ran no op of a kind with a term"
