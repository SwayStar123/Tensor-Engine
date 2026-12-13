"""Graphs carrying each kind with a term (`Primitive.defn`) beyond the derivation grid: the zoo's, attribute variants
(delta rule decays, routing bias and eps, masked attention, traced statistics) and the conformance graphs."""
import torch
import torch.nn.functional as F
from torch import nn

from tensor_engine import trace
from tensor_engine.exponents import ONE
from tensor_engine.graph import DENSE, Count, Graph, Reduction
from tensor_engine.model_zoo import models
from tensor_engine.objectives import CROSS_ENTROPY, MSE
from tensor_engine.primitives import conformance_cases
from tensor_engine.validate import draw_inputs
from tests.frontend_cases_layout import AXES, MaskedAttention, attention_example
from tests.test_batch_norm_statistics import CASES as STATISTICS
from tests.test_batch_norm_statistics import _images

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


class Strided(nn.Module):
    """A stride-2 convolution whose windows need not cover its input, pooled to a readout."""
    def __init__(self, width):
        super().__init__()
        self.conv, self.fc = nn.Conv2d(3, width, 3, stride=2, bias=False), nn.Linear(width, 4, bias=False)

    def forward(self, x):
        return self.fc(torch.relu(self.conv(x)).mean((2, 3)))


def dim_lead():
    """A norm, an activation and a matrix applied across a dim laid out as a lead axis
    (``test_a_dim_lead_axis_counts_its_base_size``'s)."""
    g = Graph()
    group, d = g.dim("group"), g.dim("d", width=1)
    x = g.input("x", d, encoding=DENSE)
    x.layout = ("batch", g.seq, group, d)
    g.loss(g.linear(g.act(g.norm(x, "h"), "relu", "a"), g.dim("out"), "W"), MSE)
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
            "linear_dim_lead": (dim_lead, {"group": 3, "d": 4, "out": 2}, drawn(5)),
            "route_bias": (lambda: route(True, 0.0), {}, biased), "route_eps": (lambda: route(False, 1e-6), {}, drawn(5)),
            "attention_window": traced(lambda width: MaskedAttention(width, "sdpa", "window"), attention_example, None,
                                       "BTF", MSE),
            **{f"traced_{name}": traced(*STATISTICS[name][:2], (16, 32), STATISTICS[name][2], CROSS_ENTROPY)
               for name in ("batch_norm_1d", "batch_norm_2d", "l2_over_batch", "layer_norm", "group_norm")},
            "traced_strided_conv": traced(Strided, _images(2), (16, 32), "BCHW", CROSS_ENTROPY)}
"""name -> (graph, base sizes (None: the graph's own), its inputs for the model)."""


def graph(make):
    graph = make()
    return graph[0] if isinstance(graph, tuple) else graph


def corpus(kinds) -> dict:
    """name -> (graph, base sizes, inputs): the zoo's graphs, the variants, and each conformance graph with an op of
    ``kinds``."""
    cases = {name: (make, {"heads": 3, "head_dim": 2}, drawn(5)) for name, make in ZOO.items()} | VARIANTS
    for kind, case in sorted(conformance_cases().items()):
        kwargs = dict(case.kwargs)
        if any(op.kind in kinds for op in graph(case.graph).ops):
            cases[f"conformance_{kind}"] = (case.graph, kwargs.get("base", {}), drawn(kwargs.get("seq", 5)))
    return cases


def _draw(*shape):
    return torch.randn(*shape, dtype=torch.float64, generator=torch.Generator().manual_seed(len(shape)))


def _norm_over_one_position_axis():
    """A norm over axis 2 of (batch, positions, positions, d): the statistic of a row of the second position axis,
    one row zero (eps 0: its divisor is zero)."""
    g = Graph()
    d = g.dim("d", base_size=1)
    x = g.input("x", d, encoding=DENSE)
    x.layout = ("batch", g.seq, g.seq, d)
    over = Reduction.of(g, (Count(ONE, 2),), "row", ((2,), 4))
    rows = torch.tensor([[[[0.0], [0.0]], [[3.0], [4.0]]]], dtype=torch.float64)
    return g.norm(x, "n", gain=False, over=over, eps=0.0).producer, [rows], None


def _norm_over_repeated_dim():
    """A gain norm over the last of a repeated dim (eps 0)."""
    g = Graph()
    d = g.dim("d", base_size=2)
    x = g.input("x", (d, d), encoding=DENSE)
    op = g.norm(x, "n", over=(d,), gain_dims=(d,), eps=0.0).producer
    rows, gain = torch.tensor([[[[1.0, 2.0], [3.0, 4.0]]]]), torch.tensor([1.0, 2.0])
    return op, [rows.double()], gain.double()


def _attend_repeated_dim():
    """Values (d, d) read by probabilities over d: one head axis and one value axis of the same dim."""
    g = Graph()
    d = g.dim("d", base_size=2, width=1)
    x = g.input("x", (d, d), encoding=DENSE)
    op = g.attend(g.softmax(g.contract(x, x, d, "scores"), "p", mask="none"), x, "attend").producer
    return op, [_draw(1, 2, 2, 2).softmax(2), _draw(1, 2, 2, 2)], None


def _route_repeated_dim():
    """Members (n) with values (n, d, d)."""
    g = Graph()
    d, n = g.dim("d", base_size=2, width=1), g.dim("n", base_size=3)
    op = g.route(g.input("s", n, encoding=DENSE), g.input("v", (n, d, d), encoding=DENSE), n, n, "route",
                 normalize=False).producer
    return op, [_draw(1, 1, 3), _draw(1, 1, 3, 2, 2)], None


def _delta_rule_repeated_dim():
    """A read of heads (d, d) with key and value dims d."""
    g = Graph()
    d = g.dim("d", base_size=2)
    q, k, v = (g.input(name, (d, d, d), encoding=DENSE) for name in "qkv")
    return g.delta_rule(q, k, v, None, None, "delta", erase=False).producer, [_draw(1, 3, 2, 2, 2) for _ in "qkv"], None


def _linear_over_repeated_dim():
    """A matrix over two position axes and a repeated input dim."""
    g = Graph()
    d, e = g.dim("d", base_size=2), g.dim("e", base_size=3)
    x = g.input("x", (d, d), encoding=DENSE)
    x.layout = ("batch", g.seq, g.seq, d, d)
    return g.linear(x, e, "W").producer, [_draw(1, 2, 2, 2, 2)], _draw(3, 2, 2)


def _act_over_repeated_dim():
    """An activation over two position axes and a repeated dim."""
    g = Graph()
    d = g.dim("d", base_size=2)
    x = g.input("x", (d, d), encoding=DENSE)
    x.layout = ("batch", g.seq, g.seq, d, d)
    return g.act(x, "tanh", "a").producer, [_draw(1, 2, 2, 2, 2)], None


def _embedding_with_options():
    """A lookup with torch's padding row and gradient scaling by token frequency."""
    g = Graph()
    vocab, d = g.dim("vocab", base_size=4), g.dim("d", base_size=3)
    op = g.linear(g.input("tokens", vocab), d, "E").producer
    op.attrs["embedding"] = {"padding_idx": 1, "scale_grad_by_freq": True}
    return op, [torch.eye(4, dtype=torch.float64)[[1, 2, 2, 0]][None]], _draw(3, 4)


ADVERSARIAL = {"norm_one_of_two_position_axes": _norm_over_one_position_axis,
               "norm_repeated_dim": _norm_over_repeated_dim, "attend_repeated_dim": _attend_repeated_dim,
               "route_repeated_dim": _route_repeated_dim, "delta_rule_repeated_dim": _delta_rule_repeated_dim,
               "linear_repeated_dim": _linear_over_repeated_dim, "act_repeated_dim": _act_over_repeated_dim,
               "embedding_options": _embedding_with_options}
"""name -> () -> (op, its inputs, its parameter as used): ops whose term has two position axes, a repeated dim, a zero
divisor or a custom backward, run by `tests/test_defn.py` against their kernels."""


class _Reads(nn.Module):
    """A position-wise map of the input (B, 6, 4) through ``lins`` matrices, then ``body`` of their outputs (kept, in
    call order, as ``kept``): the graph-level reads of each against the gradient support of its torch tensor."""
    positions, features, width = 6, 4, 8

    def __init__(self, width, lins=1):
        super().__init__()
        self.lins = nn.ModuleList(nn.Linear(self.features, self.width) for _ in range(lins))
        self.kept = None

    def probing(self):
        self.kept = []
        return self

    def forward(self, x):
        kept = [lin(x) for lin in self.lins]
        if self.kept is not None:       # a probe run, not a trace: keep each output's gradient
            self.kept[:] = kept
            for h in kept:
                h.retain_grad()
        return self.body(*kept)


def _cat_halves(h, k):
    return torch.cat([h, k], 1)[:, :6].mean(1) + torch.cat([h, k], 1)[:, 6:8].mean(1)


def _regroup(h):
    return h.reshape(h.shape[0], 3, 2, 8).transpose(1, 2).reshape(h.shape[0], 6, 8)[:, 1].sum(-1, keepdim=True)


READS = {"cat_then_a_slice_of_each_half": (2, _cat_halves),
         "roll_then_one_channel": (1, lambda h: torch.roll(h, 1, 1)[:, 0][..., :1]),
         "negative_pad_crop": (1, lambda h: F.pad(h, (-2, -1)).sum(-1, keepdim=True)),
         "adaptive_average_pool": (1, lambda h: nn.functional.adaptive_avg_pool1d(h.transpose(1, 2), 2)[..., 0]),
         "halves_after_a_reshape": (1, lambda h: h.reshape(h.shape[0], 6, 2, 4)[:, :, 0].sum(-1, keepdim=True)),
         "opposite_stack_slices": (2, lambda h, k: torch.stack([h, k], 2)[:, :, 0].mean(1)),
         "patch_regroup_then_one_row": (1, _regroup)}
REFUSED = ("negative_pad_crop", "adaptive_average_pool", "opposite_stack_slices", "patch_regroup_then_one_row")
"""name -> (matrices, body of their outputs): compositions whose reads are not one kind's term, and those of them the
frontend refuses to trace (`test_defn.py`'s checks)."""


def reads_case(name: str):
    """``(traced graph, a call returning (the module's tensors kept, its input, its loss))`` of a `READS` case."""
    lins, body = READS[name]
    module = type("Case", (_Reads,), {"body": staticmethod(body)})
    traced = trace(lambda width: module(width, lins), lambda m: (torch.randn(2, module.positions, module.features),),
                   None, {"x": "BTF"}, axes={"width": (16, 32)}, objective=MSE)
    return traced.graph, lambda: _run_case(module(8, lins).double().probing())


def _run_case(model):
    x = torch.randn(3, model.positions, model.features, dtype=torch.float64, generator=torch.Generator().manual_seed(5),
                    requires_grad=True)
    y = model(x)
    cotangent = torch.randn(y.shape, dtype=torch.float64, generator=torch.Generator().manual_seed(6))
    (y * cotangent).sum().backward()
    return [h.grad for h in model.kept]
