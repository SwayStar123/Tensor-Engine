"""Prefix-softmax averaging (split from `tests/test_coefficient_certificates.py`: its own unit)."""
import torch
from tensor_engine.parameterization import parameterize
from tests.test_coefficient_certificates import (
    _attention_graph,
)


def test_averaging_answers_exactly_where_the_read_rows_are_prefix_softmax_rows(monkeypatch):
    """attend's `averaging` answers exactly where the key visibility its forward moments and first steps read
    (`softmax.row_visibility`, noted on the probabilities) gives every query row a nonempty prefix of the keys and no
    sink: the rows `Ops.causalSoftmaxRow` models in the claims it cites. Cross attention (6 keys, 4 queries) and an
    appended zero key (add_zero_attn: a constant score, the weights still summing to 1 over the attended axis) answer;
    a key window and a sink do not."""
    import numpy as np
    from torch import nn

    from tensor_engine import ADAM, derive_for, primitives
    from tensor_engine.frontend import trace
    from tensor_engine.primitives.attend import Attend
    from tensor_engine.primitives.base import finite_keys
    from tensor_engine.torch_model import GraphModel, Shape

    read = {}
    predict = Attend.predict

    def spy(self, op, xs, ctx):
        visibility = ctx.notes[op.inputs[0]][1]
        read[op.output.name] = (visibility, visibility.mask(ctx.seq_len, finite_keys(op, ctx)))
        return predict(self, op, xs, ctx)

    monkeypatch.setattr(Attend, "predict", spy)

    def model_of(graph, base, ratios):
        d = derive_for(graph, ADAM)
        return GraphModel(graph, d, parameterize(d, ADAM), Shape(base, ratios, {}))

    def graph_case(probabilities):
        graph = _attention_graph(probabilities)
        base = {"vocab": 11, "d_model": 16, "heads": 2, "head_dim": 8}
        return graph, model_of(graph, base, {"width": 1.0}), 8

    def traced_case(zero_attn):
        class Attention(nn.Module):
            def __init__(self, width):
                super().__init__()
                self.attn = nn.MultiheadAttention(width, 2, bias=False, batch_first=True, add_zero_attn=zero_attn)
                self.head = nn.Linear(width, 5)

            def forward(self, q, source, values):
                return self.head(self.attn(q, source, values, need_weights=False)[0])

        traced = trace(Attention, lambda model: (torch.randn(2, 4, model.head.in_features),
                                                 torch.randn(2, 6, model.head.in_features),
                                                 torch.randn(2, 6, model.head.in_features)),
                       (8, 16), {"q": "BTF", "source": "BTF", "values": "BTF"})
        base = {name: size for name, size in traced.base_sizes.items() if name in traced.graph.dims}
        return traced.graph, model_of(traced.graph, base, traced.ratios({"width": 8})), 4

    cases = {
        "causal": graph_case(lambda g, scores: g.softmax(scores, "probs")),
        "none": graph_case(lambda g, scores: g.softmax(scores, "probs", mask="none")),
        "window": graph_case(lambda g, scores: g.softmax(g.keymask(scores, "masked", "window", count=4), "probs",
                                                         mask="none")),
        "sink": graph_case(lambda g, scores: g.sink_softmax(scores, "probs", keys=scores.producer.attrs["keys"])),
        "cross": traced_case(False),
        "zero_attn": traced_case(True),
    }
    answered = set()
    for name, (graph, model, queries) in cases.items():
        read.clear()
        model.predicted_rms(queries)
        (attend,) = (op for op in graph.ops if op.kind == "attend")
        visibility, mask = read[attend.output.name]
        prefix = all(row.any() and (row == (np.arange(len(row)) < row.sum())).all() for row in mask)
        if primitives.of(attend).averaging(attend, 1) is not None:
            answered.add(name)
        assert (name in answered) == (prefix and visibility.sink is None), name
    assert answered == {"causal", "none", "cross", "zero_attn"}
    assert read[attend.output.name][1].shape == (4, 7)        # the appended zero key is one of the attended keys
