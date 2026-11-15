"""`validate.spread_attention` checks `assumptions.SPREAD_ATTENTION` at init: under its null (i.i.d. scores at the
predicted RMS, seed scales varying) it fires at most at the level, it confirms the default attention graphs on
declared data, a query init scaled up refutes exactly the ops reading it (on a graph model and on a user's module),
and what it cannot read is unmeasured."""
import math
from dataclasses import dataclass

import pytest
import torch
from torch import nn

from tensor_engine import ADAM, derive, derive_for, parameterize
from tensor_engine.assumptions import SPREAD_ATTENTION, SPREAD_ATTENTION_BEYOND_SAMPLE, Rung
from tensor_engine.frontend import trace
from tensor_engine.model_zoo import models as M
from tensor_engine.primitives import of
from tensor_engine.primitives.sink_softmax import conformance_graph
from tensor_engine.validate import ERROR_RATE, ShippedModel, UserModule, spread_attention
from tests.derivation_grid import BASE

TRIALS = 400
SINK_BASE = {"feats": 16, "d": 32, "heads": 4, "head_dim": 8, "classes": 8}


def _shipped(graph, base=BASE, depth=None, declared=True):
    return ShippedModel(derive_for(graph, ADAM), ADAM, base, depth or {}, inputs_are_data=declared)


def _stating(d, assumption=SPREAD_ATTENTION):
    return {op.output.name for op in d.graph.ops if assumption in of(op).stated(op, d.assumptions)}


def test_the_base_build_part_is_checked_and_the_remainder_stated_beside_it():
    assert SPREAD_ATTENTION.rung is Rung.CHECKABLE and SPREAD_ATTENTION_BEYOND_SAMPLE.rung is Rung.STATED
    assert spread_attention.checks == (SPREAD_ATTENTION.name,)
    for graph in (M.transformer(), conformance_graph()):
        d = derive_for(graph, ADAM)
        assert _stating(d) and _stating(d) == _stating(d, SPREAD_ATTENTION_BEYOND_SAMPLE)


@dataclass(frozen=True)
class Replayed:
    """A model whose softmax executions are i.i.d. N(0, (scale_s rms)^2) scores, scale_s drawn per seed with
    E[scale^2] = 1 (``spread``: its log-normal sd), the predicted RMS ``rms``."""
    derivation: object
    rms: float
    spread: float = 0.0
    factor: float = 1.0

    def executions(self, ops, seed):
        g = torch.Generator().manual_seed(seed)
        scale = math.exp(self.spread * torch.randn((), generator=g).item() - self.spread ** 2)
        return {op: [([torch.randn(4, 16, 16, 2, generator=g, dtype=torch.float64) * scale * self.rms * self.factor],
                      None, None)] for op in ops}

    def predicted_rms(self, seq, batch):
        return {t.name: [self.rms] for t in self.derivation.graph.tensors.values()}

    def undeclared(self, op):
        return None


@pytest.fixture(scope="module")
def one_layer():
    return derive_for(M.transformer(n_layers=1), ADAM)


@pytest.mark.parametrize("spread", [0.0, 0.3], ids=["fixed_scale", "seed_scales"])
def test_the_null_fires_at_most_at_the_level(one_layer, spread):
    """The softmax and the attend read one normaliser: a model is refuted with chance at most ERROR_RATE / 2 (three
    binomial sds); a factor 3 on the scores refutes them every trial at a fixed scale, most trials under seed scales
    (whose spread is the test's noise)."""
    def refuted(factor):
        return [spread_attention(Replayed(one_layer, 0.7, spread, factor), first_seed=3 * t).refuted
                for t in range(TRIALS)]
    level = ERROR_RATE / 2
    assert sum(map(bool, refuted(1.0))) / TRIALS <= level + 3 * math.sqrt(level * (1 - level) / TRIALS)
    sharp = refuted(3.0)
    assert set(sharp) <= {(), ("probs0", "attn0")}
    assert sharp.count(("probs0", "attn0")) / TRIALS > (0.5 if spread else 1 - 1 / TRIALS)


@pytest.mark.parametrize("graph, base, depth", [
    (M.transformer, BASE, None),
    (lambda: M.deep_transformer(modern=True), BASE, {"stream": 2}),
    (lambda: M.deep_transformer(stream="normalized"), BASE, {"stream": 2}),
    (conformance_graph, SINK_BASE, None),
], ids=["transformer", "deep_modern", "deep_normalized", "sink"])
def test_default_attention_confirms_on_declared_data(graph, base, depth):
    model = _shipped(graph(), base, depth)
    found = spread_attention(model)
    assert found.confirmed and set(found.margins) == _stating(model.derivation)


def test_scores_after_a_position_mix_of_undeclared_ids_are_unmeasured():
    found = spread_attention(_shipped(M.transformer(), declared=False))
    assert not found.margins and found.unmeasured.keys() == _stating(derive_for(M.transformer(), ADAM))
    assert all("joint law is not declared" in why for why in found.unmeasured.values())


def test_a_query_init_scaled_up_refutes_exactly_its_softmax_and_attend(monkeypatch):
    """The executed W_q0 drawn 4x its rule's std (the derivation still predicts the rule's scores): layer 0's softmax
    and attend refute, layer 1's confirm."""
    model = _shipped(M.transformer())
    linear = type(of(next(op for op in model.derivation.graph.ops if op.output.name == "W_q0")))
    init = linear.init
    monkeypatch.setattr(linear, "init", lambda self, op, shape, scale, ctx:
                        init(self, op, shape, scale, ctx) * (4.0 if op.param.name == "W_q0" else 1.0))
    found = spread_attention(model)
    assert set(found.refuted) == {"probs0", "attn0"} and not found.unmeasured
    assert {"probs1", "attn1"} <= set(found.margins)


def test_constant_scores_hold_and_a_sink_without_its_logit_is_unmeasured():
    d = derive_for(M.transformer(n_layers=1), ADAM)
    zero = spread_attention(Replayed(d, 0.0))
    assert zero.confirmed and all(m == (math.inf,) for m in zero.margins.values())
    shipped = _shipped(conformance_graph(), SINK_BASE)

    @dataclass(frozen=True)
    class Unrecorded:
        derivation = shipped.derivation
        predicted_rms = shipped.predicted_rms
        undeclared = shipped.undeclared

        @staticmethod
        def executions(ops, seed):
            return {op: [(xs, None, None) for xs, _, _ in found] for op, found in shipped.executions(ops, seed).items()}
    found = spread_attention(Unrecorded())
    assert found.unmeasured == dict.fromkeys(_stating(shipped.derivation), "probs: its parameter as used is not "
                                             "recorded") and not found.margins


def test_one_seed_cannot_be_read():
    with pytest.raises(ValueError, match="at least 2 seeds"):
        spread_attention(_shipped(M.transformer()), seeds=1)


VOCAB = 64


class Attention(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.embed = nn.Embedding(VOCAB, width)
        self.q = nn.Linear(width, width, bias=False)
        self.k = nn.Linear(width, width, bias=False)
        self.v = nn.Linear(width, width, bias=False)
        self.out = nn.Linear(width, VOCAB, bias=False)

    def forward(self, tokens):
        x = self.embed(tokens)
        q, k = self.q(x), self.k(x)
        return self.out((q @ k.transpose(-2, -1) / math.sqrt(q.shape[-1])).softmax(-1) @ self.v(x))


def _example(model):
    return (torch.randint(0, VOCAB, (4, 16)),)


def test_the_module_check_confirms_and_fires_on_a_scaled_query(monkeypatch):
    traced = trace(Attention, _example, (16, 32), {"tokens": "BT"})
    d = derive(traced.graph)
    module = UserModule(Attention, _example, traced, d, parameterize(d, ADAM), inputs_are_data=True)
    sites = _stating(d)
    assert spread_attention(module).margins.keys() == sites and spread_attention(module).confirmed
    init = traced.init_

    def scaled(model, *args, **kwargs):
        stated = init(model, *args, **kwargs)
        with torch.no_grad():
            model.q.weight.mul_(4.0)
        return stated
    monkeypatch.setattr(traced, "init_", scaled)
    assert set(spread_attention(module).refuted) == sites
    undeclared = UserModule(Attention, _example, traced, d, parameterize(d, ADAM))
    assert spread_attention(undeclared).unmeasured.keys() == sites
