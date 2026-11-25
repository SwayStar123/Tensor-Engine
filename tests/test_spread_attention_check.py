"""`premise_checks.spread_attention` checks `assumptions.SPREAD_ATTENTION` at init: under its null (i.i.d. scores at the
predicted RMS, seed scales varying) it fires at most at the level, it confirms the default attention graphs on
declared data, a query init scaled up refutes exactly the ops reading it (on a graph model and on a user's module),
and what it cannot read is unmeasured."""
import math
from dataclasses import dataclass
from typing import Callable

import pytest
import torch
from torch import nn

from tensor_engine import ADAM, derive, derive_for, parameterize
from tensor_engine.assumptions import SPREAD_ATTENTION, SPREAD_ATTENTION_BEYOND_SAMPLE, Rung
from tensor_engine.frontend import trace
from tensor_engine.model_zoo import models as M
from tensor_engine.primitives import of
from tensor_engine.primitives.sink_softmax import conformance_graph
from tensor_engine.premise_checks import ALTERNATIVE, CHECKS, POWER, mean_test, spread_attention
from tensor_engine.validate import ERROR_RATE, UserModule
from tests.premise_fixtures import shipped
from tests.derivation_grid import BASE

TRIALS = 400
SINK_BASE = {"feats": 16, "d": 32, "heads": 4, "head_dim": 8, "classes": 8}


def _stating(d, assumption=SPREAD_ATTENTION):
    return {op.output.name for op in d.graph.ops if assumption in of(op).stated(op, d.assumptions)}


def test_the_base_build_part_is_checked_and_the_remainder_stated_beside_it():
    assert SPREAD_ATTENTION.rung is Rung.CHECKABLE and SPREAD_ATTENTION_BEYOND_SAMPLE.rung is Rung.STATED
    assert CHECKS[SPREAD_ATTENTION.check] is spread_attention
    for graph in (M.transformer(), conformance_graph()):
        d = derive_for(graph, ADAM)
        assert _stating(d)
        assert d.stated[d.stated.index(SPREAD_ATTENTION) + 1] == SPREAD_ATTENTION_BEYOND_SAMPLE


SEEDS = spread_attention.__kwdefaults__["seeds"]


@dataclass(frozen=True)
class Replayed:
    """A model whose softmax executions are i.i.d. N(0, (scale_s rms)^2) scores, scale_s drawn per seed with
    E[scale^2] = 1 (``spread``: its log-normal sd), the predicted RMS ``rms`` (``rising``: times 1 + its index among
    the graph's tensors, so each normaliser's differs); ``edit`` applied to each execution's scores."""
    derivation: object
    rms: float
    spread: float = 0.0
    factor: float = 1.0
    rising: bool = False
    edit: Callable = lambda scores: scores

    def _rms(self, name):
        return self.rms * (1 + list(self.derivation.graph.tensors).index(name) if self.rising else 1)

    def executions(self, ops, seed):
        g = torch.Generator().manual_seed(seed)
        scale = math.exp(self.spread * torch.randn((), generator=g).item() - self.spread ** 2)
        return {op: [([self.edit(torch.randn(4, 16, 16, 2, generator=g, dtype=torch.float64) * scale * self.factor
                                 * self._rms(op.inputs[0].name))], None, None)] for op in ops}

    def predicted_rms(self, seq, batch):
        return {name: [self._rms(name)] for name in self.derivation.graph.tensors}

    def undeclared(self, op):
        return None


@pytest.fixture(scope="module")
def one_layer():
    return derive_for(M.transformer(n_layers=1), ADAM)


@pytest.mark.parametrize("spread", [0.0, 0.3], ids=["fixed_scale", "seed_scales"])
def test_the_null_fires_at_most_at_the_level(one_layer, spread):
    """The softmax and the attend read one normaliser, tested once at ERROR_RATE: a model at the predicted mean
    square is refuted with chance at most that (three binomial sds); a factor 3 on the scores refutes them every trial
    at a fixed scale, most trials under seed scales (whose spread is the test's noise)."""
    def refuted(factor):
        return [spread_attention(Replayed(one_layer, 0.7, spread, factor), first_seed=SEEDS * t).refuted
                for t in range(TRIALS)]
    level = ERROR_RATE
    null = [spread_attention(Replayed(one_layer, 0.7, spread), first_seed=SEEDS * t) for t in range(TRIALS)]
    assert all(set(found.margins) == {"probs0", "attn0"} for found in null)
    assert sum(bool(found.refuted) for found in null) / TRIALS <= level + 3 * math.sqrt(level * (1 - level) / TRIALS)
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
    model = shipped(graph(), base, depth or {}, inputs_are_data=True)
    found = spread_attention(model)
    assert found.consistent and set(found.margins) == _stating(model.derivation)


def test_scores_after_a_position_mix_of_undeclared_ids_are_unmeasured():
    found = spread_attention(shipped(M.transformer(), BASE, {}, inputs_are_data=False))
    assert not found.margins and found.unmeasured.keys() == _stating(derive_for(M.transformer(), ADAM))
    assert all("joint law is not declared" in why for why in found.unmeasured.values())


def test_a_query_init_scaled_up_refutes_exactly_its_softmax_and_attend(monkeypatch):
    """The executed W_q0 drawn 4x its rule's std (the derivation still predicts the rule's scores): layer 0's softmax
    and attend refute, layer 1's confirm."""
    model = shipped(M.transformer(), BASE, {}, inputs_are_data=True)
    linear = type(of(next(op for op in model.derivation.graph.ops if op.output.name == "W_q0")))
    init = linear.init
    monkeypatch.setattr(linear, "init", lambda self, op, shape, scale, ctx:
                        init(self, op, shape, scale, ctx) * (4.0 if op.param.name == "W_q0" else 1.0))
    found = spread_attention(model)
    assert set(found.refuted) == {"probs0", "attn0"} and not found.unmeasured
    assert {"probs1", "attn1"} <= set(found.margins)


def test_each_normaliser_is_read_against_its_own_predicted_rms():
    """Two layers predicted at different score RMS (one execution shape): each confirms at its own, refutes at 3x."""
    d = derive_for(M.transformer(), ADAM)
    assert spread_attention(Replayed(d, 0.7, rising=True)).consistent
    assert set(spread_attention(Replayed(d, 0.7, factor=3.0, rising=True)).refuted) == _stating(d)


def _at(index, value):
    def edit(scores):
        scores[index] = value
        return scores
    return edit


def test_a_non_finite_unmasked_score_refutes_and_a_hidden_one_is_masked(one_layer):
    """Scores (batch, queries, keys, heads) under a causal mask: query 5 sees keys 0 to 5."""
    for value in (math.inf, -math.inf, math.nan):
        found = spread_attention(Replayed(one_layer, 0.7, edit=_at((0, 5, 2, 0), value)))
        assert set(found.refuted) == _stating(one_layer) and found.margins["probs0"] == (0.0,)
        assert found.failures["probs0"] == f"{SEEDS} sampled rows hold a non-finite unmasked score"
    assert spread_attention(Replayed(one_layer, 0.7, edit=_at((0, 5, 9, 0), math.inf))).consistent


def _spread(ratios):
    """`spread_attention`'s test of the seeds' mean ``ratios`` against a mean of at most 1."""
    return mean_test([r - 1 for r in ratios], [(-1.0, math.inf)] * len(ratios), [ALTERNATIVE - 1] * len(ratios), 1)


def test_every_seed_counts():
    """A seed's constant scores (ratio 0) count in the mean: they neither pass the others' excess nor drop out of a
    mean the others alone would refute; constant scores at every seed hold, with power."""
    zero = _spread([0.0] * SEEDS)
    assert zero.p_value(ERROR_RATE) == 1.0 and zero.power(ERROR_RATE) >= POWER
    assert _spread([0.0] + [4.0] * (SEEDS - 1)).p_value(ERROR_RATE) < ERROR_RATE
    assert _spread([1.5] * SEEDS).p_value(ERROR_RATE) < ERROR_RATE
    assert _spread([0.0] + [1.5] * (SEEDS - 1)).p_value(ERROR_RATE) >= ERROR_RATE


def test_constant_scores_hold_and_a_sink_without_its_logit_is_unmeasured():
    d = derive_for(M.transformer(n_layers=1), ADAM)
    zero = spread_attention(Replayed(d, 0.0))
    assert zero.consistent and zero.margins
    model = shipped(conformance_graph(), SINK_BASE, {}, inputs_are_data=True)

    @dataclass(frozen=True)
    class Unrecorded:
        derivation = model.derivation
        predicted_rms = model.predicted_rms
        undeclared = model.undeclared

        @staticmethod
        def executions(ops, seed):
            return {op: [(xs, None, None) for xs, _, _ in found] for op, found in model.executions(ops, seed).items()}
    found = spread_attention(Unrecorded())
    assert found.unmeasured == dict.fromkeys(_stating(model.derivation), "probs: its parameter as used is not "
                                             "recorded") and not found.margins


def test_no_seed_cannot_be_read():
    with pytest.raises(ValueError, match="at least 1 seed"):
        spread_attention(shipped(M.transformer(), BASE, {}, inputs_are_data=True), seeds=0)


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
    assert spread_attention(module).margins.keys() == sites and spread_attention(module).consistent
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


def _module(example=_example, edit=None):
    traced = trace(Attention, example, (16, 32), {"tokens": "BT"})
    if edit is not None:
        init = traced.init_

        def edited(model, *args, **kwargs):
            stated = init(model, *args, **kwargs)
            with torch.no_grad():
                edit(model)
            return stated
        traced.init_ = edited
    d = derive(traced.graph)
    return UserModule(Attention, example, traced, d, parameterize(d, ADAM), inputs_are_data=True)


def test_a_module_query_overflowing_on_one_token_refutes():
    """Token 0 alone holds feature 0, which its query reads at 1e36: its rows' scores overflow to +-inf in float32."""
    def example(model):
        tokens = torch.randint(1, VOCAB, (4, 16))
        tokens[:, 0] = 0
        return (tokens,)

    def overflow(model):
        model.embed.weight[:, 0] = 0
        model.embed.weight[0, 0] = 1e3
        model.q.weight[:, 0] = 1e36
        model.k.weight[:, 0] = 0
    module = _module(example, overflow)
    found = spread_attention(module)
    assert set(found.refuted) == _stating(module.derivation) and set(found.failures) == _stating(module.derivation)


class GainedQuery(Attention):
    """`Attention` whose queries pass a gain the module initialises to the constant 2 (not the rule's draw)."""
    def __init__(self, width):
        super().__init__(width)
        self.gain = nn.Parameter(torch.full((width,), 2.0))

    def forward(self, tokens):
        x = self.embed(tokens)
        q, k = self.q(x) * self.gain, self.k(x)
        return self.out((q @ k.transpose(-2, -1) / math.sqrt(q.shape[-1])).softmax(-1) @ self.v(x))


def test_scores_read_through_a_module_kept_init_are_unmeasured():
    traced = trace(GainedQuery, _example, (16, 32), {"tokens": "BT"})
    d = derive(traced.graph)
    found = spread_attention(UserModule(GainedQuery, _example, traced, d, parameterize(d, ADAM), inputs_are_data=True))
    assert found.unmeasured == dict.fromkeys(_stating(d), "gain: initialised to the constant 2.0 by the module")
