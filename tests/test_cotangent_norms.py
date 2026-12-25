"""A loss whose per-example cotangent has bounded l1 / l2 norms along its class dim (`objectives.CotangentNorms`,
cross-entropy's (0, 0)): the backward through the head reads them (`Tensor.cotangent`, `defn.matrix.BACKWARD`), on the
shipped path (`trace` -> `derive_for` -> `parameterize`). The cells are the preregistered fleet runs': fleet/V05 (the
hidden gradient behind a CE head is classes^0, a dense plant's grows) and fleet/X09b (the untied readout's graph-only
init is n^-1 V^0)."""
from __future__ import annotations

import warnings
from fractions import Fraction
from functools import cache

import pytest
import torch
from torch import nn

from tensor_engine import ADAM, CROSS_ENTROPY, SGD, Assumptions, Mono, Objective, derive_for, parameterize, trace
from tensor_engine.assumptions import BOUNDED_COTANGENT_GAIN, GROWN_ROW_ENVELOPE, SPREAD_COTANGENT_UPDATES
from tensor_engine.graph import Graph
from tensor_engine.objectives import CotangentNorms, cotangent

UPSTREAM = ("fc1.weight", "fc2.weight")


class MLP(nn.Module):
    """fleet/V05's model: two tanh layers and a head over the classes (``bias``: torch's default head, whose bias passes
    the cotangent to the linear map unchanged)."""

    def __init__(self, classes, width=32, bias=False):
        super().__init__()
        self.fc1 = nn.Linear(8, width, bias=False)
        self.fc2 = nn.Linear(width, width, bias=False)
        self.head = nn.Linear(width, classes, bias=bias)

    def forward(self, x):
        return self.head(torch.tanh(self.fc2(torch.tanh(self.fc1(x)))))


class LM(nn.Module):
    """fleet/X09b's model: an embedding, one pre-norm MLP block, a final norm and an untied bias-free readout."""

    def __init__(self, width, vocab):
        super().__init__()
        self.emb, self.n1 = nn.Embedding(vocab, width), nn.LayerNorm(width)
        self.fc1, self.fc2 = nn.Linear(width, width), nn.Linear(width, width)
        self.norm = nn.LayerNorm(width)
        self.lm = nn.Linear(width, vocab, bias=False)

    def forward(self, tokens):
        x = self.emb(tokens)
        return self.lm(self.norm(x + self.fc2(torch.nn.functional.gelu(self.fc1(self.n1(x))))))


def _bce(y, targets):
    return torch.sigmoid(y) - targets


DENSE = Objective(_bce, "sum", None, "mean")        # fleet/V05's plant: a dense cotangent, every entry Theta(1)
SPARSE = Objective(_bce, "sum", None, "mean", norms=CotangentNorms(0, 0))


@cache
def _mlp(objective: Objective, bias: bool = False):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        x = torch.randn(32, 8)
        return trace(lambda classes: MLP(classes, bias=bias), lambda m: (x,), None, {"x": "BF"},
                     axes={"classes": (4, 8)}, objective=objective).graph


def _classes(m: Mono) -> Fraction:
    return m.get("classes")


@pytest.mark.parametrize("objective, bias", [(CROSS_ENTROPY, False), (SPARSE, False), (CROSS_ENTROPY, True)],
                         ids=["cross_entropy", "declared_sparse", "biased_head"])
def test_the_gradient_behind_a_sparse_cotangent_head_is_class_free(objective, bias):
    """fleet/V05: the hidden gradient and the upstream weights' gradients are classes^0 (was classes^1), so their
    Adam eps is classes^0 and their SGD lr carries no inverse class power, resting on the grown rows' envelope."""
    graph = _mlp(objective, bias)
    adam = derive_for(graph, ADAM)
    for name in (*UPSTREAM, "tanh_1"):
        assert _classes(adam.grad[name]) == 0, (name, adam.grad[name])
    assert GROWN_ROW_ENVELOPE in adam.stated
    rules = parameterize(adam, ADAM)
    assert all(_classes(rules[name].eps) == 0 for name in UPSTREAM), {n: str(rules[n].eps) for n in UPSTREAM}
    sgd = parameterize(derive_for(graph, SGD), SGD)
    assert all(_classes(sgd[name].lr) == 0 for name in UPSTREAM), {n: str(sgd[n].lr) for n in UPSTREAM}


class Heads(nn.Module):
    """Two heads summed into the logits, one biased: the add and the bias pass the cotangent to both linear maps."""

    def __init__(self, classes, width=32):
        super().__init__()
        self.fc1 = nn.Linear(8, width, bias=False)
        self.a, self.b = nn.Linear(width, classes), nn.Linear(width, classes, bias=False)

    def forward(self, x):
        h = torch.tanh(self.fc1(x))
        return self.a(h) + self.b(h)


def test_summed_heads_read_the_sparse_cotangent():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        x = torch.randn(32, 8)
        graph = trace(Heads, lambda m: (x,), None, {"x": "BF"}, axes={"classes": (4, 8)},
                      objective=CROSS_ENTROPY).graph
    grad = derive_for(graph, ADAM).grad
    assert _classes(grad["fc1.weight"]) == _classes(grad["tanh"]) == 0, {n: str(grad[n]) for n in ("fc1.weight", "tanh")}


def test_a_dense_cotangent_keeps_the_class_growth():
    """fleet/V05's plant (every class's entry Theta(1)): the trained read grows with the classes, as it measured."""
    adam = derive_for(_mlp(DENSE), ADAM)
    assert all(_classes(adam.grad[name]) == 1 for name in UPSTREAM), {n: str(adam.grad[n]) for n in UPSTREAM}


@cache
def _lm():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return trace(LM, lambda m: (torch.randint(0, m.lm.out_features, (8, 8)),), None, {"tokens": "BT"},
                     axes={"width": (16, 32), "vocab": (16, 32)}, objective=CROSS_ENTROPY).graph


def test_the_untied_readout_init_is_graph_only():
    """fleet/X09b: the readout's init is n^-1 vocab^0 from the graph alone: the change its init part builds has the
    cotangent's shape, read at its largest entry (`defn.matrix.delta`)."""
    derivation = derive_for(_lm(), ADAM)
    assert parameterize(derivation, ADAM)["lm.weight"].init_std == Mono.of(width=-1)
    assert SPREAD_COTANGENT_UPDATES not in derivation.stated


def test_spread_update_directions_give_the_readout_vocab_half():
    """Under `SPREAD_COTANGENT_UPDATES` (declared, then stated) the built change reads in RMS: vocab^1/2 n^-1 where
    vocab < width, the operator bound n^-1/2 beyond."""
    graph = _lm()
    derivation = derive_for(graph, ADAM, assumptions=Assumptions(spread_cotangents=(graph.loss_inputs[0].name,)))
    init = parameterize(derivation, ADAM)["lm.weight"].init_std
    assert str(init) == "min(vocab^(1/2) n^-1, n^(-1/2))", init
    assert SPREAD_COTANGENT_UPDATES in derivation.stated


def _scaled_readout(gain: bool) -> Graph:
    """embed -> norm -> readout over a growing vocab, with a learned per-vocab logit scale (``gain``: nGPT's s_z)."""
    g = Graph()
    d, vocab = g.dim("d", width=1), g.dim("vocab", vocab=1)
    h = g.norm(g.linear(g.input("ids", g.dim("ids", vocab=1)), d, "embed"), "ln")
    logits = g.linear(h, vocab, "unembed")
    g.loss(g.gain(logits, "logit_scale", dims=(vocab,)) if gain else logits, CROSS_ENTROPY)
    return g


def test_a_logit_scale_passes_the_cotangent_orders():
    """A per-vocab gain on the logits keeps the readout's graph-only init n^-1 vocab^0 (it no longer blocks the carry
    into the dense reading), resting on its entries staying within constants of one."""
    derivation = derive_for(_scaled_readout(True), ADAM)
    assert parameterize(derivation, ADAM)["unembed"].init_std == Mono.of(width=-1)
    assert BOUNDED_COTANGENT_GAIN in derivation.stated
    assert SPREAD_COTANGENT_UPDATES not in derivation.stated
    assert BOUNDED_COTANGENT_GAIN not in derive_for(_scaled_readout(False), ADAM).stated


def test_cross_entropy_over_two_growing_dims_reads_dense():
    """A (K, V) boundary is not one softmax over one class dim: its CE norms are not read, the dense upper bound
    stands (only one growing dim reads them)."""
    g = Graph()
    logits = g.input("logits", (g.dim("heads", heads=1), g.dim("vocab", vocab=1)), encoding="dense")
    assert cotangent(CROSS_ENTROPY, logits) is None
    assert cotangent(CROSS_ENTROPY, g.input("one", (g.dim("classes", vocab=1),), encoding="dense")) is not None
