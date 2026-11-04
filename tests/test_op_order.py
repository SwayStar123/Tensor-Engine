"""`derive_for` reads a graph's structure, not the order its ops were added in: every topological order of the ops gives
the same rules, exactly (the lexicographic objective follows `Graph.canonical_ops`). Covered: a tied embedding / head
(each order of its uses, and the head owning the weight), a weight used in both orientations, a fused q / k / v projection, a delta-rule scan with an
unnormalised erasing key, depth-scaled stacks (a residual stream, multi-stream mixing with deferred parameters)."""
import copy
import random

import pytest
import torch
import torch.nn as nn

from tensor_engine import ADAM, MUON, SGD, derive_for, parameterize, trace
from tensor_engine.model_zoo import models
from tests import test_delta_rule_value as delta
from tests import test_fused_slices as fused
from tests.test_tied_head_gauge import TwoReads, V, T

SEEDS = range(2)


class HeadFirst(nn.Module):
    """`TwoReads` with the head owning the tied weight and its dense use traced before the embedding."""

    def __init__(self, width):
        super().__init__()
        self.lm = nn.Linear(width, V, bias=False)
        self.fx, self.nx, self.ne = nn.Linear(4, width), nn.LayerNorm(width), nn.LayerNorm(width)
        self.emb = nn.Embedding(V, width)
        self.emb.weight = self.lm.weight

    def forward(self, tokens, x):
        dense = self.lm(self.nx(self.fx(x)))
        return dense + self.lm(self.ne(self.emb(tokens)))


def two_reads(build=TwoReads):
    return trace(build, lambda _m: (torch.randint(0, V, (8, T)), torch.randn(8, T, 4)), (8, 16),
                 {"tokens": "BT", "x": "BTF"}).graph


def fused_qkv():
    return trace(fused.Attention, fused.example, (8, 16), {"tokens": "BT"}).graph


def delta_rule():
    return trace(lambda w: delta.LM(w, normalize=False), delta.example, (delta.BASE, 2 * delta.BASE),
                 delta.LAYOUTS).graph


GRAPHS = {"two_reads": two_reads, "tied_roundtrip": models.tied_roundtrip, "fused_qkv": fused_qkv, "delta_rule": delta_rule,
          "deep_transformer": models.deep_transformer, "multi_stream": models.multi_stream}


def shuffled(graph, seed):
    """A copy of ``graph`` with its ops in a random topological order other than the given one."""
    g = copy.deepcopy(graph)
    rng = random.Random(seed)
    needs = {id(op): {id(t.producer) for t in op.inputs if t.producer is not None} for op in g.ops}
    for _ in range(100):
        order, placed = [], set()
        while len(order) < len(g.ops):
            op = rng.choice([op for op in g.ops if id(op) not in placed and needs[id(op)] <= placed])
            order.append(op)
            placed.add(id(op))
        if list(map(id, order)) != list(map(id, g.ops)):
            g.ops[:] = order
            return g
    raise AssertionError("the graph has one topological order")


def rules(graph, optimizer):
    """The derived rules and the derivation's issues, independent of listing order."""
    d = derive_for(graph, optimizer)
    found = {name: (*(getattr(r, f) for f in ("multiplier", "init_std", "lr", "eps", "weight_decay",
                                                "one_minus_beta1", "one_minus_beta2")),
                    sorted(map(repr, r.assumes)))
             for name, r in parameterize(d, optimizer).items()}
    return found, d.factors, sorted(d.issues)


@pytest.mark.parametrize("name", GRAPHS)
def test_every_topological_order_derives_the_same_rules(name):
    graph = GRAPHS[name]()
    expected = rules(graph, ADAM)
    for seed in SEEDS:
        assert rules(shuffled(graph, seed), ADAM) == expected, seed


@pytest.mark.parametrize("optimizer", [ADAM, MUON, SGD], ids=["adam", "muon", "sgd"])
def test_a_tied_weight_is_derived_at_its_most_upstream_use(optimizer):
    """The dense head's ops moved before the embedding (as the head-owning trace has them) change nothing: the tied
    weight keeps the embedding's scale and the token norm reads it Theta(1) (no degenerate issue)."""
    graph = two_reads()
    reordered = copy.deepcopy(graph)
    dense = [i for i, op in enumerate(reordered.ops) if op.output.name in ("fx.weight", "lm")]
    reordered.ops[:] = reordered.ops[dense[0]:dense[1] + 1] + reordered.ops[:dense[0]] + reordered.ops[dense[1] + 1:]
    expected = rules(graph, optimizer)
    assert not expected[2]
    assert rules(reordered, optimizer) == expected
    owned = rules(two_reads(HeadFirst), optimizer)
    assert owned[0].pop("lm.weight") == expected[0].pop("emb.weight") and owned == expected
