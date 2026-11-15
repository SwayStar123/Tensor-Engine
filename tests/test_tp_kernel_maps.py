"""`tp.kernel` for the fixed linear maps (reshape, expand, rope) and a mapped parameter (an embedding table's
transpose): the exact a_h against `tp.kappa`'s particle estimate (paired per replica, as `test_tp_kernel`), a negative
control, and each map's refusals with their reasons."""
from dataclasses import replace
from types import SimpleNamespace
from functools import lru_cache

import pytest
import torch
from torch import nn

from tensor_engine import ADAM, SGD, Graph
from tensor_engine.frontend import ParameterMap, trace
from tensor_engine.primitives.linear import _relabels
from tensor_engine.tp.kernel import ExactGain, first_order_gains

from .test_tp_kappa import PROBE, _model
from .test_tp_kernel import REPLICAS, _paired_miss, _particles

BASE = {"in": 8, "hidden": 16, "out": 8, "split": 4, "copy": 4, "kv": 4, "flat": 32}
FREQUENCIES = (0.7, 0.7)        # one frequency for both pairs of a 4-wide rotary axis
TOKENS = torch.tensor([[0, 1, 1, 2], [1, 3, 0, 2]])


def _split_rope_merge(frequencies=FREQUENCIES) -> Graph:
    """A linear hidden layer regrouped as (growing 4, fixed 4), rotated over the fixed axis, merged back."""
    g = Graph()
    d_in, n, d_out = g.dim("in"), g.dim("hidden", width=1), g.dim("out")
    m, f = g.dim("split", width=1), g.dim("copy")
    h = g.reshape(g.linear(g.input("x", d_in), n, "W_in"), (m, f), "split")
    r = g.reshape(g.rope(h, "rot", over=f, frequencies=frequencies), (n,), "merge")
    g.loss(g.linear(g.linear(r, n, "W_h"), d_out, "W_out"))
    return g


def _repeat() -> Graph:
    """A tanh layer on 4 coordinates repeated (each four times) onto the width."""
    g = Graph()
    d_in, n, d_out, kv = g.dim("in"), g.dim("hidden", width=1), g.dim("out"), g.dim("kv", width=1)
    h = g.act(g.linear(g.input("x", d_in), kv, "W_k"), "tanh", name="h")
    g.loss(g.linear(g.expand(h, (n,), "rep", new=()), d_out, "W_out"))
    return g


def _copy_axis() -> Graph:
    """A tanh layer copied along a new fixed axis of 2, folded back into one growing axis of twice the width."""
    g = Graph()
    d_in, n, d_out = g.dim("in"), g.dim("hidden", width=1), g.dim("out")
    f, flat = g.dim("pair", base_size=2), g.dim("flat", width=1)
    h = g.act(g.linear(g.input("x", d_in), n, "W_in"), "tanh", name="h")
    g.loss(g.linear(g.reshape(g.expand(h, (n, f), "copies", new=(1,)), (flat,), "fold"), d_out, "W_out"))
    return g


def _split_merge() -> Graph:
    """A tanh layer regrouped as (growing 4, fixed 4) and back: independent copies, all alike."""
    g = Graph()
    d_in, n, d_out = g.dim("in"), g.dim("hidden", width=1), g.dim("out")
    m, f = g.dim("split", width=1), g.dim("copy")
    h = g.act(g.linear(g.input("x", d_in), n, "W_in"), "tanh", name="h")
    g.loss(g.linear(g.reshape(g.reshape(h, (m, f), "split"), (n,), "merge"), d_out, "W_out"))
    return g


class _Embedded(nn.Module):
    """An embedding table (its map a transpose of storage), a tanh layer, an untied readout."""

    def __init__(self, width):
        super().__init__()
        self.embed = nn.Embedding(8, width)
        self.mid = nn.Linear(width, width, bias=False)
        self.head = nn.Linear(width, 8, bias=False)

    def forward(self, tokens):
        return self.head(torch.tanh(self.mid(self.embed(tokens))))


class _Tied(_Embedded):
    def __init__(self, width):
        super().__init__(width)
        self.head.weight = self.embed.weight


def _traced(module, example, layout, widths=(4, 8)) -> Graph:
    return trace(module, example, widths, layout).graph


def _embedded() -> Graph:
    return _traced(_Embedded, lambda _m: (TOKENS,), {"tokens": "BT"})


def _tied_embedding() -> Graph:
    return _traced(_Tied, lambda _m: (TOKENS,), {"tokens": "BT"})


def _base(graph: Graph) -> dict:
    return {d.name: d.base_size if d.base_size is not None else BASE[d.name] for d in graph.dims.values()}


CASES = {"split-rope-merge-adam": (_split_rope_merge, ADAM), "repeat-sgd": (_repeat, SGD),
         "copy-axis-sgd": (_copy_axis, SGD), "split-merge-sgd": (_split_merge, SGD),
         "embedding-sgd": (_embedded, SGD)}


@lru_cache(maxsize=None)
def _case(name: str) -> tuple:
    build, optimizer = CASES[name]
    graph = build()
    model = _model(graph, optimizer, _base(graph))
    exact = first_order_gains(model, optimizer, **PROBE, replicas=REPLICAS)
    return exact, {h: _particles(model, optimizer, h) for h in exact}


@pytest.mark.parametrize("name", list(CASES))
def test_the_exact_gain_through_each_map_matches_the_particle_estimate(name):
    """Every group's exact a (the maps' kernels forward and backward) inside the paired band of the particle a."""
    exact, particles = _case(name)
    for h, found in exact.items():
        assert isinstance(found, ExactGain), (h, found)
        at_v, at_2v = particles[h]
        assert _paired_miss(found, at_v, at_2v) <= 0, (h, found.a, at_2v.mean().item())


@pytest.mark.parametrize("name", ["split-rope-merge-adam", "copy-axis-sgd", "split-merge-sgd"])
def test_the_paired_check_fires_on_a_twenty_percent_lr_error(name):
    """(Not on repeat-sgd and embedding-sgd: their groups' particle band at these sizes is wider than 20%.)"""
    exact, particles = _case(name)
    for h, (at_v, at_2v) in particles.items():
        wrong = replace(exact[h], a=1.2 * exact[h].a, per_replica=tuple(1.2 * a for a in exact[h].per_replica))
        assert _paired_miss(wrong, at_v, at_2v) > 0, h


def _refusals(graph: Graph, optimizer) -> dict:
    found = first_order_gains(_model(graph, optimizer, _base(graph)), optimizer, **PROBE, replicas=1)
    assert all(not isinstance(v, ExactGain) for v in found.values()), found
    return {h: v.reason for h, v in found.items()}


def _rope_of_tanh() -> Graph:
    g = Graph()
    d_in, n, d_out = g.dim("in"), g.dim("hidden", width=1), g.dim("out")
    m, f = g.dim("split", width=1), g.dim("copy")
    h = g.reshape(g.act(g.linear(g.input("x", d_in), n, "W_in"), "tanh", name="h"), (m, f), "split")
    g.loss(g.linear(g.reshape(g.rope(h, "rot", over=f, frequencies=FREQUENCIES), (n,), "merge"), d_out, "W_out"))
    return g


def _rope_over_the_width() -> Graph:
    g = Graph()
    d_in, n, d_out = g.dim("in"), g.dim("hidden", width=1), g.dim("out")
    g.loss(g.linear(g.rope(g.linear(g.input("x", d_in), n, "W_in"), "rot", over=n), d_out, "W_out"))
    return g


def _split_into_two_fixed() -> Graph:
    g = Graph()
    d_in, n, d_out = g.dim("in"), g.dim("hidden", width=1), g.dim("out")
    m, f, k = g.dim("split", width=1), g.dim("copy"), g.dim("pair", base_size=2)
    h = g.reshape(g.linear(g.input("x", d_in), n, "W_in"), (m, f, k), "split")
    g.loss(g.linear(g.reshape(h, (n,), "merge"), d_out, "W_out"))
    return g


def _random_along_a_new_growing_axis() -> Graph:
    g = Graph()
    d_in, n, d_out = g.dim("in"), g.dim("hidden", width=1), g.dim("out")
    heads = g.dim("kv", width=1)
    h = g.act(g.linear(g.input("x", d_in), n, "W_in"), "tanh", name="h")
    g.loss(g.linear(g.expand(h, (heads, n), "copies", new=(0,)), d_out, "W_out"))
    return g


@pytest.mark.parametrize("graph, optimizer, reason", [
    (lambda: _split_rope_merge((0.7, 1.9)), ADAM, "its slices have different pair laws"),
    (_rope_of_tanh, SGD, "rope of a non-Gaussian law: a rotation mixes rows, which is not a term"),
    (_rope_over_the_width, SGD, "rope rotating pairs of the growing axis hidden: its angle varies with the pair index"),
    (_split_into_two_fixed, SGD, "only one fixed axis split off or folded into the growing one is derived"),
    (_random_along_a_new_growing_axis, SGD, "a random tensor copied along the new growing axis kv: its coordinates "
                                            "there are identical, not independent"),
    (_tied_embedding, SGD, "head@0: a transposed use: no kernel map"),
], ids=["merge-of-unlike-slices", "rope-of-non-gaussian", "rope-over-width", "two-fixed-axes", "copies-of-random",
        "tied-embedding"])
def test_what_the_maps_do_not_derive_is_refused_with_its_reason(graph, optimizer, reason):
    reasons = _refusals(graph(), optimizer)
    assert any(reason in why for why in reasons.values()), reasons


@pytest.mark.parametrize("apply, relabels", [(lambda w: w.t(), True), (lambda w: w.reshape(2, 6), True),
                                             (lambda w: w[:, :2], False), (lambda w: w.repeat(1, 2), False),
                                             (lambda w: w * 2, False)], ids=["transpose", "reshape", "slice", "repeat",
                                                                            "scaled"])
def test_a_parameter_map_is_read_only_where_it_relabels_the_stored_entries(apply, relabels):
    """The guard of `linear._relabels`: a one-to-one map of entries keeps the matrix an i.i.d. draw."""
    op = SimpleNamespace(attrs={"parameter_map": ParameterMap(0.0, 1.0, apply, (), False, (3, 4), (0, 1)),
                                "parameter_shape": (3, 4)})
    assert _relabels(op, None) is relabels
