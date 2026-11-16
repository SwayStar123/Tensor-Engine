"""`tp.kernel` for the fixed linear maps (reshape, expand, rope) and a mapped parameter (an embedding table's
transpose): the exact a_h against `tp.kappa`'s particle estimate (paired per replica, as `test_tp_kernel`), a negative
control, and each map's refusals with their reasons."""
import math
from dataclasses import replace
from types import SimpleNamespace
from functools import lru_cache

import numpy as np
import pytest
import torch
from torch import nn

from tensor_engine import ADAM, SGD, Graph
from tensor_engine.errors import KernelRefused
from tensor_engine.frontend import ParameterMap, trace
from tensor_engine.primitives.linear import _relabels
from tensor_engine.torch_optim import DEFAULT_EPS
from tensor_engine.tp import kappa
from tensor_engine.tp.kernel import ExactGain, first_order_gains
from tensor_engine.tp.law import Law, Recursion
from tensor_engine.tp.program import LimitModel

from .test_tp_kappa import PROBE, _model
from .test_tp_kernel import REPLICAS, _paired_miss, _particles

BASE = {"in": 8, "hidden": 16, "out": 8, "split": 4, "copy": 4, "kv": 4, "flat": 32, "wide": 64, "group": 16}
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


def _split_merge_residual(rotate: bool) -> Graph:
    """A linear hidden layer split as (growing 4, fixed 4), tanh'd per entry (or rotated over the fixed axis), merged
    back and added to itself: the merge meets the tensor it was split from."""
    g = Graph()
    d_in, n, d_out = g.dim("in"), g.dim("hidden", width=1), g.dim("out")
    m, f = g.dim("split", width=1), g.dim("copy")
    h = g.linear(g.input("x", d_in), n, "W_in")
    s = g.reshape(h, (m, f), "split")
    t = g.rope(s, "rot", over=f, frequencies=FREQUENCIES) if rotate else g.act(s, "tanh", name="t")
    g.loss(g.linear(g.linear(g.add(h, g.reshape(t, (n,), "merge"), name="r"), n, "W_h"), d_out, "W_out"))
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
         "embedding-sgd": (_embedded, SGD),
         "split-tanh-merge-residual-sgd": (lambda: _split_merge_residual(False), SGD),
         "split-rope-merge-residual-sgd": (lambda: _split_merge_residual(True), SGD)}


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


LR_ERROR = 1.2      # the lr error each group's paired band must exclude
# groups whose paired band at these sizes is wider than 20% of their small a (the layers at a one-hot input, its step
# carried by 4 or 8 base coordinates: particle bias and scatter), with the larger error their band excludes
WIDER = {("repeat-sgd", "W_k"): 1.5, ("embedding-sgd", "embed.weight"): 1.5, ("embedding-sgd", "mid.weight"): 1.5}


@pytest.mark.parametrize("name", list(CASES))
def test_the_paired_check_fires_on_an_lr_error(name):
    """Each group's exact a at `LR_ERROR` times its lr (`WIDER`'s for the named groups; a is linear in the lr: SGD's
    step and Adam's first step are) falls outside the paired band."""
    exact, particles = _case(name)
    for h, (at_v, at_2v) in particles.items():
        error = WIDER.get((name, h), LR_ERROR)
        wrong = replace(exact[h], a=error * exact[h].a, per_replica=tuple(error * a for a in exact[h].per_replica))
        assert _paired_miss(wrong, at_v, at_2v) > 0, (h, error)


def _refusals(graph: Graph, optimizer, base: dict | None = None) -> dict:
    found = first_order_gains(_model(graph, optimizer, base or _base(graph)), optimizer, **PROBE, replicas=1)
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


def _split_of_copies() -> Graph:
    """A linear layer copied 4 times along a fixed axis and folded, split again in groups of 4 (each one coordinate 4
    times) on another axis, rotated over them and merged into a tanh: at position 1 (a quarter turn) a rotated pair
    is (0, sqrt 2) times one coordinate, so the merged coordinates are a mixture."""
    g = Graph()
    d_in, n, d_out = g.dim("in"), g.dim("hidden", width=1), g.dim("out")
    four, flat, m, f = g.dim("four", base_size=4), g.dim("wide", width=1), g.dim("group", width=1), g.dim("copy")
    h = g.reshape(g.expand(g.linear(g.input("x", d_in), n, "W_in"), (n, four), "copies", new=(1,)), (flat,), "fold")
    r = g.rope(g.reshape(h, (m, f), "split"), "rot", over=f, frequencies=(math.pi / 4, math.pi / 4))
    g.loss(g.linear(g.act(g.reshape(r, (flat,), "merge"), "tanh", name="t"), d_out, "W_out"))
    return g


@pytest.mark.parametrize("graph, optimizer, reason", [
    (lambda: _split_rope_merge((0.7, 1.9)), ADAM, "its slices have different pair laws"),
    (_rope_of_tanh, SGD, "rope of a non-Gaussian law: a rotation mixes rows, which is not a term"),
    (_rope_over_the_width, SGD, "rope rotating pairs of the growing axis hidden: its angle varies with the pair index"),
    (_split_into_two_fixed, SGD, "only one fixed axis split off or folded into the growing one is derived"),
    (_random_along_a_new_growing_axis, SGD, "a random tensor copied along the new growing axis kv: its coordinates "
                                            "there are identical, not independent"),
    (_tied_embedding, SGD, "head@0: a transposed use: no kernel map"),
    (_split_of_copies, SGD, "holds leaves shared by groups of its coordinates"),
], ids=["merge-of-unlike-slices", "rope-of-non-gaussian", "rope-over-width", "two-fixed-axes", "copies-of-random",
        "tied-embedding", "split-of-shared-coordinates"])
def test_what_the_maps_do_not_derive_is_refused_with_its_reason(graph, optimizer, reason):
    reasons = _refusals(graph(), optimizer)
    assert any(reason in why for why in reasons.values()), reasons


def _split_input() -> Graph:
    """A graph input on the width, split and merged back."""
    g = Graph()
    n, d_out = g.dim("hidden", width=1), g.dim("out")
    m, f = g.dim("split", width=1), g.dim("copy")
    g.loss(g.linear(g.reshape(g.reshape(g.input("x", n), (m, f), "split"), (n,), "merge"), d_out, "W_out"))
    return g


@pytest.mark.parametrize("graph, base, reason", [
    (_repeat, {"kv": 3, "hidden": 8}, "rep@0: hidden (8) is not a multiple of kv (3) at the base shape"),
    (_split_merge, {"hidden": 8}, "a split between hidden and split x 4 at base sizes 8 and 4"),
    (_split_input, {}, "graph input x: a deterministic tensor over a growing axis"),
], ids=["repeat-not-a-multiple", "split-not-a-multiple", "input-on-the-width"])
def test_what_does_not_run_or_is_not_a_law_on_the_width_is_refused(graph, base, reason):
    """An expand or reshape whose sizes do not divide at the base shape (the executed op raises there) and a
    deterministic graph input on a growing axis are refused for every group, not crashed on or read as exact."""
    reasons = _refusals(graph(), SGD, {**_base(graph()), **base})
    assert all(reason in why for why in reasons.values()), reasons


def _split_hidden() -> tuple:
    """The kernel recursion of `_split_merge_residual` run forward, its split's input law and both sides' axes."""
    model = _model(_split_merge_residual(False), SGD, _base(_split_merge_residual(False)))
    limit = LimitModel(model.graph, model.derivation, model.rules, SGD, dict(model.shape.base), {},
                       dict(model.shape.ratios), base_lr=1.0, base_eps=DEFAULT_EPS, virtual=1)
    tokens, _, _ = kappa.probe(model.graph, model.shape.base, 2, 2, PROBE["data"], torch.Generator().manual_seed(0))
    kernel = Recursion(limit, *tokens.shape)
    x = next(t for t in limit.graph.tensors.values() if t.producer is None)
    kernel.forward({x.name: Law.constant(torch.nn.functional.one_hot(tokens, BASE["in"]).double().numpy(),
                                         limit.act_axes(x))})
    split = next(op for op in limit.graph.ops if op.output.name == "split")
    h = kernel.values[(split.inputs[0].name, 0)]
    return kernel, h, limit.act_axes(split.output), h.axes


def _entries(law: Law, order) -> Law:
    """``law`` with entry k of its last (fixed) axis read from entry order[k]."""
    rows = np.arange(law.rows).reshape(law.sizes)[..., list(order)].reshape(-1)
    return law.gather(rows, law.axes, law.sizes, law.grow)


def test_a_merge_of_a_split_is_the_tensor_it_was_split_from():
    """Split and merged back, a tensor keeps its correlation with itself; the other entries of its group are other,
    independent coordinates of it."""
    kernel, h, split_axes, axes = _split_hidden()
    s = kernel.split(h, split_axes, BASE["copy"])
    same, back = kernel.expect(h, h), kernel.expect(kernel.merge(s, axes), h)
    assert np.allclose(back.v, same.v, rtol=0, atol=1e-12) and same.v.diagonal().min() > 0
    neighbour = kernel.merge(_entries(s, (1, 0, 3, 2)), axes)
    assert np.allclose(kernel.expect(neighbour, h).v, 0, rtol=0, atol=1e-12)
    assert np.allclose(kernel.expect(neighbour, neighbour).v, same.v, rtol=0, atol=1e-12)


@pytest.mark.parametrize("order, earlier, reason", [
    ((0, 0, 0, 0), None, "its slices read the coordinates they regroup differently"),
    ((1, 2, 3, 0), (1, 0, 3, 2), "its slices have different joint laws with an earlier merge across the same regroup"),
], ids=["entry-0-broadcast", "unlike-an-earlier-merge"])
def test_a_merge_whose_slices_differ_jointly_with_the_unsplit_tensor_is_refused(order, earlier, reason):
    """Each slice alike on its own, but not jointly: with the tensor it was split from (entry 0 broadcast: one
    coordinate itself, the others its neighbour) or with an earlier merge of it (a swap of pairs, then a cycle)."""
    kernel, h, split_axes, axes = _split_hidden()
    s = kernel.split(h, split_axes, BASE["copy"])
    if earlier is not None:
        kernel.merge(_entries(s, earlier), axes)
    with pytest.raises(KernelRefused, match=reason):
        kernel.merge(_entries(s, order), axes)


@pytest.mark.parametrize("apply, relabels", [(lambda w: w.t(), True), (lambda w: w.reshape(2, 6), True),
                                             (lambda w: w[:, :2], False), (lambda w: w.repeat(1, 2), False),
                                             (lambda w: w * 2, False)], ids=["transpose", "reshape", "slice", "repeat",
                                                                            "scaled"])
def test_a_parameter_map_is_read_only_where_it_relabels_the_stored_entries(apply, relabels):
    """The guard of `linear._relabels`: a one-to-one map of entries keeps the matrix an i.i.d. draw."""
    op = SimpleNamespace(attrs={"parameter_map": ParameterMap(0.0, 1.0, apply, (), False, (3, 4), (0, 1)),
                                "parameter_shape": (3, 4)})
    assert _relabels(op, None) is relabels
