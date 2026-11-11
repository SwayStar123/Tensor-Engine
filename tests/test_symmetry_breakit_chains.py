"""Adversarial probes of the rotated-operand certificate (`measurable.uncorrelated_along`, which drops
`UNCORRELATED_COORDINATES`) on normalisation and regroup chains, executed through the shipped ops (`GraphModel`).

Statistic: per cell (data position 1, a coordinate of the other axes, a pair i < j along the contracted axis) the
raw cross moment E[z_i z_j | data], estimated over independent units (init draws times a unit axis whose slices are
independent draws); t = mean / standard error is N(0, 1) under the null (zero cross moment) up to the CLT, and the
threshold is Bonferroni over the cells at family level 1e-3."""
import math
from statistics import NormalDist

import pytest
import torch

from tensor_engine import ADAM, Graph, measurable
from tensor_engine.graph import Reduction
from tensor_engine.provenance import UNCORRELATED_COORDINATES
from tensor_engine.solve import derive_for
from tests.test_measurable import Experiment, build

HEADS, DRAWS, LEVEL = 1024, 16, 1e-3
KINDS = [("rms", False), ("l2", False), ("l2", True), ("layer", False)]       # (kind, clamp)


def _scores(chain, dims: dict) -> Graph:
    """q . k over the operands' last dim, each operand ``chain(g, h, name, dims)`` of a normed embedding; ``dims``:
    name -> base size (None: grows with width)."""
    g = Graph()
    vocab, d = g.dim("vocab"), g.dim("d_model", width=1)
    D = {n: g.dim(n, width=1) if b is None else g.dim(n, base_size=b) for n, b in dims.items()}
    h = g.norm(g.linear(g.input("tokens", vocab), d, "embed"), "ln")
    q, k = chain(g, h, "q", D), chain(g, h, "k", D)
    g.loss(g.linear(g.contract(q, k, over=q.dims[-1], name="scores", scale=None, free_axes=("width",)), vocab,
                    "unembed"))
    return g


def _rope(g, x, c):
    return g.rope(x, f"{c}_rope", over=x.dims[-1], base=1, position_scale=math.pi / 8)


def _states(graph) -> bool:
    return any(s.name == UNCORRELATED_COORDINATES.name for s in derive_for(graph, ADAM).stated)


def _cross_t(graph, sizes: dict, unit_axis: int | None, draws: int = DRAWS) -> tuple[float, float]:
    """(the largest |t| of q_rope's cross moments along its last axis, the Bonferroni threshold)."""
    model, inputs = build(graph, sizes, batch=1, seq=2)
    exp = Experiment(model, inputs)
    units = []
    for seed in range(1, draws + 1):
        x = exp.draw(seed)["q_rope"][0][0, 1]                                  # (*dims) at position 1
        units.append(x.unsqueeze(0) if unit_axis is None else x.movedim(unit_axis, 0))
    x = torch.cat(units)
    upper = torch.triu_indices(x.shape[-1], x.shape[-1], 1)
    p = x[..., upper[0]] * x[..., upper[1]]
    se = p.std(0) / p.shape[0] ** 0.5
    t = p.mean(0).abs() / se.clamp_min(1e-300)
    return t.max().item(), NormalDist().inv_cdf(1 - LEVEL / (2 * t.numel()))


def _copied(norm: bool):
    """A map's F entries, each copied along a new last axis of the same dim F (an (F, F) operand), optionally l2-normed
    over that last axis, rotated over F (the executed rope turns the last axis)."""
    def chain(g, h, c, D):
        f = D["f"]
        x = g.expand(g.linear(h, f, f"W_{c}"), (f, f), f"{c}_copy", new=(1,))
        x = g.norm(x, f"{c}_norm", gain=False, kind="l2", clamp=True) if norm else x
        return _rope(g, x, c)
    return chain


@pytest.mark.parametrize("norm", [False, True], ids=["copy-rope", "copy-l2norm-rope"])
def test_duplicated_dim_copy_operand_is_stated(norm):
    """x = W h (F entries) copied along a new axis of the same dim, (F, F), rope and q . k over the last F: every entry
    along the contracted axis is x_i (c - s) or x_i (c + s) (normed: x_i replaced by sign(x_i) / sqrt F), so its pairs'
    raw cross moments are products of those factors times E x_i^2, measured beyond the null over the iid rows i: the
    engine states `UNCORRELATED_COORDINATES` (each axis carrying the contracted dim must be certified; a rope over a
    repeated dim certifies none)."""
    graph = _scores(_copied(norm), {"f": 8})
    largest, threshold = _cross_t(graph, {"vocab": 8, "d_model": 16, "f": 8}, unit_axis=0, draws=64)
    if largest <= threshold:
        pytest.fail(f"the counterexample's cross moments are at their null ({largest} <= {threshold})")
    assert _states(graph)


def test_distinct_dims_twin_of_the_copy_is_stated():
    """The same copy with the new axis a distinct dim E (F, E): the engine states the reading."""
    def chain(g, h, c, D):
        return _rope(g, g.expand(g.linear(h, D["f"], f"W_{c}"), (D["f"], D["e"]), f"{c}_copy", new=(1,)), c)
    assert _states(_scores(chain, {"f": 8, "e": 8}))


def test_norm_regroup_norm_rope_is_stated_for_every_kind():
    """rows -> (H, 2, 4) normed over the 4 -> regrouped (H, 8) -> normed over the 8 -> rope: every combination of rms /
    l2 / clamped l2 / layer, a gain on either norm: the engine states the reading."""
    for (kind1, clamp1), (kind2, clamp2) in ((a, b) for a in KINDS for b in KINDS):
        for gain1, gain2 in ((True, False), (False, True)):
            def chain(g, h, c, D):
                x = g.reshape(g.linear(h, D["rows"], f"W_{c}"), (D["heads"], D["two"], D["four"]), f"{c}_split")
                x = g.norm(x, f"{c}_n1", gain=gain1, over=(D["four"],), kind=kind1, clamp=clamp1)
                x = g.reshape(x, (D["heads"], D["eight"]), f"{c}_regroup")
                return _rope(g, g.norm(x, f"{c}_n2", gain=gain2, over=(D["eight"],), kind=kind2, clamp=clamp2), c)
            graph = _scores(chain, {"heads": None, "rows": None, "two": 2, "four": 4, "eight": 8})
            assert _states(graph), (kind1, clamp1, gain1, kind2, clamp2, gain2)


def _regrouped_l2(g, h, c, D):
    """Rows -> (H, 3, 4) l2-normed over the 4 -> regrouped (H, 12), rotated over the 12."""
    x = g.reshape(g.linear(h, D["rows"], f"W_{c}"), (D["heads"], D["three"], D["four"]), f"{c}_split")
    x = g.norm(x, f"{c}_n", gain=False, over=(D["four"],), kind="l2")
    return _rope(g, g.reshape(x, (D["heads"], D["twelve"]), f"{c}_regroup"), c)


def test_regrouped_exchangeable_l2_is_certified_and_at_its_null():
    """Exchangeable l2 groups keep one marginal law through a regroup: certified, cross moments at the null."""
    graph = _scores(_regrouped_l2, {"heads": None, "rows": None, "three": 3, "four": 4, "twelve": 12})
    rotated = graph.tensors["q_rope"]
    assert measurable.uncorrelated_along(measurable.analyse(graph), rotated, len(rotated.dims) - 1)
    assert not _states(graph)
    sizes = {"vocab": 8, "d_model": 16, "heads": HEADS, "rows": 12 * HEADS, "three": 3, "four": 4, "twelve": 12}
    largest, threshold = _cross_t(graph, sizes, unit_axis=0)
    assert largest <= threshold, (largest, threshold)


def _grouped(g, h, c, D):
    """Pairs (i, i + 4) straddle the two groups of a grouped norm over F = 8."""
    x = g.linear(h, (D["heads"], D["eight"]), f"W_{c}")
    return _rope(g, g.norm(x, f"{c}_n", over=Reduction.of(g, (D["eight"],), f"{c}_n", executed=((3,), 4), groups=2)),
                 c)


def _across_rows(g, h, c, D):
    """Regrouped rows (H, 3, 8), normed over the 3 (a non-suffix axis), rotated over the 8."""
    x = g.reshape(g.linear(h, D["rows"], f"W_{c}"), (D["heads"], D["three"], D["eight"]), f"{c}_split")
    return _rope(g, g.norm(x, f"{c}_n", gain=False, over=Reduction.of(g, (D["three"],), f"{c}_n",
                                                                       executed=((3,), 5))), c)


def _joint(g, h, c, D):
    """Normed jointly over (A, F), then tanh."""
    x = g.norm(g.linear(h, (D["heads"], D["three"], D["eight"]), f"W_{c}"), f"{c}_n", over=(D["three"], D["eight"]))
    return _rope(g, g.act(x, "tanh", f"{c}_tanh"), c)


@pytest.mark.parametrize("chain", [_grouped, _across_rows, _joint], ids=["grouped", "across-rows", "joint-tanh"])
def test_certified_chains_are_at_their_null(chain):
    """Chains the engine certifies (no `UNCORRELATED_COORDINATES`) whose rotated cross moments are at their null over
    the heads (independent rows) and init draws."""
    graph = _scores(chain, {"heads": None, "rows": None, "three": 3, "eight": 8})
    facts = measurable.analyse(graph)
    rotated = graph.tensors["q_rope"]
    assert measurable.uncorrelated_along(facts, rotated, len(rotated.dims) - 1) and not _states(graph)
    sizes = {"vocab": 8, "d_model": 16, "heads": HEADS, "rows": 24 * HEADS, "three": 3, "eight": 8}
    largest, threshold = _cross_t(graph, sizes, unit_axis=0)
    assert largest <= threshold, (largest, threshold)
