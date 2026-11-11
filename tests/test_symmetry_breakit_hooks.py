"""Adversarial probes of the per-primitive sign-flip hooks (`Primitive.flip_local`, `alike_map`, `regroups`,
`entry_maps`, `links`, `flip_sum`, `odd_slots`, `flip_parity`) behind `measurable.uncorrelated_along`, which drops
`UNCORRELATED_COORDINATES` for a contraction's operand, executed through the shipped ops (`GraphModel`).

Each graph is q . k over a fixed dim F, each operand one chain of a normed embedding. Statistic (as
`test_symmetry_breakit_chains`): per cell (`_units`) and pair i < j along F the raw cross moment E[z_i z_j | data] over
independent units (init draws times the operand's growing first axis, whose slices are independent rows of its map);
t = mean / standard error is N(0, 1) under the null, thresholded by Bonferroni over the cells at family level 1e-3.

Certified (each hook carrying a grid, a copy or a rotation): measured at the null. Counterexamples: a shared nonzero
mean (a constant offset, a sigmoid, a relu, an abs of a fresh map) makes E[z_i z_j] = (E z)^2 > 0 though no source entry
repeats, and the engine states nothing (`provenance.correlated_operands` checks `Dependence.uncorrelated` for repeated
lineage only, unlike `Dependence.along`, which also asks for a zero mean); their correlation is pinned against its
derived value."""
import math
from statistics import NormalDist

import pytest
import torch

from tensor_engine import ADAM, Graph, measurable
from tensor_engine.provenance import UNCORRELATED_COORDINATES
from tensor_engine.solve import derive_for
from tests.test_measurable import Experiment, build

DRAWS, LEVEL, Z = 16, 1e-3, 5
SIZES = {"vocab": 8, "d_model": 16, "heads": 256, "f": 4, "e": 4, "experts": 4, "top": 2, "taps": 2}


def _scores(chain, dims: dict) -> Graph:
    """q . k over F of ``chain(g, h, c, D)`` per side; ``dims``: name -> base size (None: grows with width)."""
    g = Graph()
    vocab, d = g.dim("vocab"), g.dim("d_model", width=1)
    D = {n: g.dim(n, width=1) if b is None else g.dim(n, base_size=b) for n, b in dims.items()}
    h = g.norm(g.linear(g.input("tokens", vocab), d, "embed"), "ln")
    q, k = chain(g, h, "q", D), chain(g, h, "k", D)
    g.loss(g.linear(g.contract(q, k, over=D["f"], name="scores", scale=None, free_axes=("width",)), vocab, "unembed"))
    return g


def _states(graph) -> bool:
    return any(s.name == UNCORRELATED_COORDINATES.name for s in derive_for(graph, ADAM).stated)


def _certified(graph) -> bool:
    facts, q = measurable.analyse(graph), graph.tensors["q"]
    return all(measurable.uncorrelated_along(facts, q, k) for k, d in enumerate(q.dims) if d == graph.dims["f"])


def _units(graph, seq: int) -> torch.Tensor:
    """The operand q over the units (draws x its first feature axis), (units, cells, F): a cell is a position (a pair of
    positions for a contraction's output) and a coordinate of the other axes."""
    model, inputs = build(graph, {d.name: SIZES[d.name] for d in graph.dims.values()}, batch=1, seq=seq)
    exp, rank = Experiment(model, inputs), len(model.graph.tensors["q"].dims)
    draws = [exp.draw(seed)["q"][0][0] for seed in range(1, DRAWS + 1)]
    return torch.cat([x.movedim(x.dim() - rank, 0).reshape(x.shape[x.dim() - rank], -1, x.shape[-1]) for x in draws])


def _cross_t(graph, seq: int = 3) -> tuple[float, float]:
    """(the largest |t| of q's cross moments along F, the Bonferroni threshold)."""
    q = _units(graph, seq)
    upper = torch.triu_indices(q.shape[-1], q.shape[-1], 1)
    p = q[..., upper[0]] * q[..., upper[1]]
    t = p.mean(0).abs() / (p.std(0) / p.shape[0] ** 0.5).clamp_min(1e-300)
    return t.max().item(), NormalDist().inv_cdf(1 - LEVEL / (2 * t.numel()))


def _rope(g, x, c):
    return g.rope(x, c, over=x.dims[-1], base=1, position_scale=math.pi / 8)


def _map(g, h, c, D, *dims):
    return g.linear(h, tuple(D[n] for n in dims or ("heads", "f")), f"W_{c}")


def _routed(g, h, c, D):
    """The query routed over experts (grouped maps, top 2 of 4 by a fresh router); the key a plain map."""
    if c == "k":
        return g.stop_gradient(_map(g, h, c, D), c)
    values = g.grouped(h, D["experts"], (D["heads"], D["f"]), f"W_{c}")
    return g.route(g.linear(h, D["experts"], f"R_{c}"), values, D["experts"], D["top"], c)


def _unfolded(g, h, c, D):
    """Rotated map (heads, F) unfolded over positions in overlapping windows of 2 taps, laid out (heads, taps, F)."""
    x = g.unfold(g.rope(_map(g, h, c, D), f"{c}_rope", over=D["f"], base=1, position_scale=math.pi / 8),
                 (D["heads"], D["f"], D["taps"]), f"{c}_unfold", {"kind": "tensor", "dimension": 1, "size": 2, "step": 1})
    return g.reshape(x, (D["heads"], D["taps"], D["f"]), c, order=(0, 1, 2, 4, 3))


def _contracted(g, h, c, D):
    """sum_e a_{h f e} b_{h f e} of two fresh maps: contract carries its first operand's grid along F."""
    a, b = _map(g, h, c, D, "heads", "f", "e"), g.linear(h, (D["heads"], D["f"], D["e"]), f"V_{c}")
    return g.contract(a, b, over=D["e"], name=c, free_axes=("width",))


# chain, the positions it runs at (a route of 2 of 4 experts needs an even count)
CERTIFIED = {
    "odd activation (sin)": (lambda g, h, c, D: g.act(_map(g, h, c, D), "sin", c), 3),
    "dropout": (lambda g, h, c, D: g.dropout(_map(g, h, c, D), 0.3, c), 3),
    "rope of tanh (alike through an odd map)": (lambda g, h, c, D: _rope(g, g.act(_map(g, h, c, D), "tanh", "t" + c), c),
                                                3),
    "route of grouped values": (_routed, 4),
    "unfold of a rotated map (copy along a kept axis)": (_unfolded, 3),
    "contraction carrying its first operand": (_contracted, 3),
}
STATED = {
    "abs of a rotated map": lambda g, h, c, D: g.act(_rope(g, _map(g, h, c, D), "r" + c), "abs", c),
    "mix over F by sigmoid weights": lambda g, h, c, D: g.reshape(
        g.mix(g.act(g.linear(h, (D["f"], D["f"]), f"M_{c}"), "sigmoid", f"w{c}"),
              g.reshape(_map(g, h, c, D), (D["f"], D["heads"]), f"t{c}", order=(0, 1, 3, 2)), D["f"], f"m{c}"),
        (D["heads"], D["f"]), c, order=(0, 1, 3, 2)),
}
DIMS = {"heads": None, "f": 4, "e": 4, "experts": 4, "top": 2, "taps": 2}


@pytest.mark.parametrize("name", CERTIFIED)
def test_certified_hook_chains_are_at_their_null(name):
    """An odd per-entry map, dropout, a rotation after tanh (alike kept), a route's values slot, an unfold's kept axis,
    a contraction's free axis: the engine certifies F and states nothing, and the cross moments are at their null."""
    chain, seq = CERTIFIED[name]
    graph = _scores(chain, DIMS)
    assert _certified(graph) and not _states(graph), name
    largest, threshold = _cross_t(_scores(chain, DIMS), seq)
    assert largest <= threshold, (name, largest, threshold)


@pytest.mark.parametrize("name", STATED)
def test_stated_hook_chains_are_correlated(name):
    """abs after a rotation (not odd: no grid passes) and a mix over F by positive weights (a shared value read at every
    coordinate): not certified, stated, and the cross moments are beyond the null."""
    graph = _scores(STATED[name], DIMS)
    assert not _certified(graph) and _states(graph), name
    largest, threshold = _cross_t(_scores(STATED[name], DIMS))
    assert largest > threshold, (name, largest, threshold)


# A shared nonzero mean: z_i = phi(u_i) of iid symmetric u_i = (W u)_i given the data (rows of a fresh map), so
# E[z_i z_j] = (E phi(u))^2. Offset by 1: exactly 1; sigmoid: exactly 1/4 (sigmoid - 1/2 is odd); relu: E z^2 / pi;
# abs: 2 E z^2 / pi (Gaussian u). (cross, square) -> the pinned zero-mean difference.
SHARED_MEAN = {
    "offset by 1": (lambda g, h, c, D: g.offset(_map(g, h, c, D), c, value=1.0), lambda cross, square: cross - 1),
    "sigmoid": (lambda g, h, c, D: g.act(_map(g, h, c, D), "sigmoid", c), lambda cross, square: cross - 0.25),
    "relu": (lambda g, h, c, D: g.act(_map(g, h, c, D), "relu", c), lambda cross, square: cross - square / math.pi),
    "abs": (lambda g, h, c, D: g.act(_map(g, h, c, D), "abs", c), lambda cross, square: cross - 2 * square / math.pi),
}


def _mean_t(x: torch.Tensor) -> float:
    return (x.mean() / (x.std() / x.numel() ** 0.5)).item()


@pytest.mark.parametrize("name", SHARED_MEAN)
def test_shared_mean_operand_is_correlated_at_its_derived_value(name):
    """The counterexamples' pin: per unit (draw x head) the mean over cells and pairs i < j of z_i z_j is positive
    (at least Z standard errors) and equals its derived value (the difference within Z standard errors of 0), while the
    engine certifies nothing along F."""
    chain, residual = SHARED_MEAN[name]
    graph = _scores(chain, DIMS)
    assert not _certified(graph), name
    q = _units(_scores(chain, DIMS), 3)
    upper = torch.triu_indices(q.shape[-1], q.shape[-1], 1)
    cross, square = (q[..., upper[0]] * q[..., upper[1]]).mean((1, 2)), q.pow(2).mean((1, 2))
    print(f"{name}: cross {cross.mean().item():.4f}, square {square.mean().item():.4f}")
    assert _mean_t(cross) >= Z and abs(_mean_t(residual(cross, square))) <= Z, (name, _mean_t(cross))


@pytest.mark.xfail(strict=True, reason="provenance.correlated_operands checks Dependence.uncorrelated only for repeated "
                                       "lineage (no zero-mean check, unlike Dependence.along): a shared nonzero mean "
                                       "correlates the operand's coordinates and nothing is stated")
@pytest.mark.parametrize("name", SHARED_MEAN)
def test_shared_mean_operand_is_stated(name):
    assert _states(_scores(SHARED_MEAN[name][0], DIMS)), name
