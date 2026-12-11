"""`measurable.uncorrelated_along`, the sign-flip certificate that drops `UNCORRELATED_COORDINATES`, against the
executor (`GraphModel`, float64).

Statistic: per cell (a layer's record, batch and position, a coordinate of the other axes, a pair i < j along the
contracted axis) t = sum p / sqrt(sum p^2) of the raw cross moment p = z_i z_j over independent init draws, the data
fixed: N(0, 1) under the null (zero raw cross moment given the data) up to the CLT over the draws. The threshold is
Bonferroni at family level `LEVEL` over the cells, valid whatever their dependence.

* Certified operands (RoPE's rotated q, k after an RMS norm; GQA's normed repeated keys) are at their null and the
  engine states nothing.
* Controls, where the coordinates are executed correlated: identical coordinates through a norm, a LayerNorm's centring
  before RoPE, a feature roll of a traced module (`y + roll(y)`). None is certified and each is stated; the same
  statistic fires on each, so the null check can fail."""
from statistics import NormalDist

import pytest
import torch
from torch import nn

from tensor_engine import ADAM, Graph, measurable
from tensor_engine.frontend import trace
from tensor_engine.model_zoo import models as M
from tensor_engine.provenance import FINITE_PRODUCT_MOMENTS, UNCORRELATED_COORDINATES, correlated_operands
from tensor_engine.solve import derive_for
from tests.measurable_cases import Experiment, build

DRAWS, LEVEL = 200, 1e-3
SIZES = {"vocab": 8, "d_model": 8, "heads": 2, "head_dim": 4, "kv_heads": 1, "d_ff": 8, "r": 4, "a": 2}


def _operands(graph) -> list:
    """The contraction's operands and their contracted axis."""
    op = next(op for op in graph.ops if op.kind == "contract")
    return [(t, t.dims.index(d)) for t in op.inputs for d in op.attrs["over"]]


def _largest_t(graph, sizes: dict) -> tuple[float, float]:
    """(the largest |t| over the contraction's operands, its Bonferroni threshold)."""
    model, inputs = build(graph, {d.name: sizes.get(d.name, d.base_size) for d in graph.dims.values()})
    exp = Experiment(model, inputs)
    axes = [(t.name, len(t.dims) - axis) for t, axis in _operands(model.graph)]
    sums: dict[tuple, list] = {}
    for seed in range(1, DRAWS + 1):
        rec = exp.draw(seed)
        for name, back in axes:
            for layer, x in enumerate(rec[name]):
                z = x.movedim(-back, -1)
                upper = torch.triu_indices(z.shape[-1], z.shape[-1], 1)
                p = z[..., upper[0]] * z[..., upper[1]]
                total = sums.setdefault((name, layer), [0, 0])
                total[0], total[1] = total[0] + p, total[1] + p * p
    t = torch.cat([(s / sq.sqrt()).reshape(-1) for s, sq in sums.values()])
    assert torch.isfinite(t).all(), "a non-finite or constant cell is no evidence of a null"
    return t.abs().max().item(), NormalDist().inv_cdf(1 - LEVEL / (2 * t.numel()))


def _states(graph) -> bool:
    return any(s.name == UNCORRELATED_COORDINATES.name for s in derive_for(graph, ADAM).stated)


def _certified(graph) -> bool:
    facts = measurable.analyse(graph)
    return all(measurable.uncorrelated_along(facts, t, axis) for t, axis in _operands(graph))


def _scores(operand) -> Graph:
    """q . k over r of ``operand(g, x, c, D)`` per side, read by a head."""
    g = Graph()
    vocab, d = g.dim("vocab"), g.dim("d_model", width=1)
    D = {"heads": g.dim("heads", width=1), "r": g.dim("r", base_size=4), "a": g.dim("a", base_size=2)}
    a = g.norm(g.linear(g.input("tokens", vocab), d, "embed"), "ln")
    q, k = operand(g, a, "q", D), operand(g, a, "k", D)
    g.loss(g.linear(g.contract(q, k, over=D["r"], name="scores", scale=None, free_axes=("width",)), vocab, "unembed"))
    return g


def _repeat_rms(g, x, c, D):
    """Each of a map's (heads, a) entries repeated twice along r, RMS-normed over r: identical coordinates."""
    y = g.expand(g.linear(x, (D["heads"], D["a"]), f"W_{c}"), (D["heads"], D["r"]), f"{c}_copy", new=())
    return g.norm(y, f"{c}_n", gain=False, over=(D["r"],))


def _layer_rope(g, x, c, D):
    """A map's rows LayerNorm-ed over r, then rotated: centring correlates the coordinates (-1 / (r - 1))."""
    y = g.norm(g.linear(x, (D["heads"], D["r"]), f"W_{c}"), f"{c}_n", gain=False, over=(D["r"],), kind="layer")
    return g.rope(y, f"{c}_rope", over=D["r"])


def _rms_rope(g, x, c, D):
    """A map's rows RMS-normed over r, then rotated: each coordinate reads a pair of entries, which flips certify."""
    return g.rope(_rms(g, x, c, D), f"{c}_rope", over=D["r"])


def _rms(g, x, c, D):
    """A map's rows RMS-normed over r: zero-mean coordinates, each reading its own entry."""
    return g.norm(g.linear(x, (D["heads"], D["r"]), f"W_{c}"), f"{c}_n", gain=False, over=(D["r"],))


class RolledAttention(nn.Module):
    """Attention whose q and k views add a copy of themselves rolled by one along the head dim."""
    def __init__(self, width: int):
        super().__init__()
        self.heads = width // 4
        self.emb = nn.Embedding(16, width)
        self.q, self.k, self.v = (nn.Linear(width, width, bias=False) for _ in range(3))
        self.out = nn.Linear(width, 16, bias=False)

    def split(self, y):
        y = y.view(*y.shape[:2], self.heads, 4)
        return (y + y.roll(1, -1)).transpose(1, 2)

    def forward(self, idx):
        x = self.emb(idx)
        q, k = self.split(self.q(x)), self.split(self.k(x))
        v = self.v(x).view(*x.shape[:2], self.heads, 4).transpose(1, 2)
        o = ((q @ k.transpose(-2, -1)) * 0.5).softmax(-1) @ v
        return self.out(o.transpose(1, 2).reshape(x.shape))


def _rolled() -> Graph:
    return trace(RolledAttention, lambda model: (torch.randint(0, 16, (2, 3)),), (16, 32), {"idx": "BT"}).graph


CERTIFIED = {"rope": lambda: M.deep_transformer(modern=True), "gqa": lambda: M.deep_transformer(kv_groups=True)}
# each control with the sizes its statistic needs to fire (the traced roll's widths are its own)
CONTROLS = {"repeat-rms": (lambda: _scores(_repeat_rms), SIZES), "layer-rope": (lambda: _scores(_layer_rope), SIZES),
            "roll": (_rolled, {"n16": 64, "n4": 16})}


@pytest.mark.parametrize("name", CERTIFIED)
def test_certified_operands_are_at_their_null(name):
    graph = CERTIFIED[name]()
    assert _certified(graph) and not _states(graph), name
    largest, threshold = _largest_t(graph, SIZES)
    assert largest <= threshold, (name, largest, threshold)


@pytest.mark.parametrize("name", CONTROLS)
def test_correlated_operands_are_stated(name):
    build, sizes = CONTROLS[name]
    graph = build()
    assert not _certified(graph) and _states(graph), name
    largest, threshold = _largest_t(graph, sizes)
    assert largest > threshold, (name, largest, threshold)


@pytest.mark.parametrize(("operand", "stated"), [(_rms_rope, [FINITE_PRODUCT_MOMENTS]), (_rms, []),
                                                 (_layer_rope, [UNCORRELATED_COORDINATES])],
                         ids=["certified-repeated", "zero-mean-unrepeated", "uncertified"])
def test_a_certificate_is_stated_on_finite_moments_only_where_it_discharges_a_repeat_or_shared_mean(operand, stated):
    """`_correlated_operands`: a flip certifying operands that read repeated entries states `FINITE_PRODUCT_MOMENTS`
    in place of `UNCORRELATED_COORDINATES`; certified zero-mean operands reading their own entries need neither."""
    graph = _scores(operand)
    assert _certified(graph) == (operand is not _layer_rope)
    assert [s.name for s in correlated_operands(graph)[1]] == [s.name for s in stated]
