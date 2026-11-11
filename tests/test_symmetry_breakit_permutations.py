"""Adversarial probes of `UNCORRELATED_COORDINATES` (a contraction reading its operand's coordinates along a fixed dim
as uncorrelated) on axis permutations: transposes before and after regroups, sums of permuted branches, norms, copies, a
depth stack and a traced torch module's roll, all executed through the shipped ops (`GraphModel`).

Statistic (as `test_symmetry_breakit_chains`): per cell (position 1, a coordinate of the other free axes, a pair i < j
along the contracted axis) the raw cross moment E[z_i z_j | data] over independent units (init draws times heads, each
head its own rows of the map); t = mean / standard error is N(0, 1) under the null, thresholded by Bonferroni over the
cells at family level 1e-3. Identical coordinates are checked bit for bit.

Counterexamples (correlated, even identical coordinates, yet nothing stated) are strict xfails of "the engine states
it"; their measured correlation is pinned by a passing test, so an xfail cannot hide a broken probe."""
import itertools
from statistics import NormalDist

import pytest
import torch
from torch import nn

from tensor_engine import ADAM, Graph, measurable
from tensor_engine.exponents import Mono
from tensor_engine.frontend import trace
from tensor_engine.provenance import UNCORRELATED_COORDINATES
from tensor_engine.solve import derive_for
from tests.test_measurable import Experiment, build

HEADS, DRAWS, LEVEL = 256, 16, 1e-3
SIZES = {"vocab": 8, "d_model": 16, "heads": HEADS, "a": 2, "b": 2, "r": 4, "x": 3, "y": 4, "z": 2, "t": 24}


def _swap(g, t, dims, name, order):
    """``t``'s feature axes in ``order`` (batch and position kept)."""
    return g.reshape(t, dims, name, order=(0, 1, *[k + 2 for k in order]))


def _scores(operand, over: str = "r", stream: bool = False) -> Graph:
    """q . k over ``over`` of ``operand(g, x, c, D)`` per side; ``stream``: inside one repeated residual block."""
    g = Graph()
    vocab, d = g.dim("vocab"), g.dim("d_model", width=1)
    D = {"heads": g.dim("heads", width=1), **{n: g.dim(n, base_size=SIZES[n]) for n in "abrxyzt"}}
    x = g.linear(g.input("tokens", vocab), d, "embed")
    h = g.stream(x, "stream", depth=Mono.of(depth=1)) if stream else x
    a = g.norm(h, "ln")
    q, k = operand(g, a, "q", D), operand(g, a, "k", D)
    scores = g.contract(q, k, over=D[over], name="scores", scale=None, free_axes=("width",))
    if stream:
        o = g.attend(g.softmax(scores, "probs"), g.linear(a, (D["heads"], D["r"]), "W_v"), "attn")
        h = g.residual(h, g.linear(g.reshape(o, (d,), "merge"), d, "W_o"), "res")
        g.loss(g.linear(g.norm(h, "ln_f"), vocab, "unembed"))
    else:
        g.loss(g.linear(scores, vocab, "unembed"))
    return g


def _states(graph) -> bool:
    return any(s.name == UNCORRELATED_COORDINATES.name for s in derive_for(graph, ADAM).stated)


def _measured(graph, operand: str, sizes: dict) -> tuple[float, float, list]:
    """(largest |t| of the operand's cross moments along its last axis, the Bonferroni threshold, the pairs of
    coordinates equal bit for bit in every unit); heads are the operand's first axis."""
    model, inputs = build(graph, sizes, batch=1, seq=2)
    exp = Experiment(model, inputs)
    x = torch.cat([exp.draw(seed)[operand][0][0, 1] for seed in range(1, DRAWS + 1)])
    x = x.reshape(x.shape[0], -1, x.shape[-1])
    n = x.shape[-1]
    upper = torch.triu_indices(n, n, 1)
    p = x[..., upper[0]] * x[..., upper[1]]
    t = p.mean(0).abs() / (p.std(0) / p.shape[0] ** 0.5).clamp_min(1e-300)
    same = [(i, j) for i, j in itertools.combinations(range(n), 2) if torch.equal(x[..., i], x[..., j])]
    return t.max().item(), NormalDist().inv_cdf(1 - LEVEL / (2 * t.numel())), same


# ----- operands -------------------------------------------------------------------------------------------------------
def _square_swap(source: str):
    """u = W h viewed as (heads, a, a) (``source`` "flat": rows (heads, r) regrouped; "param": W's own two a axes);
    y = u + u with its two a axes swapped, regrouped to (heads, r): (2u00, u01 + u10, u10 + u01, 2u11)."""
    def operand(g, x, c, D):
        H, A, R = D["heads"], D["a"], D["r"]
        u = (g.reshape(g.linear(x, (H, R), f"W_{c}"), (H, A, A), f"{c}_u") if source == "flat"
             else g.linear(x, (H, A, A), f"W_{c}"))
        return g.reshape(g.add(u, _swap(g, u, (H, A, A), f"{c}_t", (0, 2, 1)), f"{c}_y"), (H, R), f"{c}_op")
    return operand


def _twin_sum(norm: str | None = None, copy: bool = False):
    """The review counterexample with its untransposed branch read through a transpose and back (the same values):
    (2x0, x1 + x2, x1 + x2, 2x3), then ``norm`` over r (rms, l2) or, ``copy``, a view whose two halves repeat."""
    def operand(g, x, c, D):
        H, A, B, R = D["heads"], D["a"], D["b"], D["r"]
        u = g.reshape(g.linear(x, (H, R), f"W_{c}"), (H, A, B), f"{c}_u")
        same = _swap(g, _swap(g, u, (H, B, A), f"{c}_t1", (0, 2, 1)), (H, A, B), f"{c}_t2", (0, 2, 1))
        y = g.add(g.reshape(same, (H, R), f"{c}_a"),
                  g.reshape(_swap(g, u, (H, B, A), f"{c}_v", (0, 2, 1)), (H, R), f"{c}_b"), f"{c}_y")
        if norm:
            y = g.norm(y, f"{c}_n", gain=False, over=(R,), kind=norm, clamp=norm == "l2")
        return g.scale(y, Mono(), f"{c}_op")
    return operand


def _repeat_norm(g, x, c, D):
    """Each of a map's (heads, a) entries repeated twice along r (`repeat_interleave`), rms-normed over r."""
    H, A, R = D["heads"], D["a"], D["r"]
    y = g.expand(g.linear(x, (H, A), f"W_{c}"), (H, R), f"{c}_copy", new=())
    return g.scale(g.norm(y, f"{c}_n", gain=False, over=(R,)), Mono(), f"{c}_op")


def _split_order(order: tuple, add: bool):
    """Rows (heads, t) split into (x, y, z), axes in ``order``, regrouped to t; ``add``: plus the unpermuted rows."""
    def operand(g, x, c, D):
        H, T = D["heads"], D["t"]
        dims = (D["x"], D["y"], D["z"])
        u = g.reshape(g.linear(x, (H, T), f"W_{c}"), (H, *dims), f"{c}_u")
        y = g.reshape(_swap(g, u, (H, *[dims[k] for k in order]), f"{c}_p", (0, *[k + 1 for k in order])), (H, T),
                      f"{c}_b")
        return g.scale(g.add(g.reshape(u, (H, T), f"{c}_a"), y, f"{c}_y") if add else y, Mono(), f"{c}_op")
    return operand


def _branches(kinds: tuple, norm: bool = False):
    """A sum of rows (heads, a, b) read as: "id" regrouped to r, "rt" transposed and back, "tr" transposed then
    regrouped (the review's b); ``norm``: rms over r after."""
    def operand(g, x, c, D):
        H, A, B, R = D["heads"], D["a"], D["b"], D["r"]
        u = g.reshape(g.linear(x, (H, R), f"W_{c}"), (H, A, B), f"{c}_u")
        read = {"id": lambda i: u,
                "rt": lambda i: _swap(g, _swap(g, u, (H, B, A), f"{c}_r{i}", (0, 2, 1)), (H, A, B), f"{c}_s{i}",
                                      (0, 2, 1)),
                "tr": lambda i: _swap(g, u, (H, B, A), f"{c}_v{i}", (0, 2, 1))}
        y = None
        for i, kind in enumerate(kinds):
            term = g.reshape(read[kind](i), (H, R), f"{c}_m{i}")
            y = term if y is None else g.add(y, term, f"{c}_y{i}")
        y = g.norm(y, f"{c}_n", gain=False, over=(R,)) if norm else y
        return g.scale(y, Mono(), f"{c}_op")
    return operand


# ----- a traced torch module ------------------------------------------------------------------------------------------
HEAD_DIM, VOCAB = 4, 16


class RolledAttention(nn.Module):
    """Attention whose q and k views add a copy of themselves rolled by one along head_dim (``roll``)."""
    def __init__(self, width: int, roll: bool):
        super().__init__()
        self.heads, self.roll = width // HEAD_DIM, roll
        self.emb = nn.Embedding(VOCAB, width)
        self.q, self.k, self.v = (nn.Linear(width, width, bias=False) for _ in range(3))
        self.out = nn.Linear(width, VOCAB, bias=False)

    def split(self, y):
        B, T, _ = y.shape
        y = y.view(B, T, self.heads, HEAD_DIM)
        return (y + y.roll(1, -1) if self.roll else y).transpose(1, 2)

    def forward(self, idx):
        x = self.emb(idx)
        B, T, D = x.shape
        q, k = self.split(self.q(x)), self.split(self.k(x))
        v = self.v(x).view(B, T, self.heads, HEAD_DIM).transpose(1, 2)
        o = ((q @ k.transpose(-2, -1)) * HEAD_DIM ** -0.5).softmax(-1) @ v
        return self.out(o.transpose(1, 2).reshape(B, T, D))


def _rolled(roll: bool) -> Graph:
    traced = trace(lambda width: RolledAttention(width, roll), lambda model: (torch.randint(0, VOCAB, (2, 3)),),
                   (16, 32), {"idx": "BT"})
    return traced.graph


def _traced_sizes(graph) -> dict:
    """Heads at ``HEADS`` (d_model = heads * head_dim), every other dim at its base."""
    sizes = {"n16": HEADS * HEAD_DIM, "n4": HEADS}
    return {d.name: sizes.get(d.name, d.base_size) for d in graph.dims.values()}


def _contract_operand(graph) -> str:
    return next(op for op in graph.ops if op.kind == "contract").inputs[0].name


# ----- counterexamples ------------------------------------------------------------------------------------------------
def _case(name: str) -> tuple[Graph, str, dict]:
    """(graph, the contraction's query operand, executed sizes)."""
    if name == "roll":
        graph = _rolled(True)
        return graph, _contract_operand(graph), _traced_sizes(graph)
    graph = {"square-flat": lambda: _scores(_square_swap("flat")),
             "square-param": lambda: _scores(_square_swap("param")),
             "twin-rms": lambda: _scores(_twin_sum("rms")),
             "twin-l2": lambda: _scores(_twin_sum("l2")),
             "twin-rms-depth": lambda: _scores(_twin_sum("rms"), stream=True),
             "repeat-rms": lambda: _scores(_repeat_norm)}[name]()
    sizes = dict(SIZES, d_model=HEADS * SIZES["r"]) if name.endswith("depth") else SIZES
    return graph, "q_op", sizes


IDENTICAL = {"square-flat": [(1, 2)], "square-param": [(1, 2)], "twin-rms": [(1, 2)], "twin-l2": [(1, 2)],
             "twin-rms-depth": [(1, 2)], "repeat-rms": [(0, 1), (2, 3)], "roll": []}
ROOT = {
    "square-flat": "reshape.py:326 Reshape.lineage hands an axis order on unchanged when y.dims == x.dims, so a swap "
                   "of two axes of one dim reads as the identity (no repeated source); measurable rightly refuses",
    "square-param": "reshape.py:326 (as square-flat): W's own (a, a) axes swapped and added read as the same "
                    "coordinates",
    "twin-rms": "norm.py:245 couples a fixed-group norm's input pieces as 'scaled', and lineage.py:176 skips scaled "
                "spread pieces, so the sum's permuted (spread) reads stop counting as repeated",
    "twin-l2": "norm.py:245 / lineage.py:176 (as twin-rms)",
    "twin-rms-depth": "norm.py:245 / lineage.py:176 (as twin-rms), inside a repeated block",
    "repeat-rms": "norm.py:245 / lineage.py:176: a repeat's spread copies, rms-normed, read as uncorrelated",
    "roll": "spatial_transform.py:58 carries its input, so base.py:784 `lineage.onto` keeps a feature roll's "
            "coordinates in place: y + roll(y) reads as one source at the same coordinates",
}


@pytest.mark.parametrize("name", list(ROOT))
def test_counterexample_is_correlated_when_executed(name):
    """Each counterexample's operand is measurably correlated along the contracted axis (and has the listed bitwise
    identical coordinates), and `measurable` does not certify that axis."""
    graph, operand, sizes = _case(name)
    t = graph.tensors[operand]
    assert not measurable.uncorrelated_along(measurable.analyse(graph), t, len(t.dims) - 1)
    largest, threshold, same = _measured(graph, operand, sizes)
    print(f"{name}: max |t| {largest:.1f} (threshold {threshold:.2f}), identical {same}")
    assert largest > threshold and same == IDENTICAL[name]


@pytest.mark.parametrize("name", [pytest.param(n, marks=pytest.mark.xfail(strict=True, reason=why))
                                  for n, why in ROOT.items()])
def test_counterexample_is_stated(name):
    """The engine must state `UNCORRELATED_COORDINATES` for a correlated operand it does not certify."""
    assert _states(_case(name)[0])


# ----- pinned passing probes ------------------------------------------------------------------------------------------
@pytest.mark.parametrize("order", list(itertools.permutations(range(3))), ids=str)
def test_split_order_summed_with_the_rows_is_certified_only_unpermuted(order):
    """Rows split into (x, y, z), axes in ``order``, regrouped back and added to the rows: certified (and measured at
    the null) for the identity order only; every other order is stated and measured correlated."""
    graph = _scores(_split_order(order, add=True), over="t")
    largest, threshold, _ = _measured(graph, "q_op", SIZES)
    identity = order == (0, 1, 2)
    assert _states(graph) != identity
    assert (largest <= threshold) == identity


@pytest.mark.parametrize("kinds", [("id", "rt", "rt"), ("rt", "tr", "rt")], ids="+".join)
def test_three_branch_sums(kinds):
    """id + rt + rt (one coordinate map) is certified and at its null; a transposed regroup among them is stated."""
    graph = _scores(_branches(kinds))
    largest, threshold, _ = _measured(graph, "q_op", SIZES)
    certified = "tr" not in kinds
    assert _states(graph) != certified and (largest <= threshold) == certified


def test_one_coordinate_map_then_rms_is_certified_and_at_its_null():
    """id + rt (equal grids) rms-normed over r: certified through the norm, and executed at the null."""
    graph = _scores(_branches(("id", "rt"), norm=True))
    largest, threshold, _ = _measured(graph, "q_op", SIZES)
    assert not _states(graph) and largest <= threshold


def test_unrolled_traced_attention_is_certified():
    """The traced module without the roll: its views certify head_dim (`UNCORRELATED_COORDINATES` not stated), and the
    executed operand is at its null."""
    graph = _rolled(False)
    operand = _contract_operand(graph)
    largest, threshold, _ = _measured(graph, operand, _traced_sizes(graph))
    assert not _states(graph) and largest <= threshold
