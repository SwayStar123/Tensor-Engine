"""A coordinate permutation inside a regrouped grid (`measurable._carry`): x = W h (rows H, 4 fixed features R),
regrouped u = (H, A, B), a = u regrouped back to (H, R), b = u's (A, B) transposed then regrouped to (H, R);
y = a + b is (2x0, x1 + x2, x1 + x2, 2x3) per row, so q . k over R of two such operands (independent maps) has second
moment 48 vq vk, not the diagonal-only 40 vq vk. Executed through the shipped ops (`GraphModel`)."""
import pytest
import torch

from tensor_engine import ADAM, Graph, measurable
from tensor_engine.provenance import UNCORRELATED_COORDINATES
from tensor_engine.solve import derive_for
from tests.test_measurable import Experiment, build, check_grids, make_case

HEADS, DRAWS = 2048, 8
SIZES = {"vocab": 8, "d_model": 16, "heads": HEADS, "a": 2, "b": 2, "r": 4}
SE = 5      # a t of mean / standard error over independent rows (CLT): |t| > 5 has probability ~6e-7 under its null


def _permuted(second: str, add: bool = True) -> Graph:
    """q . k over R of ``op(c)`` per operand: a + b, or b alone (``add`` False). ``second``: "transpose" (the
    counterexample), "same" (b = a) or "inverse" (transposed and back)."""
    g = Graph()
    vocab, d, heads = g.dim("vocab"), g.dim("d_model", width=1), g.dim("heads", width=1)
    A, B, R = g.dim("a", base_size=2), g.dim("b", base_size=2), g.dim("r", base_size=4)
    h = g.norm(g.linear(g.input("tokens", vocab), d, "embed"), "ln")

    def op(c):
        u = g.reshape(g.linear(h, (heads, R), f"W_{c}"), (heads, A, B), f"{c}_u")
        a = g.reshape(u, (heads, R), f"{c}_a")
        if second == "same":
            b = a
        else:
            v = g.reshape(u, (heads, B, A), f"{c}_v", order=(0, 1, 2, 4, 3))
            v = g.reshape(v, (heads, A, B), f"{c}_w", order=(0, 1, 2, 4, 3)) if second == "inverse" else v
            b = g.reshape(v, (heads, R), f"{c}_b")
        return g.add(a, b, f"{c}_y") if add else b
    scores = g.contract(op("q"), op("k"), over=R, name="scores", scale=None, free_axes=("width",))
    g.loss(g.linear(scores, vocab, "unembed"))
    return g


def _states(graph) -> bool:
    return any(s.name == UNCORRELATED_COORDINATES.name for s in derive_for(graph, ADAM).stated)


def _excess(graph) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Per independent row (heads times init draws, position 1, data fixed): the operand y, s^2 (s = q . k over R) and
    the diagonal-only reading d = sum_r q_r^2 k_r^2 (E d = sum_r E q_r^2 E k_r^2: q, k independent)."""
    model, inputs = build(graph, SIZES, batch=1, seq=2)
    exp = Experiment(model, inputs)
    q, k = (torch.cat([exp.draw(seed)[n][0][0, 1] for seed in range(1, DRAWS + 1)]) for n in ("q_y", "k_y"))
    return q, (q * k).sum(-1) ** 2, (q * q * k * k).sum(-1)


def _t(z: torch.Tensor) -> float:
    return (z.mean() / (z.std() / z.numel() ** 0.5)).item()


def test_a_transposed_regroup_added_to_its_untransposed_twin_is_stated():
    """The engine states `UNCORRELATED_COORDINATES`; executed, y's coordinates 1 and 2 are identical and E s^2 is
    48/40 of the diagonal-only reading (s^2 - 1.2 d at its null, s^2 - d more than `SE` errors above it)."""
    graph = _permuted("transpose")
    assert _states(graph)
    y, s2, d = _excess(graph)
    assert torch.equal(y[:, 1], y[:, 2]) and not torch.equal(y[:, 0], y[:, 3])
    print(f"transpose: E s^2 / E d = {(s2.mean() / d.mean()).item():.4f} (48/40 = 1.2) over {s2.numel()} rows")
    assert abs(_t(s2 - 1.2 * d)) <= SE and _t(s2 - d) > SE


@pytest.mark.parametrize("second", ["same", "inverse"])
def test_an_unpermuted_twin_is_certified_and_diagonal(second):
    """b = a, or b transposed and transposed back: both terms carry the same regrouped grid along R, so the engine
    certifies y along R (no `UNCORRELATED_COORDINATES`), and E s^2 is the diagonal-only reading."""
    graph = _permuted(second)
    facts = measurable.analyse(graph)
    assert measurable.uncorrelated_along(facts, graph.tensors["q_y"], 1)
    assert not _states(graph)
    _, s2, d = _excess(graph)
    print(f"{second}: E s^2 / E d = {(s2.mean() / d.mean()).item():.4f} over {s2.numel()} rows")
    assert abs(_t(s2 - d)) <= SE


def test_grid_check_executes_the_transposed_branch():
    """`check_grids` on branch b alone (no sum) negates every slice of the fixed R: the transposed view's grid (unravel
    order (B, A)) negates the executed entries, and b's regroup of it drops the grid."""
    case = make_case("transposed", _permuted("transpose", add=False), dict(SIZES, heads=4))
    grids = case[2].grids
    assert ((2, 1), ("out_dims", 1)) in {(axes, pair) for axes, pair, _, _ in grids["q_v"]["W_q"]}
    assert not any(pair == ("out_dims", 1) for _, pair, _, _ in grids["q_b"]["W_q"])
    found = check_grids(case)
    print(f"grids transposed: {dict(found)}")
    assert found["multi"] and found["regrouped"]
