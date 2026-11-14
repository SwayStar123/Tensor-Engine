"""The TP limit of a clamped L2 norm (`F.normalize`) over a fixed head dim, heads growing (`norm._clamp_threshold`):
exact where every particle's leading norm is above the clamp, refused where it may bind."""
import pytest
import torch

from tensor_engine import ADAM, Graph, derive_for, parameterize
from tensor_engine.assumptions import CLAMPED_NORM_LAW
from tensor_engine.tp.program import LimitModel

from .tp_checks import assert_converges, assert_matches, data, limit_vs_finite

BASE = {"in": 16, "heads": 4, "dk": 4, "hv": 16, "out": 8}


def heads_graph(clamp: bool = True, zero_init: bool = False) -> Graph:
    """An L2-normalised projection per head (fixed head dim, growing heads), merged and read out."""
    g = Graph()
    heads, dk, hv = g.dim("heads", width=1), g.dim("dk"), g.dim("hv", width=1)
    h = g.linear(g.input("x", g.dim("in"), encoding="dense"), (heads, dk), "W_q", zero_init=zero_init)
    q = g.norm(h, "q", gain=False, over=(dk,), kind="l2", clamp=clamp)
    g.loss(g.linear(g.reshape(q, (hv,), "merge"), g.dim("out"), "W_out"))
    return g


def limit_model(graph: Graph, base: dict = BASE) -> LimitModel:
    d = derive_for(graph, ADAM)
    return LimitModel(graph, d, parameterize(d, ADAM), ADAM, base, virtual=8, sample=32, seed=0)


def test_clamped_norm_limit_matches_finite_width():
    """Values and gradients (W_q's steps go through the clamped norm's backward) agree with finite width, which
    approaches the limit; the residual law assumption is reported."""
    tokens, targets, inputs = data(positions=4, dense=8)
    cmp = limit_vs_finite(heads_graph(), ADAM, BASE, tokens, targets, 2, inputs=inputs, gradients=True)
    assert_matches(cmp, 8, at_least=10, issues=(CLAMPED_NORM_LAW.statement,))
    assert any(key[1][0] == "grad W_q" for key, *_ in cmp.errors(8))
    assert_converges(cmp)
    assert cmp.issues == [f"q: {CLAMPED_NORM_LAW.statement}"]


def test_the_clamp_and_an_added_eps_have_one_limit():
    """Above the clamp x / max(||x||, eps) is x / ||x||, as x / sqrt(||x||^2 + eps) is to O(eps / ||x||^2): the two
    graphs train to the same limit (values and gradients) at one seed."""
    tokens, targets, inputs = data(positions=4, dense=8)
    clamped, added = (limit_model(heads_graph(clamp)).train(tokens, targets, 2, inputs) for clamp in (True, False))
    for t in range(3):
        for stored in ("values", "grads"):
            if t == 2 and stored == "grads":
                continue
            ours, theirs = getattr(clamped, stored)[t], getattr(added, stored)[t]
            assert ours.keys() == theirs.keys()
            for key, series in ours.items():
                assert series.terms.keys() == theirs[key].terms.keys(), key
                for e, term in series.terms.items():
                    torch.testing.assert_close(term.coef, theirs[key].terms[e].coef, rtol=1e-9, atol=1e-12)


def test_an_exactly_zero_input_refuses():
    """A zero-initialised projection: the clamp binds on every particle (x / eps)."""
    tokens, _, inputs = data(positions=4, dense=8)
    with pytest.raises(NotImplementedError, match="input vanishes with width \\(or is exactly zero\\): the clamp binds"):
        limit_model(heads_graph(zero_init=True)).forward(tokens, inputs=inputs)


def test_a_particle_at_zero_norm_refuses():
    """A zero input position zeroes every head's row there: those particles' leading norm is 0 <= eps."""
    tokens, _, inputs = data(positions=4, dense=8)
    inputs["x"][:, 0] = 0
    with pytest.raises(NotImplementedError, match="a particle's leading norm 0 at or below its eps 1e-12"):
        limit_model(heads_graph()).forward(tokens, inputs=inputs)
    inputs["x"][:, 0] = 1e-30          # nonzero, but its norm still below eps
    with pytest.raises(NotImplementedError, match="at or below its eps"):
        limit_model(heads_graph()).forward(tokens, inputs=inputs)


def test_a_clamped_norm_over_one_entry_refuses():
    """Over one entry the map is sign(x): its derivative's point mass at 0 is invisible to the particles."""
    tokens, _, inputs = data(positions=4, dense=8)
    with pytest.raises(NotImplementedError, match="over one entry \\(sign\\(x\\)\\)"):
        limit_model(heads_graph(), {**BASE, "dk": 1, "hv": 4}).forward(tokens, inputs=inputs)


@pytest.mark.parametrize("seed", [1, 2, 4])
def test_clamped_norm_limit_matches_finite_width_at_other_data_seeds(seed):
    """Review counterexample: the match above holds at data seed 0 only; at these grad W_q (and W_q at seed 1) leave
    the tolerance at ratio 8 (dk = 4: E 1/||x||^4 diverges, the gradient's RMS has a heavy tail)."""
    tokens, targets, inputs = data(positions=4, dense=8, seed=seed)
    cmp = limit_vs_finite(heads_graph(), ADAM, BASE, tokens, targets, 2, inputs=inputs, gradients=True)
    assert_matches(cmp, 8, at_least=10, issues=(CLAMPED_NORM_LAW.statement,))


def test_a_clamped_norm_over_two_entries_refuses():
    """Review counterexample: over dk = 2 the gradient's second moment E 1/||x||^2 diverges (log), so its RMS has no
    limit; the guard passes it and grad W_q misses finite width by 0.18-0.56 at ratio 32 over data seeds 1-4."""
    tokens, _, inputs = data(positions=4, dense=8)
    with pytest.raises(NotImplementedError):
        limit_model(heads_graph(), {**BASE, "dk": 2, "hv": 8}).forward(tokens, inputs=inputs)


def test_a_growing_clamped_norm_with_a_zero_row_refuses():
    """Review counterexample: over a growing dim the clamp is read as 0, but a zero input position makes a row whose
    leading norm is 0: x / max(||x||, eps) is 0 there, the limit is NaN (unrefused, unstated)."""
    g = Graph()
    n = g.dim("hidden", width=1)
    h = g.norm(g.linear(g.input("x", g.dim("in"), encoding="dense"), n, "W_in"), "nrm", gain=False, kind="l2",
               eps=1.0, clamp=True)
    g.loss(g.linear(h, g.dim("out"), "W_out"))
    tokens, _, inputs = data(positions=4, dense=8)
    inputs["x"][:, 0] = 0
    with pytest.raises(NotImplementedError):
        limit_model(g, {"in": 16, "hidden": 16, "out": 8}).forward(tokens, inputs=inputs)
