"""The TP limit of a clamped L2 norm (`F.normalize`) over a fixed head dim, heads growing (`norm._clamp_threshold`):
exact where every particle's leading norm is above the clamp, refused where it may bind; and of any normaliser over a
fixed statistic (`norm._tail_guard`): refused over at most 4 entries, where its gradient's mean square or that mean
square's particle estimate reads a divergent moment of the input's law near 0, and over at most 8 for a step linear in
the gradient on token rows a held-out row can equal."""
import pytest
import torch

from tensor_engine import ADAM, SGD, Graph, derive_for, parameterize
from tensor_engine.assumptions import CLAMPED_NORM_LAW, NORMALISER_TAIL
from tensor_engine.sde import Undetermined
from tensor_engine.tp.kappa import first_steps
from tensor_engine.tp.program import LimitModel

from .test_tp_kappa import PROBE, _model
from .tp_checks import assert_converges, assert_matches, data, limit_vs_finite

BASE = {"in": 16, "heads": 4, "dk": 8, "hv": 32, "out": 8}
STATED = (CLAMPED_NORM_LAW, NORMALISER_TAIL)


def heads_graph(clamp: bool = True, zero_init: bool = False, encoding: str = "dense") -> Graph:
    """An L2-normalised projection per head (fixed head dim, growing heads) of a dense or token input, merged and read
    out."""
    g = Graph()
    heads, dk, hv = g.dim("heads", width=1), g.dim("dk"), g.dim("hv", width=1)
    h = g.linear(g.input("x", g.dim("in"), encoding=encoding), (heads, dk), "W_q", zero_init=zero_init)
    q = g.norm(h, "q", gain=False, over=(dk,), kind="l2", clamp=clamp)
    g.loss(g.linear(g.reshape(q, (hv,), "merge"), g.dim("out"), "W_out"))
    return g


def limit_model(graph: Graph, base: dict = BASE, optimizer=ADAM) -> LimitModel:
    d = derive_for(graph, optimizer)
    return LimitModel(graph, d, parameterize(d, optimizer), optimizer, base, virtual=8, sample=32, seed=0)


def test_clamped_norm_limit_matches_finite_width():
    """Values and gradients (W_q's steps go through the clamped norm's backward) agree with finite width, which
    approaches the limit, at the data seeds the review found dk = 4 failing at; grad W_q is compared wherever its lower
    orders have converged at ratio 8 (seeds 1, 2); the residual assumptions are reported."""
    compared = []
    for seed in (0, 1, 2, 4):
        tokens, targets, inputs = data(positions=4, dense=8, seed=seed)
        cmp = limit_vs_finite(heads_graph(), ADAM, BASE, tokens, targets, 2, inputs=inputs, gradients=True)
        assert_matches(cmp, 8, at_least=10, stated=STATED)
        assert_converges(cmp)
        assert cmp.stated == [("q", s) for s in STATED]
        compared += [seed for key, *_ in cmp.errors(8) if key[1][0] == "grad W_q"]
    assert set(compared) == {1, 2}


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
    with pytest.raises(NotImplementedError, match="a particle's leading norm 0 at or below its clamp 1e-12"):
        limit_model(heads_graph()).forward(tokens, inputs=inputs)
    inputs["x"][:, 0] = 1e-30          # nonzero, but its norm still below eps
    with pytest.raises(NotImplementedError, match="at or below its clamp 1e-12"):
        limit_model(heads_graph()).forward(tokens, inputs=inputs)


@pytest.mark.parametrize("clamp", [True, False])
@pytest.mark.parametrize("dk", [1, 2, 4])
def test_a_normaliser_over_at_most_four_entries_refuses(dk, clamp):
    """Over dk <= 4 entries (the review's counterexamples: dk = 2's gradient RMS has no limit, dk = 4's misses finite
    width at data seeds 1, 2, 4), clamped or with eps added: the same tail, so the gradient through q is refused (its
    forward stands)."""
    tokens, _, inputs = data(positions=4, dense=8)
    model = limit_model(heads_graph(clamp), {**BASE, "dk": dk, "hv": 4 * dk})
    model.forward(tokens, inputs=inputs)
    (why, params), = model.backward_refused["q"].items()
    assert why.startswith(f"q@0: its input W_q: it vanishes with order {dk}:") and params is None


CASES = [(6, "one_hot", ADAM, False), (6, "one_hot", SGD, True), (8, "one_hot", SGD, True), (9, "one_hot", SGD, False),
         (6, "dense", SGD, False)]


@pytest.mark.parametrize("dk, encoding, optimizer, refused", CASES)
def test_a_gradient_scaled_step_on_coincident_token_rows_needs_order_above_eight(dk, encoding, optimizer, refused):
    """Order dk in (4, 8]: Adam's scale-invariant step is stated only; SGD's on token rows (a held-out row equals a
    step row with positive probability) moves that row by ~ ||x||^-1, so W_q is refused for it; order 9 is stated
    under SGD too, and dense rows (a continuous law: no coincidence) are the control that the coincidence decides."""
    tokens, _, inputs = data(positions=4, dense=8 if encoding == "dense" else None)
    model = limit_model(heads_graph(encoding=encoding), {**BASE, "dk": dk, "hv": 4 * dk}, optimizer)
    model.forward(tokens, inputs=inputs)
    assert ("q", NORMALISER_TAIL) in model.stated
    if not refused:
        assert model.backward_refused == {}
        return
    (why, params), = model.backward_refused["q"].items()
    assert why.startswith(f"q@0: its input W_q: it vanishes with order {dk}: a step not scale-invariant in the "
                          "gradient (W_q) on a step row equal to a held-out one") and "below order 9" in why
    assert params == {"W_q"}


def test_kappa_refuses_the_gradient_scaled_group_for_that_reason():
    """`tp.kappa` reads the scoped refusal: SGD's W_q at order 6 on token rows is undetermined with the reason."""
    found = first_steps(_model(heads_graph(encoding="one_hot"), SGD, {**BASE, "dk": 6, "hv": 24}), SGD, **PROBE,
                        replicas=2, virtual=8, groups={"W_q"})
    assert isinstance(found["W_q"], Undetermined) and found["W_q"].reason.startswith(
        "its gradient flows back through what the limit refuses: q@0: its input W_q: it vanishes with order 6: a step "
        "not scale-invariant in the gradient (W_q)"), found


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
    with pytest.raises(NotImplementedError, match="leading norm 0 at or below its clamp 0 at this order"):
        limit_model(g, {"in": 16, "hidden": 16, "out": 8}).forward(tokens, inputs=inputs)
