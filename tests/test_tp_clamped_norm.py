"""The TP limit of a clamped L2 norm (`F.normalize`) over a fixed head dim, heads growing (`norm._clamped_l2`): x / eps
on the rows the clamp binds, x / ||x|| on the rest, each exact; and of any normaliser over a fixed statistic
(`norm._tail_guard`): refused over at most 4 entries, where its gradient's mean square or that mean square's particle
estimate reads a divergent moment of the input's law near 0, and a step linear in the gradient's update over at most
8 on token rows a held-out row can equal."""
from fractions import Fraction
from types import SimpleNamespace

import pytest
import torch

from tensor_engine import ADAM, SGD, Graph, Mono, derive_for, parameterize
from tensor_engine.assumptions import NORMALISER_TAIL
from tensor_engine.graph import Dim, Reduction
from tensor_engine.primitives.norm import _outgrows
from tensor_engine.sde import Undetermined
from tensor_engine.tp.kappa import first_steps
from tensor_engine.tp.program import LimitModel
from tensor_engine.tp.select import UNTRACKED
from tensor_engine.tp.series import Floor, Series, Term

from .test_tp_kappa import PROBE, _model
from .tp_checks import assert_converges, assert_matches, data, limit_vs_finite

BASE = {"in": 16, "heads": 4, "dk": 8, "hv": 32, "out": 8}
STATED = (NORMALISER_TAIL,)


def heads_graph(clamp: bool = True, zero_init: bool = False, gain: bool = False, encoding: str = "dense") -> Graph:
    """An L2-normalised projection per head (fixed head dim, growing heads) of a dense or token input, merged and read
    out."""
    g = Graph()
    heads, dk, hv = g.dim("heads", width=1), g.dim("dk"), g.dim("hv", width=1)
    h = g.linear(g.input("x", g.dim("in"), encoding=encoding), (heads, dk), "W_q", zero_init=zero_init)
    q = g.norm(h, "q", gain=gain, over=(dk,), kind="l2", clamp=clamp)
    g.loss(g.linear(g.reshape(q, (hv,), "merge"), g.dim("out"), "W_out"))
    return g


def limit_model(graph: Graph, base: dict = BASE, optimizer=ADAM) -> LimitModel:
    d = derive_for(graph, optimizer)
    return LimitModel(graph, d, parameterize(d, optimizer), optimizer, base, virtual=8, sample=32, seed=0)


def test_clamped_norm_limit_matches_finite_width():
    """Values and gradients (W_q's steps go through the clamped norm's backward) agree with finite width, which
    approaches the limit, at the data seeds the review found dk = 4 failing at and seed 3; grad W_q is compared wherever
    its lower orders have converged at ratio 8 (seeds 1, 2, 3 under `LimitModel.stream`'s draws); the residual assumptions are reported. After the step the clamp's
    branch reads the updated W_q's sampled coefficients, whose noise is untracked: that decision alone is refused."""
    compared = []
    for seed in (0, 1, 2, 3, 4):
        tokens, targets, inputs = data(positions=4, dense=8, seed=seed)
        cmp = limit_vs_finite(heads_graph(), ADAM, BASE, tokens, targets, 2, inputs=inputs, gradients=True)
        assert_matches(cmp, 8, at_least=8, stated=STATED, refusals=(UNTRACKED,))
        assert cmp.refusals == [f"q@0: {UNTRACKED} W_q__0 (updated)"]
        assert_converges(cmp)
        assert cmp.stated == [("q", s) for s in STATED]
        compared += [seed for key, *_ in cmp.errors(8) if key[1][0] == "grad W_q"]
    assert set(compared) == {1, 2, 3}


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


def test_an_exactly_zero_input_is_clamped_and_a_step_moving_it_refuses():
    """A zero-initialised projection: the clamp binds on every particle, x / eps = 0 exactly (no refusal at init); its
    norm is eps-dominated at init (R2), so the step that moves it is refused."""
    tokens, targets, inputs = data(positions=4, dense=8)
    model = limit_model(heads_graph(zero_init=True))
    q = model.forward(tokens, inputs=inputs)[("q", 0)]
    assert q.value.is_zero and not q.value.undetermined and model.refusals == []
    model = limit_model(heads_graph(zero_init=True))
    trace = model.train(tokens, targets, 1, inputs=inputs)
    moved = [m for m in trace.refusals if m.startswith("q@0: its norm is eps-dominated at init")]
    assert moved and moved[0].endswith("and the step moves it")
    assert ("value", 0, ("q", 0)) not in trace.refused and set(moved) <= trace.refused[("value", 1, ("q", 0))]


def test_a_row_at_zero_norm_is_clamped_exactly():
    """A zero input position zeroes every head's row there (and a 1e-30 one leaves it below eps): those rows read
    x / eps, the executed `F.normalize`'s value, unrefused."""
    tokens, _, inputs = data(positions=4, dense=8)
    for scale in (0.0, 1e-30):
        inputs["x"][:, 0] = scale
        model = limit_model(heads_graph())
        values = model.forward(tokens, inputs=inputs)
        x, q = values[("W_q", 0)].value, values[("q", 0)].value
        assert model.refusals == [] and q.lead == x.lead == 0
        rows = x.terms[0].coef[:, 0]
        torch.testing.assert_close(q.terms[0].coef[:, 0], rows / 1e-12, rtol=1e-12, atol=0.0)


@pytest.mark.parametrize("clamp", [True, False])
@pytest.mark.parametrize("dk", [1, 2, 4])
def test_a_normaliser_over_at_most_four_entries_refuses(dk, clamp):
    """Over dk <= 4 entries (the review's counterexamples: dk = 2's gradient RMS has no limit, dk = 4's misses finite
    width at data seeds 1, 2, 4), clamped or with eps added: the same tail, so the gradient through q is refused (its
    forward stands)."""
    tokens, _, inputs = data(positions=4, dense=8)
    model = limit_model(heads_graph(clamp), {**BASE, "dk": dk, "hv": 4 * dk})
    model.forward(tokens, inputs=inputs)
    (refused,) = model.values[("q", 0)].grad_refused
    assert refused.startswith(f"q@0: its input W_q: it vanishes with order {dk}:")


CASES = [(6, "one_hot", ADAM, False), (6, "one_hot", SGD, True), (8, "one_hot", SGD, True), (9, "one_hot", SGD, False),
         (6, "dense", SGD, False)]


@pytest.mark.parametrize("dk, encoding, optimizer, refused", CASES)
def test_a_gradient_scaled_step_on_coincident_token_rows_needs_order_above_eight(dk, encoding, optimizer, refused):
    """Order dk in (4, 8]: Adam's scale-invariant step is stated only; SGD's on token rows (a held-out row equals a
    step row with positive probability) moves that row by ~ ||x||^-1, so W_q's update is refused (its gradient is
    not); order 9 is stated under SGD too, and dense rows (a continuous law: no coincidence) are the control that the
    coincidence decides."""
    tokens, targets, inputs = data(positions=4, vocab=8, dense=8 if encoding == "dense" else None)
    model = limit_model(heads_graph(encoding=encoding), {**BASE, "dk": dk, "hv": 4 * dk}, optimizer)
    model.train(tokens, targets, 1, inputs=inputs)
    assert ("q", NORMALISER_TAIL) in model.stated
    assert model.values[("q", 0)].grad_refused == frozenset()
    found = model.params["W_q__0"].refused
    if not refused:
        assert found == frozenset()
        return
    (why,) = found
    assert why.startswith(f"q@0: its input W_q: it vanishes with order {dk}: a step not scale-invariant in the "
                          "gradient (W_q) on a step row equal to a held-out one") and "at order 8 or below" in why


def test_kappa_refuses_the_gradient_scaled_group_for_that_reason():
    """`tp.kappa` reads the scoped refusal: SGD's W_q at order 6 on token rows is undetermined with the reason."""
    found = first_steps(_model(heads_graph(encoding="one_hot"), SGD, {**BASE, "dk": 6, "hv": 24}), SGD, **PROBE,
                        replicas=2, virtual=8, groups={"W_q"})
    assert isinstance(found["W_q"], Undetermined) and (
        "read what the limit refuses: q@0: its input W_q: it vanishes with order 6: a step not scale-invariant in the "
        "gradient (W_q)") in found["W_q"].reason, found


def test_the_refused_gradient_through_a_normaliser_leaves_its_gain():
    """Over 4 entries with a gain: W_q's update reads the tail refusal (its gradient crosses the normalisation); the
    gain's, g times the normalised x, does not."""
    tokens, targets, inputs = data(positions=4, dense=8)
    model = limit_model(heads_graph(gain=True), {**BASE, "dk": 4, "hv": 16})
    model.train(tokens, targets, 1, inputs=inputs)
    assert [why.split(":")[0] for why in model.params["W_q__0"].refused] == ["q@0"]
    assert model.params["q__0"].refused == frozenset()


def test_a_growing_clamped_norm_with_a_zero_row_is_clamped():
    """Review counterexample: over a growing dim the clamp is read as 0, but a zero input position makes a row whose
    norm is 0 at every order: the clamp binds there and its output is 0 (`F.normalize`'s), not NaN, unrefused."""
    g = Graph()
    n = g.dim("hidden", width=1)
    h = g.norm(g.linear(g.input("x", g.dim("in"), encoding="dense"), n, "W_in"), "nrm", gain=False, kind="l2",
               eps=1.0, clamp=True)
    g.loss(g.linear(h, g.dim("out"), "W_out"))
    tokens, _, inputs = data(positions=4, dense=8)
    inputs["x"][:, 0] = 0
    model = limit_model(g, {"in": 16, "hidden": 16, "out": 8})
    out = model.forward(tokens, inputs=inputs)[("nrm", 0)].value
    assert model.refusals == []
    assert all(bool(t.coef.isfinite().all()) and not bool(t.coef[:, 0].any()) for t in out.terms.values())


def test_a_clamps_eps_dominated_rows_outgrow_eps_only_where_nonzero_at_a_growing_order():
    """An l2 clamp over a growing dim (power 1): a row whose statistic grows (nonzero at order 0, or at -1/4 below the
    lead: r^(1/2)), or that a floor at a growing order may reach, outgrows eps; a zero row, or one nonzero only at
    order -1 (r^-1), stays clamped (`_outgrows` reads the rows `_degenerate` marks eps-dominated)."""
    op = SimpleNamespace(attrs={"norm_kind": "l2", "clamp": True, "over": Reduction((Dim("d", Mono.of()),))})

    def coef(row):
        c = torch.zeros(4, 2, dtype=torch.float64)
        c[row, 0] = 1e-3
        return c
    x = Series({Fraction(0): Term(coef(0), {}), Fraction(-1, 4): Term(coef(1), {}), Fraction(-1): Term(coef(2), {})})

    def outgrows(series, *rows):
        mask = torch.zeros(4, 2, dtype=torch.bool)
        mask[list(rows)] = True
        return _outgrows(op, series, (4, 2), 1.0, 1, mask)
    assert outgrows(x, 0) and outgrows(x, 1)
    assert not outgrows(x, 2) and not outgrows(x, 3) and not outgrows(x, 2, 3)
    support = torch.zeros(4, 1, dtype=torch.bool)
    support[3] = True
    for order, reached in ((Fraction(-1, 4), True), (Fraction(-1), False)):
        assert outgrows(Series(x.terms, Floor(order, support=support)), 3) == reached
        assert outgrows(Series(x.terms, Floor(order)), 2) == reached
    assert not outgrows(Series(x.terms, Floor(Fraction(-1, 4), support=support)), 2)
