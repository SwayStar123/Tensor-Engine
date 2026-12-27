"""The TP limit of a clamped L2 norm (`F.normalize`) over a fixed head dim, heads growing (`norm._clamped_l2`): x / eps
on the rows the clamp binds, x / ||x|| on the rest, each exact; its branch decided on untracked particle noise under
`CLAMP_BRANCH_PARTICLES` (eps > 0), refused at eps = 0; and of any normaliser over a fixed statistic
(`norm._tail_guard`): eps-free, refused over at most 4 entries, where its gradient's mean square or that mean square's
particle estimate reads a divergent moment of the input's law near 0; with eps kept, stated."""
from tensor_engine.objectives import CROSS_ENTROPY
from fractions import Fraction
import itertools
from types import SimpleNamespace

import pytest
import torch
from scipy.stats import ks_2samp

from tensor_engine import ADAM, Graph, Mono, derive_for, parameterize
from tensor_engine.assumptions import ACT_ZEROS_IN_RANGE, CLAMP_BRANCH_PARTICLES, FIXED_EPS_PARTICLES
from tensor_engine.graph import Dim, Reduction
from tensor_engine.primitives.norm import _outgrows
from tensor_engine.tp import finite
from tensor_engine.tp.program import LimitModel
from tensor_engine.tp.select import UNTRACKED
from tensor_engine.tp.series import Floor, Series, Term

from .tp_checks import Family, Sizing, data, limit_vs_finite

BASE = {"in": 16, "heads": 4, "dk": 8, "hv": 32, "out": 8}


def heads_graph(clamp: bool = True, zero_init: bool = False, gain: bool = False, eps: float = 1e-12) -> Graph:
    """An L2-normalised projection per head (fixed head dim, growing heads), merged and read out."""
    g = Graph()
    heads, dk, hv = g.dim("heads", width=1), g.dim("dk"), g.dim("hv", width=1)
    h = g.linear(g.input("x", g.dim("in"), encoding="dense"), (heads, dk), "W_q", zero_init=zero_init)
    q = g.norm(h, "q", gain=gain, over=(dk,), kind="l2", clamp=clamp, eps=eps)
    g.loss(g.linear(g.reshape(q, (hv,), "merge"), g.dim("out"), "W_out"), CROSS_ENTROPY)
    return g


def limit_model(graph: Graph, base: dict = BASE) -> LimitModel:
    d = derive_for(graph, ADAM)
    return LimitModel(graph, d, parameterize(d, ADAM), ADAM, base, virtual=8, sample=32, seed=0)


def test_clamped_norm_limit_matches_finite_width():
    """Values and gradients (W_q's steps go through the clamped norm's backward) agree with finite width, which
    approaches the limit, at the data seeds the review found dk = 4 failing at and seed 3; grad W_q is compared wherever
    its lower orders have converged at ratio 8, and otherwise left unconverged, not dropped; the residual assumptions are
    reported. After the step the clamp's
    branch reads the updated W_q's untracked noise: stated (`CLAMP_BRANCH_PARTICLES`), not refused."""
    graph = heads_graph()
    d = derive_for(graph, ADAM, init_independent_of=("depth",))
    compared = []
    with Family() as family:
        for seed in (0, 1, 2, 3, 4):
            tokens, targets, inputs = data(positions=4, dense=8, seed=seed)
            cmp = limit_vs_finite(graph, ADAM, BASE, tokens, targets, 2, inputs=inputs, gradients=True,
                                  seeds=Sizing(8, 0.29, 150), derivation=d)
            matched = family.match(cmp, 8, at_least=8, floor=1e-4, stated=(CLAMP_BRANCH_PARTICLES,))
            assert cmp.refusals == []
            family.converges(cmp)
            assert cmp.stated == [("q", CLAMP_BRANCH_PARTICLES)]     # eps kept at order 0, the input's order 8 above 4
            grad = [key for key in cmp.rows if key[1][0] == "grad W_q"]
            assert grad and all(key in matched or not cmp.rows[key]["ok"][8] for key in grad), grad
            compared += [key for key in grad if key in matched]
    assert compared


def test_a_zero_eps_clamp_on_untracked_noise_refuses():
    """At eps = 0 the clamp is x / ||x||, discontinuous at 0 (no threshold its branches agree on): a branch decided on
    the updated W_q's untracked noise is refused (`select.UNTRACKED`), not stated."""
    tokens, targets, inputs = data(positions=4, dense=8)
    model = limit_model(heads_graph(eps=0.0))
    model.train(tokens, targets, 1, inputs=inputs)
    assert model.refusals == [f"q@0: {UNTRACKED} W_q__0 (updated)"]
    assert ("q", CLAMP_BRANCH_PARTICLES) not in model.stated


def test_a_clamp_on_a_gaussian_products_noise_passes_the_finite_width_step_check():
    """The clamp's input through a matrix whose two sides grow: after Adam's step its branch reads the Z-dot regression
    and the update's sampled moments (stated, not refused; its order read through the tanh, `ACT_ZEROS_IN_RANGE`).
    Each row's change ||q_1 - q_0|| (q is unit-norm, so its RMS rows are vacuous) passes a sanity check against the
    width-32 network: the largest KS distance between the limit's rows (4 seeds, 128 particles) and the network's (4
    seeds disjoint from them, equal seeds share init draws; 128 heads) is within the largest among each side's own seeds at those sizes, and a 25% larger step's smallest
    exceeds it (the detector fires). No row crosses eps here (the step grows every row): the premise's jump terms are
    not exercised."""
    lr = 0.02
    g = Graph()
    heads, dk, hv = g.dim("heads", width=1), g.dim("dk"), g.dim("hv", width=1)
    a = g.act(g.linear(g.input("x", g.dim("in"), encoding="dense"), g.dim("d", width=1), "W_in"), "tanh", name="a")
    q = g.norm(g.linear(a, (heads, dk), "W_q"), "q", gain=False, over=(dk,), kind="l2", clamp=True)
    g.loss(g.linear(g.reshape(q, (hv,), "merge"), g.dim("out"), "W_out"), CROSS_ENTROPY)
    base = {**BASE, "d": 16}
    d = derive_for(g, ADAM)
    rules = parameterize(d, ADAM)
    tokens, targets, inputs = data(positions=4, dense=8)

    def moved(values):
        return (values[1][("q", 0)] - values[0][("q", 0)]).double().pow(2).sum(-1).sqrt().flatten().numpy()

    def limit_rows(seed, scale=1.0):
        trace = LimitModel(g, d, rules, ADAM, base, base_lr=lr * scale, virtual=32, sample=256, seed=seed,
                           base_eps=None).train(tokens, targets, 1, inputs)
        assert trace.refusals == [] and trace.stated == [("q", ACT_ZEROS_IN_RANGE), ("q", CLAMP_BRANCH_PARTICLES)]
        return moved([{k: v.coef(0) for k, v in values.items()} for values in trace.values])

    def network_rows(seed):
        return moved(finite.finite_trace(g, d, rules, ADAM, base, {"width": 32.0}, tokens, targets, 1, base_lr=lr,
                                         base_eps=None, seed=seed, inputs=inputs)["values"])

    def ks(a, b):
        assert len(a) == len(b)
        return ks_2samp(a, b).statistic
    ours, theirs = [limit_rows(s) for s in range(4)], [network_rows(s) for s in range(10, 14)]
    larger = [limit_rows(s, 1.25) for s in range(4)]
    null = [ks(a, b) for side in (ours, theirs) for a, b in itertools.combinations(side, 2)]
    assert max(ks(a, b) for a, b in itertools.product(ours, theirs)) <= max(null)
    assert min(ks(a, b) for a, b in zip(larger, theirs)) > max(null)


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
    width at data seeds 1, 2, 4), clamped or with eps added, eps-free: the same tail, so the gradient through q is
    refused (its forward stands); at eps 1e-12, kept by the limit, it is read under `FIXED_EPS_PARTICLES`."""
    tokens, _, inputs = data(positions=4, dense=8)
    model = limit_model(heads_graph(clamp, eps=0.0), {**BASE, "dk": dk, "hv": 4 * dk})
    model.forward(tokens, inputs=inputs)
    (refused,) = model.values[("q", 0)].grad_refused
    assert refused.startswith(f"q@0: its input W_q: it vanishes with order {dk}:")
    model = limit_model(heads_graph(clamp), {**BASE, "dk": dk, "hv": 4 * dk})
    model.forward(tokens, inputs=inputs)
    assert not model.values[("q", 0)].grad_refused and ("q", FIXED_EPS_PARTICLES) in model.stated


def test_the_refused_gradient_through_a_normaliser_leaves_its_gain():
    """Over 4 entries with a gain, eps-free: W_q's update reads the tail refusal (its gradient crosses the
    normalisation); the gain's, g times the normalised x, does not."""
    tokens, targets, inputs = data(positions=4, dense=8)
    model = limit_model(heads_graph(gain=True, eps=0.0), {**BASE, "dk": 4, "hv": 16})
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
    g.loss(g.linear(h, g.dim("out"), "W_out"), CROSS_ENTROPY)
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
