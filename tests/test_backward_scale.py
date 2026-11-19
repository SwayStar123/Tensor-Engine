"""The backward scale certificate (`backward_scale`, P60b): which sources' W0^T g reads at the CLT exponent, at init and
in training, and what stays stated where not. The executed checks run the shipped GraphModel path (`validate`)."""
import math

import numpy as np
import pytest

from tensor_engine import ADAM, SGD, Graph, derive, derive_for
from tensor_engine.assumptions import (BACKWARD_SCALE_COEFFICIENT, RANDOM_BACKWARD_INDEPENDENCE,
                                       TRAINED_RANDOM_BACKWARD_INDEPENDENCE, Assumptions, Decision)
from tensor_engine.backward_scale import _budget, band, budgets, width_threshold
from tensor_engine.calculus import Chain, Elementwise, Identity, Sphere
from tensor_engine.param_geometry import param_geometry
from tensor_engine.relative import LAMB

USES = 4                    # each linear's per-step uses at the base build (batch x positions)


def chain(width: int = 256, out: int = 16, uses=None) -> Graph:
    """x -> V -> tanh -> W (square, internal) -> tanh -> R (tall: a fixed readout below the width): V's gradient passes
    W^T g and R^T g, W's only R^T g."""
    g = Graph()
    d_in, n, o = g.dim("in", base_size=8), g.dim("hidden", width=1, base_size=width), g.dim("out", base_size=out)
    h = g.act(g.linear(g.input("x", d_in, encoding="dense"), n, "V", base_uses=USES), "tanh", "a")
    h = g.act(g.linear(h, n, "W", base_uses=USES, uses=uses), "tanh", "h")
    g.loss(g.linear(h, o, "R", base_uses=USES))
    return g


def regimes(d) -> dict[str, set[str]]:
    read = {RANDOM_BACKWARD_INDEPENDENCE, TRAINED_RANDOM_BACKWARD_INDEPENDENCE, BACKWARD_SCALE_COEFFICIENT}
    return {name: {s.name for s in found if s in read} for name, found in d.param_stated.items()}


def decided(d, regime) -> dict[Decision, str]:
    return {o.outcome: o.reason for o in d.decided if o.name == regime.name}


def test_a_square_source_within_its_query_budget_is_certified_in_training():
    """Q = 4 uses x (3 + 1) snapshots = 16 queries, d* = 256 >= 4Q - 2 = 62: W's trained backward reads at the CLT
    exponent, so V rests on its coefficient alone; R is tall (16 / 256), certified at any Q."""
    d = derive_for(chain(), ADAM, Assumptions(steps=3))
    assert regimes(d) == {"V": {BACKWARD_SCALE_COEFFICIENT.name}, "W": {BACKWARD_SCALE_COEFFICIENT.name}, "R": set()}
    assert TRAINED_RANDOM_BACKWARD_INDEPENDENCE not in d.stated
    reasons = decided(d, TRAINED_RANDOM_BACKWARD_INDEPENDENCE)
    assert set(reasons) == {Decision.DERIVED}
    assert "W: Q = 4 uses per step x 4 snapshots = 16, d* = 256 >= 4Q - 2 = 62" in reasons[Decision.DERIVED]
    assert "R: tall, fan_out / fan_in = 16/256" in reasons[Decision.DERIVED]


@pytest.mark.parametrize("steps, why", [(100, "W: query budget exceeded, Q = 4 uses per step x 101 snapshots = 404: "
                                               "d* = 256 < 4Q - 2 = 1614"),
                                        (None, "W: no horizon stated")])
def test_a_source_past_or_without_its_query_budget_stays_stated(steps, why):
    """Past the budget (or with no horizon stated) W's trained reading stays stated on V, with its reason; R's tall
    certificate needs no count, so W still rests on the coefficient alone."""
    d = derive_for(chain(), ADAM, Assumptions(steps=steps))
    assert regimes(d)["V"] == {TRAINED_RANDOM_BACKWARD_INDEPENDENCE.name, BACKWARD_SCALE_COEFFICIENT.name}
    assert regimes(d)["W"] == {BACKWARD_SCALE_COEFFICIENT.name}
    reasons = decided(d, TRAINED_RANDOM_BACKWARD_INDEPENDENCE)
    assert reasons[Decision.FAILED].startswith(why)
    assert "R: tall" in reasons[Decision.DERIVED]


def test_the_init_reading_is_certified_at_one_snapshot_without_a_horizon():
    """At init Q is one pass's uses (4), whatever the run's horizon: d* = 256 >= 14."""
    d = derive_for(chain(), ADAM, Assumptions(gradient_scale="init"))
    assert RANDOM_BACKWARD_INDEPENDENCE not in d.stated
    assert "W: Q = 4 uses per step x 1 snapshots = 4, d* = 256 >= 4Q - 2 = 14" in decided(
        d, RANDOM_BACKWARD_INDEPENDENCE)[Decision.DERIVED]
    narrow = derive_for(chain(width=8, out=4), ADAM, Assumptions(gradient_scale="init"))     # d* = 8 < 14
    assert "query budget exceeded" in decided(narrow, RANDOM_BACKWARD_INDEPENDENCE)[Decision.FAILED]
    assert RANDOM_BACKWARD_INDEPENDENCE in narrow.param_stated["V"]


@pytest.mark.parametrize("optimizer, why", [
    (Sphere(ADAM), "W: a constraint retracts it"),
    (LAMB, "W: its step is a multiple of its own scale"),
    (Chain(Elementwise(), "adam_l2", gradient_coupled_l2=True), "W: L2 coupled into a step not linear"),
], ids=["sphere", "lamb", "adam_coupled_l2"])
def test_a_step_reading_the_weight_other_than_through_products_is_not_certified(optimizer, why):
    """Negative control: a retraction, a trust ratio or L2 inside Adam reads W0 entrywise, outside the query class."""
    d = derive_for(chain(), optimizer, Assumptions(steps=3))
    assert why in decided(d, TRAINED_RANDOM_BACKWARD_INDEPENDENCE)[Decision.FAILED]
    assert TRAINED_RANDOM_BACKWARD_INDEPENDENCE in d.param_stated["V"]


def test_l2_coupled_into_a_linear_step_keeps_product_access():
    """SGD on g + lambda W is (1 - lr lambda) W - lr g: W_t = c_t W0 + Delta_t, inside the query class."""
    d = derive_for(chain(), Chain(Identity(), "sgd_l2", gradient_coupled_l2=True), Assumptions(steps=3))
    assert Decision.FAILED not in decided(d, TRAINED_RANDOM_BACKWARD_INDEPENDENCE)


def test_no_optimizer_leaves_a_trained_source_uncertified():
    reasons = decided(derive(chain(), Assumptions(steps=3)), TRAINED_RANDOM_BACKWARD_INDEPENDENCE)
    assert "W: no optimizer" in reasons[Decision.FAILED]


def test_growing_queries_and_unknown_counts_are_not_certified():
    """Queries growing with the width lose the width-free constant; a hand-built graph's unknown sizes certify
    nothing."""
    from tensor_engine import Mono
    grown = derive_for(chain(uses=Mono.of(width=1)), ADAM, Assumptions(steps=3))
    assert "W: its queries grow along width" in decided(grown, TRAINED_RANDOM_BACKWARD_INDEPENDENCE)[Decision.FAILED]
    g = Graph()
    n = g.dim("hidden", width=1)
    g.loss(g.linear(g.act(g.linear(g.input("x", n, encoding="dense"), n, "V"), "tanh", "a"), n, "W"))
    found = budgets(g, Assumptions(steps=3, weight_reads=()))
    assert found["W"].reason == "W: its fans at the base build are unknown" and not found["W"].certified


def test_non_gaussian_and_non_product_sources_are_not_certified():
    g = chain()
    geometry = param_geometry(g)
    w = next(op for op in g.ops if op.output.name == "W")
    act = next(op for op in g.ops if op.output.name == "h")
    assert _budget("W", [w, act], geometry["W"], 4, None).reason == "W: read other than through a product (act h)"
    g.freeze("W", pretrained=True)
    assert _budget("W", [w], geometry["W"], 4, None).reason == "W: its init is not a Gaussian draw"


def test_the_constant_and_the_threshold():
    """P60b's c_Q = 4^-Q K*^-2(Q-1) (9e-53 at Q = 24, rho = 1; 3e-56 at rho = 2) and K*^2 = 8 ((1 + rho) ln 9 + 1)."""
    low, high = band(24, 1.0)
    assert 10 ** low == pytest.approx(9e-53, rel=0.05) and high == pytest.approx(8 * (2 * math.log(9) + 1))
    assert 10 ** band(24, 2.0)[0] == pytest.approx(3.4e-56, rel=0.05)
    assert width_threshold(24) == 94


# ----- executed: the shipped path ---------------------------------------------------------------------------------

def _reuse_ratio(d: int, queries: int, rng) -> float:
    """||W0^T g||^2 / (||g||^2) for a frozen square Gaussian W0 (entries N(0, 1/d), CLT size 1) and g after ``queries``
    reuses x_(t+1) = (I - W0 W0^T / 3) x_t (P60b numerics (a), an adversary inside the query class): about 0.7 / t."""
    w = rng.standard_normal((d, d)) / math.sqrt(d)
    x = rng.standard_normal(d)
    for _ in range(queries - 1):
        x = x - w @ (w.T @ x) / 3
    return float(np.sum((w.T @ x) ** 2) / np.sum(x ** 2))


def test_the_scale_is_lost_where_queries_grow_with_the_width_and_kept_at_a_fixed_count():
    """Negative control on the premise: at a fixed Q the reuse ratio does not move with the width (scale kept, the
    coefficient below 1); with Q growing past d* / 4 it falls like 1 / Q, so no width-free constant holds there,
    which is where `width_threshold` stops certifying."""
    rng = np.random.default_rng(0)
    fixed = [np.mean([_reuse_ratio(d, 5, rng) for _ in range(16)]) for d in (64, 256, 1024)]
    assert max(fixed) / min(fixed) < 1.2 and all(f > 0.1 for f in fixed)
    grown = [np.mean([_reuse_ratio(d, d // 2, rng) for _ in range(4)]) for d in (64, 256, 1024)]
    assert all(width_threshold(d // 2) > d for d in (64, 256, 1024))
    assert grown[-1] < 0.01 and grown[0] / grown[-1] > 8


def test_certified_trained_gradients_conform_on_graphmodel():
    """Executed check through `validate.conformance` (GraphModel, Adam, 3 steps, widths 64-1024, batch 1 x 1
    position): every source is certified (Q = 1 x 4 = 4, d* = 32 >= 14 at the base build; the readout is square at
    the base, fixed after), and the measured trained gradients and parameter gradients match the derived exponents."""
    from tensor_engine.model_zoo.models import mlp
    from tensor_engine.validate import conformance, measured, off, expected_quantities
    graph = mlp()
    kwargs = dict(ratios=(2, 8, 32), base={"in": 32, "hidden": 32, "out": 32}, batch=1, seq=1, seeds=14)
    checks = conformance(graph, ADAM, "width", assumptions=Assumptions(steps=3), step=3, **kwargs)
    assert measured(checks) == expected_quantities(graph)
    stated = {s for c in checks if c.quantity in ("grad", "param") for s in c.stated}
    assert BACKWARD_SCALE_COEFFICIENT in stated
    assert not stated & {TRAINED_RANDOM_BACKWARD_INDEPENDENCE, RANDOM_BACKWARD_INDEPENDENCE}
    assert off(checks, 0.15) == []
