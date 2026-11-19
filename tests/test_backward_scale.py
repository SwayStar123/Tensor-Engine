"""The backward scale certificate (`backward_scale`, P60b): which sources' W0^T g reads at the CLT exponent, at init and
in training, and what stays stated where not. The executed checks run the shipped GraphModel path (`validate`)."""
import math

import numpy as np
import pytest

from tensor_engine import ADAM, Graph, Mono, derive, derive_for
from tensor_engine.assumptions import (BACKWARD_SCALE_COEFFICIENT, RANDOM_BACKWARD_INDEPENDENCE,
                                       TRAINED_RANDOM_BACKWARD_INDEPENDENCE, Assumptions, Decision)
from tensor_engine.backward_scale import band, budgets, width_threshold
from tensor_engine.calculus import Chain, Elementwise, Identity, Sphere
from tensor_engine.relative import LAMB

USES = 4                    # each linear's per-step uses at the base build (batch x positions)


def chain(width: int = 256, out: int = 16, uses=None, base_uses: int | None = USES) -> Graph:
    """x -> V -> tanh -> W (square, internal) -> tanh -> R (tall: a fixed readout below the width): V's gradient passes
    W^T g and R^T g, W's only R^T g."""
    g = Graph()
    d_in, n, o = g.dim("in", base_size=8), g.dim("hidden", width=1, base_size=width), g.dim("out", base_size=out)
    h = g.act(g.linear(g.input("x", d_in, encoding="dense"), n, "V", base_uses=USES), "tanh", "a")
    h = g.act(g.linear(h, n, "W", base_uses=base_uses, uses=uses), "tanh", "h")
    g.loss(g.linear(h, o, "R", base_uses=USES))
    return g


def regimes(d) -> dict[str, set[str]]:
    read = {RANDOM_BACKWARD_INDEPENDENCE, TRAINED_RANDOM_BACKWARD_INDEPENDENCE, BACKWARD_SCALE_COEFFICIENT}
    return {name: {s.name for s in found if s in read} for name, found in d.param_stated.items()}


def decided(d, regime) -> dict[Decision, str]:
    return {o.outcome: o.reason for o in d.decided if o.name == regime.name}


def reason(graph, steps=3, **kwargs) -> str:
    """W's certificate in training at ``steps``, under an optimizer reading no weight other than through products."""
    found = budgets(graph, Assumptions(steps=steps, weight_reads=(), **kwargs))["W"]
    return ("certified: " if found.certified else "") + found.reason


def test_a_square_source_within_its_query_budget_is_certified_in_training():
    """Q = 4 uses x (3 + 1) snapshots = 16 queries, d* = 256 >= 4Q - 2 = 62: W's trained backward reads at the CLT
    exponent, so V rests on its coefficient alone; R is tall (16 / 256), certified at any Q."""
    d = derive_for(chain(), ADAM, Assumptions(steps=3))
    assert regimes(d) == {"V": {BACKWARD_SCALE_COEFFICIENT.name}, "W": {BACKWARD_SCALE_COEFFICIENT.name}, "R": set()}
    assert TRAINED_RANDOM_BACKWARD_INDEPENDENCE not in d.stated
    reasons = decided(d, TRAINED_RANDOM_BACKWARD_INDEPENDENCE)
    assert set(reasons) == {Decision.DERIVED}
    assert "W: Q = 4 uses per step x 4 snapshot(s) = 16, d* = 256 >= 4Q - 2 = 62" in reasons[Decision.DERIVED]
    assert "R: tall, fan_out / fan_in = 16/256" in reasons[Decision.DERIVED]


@pytest.mark.parametrize("steps, why", [(100, "W: query budget exceeded, Q = 4 uses per step x 101 snapshot(s) = 404: "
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
    """At init Q is one pass's uses (4), whatever the run's horizon: d* = 256 >= 14; at d* = 8 it is not."""
    d = derive_for(chain(), ADAM, Assumptions(gradient_scale="init"))
    assert RANDOM_BACKWARD_INDEPENDENCE not in d.stated
    assert "W: Q = 4 uses per step x 1 snapshot(s) = 4, d* = 256 >= 4Q - 2 = 14" in decided(
        d, RANDOM_BACKWARD_INDEPENDENCE)[Decision.DERIVED]
    narrow = derive_for(chain(width=8, out=4), ADAM, Assumptions(gradient_scale="init"))
    assert "query budget exceeded" in decided(narrow, RANDOM_BACKWARD_INDEPENDENCE)[Decision.FAILED]
    assert RANDOM_BACKWARD_INDEPENDENCE in narrow.param_stated["V"]


@pytest.mark.parametrize("optimizer, why", [
    (Sphere(ADAM), "W: a constraint retracts it"),
    (LAMB, "W: its step is a multiple of its own scale"),
    (Chain(Elementwise(), "adam_l2", gradient_coupled_l2=True), "W: L2 coupled into a step not linear"),
], ids=["sphere", "lamb", "adam_coupled_l2"])
def test_a_step_reading_the_weight_other_than_through_products_is_not_certified(optimizer, why):
    """Negative control: a retraction, a trust ratio or L2 inside Adam reads W0 entrywise, outside the query class;
    the tall R is certified whatever reads it (its bound holds for every g)."""
    d = derive_for(chain(), optimizer, Assumptions(steps=3))
    reasons = decided(d, TRAINED_RANDOM_BACKWARD_INDEPENDENCE)
    assert why in reasons[Decision.FAILED] and "R: tall" in reasons[Decision.DERIVED]
    assert TRAINED_RANDOM_BACKWARD_INDEPENDENCE in d.param_stated["V"]


def test_l2_coupled_into_a_linear_step_keeps_product_access():
    """SGD on g + lambda W is (1 - lr lambda) W - lr g: W_t = c_t W0 + Delta_t, inside the query class."""
    d = derive_for(chain(), Chain(Identity(), "sgd_l2", gradient_coupled_l2=True), Assumptions(steps=3))
    assert Decision.FAILED not in decided(d, TRAINED_RANDOM_BACKWARD_INDEPENDENCE)


def test_no_optimizer_leaves_a_trained_source_uncertified():
    reasons = decided(derive(chain(), Assumptions(steps=3)), TRAINED_RANDOM_BACKWARD_INDEPENDENCE)
    assert "W: no optimizer" in reasons[Decision.FAILED]


def _square(out=None, grows: bool = True) -> Graph:
    """x -> V -> tanh -> W -> tanh, W from ``hidden`` (64 at the base, growing with width if ``grows``) to the dim
    ``out(graph)`` builds (default hidden)."""
    g = Graph()
    n = g.dim("hidden", base_size=64, **({"width": 1} if grows else {}))
    m = n if out is None else out(g)
    h = g.act(g.linear(g.input("x", g.dim("in", base_size=8), encoding="dense"), n, "V", base_uses=USES), "tanh", "a")
    g.loss(g.act(g.linear(h, m, "W", base_uses=USES), "tanh", "h"))
    return g


@pytest.mark.parametrize("graph, why", [
    (lambda: chain(uses=Mono.of(width=1)), "W: its queries grow along width"),
    (lambda: chain(base_uses=None), "W: its per-step uses at the base build are unknown"),
    (lambda: _square(lambda g: g.dim("wide", width=2, base_size=64)), "W: its aspect fan_out / fan_in grows"),
    (lambda: _square(lambda g: g.dim("head", width=1, heads=-1, base_size=64)), "W: a fan shrinks along heads"),
    (lambda: _square(grows=False), "W: d* grows along no axis"),
], ids=["growing_queries", "unknown_uses", "widening", "shrinking", "fixed_fans"])
def test_structural_failures_are_not_certified(graph, why):
    """Queries growing with an axis lose the width-free constant; a growing aspect its upper one; a shrinking fan or
    fixed fans the width limit; unknown counts certify nothing."""
    assert reason(graph()).startswith(why)


def test_unknown_sizes_transposed_detached_and_non_gaussian_sources_are_not_certified():
    g = Graph()
    n = g.dim("hidden", width=1)
    g.loss(g.linear(g.act(g.linear(g.input("x", n, encoding="dense"), n, "V"), "tanh", "a"), n, "W"))
    assert reason(g) == "W: its fans at the base build are unknown"
    tied = Graph()
    n = tied.dim("hidden", width=1, base_size=64)
    h = tied.act(tied.linear(tied.input("x", n, encoding="dense"), n, "W", base_uses=USES), "tanh", "a")
    tied.loss(tied.linear(h, n, "Wt", shared="W", parameter_transpose=True, base_uses=USES))
    assert reason(tied).startswith("W: its use Wt reads it transposed")
    detached = chain()
    next(op for op in detached.ops if op.output.name == "W").attrs["parameter_detached"] = True     # as `trace` marks
    assert reason(detached).startswith("W: a detached use (W)")
    pretrained = chain()
    pretrained.freeze("W", pretrained=True)
    assert reason(pretrained) == "W: its init is not a Gaussian draw"


def test_a_broadcast_stack_is_tall_only_when_the_stacked_matrix_is():
    """A broadcast stack's backward sums its members' W_m^T g_m: the stacked (G k x d) matrix's transpose. Four 8 x 64
    members stack to 32 < 64 (tall); four 32 x 64 members to 128, so the count decides."""
    def stack(rows):
        g = Graph()
        n, group = g.dim("hidden", width=1, base_size=64), g.dim("experts", base_size=4)
        h = g.act(g.linear(g.input("x", g.dim("in", base_size=8), encoding="dense"), n, "V", base_uses=USES), "tanh",
                  "a")
        g.loss(g.act(g.grouped(h, group, g.dim("rows", base_size=rows), "W", base_uses=USES), "tanh", "h"))
        return g
    assert reason(stack(8)).startswith("certified: W: tall, fan_out / fan_in = 32/64")
    assert reason(stack(32)) == "W: d* grows along no axis, and the certificate is a width limit"


@pytest.mark.parametrize("steps", [-1, True, 2.5])
def test_the_horizon_is_a_nonnegative_integer(steps):
    with pytest.raises(ValueError, match="steps must be a nonnegative integer"):
        Assumptions(steps=steps)


def test_the_constant_and_the_threshold():
    """The referee's c_Q (p60b.md section 4: 9e-53 at Q = 24, rho = 1; 3e-56 at rho = 2) and d >= 2(F + B - 1)."""
    assert 10 ** band(24, 1.0)[0] == pytest.approx(9e-53, rel=0.05)
    assert 10 ** band(24, 2.0)[0] == pytest.approx(3.4e-56, rel=0.05)
    assert width_threshold(24) == 2 * (24 + 24 - 1)


# ----- executed: the shipped path ---------------------------------------------------------------------------------

def _reuse_ratio(d: int, queries: int, rng) -> float:
    """||W0^T g||^2 / ||g||^2 for a frozen square Gaussian W0 (entries N(0, 1/d), CLT size 1) and g after
    ``queries`` - 1 reuses x_(t+1) = (I - W0 W0^T / 3) x_t, ``queries`` per orientation (P60b numerics (a), inside the query class)."""
    w = rng.standard_normal((d, d)) / math.sqrt(d)
    x = rng.standard_normal(d)
    for _ in range(queries - 1):
        x = x - w @ (w.T @ x) / 3
    return float(np.sum((w.T @ x) ** 2) / np.sum(x ** 2))


def test_the_scale_is_kept_where_certified_and_lost_where_the_budget_is_exceeded():
    """Negative control on the premise, at the counts `budgets` certifies and refuses for the square W (4 uses per
    step): at Q = 4 (steps 0, certified at every width) the reuse adversary's ratio is width-free (spread under 20% from
    d = 64 to 1024, at about 0.19); at Q = d / 2 (refused) it falls like 1 / Q, by over 8x as Q grows 16x."""
    rng = np.random.default_rng(0)
    widths = (64, 256, 1024)
    assert all(reason(chain(width=d), steps=0).startswith("certified") for d in widths)
    fixed = [np.mean([_reuse_ratio(d, USES, rng) for _ in range(16)]) for d in widths]
    assert max(fixed) / min(fixed) < 1.2 and min(fixed) > 0.1
    assert all("query budget exceeded" in reason(chain(width=d), steps=d // (2 * USES) - 1) for d in widths)
    grown = [np.mean([_reuse_ratio(d, d // 2, rng) for _ in range(4)]) for d in widths]
    assert grown[-1] < 0.01 and grown[0] / grown[-1] > 8


def test_certified_trained_gradients_conform_on_graphmodel():
    """Regression check through `validate.conformance` (GraphModel, Adam, 3 steps, widths 64-1024, batch 1 x 1
    position): the sources the gradients pass are certified (W_h1: Q = 1 x 4 = 4, d* = 32 >= 14 at the base build;
    W_out tall, 16 / 32; W_in's backward reaches only the data), so no random backward regime is stated, and the
    measured trained gradients match the derived exponents."""
    from tensor_engine.model_zoo.models import mlp
    from tensor_engine.validate import at_measurement, conformance, expected_quantities, measured, off
    graph, base = mlp(), {"in": 32, "hidden": 32, "out": 16}
    found = budgets(at_measurement(graph, base, {}, batch=1, seq=1), Assumptions(steps=3, weight_reads=()))
    assert {name for name, b in found.items() if b.certified} == {"W_h1", "W_out"}
    checks = conformance(graph, ADAM, "width", ratios=(2, 8, 32), base=base, batch=1, seq=1, seeds=14,
                         assumptions=Assumptions(steps=3), step=3)
    assert measured(checks) == expected_quantities(graph)
    stated = {s for c in checks if c.quantity in ("grad", "param") for s in c.stated}
    assert BACKWARD_SCALE_COEFFICIENT in stated
    assert not stated & {TRAINED_RANDOM_BACKWARD_INDEPENDENCE, RANDOM_BACKWARD_INDEPENDENCE}
    assert off(checks, 0.15) == []
