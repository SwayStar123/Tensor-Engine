"""Adam and AdEMAMix step bounds along moving beta clocks (claims `adam_clock_bound`, `adam_horizon_bound`,
`ademamix_slow_moment`; pro answer P45 and the envelope P59's prompt takes as given), on the executed steps (`Elementwise.execute`,
`AdEMAMix.execute`) with per-step betas. Each refutation runs its counterexample; each bound is checked at the
extremal history attaining it."""
from __future__ import annotations

import math
from dataclasses import replace
from fractions import Fraction

import pytest
import torch

from tensor_engine import ADAM, Mono, derive_for, parameterize
from tensor_engine.assumptions import (MOVING_BETA_STEP_BOUND, REPRESENTABLE_SECOND_MOMENT, RUN_WITHIN_STEPS,
                                       Decision, Rung)
from tensor_engine.calculus import H, Chain, Elementwise, MemoryClocks, transform_rule_data
from tensor_engine.claims import ADAM_CLOCK_BOUND, ADAM_DIRECTION_BOUND, ADAM_HORIZON_BOUND
from tensor_engine.errors import DerivationError
from tensor_engine.filter_transforms import AdEMAMix, Corrected
from tensor_engine.model_zoo.models import mlp
from tensor_engine.primitives.route import Run
from tensor_engine.rules_data import _decided, _load_decided
from tensor_engine.sde import Exposure, MovingBetaBound, TrainingScale, schedule
from tensor_engine.torch_bridge import param_groups
from tensor_engine.torch_model import GraphModel, Shape
from tensor_engine.torch_optim import EngineOptimizer

MATCHED_SCALE = TrainingScale.noise_dominated(duration_exponent=Fraction(-1, 2))    # the matched horizon



@pytest.mark.parametrize("optimizer, betas, eps, claim, squared_bound", [
    (ADAM, (0.75, 0.875), 1e-8, ADAM_CLOCK_BOUND.name, Fraction(2)),
    (ADAM, (0.0, 0.5), 1e-8, ADAM_CLOCK_BOUND.name, Fraction(2)),
    (ADAM, (0.5, 0.375), 1e-8, ADAM_CLOCK_BOUND.name, Fraction(6, 5)),
    (ADAM, (0.0, 0.0), 1e-8, ADAM_DIRECTION_BOUND.name, None),
    (ADAM, (0.75, 0.5), 1e-8, ADAM_HORIZON_BOUND.name, None),
    (ADAM, (0.75, 0.375), 1e-8, None, None),
    (ADAM, (0.75, 0.875), 0.0, None, None),
    (ADAM, None, 1e-8, None, None),
    (Chain(ADAM.transform, memory_clocks=MemoryClocks(H / 2, H / 2)), (0.75, 0.5), 1e-8, None, None),
])
def test_parameterize_decides_only_the_guarded_moving_beta_bound(optimizer, betas, eps, claim, squared_bound):
    derivation = derive_for(mlp(depth=1, biases=False), optimizer)
    rules = parameterize(derivation, optimizer, training=MATCHED_SCALE, base_betas=betas, base_eps=eps)
    stepped = [rule for rule in rules.values() if rule.lr is not None]
    assert stepped
    premise = MOVING_BETA_STEP_BOUND
    for rule in stepped:
        assert rule.one_minus_beta1 == rule.one_minus_beta2 != Mono()
        assert [o for o in rule.decided if o.name == premise.name] == (
            [] if claim is None else [MovingBetaBound(claim, betas, eps, squared_bound)])
        assert (premise in rule.assumes) is (claim is None)
        assert (REPRESENTABLE_SECOND_MOMENT in rule.assumes) is (claim is not None)
        assert (RUN_WITHIN_STEPS in rule.assumes) is (claim == ADAM_HORIZON_BOUND.name)
        assert rule.verification
        assert all((premise.name in v.stated) is (claim is None) for v in rule.verification.values())


def _mlp_model(betas, eps, *, dtype=torch.float64, ratios=None):
    graph = mlp(depth=1, biases=False)
    derivation = derive_for(graph, ADAM)
    rules = parameterize(derivation, ADAM, training=MATCHED_SCALE, base_betas=betas, base_eps=eps)
    shape = Shape({"in": 2, "hidden": 2, "out": 2}, {"width": 1, "batch": 1, "tokens": 1, **(ratios or {})}, {})
    return GraphModel(graph, derivation, rules, shape).to(dtype=dtype)


def _render_input_group(model, betas, eps, *, stock=False, **options):
    weight = model.params[model.key("W_in", 0)]
    (group,) = param_groups({"W_in": weight}, model.rules, model.shape.ratios, 1.0, eps,
                            optimizer=None if stock else ADAM, graph=model.graph,
                            base_betas=betas, stock=stock, **options)
    return group


def _last_direction(group, gradients, optimizer=EngineOptimizer):
    opt = optimizer([group])
    (weight,) = group["params"]
    with torch.no_grad():
        weight.zero_()
    for g in gradients:
        before = weight[0, 0].item()
        weight.grad = torch.zeros_like(weight)
        weight.grad[0, 0] = g
        opt.step()
    return (before - weight[0, 0].item()) / group["lr"]


@pytest.mark.parametrize("batch", [1, 4])
def test_changed_clock_can_render_an_unbounded_pair(batch):
    betas, eps = (0.75, 0.875), 1e-8
    model = _mlp_model(betas, eps, ratios={"batch": batch})

    def fixed_beta1(scale, ratios, name):
        return Mono() if name.endswith(".one_minus_beta1") else scale

    if batch == 1:
        assert _render_input_group(model, betas, eps)["betas"] == betas
    with pytest.raises(DerivationError, match="do not meet adam_clock_bound hypotheses"):
        _render_input_group(model, betas, eps, moving=fixed_beta1)
    control = _mlp_model(None, eps, ratios={"batch": batch})
    group = _render_input_group(control, betas, eps, moving=fixed_beta1)
    assert group["betas"] == (betas if batch == 1 else (0.75, 0.5))
    if batch == 4:
        assert _last_direction(group, (1e8 * g for g in _extremal(*group["betas"], 50))) > 2 * math.exp(2)


def test_horizon_refuses_effective_clocks_off_the_step_clock():
    betas, eps = (0.75, 0.5), 1e-8
    model = _mlp_model(betas, eps)

    def other_clock(scale, ratios, name):
        return H / 2 if ".one_minus_beta" in name else scale

    assert _render_input_group(model, betas, eps, base_steps=4)["betas"] == betas
    with pytest.raises(DerivationError, match="do not meet adam_horizon_bound hypotheses"):
        _render_input_group(model, betas, eps, base_steps=4, moving=other_clock)


@pytest.mark.parametrize("stock, optimizer", [(False, EngineOptimizer), (True, torch.optim.AdamW)])
@pytest.mark.parametrize("betas, tokens, steps, rendered, claim", [
    ((0.75, 0.53125), 4, (4, 16), (0.9375, 0.8828125), ADAM_HORIZON_BOUND.name),
    ((0.5, math.nextafter(0.5, 1.0)), 2, None, (0.75, 0.75), ADAM_CLOCK_BOUND.name),
])
def test_render_checks_the_stored_claim_when_another_bound_has_priority(betas, tokens, steps, rendered, claim,
                                                                   stock, optimizer):
    eps = 1e-8
    model = _mlp_model(betas, eps, ratios={"tokens": tokens})
    group = _render_input_group(model, betas, eps, base_steps=steps, stock=stock)
    assert group["betas"] == rendered
    assert group["moving_beta_bound"]["claim"] == claim
    if steps is not None:
        base, target = steps
        assert group["moving_beta_bound"]["target_steps"] == target
        a, b = rendered
        assert a * a < b
        history = _extremal(a, b, target)
        got = _last_direction(group, history, optimizer)
        assert got == pytest.approx(_adam_dir_s(history, [rendered] * target, group["eps"])[-1], rel=1e-12)
        assert got <= (1 + base * (1 - betas[0])) * math.exp(base * (1 - betas[1]))
    else:
        got = _last_direction(group, [1.0] * 3, optimizer)
        assert got == pytest.approx(1 / (1 + group["eps"]))
        assert got <= math.sqrt((1 - Fraction(betas[0])) / (1 - Fraction(betas[1])))


def test_horizon_refuses_a_rendered_beta_below_half():
    betas, eps = (0.75, 0.5), 1e-8
    model = _mlp_model(betas, eps, ratios={"tokens": Fraction(1, 2)})
    with pytest.raises(DerivationError, match="do not meet adam_horizon_bound hypotheses"):
        _render_input_group(model, betas, eps, base_steps=(4, 2))


def test_rounding_can_raise_the_fixed_pair_bound():
    q = Fraction(1, 2**53)
    betas, eps = (0.5, 0.5 + 2.0 ** -10), 1e-8
    ratios = {"tokens": 1 / (3 * q)}
    group = _render_input_group(_mlp_model(None, eps, ratios=ratios), betas, eps)
    rendered = tuple(map(Fraction, group["betas"]))
    assert rendered == (1 - 2 * q, 1 - q)
    assert _K(*rendered) > Fraction(512, 511) > _K(*map(Fraction, betas))
    with pytest.raises(DerivationError, match="rendered betas raise"):
        _render_input_group(_mlp_model(betas, eps, ratios=ratios), betas, eps)


@pytest.mark.parametrize("tokens", [2, Fraction(1, 4)])
def test_release_duration_transfer_uses_the_ordered_clock_envelope(tokens):
    betas, eps = (0.9, 0.95), 1e-8
    model = _mlp_model(betas, eps, ratios={"batch": 1, "tokens": tokens})
    (bound,) = [o for o in model.rules["W_in"].decided if isinstance(o, MovingBetaBound)]
    a, b = map(Fraction, betas)
    assert bound.claim == ADAM_CLOCK_BOUND.name and bound.squared_bound == (1 - a) / (1 - b)
    group = _render_input_group(model, betas, eps, stock=True)
    assert group["betas"] == tuple(float(1 - (1 - beta) / tokens) for beta in (a, b))
    assert _K(*map(Fraction, group["betas"])) <= bound.squared_bound


def test_ordered_clock_envelope_includes_its_sharp_endpoint():
    betas, eps = (0.75, 0.875), 1e-8
    model = _mlp_model(betas, eps, ratios={"batch": 4})
    group = _render_input_group(model, betas, eps)
    assert group["betas"] == (0.0, 0.5)
    assert math.sqrt(_K(*betas)) < _last_direction(group, [0, 1]) <= math.sqrt(2)


def test_zero_beta1_is_an_ordered_reference():
    betas, eps = (0.0, 0.5), 1e-8
    group = _render_input_group(_mlp_model(betas, eps), betas, eps)
    assert group["betas"] == betas
    assert group["moving_beta_bound"]["claim"] == ADAM_CLOCK_BOUND.name
    assert _last_direction(group, [0, 1]) == pytest.approx(1 / (math.sqrt(2 / 3) + group["eps"]))


def test_stable_reversed_pair_renders_without_step_budgets():
    betas, eps = (0.5, 0.375), 1e-8
    model = _mlp_model(betas, eps, ratios={"tokens": 2})
    group = _render_input_group(model, betas, eps)
    assert group["betas"] == (0.75, 0.6875)
    assert group["moving_beta_bound"] == {"claim": ADAM_CLOCK_BOUND.name,
                                          "premises": [REPRESENTABLE_SECOND_MOMENT.name]}
    assert abs(_last_direction(group, _extremal(*group["betas"], 20))) <= math.sqrt(Fraction(6, 5))
    with pytest.raises(DerivationError, match="rendered betas raise"):
        _render_input_group(_mlp_model(betas, eps, ratios={"tokens": Fraction(4, 5)}), betas, eps)


def test_stable_reversed_pair_can_round_below_beta1_squared():
    betas, eps = (0.5, math.nextafter(0.375, 0.0)), 1e-8
    clock = Fraction(3, 2) - Fraction(1, 2**52) - Fraction(1, 2**57)
    ratios = {"tokens": 1 / clock}
    a, b = (1 - clock * (1 - Fraction(beta)) for beta in betas)
    assert a * a < b
    group = _render_input_group(_mlp_model(None, eps, ratios=ratios), betas, eps)
    assert group["betas"] == (float(a), float(b))
    a, b = map(Fraction, group["betas"])
    assert 0 < b < a * a
    assert _last_direction(group, _extremal(float(a), float(b), 8)) > math.sqrt(_K(*betas))
    with pytest.raises(DerivationError, match="do not meet adam_clock_bound hypotheses"):
        _render_input_group(_mlp_model(betas, eps, ratios=ratios), betas, eps)


@pytest.mark.parametrize("betas", [(0.75, 0.5), (0.875, 0.75)])
def test_declared_horizon_checks_each_rounded_gap(betas):
    eps = 1e-8
    model = _mlp_model(betas, eps, ratios={"tokens": 3})
    assert RUN_WITHIN_STEPS in model.rules["W_in"].assumes
    _render_input_group(model, betas, eps, base_steps=(4, 11))
    with pytest.raises(DerivationError, match="gaps exceed"):
        _render_input_group(model, betas, eps, base_steps=Run(Fraction(4), math.floor))


def test_decided_horizon_requires_both_step_budgets():
    betas, eps = (0.75, 0.5), 1e-8
    ratios = {"tokens": 2}
    model = _mlp_model(betas, eps, ratios=ratios)
    for base in (None, 1):
        with pytest.raises(DerivationError, match="pass base_steps.*parameterize without base values"):
            _render_input_group(model, betas, eps, base_steps=base)
    with pytest.raises(DerivationError, match="gaps exceed"):
        _render_input_group(model, betas, eps, base_steps=(1, 3))
    group = _render_input_group(_mlp_model(None, eps, ratios=ratios), betas, eps)
    assert group["betas"] == (0.875, 0.75)
    steps = Run(Fraction(7, 4), math.floor).steps(Fraction(2))
    assert steps * (1 - group["betas"][1]) == 1.5 * (1 - betas[1])
    a, b = group["betas"]
    assert _last_direction(group, [1, 0, 0]) == pytest.approx(
        a ** 2 / (1 + a + a ** 2) / (b / math.sqrt(1 + b + b ** 2) + group["eps"]))


@pytest.mark.parametrize("quotient, transfer, steps", [(Fraction(7, 4), 2, 3), (Fraction(9, 2), 3, 13)])
def test_floor_horizon_uses_the_exact_reference_count(quotient, transfer, steps):
    betas, eps = (0.75, 0.5), 1e-8
    model = _mlp_model(betas, eps, ratios={"tokens": transfer})
    run = Run(quotient, math.floor)
    assert run.steps(Fraction(transfer)) == steps
    group = _render_input_group(model, betas, eps, base_steps=run)
    assert all(steps * (1 - Fraction(b)) <= quotient * (1 - Fraction(ref)) for b, ref in zip(group["betas"], betas))
    with pytest.raises(DerivationError, match="gaps exceed"):
        _render_input_group(model, betas, eps, base_steps=(run.steps(), steps))


def test_ceil_horizon_can_exceed_the_exact_reference_budget():
    betas, eps = (0.75, 0.5), 1e-8
    model = _mlp_model(betas, eps, ratios={"tokens": 2})
    run = Run(Fraction(7, 4), math.ceil)
    assert _render_input_group(model, betas, eps, base_steps=(run.steps(), run.steps(Fraction(2))))["betas"] == (
        0.875, 0.75)
    with pytest.raises(DerivationError, match="gaps exceed.*unrounded reference count 7/4"):
        _render_input_group(model, betas, eps, base_steps=run)


def test_edited_record_must_select_its_claim_at_the_reference():
    betas, eps = (0.75, 0.5), 1e-8
    model = _mlp_model(betas, eps, ratios={"tokens": 2})
    rule = model.rules["W_in"]
    assert _render_input_group(model, betas, eps, base_steps=(4, 8))["betas"] == (0.875, 0.75)
    record = _decided(next(o for o in rule.decided if isinstance(o, MovingBetaBound)))
    record["base_betas"] = [0.75, 0.375]
    model.rules["W_in"] = replace(rule, decided=(_load_decided(record, "W_in"),))
    with pytest.raises(ValueError, match="does not match its base coefficients"):
        _render_input_group(model, tuple(record["base_betas"]), eps, base_steps=(4, 8))


@pytest.mark.parametrize("stock", [False, True])
def test_zero_beta_endpoint_and_positive_eps_in_the_parameter_dtype(stock):
    betas, eps = (0.0, 0.0), 1e-8
    model = _mlp_model(betas, eps)
    group = _render_input_group(model, betas, eps, stock=stock)
    assert group["moving_beta_bound"] == {"claim": ADAM_DIRECTION_BOUND.name,
                                          "premises": [REPRESENTABLE_SECOND_MOMENT.name]}
    optimizer = torch.optim.AdamW if stock else EngineOptimizer
    assert _last_direction(group, [10, 0, 2], optimizer) == pytest.approx(2 / (2 + eps))
    with pytest.raises(ValueError, match="does not match its base coefficients"):
        _render_input_group(model, betas, 2 * eps, stock=stock)
    eps = 1e-50
    model = _mlp_model(betas, eps, dtype=torch.float32)
    with pytest.raises(DerivationError, match="positive finite eps in torch.float32"):
        _render_input_group(model, betas, eps, stock=stock)
    control = _mlp_model(None, eps, dtype=torch.float32)
    group = _render_input_group(control, betas, eps, stock=stock)
    assert math.isnan(_last_direction(group, [0.0], optimizer))


def _clock(scheduled) -> str:
    stated = MOVING_BETA_STEP_BOUND in scheduled.assumes
    records = [o for o in scheduled.decided if o.name == MOVING_BETA_STEP_BOUND.name]
    assert not (stated and records) and len(records) <= 1 and all(o.outcome is Decision.DERIVED for o in records)
    if not records:
        return "stated" if stated else ""
    return {ADAM_CLOCK_BOUND.name: "decided", ADAM_DIRECTION_BOUND.name: "equal",
            ADAM_HORIZON_BOUND.name: "horizon"}[records[0].claim]


def _steps(transform, gradients, betas, eps=0.0, dtype=torch.float64):
    """The executed step after each update; ``betas``: one (b1, b2) pair, or one per update."""
    state, out = {}, []
    for t, g in enumerate(gradients, start=1):
        pair = betas if isinstance(betas[0], float) else betas[t - 1]
        out.append(transform.execute(torch.tensor([[g]], dtype=dtype), state, t, pair, eps).item())
    return out


def _adam_dir_s(gradients, betas, eps):
    """Lean `adamDirS` at each count: per-step EMAs, each corrected by 1 minus the product of its betas."""
    m = v = 0.0
    pa = pb = 1.0
    out = []
    for g, (a, b) in zip(gradients, betas):
        m, v, pa, pb = a * m + (1 - a) * g, b * v + (1 - b) * g * g, pa * a, pb * b
        out.append(m / (1 - pa) / (math.sqrt(v / (1 - pb)) + eps))
    return out


def _ademamix_dir(gradients, a, c, b, alpha, eps):
    """Lean `ademamixDir` at each count: (m_hat_1 + alpha m_2) / (sqrt(v_hat) + eps), m_2 the uncorrected slow EMA."""
    m = m2 = v = 0.0
    out = []
    for t, g in enumerate(gradients, start=1):
        m, m2, v = a * m + (1 - a) * g, c * m2 + (1 - c) * g, b * v + (1 - b) * g * g
        out.append((m / (1 - a ** t) + alpha * m2) / (math.sqrt(v / (1 - b ** t)) + eps))
    return out


def test_the_lean_mirrors_are_the_executed_steps():
    """`adamDirS` (per-step betas) and `ademamixDir` have no Lean differential: their recursions are checked here against
    `Elementwise.execute` and `AdEMAMix.execute` (past the warmup)."""
    rng = torch.Generator().manual_seed(2)
    g = torch.randn(200, generator=rng).tolist()
    pairs = [(0.5 + 0.49 * torch.rand(1, generator=rng).item(), 0.5 + 0.499 * torch.rand(1, generator=rng).item())
             for _ in g]
    for eps in (0.0, 1e-3):
        assert _steps(Elementwise(), g, pairs, eps) == pytest.approx(_adam_dir_s(g, pairs, eps), rel=1e-12)
        transform = AdEMAMix(alpha=5.0, memory=10.0)
        assert _steps(transform, g, (0.9, 0.99), eps) == pytest.approx(
            _ademamix_dir(g, 0.9, 1 - 0.1 / 10.0, 0.99, 5.0, eps), rel=1e-12)


def _cs_squared(a, b, t):
    """S_t^2 in closed form: (1 - a)^2 (1 - b^t) / ((1 - a^t)^2 (1 - b)) Sum_{j<t} (a^2/b)^j."""
    return (1 - a) ** 2 * (1 - b ** t) / ((1 - a ** t) ** 2 * (1 - b)) * sum((a * a / b) ** j for j in range(t))


def _extremal(a, b, t):
    """g_k = w_k / u_k (the history attaining S_t), up to a positive factor: (a/b)^(t-1-k)."""
    return [(a / b) ** (t - 1 - k) for k in range(t)]


def _K(a, b):
    """Independent oracle for the sharp squared fixed-pair bound."""
    return (1 - a) ** 2 * b / ((1 - b) * (b - a * a))


@pytest.mark.parametrize("a, b", [(0.9, 0.99), (0.9, 0.999), (0.5, 0.8), (0.9, 0.85)])
def test_the_extremal_history_attains_S_t_and_S_t_tends_to_K(a, b):
    """(b), (c): the executed step at g_k ~ (a/b)^(t-1-k), eps = 0, is S_t from the closed form; S_t^2 rises to K."""
    for t in (1, 5, 40, 300):
        got = _steps(Elementwise(), _extremal(a, b, t), (a, b))[-1]
        assert got == pytest.approx(math.sqrt(_cs_squared(a, b, t)), rel=1e-9)
    assert a * a < b
    assert _cs_squared(a, b, 20_000) == pytest.approx(_K(a, b), rel=1e-6)
    assert all(_cs_squared(a, b, t) <= _K(a, b) * (1 + 1e-12) for t in (1, 10, 100, 1000))


def test_c0_as_first_posed_contains_unstable_pairs():
    """Refutation (f): kappa = 3/2 with h0 = 1/2 (k+ h0 < 1) contains (1/2, 1/4), where g_k = 2^-k gives exactly
    S_t^2 = t/3 (1 - 4^-t)/(1 - 2^-t)^2 -> infinity; h0 = 3/5 contains (2/5, 1/10), where a spike grows like
    (8/5)^(t/2). The schedule leaves the bound unproved at both; on one clock with b1 < b2 it is proved."""
    for t in (1, 10, 100, 300):     # 4^-t underflows float64 near t = 500
        got = _steps(Elementwise(), [2.0 ** -k for k in range(t)], (0.5, 0.25))[-1]
        assert got == pytest.approx(math.sqrt(t / 3 * (1 - 4.0 ** -t) / (1 - 2.0 ** -t) ** 2), rel=1e-9)
    spike = _steps(Elementwise(), [1.0] + [0.0] * 59, (0.4, 0.1))
    assert all(u >= 0.6 * math.sqrt(1.6) ** (t - 1) * (1 - 1e-12) for t, u in enumerate(spike, start=1))
    assert spike[-1] > 1e5

    scale = TrainingScale(Mono.of(tokens=-1))

    for unstable in ((0.5, 0.25), (0.4, 0.1)):
        assert _clock(schedule(Elementwise(), scale, betas=unstable)) == "stated"
    # eps not given: `test_the_clock_discharge_needs_a_positive_eps`
    assert _clock(schedule(Elementwise(), scale, betas=(0.9, 0.999))) == "stated"


def test_the_clock_discharge_needs_a_positive_eps():
    """At eps = 0 a zero state and g = 0 make the executed step 0/0 = nan where Lean's `adamDir` reads x/0 = 0, so
    `adam_clock_bound` (e) proves the bound only for a group whose base eps (scaled by a positive factor) is > 0."""
    assert math.isnan(_steps(Elementwise(), [0.0], (0.9, 0.999))[0])
    assert _steps(Elementwise(), [0.0], (0.9, 0.999), eps=1e-8)[0] == 0.0
    scale = TrainingScale(Mono.of(tokens=-1))

    def clock(**kwargs):
        return _clock(schedule(Elementwise(), scale, betas=(0.9, 0.999), **kwargs))

    assert clock() == clock(eps=0.0) == "stated" and clock(eps=1e-8) == "decided"


def test_equal_betas_drop_the_bound_only_at_a_positive_eps():
    """Equal betas give S_t = 1 (`adam_direction_bound` (c)) only where the step is defined: at eps = 0 a zero state
    and g = 0 are 0/0 = nan on the executed step, so the bound stays stated without a positive eps."""
    assert math.isnan(_steps(Elementwise(), [0.0], (0.9, 0.9))[0])
    scale = TrainingScale(Mono.of(tokens=-1))

    def clock(**kwargs):
        return _clock(schedule(Elementwise(), scale, betas=(0.9, 0.9), **kwargs))

    assert clock() == clock(eps=0.0) == "stated" and clock(eps=1e-8) == "equal"


@pytest.mark.parametrize("kappa", [0.01, 0.5, 1.0])
def test_one_clock_with_beta2_slower_keeps_the_step_below_kappa_to_minus_half(kappa):
    """(e), (a): any schedule moving h over (0, 1] along 1 - b2 = kappa (1 - b1) (here h jumps every step) keeps the
    executed step below kappa^-1/2 on random and extremal histories; at h = 1 it is approached (K = 1/kappa)."""
    rng = torch.Generator().manual_seed(0)
    hs = [min(1.0, 10 ** (-3 * torch.rand(1, generator=rng).item())) for _ in range(400)]
    hs = [h for h in hs if kappa * h < 1]
    pairs = [(1 - h, 1 - kappa * h) for h in hs]
    histories = [torch.randn(len(hs), generator=rng).tolist(), [1.0] + [0.0] * (len(hs) - 1),
                 [(-1.0) ** k * 2.0 ** (k % 7) for k in range(len(hs))]]
    for g in histories:
        assert max(abs(u) for u in _steps(Elementwise(), g, pairs)) <= kappa ** -0.5 * (1 + 1e-12)
    if kappa < 1:
        assert _K(0.0, 1 - kappa) == pytest.approx(1 / kappa)
        assert _steps(Elementwise(), _extremal(0.0, 1 - kappa, 5000), (0.0, 1 - kappa))[-1] ** 2 == pytest.approx(
            1 / kappa, rel=1e-6)


def test_a_monotone_warmup_to_safe_targets_does_not_bound_the_step():
    """Refutation (f): b2 rising from 1/2 to 0.999 after L steps at b1 = 0.9 (target 0.81 < 0.999) steps above any M
    before its switch for long enough L: at count L the executed step at the extremal history is S_L(0.9, 1/2) >=
    0.1 sqrt(L)."""
    previous = 0.0
    for L in (10, 30, 60):
        pairs = [(0.9, 0.5 if i < L else 0.999) for i in range(L + 50)]
        assert all(p[1] <= q[1] for p, q in zip(pairs, pairs[1:]))
        got = abs(_steps(Elementwise(), _extremal(0.9, 0.5, L), pairs[:L])[-1])
        assert got == pytest.approx(math.sqrt(_cs_squared(0.9, 0.5, L)), rel=1e-9)
        assert got >= 0.1 * math.sqrt(L) and got > previous
        previous = got


def test_the_local_criterion_bounds_a_switching_schedule():
    """(a): pairs switching inside the corrected box (kappa in [1/2, 3/2], h in (0, 0.4]: h0 < 2 - k+, k+ h0 < 1) meet
    (1 - b1)^2 <= C (1 - b2)(1 - b1^2/b2) with C = max of K(k-, h0), K(k+, h0); the executed step stays below sqrt C."""
    def clock_k(kappa, h):
        return (1 - kappa * h) / (kappa * (2 - kappa - h))

    h0 = 0.4
    c = max(clock_k(0.5, h0), clock_k(1.5, h0))
    rng = torch.Generator().manual_seed(1)
    pairs = []
    for _ in range(300):
        h = h0 * (1 - torch.rand(1, generator=rng).item())
        kappa = 0.5 + torch.rand(1, generator=rng).item()
        pairs.append((1 - h, 1 - kappa * h))
        a, b = pairs[-1]
        assert (1 - a) ** 2 <= c * (1 - b) * (1 - a * a / b) * (1 + 1e-12)
    for g in (torch.randn(300, generator=rng).tolist(), [1.0] + [0.0] * 299):
        assert max(abs(u) for u in _steps(Elementwise(), g, pairs)) <= math.sqrt(c) * (1 + 1e-12)
    # sharp: a fixed endpoint pair approaches it
    assert _cs_squared(1 - h0, 1 - 1.5 * h0, 20_000) == pytest.approx(clock_k(1.5, h0), rel=1e-6)


@pytest.mark.parametrize("c1, c2, steps", [(1.0, 2.0, 4), (1.0, 2.0, 400), (0.25, 0.5, 1), (3.0, 0.2, 50),
                                           (0.3, 5.0, 200), (1.0, 12.0, 2000)])
def test_the_step_on_the_run_clock_stays_below_the_horizon_bound(c1, c2, steps):
    """`adam_horizon_bound` (a), (b): at betas 1 - c_i / steps >= 1/2 the executed step through the run's steps is
    at most (1 + c1) e^(c2), whatever the betas' relation (b2 <= b1^2 in five cases): on the extremal history of a
    count (which attains S_t at eps = 0) and on random, spike and growing histories at eps > 0; the weights obey
    the claim's (a): first at most (1 + c1)/t (sharper than P59 (11)'s e^(2 c1)/t), second at least e^(-2 c2)/t. The step bound is loose (an exponential constant); the weight bounds are the tight part."""
    a, b = 1 - c1 / steps, 1 - c2 / steps
    assert min(a, b) >= 0.5
    bound = (1 + c1) * math.exp(c2)
    for t in sorted({t for t in (1, 2, steps // 3 + 1, steps) if t <= steps}):
        got = _steps(Elementwise(), _extremal(a, b, t), (a, b))[-1]
        assert got == pytest.approx(math.sqrt(_cs_squared(a, b, t)), rel=1e-9)
        assert got <= bound
        first = [(1 - a) * a ** (t - 1 - k) / (1 - a ** t) for k in range(t)]
        second = [(1 - b) * b ** (t - 1 - k) / (1 - b ** t) for k in range(t)]
        assert max(first) <= (1 + c1) / t * (1 + 1e-12) and min(second) >= math.exp(-2 * c2) / t * (1 - 1e-12)
    rng = torch.Generator().manual_seed(3)
    for g in (torch.randn(steps, generator=rng).tolist(), [1.0] + [0.0] * (steps - 1),
              [(-1.0) ** k * 2.0 ** (k % 7) for k in range(steps)]):
        assert max(abs(u) for u in _steps(Elementwise(), g, (a, b), eps=1e-8)) <= bound


def test_the_horizon_bound_fails_outside_each_hypothesis():
    """`adam_horizon_bound` (c) and a violation of each hypothesis, on the executed step at the extremal history:
    past the run's steps (c1 = 1, c2 = 2, h = 1/4: count 50 exceeds 2 e^2, count 4 does not, at eps = 0 and at the
    gate's eps > 0 on a scaled history); a beta far below 1/2 (c2 h = 0.9975; the 1/2 itself is not sharp); a clock faster than the run's (1 - beta = c steps^-1/2) and a
    fixed b1, where the step at the run's last count grows with the steps (no size-uniform constant)."""
    def last(a, b, t, eps=0.0, scale=1.0):
        return _steps(Elementwise(), [scale * g for g in _extremal(a, b, t)], (a, b), eps=eps)[-1]

    assert last(0.75, 0.5, 4) <= 2 * math.exp(2) < last(0.75, 0.5, 50)
    assert last(0.75, 0.5, 4, 1e-8, 1e8) <= 2 * math.exp(2) < last(0.75, 0.5, 50, 1e-8, 1e8)     # at the gate's eps
    c1, c2 = 0.4, 3.99
    assert last(1 - c1 / 4, 1 - c2 / 4, 4) > (1 + c1) * math.exp(c2)
    fast = [last(1 - n ** -0.5, 1 - 2 * n ** -0.5, n) for n in (100, 400, 1600)]
    assert fast[1] > 1.25 * fast[0] and fast[2] > 1.25 * fast[1]
    fixed = [last(0.9, 1 - 1 / n, n) for n in (100, 1600)]
    assert fixed[1] > 3.5 * fixed[0]


def test_the_run_clock_decides_the_bound_only_inside_its_hypotheses():
    """On Adam's own step, the horizon covers unstable pairs in [1/2, 1) with positive eps on B/D."""
    scale = TrainingScale(Mono.of(tokens=-1))

    def clock(transform=Elementwise(), betas=(0.9, 0.8), eps=1e-8):
        return _clock(schedule(transform, scale, betas=betas, eps=eps))

    def clocked(first, second):
        return transform_rule_data(Elementwise(), memory_clocks=MemoryClocks(first, second))

    step, fast = Mono.of(batch=1, tokens=-1), Mono.of(batch="1/2", tokens="-1/2")
    assert clock() == clock(betas=(0.75, 0.5)) == clock(clocked(step, step)) == "horizon"
    found = schedule(Elementwise(), scale, betas=(0.9, 0.8), eps=1e-8)
    assert REPRESENTABLE_SECOND_MOMENT in found.assumes and RUN_WITHIN_STEPS in found.assumes
    assert RUN_WITHIN_STEPS not in schedule(Elementwise(), scale, betas=(0.9, 0.95), eps=1e-8).assumes
    routed = TrainingScale(Mono.of(tokens="-1/2"), mean_noise_ratio=1,
                           axis_ranges=(("batch", 16, 64), ("tokens", 4096, 16384), ("experts", 1, 4)))
    expert = Exposure(Mono.of(experts=-1), Fraction(1, 4))       # the step clock B/D does not read the exposure
    assert _clock(schedule(Elementwise(), routed, betas=(0.9, 0.8), eps=1e-8, exposure=expert)) == "horizon"
    assert clock(betas=(0.9, 0.95)) == "decided"                     # (e) keeps its sharper kappa^-1/2
    assert clock(betas=(0.9, 0.85)) == clock(betas=(0.4, 0.3)) == "decided"     # all-count bound (c)
    assert clock(betas=(0.9, 0.4)) == clock(betas=(0.5, 0.25)) == "stated"       # a base beta below 1/2
    assert clock(betas=(1.0, 0.9)) == "stated"                       # b1 = 1: c1 = 0
    assert clock(eps=None) == clock(eps=0.0) == "stated"             # 0/0 at a zero state
    assert clock(clocked(fast, fast)) == "stated"                    # a clock faster than the run's
    assert clock(clocked(Mono.of(tokens=-1), Mono.of(tokens=-1))) == "stated"    # not the step clock along the batch
    assert clock(clocked(step, step * 2)) == "stated"                # different clocks
    assert clock(Elementwise(memory_class="hybrid")) == "stated"     # b1 fixed
    for other in (AdEMAMix(), Corrected(Elementwise()), Elementwise(moment="rows")):
        assert clock(other) == "stated"                              # not Adam's per-entry step


def _slow(transform, gradients, betas):
    """AdEMAMix's slow term alpha m2 / sqrt(v_hat): its executed step minus Adam's on the same history."""
    return [u - v for u, v in zip(_steps(transform, gradients, betas), _steps(transform.inner, gradients, betas))]


def test_ademamix_defaults_are_unbounded_along_a_forward_decaying_history():
    """`ademamix_slow_moment` (a), (d): at (0.9, 0.999, 0.9999), alpha = 5, the history g_k = (b/c)^k = (1110/1111)^k
    (decaying forward in time) gives the slow term alpha (1 - c^t) S_t(c, b) exactly, unbounded since c^2 > b; a
    history decaying into the past (|g| largest last) stays below alpha / sqrt(1 - b)."""
    b1, b2, alpha = 0.9, 0.999, 5.0
    transform = AdEMAMix(alpha=alpha, memory=1000.0)
    c = 1 - (1 - b1) / 1000.0
    assert Fraction(9999, 10000) ** 2 > Fraction(999, 1000)
    assert Fraction(999, 1000) / Fraction(9999, 10000) == Fraction(1110, 1111)
    for t in (100, 3000, 20_000):
        got = _slow(transform, [(b2 / c) ** k for k in range(t)], (b1, b2))[-1]
        assert got == pytest.approx(alpha * (1 - c ** t) * math.sqrt(_cs_squared(c, b2, t)), rel=1e-7)
    assert got > 50
    past = _slow(transform, [0.999 ** (5000 - 1 - k) for k in range(5000)], (b1, b2))
    assert max(abs(u) for u in past) <= alpha / math.sqrt(1 - b2) * (1 + 1e-12)


@pytest.mark.parametrize("memory, kappa", [(10.0, 0.1), (1.5, 1.0), (40.0, 0.1)])
def test_ademamix_slow_term_threshold_on_the_clocks(memory, kappa):
    """(b): on 1 - beta3 = h/mu, 1 - beta2 = kappa h, mu kappa < 2 and h < mu (2 - mu kappa) bound the slow term by
    sqrt((1 - kappa h)/(kappa (mu (2 - mu kappa) - h))), approached by the extremal history; mu kappa >= 2 does not."""
    h = 0.1
    c, b = 1 - h / memory, 1 - kappa * h
    stable = memory * kappa < 2 and h < memory * (2 - memory * kappa)
    assert stable == (c * c < b)
    t = 20_000
    s3 = (1 - c ** t) * math.sqrt(_cs_squared(c, b, t))
    if stable:
        limit = math.sqrt((1 - kappa * h) / (kappa * (memory * (2 - memory * kappa) - h)))
        assert s3 <= limit * (1 + 1e-12) and s3 == pytest.approx(limit, rel=1e-3)
    else:
        assert s3 > 100
    transform = AdEMAMix(alpha=1.0, memory=memory)
    got = _slow(transform, _extremal(c, b, 2000), (1 - h, b))[-1]
    assert got == pytest.approx((1 - c ** 2000) * math.sqrt(_cs_squared(c, b, 2000)), rel=1e-7)


def test_the_paper_warmups_do_not_restore_uniformity_in_the_duration():
    """P45 R6: with the paper's alpha / beta3 schedulers over T steps at the defaults, a unit gradient at step
    ceil(T/2) leaves the executed slow term at T at least alpha (1 - c) sqrt((1 - b^T)/(1 - b))
    (c^2/sqrt(b))^floor(T/2), c^4 > b exactly: it grows without bound in T."""
    b1, b2, alpha = 0.9, 0.999, 5.0
    c = 1 - (1 - b1) / 1000.0
    assert Fraction(9999, 10000) ** 4 - Fraction(999, 1000) == Fraction(6000599960001, 10 ** 16)
    finals = []
    for T in (10_000, 30_000):
        transform = AdEMAMix(alpha=alpha, memory=1000.0, warmup=T)
        assert all(transform.mixture(i, b1)[1] >= c * c for i in range(math.ceil(T / 2), T + 1))
        n = math.ceil(T / 2)
        got = _slow(transform, [1.0 if t == n else 0.0 for t in range(1, T + 1)], (b1, b2))[-1]
        lower = alpha * (1 - c) * math.sqrt((1 - b2 ** T) / (1 - b2)) * (c * c / math.sqrt(b2)) ** (T // 2)
        assert got >= lower
        finals.append(got)
    assert finals[1] > 20 * finals[0]


@pytest.mark.parametrize("dtype", [torch.float64, torch.float32, torch.bfloat16], ids=str)
@pytest.mark.parametrize("betas, bound", [((0.9, 0.999), 10.0), ((0.9, 0.9), 1.0)], ids=["moving", "equal"])
def test_the_discharge_needs_a_representable_second_moment(betas, bound, dtype):
    """A positive eps still leaves a step past the bound (kappa^-1/2 = 10, 1 for equal betas) when (1 - b2) g^2
    underflows in the state's dtype to 0 and the step is g / eps (zero state, g just above the numerator's range):
    even when the real-valued bound applies. A larger eps bounds this particular executed step, but schedule keeps
    the numerical premise explicit at either eps because the rendered betas and state dtype are not known here."""
    tiny = torch.finfo(dtype).tiny
    floor = math.sqrt(tiny) / (1 - betas[1])
    g, low = (1e-200, 1e-250) if dtype == torch.float64 else (1e-25, 1e-30)
    assert abs(_steps(Elementwise(), [g], betas, eps=low, dtype=dtype)[0]) > 100 * bound
    assert abs(_steps(Elementwise(), [g], betas, eps=2 * floor, dtype=dtype)[0]) < bound
    scale = TrainingScale(Mono.of(tokens=-1))

    for eps in (low, 2 * floor):
        scheduled = schedule(Elementwise(), scale, betas=betas, eps=eps)
        assert REPRESENTABLE_SECOND_MOMENT in scheduled.assumes and REPRESENTABLE_SECOND_MOMENT.rung is Rung.STATED
        assert _clock(scheduled) == ("decided" if betas[0] != betas[1] else "equal")


def test_a_positive_subnormal_second_moment_can_break_the_real_unit_bound():
    betas, eps = (53 / 64, 53 / 64), 2.0 ** -100
    model = _mlp_model(betas, eps, dtype=torch.float32)
    rule = model.rules["W_in"]
    assert MovingBetaBound(ADAM_DIRECTION_BOUND.name, betas, eps) in rule.decided
    assert REPRESENTABLE_SECOND_MOMENT in rule.assumes and REPRESENTABLE_SECOND_MOMENT.rung is Rung.STATED
    group = _render_input_group(model, betas, eps)
    (weight,) = group["params"]
    opt = EngineOptimizer([group])
    g, delta = 2.0 ** -73, 2.0 ** -149
    weight.grad = weight.new_tensor([[g, 1], [1, 1]])
    before = weight.detach().clone()
    opt.step()

    v = opt.state[weight]["v"][0, 0]
    assert weight.new_tensor(group["eps"]).item() == eps
    assert v.item() == delta
    assert (v / (1 - betas[1])).item() == 6 * delta
    assert g / (g + eps) < 1
    direction = abs((weight.detach() - before)[0, 0].item() / group["lr"])
    assert direction > 1
    assert direction == pytest.approx(g / (math.sqrt(6 * delta) + eps))


def test_the_rendered_bfloat16_clock_keeps_representability_stated():
    """The base-betas eps floor misses underflow after both beta gaps transfer by 2^-40 (review R8)."""
    betas, eps = (0.5, 0.75), 2.0 ** -60
    assert eps >= math.sqrt(torch.finfo(torch.bfloat16).tiny) / (1 - betas[1])
    rendered = tuple(1 - (1 - beta) * 2.0 ** -40 for beta in betas)
    state = {}
    step = Elementwise().execute(torch.tensor([[2.0 ** -49]], dtype=torch.bfloat16), state, 1, rendered, eps)
    assert state["v"].item() == 0.0
    assert step.item() == 2048.0 > math.sqrt(2)

    scheduled = schedule(Elementwise(), MATCHED_SCALE, betas=betas, eps=eps)
    assert _clock(scheduled) == "decided"
    assert REPRESENTABLE_SECOND_MOMENT in scheduled.assumes and REPRESENTABLE_SECOND_MOMENT.rung is Rung.STATED
