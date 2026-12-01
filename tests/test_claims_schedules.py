"""Area Schedules: `sde.py` computes its batch / duration rules from the claims in
tensor_engine/claims/schedules.py.

Each claim's reading equals what `sde.schedule` computes; patching a claim in the `tensor_engine.sde` namespace
changes the rule's output."""
from dataclasses import replace
from fractions import Fraction
from unittest.mock import Mock

import pytest

from tensor_engine import Mono, sde
from tensor_engine.calculus import Elementwise, Identity, MemoryClass, TransformRuleData
from tensor_engine.claims import (SDE_DECAY_DISPLACEMENT, SDE_FILTER_PARTIAL_SUM, SDE_FILTERED_NOISE, SDE_FIXED_INTEGRATED_COVARIANCE,
                                  SDE_FIXED_MATCHING,
                                  SDE_FIXED_MEAN_RESPONSE, SDE_HORIZON_RESPONSE,
                                  SDE_MOMENT_CANDIDATE, SDE_STEPS, SDE_TRANSFORM_RESPONSE)
from tensor_engine.claims.core import claim_reads
from tensor_engine.grades import Grade, State
from tensor_engine.sde import TrainingScale, schedule
from tests import references as ref
from tests.patching import patch_claim

F = Fraction
B = Mono.of(batch=1)
D = Mono.of(tokens=1)


def test_steps_come_from_the_claim(monkeypatch):
    from tensor_engine.calculus import Elementwise
    scale = TrainingScale(Mono.of(tokens=-1), axis_ranges=(("batch", 16, 64), ("tokens", 4096, 16384)),
                          mean_noise_ratio=1)
    assert schedule(Elementwise(), scale).steps == D - B
    patch_claim(monkeypatch, sde, "SDE_STEPS", _with_terms(SDE_STEPS, ((("tokens", F(2)), ("batch", F(-1))),)))
    assert schedule(Elementwise(), scale).steps == D * 2 - B


def _with_terms(claim, terms):
    return claim.__class__(**{**claim.__dict__, "terms": terms})


@pytest.mark.parametrize("name, claim, field", [
    ("SDE_TRANSFORM_RESPONSE", SDE_TRANSFORM_RESPONSE, "lr"),
    ("SDE_HORIZON_RESPONSE", SDE_HORIZON_RESPONSE, "lr"),
    ("SDE_FILTER_PARTIAL_SUM", SDE_FILTER_PARTIAL_SUM, "lr"),      # heavy ball's gain
])
def test_slow_schedule_arithmetic_comes_from_claims(monkeypatch, name, claim, field):
    from tensor_engine.calculus import Identity
    scale = TrainingScale.noise_dominated(duration_exponent=None)
    before = getattr(ref.at_matched_horizon(Identity(), scale), field)
    terms = tuple(tuple((axis, coefficient * 2) for axis, coefficient in term) for term in claim.terms)
    patch_claim(monkeypatch, sde, name, _with_terms(claim, terms))
    assert getattr(ref.at_matched_horizon(Identity(), scale), field) != before


FIXED_OUTPUTS = ("lr", "eps", "weight_decay", "weight_decay_decoupled",
                 "one_minus_beta1", "one_minus_beta2", "response_source")


def _fixed_data():
    transform = Elementwise(memory_class="fixed")
    damped = State("d", Grade(first=1, second=1))     # a damped quantity of grade (1, 1), over r of (0, 1): (1, 0)
    return TransformRuleData(transform, MemoryClass.FIXED, damped / State("r", Grade(second=1)), (damped,), True, True,
                             True, True)


def _assert_fixed_outputs(actual, expected):
    for field, value in zip(FIXED_OUTPUTS, expected):
        assert getattr(actual, field) == value, field


FIXED_CLAIM_COORDINATES = [
    (name, claim, coordinate)
    for name, claim in (("SDE_TRANSFORM_RESPONSE", SDE_TRANSFORM_RESPONSE),
                        ("SDE_FILTERED_NOISE", SDE_FILTERED_NOISE),
                        ("SDE_FIXED_MEAN_RESPONSE", SDE_FIXED_MEAN_RESPONSE),
                        ("SDE_FIXED_INTEGRATED_COVARIANCE", SDE_FIXED_INTEGRATED_COVARIANCE),
                        ("SDE_FIXED_MATCHING", SDE_FIXED_MATCHING),
                        ("SDE_HORIZON_RESPONSE", SDE_HORIZON_RESPONSE),
                        ("SDE_DECAY_DISPLACEMENT", SDE_DECAY_DISPLACEMENT))
    for coordinate, _ in claim.terms[0]
]


def _mutate_coordinate(claim, coordinate):
    terms = (tuple((axis, coefficient + (axis == coordinate))
                   for axis, coefficient in claim.terms[0]),)
    return _with_terms(claim, terms)


def _expected_fixed(claims, source, duration):
    b = Mono.of(batch="-1/2", tokens="-1/2")
    grade = _fixed_data().output.grade
    # the family (A against the step's noise, through the same matching claim) refuses first where it fails
    off_family = source != "stated" and claims["SDE_FIXED_MATCHING"].exponent(
        mean_response=-D, integrated_covariance=b * 2)[0] != B - D
    if source == "underived":
        unknown = sde.Undetermined(sde.NO_ISO_HORIZON_FAMILY if off_family
                                   else "root second moment b: A/sigma at the base point is not stated")
        return (unknown, unknown, unknown, unknown, Mono(), Mono(), "moment dominance")
    if source == "derived":
        # the weak force (A = sigma D^-1/2): the joint law reads the fixed EMA, whose DC gain is Theta(1) (gain 0) and
        # whose squared weights sum to Theta(1) (v = 0)
        gain = v = Mono()
        first = claims["SDE_FILTERED_NOISE"].exponent(noise=b, averaging=v)[0] + gain
        readout = claims["SDE_TRANSFORM_RESPONSE"].exponent(first_contribution=first * grade.first,
                                                            second_contribution=b * grade.second)[0]
        m = claims["SDE_FIXED_MEAN_RESPONSE"].exponent(mean_gradient=-D, gain=gain, filtered=first,
                                                        readout=readout)[0]
        gamma = claims["SDE_FIXED_INTEGRATED_COVARIANCE"].exponent(readout=readout, averaging=v)[0]
        response_source = "transform_declared"
    else:
        first = b
        m = Mono.of(batch="1/2", tokens="-1/2")
        gamma = Mono()
        response_source = "stated"
    eps = claims["SDE_TRANSFORM_RESPONSE"].exponent(first_contribution=first, second_contribution=b)[0]
    matching = claims["SDE_FIXED_MATCHING"].exponent(
        mean_response=m, integrated_covariance=gamma)[0]
    if matching != B - D:
        unknown = sde.Undetermined(sde.NO_ISO_HORIZON_FAMILY if off_family else sde.NO_JOINT_DRIFT_DIFFUSION_SCALING)
        return (unknown, unknown, unknown, unknown, Mono(), Mono(), response_source)
    claim = claims["SDE_HORIZON_RESPONSE"]
    inputs = dict(horizon=B - D, response=m, displacement=DISPLACEMENT)
    lr = claim.exponent(**inputs, duration_shift=Mono())[0]
    if source == "derived":
        matched = (lr + gain - DISPLACEMENT).get("tokens")
        lr = claim.exponent(**inputs, duration_shift=D * (duration - matched))[0]
    # a zero init: the weight's trained scale is the displacement
    decoupled = claims["SDE_DECAY_DISPLACEMENT"].exponent(horizon=B - D, displacement=DISPLACEMENT,
                                                          trained=DISPLACEMENT)[0]
    decay = decoupled - lr
    return (lr, eps, decay, decoupled, Mono(), Mono(), response_source)


DISPLACEMENT = Mono.of(batch="1/4", tokens="-1/2")    # nonzero, so the claim's displacement coordinate is read


def test_joint_schedule_reads_the_emitted_lr_with_asserted_duration():
    duration = F(-1, 3)
    scale = TrainingScale.noise_dominated(duration_exponent=duration)
    with claim_reads() as reads:
        result = schedule(_fixed_data(), scale, zero_init=True)
    baseline, emitted = (dict(inputs) for claim, inputs in reads if claim is SDE_HORIZON_RESPONSE)
    assert baseline["duration_shift"] == Mono()
    assert SDE_HORIZON_RESPONSE.exponent(**baseline)[0] == B - D / 2
    assert result.lr == SDE_HORIZON_RESPONSE.exponent(**emitted)[0] == B + D * duration


def test_matched_power_reads_the_filter_gain_and_removes_displacement():
    duration = F(-1, 3)
    scale = replace(TrainingScale.noise_dominated(duration_exponent=duration), displacement=DISPLACEMENT)
    with claim_reads() as reads:
        result = schedule(Identity(), scale, zero_init=True)
    baseline, emitted = (dict(inputs) for claim, inputs in reads if claim is SDE_HORIZON_RESPONSE)
    baseline_lr = SDE_HORIZON_RESPONSE.exponent(**baseline)[0]
    assert result.gain == D - B
    matched = (baseline_lr + result.gain - DISPLACEMENT).get("tokens")
    assert emitted["duration_shift"] == D * (duration - matched)
    assert result.lr == SDE_HORIZON_RESPONSE.exponent(**emitted)[0]
    assert (result.lr + result.gain - DISPLACEMENT).get("tokens") == duration


def test_unasserted_joint_schedule_reads_only_the_baseline_horizon_response():
    scale = TrainingScale.noise_dominated(duration_exponent=None)
    with claim_reads() as reads:
        result = schedule(_fixed_data(), scale, zero_init=True)
    assert sde.matched_horizon(result.lr) == F(-1, 2)
    (baseline,) = (dict(inputs) for claim, inputs in reads if claim is SDE_HORIZON_RESPONSE)
    assert baseline["duration_shift"] == Mono()
    assert SDE_HORIZON_RESPONSE.exponent(**baseline)[0] == B - D / 2


@pytest.mark.parametrize("mean, duration, reason", [
    (B - D, None, sde.NO_JOINT_DRIFT_DIFFUSION_SCALING),
    (None, None, "fixed-memory stationary response and integrated covariance are underived"),
    ((B - D) / 2, F(0), sde.UNREAD_DURATION_EXPONENT),
])
def test_refused_declared_schedule_skips_horizon_response(monkeypatch, mean, duration, reason):
    claim = Mock(wraps=SDE_HORIZON_RESPONSE)
    monkeypatch.setattr(sde, "SDE_HORIZON_RESPONSE", claim)
    scale = TrainingScale(Mono.of(tokens=-1), Mono.of(tokens="-1/2"), displacement=DISPLACEMENT,
                          axis_ranges=(("batch", 4, 4), ("tokens", 16, 16)), mean_noise_ratio=1,
                          stationary_mean_response=mean, integrated_covariance=Mono(), duration_exponent=duration)
    assert schedule(_fixed_data(), scale, zero_init=True).lr == sde.Undetermined(reason)
    claim.exponent.assert_not_called()


@pytest.mark.parametrize("name,claim,coordinate", FIXED_CLAIM_COORDINATES)
@pytest.mark.parametrize("source", ["derived", "stated", "underived"])
def test_fixed_schedule_claim_coordinates_are_composed_independently(monkeypatch, name, claim, coordinate, source):
    duration = F(-1, 3) if source == "derived" else None
    scale = TrainingScale(Mono.of(tokens=-1), Mono.of(tokens="-1/2"), displacement=DISPLACEMENT,
                          axis_ranges=(("batch", 4, 4), ("tokens", 16, 16)),
                          mean_noise_ratio=None if source == "underived" else 1,
                          stationary_mean_response=(Mono.of(batch="1/2", tokens="-1/2")
                                                    if source == "stated" else None),
                          integrated_covariance=Mono() if source == "stated" else None, duration_exponent=duration)
    mutated = _mutate_coordinate(claim, coordinate)
    patch_claim(monkeypatch, sde, name, mutated)
    claims = {claim_name: getattr(sde, claim_name)
              for claim_name, _, _ in FIXED_CLAIM_COORDINATES}
    _assert_fixed_outputs(schedule(_fixed_data(), scale, zero_init=True), _expected_fixed(claims, source, duration))


@pytest.mark.parametrize("p_b", [0, 1])
def test_linear_readout_covariance_is_the_dc_gain_squared(p_b):
    """At p_a = 1 the engine's Gamma is 2 (1 + p_b) b + 2 gamma whatever the averaging v (the claim's Lean part (b))."""
    mean, b, gain = Mono.of(batch=-1), Mono.of(batch="-1/2"), Mono.of(tokens="1/3")
    expected = (b * (1 + p_b) + gain) * 2
    for v in (Mono(), sde.H * F(1, 2), sde.H):
        assert sde._readout_response(mean, b, gain, v, Grade(first=1, second=p_b))[1] == expected


def test_moment_candidates_come_from_the_claim(monkeypatch):
    scale = TrainingScale(Mono.of(tokens=-10), axis_ranges=(("batch", 4, 4), ("tokens", 16, 16)),
                          mean_noise_ratio=1)
    before = scale.moments()[:2]
    patch_claim(monkeypatch, sde, "SDE_MOMENT_CANDIDATE",
                _with_terms(SDE_MOMENT_CANDIDATE, ((('source', F(1)), ('axis', F(-1))),)))
    assert scale.moments()[:2] != before


def test_moving_beta_step_bound_is_stated_when_beta2_moves_and_differs_from_beta1():
    from tensor_engine.assumptions import MOVING_BETA_STEP_BOUND
    from tensor_engine.calculus import MemoryClocks, transform_rule_data
    from tensor_engine.claims import ADAM_CLOCK_BOUND
    from tensor_engine.filter_transforms import AdEMAMix, Corrected
    scale = TrainingScale(Mono.of(tokens=-1))

    def stated(transform, **kwargs):
        return MOVING_BETA_STEP_BOUND in schedule(transform, scale, **kwargs).assumes

    def proved(transform, **kwargs):        # decided at this use (`ScheduleExponents.decided`), not stated
        found = schedule(transform, scale, **kwargs)
        return (MOVING_BETA_STEP_BOUND not in found.assumes
                and [(o.name, o.reason.split(":")[0]) for o in found.decided if o.name == MOVING_BETA_STEP_BOUND.name]
                == [(MOVING_BETA_STEP_BOUND.name, ADAM_CLOCK_BOUND.name)])

    def clocked(first, second):
        return transform_rule_data(Elementwise(), memory_clocks=MemoryClocks(Mono.of(tokens=first),
                                                                             Mono.of(tokens=second)))

    assert stated(Elementwise())                                     # slow: both clocks scale, betas not declared equal
    assert proved(Elementwise(), betas=(0.9, 0.95), eps=1e-8)        # one clock, b2 slower: adam_clock_bound (e)
    assert stated(Elementwise(), betas=(0.9, 0.85))                  # kappa = 3/2 and no eps: outside both bounds
    assert stated(Elementwise(), betas=(0.9, 1.0))                   # b2 = 1: outside (e)
    assert stated(Elementwise(), betas=(-0.5, 0.9))                  # b1 < 0: h > 1, outside (e)
    assert stated(AdEMAMix(), betas=(0.9, 0.95))                     # not Adam's step: the slow term
    assert stated(Corrected(Elementwise()), betas=(0.9, 0.95))       # Adam on the corrected gradient
    assert stated(Elementwise(moment="rows"), betas=(0.9, 0.95))     # not Adam's per-entry step
    assert stated(clocked(-2, -1), betas=(0.9, 0.95))                # different clocks: kappa -> 0
    assert not stated(Elementwise(), betas=(0.9, 0.9), eps=1e-8)     # proved: adam_direction_bound (c)
    assert stated(Elementwise(), betas=(0.9, 0.9))                   # no eps given: 0/0 at a zero state
    assert stated(Elementwise(memory_class="hybrid"), betas=(0.9, 0.9))   # b1 fixed, b2 moving: a spike after zeros
    assert not stated(Elementwise(memory_class="fixed"), betas=(0.9, 0.95))   # b2 fixed: no moving second moment
    assert stated(clocked(-2, -1), betas=(0.9, 0.9))                 # equal base betas, different clocks
    assert not stated(clocked(-2, -2), betas=(0.9, 0.9), eps=1e-8)   # equal clocks and base betas
    assert not stated(Elementwise(damped=False))                     # no second moment
    assert not stated(Identity())                                    # no normalising second moment


def test_weight_decay_equilibrium_premise_fails_at_a_readouts_first_step():
    """The equilibrium law's premise <W_t, u_t> = 0 (`weight_decay_equilibrium`, `assumptions.DECAY_EQUILIBRIUM`)
    fails at the first SGD step of a linear readout through the shipped ops: input 1, logits (1, 0), cross-entropy at
    target 0 give the gradient g = (-q, q), q = 1 / (1 + e), and the update u = -lr g has <W, u> = lr q != 0, so the
    exact declaration is conditional in the map, on each linked premise (without bounds: undeclared)."""
    import math
    from dataclasses import replace

    import torch

    from tensor_engine import claim_readers, torch_ops
    from tensor_engine.claims import WEIGHT_DECAY_EQUILIBRIUM
    from tensor_engine.claims.core import Bounds
    from tensor_engine.torch_model import loss_fn
    from tools import formalization_map as fm
    w = torch.tensor([[1.0], [0.0]], dtype=torch.float64, requires_grad=True)
    loss_fn([torch_ops.linear(torch.ones(1, dtype=torch.float64), w, 1, 1)], torch.tensor(0)).backward()
    g, q, lr = w.grad, 1 / (1 + math.e), 0.1
    assert torch.allclose(g, torch.tensor([[-q], [q]], dtype=torch.float64))
    assert float((w * (-lr * g)).sum()) == pytest.approx(lr * q)
    read = claim_readers.readers()[WEIGHT_DECAY_EQUILIBRIUM.name]
    assert WEIGHT_DECAY_EQUILIBRIUM.bounds is Bounds.EXACT
    assert {"decay equilibrium", "decay step stationarity", "relative step weight scale"} <= set(
        fm.conditions(WEIGHT_DECAY_EQUILIBRIUM))
    assert fm.claim_category(WEIGHT_DECAY_EQUILIBRIUM, "Schedules", read, total=frozenset()) == fm.CONDITIONAL
    assert fm.claim_bridge(WEIGHT_DECAY_EQUILIBRIUM, "Schedules", read, set(), total=frozenset()) == (
        fm.CONDITIONAL, False)
    undeclared = replace(WEIGHT_DECAY_EQUILIBRIUM, bounds=None)
    assert fm.claim_category(undeclared, "Schedules", read, total=frozenset()) == fm.UNDECLARED
    # negative control: with any one premise's link gone, the other two keep it conditional
    links = {"decay equilibrium", "decay step stationarity", "relative step weight scale"}
    for gone in links:
        sites = {name: {**info, "consequence": [c for c in info["consequence"] if name != gone]}
                 for name, info in fm.stated_sites()[0].items()}
        remaining = set(fm._stated_conditions(sites, fm.CLAIMS.values())[WEIGHT_DECAY_EQUILIBRIUM.name])
        assert gone not in remaining and links - {gone} <= remaining
