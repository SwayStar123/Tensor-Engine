"""The batch / duration coefficients' duration premise: an asserted gamma_D (P135), and dominance at both ends."""
import json
from dataclasses import replace
from fractions import Fraction

import pytest

import tensor_engine as te
from tensor_engine.calculus import Elementwise, Identity, Orthogonal
from tensor_engine.exponents import is_mono
from tensor_engine.model_zoo.models import mlp
from tensor_engine.param_geometry import param_geometry
from tensor_engine.sde import (BETA_CLOCK_KEPT, COUPLED_L2_BALANCE, FILTERED_RMS, NO_ISO_HORIZON_FAMILY,
                               STEP_DIFFUSION_RESPONSE, UNREAD_DURATION_EXPONENT, Exposure, Undetermined,
                               asserted_duration_exponent, matched_horizon, schedule)
from tests import references as ref

MATCHED, OTHER = Fraction(-1, 2), Fraction(-1, 5)
B, D = te.Mono.of(batch=1), te.Mono.of(tokens=1)
RANGES = (("batch", 16, 64), ("tokens", 4096, 16384))
NOISE = {       # noise dominant at both ends on the iso-horizon family: point, centred, ranged, an expert's exposure
    "point": (lambda g: te.TrainingScale.noise_dominated(duration_exponent=g), Exposure()),
    "centred": (lambda g: replace(te.TrainingScale.noise_dominated(duration_exponent=g),
                                  stationary_response="centred"), Exposure()),
    "ranged": (lambda g: te.TrainingScale(te.Mono.of(tokens="-1/2"), axis_ranges=RANGES, mean_noise_ratio=0.01,
                                          duration_exponent=g), Exposure()),
    "expert": (lambda g: te.TrainingScale.noise_dominated("experts", duration_exponent=g),
               Exposure(te.Mono.of(experts=-1), Fraction(1, 4))),
}
TRANSFORMS = {"heavy_ball": Identity(), "sgd_fixed": Identity(memory_class="fixed"),
              "adam_slow": Elementwise(memory_class="slow"), "adam_hybrid": Elementwise(memory_class="hybrid"),
              "adam_fixed": Elementwise(memory_class="fixed"), "lion": Elementwise(damped=False, memory_class="slow"),
              "muon": Orthogonal()}
WITH_LR = ("lr", "update", "step_diffusion")
AGAINST_LR = ("weight_decay", "weight_decay_gradient_coupled")
B_ONLY = ("steps", "gain", "eps", "weight_decay_decoupled", "one_minus_beta1", "one_minus_beta2")
JOINT = {"heavy_ball", "sgd_fixed", "adam_slow", "adam_hybrid", "adam_fixed", "lion"}


def _joint(scale):       # muon's fixed-memory response is derived only when stated centred
    return JOINT | {"muon"} if scale == "centred" else JOINT


def _schedules(scale, exposure=Exposure()):
    return {label: schedule(t, scale, betas=(0.9, 0.95), eps=1e-8, exposure=exposure, parameter_scale=te.Mono())
            for label, t in TRANSFORMS.items()}


def _noise(transform, one_minus_beta1) -> Fraction:
    """The batch power of the noise the step normalises by: the gradient's, B^-1/2, or where it normalises after its
    momentum filter that filter's, B^-1/2 (1 - beta1)^1/2."""
    return Fraction(-1, 2) + (one_minus_beta1.get("batch") / 2 if transform.normalises_after_filter else 0)


def _drift_matched(transform, one_minus_beta1, batch, tokens, gamma):
    """lr + gain at the weak force: a step of gradient degree e (`Transform.homogeneity`) on noise s moves its weight by
    lr s^(e - 1) per step against the mean gradient, B^-1 steps per token, so lr ~ B s^(1 - e) D^gamma_D."""
    return batch * (1 + (1 - transform.homogeneity.gradient) * _noise(transform, one_minus_beta1)) + tokens * gamma


@pytest.mark.parametrize("gamma", [MATCHED, OTHER])
@pytest.mark.parametrize("scale", NOISE, ids=NOISE)
def test_every_joint_rule_matches_the_drift_per_token(scale, gamma):
    """At the parameter's own batch and tokens: lr + gain is `_drift_matched` (Adam's B^1/2 is Malladi et al.'s
    square-root rule, SGD's B^1 the linear rule, a slow sign step's B^1 its filter's averaged noise), eps the noise to the
    degree of what it is added to, the per-step decay B/D; the premise names the transform's own matched horizon.
    Planted: SGD's batch power for a normalised step, or a memory class moving it where no filter normalises."""
    make, exposure = NOISE[scale]
    batch, tokens = B + exposure.scale, D + exposure.scale
    unasserted = _schedules(make(None), exposure)
    for label, r in _schedules(make(gamma), exposure).items():
        if label not in _joint(scale):
            continue
        assert is_mono(r.lr), label
        transform, damped = TRANSFORMS[label], TRANSFORMS[label].homogeneity.damped
        assert r.lr + r.gain == _drift_matched(transform, r.one_minus_beta1, batch, tokens, gamma), label
        assert r.eps == (None if damped is None else batch * (damped * _noise(transform, r.one_minus_beta1))), label
        assert r.weight_decay_decoupled == B - D and r.weight_decay == r.weight_decay_decoupled - r.lr
        assert asserted_duration_exponent(gamma, matched_horizon(unasserted[label].lr)) in r.assumes


def test_the_matched_horizon_is_each_transforms_own_duration_power():
    """Adam's matched horizon D^-1/2 is Complete(d)P's lr cell (Malladi et al.'s rule at kappa = m_B / m_D); a sign step
    on a slow clock matches at D^-1, the unverified p9's lr ~ K^-1 at a fixed batch."""
    unasserted = _schedules(te.TrainingScale.noise_dominated(duration_exponent=None))
    assert matched_horizon(unasserted["adam_slow"].lr) == ref.COMPLETE_D_P_SCHEDULE["lr"].get("tokens")
    assert matched_horizon(unasserted["lion"].lr) == ref.PRO_ANSWER_CLAIMS["P9_SIGN_SLOW_EMA"]["lr_along_steps"].get(
        "tokens")


@pytest.mark.parametrize("scale", NOISE, ids=NOISE)
def test_gamma_moves_exactly_the_factors_that_read_it(scale):
    """lr, the step RMS and the step diffusion move by D^(gamma' - gamma) at the parameter's own tokens, decay and
    gradient-coupled L2 by its inverse; steps, gain, eps, per-step decay and the betas do not move."""
    make, exposure = NOISE[scale]
    base, moved = (_schedules(make(g), exposure) for g in (MATCHED, OTHER))
    shift = (D + exposure.scale) * (OTHER - MATCHED)
    moving = set()
    for label, r in base.items():
        m = moved[label]
        for field, sign in [(f, 1) for f in WITH_LR] + [(f, -1) for f in AGAINST_LR]:
            value = getattr(r, field)
            expected = value + shift * sign if is_mono(value) else value
            assert getattr(m, field) == expected, (label, field)
        assert [getattr(m, f) for f in B_ONLY] == [getattr(r, f) for f in B_ONLY], label
        if is_mono(r.lr):
            moving.add(label)
    assert moving == _joint(scale)


@pytest.mark.parametrize("scale", NOISE, ids=NOISE)
def test_unasserted_leaves_the_duration_factors_undetermined(scale):
    """Without gamma_D the factors that read it are undetermined, naming the derived batch power and the interval
    D^[-1, 0]; the batch-only factors stay determined."""
    make, exposure = NOISE[scale]
    asserted, unasserted = (_schedules(make(g), exposure) for g in (MATCHED, None))
    undetermined = set()
    for label, r in asserted.items():
        u = unasserted[label]
        assert [getattr(u, f) for f in B_ONLY] == [getattr(r, f) for f in B_ONLY], label
        if not is_mono(r.lr):
            assert u.lr == r.lr
            continue
        reason = u.lr
        assert isinstance(reason, Undetermined) and "in [-1, 0]" in reason.reason
        tokens = D + exposure.scale
        own = "D" if tokens == D else f"({tokens})"
        assert f"~ {r.lr + r.gain - tokens * MATCHED} {own}^gamma_D" in reason.reason     # the derived batch power
        matched = matched_horizon(reason)
        assert asserted_duration_exponent(MATCHED, matched) in r.assumes      # the premise names the same horizon
        for field in WITH_LR + AGAINST_LR:
            assert getattr(u, field) in (reason, None) or not is_mono(getattr(r, field)), (label, field)
        assert not any(s.name == "asserted duration exponent" for s in u.assumes)
        assert not {FILTERED_RMS, STEP_DIFFUSION_RESPONSE, COUPLED_L2_BALANCE} & set(u.assumes), label
        undetermined.add(label)
    assert undetermined == _joint(scale)


def test_drift_only_and_declared_rules_refuse_an_assertion():
    """A mean-dominated drift-only rule and a declared response read their own D power: they state no duration
    premise, and an asserted gamma_D is refused rather than ignored."""
    mean = te.TrainingScale(te.Mono.of(tokens="-1/2"), axis_ranges=RANGES, mean_noise_ratio=100)
    declared = te.TrainingScale(te.Mono.of(batch="-1/4"), axis_ranges=(("batch", 1 / 16, 16), ("tokens", 1, 1)),
                                mean_noise_ratio=0.1, stationary_mean_response=te.Mono.of(batch="1/2", tokens="-1/2"),
                                integrated_covariance=te.Mono())
    for transform, scale in ((Elementwise(), mean), (Identity(), mean), (Identity(memory_class="fixed"), declared)):
        plain = schedule(transform, scale)
        assert is_mono(plain.lr)
        assert not any(s.name == "asserted duration exponent" for s in plain.assumes)
        assert schedule(transform, replace(scale, duration_exponent=OTHER)).lr == Undetermined(
            UNREAD_DURATION_EXPONENT)


FIXED_FORCE = {"default": te.TrainingScale(),     # A fixed, A / sigma unstated: `moments` refused first and hid it
               "ratio": te.TrainingScale(axis_ranges=(("batch", 16, 64), ("tokens", 1000, 4000)), mean_noise_ratio=0.5,
                                         duration_exponent=MATCHED)}


@pytest.mark.parametrize("scale", FIXED_FORCE.values(), ids=FIXED_FORCE)
@pytest.mark.parametrize("memory", ["slow", "hybrid", "fixed"])
def test_off_family_runs_reach_the_fixed_force_refusal(memory, scale):
    """A fixed force is refused for leaving the family in every memory class, whether or not the moments read and
    whatever gamma_D is asserted: not for the missing ratio, nor (fixed memory) for the joint scaling it implies."""
    result = schedule(Elementwise(memory_class=memory), scale, betas=(0.9, 0.95), eps=1e-8)
    refused = Undetermined(NO_ISO_HORIZON_FAMILY)
    assert (result.lr, result.weight_decay, result.eps, result.update) == (refused,) * 4


def test_duration_exponent_is_an_exact_rational():
    for bad in (-0.5, True):
        with pytest.raises(ValueError, match="exact rational"):
            te.TrainingScale(duration_exponent=bad)
    assert te.TrainingScale(duration_exponent=-1).duration_exponent == Fraction(-1)


def test_dominance_names_which_end_is_asserted():
    point, ranged, unstated = (scale.moments()[2].statement for scale in (
        te.TrainingScale.noise_dominated(duration_exponent=None), NOISE["ranged"][0](None), te.TrainingScale()))
    assert "B_simple" in point and "only the base is checked and the transferred run's side is asserted" in point
    assert "checked at the corners of the ranges, which suffice under the stated power laws" in ranged
    assert "not checked (no ratio or no range stated)" in unstated


def _rules(training):
    d = te.derive_for(mlp(biases=False), te.ADAM)
    return d, te.parameterize(d, te.ADAM, training=training)


def test_shipped_api_carries_the_premise_into_rules_and_export():
    training = te.TrainingScale.noise_dominated(duration_exponent=OTHER)
    d, rules = _rules(training)
    _, plain = _rules(None)
    graph, geometry = d.graph, param_geometry(d.graph)
    for name, rule in rules.items():
        transform = te.ADAM.transform_for(graph.params[name], geometry[name])
        assert rule.lr - plain[name].lr == _drift_matched(transform, rule.one_minus_beta1, B, D, OTHER)
        assert asserted_duration_exponent(OTHER, MATCHED) in rule.assumes
    data = te.export_rules(d, rules, optimizer=te.ADAM, training=training,
                           base_sizes={"width": 32, "batch": 8, "tokens": 1024})
    assert te.load_rules(json.loads(json.dumps(data))).rules == rules


def test_shipped_api_leaves_the_duration_factors_undetermined_without_the_assertion():
    """Unasserted, lr and decay are undetermined in the shipped rules, while eps and the betas keep their batch law."""
    _, rules = _rules(te.TrainingScale.noise_dominated(duration_exponent=None))
    _, asserted = _rules(te.TrainingScale.noise_dominated(duration_exponent=MATCHED))
    assert rules
    for name, rule in rules.items():
        assert isinstance(rule.lr, Undetermined) and rule.weight_decay == rule.lr
        assert (rule.eps, rule.one_minus_beta1, rule.one_minus_beta2) == (
            asserted[name].eps, asserted[name].one_minus_beta1, asserted[name].one_minus_beta2)
        assert rule.one_minus_beta2 == B - D and BETA_CLOCK_KEPT in rule.assumes


def test_shipped_api_negative_control():
    """No training scale leaves every coefficient off batch and tokens and states no duration premise."""
    _, rules = _rules(None)
    assert rules
    for rule in rules.values():
        assert not any(s.name == "asserted duration exponent" for s in rule.assumes)
        assert not (rule.lr.axes | rule.weight_decay.axes) & {"batch", "tokens"}
        assert rule.one_minus_beta1 == rule.one_minus_beta2 == te.Mono()
