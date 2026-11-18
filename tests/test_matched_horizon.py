"""The batch / duration coefficients' run premise: matched horizon (D / B_simple) and dominance at both ends."""
import json
from dataclasses import replace

import pytest

import tensor_engine as te
from tensor_engine.calculus import Elementwise, Identity, Orthogonal
from tensor_engine.exponents import is_mono
from tensor_engine.model_zoo.models import mlp
from tensor_engine.sde import BETA_CLOCK_KEPT, MATCHED_HORIZON, NO_ISO_HORIZON_FAMILY, Undetermined, schedule

FAMILY = {      # stated A on the iso-horizon family: noise dominant at the base, centred, ranged, mean dominant
    "iso_horizon": te.TrainingScale.iso_horizon(),
    "centred": replace(te.TrainingScale.iso_horizon(), stationary_response="centred"),
    "ranged": te.TrainingScale(te.Mono.of(tokens="-1/2"), axis_ranges=(("batch", 16, 64), ("tokens", 4096, 16384)),
                               mean_noise_ratio=0.01),
    "mean_dominant": te.TrainingScale(te.Mono.of(tokens="-1/2"),
                                      axis_ranges=(("batch", 16, 64), ("tokens", 4096, 16384)), mean_noise_ratio=100),
}
TRANSFORMS = {"heavy_ball": Identity(), "sgd_fixed": Identity(memory_class="fixed"), "adam_slow": Elementwise(memory_class="slow"),
              "adam_hybrid": Elementwise(memory_class="hybrid"), "adam_fixed": Elementwise(memory_class="fixed"),
              "lion": Elementwise(damped=False, memory_class="slow"), "muon": Orthogonal()}


def _premised(result) -> bool:
    return MATCHED_HORIZON in result.assumes


@pytest.mark.parametrize("scale", FAMILY.values(), ids=FAMILY)
def test_every_determined_duration_power_states_matched_horizon(scale):
    """Regression: `TrainingScale.weak_force` (now `iso_horizon`) applied A ~ sigma D^-1/2 with no premise on the
    user's runs, so a determined tokens power came with no statement that D / B_simple is matched. Every determined
    schedule on the family now carries `MATCHED_HORIZON`, and at least one moves along tokens."""
    results = {label: schedule(t, scale, betas=(0.9, 0.95), eps=1e-8) for label, t in TRANSFORMS.items()}
    determined = {label: r for label, r in results.items() if is_mono(r.lr)}
    assert any(r.lr.get("tokens") for r in determined.values())
    assert {label for label, r in determined.items() if not _premised(r)} == set()
    assert {label for label, r in results.items() if _premised(r)} == set(determined)


FIXED_FORCE = {"default": te.TrainingScale(),     # A fixed, A / sigma unstated: `moments` refused first and hid it
               "ratio": te.TrainingScale(axis_ranges=(("batch", 16, 64), ("tokens", 1000, 4000)), mean_noise_ratio=0.5)}


@pytest.mark.parametrize("scale", FIXED_FORCE.values(), ids=FIXED_FORCE)
@pytest.mark.parametrize("memory", ["slow", "hybrid", "fixed"])
def test_unasserted_runs_reach_the_fixed_force_refusal(memory, scale):
    """A fixed force is refused for the missing horizon premise in every memory class, whether or not the moments
    read: not for the missing ratio, nor (fixed memory) for the joint scaling it implies."""
    result = schedule(Elementwise(memory_class=memory), scale, betas=(0.9, 0.95), eps=1e-8)
    refused = Undetermined(NO_ISO_HORIZON_FAMILY)
    assert (result.lr, result.weight_decay, result.eps, result.update) == (refused,) * 4
    assert not _premised(result)


def test_a_declared_response_rests_on_its_own_statement():
    """A declared mean response and covariance set the rule off the family: no horizon premise and no refusal."""
    scale = te.TrainingScale(te.Mono.of(batch="-1/4"), axis_ranges=(("batch", 1 / 16, 16), ("tokens", 1, 1)),
                             mean_noise_ratio=0.1, stationary_mean_response=te.Mono.of(batch="1/2", tokens="-1/2"),
                             integrated_covariance=te.Mono())
    result = schedule(Identity(memory_class="fixed"), scale)
    assert result.lr == te.Mono.of(batch="1/2", tokens="-1/2")
    assert not _premised(result)


def test_dominance_names_which_end_is_asserted():
    point, ranged, unstated = (scale.moments()[2].statement for scale in (te.TrainingScale.iso_horizon(),
                                                                         FAMILY["ranged"], te.TrainingScale()))
    assert "B_simple" in point and "only the base is checked and the transferred run's side is asserted" in point
    assert "checked at the corners of the ranges, which suffice under the stated power laws" in ranged
    assert "not checked (no ratio or no range stated)" in unstated


def _rules(training):
    d = te.derive_for(mlp(biases=False), te.ADAM)
    return d, te.parameterize(d, te.ADAM, training=training)


def test_shipped_api_carries_the_premise_into_rules_and_export():
    d, rules = _rules(te.TrainingScale.iso_horizon())
    _, plain = _rules(None)
    for name, rule in rules.items():
        assert rule.lr - plain[name].lr == te.Mono.of(batch="1/2", tokens="-1/2")
        assert MATCHED_HORIZON in rule.assumes
    data = te.export_rules(d, rules, optimizer=te.ADAM, training=te.TrainingScale.iso_horizon(),
                           base_sizes={"width": 32, "batch": 8, "tokens": 1024})
    assert te.load_rules(json.loads(json.dumps(data))).rules == rules


@pytest.mark.parametrize("training", [None, te.TrainingScale()], ids=["no_training", "unasserted"])
def test_shipped_api_negative_control(training):
    """Without the assertion the shipped API gives no batch or tokens power and states no horizon premise: no
    training leaves every coefficient off batch and tokens, the default scale refuses them."""
    _, rules = _rules(training)
    assert rules
    for rule in rules.values():
        assert not _premised(rule)
        if training is None:
            assert not (rule.lr.axes | rule.weight_decay.axes) & {"batch", "tokens"}
            assert rule.one_minus_beta1 == rule.one_minus_beta2 == te.Mono()
        else:
            assert rule.lr == rule.weight_decay == Undetermined(NO_ISO_HORIZON_FAMILY)
            # the clocks still move: the memory class's trajectory-matching choice, stated, not read from A
            assert rule.one_minus_beta2 == te.Mono.of(batch=1, tokens=-1)
            assert BETA_CLOCK_KEPT in rule.assumes
