import copy
from fractions import Fraction
import math

import pytest
import torch

import experiments.prenorm_depth_alpha as experiment
from tensor_engine import ADAM, Assumptions, Mono, derive_for, parameterize
from tensor_engine.model_zoo.models import prenorm_mlp_stack
from experiments.prenorm_depth_alpha import (
    BASE_EPS,
    BASE_LR,
    BISECTION_ARMS,
    _external_setup,
    _forward_and_loss,
    _groups,
    build_case,
    build_external_case,
    external_bisection,
    measurement,
    run_case,
    run_external_case,
)
from tensor_engine.torch_model import param_groups
from tensor_engine.torch_optim import EngineOptimizer


def _reference_kappas():
    """Direct definition of the two coherence channels for a tiny fixed case."""
    model, x = build_case(0.5, 3, 3, 19)
    optimizer = EngineOptimizer(
        param_groups(model, BASE_LR, BASE_EPS, optimizer=ADAM),
        betas=(0.9, 0.99),
    )

    def block_output(selected_model, layer, value):
        block, = selected_model.blocks.values()
        values = {block.stream: value}
        for op in block.ops:
            selected_model._run(op, values, layer, None)
        return values[block.output] - value

    results = []
    for _ in range(2):
        old_model = copy.deepcopy(model)
        (old_logits,), old_recorded = model(None, inputs={"x": x}, record=True)
        old_states = [
            value.detach().clone()
            for value in (old_recorded["W_e"][0], *old_recorded["res"])
        ]
        optimizer.zero_grad()
        torch.nn.functional.softplus(-old_logits.squeeze()).backward()
        optimizer.step()
        with torch.no_grad():
            _, new_recorded = model(None, inputs={"x": x}, record=True)
            new_states = [new_recorded["W_e"][0], *new_recorded["res"]]
            pre = []
            post = []
            for layer in range(3):
                old_at_old = block_output(old_model, layer, old_states[layer])
                old_at_new = block_output(old_model, layer, new_states[layer])
                new_at_old = block_output(model, layer, old_states[layer])
                new_at_new = block_output(model, layer, new_states[layer])
                pre.append(old_at_new - old_at_old)
                post.append(new_at_new - new_at_old)

            def kappa(changes):
                numerator = torch.stack(changes).sum(dim=0).square().mean()
                denominator = sum(change.square().mean() for change in changes)
                return float(numerator / denominator)

            results.append({"pre_kappa": kappa(pre), "post_kappa": kappa(post)})
    return results


def test_experiment_forward_and_gradients_are_the_shipped_graph():
    model, x = build_case(0.5, 8, 3, 7)
    reference = copy.deepcopy(model)

    recorded, loss = _forward_and_loss(model, x, record=True)
    loss.backward()
    (logits,), _ = reference(None, inputs={"x": x}, record=True)
    direct_loss = torch.nn.functional.softplus(-logits.squeeze())
    direct_loss.backward()

    assert set(recorded) == {op.output.name for op in model.graph.ops}
    assert {name: len(values) for name, values in recorded.items()} == {
        op.output.name: (3 if op in model.in_block else 1) for op in model.graph.ops
    }
    assert "ln_f" in recorded
    assert torch.equal(loss, direct_loss)
    for (name, parameter), (reference_name, reference_parameter) in zip(
        model.params.items(), reference.params.items(), strict=True
    ):
        assert name == reference_name
        assert torch.equal(parameter.grad, reference_parameter.grad), name
    assert model.params["W_out__0"].grad is not None


@pytest.mark.parametrize(
    "alpha, lr_depth, eps_depth",
    [(Fraction(1, 2), Fraction(-1, 2), Fraction(-1, 2)),
     (Fraction(3, 4), Fraction(-1, 4), Fraction(-3, 4))],
)
def test_imposed_alpha_reaches_derived_and_executed_rules(alpha, lr_depth, eps_depth):
    graph = prenorm_mlp_stack(Mono.of(depth=-alpha), gain=True)
    derivation = derive_for(graph, ADAM, Assumptions(), init_independent_of=("depth",))
    rules = parameterize(derivation, ADAM)

    assert derivation.issues == []
    for name in ("W_a", "W_b", "ln"):
        rule = rules[name]
        assert rule.init_std.get("depth") == 0
        assert rule.lr.get("depth") == lr_depth
        assert rule.eps.get("depth") == eps_depth
    # At alpha=1/2, these match deep_alpha_half's W_up init and learned-gain
    # init/multiplier; its residual scale is instead absorbed into W_down.
    if alpha == Fraction(1, 2):
        assert rules["W_a"].init_std == Mono.of(width="-1/2")
        assert rules["ln"].init_std == rules["ln"].multiplier == Mono()

    depth = 16
    model, _ = build_case(float(alpha), 32, depth, 0)
    groups = {group["name"]: group for group in _groups(model, depth, float(alpha), "engine")}
    for name in ("W_a", "W_b", "ln"):
        expected = BASE_LR * rules[name].lr.value({"width": 32, "depth": depth})
        group_names = [f"{name}__{layer}" for layer in range(depth)]
        assert all(group_name in groups for group_name in group_names)
        for group_name in group_names:
            assert groups[group_name]["lr"] == pytest.approx(expected)


def test_gained_experiment_uses_engine_groups_and_exact_split():
    model, _ = build_case(0.5, 64, 16, 0)
    expected = {group["name"]: group for group in param_groups(model, BASE_LR, BASE_EPS, optimizer=ADAM)}
    executed = {group["name"]: group for group in _groups(model, 16, 0.5, "engine")}
    assert executed.keys() == expected.keys()
    for name in expected:
        assert executed[name]["lr"] == pytest.approx(expected[name]["lr"])
        assert executed[name]["eps"] == pytest.approx(expected[name]["eps"])
    for steps in (1, 2):
        assert run_case(16, 4, 0.5, "engine", 0, steps)["residual"] < 1e-10


def test_pre_and_post_kappa_match_independent_fixed_seed_reference():
    expected = [
        {"pre_kappa": 0.8823978800326657, "post_kappa": 0.729552272260579},
        {"pre_kappa": 1.2087434680529214, "post_kappa": 1.271227436727555},
    ]
    reference = _reference_kappas()

    for steps, fixed in enumerate(expected, start=1):
        assert reference[steps - 1] == pytest.approx(fixed, rel=1e-12, abs=1e-12)
        measured = run_case(3, 3, 0.5, "engine", 19, steps)
        assert {channel: measured[channel] for channel in fixed} == pytest.approx(
            fixed,
            rel=1e-12,
            abs=1e-12,
        )


def test_external_instance_uses_public_graph_and_reports_poolable_parts():
    model, _ = build_external_case(3, 3, 19)
    assert "ln_f" not in {op.output.name for op in model.graph.ops}
    assert next(op for op in model.graph.ops if op.output.name == "ln").attrs["eps"] == 0.1

    parts = run_external_case(3, 3, 19)
    assert parts == pytest.approx({
        "pre": (0.1902917349472557, 0.3651217615895771),
        "post": (0.26269232367593975, 0.45632814401138266),
    })


def _external_snapshot(**options):
    setup = _external_setup(8, 4, 0, **options)
    graph = {
        op.output.name: (
            op.kind,
            None if op.param is None else op.param.name,
            tuple(sorted((key, str(value)) for key, value in op.attrs.items())),
        )
        for op in setup.model.graph.ops
    }
    groups = {
        group["name"]: (group["lr"], group["eps"])
        for group in setup.groups
    }
    return setup, graph, groups


@pytest.mark.parametrize(
    "arm, expected_graph, expected_lr, all_eps, metadata",
    [
        ("final_norm", {"ln_f"}, {"ln_f__0"}, False, None),
        ("softplus", set(), set(), False, ("loss", "softplus")),
        ("rms_eps", {"ln"}, set(), False, None),
        ("frozen_head", set(), {"W_out__0"}, False, None),
        ("adam_eps", set(), set(), True, None),
        ("a", set(), {f"W_a__{i}" for i in range(4)}, False, None),
        ("b", set(), {f"W_b__{i}" for i in range(4)}, False, None),
        ("gain_rate", set(), {f"ln__{i}" for i in range(4)}, False, None),
        ("embedding_rate", set(), {"W_e__0"}, False, None),
        ("mean_of_ratios", set(), set(), False, ("pooling", "mean_of_ratios")),
        ("beta2", set(), set(), False, ("betas", (0.9, 0.9))),
    ],
)
def test_external_bisection_option_changes_only_named_factor(
    arm, expected_graph, expected_lr, all_eps, metadata,
):
    baseline, base_graph, base_groups = _external_snapshot()
    changed, graph, groups = _external_snapshot(**BISECTION_ARMS[arm])
    graph_changes = {
        name for name in set(base_graph) | set(graph)
        if base_graph.get(name) != graph.get(name)
    }
    assert graph_changes == expected_graph
    lr_changes = {
        name for name in set(groups) | set(base_groups)
        if groups.get(name, (None,))[0] != base_groups.get(name, (None,))[0]
    }
    assert lr_changes == expected_lr
    changed_eps = {
        name for name in set(groups) & set(base_groups)
        if groups[name][1] != base_groups[name][1]
    }
    assert changed_eps == (set(groups) if all_eps else set())
    if metadata is not None:
        field, value = metadata
        assert getattr(changed, field) == value
        for other in ("loss", "pooling", "betas"):
            if other != field:
                assert getattr(changed, other) == getattr(baseline, other)


def test_engine_rule_arms_change_derivation_not_external_options():
    half, half_graph, half_groups = _external_snapshot(rates="engine_alpha_half")
    default, default_graph, default_groups = _external_snapshot(rates="engine_default")
    assert half_graph == default_graph
    assert half_groups["ln__0"] == pytest.approx((BASE_LR / 2, BASE_EPS / 2))
    assert default_groups["ln__0"] == pytest.approx((BASE_LR, BASE_EPS / 4))
    assert half_groups["W_a__0"] == pytest.approx((BASE_LR / 16, BASE_EPS / 2))
    assert default_groups["W_a__0"] == pytest.approx((BASE_LR / 8, BASE_EPS / 4))
    assert half_groups["W_b__0"] == pytest.approx((BASE_LR / 16, BASE_EPS / 2))
    assert default_groups["W_b__0"] == pytest.approx((BASE_LR / 16, BASE_EPS / 4))


@pytest.mark.parametrize("rates", ["engine_alpha_half", "engine_default"])
def test_engine_arms_reject_external_rate_overrides(rates):
    with pytest.raises(ValueError, match=f"rate arm '{rates}'.*a"):
        _external_setup(8, 4, 0, rates=rates, a=0.5)


def test_external_bisection_rejects_empty_seeds():
    with pytest.raises(ValueError, match="seeds must be non-empty"):
        external_bisection(seeds=[])


def test_external_bisection_runs_table_and_every_named_arm(monkeypatch):
    calls = []

    def case(n, depth, seed, **options):
        calls.append((n, depth, seed, options))
        value = seed + 1
        return {"pre": (value, 1.0), "post": (2 * value, 2.0)}

    monkeypatch.setattr(experiment, "run_external_case", case)
    result = external_bisection(n=7, seeds=[0, 1])

    assert set(result["table"]) == {64, 256, 1024}
    assert set(result["arms"]) == set(BISECTION_ARMS)
    assert all(channels == {"pre": 1.5, "post": 1.5}
               for channels in result["table"].values())
    assert len(calls) == 2 * (3 + len(BISECTION_ARMS))


def test_gain_controls_change_only_structurally_selected_norm_gains():
    model, _ = build_case(0.5, 8, 4, 0)
    engine = {group["name"]: group["lr"] for group in _groups(model, 4, 0.5, "engine")}
    frozen = {group["name"]: group["lr"] for group in _groups(model, 4, 0.5, "frozen")}
    scaled = {group["name"]: group["lr"] for group in _groups(model, 4, 0.5, "scaled")}
    changed = {name for name in engine if frozen[name] != engine[name]}
    assert changed == {f"ln__{layer}" for layer in range(4)}
    for name in engine:
        if name in changed:
            assert frozen[name] == 0
            assert scaled[name] == pytest.approx(engine[name] / 2)
        else:
            assert frozen[name] == scaled[name] == engine[name]


@pytest.mark.parametrize("widths", [[], [0], [-1], [4, 4]])
def test_measurement_rejects_invalid_widths(widths, monkeypatch):
    monkeypatch.setattr(experiment, "run_case", lambda *args: pytest.fail("run_case was called"))

    with pytest.raises(ValueError, match="widths must be non-empty distinct positive values"):
        measurement(widths=widths, depths=[8, 16, 128], seeds=2)


@pytest.mark.parametrize(
    "depths, seeds, message",
    [([], 2, "depths must be at least three distinct positive values"),
     ([8, 16], 2, "depths must be at least three distinct positive values"),
     ([8, 8, 16], 2, "depths must be at least three distinct positive values"),
     ([0, 16, 128], 2, "depths must be at least three distinct positive values"),
     ([8, 16, 128], 1, "seeds must be at least 2")],
)
def test_measurement_rejects_invalid_depths_and_seed_count(depths, seeds, message, monkeypatch):
    monkeypatch.setattr(experiment, "run_case", lambda *args: pytest.fail("run_case was called"))

    with pytest.raises(ValueError, match=message):
        measurement(widths=[4], depths=depths, seeds=seeds)


def test_measurement_returns_all_aggregates_with_explicit_depths(monkeypatch):
    calls = []

    def deterministic_case(n, depth, alpha, arm, seed, steps):
        calls.append((n, depth, alpha, arm, seed, steps))
        return {
            "pre_kappa": depth ** 2 * (seed + 1),
            "post_kappa": (2 * seed + 1) / depth,
            "residual": 0.0,
        }

    monkeypatch.setattr(experiment, "run_case", deterministic_case)
    results = measurement(widths=[7], depths=[128, 8, 16], seeds=2)

    assert len(results) == 18
    assert len(calls) == 18 * 3 * 2
    assert {(result.steps, result.alpha, result.arm) for result in results} == {
        (steps, alpha, arm)
        for steps in (1, 2)
        for alpha in (0.5, 0.75, 1.0)
        for arm in ("frozen", "engine", "scaled")
    }
    for result in results:
        assert result.width == 7
        assert result.steps in (1, 2)
        assert result.alpha in (0.5, 0.75, 1.0)
        assert result.arm in ("frozen", "engine", "scaled")
        assert [row.depth for row in result.depths] == [128, 8, 16]
        for row in result.depths:
            depth = row.depth
            assert row.samples == {
                "pre": [depth ** 2, 2 * depth ** 2],
                "post": [1 / depth, 3 / depth],
            }
            assert row.means["pre"] == 1.5 * depth ** 2
            assert row.means["post"] == 2 / depth
            assert row.sample_sds["pre"] == pytest.approx(depth ** 2 / math.sqrt(2))
            assert row.sample_sds["post"] == pytest.approx(math.sqrt(2) / depth)
        assert result.slopes == pytest.approx({"pre": 2.0, "post": -1.0})
        assert result.slope_ses == pytest.approx({"pre": 0.0, "post": 0.0}, abs=1e-14)
        assert result.ratio_128_16 == pytest.approx({"pre": 64.0, "post": 0.125})
