"""Conformance of rules on ordinary frontend modules, rather than GraphModel."""
from dataclasses import replace
from types import MethodType

import pytest
import torch
from torch import nn

from tensor_engine import ADAM, Mono, derive, parameterize
from tensor_engine.frontend import FrontendError, Traced, _MULTIPLIERS, multiplier, trace
from tensor_engine.graph import Graph
from tensor_engine.torch_optim import EngineOptimizer
from tensor_engine.validate import (UnsupportedMeasurementError, _change, _rms, expected_quantities, measured,
                                    module_conformance)
from tensor_engine.model_zoo.torch_models import GPT
from tensor_engine.primitives.keymask import objective

torch.fx.wrap("multiplier")


class BiaslessMLP(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.up = nn.Linear(16, width, bias=False)
        self.down = nn.Linear(width, 8, bias=False)

    def forward(self, x):
        return self.down(torch.relu(self.up(x)))


class DropoutMLP(BiaslessMLP):
    def __init__(self, width):
        super().__init__(width)
        self.dropout = nn.Dropout(0.5)

    def forward(self, x):
        return self.down(self.dropout(torch.relu(self.up(x))))


EXAMPLE = lambda model: (torch.randn(8, 16),)  # noqa: E731


def _case():
    traced = trace(BiaslessMLP, EXAMPLE, (16, 32), {"x": "BF"})
    derivation = derive(traced.graph)
    return traced, derivation, parameterize(derivation, ADAM)


GPT_EXAMPLE = lambda model: (torch.randint(0, 64, (2, 8)),)  # noqa: E731


def _gpt_case():
    def build(width, depth):
        model = GPT(width, n_layer=depth, block_size=8)
        for module in model.modules():
            if getattr(module, "bias", None) is not None:
                module.register_parameter("bias", None)
        return model

    traced = trace(build, GPT_EXAMPLE, None, {"idx": "BT"}, axes={"width": (16, 32), "depth": (1, 2)})
    derivation = derive(traced.graph)
    return build, traced, derivation, parameterize(derivation, ADAM)


@pytest.mark.slow
def test_user_module_conformance_small_frontend_model():
    traced, derivation, rules = _case()
    checks = module_conformance(BiaslessMLP, EXAMPLE, traced, derivation, rules, ADAM, seeds=8)
    assert checks["width"]
    assert expected_quantities(traced.graph) <= measured(checks["width"])
    assert not [str(check) for check in checks["width"] if check.exceeds(0.4)]


@pytest.mark.slow
def test_user_module_conformance_reports_unobservable_attention_intermediates():
    build, traced, derivation, rules = _gpt_case()
    with pytest.raises(UnsupportedMeasurementError, match="scaled_dot_product_attention_(scores|probs)"):
        module_conformance(build, GPT_EXAMPLE, traced, derivation, rules, ADAM,
                           ratios=(4, 8, 16), seeds=1)


@pytest.mark.slow
def test_user_module_conformance_lists_unobservable_attention_intermediates_when_allowed():
    build, traced, derivation, rules = _gpt_case()
    result = module_conformance(build, GPT_EXAMPLE, traced, derivation, rules, ADAM,
                                ratios=(4, 8, 16), seeds=1, allow_unobservable=True)
    listed = {(u.quantity, u.name) for u in result.unobservable}
    missing = expected_quantities(traced.graph) - measured(result["width"])
    assert listed and listed == missing
    assert {u.op for u in result.unobservable} <= {"softmax", "contract", "attend"}
    assert all(u.axis in result and u.reason for u in result.unobservable)
    assert all(check.quantity in ("forward", "grad", "param", "delta") for check in result["width"])


class AuxiliaryObjective(nn.Module):
    """A readout `aux` trained only by an `objective`-marked output, as a top-k indexer is."""

    def __init__(self, width):
        super().__init__()
        self.up = nn.Linear(16, width, bias=False)
        self.aux = nn.Linear(width, 8, bias=False)
        self.down = nn.Linear(width, 8, bias=False)

    def forward(self, x):
        h = torch.relu(self.up(x))
        objective(self.aux(h.detach()))
        return self.down(h)


def test_module_conformance_trains_objective_marked_outputs():
    traced = trace(AuxiliaryObjective, EXAMPLE, (16, 32), {"x": "BF"})
    derivation = derive(traced.graph)
    checks = module_conformance(AuxiliaryObjective, EXAMPLE, traced, derivation, parameterize(derivation, ADAM), ADAM,
                                seeds=1)["width"]
    assert expected_quantities(traced.graph) <= measured(checks)
    assert {c.name for c in checks if c.quantity == "param"} >= {"aux.weight"}


def test_masked_scores_do_not_move_and_do_not_make_the_change_nan():
    before = torch.tensor([[1.0, -torch.inf, 2.0], [-torch.inf, -torch.inf, 3.0]])
    after = before + torch.tensor([[0.5, 0.0, -0.5], [0.0, 0.0, 1.0]])
    assert _rms([_change(after, before)]) == pytest.approx(((0.25 + 0.25 + 1.0) / 3) ** 0.5)


def test_keys_entering_or_leaving_a_selection_are_left_out_of_the_change():
    before = torch.tensor([1.0, -torch.inf, 2.0])
    after = torch.tensor([1.5, 2.0, -torch.inf])
    assert _rms([_change(after, before)]) == pytest.approx(0.5)


@pytest.mark.slow
def test_user_module_conformance_never_hides_missing_checks_behind_wrong_rules():
    build, traced, derivation, wrong = _gpt_case()
    wrong = {name: replace(rule, multiplier=rule.multiplier + Mono.of(depth=-0.5))
             if name.endswith("proj.weight") else rule for name, rule in wrong.items()}
    with pytest.raises(UnsupportedMeasurementError, match="module measurement missing"):
        module_conformance(build, GPT_EXAMPLE, traced, derivation, wrong, ADAM,
                           ratios=(4, 8, 16), seeds=1)


@pytest.mark.parametrize("seeds", [0, -1, 1.5, True])
def test_user_module_conformance_requires_positive_integer_seeds(seeds):
    traced, derivation, rules = _case()
    with pytest.raises(ValueError, match="positive integer seed"):
        module_conformance(BiaslessMLP, EXAMPLE, traced, derivation, rules, ADAM, seeds=seeds)


def test_user_module_conformance_rejects_fractional_dimensions():
    traced, derivation, rules = _case()
    with pytest.raises(ValueError, match="fractional dimensions"):
        module_conformance(BiaslessMLP, EXAMPLE, traced, derivation, rules, ADAM,
                           ratios=(1, 1.1, 2))


def test_coord_check_cli_smoke(monkeypatch, capsys):
    import experiments.coord_check_frontend as cli

    monkeypatch.setitem(cli.PROBES, "mlp", type("Spec", (), {
        "build": staticmethod(BiaslessMLP), "example": staticmethod(EXAMPLE), "layouts": {"x": "BF"}})())
    monkeypatch.setattr("sys.argv", ["coord_check_frontend", "--arch", "mlp",
                                    "--widths", "7,29,56", "--seeds", "1", "--device", "cpu"])
    cli.main()
    output = capsys.readouterr().out
    assert "PASS: all 0 checks" not in output
    assert "PASS: all " in output


def test_user_module_conformance_sets_and_restores_marker_factors():
    class MarkedMLP(BiaslessMLP):
        def forward(self, x):
            return multiplier(super().forward(x), "branch")

    traced = trace(MarkedMLP, EXAMPLE, (16, 32), {"x": "BF"})
    derivation = derive(traced.graph)
    changed = replace(derivation, factors={"branch": Mono.of(width=1)})
    _MULTIPLIERS["branch"] = 17
    checks = module_conformance(MarkedMLP, EXAMPLE, traced, changed,
                                parameterize(derivation, ADAM), ADAM, seeds=1)
    assert any(check.exceeds(0.4) for check in checks["width"])
    assert _MULTIPLIERS["branch"] == 17
    _MULTIPLIERS.clear()


def test_set_multipliers_ignores_axes_used_only_by_free_module_factors():
    traced = Traced(Graph(), {"width": 4, "batch": 2}, multiplier_names=["mark"])
    _MULTIPLIERS.clear()
    traced.set_multipliers(
        {"mark": Mono.of(width=1), "unrelated_free": Mono.of(batch=1)},
        {"width": 8},
    )
    assert _MULTIPLIERS["mark"] == 2.0
    _MULTIPLIERS.clear()


@pytest.mark.slow
def test_user_module_conformance_detects_wrong_initialization():
    traced, derivation, rules = _case()
    wrong = dict(rules)
    wrong["up.weight"] = replace(wrong["up.weight"], init_std=wrong["up.weight"].init_std + Mono.of(width=1))
    checks = module_conformance(BiaslessMLP, EXAMPLE, traced, derivation, wrong, ADAM, seeds=8)
    assert any(check.exceeds(0.4) for check in checks["width"])


@pytest.mark.slow
def test_user_module_conformance_detects_wrong_width_update_exponent():
    traced, derivation, wrong = _case()
    wrong = {name: replace(rule, lr=rule.lr + Mono.of(width=1))
             if name == "up.weight" else rule for name, rule in wrong.items()}
    checks = module_conformance(BiaslessMLP, EXAMPLE, traced, derivation, wrong, ADAM,
                                ratios=(4, 8, 16), seeds=8)
    assert any(check.quantity == "delta" and check.exceeds(0.4) for check in checks["width"])


@pytest.mark.slow
def test_user_module_conformance_multiple_steps_and_explicit_cpu():
    traced, derivation, rules = _case()
    checks = module_conformance(BiaslessMLP, EXAMPLE, traced, derivation, rules, ADAM,
                                seeds=3, steps=2, device="cpu")
    assert checks["width"] and not [c for c in checks["width"] if c.exceeds(0.4)]


def test_keyword_width_build_convention_is_preserved():
    def build(*, width):
        return BiaslessMLP(width)

    traced = trace(build, EXAMPLE, None, {"x": "BF"}, axes={"width": (16, 32)})
    derivation = derive(traced.graph)
    checks = module_conformance(build, EXAMPLE, traced, derivation, parameterize(derivation, ADAM), ADAM,
                                seeds=1, device="cpu")
    assert checks["width"]


def test_keyword_module_conformance_keeps_non_build_scale_axes_fixed():
    built = []

    def build(*, width):
        built.append(width)
        return BiaslessMLP(width)

    traced = trace(build, EXAMPLE, None, {"x": "BF"}, axes={"width": (16, 32)},
                   scale_bases={"batch": 8, "tokens": 1024})
    seen_scales = []
    original_ratios = traced.ratios

    def record_ratios(self, scale, required=None):
        seen_scales.append(dict(scale))
        return original_ratios(scale, required)

    traced.ratios = MethodType(record_ratios, traced)
    derivation = derive(traced.graph)
    checks = module_conformance(build, EXAMPLE, traced, derivation,
                                parameterize(derivation, ADAM), ADAM, seeds=1)

    assert checks["width"]
    assert set(built) == {16, 32, 64}
    assert seen_scales
    assert all(scale["batch"] == 8 and scale["tokens"] == 1024 for scale in seen_scales)
    assert {scale["width"] for scale in seen_scales} == {16, 32, 64}


def test_user_module_conformance_handles_dropout_with_eval_probes():
    traced = trace(DropoutMLP, EXAMPLE, (16, 32), {"x": "BF"})
    derivation = derive(traced.graph)
    checks = module_conformance(DropoutMLP, EXAMPLE, traced, derivation,
                                parameterize(derivation, ADAM), ADAM, seeds=3, steps=2)
    assert checks["width"] and not [c for c in checks["width"] if c.exceeds(0.4)]


@pytest.mark.parametrize("groups", [2, "depthwise"])
def test_user_module_conformance_covers_grouped_convolution(groups):
    class GroupedConv(nn.Module):
        def __init__(self, width):
            super().__init__()
            count = width if groups == "depthwise" else groups
            self.conv = nn.Conv2d(width, width, 3, padding=1, groups=count, bias=False)

        def forward(self, x):
            return self.conv(x)

    example = lambda model: (torch.randn(2, model.conv.in_channels, 4, 4),)  # noqa: E731
    traced = trace(GroupedConv, example, (8, 16), {"x": "BCHW"}, check=False)
    derivation = derive(traced.graph)
    checks = module_conformance(GroupedConv, example, traced, derivation,
                                parameterize(derivation, ADAM), ADAM, seeds=3)
    assert expected_quantities(traced.graph) <= measured(checks["width"])
    assert not [check for check in checks["width"] if check.exceeds(0.4)]


class ReluBlock(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.proj = nn.Linear(width, width, bias=False)

    def forward(self, x):
        return x + torch.relu(self.proj(x))


class ReluStack(nn.Module):
    def __init__(self, width, depth):
        super().__init__()
        self.blocks = nn.ModuleList(ReluBlock(width) for _ in range(depth))

    def forward(self, x):
        for block in self.blocks:
            x = block(x)
        return torch.relu(x)


class ExtraReluBlock(ReluBlock):
    def forward(self, x):
        return torch.relu(super().forward(x))


class UnequalReluStack(nn.Module):
    def __init__(self, width, depth):
        super().__init__()
        self.blocks = nn.ModuleList([ExtraReluBlock(width)] + [ReluBlock(width) for _ in range(depth - 1)])

    def forward(self, x):
        for block in self.blocks:
            x = block(x)
        return x


def test_user_module_conformance_rejects_unequal_stack_blocks():
    example = lambda model: (torch.randn(2, 4, model.blocks[0].proj.in_features),)  # noqa: E731
    with pytest.raises(FrontendError, match="added blocks do not execute the same operations as the base block"):
        trace(UnequalReluStack, example, None, {"x": "BTF"},
              axes={"width": (8, 16), "depth": (1, 2)})


@pytest.mark.slow
def test_user_module_conformance_measures_depth_stream_and_detects_wrong_multiplier():
    example = lambda model: (torch.randn(2, 4, model.blocks[0].proj.in_features),)  # noqa: E731
    traced = trace(ReluStack, example, None, {"x": "BTF"}, axes={"width": (8, 16), "depth": (1, 2)})
    derivation = derive(traced.graph)
    rules = parameterize(derivation, ADAM)
    checks = module_conformance(ReluStack, example, traced, derivation, rules, ADAM,
                                ratios=(4, 8, 16), seeds=8)
    assert expected_quantities(traced.graph) <= measured(checks["depth"])
    assert not [check for check in checks["depth"] if check.exceeds(0.4)]
    wrong = {name: replace(rule, multiplier=rule.multiplier + Mono.of(depth=-0.5))
             if name.endswith("proj.weight") else rule for name, rule in rules.items()}
    wrong_checks = module_conformance(ReluStack, example, traced, derivation, wrong, ADAM,
                                      ratios=(4, 8, 16), seeds=8)
    assert any(check.quantity == "delta" and check.exceeds(0.4) for check in wrong_checks["depth"])


def test_engine_optimizer_matches_torch_adam_on_frontend_groups():
    traced, derivation, rules = _case()
    models = [BiaslessMLP(32), BiaslessMLP(32)]
    torch.manual_seed(0)
    traced.init_(models[0], rules, {"width": 32})
    models[1].load_state_dict(models[0].state_dict())
    for model in models:
        traced.apply_multipliers(model, rules, {"width": 32}, factors=derivation.factors)
    x = torch.randn(8, 16)
    for model in models:
        model(x).sum().backward()
    groups = [traced.param_groups(model, rules, {"width": 32}, 1e-3, 1e-4, optimizer=ADAM) for model in models]
    EngineOptimizer(groups[0]).step()
    torch.optim.Adam(groups[1]).step()
    for left, right in zip(models[0].parameters(), models[1].parameters()):
        torch.testing.assert_close(left, right)


def test_user_module_conformance_executes_rounded_integer_widths():
    traced = trace(BiaslessMLP, EXAMPLE, (7, 14), {"x": "BF"})
    derivation = derive(traced.graph)
    built = []

    def build(width):
        built.append(width)
        return BiaslessMLP(width)

    module_conformance(build, EXAMPLE, traced, derivation, parameterize(derivation, ADAM), ADAM,
                       ratios=(1, 61 / 7, 16), seeds=1)
    assert sorted(set(built)) == [7, 61, 112]
