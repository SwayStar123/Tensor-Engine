"""Each numerical value's anchor: optimizer values move from ``reference`` (the tuning build), init stds, gauge
multipliers and derived factors from the traced build; an envelope moves by one factor only where every branch does
(`exponents.moved`), else its open branch constants refuse it."""
from dataclasses import replace
from functools import cache

import pytest
import torch
from torch import nn

from tensor_engine import ADAM, Mono, coefficient_premises, derive_for, parameterize, trace
from tensor_engine.codegen import generate
from tensor_engine.errors import OpenBranchConstants
from tensor_engine.exponents import ONE, Envelope, mono_max, mono_min, moved
from tensor_engine.frontend import _MULTIPLIERS, multiplier
from tensor_engine.parameterization import UnitInit

# (outer, inner) = merge's (fan-in, fan-out): A a first trace, B the tuning proxy, C the target
A, B, C = {"outer": 16, "inner": 16}, {"outer": 16, "inner": 256}, {"outer": 256, "inner": 256}
BETAS = (0.9, 0.99)


class Hourglass(nn.Module):
    """`model_zoo.hourglass` as a module, with multiplier markers on merge's and split's outputs."""

    def __init__(self, outer: int, inner: int):
        super().__init__()
        sizes = {"W_in": (4, outer), "W_a": (outer, outer), "merge": (outer, inner), "W_b": (inner, inner),
                 "split": (inner, outer), "W_out": (outer, 2)}
        for name, (fan_in, fan_out) in sizes.items():
            layer = nn.Linear(fan_in, fan_out, bias=False)
            nn.init.normal_(layer.weight, std=fan_in ** -0.5)
            setattr(self, name, layer)

    def forward(self, x):
        h = torch.tanh(self.W_a(torch.tanh(self.W_in(x))))
        m = torch.tanh(self.W_b(torch.tanh(multiplier(self.merge(h), "merged"))))
        return self.W_out(torch.tanh(multiplier(self.split(m), "split_out") + h))


@cache
def _traced(outer: int, inner: int):
    traced = trace(Hourglass, lambda model: (torch.randn(8, 4),), None, {"x": "BF"},
                   axes={"outer": (outer, 2 * outer), "inner": (inner, 2 * inner)})
    return traced, derive_for(traced.graph, ADAM)


def _groups(traced, rules, scale, reference, model=None, **kwargs) -> dict[str, dict]:
    groups = traced.param_groups(model or Hourglass(**scale), rules, scale, 1.0, 1.0, reference=reference,
                                 base_betas=BETAS, **kwargs)
    return {group["name"]: group for group in groups}


def _init(traced, rules, scale) -> dict[str, float]:
    return {name: value for name, _, value in traced.init_plan(Hourglass(**scale), rules, scale)}


def test_optimizer_values_are_the_base_constants_at_the_reference():
    """lr ∝ width^-1, traced at 16, tuned at 32: the base lr at 32, base / 2 at 64 (not base / 4)."""
    traced = trace(lambda width: Hourglass(width, width), lambda model: (torch.randn(8, 4),), (16, 32), {"x": "BF"})
    rules = parameterize(derive_for(traced.graph, ADAM), ADAM)
    assert rules["W_a.weight"].lr == Mono.of(width=-1)
    for width, lr in ((32, 3e-3), (64, 1.5e-3)):
        groups = traced.param_groups(Hourglass(width, width), rules, {"width": width}, 3e-3, 1e-8,
                                     reference={"width": 32}, base_betas=BETAS)
        assert next(g for g in groups if g["name"] == "W_a.weight")["lr"] == pytest.approx(lr, rel=1e-12)
    with pytest.raises(ValueError, match="missing scaling axis 'width'"):
        traced.param_groups(Hourglass(64, 64), rules, {"width": 64}, 3e-3, 1e-8, reference={}, base_betas=BETAS)


def test_an_envelope_eps_moves_from_the_reference_where_every_branch_moves_alike():
    """merge's eps min(inner^-1, (inner outer)^-1/2): A -> C scales both by 1/16; B -> C moves them by 1 and 1/4, so
    the factor rests on their open constants and is refused by name."""
    traced, d = _traced(**A)
    rules = parameterize(d, ADAM)
    assert rules["merge.weight"].eps == mono_min([Mono.of(inner=-1), Mono.of(inner="-1/2", outer="-1/2")])
    assert _groups(traced, rules, C, A)["merge.weight"]["eps"] == pytest.approx(1 / 16, rel=1e-12)
    with pytest.raises(OpenBranchConstants, match=r"merge\.weight\.eps = .*\(0\.25 to 1\)"):
        _groups(traced, rules, C, B)


def test_hourglass_init_moves_from_the_traced_build_only_where_its_branches_agree():
    """merge's init min(outer^-1/2, inner^1/2 / outer) from the traced build: A -> C is 1/4 (both branches); A -> B
    moves them by 1 and 4, B -> C by 1/16 and 1/4: refused (normalising them at the trace gave 1 x 1/16, not 1/4)."""
    traced_a, d = _traced(**A)
    rules = parameterize(d, ADAM)
    assert _init(traced_a, rules, C)["merge.weight"] / _init(traced_a, rules, A)["merge.weight"] == pytest.approx(1 / 4)
    with pytest.raises(OpenBranchConstants, match=r"merge\.weight\.init_std = .*\(1 to 4\)"):
        _init(traced_a, rules, B)
    traced_b, d = _traced(**B)
    with pytest.raises(OpenBranchConstants, match=r"merge\.weight\.init_std = .*\(0\.0625 to 0\.25\)"):
        _init(traced_b, parameterize(d, ADAM), C)


def test_param_groups_check_only_the_coefficients_they_read():
    """A weight decay envelope that does not factor is not read without a base weight decay; a frozen parameter's
    eps is not read at all."""
    traced, d = _traced(**A)
    rules = parameterize(d, ADAM)
    apart = {**rules, "W_a.weight": replace(rules["W_a.weight"], weight_decay=mono_min([Mono.of(inner=1), Mono.of(outer=2)]))}
    assert _groups(traced, apart, C, A)["W_a.weight"]["weight_decay"] == 0.0
    with pytest.raises(OpenBranchConstants, match=r"W_a\.weight\.weight_decay"):
        _groups(traced, apart, C, A, base_weight_decay=0.1)
    model = Hourglass(**C)
    for name in ("merge", "W_b", "split"):
        getattr(model, name).weight.requires_grad_(False)
    assert _groups(traced, rules, C, B, model).keys() == {"W_in.weight", "W_a.weight", "W_out.weight"}


def test_gauge_multipliers_move_from_the_traced_build():
    """A multiplier carrying merge's init envelope (as `UnitInit` moves it): 1/4 at C, refused at B before any change."""
    traced, d = _traced(**A)
    rules = parameterize(d, ADAM)
    rules = {**rules, "merge.weight": replace(rules["merge.weight"], multiplier=rules["merge.weight"].init_std)}
    assert parameterize(d, ADAM, UnitInit())["merge.weight"].multiplier == rules["merge.weight"].multiplier
    model = Hourglass(**C)
    traced.apply_multipliers(model, rules, C, factors=d.factors)
    assert model.merge.parametrizations.weight[0].value == pytest.approx(1 / 4)
    model = Hourglass(**B)
    with pytest.raises(OpenBranchConstants, match=r"merge\.weight\.multiplier = .*\(1 to 4\)"):
        traced.apply_multipliers(model, rules, B, factors=d.factors)
    assert not any(hasattr(module, "parametrizations") for module in model.modules())


def test_derived_factors_move_from_the_traced_build():
    traced, _ = _traced(**A)
    apart = {"merged": mono_max([Mono.of(outer=1), Mono.of(inner=1)]), "split_out": ONE}
    traced.set_multipliers(apart, {"outer": 32, "inner": 32})
    assert _MULTIPLIERS["merged"] == pytest.approx(2)
    with pytest.raises(OpenBranchConstants, match="merged"):
        traced.set_multipliers(apart, B)


def test_generate_renders_reference_relative_groups_and_refuses_what_setup_refuses():
    traced, d = _traced(**A)
    rules = parameterize(d, ADAM)
    model = Hourglass(**C)
    common = dict(premises=coefficient_premises(d), numeric_scales=d.numeric_scales, base_betas=BETAS,
                  factors=d.factors)
    code = generate(traced, model, rules, C, 1.0, 1.0, reference=A, **common)
    assert {g["name"]: g["eps"] for g in code.groups}["merge.weight"] == pytest.approx(1 / 16, rel=1e-12)
    with pytest.raises(OpenBranchConstants, match=r"merge\.weight\.eps"):
        generate(traced, model, rules, C, 1.0, 1.0, reference=B, **common)


def test_moved_takes_the_joint_move_of_every_branch():
    """max(n, m) doubling both moves by 2 though its branches' exponents differ on both axes; a factor every branch
    shares pulls through a nested envelope; a branch the normal form drops (min(n^-1, n^-1/2) = n^-1) is not read."""
    both = mono_max([Mono.of(n=1), Mono.of(m=1)])
    assert isinstance(both, Envelope)
    assert moved(both, {"n": 2, "m": 2}, "x") == pytest.approx(2)
    with pytest.raises(OpenBranchConstants, match=r"x = max\(.*\(1 to 2\)"):
        moved(both, {"n": 2, "m": 1}, "x")
    nested = mono_min([Mono.of(a=1), mono_max([Mono.of(b=1), Mono.of(c=1)])]) + Mono.of(L=-1)
    assert moved(nested, {"a": 1, "b": 1, "c": 1, "L": 4}, "x") == pytest.approx(1 / 4)
    assert moved(nested, {"a": 3, "b": 3, "c": 3, "L": 3}, "x") == pytest.approx(1)
    with pytest.raises(OpenBranchConstants):
        moved(nested, {"a": 3, "b": 1, "c": 1, "L": 1}, "x")
    assert mono_min([Mono.of(n=-1), Mono.of(n="-1/2")]) == Mono.of(n=-1)
