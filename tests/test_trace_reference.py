"""Each numerical value's anchor: optimizer values move from ``reference`` (the tuning build), init stds, gauge
multipliers and derived factors from the traced build; an envelope moves by one factor only where every branch does
(`exponents.moved`), else its open branch constants refuse it."""
from dataclasses import replace
from fractions import Fraction
from functools import cache

import pytest
import torch
from torch import nn

from tensor_engine import ADAM, Mono, coefficient_premises, derive_for, parameterize, trace
from tensor_engine.codegen import generate
from tensor_engine.errors import OpenBranchConstants
from tensor_engine.exponents import ONE, Envelope, mono_max, mono_min, moved
from tensor_engine import frontend
from tensor_engine.frontend import multiplier
from tensor_engine.parameterization import UnitInit, factor_branches

# (outer, inner) = merge's (fan-in, fan-out): A a first trace, B the tuning proxy, C the target
A, B, C = {"outer": 16, "inner": 16}, {"outer": 16, "inner": 256}, {"outer": 256, "inner": 256}
pytestmark = pytest.mark.usefixtures("isolated_markers")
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


def _hourglass(outer: int, inner: int, frozen: tuple[str, ...] = ()) -> Hourglass:
    model = Hourglass(outer, inner)
    for name in frozen:
        getattr(model, name).weight.requires_grad_(False)
    return model


@cache
def _traced(outer: int, inner: int, frozen: tuple[str, ...] = ()):
    traced = trace(lambda outer, inner: _hourglass(outer, inner, frozen), lambda model: (torch.randn(8, 4),), None,
                   {"x": "BF"}, axes={"outer": (outer, 2 * outer), "inner": (inner, 2 * inner)})
    return traced, derive_for(traced.graph, ADAM)


def _applied(traced, d, rules, scale, model=None) -> nn.Module:
    """``model`` (default: the module at ``scale``) with the rules' multipliers applied and the markers set, which groups
    and init need."""
    model = model or Hourglass(**scale)
    traced.set_multipliers(d.factors, scale, factor_branches(d))
    traced.apply_multipliers(model, rules, scale, factors=d.factors, branches=factor_branches(d))
    return model


def _groups(traced, d, rules, scale, reference, model=None, **kwargs) -> dict[str, dict]:
    groups = traced.param_groups(_applied(traced, d, rules, scale, model), rules, scale, 1.0, 1.0,
                                 reference=reference, base_betas=BETAS, stock=True, **kwargs)
    return {group["name"]: group for group in groups}


def _init(traced, rules, scale) -> dict[str, float]:
    return {name: value for name, _, value in traced.init_plan(Hourglass(**scale), rules, scale)}


def test_optimizer_values_are_the_base_constants_at_the_reference():
    """lr ∝ width^-1, traced at 16, tuned at 32: the base lr at 32, base / 2 at 64 (not base / 4)."""
    traced = trace(lambda width: Hourglass(width, width), lambda model: (torch.randn(8, 4),), (16, 32), {"x": "BF"})
    d = derive_for(traced.graph, ADAM)
    rules = parameterize(d, ADAM)
    assert rules["W_a.weight"].lr == Mono.of(width=-1)
    for width, lr in ((32, 3e-3), (64, 1.5e-3)):
        groups = traced.param_groups(_applied(traced, d, rules, {"width": width}, Hourglass(width, width)), rules,
                                     {"width": width}, 3e-3, 1e-8, reference={"width": 32}, base_betas=BETAS,
                                     stock=True)
        assert next(g for g in groups if g["name"] == "W_a.weight")["lr"] == pytest.approx(lr, rel=1e-12)
    with pytest.raises(ValueError, match="missing scaling axis 'width'"):
        traced.param_groups(_applied(traced, d, rules, {"width": 64}, Hourglass(64, 64)), rules, {"width": 64}, 3e-3,
                            1e-8, reference={}, base_betas=BETAS, stock=True)


def test_an_envelope_eps_moves_from_the_reference_where_every_branch_moves_alike():
    """W_b's eps min(inner^-1, outer^-1): A -> C scales both by 1/16; B -> C moves them by 1 and 1/16, so the factor
    rests on their open constants and is refused by name (merge frozen: its lr envelope would be refused first)."""
    traced, d = _traced(**A, frozen=("merge",))
    rules = parameterize(d, ADAM)
    assert rules["W_b.weight"].eps == mono_min([Mono.of(inner=-1), Mono.of(outer=-1)])
    model = _hourglass(**C, frozen=("merge",))
    assert _groups(traced, d, rules, C, A, model)["W_b.weight"]["eps"] == pytest.approx(1 / 16, rel=1e-12)
    with pytest.raises(OpenBranchConstants, match=r"W_b\.weight\.eps = .*\(0\.0625 to 1\)"):
        _groups(traced, d, rules, C, B, _hourglass(**C, frozen=("merge",)))


def test_hourglass_init_moves_from_the_traced_build_only_where_its_branches_agree():
    """split's init max(inner^-1/2, outer^1/2 / inner) from the traced build: A -> C is 1/4 (both branches); A -> B
    moves them by 1/4 and 1/16, B -> C by 1 and 4: refused (normalising them at the trace gave 1/16 x 4, not 1/4)."""
    traced_a, d = _traced(**A)
    rules = parameterize(d, ADAM)
    assert rules["split.weight"].init_std == mono_max([Mono.of(inner="-1/2"), Mono.of(inner=-1, outer="1/2")])
    assert _init(traced_a, rules, C)["split.weight"] / _init(traced_a, rules, A)["split.weight"] == pytest.approx(1 / 4)
    with pytest.raises(OpenBranchConstants, match=r"split\.weight\.init_std = .*\(0\.0625 to 0\.25\)"):
        _init(traced_a, rules, B)
    traced_b, d = _traced(**B)
    with pytest.raises(OpenBranchConstants, match=r"split\.weight\.init_std = .*\(1 to 4\)"):
        _init(traced_b, parameterize(d, ADAM), C)


def test_param_groups_check_only_the_coefficients_they_read():
    """A weight decay that does not factor, or reads an axis neither build names, is not read without a base weight
    decay; a frozen parameter's eps is not read at all."""
    traced, d = _traced(**A)
    rules = parameterize(d, ADAM)
    for decay, refusal in ((mono_min([Mono.of(inner=1), Mono.of(outer=2)]), OpenBranchConstants),
                           (Mono.of(batch=1), ValueError)):
        read = {**rules, "W_a.weight": replace(rules["W_a.weight"], weight_decay=decay)}
        assert _groups(traced, d, read, C, A)["W_a.weight"]["weight_decay"] == 0.0
        with pytest.raises(refusal, match=r"W_a\.weight\.weight_decay"):
            _groups(traced, d, read, C, A, base_weight_decay=0.1)
    frozen, frozen_d = _traced(**A, frozen=("merge", "W_b", "split"))     # the target's trainability is the trace's
    model = _hourglass(**C, frozen=("merge", "W_b", "split"))
    unread = {**parameterize(frozen_d, ADAM), "W_b.weight": replace(rules["W_b.weight"], eps=Mono.of(batch=1))}
    frozen.set_multipliers(frozen_d.factors, C, factor_branches(frozen_d))
    groups = frozen.param_groups(model, unread, C, 1.0, 1.0, reference=B, base_betas=BETAS, stock=True)
    assert {group["name"] for group in groups} == {"W_in.weight", "W_a.weight", "W_out.weight"}


def test_gauge_multipliers_move_from_the_traced_build():
    """A multiplier carrying split's init envelope (as `UnitInit` moves it): 1/4 at C, refused at B before any
    change."""
    traced, d = _traced(**A)
    rules = parameterize(d, ADAM)
    rules = {**rules, "split.weight": replace(rules["split.weight"], multiplier=rules["split.weight"].init_std)}
    assert parameterize(d, ADAM, UnitInit())["split.weight"].multiplier == rules["split.weight"].multiplier
    model = Hourglass(**C)
    traced.apply_multipliers(model, rules, C, factors=d.factors, branches=factor_branches(d))
    assert model.split.parametrizations.weight[0].value == pytest.approx(1 / 4)
    model = Hourglass(**B)
    with pytest.raises(OpenBranchConstants, match=r"split\.weight\.multiplier = .*\(0\.0625 to 0\.25\)"):
        traced.apply_multipliers(model, rules, B, factors=d.factors, branches=factor_branches(d))
    assert not any(hasattr(module, "parametrizations") for module in model.modules())


def test_a_parameter_multiplier_off_one_must_be_applied_before_init_and_groups_under_a_plain_gauge():
    """Merge's multiplier carrying its init envelope (1/4 at C): init and groups refuse a model without it applied,
    naming the parameter, and run once `apply_multipliers` has."""
    traced, d = _traced(**A)
    rules = parameterize(d, ADAM)
    rules = {**rules, "merge.weight": replace(rules["merge.weight"], multiplier=rules["merge.weight"].init_std)}
    traced.set_multipliers(d.factors, C, factor_branches(d))
    model = Hourglass(**C)
    with pytest.raises(ValueError, match=r"multipliers \['merge\.weight'\] that `apply_multipliers` may set"):
        traced.init_(model, rules, C)
    with pytest.raises(ValueError, match=r"multipliers \['merge\.weight'\] that `apply_multipliers` may set"):
        traced.param_groups(model, rules, C, 1.0, 1.0, reference=A, base_betas=BETAS, stock=True)
    traced.apply_multipliers(model, rules, C, factors=d.factors, branches=factor_branches(d))
    traced.init_(model, rules, C)
    assert traced.param_groups(model, rules, C, 1.0, 1.0, reference=A, base_betas=BETAS, stock=True)


def test_unit_factors_check_each_rule_coefficient_beside_a_factor_of_its_name():
    """Under `UnitInit` split's multiplier is an envelope: a derived factor named ``split.weight.multiplier`` does not
    stand in for its check."""
    traced, d = _traced(**A)
    shadow = replace(d, factors={**d.factors, "split.weight.multiplier": ONE})
    with pytest.raises(OpenBranchConstants, match=r"split\.weight\.multiplier = max\("):
        traced.unit_factors(Hourglass(**B), parameterize(d, ADAM, UnitInit()), traced.ratios(B), shadow, 1)


def test_derived_factors_move_from_the_traced_build(monkeypatch):
    monkeypatch.setattr(frontend, "_MULTIPLIERS", {})
    traced, d = _traced(**A)
    apart = {"merged": mono_max([Mono.of(outer=1), Mono.of(inner=1)]), "split_out": ONE}
    traced.set_multipliers(apart, {"outer": 32, "inner": 32}, factor_branches(d))
    assert frontend._MULTIPLIERS["merged"] == pytest.approx(2)
    with pytest.raises(OpenBranchConstants, match="merged"):
        traced.set_multipliers(apart, B, factor_branches(d))


def test_generate_renders_groups_from_a_reference_off_the_trace():
    """Traced at 16, tuned at 32, rendered at 64: W_a's lr width^-1 is the base / 2, its init the traced std / 2."""
    traced = trace(lambda width: Hourglass(width, width), lambda model: (torch.randn(8, 4),), (16, 32), {"x": "BF"})
    d = derive_for(traced.graph, ADAM)
    rules = parameterize(d, ADAM)
    code = generate(traced, Hourglass(64, 64), rules, {"width": 64}, 3e-3, 1e-8, reference={"width": 32},
                    premises=coefficient_premises(d), base_betas=BETAS,
                    factors=d.factors, branches=factor_branches(d), derivation=d)
    assert {g["name"]: g["lr"] for g in code.groups}["W_a.weight"] == pytest.approx(1.5e-3, rel=1e-12)
    init = {name: value for name, _, value in code.init}
    assert rules["W_a.weight"].init_std == Mono.of(width="-1/2")
    assert init["W_a.weight"] == pytest.approx(traced.base_init["W_a.weight"][1] / 2, rel=1e-12)


def test_generate_renders_reference_relative_groups_and_refuses_what_setup_refuses():
    traced, d = _traced(**A)
    rules = parameterize(d, ADAM)
    model = Hourglass(**C)
    common = dict(premises=coefficient_premises(d), base_betas=BETAS,
                  factors=d.factors, branches=factor_branches(d), derivation=d)
    code = generate(traced, model, rules, C, 1.0, 1.0, reference=A, **common)
    assert {g["name"]: g["eps"] for g in code.groups}["merge.weight"] == pytest.approx(1 / 16, rel=1e-12)
    with pytest.raises(OpenBranchConstants, match=r"merge\.weight\.lr = .*\(0\.0625 to 0\.25\)"):
        generate(traced, model, rules, C, 1.0, 1.0, reference=B, **common)


def test_moved_takes_the_joint_move_of_every_branch():
    """max(n, m) doubling both moves by 2 though its branches' exponents differ on both axes; a factor every branch
    shares pulls through a nested envelope; a branch the normal form drops (min(n^-1, n^-1/2) = n^-1) is not read."""
    both = mono_max([Mono.of(n=1), Mono.of(m=1)])
    assert isinstance(both, Envelope)
    assert moved(both, {"n": 2, "m": 2}, "x") == pytest.approx(2)
    with pytest.raises(OpenBranchConstants, match=r"x = max\(.*\(1 to 2\)"):
        moved(both, {"n": 2, "m": 1}, "x")
    with pytest.raises(OpenBranchConstants, match=r"x = max\("):       # equal to 1e-9, not exactly
        moved(both, {"n": 1, "m": Fraction(2000000001, 2000000000)}, "x")
    assert moved(mono_min([Mono.of(n=1), Mono.of(m=2)]), {"n": 4, "m": 2}, "x") == 4     # unequal axis ratios
    nested = mono_min([Mono.of(a=1), mono_max([Mono.of(b=1), Mono.of(c=1)])]) + Mono.of(L=-1)
    assert moved(nested, {"a": 1, "b": 1, "c": 1, "L": 4}, "x") == pytest.approx(1 / 4)
    assert moved(nested, {"a": 3, "b": 3, "c": 3, "L": 3}, "x") == pytest.approx(1)
    with pytest.raises(OpenBranchConstants):
        moved(nested, {"a": 3, "b": 1, "c": 1, "L": 1}, "x")
    assert mono_min([Mono.of(n=-1), Mono.of(n="-1/2")]) == Mono.of(n=-1)


def test_a_constant_factor_is_checked_against_the_branch_of_the_row_it_feeds():
    """A derived factor with no axes (merged held at 1 here) still feeds rows a floored divisor's crossover can end:
    its branch is checked like a moving factor's, and passing no branches is refused."""
    from tensor_engine.errors import DerivationError
    from tensor_engine.parameterization import PastCrossover
    traced, d = _traced(**A)
    rules = parameterize(d, ADAM)
    d = replace(d, factors={**d.factors, "merged": ONE})
    ended = PastCrossover(("factor",), "merged", "outer", "past", 1.0, "eps-free", Fraction(0),
                          (("outer", Fraction(1)),))
    branches = {**factor_branches(d), "merged": (ended,)}
    with pytest.raises(DerivationError, match="derived factors at ratios"):
        traced.apply_multipliers(Hourglass(**C), rules, C, factors=d.factors, branches=branches)
    with pytest.raises(ValueError, match="pass branches=factor_branches"):
        traced.apply_multipliers(Hourglass(**C), rules, C, factors=d.factors)
