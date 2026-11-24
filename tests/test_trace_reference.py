"""The tuning build (`reference`) of a numerical transfer: monomial factors compose across trace builds, an envelope's
factor is refused from a build other than the traced one (its branches' relative constants are open)."""
from functools import cache

import pytest
import torch
from torch import nn

from tensor_engine import ADAM, Mono, derive_for, parameterize, trace
from tensor_engine.errors import FrontendError
from tensor_engine.exponents import Envelope, coupled_axes, mono_min

# (outer, inner): merge's (fan-in, fan-out); A the reviewer's first trace, B the tuning proxy, C the target
A, B, C = {"outer": 16, "inner": 16}, {"outer": 16, "inner": 256}, {"outer": 256, "inner": 256}


class Hourglass(nn.Module):
    """`model_zoo.hourglass` as a module: ``merge`` reads the outer level into the inner one, ``split`` the reverse."""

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
        m = torch.tanh(self.W_b(torch.tanh(self.merge(h))))
        return self.W_out(torch.tanh(self.split(m) + h))


@cache
def _traced(outer: int, inner: int):
    traced = trace(Hourglass, lambda model: (torch.randn(8, 4),), None, {"x": "BF"},
                   axes={"outer": (outer, 2 * outer), "inner": (inner, 2 * inner)})
    return traced, parameterize(derive_for(traced.graph, ADAM), ADAM)


def _init_std(base, scale, reference) -> dict[str, float]:
    traced, rules = _traced(**base)
    return {name: value for name, _, value in traced.init_plan(Hourglass(**scale), rules, scale, reference=reference)}


def _lr(base, scale, reference) -> dict[str, float]:
    traced, rules = _traced(**base)
    return {group["name"]: group["lr"] for group in traced.param_groups(
        Hourglass(**scale), rules, scale, 1.0, 1e-8, reference=reference, base_betas=(0.9, 0.99))}


GROUPS = ("lr", "eps", "weight_decay", "one_minus_beta1", "one_minus_beta2")


@pytest.mark.parametrize("read, coefficient, setup", [(_init_std, "init_std", ("init_std",)), (_lr, "lr", GROUPS)],
                         ids=["init_std", "lr"])
def test_factors_compose_across_trace_builds_and_an_envelope_is_refused_from_another_build(read, coefficient, setup):
    """T(A, C) = T(A, B) T(B, C), each factor read from a trace at its first build (the proxy's value held fixed): it
    holds for every monomial coefficient; for an envelope of differently scaling branches the trace at A gives merge's
    init 1/4 where A -> B -> C gives 1 x 1/16, and the trace at A refuses B as the tuning build wherever a coefficient
    the setup reads (``setup``) is such an envelope along inner, the axis B moves."""
    traced, rules = _traced(**A)
    coupled = {label.removesuffix(f".{coefficient}") for label, c in traced.coefficients(rules, (coefficient,)).items()
               if coupled_axes(c)}
    if coefficient == "init_std":
        assert rules["merge.weight"].init_std == mono_min([Mono.of(outer="-1/2"), Mono.of(inner="1/2", outer=-1)])
        assert "merge.weight" in coupled
    at_a, at_b, at_c = (read(A, scale, A) for scale in (A, B, C))
    from_b = read(B, C, B)
    proxy = read(B, B, B)
    for name in at_a:
        composed = at_b[name] / at_a[name] * from_b[name] / proxy[name]
        assert (at_c[name] / at_a[name] == pytest.approx(composed, rel=1e-12)) == (name not in coupled), name
    assert any("inner" in coupled_axes(c) for c in traced.coefficients(rules, setup).values())
    with pytest.raises(FrontendError, match=r"its branches' relative constants are open .*trace at the build you"):
        read(A, C, B)


def test_the_reviewers_hourglass_numbers():
    """Merge's init factor: 1/4 from A to C, 1 from A to B, 1/16 from B to C (the trace at each first build)."""
    def merge(base, scale):
        return _init_std(base, scale, base)["merge.weight"] / _init_std(base, base, base)["merge.weight"]
    assert merge(A, C) == pytest.approx(1 / 4)
    assert merge(A, B) == pytest.approx(1)
    assert merge(B, C) == pytest.approx(1 / 16)


def test_a_reference_must_name_every_axis_its_coefficients_read():
    traced, rules = _traced(**A)
    with pytest.raises(ValueError, match="missing scaling axis 'inner'"):
        traced.init_plan(Hourglass(**C), rules, C, reference={"outer": 16})


def test_an_axis_every_branch_scales_alike_is_a_monomial_factor():
    """min(n^-1/2, m^1/2 n^-1) L^-1 is L^-1 times an envelope: L composes, n and m do not."""
    envelope = mono_min([Mono.of(n="-1/2", L=-1), Mono.of(m="1/2", n=-1, L=-1)])
    assert isinstance(envelope, Envelope)
    assert coupled_axes(envelope) == {"n", "m"}
    assert coupled_axes(Mono.of(n="-1/2")) == frozenset()


def test_a_monomial_coefficient_transfers_from_any_tuning_build():
    """One width axis: every coefficient is a monomial, so the tuning build is free and the factors are unchanged."""
    traced = trace(lambda width: Hourglass(width, width), lambda model: (torch.randn(8, 4),), (16, 32), {"x": "BF"})
    rules = parameterize(derive_for(traced.graph, ADAM), ADAM)
    assert not any(coupled_axes(c) for c in traced.coefficients(rules, ("init_std", *GROUPS)).values())
    model, scale = Hourglass(64, 64), {"width": 64}
    assert (traced.init_plan(model, rules, scale, reference={"width": 32})
            == traced.init_plan(model, rules, scale, reference=traced.bases))
