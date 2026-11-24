"""Numerical transfer from the build the base constants were tuned at (`Traced.check_tuned_at`), on an hourglass whose
merge / split inits are min envelopes over two independent widths (fan-in on one axis, fan-out on the other)."""
from functools import cache

import pytest
import torch
from torch import nn

from tensor_engine import ADAM, Envelope, FrontendError, derive_for, parameterize, trace

A, B, C = {"outer": 8, "inner": 8}, {"outer": 8, "inner": 128}, {"outer": 128, "inner": 128}


class Hourglass(nn.Module):
    def __init__(self, outer, inner):
        super().__init__()
        self.inp = nn.Linear(4, outer, bias=False)
        self.merge = nn.Linear(outer, inner, bias=False)
        self.split = nn.Linear(inner, outer, bias=False)
        self.out = nn.Linear(outer, 2, bias=False)

    def forward(self, x):
        h = torch.tanh(self.inp(x))
        return self.out(torch.tanh(self.split(torch.tanh(self.merge(h))) + h))


@cache
def _traced(reference: tuple[int, int]):
    outer, inner = reference
    traced = trace(Hourglass, lambda model: (torch.randn(2, 4),), None, {"x": "BF"},
                   axes={"outer": (outer, 2 * outer), "inner": (inner, 2 * inner)})
    return traced, parameterize(derive_for(traced.graph, ADAM), ADAM)


def _at(reference: dict, build: dict, tuned_at: dict) -> dict[str, float]:
    """Each parameter's init std and lr at ``build``, from the trace at ``reference``."""
    traced, rules = _traced((reference["outer"], reference["inner"]))
    model = Hourglass(**build)
    stds = {f"{name} std": value for name, _, value in traced.init_plan(model, rules, build, tuned_at=tuned_at)}
    groups = traced.param_groups(model, rules, build, base_lr=1.0, base_eps=1.0, base_betas=(0.9, 0.99),
                                 tuned_at=tuned_at)
    return stds | {f"{group['name']} lr": group["lr"] for group in groups}


def _monomial(label: str) -> bool:
    _, rules = _traced((A["outer"], A["inner"]))
    name, attribute = label.split()
    return not isinstance(getattr(rules[name], "init_std" if attribute == "std" else attribute), Envelope)


def test_monomial_factors_compose_across_trace_references():
    """T(A, C) = T(A, B) T(B, C), each factor from the trace at its own tuning build."""
    a_b, a_c, b_c = _at(A, B, A), _at(A, C, A), _at(B, C, B)
    a, b = _at(A, A, A), _at(B, B, B)
    composed = [label for label in a if _monomial(label)]
    assert {"merge.weight lr", "out.weight std"} <= set(composed)
    for label in composed:
        assert a_c[label] / a[label] == pytest.approx(a_b[label] / a[label] * b_c[label] / b[label], rel=1e-12)


def test_an_envelope_transfers_only_from_its_trace_reference():
    """The reviewer's hourglass: with merge's std tuned at B, a trace at A and one at B give different stds at C (the
    branches' relative constants are not derived), so a trace at A refuses tuning at B, and a trace at B serves it."""
    std = "merge.weight std"
    assert not _monomial(std)
    from_a = _at(A, C, A)[std] / _at(A, B, A)[std]
    from_b = _at(B, C, B)[std] / _at(B, B, B)[std]
    assert from_a != pytest.approx(from_b)
    for build, tuned_at, match in ((C, B, "trace at your tuning proxy"), (A, B, "trace at your tuning proxy"),
                                   (C, None, "pass tuned_at=")):
        with pytest.raises(FrontendError, match=match):
            _at(A, build, tuned_at)
    traced, rules = _traced((B["outer"], B["inner"]))
    traced.init_plan(Hourglass(**B), rules, B)     # at the reference itself nothing is transferred
