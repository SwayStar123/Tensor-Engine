"""Module conformance's class checks (a class's own step, its decay, its eps against the measured gradient) and the
coverage map of every emitted coefficient (`tensor_engine.coverage`, `verification.conformed`)."""
from dataclasses import replace

import pytest
import torch
from torch import nn

from tensor_engine import ADAM, Mono, derive_for, parameterize
from tensor_engine.coverage import Status, coverage
from tensor_engine.frontend import trace
from tensor_engine.validate import fired, module_conformance
from tensor_engine.verification import Level, conformed, summary

# finite-size allowance of these tiny stacks (2 .. 8 blocks of width 32): as tests/test_module_conformance.py's
ALLOWANCE = 0.4
SEEDS = 6
DEPTH = {"depth": (2, 4, 8)}
EXAMPLE = lambda model: (torch.randn(16, 8),)  # noqa: E731


def _branch(width):
    return nn.Sequential(nn.Linear(width, 2 * width, bias=False), nn.ReLU(), nn.Linear(2 * width, width, bias=False))


class Block(nn.Module):
    """Two residual branches; post-norm (BERT's ``x = LN(x + f(x))``) or pre-norm (``x = x + f(LN(x))``)."""

    def __init__(self, width, post):
        super().__init__()
        self.f1, self.f2, self.post = _branch(width), _branch(width), post
        self.n1, self.n2 = nn.LayerNorm(width, bias=False), nn.LayerNorm(width, bias=False)

    def forward(self, x):
        if self.post:
            return self.n2(x + self.f2(self.n1(x + self.f1(x))))
        x = x + self.f1(self.n1(x))
        return x + self.f2(self.n2(x))


class Stack(nn.Module):
    def __init__(self, depth, post, width=32):
        super().__init__()
        self.inp = nn.Linear(8, width, bias=False)
        self.blocks = nn.ModuleList(Block(width, post) for _ in range(depth))
        self.norm, self.head = nn.LayerNorm(width, bias=False), nn.Linear(width, 4, bias=False)

    def forward(self, x):
        x = self.inp(x)
        for block in self.blocks:
            x = block(x)
        return self.head(self.norm(x))


@pytest.fixture(scope="module", params=[False, True], ids=["pre", "post"])
def stack(request):
    build = lambda depth: Stack(depth, request.param)  # noqa: E731
    traced = trace(build, EXAMPLE, None, {"x": "BF"}, axes={"depth": (1, 2)})
    derivation = derive_for(traced.graph, ADAM)
    return request.param, build, traced, derivation, parameterize(derivation, ADAM)


def _measure(stack, rules=None):
    _, build, traced, derivation, rendered = stack
    rules = rendered if rules is None else rules
    return module_conformance(build, EXAMPLE, traced, derivation, rules, ADAM, ratios=DEPTH, seeds=SEEDS)


def _fired(result, quantity):
    return {line.split()[1] for line in fired(result["depth"], ALLOWANCE) if line.split()[0] == quantity}


@pytest.fixture(scope="module")
def measured(stack):
    return _measure(stack)


def test_every_stepped_class_gets_a_step_an_eps_and_a_decay_check(stack, measured):
    """Each class with a step has a step and an eps check, and a decay check unless its init is zero (then listed)."""
    *_, derivation, rules = stack
    stepped = {name for name, rule in rules.items() if rule.lr is not None}
    checked = {q: {c.name for c in measured["depth"] if c.quantity == q} for q in ("step", "eps", "decay")}
    assert checked["step"] == checked["eps"] == checked["decay"] == stepped


def test_class_steps_fire_on_post_norm_blocks_and_not_on_pre_norm_ones(stack, measured):
    """The null: on the pre-norm stack no class's own step outgrows the whole step's change. On the post-norm stack the
    gain of the norm after each block's last add steps at L^0 and moves the output like L (measured +1.1; P420 B1's
    post-add norm gains); the first branch's gradient falls below its derived one, so its eps, sized at the derived
    one, fires (B1's fc1 eps)."""
    post, *_ = stack
    found = {q: _fired(measured, q) for q in ("step", "eps", "decay")}
    assert found == ({"step": {"blocks.0.n2.weight"}, "eps": {"blocks.0.f1.0.weight", "blocks.0.f1.2.weight"},
                      "decay": set()} if post else {"step": set(), "eps": set(), "decay": set()})


@pytest.mark.parametrize("coefficient, quantity", [("lr", "step"), ("eps", "eps"), ("weight_decay", "decay")])
def test_a_planted_coefficient_fault_fires_its_check(stack, coefficient, quantity):
    """One class's coefficient off by L^2 (eps: L^-2) fires that class's check: beyond the slack of the one-sided
    bounds at these sizes (a block class's decay sits near L^-1/2 below its bound)."""
    post, *_, rules = stack
    if post:
        pytest.skip("the null run is the pre-norm stack's")
    name = "blocks.0.f2.0.weight"
    planted = {**rules, name: replace(rules[name], **{coefficient: getattr(rules[name], coefficient)
                                                      + Mono.of(depth=-2 if coefficient == "eps" else 2)})}
    assert name in _fired(_measure(stack, planted), quantity)


def test_coverage_names_every_coefficient_and_conformed_rules_list_the_unpassed(stack, measured):
    """Every emitted coefficient gets a cell; a failed one fails its verification; the summary names the rest."""
    post, _, traced, derivation, rules = stack
    cells = coverage(derivation, rules, measured, traced.build_axes)
    assert {name: set(by_coef) for name, by_coef in cells.items()} == {
        name: {c for c in ("init_std", "multiplier", "lr", "eps", "weight_decay") if getattr(rule, c) is not None}
        for name, rule in rules.items()}
    out = conformed(rules, cells)
    failed = {(name, c) for name, by_coef in cells.items() for c, by_axis in by_coef.items()
              if by_axis["depth"].status is Status.FAILED}
    assert failed == {(name, c) for name, rule in out.items() for c, v in rule.verification.items()
                      if v.level is Level.CONFORMANCE_FAILED}
    assert bool(failed) == post
    text = summary(out)
    for name, by_coef in cells.items():
        for c, by_axis in by_coef.items():
            assert (f"{name} {c} (depth)" in text) == (by_axis["depth"].status is not Status.PASSED)


def test_a_refused_module_refuses_every_coefficient_with_the_reason(stack):
    *_, derivation, rules = stack
    cells = coverage(derivation, rules, None, ("depth",), "UnsupportedMeasurementError: why")
    assert {cell for by_coef in cells.values() for by_axis in by_coef.values() for cell in by_axis.values()} == {
        Cell := next(iter(next(iter(cells.values())).values()))["depth"]}
    assert (Cell.status, Cell.reason) == (Status.REFUSED, "UnsupportedMeasurementError: why")
