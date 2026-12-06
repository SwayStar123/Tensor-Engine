"""Module conformance's class checks (a class's own step, its decay, its eps against the measured gradient) and the
coverage map of every emitted coefficient (`tensor_engine.coverage`, `verification.conformed`)."""
import math
from copy import copy
from dataclasses import replace
from fractions import Fraction
from functools import cache

from types import SimpleNamespace

import numpy as np
import pytest
import torch
import torch.nn.functional as F
from torch import nn

from tensor_engine import ADAM, Mono, derive_for, parameterize
from tensor_engine import calculus, coefficient_interval, finite_width, validate
from tensor_engine.assumptions import PLACED, SAFE_END, UPPER_ONLY_EPS, GradientScale
from tensor_engine.bounds import LOWER, UPPER, Bound
from tensor_engine.calculus import SOAP
from tensor_engine.effective_positions import declared, routed
from tensor_engine.errors import OpenBranchConstants
from tensor_engine.exponents import is_envelope, mono_max, mono_min
from tensor_engine.coverage import (ALTERNATIVE, FIRST_STEP, INIT, STEP_COEFFICIENTS, TRAINED_UNCHECKED,
                                    TRAINING_READING, UNEXERCISED, UNREAD, _cell, _merged_rows, _outcome, _Shifts,
                                    coverage, identified)
from tensor_engine.frontend import Traced, canonical_graph, trace
from tensor_engine.model_zoo import torch_models as zoo
from tensor_engine.codegen import generate
from tensor_engine.claims.routing import ROUTED_EFFECTIVE_POSITIONS
from tensor_engine.coefficient_interval import Builds, Count, CountLaw
from tensor_engine.parameterization import COEFFICIENTS, coefficient_premises, format_table
from tensor_engine.torch_model import GraphModel, Shape
from tensor_engine.torch_model import param_groups as graph_param_groups
from tensor_engine.torch_optim import DEFAULT_BETAS, EngineOptimizer
from tensor_engine.validate import (DEPARTURE, ERROR_RATE, RENDERED, SIGNAL_FLOOR, SMALL_SIZES, Check, Deviation,
                                    Executed, Finding, HeldSelection, _HeldObjective, _eps_checks, _gradient_signal,
                                    _node_positions, _rows_reached, _transfer_spread, engine_slope, fired,
                                    module_conformance, n_tests, own_bounded, own_change, param_uses, run_scales)
from tensor_engine.validate import measured as quantities
from tensor_engine.verification import Level, Outcome, conformed, summary
from tests import bands

UNRUN = Executed((), None, True)     # no runs: no divisor evidence
TRAINING_RUN = run_scales(GradientScale.TRAINING, False)     # a run comparing the training reading

# finite-size allowance of these tiny stacks (2 .. 8 blocks of width 32): as tests/test_module_conformance.py's
ALLOWANCE = 0.4
SEEDS = 6
DEPTH = {"depth": (2, 4, 8)}
RATIOS = (1, 2, 4)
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


CLASS_CHECKS = ("step", "own", "eps", "decay")
FAULTS = {"lr": "step", "eps": "eps", "weight_decay": "decay"}
PLANTED = "blocks.0.f2.0.weight"


@cache
def _case(post):
    build = lambda depth: Stack(depth, post)  # noqa: E731
    traced = trace(build, EXAMPLE, None, {"x": "BF"}, axes={"depth": (1, 2)})
    derivation = derive_for(traced.graph, ADAM)
    return build, traced, derivation, parameterize(derivation, ADAM)


def _measure(post, rules=None):
    build, traced, derivation, rendered = _case(post)
    return module_conformance(build, EXAMPLE, traced, derivation, rendered if rules is None else rules, ADAM,
                              ratios=DEPTH, seeds=SEEDS)


def _fired(result, quantities):
    return {(line.split()[0], line.split()[1]) for line in fired(result["depth"], ALLOWANCE)
            if line.split()[0] in quantities}


def _planted(coefficient, exponent):
    rules = _case(False)[3]
    rule = rules[PLANTED]
    return {**rules, PLANTED: replace(rule, **{coefficient: getattr(rule, coefficient) + Mono.of(depth=exponent)})}


@pytest.fixture(scope="module", params=[False, True], ids=["pre", "post"])
def post(request):
    return request.param


@pytest.fixture(scope="module")
def measured(post):
    return _measure(post)


def test_every_stepped_class_gets_a_step_an_eps_and_a_decay_check(post, measured):
    """Each class with a step has a step, an eps and a decay check (no init here is zero, which would list it)."""
    rules = _case(post)[3]
    stepped = {name for name, rule in rules.items() if rule.lr is not None}
    assert all({c.name for c in measured["depth"] if c.quantity == q} == stepped for q in CLASS_CHECKS)


def test_class_checks_fire_nowhere_on_pre_norm_or_post_norm_blocks(post, measured):
    """The null: no class's own step or decay outgrows the whole step's change, and every eps tracks its measured
    gradient (P420 B1's post-norm stack since `stream_map`)."""
    assert _fired(measured, CLASS_CHECKS) == set()


@pytest.mark.parametrize("coefficient", FAULTS)
def test_a_planted_coefficient_fault_fires_its_check(coefficient):
    """One pre-norm class's coefficient off by L^2 (eps: L^-2, below its gradient) fires that class's check: beyond
    the slack of the one-sided bounds at these sizes (a block class's decay sits near L^-1/2 below its bound)."""
    exponent = -2 if coefficient == "eps" else 2
    assert (FAULTS[coefficient], PLANTED) in _fired(_measure(False, _planted(coefficient, exponent)), CLASS_CHECKS)


def test_a_too_small_decay_is_at_best_consistent():
    """The decay check bounds the first step's decay by the whole step, not the radius the rule sizes it at: a decay L^2
    too small does not fail it, and its cell is consistent (or underpowered), never bounded or passed."""
    _, traced, derivation, _ = _case(False)
    planted = _planted("weight_decay", -2)
    cell = coverage(derivation, planted, _measure(False, planted), traced.build_axes)[PLANTED]["weight_decay"]["depth"]
    assert cell.status in (Outcome.CONSISTENT, Outcome.UNDERPOWERED), cell


def _assert_coverage(post, rules, measured, failing):
    """Every emitted coefficient gets a cell; a failed one is a miss on every coefficient (`verification.failed`), each
    keeping its own cell; the summary names the cells not passed."""
    _, traced, derivation, _ = _case(post)
    cells = coverage(derivation, rules, measured, traced.build_axes)
    assert {name: set(by_coef) for name, by_coef in cells.items()} == {
        name: {c for c in COEFFICIENTS if getattr(rule, c) is not None}
        for name, rule in rules.items()}
    out = conformed(rules, cells)
    failed = {f"{name} {c} (depth): {by_axis['depth'].reason}" for name, by_coef in cells.items()
              for c, by_axis in by_coef.items() if by_axis["depth"].status is Outcome.FAILED}
    assert all(set(v.misses) == failed and (v.level is Level.CONFORMANCE_FAILED) == bool(failed)
               and v.conformance == tuple((a, cell.status, cell.reason) for a, cell in cells[name][c].items())
               for name, rule in out.items() for c, v in rule.verification.items())
    assert bool(failed) == failing
    text = summary(out)
    for name, by_coef in cells.items():
        for c, by_axis in by_coef.items():
            cell = by_axis["depth"]
            assert (f"{name} {c} (depth)" in text) == (cell.status is not Outcome.PASSED or bool(cell.reason))


def test_coverage_names_every_coefficient_and_fails_none_on_either_stack(post, measured):
    _assert_coverage(post, _case(post)[3], measured, failing=False)


def test_coverage_of_a_planted_lr_fault_fails_and_lists_it():
    planted = _planted("lr", 2)
    _assert_coverage(False, planted, _measure(False, planted), failing=True)


def test_a_refused_rule_is_measured_but_never_credited(measured, post):
    """A rule the derivation refuses (`Rule.refused`) keeps its measurement but no passing outcome: each cell that
    passed (or passed at onset) is `Outcome.NOT_DERIVED` naming the refusal, and `conformed` writes that, not PASSED."""
    _, traced, derivation, rules = _case(post)
    credited = (Outcome.PASSED, Outcome.ONSET)
    before = coverage(derivation, rules, measured, traced.build_axes)
    name = next(n for n, by_coef in before.items() if any(c["depth"].status in credited for c in by_coef.values()))
    refused = {**rules, name: replace(rules[name], refused=("coefficients not derived: a test refusal",))}
    after = coverage(derivation, refused, measured, traced.build_axes)
    for c, by_axis in before[name].items():
        cell = after[name][c]["depth"]
        if by_axis["depth"].status in credited:
            assert (cell.status, cell.reason) == (Outcome.NOT_DERIVED, "measured, not derived: coefficients not "
                                                  "derived: a test refusal")
            assert cell.checks == by_axis["depth"].checks
    statuses = {status for _, status, _ in sum((v.conformance for v in conformed(refused, after)[name]
                                                .verification.values()), ())}
    assert not statuses & set(credited)


def test_a_refused_module_refuses_every_coefficient_with_the_reason():
    _, _, derivation, rules = _case(False)
    cells = coverage(derivation, rules, None, ("depth",), "UnsupportedMeasurementError: why")
    found = {(cell.status, cell.reason) for by_coef in cells.values() for by_axis in by_coef.values()
             for cell in by_axis.values()}
    assert found == {(Outcome.REFUSED, "UnsupportedMeasurementError: why")}


def test_every_stepped_class_has_a_real_gradient(post, measured):
    """The signal's null: a real gradient's float64 RMS over its float32 one is about 1, far above `SIGNAL_FLOOR`, under
    the random cotangent and under the measured loss."""
    signal = measured.signal["depth"]
    assert set(signal) == {name for name, rule in _case(post)[3].items() if rule.lr is not None}
    assert all(abs(ratio - 1) < 1e-3 for ratios in signal.values() for ratio in ratios), signal


class SharedInput(nn.Module):
    """``side`` reads ``z`` before a BatchNorm centring over the batch. The data, not the graph, make every example's
    ``z`` the same, so the norm removes ``side``'s output exactly: a class the derivation rightly steps (from structure)
    whose gradient is rounding residue."""

    def __init__(self, width):
        super().__init__()
        self.inp, self.side = nn.Linear(8, width, bias=False), nn.Linear(5, width, bias=False)
        self.bn, self.fc = nn.BatchNorm1d(width), nn.Linear(width, 10)

    def forward(self, x, z):
        return self.fc(torch.relu(self.bn(self.inp(x) + self.side(z))))


def test_a_class_the_loss_ignores_fails_its_step_coefficients_through_the_gate():
    """The gradient-signal check's fault: a stepped class the loss does not depend on has a gradient that is rounding
    residue (about eps64 / eps32, far below `SIGNAL_FLOOR`), so its finding fails the gate and its lr, eps and decay
    cells; its gradient's slopes are not fitted; every other class's ratio is about 1."""
    example = lambda model: (torch.randn(16, 8), torch.randn(1, 5).repeat(16, 1))  # noqa: E731
    traced = trace(SharedInput, example, (16, 32), {"x": "BF", "z": "BF"})
    derivation = derive_for(traced.graph, ADAM)
    rules = parameterize(derivation, ADAM)
    assert rules["side.weight"].lr is not None
    # 6 seeds confirm fc.weight's first-step alignment premise (3 leave it undecided, its own row undetermined)
    result = module_conformance(SharedInput, example, traced, derivation, rules, ADAM, seeds=6)
    signal = dict(result.signal["width"])
    assert max(signal.pop("side.weight")) < SIGNAL_FLOOR / 1e3, result.signal
    assert all(abs(r - 1) < 1e-3 for ratios in signal.values() for r in ratios), signal
    assert [line.split()[:2] for line in fired(result["width"], SMALL_SIZES)] == [["signal", "side.weight"]]
    assert not {("param", "side.weight"), ("step", "side.weight"), ("own", "side.weight")} & \
        quantities(result["width"])
    cells = coverage(derivation, rules, result, traced.build_axes)
    assert {(name, c) for name, by_coef in cells.items() for c, by_axis in by_coef.items()
            if by_axis["width"].status is Outcome.FAILED} == {("side.weight", c) for c in ("lr", "eps", "weight_decay")}


class _Stub:
    """The traced attributes `_gradient_signal` reads, for a plain module (no stacks, names as the module's)."""
    stack_outside = stream_carried = {}

    @staticmethod
    def hold_modes(model):
        return model

    @staticmethod
    def engine_name(name):
        return name


class _Readout(nn.Module):
    """``w`` read through ``body``, then a fixed readout."""

    def __init__(self, body, w):
        super().__init__()
        self.body, self.w = body, nn.Parameter(torch.full((4,), w))

    def forward(self, x):
        return self.body(x * self.w)


def _signal(body, w=1.0):
    """(outputs, loss) ratios of `_gradient_signal` for ``w``."""
    model = _Readout(body, w)
    x = (torch.randn(3, 4, generator=torch.Generator().manual_seed(1)),)
    graph = canonical_graph(model, x)[0]
    returned = next(node for node in graph.graph.nodes if node.op == "output").args[0]
    returned = (returned[0] if isinstance(returned, (list, tuple)) else returned).name
    with HeldSelection() as held:
        found = _gradient_signal(graph, x, _Stub, {_node_positions(graph, {})[returned]: ("batch", "feat")}, held,
                                 {"w"}, _HeldObjective(SimpleNamespace(objectives={"y": SimpleNamespace(law=None)}),
                                                       "y", 1.0, 0), {})      # the probe of an undeclared objective
    return None if found is None else found["w"]


def test_the_signal_reads_values_the_loss_ignores_as_real():
    """Logits the same at every class shift them, which the measured loss ignores (`_cotangent` is centred over the
    classes, as the cross entropy ignores the shift), so it reads residue. The random cotangent reads the real
    gradient: the outputs depend on it, only the loss's slopes are not read."""
    outputs, loss = _signal(lambda z: z.sum(-1, keepdim=True).repeat(1, 4))
    assert abs(outputs - 1) < 1e-6 and loss < SIGNAL_FLOOR, (outputs, loss)


def test_the_signal_reads_a_real_gradient_rounding_changes_as_real():
    """4 z - 3 ReLU(1 - (1 - z)) at z ~ 2^-26: its derivative is 1 in float64 and 4 in float32 (1 - z rounds to 1),
    a ratio near 1/4, far above the floor; a residue's is ~eps64 / eps32."""
    found, _ = _signal(lambda z: 4 * z - 3 * torch.relu(1 - (1 - z)), w=2.0 ** -26)
    assert 0.2 < found < 1 and found > 1e3 * SIGNAL_FLOOR, found


def test_the_signal_reads_an_exact_zero_as_residue():
    """A parameter added and taken away has a gradient exactly zero at both precisions: zero over zero is residue."""
    assert _signal(lambda z: z - z + z.detach()) == (0.0, 0.0)


def test_the_signal_runs_each_pass_at_its_precision_and_restores_the_default():
    """A module that creates its own tensor (a zeros buffer it adds into) runs in float64 too: a real gradient."""
    found, _ = _signal(lambda z: torch.zeros(z.shape[0], 4).index_add_(1, torch.arange(4), z))
    assert abs(found - 1) < 1e-6 and torch.get_default_dtype() is torch.float32, found


def test_the_signal_is_unmeasured_where_a_pass_draws_random_numbers():
    """A dropout drawn in every mode: the float32 and float64 passes need not share a mask, so no signal is read."""
    assert _signal(lambda z: torch.nn.functional.dropout(z, 0.5, training=True)) is None


class KeyBias(nn.Module):
    """Single-head attention whose zero key bias softmax removes (BERT's): unstepped, no onset, its gradient computed."""

    def __init__(self, width):
        super().__init__()
        self.q, self.k, self.v = nn.Linear(8, width), nn.Linear(8, width), nn.Linear(8, width, bias=False)
        self.out = nn.Linear(width, 4, bias=False)
        nn.init.zeros_(self.q.bias)
        nn.init.zeros_(self.k.bias)

    def forward(self, x):
        scores = self.q(x) @ self.k(x).transpose(-1, -2) / self.q.out_features
        return self.out(scores.softmax(-1) @ self.v(x))


def test_the_signal_reads_the_stepped_classes_only():
    example = lambda model: (torch.randn(2, 6, 8),)  # noqa: E731
    traced = trace(KeyBias, example, (16, 32), {"x": "BTF"})
    derivation = derive_for(traced.graph, ADAM)
    rules = parameterize(derivation, ADAM)
    assert rules["k.bias"].lr is None
    result = module_conformance(KeyBias, example, traced, derivation, rules, ADAM, seeds=2)
    assert set(result.signal["width"]) == {name for name, rule in rules.items() if rule.lr is not None}


# ----- identification: a check credits a coefficient only on the sides moving it moves the check ---------------------

class BiasedMLP(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.fc1, self.fc2 = nn.Linear(8, width), nn.Linear(width, width)
        self.head = nn.Linear(width, 4, bias=False)

    def forward(self, x):
        return self.head(torch.relu(self.fc2(torch.relu(self.fc1(x)))))


class Twice(nn.Module):
    """One square layer applied twice."""

    def __init__(self, width):
        super().__init__()
        self.inp, self.fc, self.head = nn.Linear(8, width), nn.Linear(width, width), nn.Linear(width, 4, bias=False)

    def forward(self, x):
        return self.head(torch.relu(self.fc(torch.relu(self.fc(torch.relu(self.inp(x)))))))


MLP_EXAMPLE = lambda model: (torch.randn(16, 8),)  # noqa: E731
MLP_SEEDS = 32      # `verify`'s pilot sizes this model's confirmation at 32: below it checks are underpowered


@cache
def _mlp(optimizer=ADAM):
    traced = trace(BiasedMLP, MLP_EXAMPLE, (16, 32), {"x": "BF"})
    derivation = derive_for(traced.graph, optimizer)
    return traced, derivation, parameterize(derivation, optimizer)


def _mlp_cells(planted=None, coefficient=None, exponent=0, optimizer=ADAM):
    traced, derivation, rules = _mlp(optimizer)
    if planted is not None:
        rule = rules[planted]
        rules = {**rules, planted: replace(rule, **{coefficient: getattr(rule, coefficient) + Mono.of(width=exponent)})}
    result = module_conformance(BiasedMLP, MLP_EXAMPLE, traced, derivation, rules, optimizer, seeds=MLP_SEEDS)
    return coverage(derivation, rules, result, traced.build_axes)


def test_a_side_counts_only_where_the_declared_alternative_separates():
    """A derived slope max(p, -3/16) at p = 0: the coefficient `ALTERNATIVE` larger moves it by 1/2, the allowance plus
    the departure; `ALTERNATIVE` smaller moves it by 3/16 only, which no powered gate is shown to fail: one side. An
    upper bound with no floor lets a correct row sit anywhere below: it closes no side; at its attained floor, gated
    from below too, it closes both."""
    two_sided = Check("forward", "y", 0.0, 0.0, 0.05, 8)
    upper, floored = (Check("own", "w", 0.0, 0.0, 0.05, 8, Bound(UPPER, ""), floor=f) for f in (None, 0.0))
    assert identified(two_sided, {1: ALTERNATIVE, -1: -3 / 16}) == {"larger"}
    assert identified(two_sided, {1: ALTERNATIVE, -1: -ALTERNATIVE}) == {"larger", "smaller"}
    assert identified(upper, {1: ALTERNATIVE, -1: -ALTERNATIVE}) == set()
    assert identified(floored, {1: ALTERNATIVE, -1: -ALTERNATIVE}) == {"larger", "smaller"}
    # a one-for-one move read off fitted slopes (`engine_slope`) can round just below 1/2, as here or at that rounding
    fitted = engine_slope(Mono.of(width=1.5), "width", (1, 2, 4)) - engine_slope(Mono.of(width=1), "width", (1, 2, 4))
    for move in (fitted, ALTERNATIVE - 1e-12):
        assert identified(two_sided, {1: move, -1: -move}) == {"larger", "smaller"}, move


@pytest.mark.parametrize("widened", ["point", "spread", "cap", "lift", "upper", "floored"])
def test_a_credited_side_is_one_the_gate_rejects_wherever_a_correct_row_sits(widened):
    """Regression: a side is credited only where the gate rejects the moved row from every error a correct row may hold
    (`Check.unfaulted`): with no floor an upper bound's correct row may sit at -1/2, which a +1/2 fault moves to 0,
    accepted (it was credited); so may a row within a safe-end spread, a known miss's cap or a raising lift. A
    credited move fails the gate from every such error; an uncredited one passes from one of them."""
    check = Check("update", "w", -1.0, -1.0, 0.01, 8, **{
        "point": {}, "spread": {"spread": (-ALTERNATIVE, 0.0)},
        "cap": {"expected": Deviation("update", "w", UPPER, "a known miss", cap=ALTERNATIVE)},
        "lift": {"bound": Bound(UPPER, "a rank-one first step", lift=Fraction(1, 2)), "floor": -1.0},
        "upper": {"bound": Bound(UPPER, "a first step at most its derived size")},
        "floored": {"bound": Bound(UPPER, "a first step at most its derived size"), "floor": -1.0}}[widened])
    low, high = check.unfaulted()
    sits = [max(low, -2 * ALTERNATIVE), high]       # a correct row's errors, the open side's taken far enough
    for move in (ALTERNATIVE, -ALTERNATIVE):
        credited = identified(check, {1 if move > 0 else -1: move})
        fails = [replace(check, measured=check.engine + v + move).failure(SMALL_SIZES, ERROR_RATE) is not None
                 for v in sits]
        expected = widened in ("point", "floored")
        assert bool(credited) == expected, (move, credited)
        assert all(fails) if credited else not all(fails), (move, fails)


def test_own_carries_its_leading_uses_bound(monkeypatch):
    """A one-sided change at fc2's use (here a planted upper bound, as an unattained claim or a first step's rank-one
    lift gives) makes fc2's own change one-sided too."""
    import tensor_engine.validate as validate
    traced, derivation, rules = _mlp()
    (use,) = [op.output.name for op in param_uses(derivation.graph, "fc2.weight")]
    real = validate.bounds
    monkeypatch.setattr(validate, "bounds", lambda *args: {**real(*args), ("delta", use): Bound(UPPER, "planted")})
    m, bound, _ = own_bounded(derivation, "fc2.weight", "width", (1, 2, 4), None, executed=UNRUN)
    assert m == own_change(derivation, "fc2.weight", "width", [use]) and bound.side == UPPER and "planted" in bound.why


def test_own_is_two_sided_where_an_unbounded_use_ties_its_lead(monkeypatch):
    """A layer applied twice (the same weight's two uses lead together): one use's change one-sided, the other's
    two-sided, so its own change is attained two-sided."""
    import tensor_engine.validate as validate
    traced = trace(Twice, MLP_EXAMPLE, (16, 32), {"x": "BF"})
    derivation = derive_for(traced.graph, ADAM)
    first, second = [op.output.name for op in param_uses(derivation.graph, "fc.weight")]
    real = validate.bounds
    monkeypatch.setattr(validate, "bounds", lambda *args: {**real(*args), ("delta", first): Bound(UPPER, "planted")})
    slopes = [engine_slope(own_change(derivation, "fc.weight", "width", [use]), "width", (1, 2, 4))
              for use in (first, second)]
    assert abs(slopes[0] - slopes[1]) < 1e-9, slopes
    assert own_bounded(derivation, "fc.weight", "width", (1, 2, 4), None, executed=UNRUN)[1] is None


def test_a_bias_masked_on_its_use_is_not_passed_and_its_init_execution_still_fails_a_fault():
    """fc2.bias adds to fc2's Wx, as large: a smaller bias init does not move fc2's output, so the forward check bounds
    it from one side only; its init n^-2 too small fails the executed-init check."""
    assert _mlp_cells()["fc2.bias"]["init_std"]["width"].status is Outcome.BOUNDED
    cell = _mlp_cells("fc2.bias", "init_std", -2)["fc2.bias"]["init_std"]["width"]
    assert cell.status is Outcome.FAILED and "init    fc2.bias" in cell.reason, cell


def test_an_undersized_lr_masked_on_its_use_fails_its_own_change():
    """fc2's output changes as much through W0 times its input's change as through its own update: an lr n^-2 too
    small leaves that change at its derived size but fails the class's own change at its use."""
    cell = _mlp_cells("fc2.weight", "lr", -2)["fc2.weight"]["lr"]["width"]
    assert cell.status is Outcome.FAILED and "own     fc2.weight" in cell.reason, cell


def test_a_shifted_reading_that_does_not_evaluate_credits_nothing_and_says_so(monkeypatch):
    """Where the derivation does not evaluate with the coefficient moved (`validate.UNSOLVED`), its use-output checks
    identify nothing: fc1's init is read by its forward and its executed init only, so it is consistent, with why."""
    import tensor_engine.coverage as coverage_module

    def unsolved(d, scales):
        raise ValueError("could not reconstruct exact primal point")
    monkeypatch.setattr(coverage_module, "reading", unsolved)
    cell = _mlp_cells()["fc1.weight"]["init_std"]["width"]
    assert cell.status is Outcome.CONSISTENT and "does not evaluate (ValueError" in cell.reason, cell


# widths 16 to 256: a slope band powered for an eps planted half a power of width off
SOAP_RATIOS = (1, 4, 16)


def test_a_wrong_rank_in_soaps_singular_value_eps_fails_its_damped_row(monkeypatch):
    """SOAP's eps on the singular values (`calculus._singular`) with its counted rank planted one power of width too
    large: fc2's emitted eps moves n^-1/2. The measured damped statistic does not, so the planted eps fails its damped
    row and its cell (the eps law check reads the planted law too and passes); the derived eps passes on the same run."""
    traced = trace(BiasedMLP, MLP_EXAMPLE, (16, 32), {"x": "BF"})

    def run():
        derivation = derive_for(traced.graph, SOAP)
        rules = parameterize(derivation, SOAP)
        result = module_conformance(BiasedMLP, MLP_EXAMPLE, traced, derivation, rules, SOAP, SOAP_RATIOS,
                                    seeds=MLP_SEEDS)
        (damped,) = [c for c in result["width"] if (c.quantity, c.name) == ("damped", "fc2.weight")]
        cell = coverage(derivation, rules, result, traced.build_axes)["fc2.weight"]["eps"]["width"]
        return rules["fc2.weight"].eps, damped.failure(SMALL_SIZES, result.level), cell
    right, sound, cell = run()
    assert sound is None and cell.status is not Outcome.FAILED, cell
    singular = calculus._singular
    monkeypatch.setattr(calculus, "_singular", lambda g, b_in, b_out, rank: singular(g, b_in, b_out,
                                                                                    rank + Mono.of(width=1)))
    planted, fault, cell = run()
    assert planted != right and fault is not None
    assert cell.status is Outcome.FAILED and fault in cell.reason, cell


def test_the_damped_row_decides_the_eps_cell_and_the_rules_recorded_conformance():
    """fc2's damped row reads eps against the statistic it is added to, one for one (`coverage.DIRECT`): passing, it
    credits the eps cell beyond consistency; a measured damping failure fails the cell and the rule's recorded
    conformance though the eps law check passes; with units the run could not read (`Check.unmeasured`) the cell is
    undetermined, as `gate` leaves the row unresolved."""
    traced, derivation, rules = _mlp()
    result = module_conformance(BiasedMLP, MLP_EXAMPLE, traced, derivation, rules, ADAM, seeds=MLP_SEEDS)
    name = "fc2.weight"
    (damped,) = [c for c in result["width"] if (c.quantity, c.name) == ("damped", name)]
    (law,) = [c for c in result["width"] if (c.quantity, c.name) == ("eps", name)]
    assert damped.failure(SMALL_SIZES, result.level) is None and law.failure(SMALL_SIZES, result.level) is None

    def verdict(row):
        edited = copy(result)
        edited["width"] = [row if c is damped else c for c in result["width"]]
        cells = coverage(derivation, rules, edited, traced.build_axes)
        return cells[name]["eps"]["width"], conformed(rules, cells)[name].verification["eps"]
    cell, recorded = verdict(damped)
    assert cell.status in (Outcome.ONSET, Outcome.BOUNDED) and str(damped) in cell.checks, cell
    failing = replace(damped, measured=damped.engine + 2 * SMALL_SIZES)
    assert failing.failure(SMALL_SIZES, result.level) is not None
    cell, recorded = verdict(failing)
    assert cell.status is Outcome.FAILED and str(failing) in cell.reason, cell
    assert recorded.level is Level.CONFORMANCE_FAILED and ("width", Outcome.FAILED, cell.reason) in recorded.conformance
    cell, recorded = verdict(replace(damped, unmeasured="unmeasured: unit 0 at roundoff at ratio 2"))
    assert cell.status is Outcome.UNDETERMINED and ("width", Outcome.UNDETERMINED, cell.reason) in recorded.conformance


@cache
def _mlp_result():
    traced, derivation, rules = _mlp()
    return module_conformance(BiasedMLP, MLP_EXAMPLE, traced, derivation, rules, ADAM, seeds=MLP_SEEDS)


@pytest.mark.parametrize("fault", [lambda scale, base: (scale / base) ** 0.5, lambda scale, base: 2.0],
                         ids=["exponent", "level"])
def test_the_built_eps_is_the_rendered_one_and_a_rendering_fault_fails_the_eps_cell(monkeypatch, fault):
    """Each eps the module's optimizer builds is read against its rendered rule at every ratio (`rendered_eps`): it
    passes as built, and an optimizer whose fc2 eps is rendered half a power or a factor 2 off fails it and the eps
    cell."""
    traced, derivation, rules = _mlp()
    with_eps = {name for name, rule in rules.items() if rule.eps is not None}
    built = {c.name: c for c in _mlp_result()["width"] if c.quantity == RENDERED}
    assert built.keys() == with_eps and all(c.failed is None for c in built.values()), built
    groups = Traced.param_groups

    def misrendered(self, model, rules, scale, *args, **kwargs):
        found = groups(self, model, rules, scale, *args, **kwargs)
        for group in found:
            if self.engine_name(group["name"]) == "fc2.weight":
                group["eps"] *= fault(scale["width"], self.bases["width"])
        return found
    monkeypatch.setattr(Traced, "param_groups", misrendered)
    result = module_conformance(BiasedMLP, MLP_EXAMPLE, traced, derivation, rules, ADAM, seeds=2)
    (fault,) = [c for c in result["width"] if (c.quantity, c.name) == (RENDERED, "fc2.weight")]
    assert fault.failed is not None
    assert coverage(derivation, rules, result, traced.build_axes)["fc2.weight"]["eps"]["width"].status is Outcome.FAILED


@pytest.mark.parametrize("faulted", [(0, 1), (1,)], ids=["every seed", "a later seed"])
def test_the_built_eps_is_read_from_every_seeds_optimizer(monkeypatch, faulted):
    """The built row reads each seed's optimizer's own groups, which `EngineOptimizer` copies from those it is given: a
    factor 2 planted in the optimizer's copy of fc2's eps fails it, at every seed's build or only a later seed's."""
    traced, derivation, rules = _mlp()
    init, built = EngineOptimizer.__init__, []

    def planted(self, groups, *args, **kwargs):
        init(self, groups, *args, **kwargs)
        if kwargs.get("record_damping"):        # each seed's measured build (`_module_measured`), two per ratio
            for group in self.param_groups if len(built) % 2 in faulted else ():
                if traced.engine_name(group["name"]) == "fc2.weight":
                    group["eps"] *= 2
            built.append(self)
    monkeypatch.setattr(EngineOptimizer, "__init__", planted)
    result = module_conformance(BiasedMLP, MLP_EXAMPLE, traced, derivation, rules, ADAM, seeds=2)
    assert len(built) == 2 * len(validate.DEFAULT_RATIOS), built
    rows = {c.name: c for c in result["width"] if c.quantity == RENDERED}
    assert rows["fc2.weight"].failed is not None and rows["fc1.weight"].failed is None, rows


def test_an_eps_left_open_at_one_build_executes_its_base_value_there_alone(monkeypatch):
    """A build whose eps render is refused executes its base value (`_executed_rules`), which the built row expects of
    that build alone: fc2's eps left open at width ratio 2 only is rendered at ratio 4 again, and the row passes."""
    traced, derivation, rules = _mlp()
    render, builds = validate.render, []

    def open_at_two(rule, coefficient, ratios, what, *args, **kwargs):
        if what == "fc2.weight.eps" and ratios["width"] == 2:
            raise OpenBranchConstants(f"{what}: left open at width ratio 2")
        return render(rule, coefficient, ratios, what, *args, **kwargs)
    built = validate._built
    monkeypatch.setattr(validate, "render", open_at_two)
    monkeypatch.setattr(validate, "_built", lambda *args: builds.append(built(*args)) or builds[-1])
    result = module_conformance(BiasedMLP, MLP_EXAMPLE, traced, derivation, rules, ADAM, seeds=2)
    assert {(b.moves["width"], b.open) for b in builds} == {
        (1, frozenset()), (2, frozenset({"fc2.weight"})), (4, frozenset())}, builds
    assert all(b.eps["fc2.weight"] == (b.base,) for b in builds if b.open)
    (row,) = [c for c in result["width"] if (c.quantity, c.name) == (RENDERED, "fc2.weight")]
    assert row.failed is None, row


def test_an_eps_sized_on_a_cancellation_remainder_is_not_exercised():
    """An eps cell whose rule states `UPPER_ONLY_EPS` shows as not exercised (a wrong exponent passes its one-sided
    rows), not as covered; a failing row still fails it."""
    traced, derivation, rules = _mlp()
    result = _mlp_result()
    name = "fc2.weight"
    stated = {**rules, name: replace(rules[name], assumes=(*rules[name].assumes, UPPER_ONLY_EPS))}
    assert coverage(derivation, rules, result, traced.build_axes)[name]["eps"]["width"].status is not Outcome.UNCHECKED
    cell = coverage(derivation, stated, result, traced.build_axes)[name]["eps"]["width"]
    assert cell.status is Outcome.UNCHECKED and cell.reason.startswith(f"not exercised: {UNEXERCISED}"), cell
    (damped,) = [c for c in result["width"] if (c.quantity, c.name) == ("damped", name)]
    edited = copy(result)
    edited["width"] = [replace(c, measured=c.engine + 2 * SMALL_SIZES) if c is damped else c for c in result["width"]]
    assert coverage(derivation, stated, edited, traced.build_axes)[name]["eps"]["width"].status is Outcome.FAILED


# ----- power: underpowered means short of `POWER` against `DEPARTURE` beyond the allowance ---------------------------

def _runs(error, se, seeds, runs=20000):
    """Checks of ``runs`` simulated fits: per-seed slopes normal around ``error``, their mean's standard error ``se``."""
    slopes = torch.randn(runs, seeds, generator=torch.Generator().manual_seed(0), dtype=torch.float64)
    slopes = slopes * se * seeds ** 0.5 + error
    return [Check("forward", "x", 0.0, float(s.mean()), float(s.std() / seeds ** 0.5), seeds) for s in slopes]


@pytest.mark.parametrize("se, seeds", [(0.05, 4), (0.08, 8), (0.12, 16)])
def test_the_power_is_the_gates_simulated_rejection_rate_and_its_null_holds_the_level(se, seeds):
    """`Check.power` at a fixed spread is the rate the gate fails a true error `DEPARTURE` beyond the allowance (within
    Monte Carlo error), and at the allowance's edge the gate fails at most at the level's one-sided share."""
    level, runs = 0.01, 20000
    beyond = sum(c.failure(SMALL_SIZES, level) is not None for c in _runs(SMALL_SIZES + DEPARTURE, se, seeds)) / runs
    null = sum(c.failure(SMALL_SIZES, level) is not None for c in _runs(SMALL_SIZES, se, seeds)) / runs
    predicted = Check("forward", "x", 0.0, 0.0, se, seeds).power(DEPARTURE, level)     # exact: the gate's noncentral t
    assert abs(beyond - predicted) < bands.proportion(runs, predicted, 2), (beyond, predicted)
    assert null < level / 2 + bands.proportion(runs, level / 2, 2), null


def test_a_pooled_checks_power_uses_its_effective_seeds():
    """A check on Kish-effective seeds (share < 1) is gated at share n - 1 degrees of freedom (`Check.margin`), so its
    power is lower than the same spread's at share 1 and it asks for more seeds."""
    full, pooled = Check("forward", "x", 0.0, 0.0, 0.08, 8), Check("forward", "x", 0.0, 0.0, 0.08, 8, share=0.5)
    assert pooled.power(DEPARTURE, 0.01) < full.power(DEPARTURE, 0.01)
    assert pooled.seeds_for(DEPARTURE, 0.8, 0.01, 200) > full.seeds_for(DEPARTURE, 0.8, 0.01, 200)


def test_verify_sizes_a_fresh_confirmation_from_an_independent_pilot(monkeypatch):
    """`verify` runs the pilot from seed 0 and the confirmation, at the pilot's power-rule seed count, from the seed
    after it; the cells are the confirmation's."""
    import tensor_engine.validate as validate
    calls, run = [], validate.module_conformance

    def spy(*args, seeds, first_seed, **kwargs):
        result = run(*args, seeds=seeds, first_seed=first_seed, **kwargs)
        if calls:       # the confirmation: a test the pilot did not run
            result["width"].append(Check("forward", "planted", 0.0, 0.0, 0.1, seeds))
        calls.append((seeds, first_seed, result.level, sum(map(n_tests, result.values()))))
        return result

    monkeypatch.setattr(validate, "module_conformance", spy)
    verified = validate.verify(BiasedMLP, MLP_EXAMPLE, {"x": "BF"}, ADAM, {"width": (16, 32)}, max_seeds=12)
    (pilot_seeds, first, level, tests), confirmation = calls
    assert (pilot_seeds, first, confirmation[:2]) == (verified.pilot_seeds, 0, (verified.seeds, verified.pilot_seeds))
    assert verified.seeds > verified.pilot_seeds and verified.result["width"][0].seeds == verified.seeds
    # judged at the pilot's level over the pilot's tests on every axis; the unplanned test is left out, with why
    assert verified.result.level == level == ERROR_RATE / tests
    assert ("forward", "planted") not in quantities(verified.result["width"])
    assert "frozen family" in verified.result.unchecked["width"]["forward", "planted"]


def test_verify_records_a_step_that_moves_nothing_as_failed_cells(monkeypatch):
    """Its exactly zero rows are failed `Finding`s: no spread to size the held-out run by, a failure at any count."""
    import tensor_engine.validate as validate
    real = EngineOptimizer.step

    def still(self):        # the step runs (its eps statistics recorded) at lr 0: nothing moves
        for group in self.param_groups:
            group["lr"] = 0.0
        return real(self)
    monkeypatch.setattr(EngineOptimizer, "step", still)
    verified = validate.verify(BiasedMLP, MLP_EXAMPLE, {"x": "BF"}, ADAM, {"width": (16, 32)}, max_seeds=4)
    zeros = {(c.quantity, c.name) for c in verified.result["width"] if isinstance(c, Finding) and c.unexpected_zero}
    assert "delta" in {q for q, _ in zeros}
    cell = verified.cells["fc2.weight"]["lr"]["width"]
    assert cell.status is Outcome.FAILED and "exactly zero" in cell.reason, cell


@pytest.mark.parametrize("pilot, cap", [(1, 12), (13, 12)])
def test_verify_refuses_a_pilot_outside_two_to_the_seed_cap(pilot, cap):
    import tensor_engine.validate as validate
    with pytest.raises(ValueError, match="pilot seeds"):
        validate.verify(BiasedMLP, MLP_EXAMPLE, {"x": "BF"}, ADAM, {"width": (16, 32)}, pilot_seeds=pilot,
                        max_seeds=cap)


class GroupedQuery(nn.Module):
    """Grouped-query attention (Llama's): query heads grow with the width; the fixed key / value heads are copied."""

    def __init__(self, width, head_dim=8, kv_heads=2):
        super().__init__()
        self.heads, self.kv_heads, self.head_dim = width // head_dim, kv_heads, head_dim
        self.embed, self.norm = nn.Embedding(32, width), nn.RMSNorm(width)
        self.q = nn.Linear(width, width, bias=False)
        self.k, self.v = (nn.Linear(width, kv_heads * head_dim, bias=False) for _ in range(2))
        self.o, self.head = nn.Linear(width, width, bias=False), nn.Linear(width, 32, bias=False)

    def forward(self, tokens):
        x = self.embed(tokens)
        B, T, C = x.shape
        h = self.norm(x)
        q = self.q(h).view(B, T, self.heads, self.head_dim).transpose(1, 2)
        k, v = (m(h).view(B, T, self.kv_heads, self.head_dim).transpose(1, 2)
                .repeat_interleave(self.heads // self.kv_heads, dim=1) for m in (self.k, self.v))
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        return self.head(x + self.o(y.transpose(1, 2).contiguous().view(B, T, C)))


GROUPED_EXAMPLE = lambda model: (torch.randint(0, 32, (4, 8)),)  # noqa: E731
GROUPED_SEEDS = 24      # powers the q / k gradient and eps checks at the init reading (10 needed at their spread)


@cache
def _grouped():
    traced = trace(GroupedQuery, GROUPED_EXAMPLE, (32, 64), {"tokens": "BT"})
    derivation = derive_for(traced.graph, ADAM)
    return traced, derivation, parameterize(derivation, ADAM)


@cache
def _grouped_measured(gradient_scale):
    traced, derivation, rules = _grouped()
    return module_conformance(GroupedQuery, GROUPED_EXAMPLE, traced, derivation, rules, ADAM, seeds=GROUPED_SEEDS,
                              gradient_scale=gradient_scale)


def test_first_step_gradients_are_compared_with_the_init_reading():
    """Grouped keys and values start below their trained size, so the training reading of the q / k gradients sits
    above the first step's (the zoo Llama's failed cell). At the default (init) reading the powered gradient and eps
    checks agree, the eps two-sided; the same observations compared through the training reading fail."""
    _, derivation, rules = _grouped()
    init = derive_for(derivation.graph, ADAM, replace(derivation.assumptions, gradient_scale="init")).params
    default, training = (_grouped_measured(scale)["width"] for scale in ("init", "training"))
    level = ERROR_RATE / n_tests(default)
    for name in ("q.weight", "k.weight"):
        first, trained = (engine_slope(rules[name].multiplier + r[name].grad, "width", (1, 2, 4))
                          for r in (init, derivation.params))
        assert trained > first
        by_key, trained_by_key = ({(c.quantity, c.name): c for c in checks} for checks in (default, training))
        check, eps = by_key["param", name], by_key["eps", name]
        assert check.engine == first and derivation.params[name].eps_gradient == init[name].grad
        for agreed in (check, eps):
            assert agreed.side is None and agreed.failure(SMALL_SIZES, level) is None, agreed
            assert agreed.seeds_needed(SMALL_SIZES, level) is None, agreed
        missed = trained_by_key["param", name]
        assert missed.engine == trained and missed.measured == check.measured
        assert missed.failure(SMALL_SIZES, ERROR_RATE / n_tests(training)) is not None, missed


def test_coverage_names_the_regime_and_never_passes_a_step_coefficient_plainly():
    """Every check observes the init or the first step: an init or multiplier cell covers the init; an lr, eps or
    decay cell is at best passed at its onset, saying its trained regime is unchecked; a gradient compared with the
    training reading says that reading is not confirmed, and its multiplier cell is not plainly passed either."""
    traced, derivation, rules = _grouped()
    for scale in ("init", "training"):
        cells = coverage(derivation, rules, _grouped_measured(scale), traced.build_axes)
        for name, by_coefficient in cells.items():
            for coefficient, by_axis in by_coefficient.items():
                cell = by_axis["width"]
                if coefficient in UNREAD:       # no check reads it (a moment clock): no regime
                    continue
                if not cell.checks:
                    assert cell.regime == "" and cell.status in (Outcome.UNCHECKED, Outcome.REFUSED,
                                                                 Outcome.UNDETERMINED), (name, coefficient, cell)
                    continue
                stepped = coefficient in STEP_COEFFICIENTS
                assert cell.regime == (FIRST_STEP if stepped else INIT), (name, coefficient, cell)
                assert (TRAINED_UNCHECKED in cell.reason) == stepped
                unconfirmed = scale == "training" and coefficient in ("multiplier", "eps")
                assert (TRAINING_READING in cell.reason) == unconfirmed
                if stepped or TRAINING_READING in cell.reason:
                    assert cell.status is not Outcome.PASSED, (name, coefficient, cell)
    cells = coverage(derivation, rules, _grouped_measured("init"), traced.build_axes)
    onset = [coefficient for by_coefficient in cells.values() for coefficient, by_axis in by_coefficient.items()
             if by_axis["width"].status is Outcome.ONSET]
    assert onset        # a step coefficient whose checks all pass two-sided: shown as onset, not passed


def test_a_zero_gradient_row_leaves_its_eps_unread():
    """A parameter's gradient row exactly zero (a float32 gradient whose square underflows while the float64 signal
    check reads it live) is a failed `Finding`: its eps, which tracks that gradient, is unread with why, not a crash."""
    _, derivation, rules = _mlp()
    name = next(p for p, r in rules.items() if r.eps is not None and p.endswith("weight"))
    zero = Finding("param", name, "RMS [0.0, 0.0, 0.0] along width", "exactly zero at every ratio", True)
    eps, skipped = _eps_checks(derivation, rules, ADAM, "width", RATIOS, [zero], derivation.params, TRAINING_RUN, 1)
    assert eps == [] and "deterministic finding" in skipped["eps", name] and zero.failed


def test_an_eps_fault_along_an_axis_its_sizing_gradient_tracks_fires_two_sided():
    """The zoo Llama's q eps is sized at the init gradient, which differs from the training reading along the width
    only. Compared with the training reading its eps check is bounded along the width, but along the depth the two
    gradients scale alike, so the eps is tested two-sided there: an emitted eps off by L^-2 fires (the side is read
    from the eps law at the sizing gradient, not from the emitted eps, which would open the check on its own fault)."""
    traced = trace(lambda width, depth: zoo.Llama(width, n_layer=depth, block_size=8),
                   lambda model: (torch.randint(0, 64, (2, 8)),), None, {"idx": "BT"},
                   axes={"width": (32, 64), "depth": (1, 2)})
    derivation = derive_for(traced.graph, ADAM)
    rules = parameterize(derivation, ADAM)
    name = "blocks.0.wq.weight"
    planted = {**rules, name: replace(rules[name], eps=rules[name].eps + Mono.of(depth=-2))}
    trained = derivation.params
    sides = {}
    for axis in ("width", "depth"):
        slope = engine_slope(rules[name].multiplier + trained[name].grad, axis, RATIOS)
        gradient = [Check("param", name, slope, slope, 0.01, 8)]     # measured exactly at the compared reading
        (sound,), _ = _eps_checks(derivation, rules, ADAM, axis, RATIOS, gradient, trained, TRAINING_RUN, 1)
        (fault,), _ = _eps_checks(derivation, planted, ADAM, axis, RATIOS, gradient, trained, TRAINING_RUN, 1)
        sides[axis] = sound.side
        assert sound.failure(SMALL_SIZES, ERROR_RATE) is None, sound
        assert (fault.failure(SMALL_SIZES, ERROR_RATE) is not None) == (axis == "depth"), fault
    assert sides == {"width": LOWER, "depth": None}


class _Narrow(nn.Module):
    """A down-projection whose fan-in, width / 2 / granularity, crosses the two axes: its lr is the envelope
    min(granularity^(1/2) n^(-1/2), granularity n^-1) (the incoherent and coherent sign-update branches)."""

    def __init__(self, width=64, granularity=1):
        super().__init__()
        self.embed = nn.Embedding(256, width)
        self.norm = nn.RMSNorm(width)
        self.up = nn.Linear(width, width // 2 // granularity, bias=False)
        self.down = nn.Linear(width // 2 // granularity, width, bias=False)
        self.head = nn.Linear(width, 256, bias=False)

    def forward(self, idx):
        h = self.embed(idx)
        return self.head(h + self.down(torch.relu(self.up(self.norm(h)))))


@cache
def _narrow():
    example = lambda model: (torch.randint(0, 256, (2, 32)),)  # noqa: E731
    traced = trace(_Narrow, example, None, {"idx": "BT"}, axes={"width": (64, 128), "granularity": (1, 2)})
    d = derive_for(traced.graph, ADAM)
    return example, traced, d, parameterize(d, ADAM)


def _safe_end(rule, name: str, width) -> coefficient_interval.Rendered:
    """``name``'s lr as a build at ``width`` times the base width executes it (`coefficient_interval.render`)."""
    return coefficient_interval.render(rule, "lr", {"width": width, "granularity": 1}, f"{name}.lr")


def _assert_safe_end_rows(d, result, checks, placed=()) -> None:
    """Exactly the rows a safe-end lr's first update acts on carry `SAFE_END` or `PLACED` (not its class's update and
    decay rows, which read its rule's lr exactly), and `PLACED` exactly those of the classes in ``placed`` (a declared
    P_eff places their builds, `finite_width.placed`)."""
    def reached(names):
        return {key for key in _rows_reached(d, dict.fromkeys(names, ""), False)
                if key[0] not in ("update", "decay") or key[1] not in names} & checks.keys()
    lrs = {name for name, coefficient in result.transfers["width"] if coefficient == "lr"}
    assert {key for key, c in checks.items() if SAFE_END in c.stated or PLACED in c.stated} == reached(lrs)
    assert {key for key, c in checks.items() if PLACED in c.stated} == reached(placed)


def test_a_safe_end_lr_reads_the_rows_its_step_reaches_against_its_interval():
    """Along width the down-projection's lr branches move apart: it executes the safe end of its interval, and with no
    P_eff declared the rows its update acts on read against that interval (`Check.spread`, `SAFE_END`); its update
    and decay rows read its rule's lr, which the safe end (the envelope's min) is: no spread."""
    example, traced, d, rules = _narrow()
    result = module_conformance(_Narrow, example, traced, d, rules, ADAM, seeds=2, allow_unobservable=True,
                                axes=("width",))
    assert tuple(result.ratios["width"]) == RATIOS
    far = _safe_end(rules["down.weight"], "down.weight", RATIOS[-1])
    note = result.transfers["width"][("down.weight", "lr")]
    assert note == coefficient_interval.why(far, "down.weight.lr") and "the safe end of its interval" in note
    low, high = far.bounds({"width": RATIOS[-1], "granularity": 1})
    assert far.stated == (SAFE_END,) and high > low
    checks = {(c.quantity, c.name): c for c in result["width"] if isinstance(c, Check)}
    own = checks["own", "down.weight"]
    # ratios (1, 2, 4): the least-squares slope weighs the last ratio's log-width by 1 / (2 ln 2), the first's by 0
    assert own.spread == pytest.approx((-math.log(high / low) / (2 * math.log(2)), 0.0), abs=1e-12), own
    assert SAFE_END in own.stated       # its own row is undecided on first-step alignment, its update row determined
    for q in ("update", "decay"):
        assert checks[q, "down.weight"].spread == (0.0, 0.0) and SAFE_END not in checks[q, "down.weight"].stated, q
    assert checks["update", "down.weight"].undetermined is None
    _assert_safe_end_rows(d, result, checks)
    cell = coverage(d, rules, result, ("width",))["down.weight"]["lr"]["width"]
    assert cell.reason.startswith(note), cell


def test_a_declared_p_eff_places_the_rows_a_safe_end_lr_reaches_at_its_branch():
    """At a declared P_eff of 16 every width build sits after the down-projection's sign-coherence meeting
    (`finite_width.placed`): the coherent branch, the safe end it executes, holds there, so the rows its update acts on
    read with no spread, stating the declaration; the lr executed is the same as undeclared."""
    example, traced, d, rules = _narrow()
    declared_d = finite_width.declare(d, ADAM, declared(16.0, "a test's declared P_eff"), damping=0.0)
    branch, premises = finite_width.placed(declared_d, "down.weight", rules["down.weight"].lr, "width", RATIOS)
    assert coefficient_interval.Factor(branch) == _safe_end(rules["down.weight"], "down.weight", RATIOS[-1]).value
    assert finite_width.placed(d, "down.weight", rules["down.weight"].lr, "width", RATIOS) is None
    # before the meeting the other branch; builds straddling it (P_eff 30, `test_a_declared_p_eff_places_...`) none
    sides = {p_eff: finite_width.placed(finite_width.declare(d, ADAM, declared(p_eff, "a test's declared P_eff"),
                                                             damping=0.0), "down.weight", rules["down.weight"].lr,
                                        "width", (1, 2)) for p_eff in (30.0, 1000.0)}
    assert sides[30.0] is None and sides[1000.0][0] != branch and sides[1000.0][0] in rules["down.weight"].lr.groups[0]
    result = module_conformance(_Narrow, example, traced, declared_d, rules, ADAM, seeds=2, allow_unobservable=True,
                                axes=("width",))
    checks = {(c.quantity, c.name): c for c in result["width"] if isinstance(c, Check)}
    own = checks["own", "down.weight"]
    assert own.spread == (0.0, 0.0) and SAFE_END not in own.stated and PLACED in own.stated
    assert set(premises) <= set(own.stated)
    update = checks["update", "down.weight"]
    assert update.undetermined is None and update.failure(SMALL_SIZES, result.level) is None, update
    _assert_safe_end_rows(declared_d, result, checks, ("down.weight",))


def test_a_branch_is_placed_only_from_a_meeting_read_at_the_base_build():
    """A law whose counts move along an axis locates its meeting at the build it was read at (`Crossover.held`): read
    at the base it places the down-projection's lr branch, read at another build it places none (`finite_width.placed`:
    the builds compared hold every other axis at its base)."""
    from dataclasses import replace
    _, _, d, rules = _narrow()
    law = replace(declared(16.0, "a test's declared P_eff"), built=(("granularity", 1.0),))
    lr = rules["down.weight"].lr
    assert finite_width.placed(finite_width.declare(d, ADAM, law, damping=0.0), "down.weight", lr, "width",
                               RATIOS) is not None
    off_base = finite_width.declare(d, ADAM, replace(law, built=(("batch", 2.0),)), damping=0.0)
    assert finite_width.placed(off_base, "down.weight", lr, "width", RATIOS) is None


def test_a_safe_end_lrs_spread_widens_only_the_safe_side():
    """`_transfer_spread` on a synthetic lr and decay executed at 1 within an interval of log-width log(r) / 2 at ratios
    (1, 2, 4): every row the lr's action reaches shifts by [-0.5, 0] (`SAFE_END`), so a slope at the safe end passes
    and one as far on the unsafe side fails; its update and decay rows, which read the rule's lr and decay, shift by
    exactly the executed over the rule's; no P_eff is declared."""
    _, _, d, rules = _narrow()
    rule, low = rules["down.weight"], Mono()
    rendered = coefficient_interval.Rendered(low, low, Mono.of(width=Fraction(1, 2)), (SAFE_END,), True)
    transfers = {("down.weight", c): {r: (Builds({"width": r, "granularity": 1}), rendered) for r in RATIOS[1:]}
                 for c in coefficient_interval.FIELDS}
    x = np.log(np.array(RATIOS, dtype=float))
    spread = _transfer_spread(d, rules, "width", transfers, RATIOS, x, 1)
    exact = {q: np.polyfit(x, [-sum(math.log(c.value({"width": r, "granularity": 1})) for c in read) for r in RATIOS],
                           1)[0] for q, read in (("update", (rule.lr,)), ("decay", (rule.lr, rule.weight_decay)))}
    assert exact["update"] > 0 and exact["decay"] == pytest.approx(0.0, abs=1e-12)     # its decay holds lr wd
    decay = spread.pop(("decay", "down.weight"), (0.0, 0.0, ()))
    assert decay == (pytest.approx(0.0, abs=1e-12),) * 2 + ((),), decay
    assert spread.keys() | {("decay", "down.weight")} == _rows_reached(d, {"down.weight": ""}, False).keys()
    assert spread.pop(("update", "down.weight")) == (pytest.approx(exact["update"], abs=1e-12),) * 2 + ((),)
    assert all(s[:2] == pytest.approx((-0.5, 0.0), abs=1e-12) and s[2] == (SAFE_END,) for s in spread.values()), spread

    def check(error, shift=spread["own", "down.weight"][:2]):
        return Check("own", "down.weight", -1.0, -1.0 + error, 0.01, 8, spread=shift)
    assert check(-0.5).failure(SMALL_SIZES, ERROR_RATE) is None
    assert check(-0.5, (0.0, 0.0)).failure(SMALL_SIZES, ERROR_RATE) is not None
    unsafe = check(0.5)
    assert unsafe.error > unsafe.band(SMALL_SIZES)[1] and unsafe.failure(SMALL_SIZES, ERROR_RATE) is not None


def test_an_lr_executed_at_its_corrected_point_passes_its_update_row():
    """Regression: fc2's lr given a routed count law of known counts (65 positions, 1 of 2 width members: M = 33, 17, 9
    at widths x1, x2, x4) renders one corrected point per build, sqrt(M / 33) below its rule's (`render`). Its update
    row reads the rule's lr, so it shifts by exactly that log-factor's slope and a correct execution passes; read
    unshifted (the point was not recorded, its update row failed) it fails."""
    traced, d, rules = _mlp()
    rule = rules["fc2.weight"]
    counts = (Count("positions", Mono(), 65, None), Count("top", Mono(), 1, None),
              Count("members", Mono.of(width=1), 2, None))
    law = CountLaw(rule.lr, Fraction(1, 2), ((ROUTED_EFFECTIVE_POSITIONS.name, Mono(), counts),))
    moved = {**rules, "fc2.weight": replace(rule, count_laws=(law,))}
    result = module_conformance(BiasedMLP, MLP_EXAMPLE, traced, d, moved, ADAM, seeds=MLP_SEEDS)
    update = {(c.quantity, c.name): c for c in result["width"] if isinstance(c, Check)}["update", "fc2.weight"]
    x = np.log(np.array(result.ratios["width"], dtype=float))
    shift = np.polyfit(x, [0.5 * math.log((1 + 64 / (2 * r)) / 33) for r in result.ratios["width"]], 1)[0]
    assert update.spread == pytest.approx((shift, shift), abs=1e-9) and shift < -0.4, update
    assert update.failure(SMALL_SIZES, result.level) is None, update
    assert replace(update, spread=(0.0, 0.0)).failure(SMALL_SIZES, result.level) is not None, update


def test_strict_param_groups_refuse_what_the_default_renders_at_its_safe_end():
    """By default the down-projection's group executes its lr's safe end and carries its interval; ``strict=True``
    refuses an lr or eps whose branches move apart (`exponents.joint`)."""
    _, traced, _, rules = _narrow()
    scale = {"width": 4 * traced.bases["width"], "granularity": 1}

    def groups(**kwargs):
        return traced.param_groups(_Narrow(**scale), rules, scale, 1e-3, 1e-8, optimizer=ADAM,
                                   reference=traced.bases, base_betas=DEFAULT_BETAS, **kwargs)
    rendered = groups()
    (down,) = (g for g in rendered if g["name"] == "down.weight")
    far = _safe_end(rules["down.weight"], "down.weight", 4)
    transfer = down["transfer"]["lr"]
    assert transfer["executed"] == str(far.value) and transfer["stated"] == SAFE_END.name
    assert transfer["interval"] == pytest.approx(far.bounds({"width": 4, "granularity": 1}, 1e-3), rel=1e-12)
    assert down["lr"] == pytest.approx(transfer["interval"][0], rel=1e-12)
    with pytest.raises(OpenBranchConstants) as refused:
        groups(strict=True)
    transferred = {f"{g['name']}.{c} = " for g in rendered for c in g.get("transfer", {})}
    assert any(what in str(refused.value) for what in transferred), (refused.value, transferred)


def test_a_traced_build_renders_at_the_sizes_its_builder_built():
    """Regression: at granularity x3 the narrow MLP's builder floors its hidden width 32 / 3 to 10, which a count law
    reads as built (`Traced.builds`), not the 11 its exponent rounds to; the reference, the trace's own build, at 32."""
    _, traced, _, _ = _narrow()
    scale = {"width": 64, "granularity": 3}
    builds = traced.builds(_Narrow(**scale), scale, traced.bases)
    (hidden,) = (name for name, dim in traced.graph.dims.items() if dim.size == Mono.of(width=1, granularity=-1))
    assert builds.target_sizes[hidden] == {10} and builds.reference_sizes[hidden] == {32}
    assert builds.target == {"width": 1, "granularity": 3} and builds.reference == {"width": 1, "granularity": 1}


def test_strict_codegen_and_graph_model_groups_refuse_a_safe_end():
    """Regression: `codegen.generate` and the `GraphModel` group wrapper render the down-projection's safe-end lr by
    default and refuse a step coefficient that is not one point under ``strict`` (neither took it)."""
    _, traced, d, rules = _narrow()
    ratios = {"width": 4, "granularity": 1}
    scale = {axis: r * traced.bases[axis] for axis, r in ratios.items()}
    premises = coefficient_premises(d)

    def generated(**kwargs):
        return generate(traced, _Narrow(**scale), rules, scale, 1e-3, 1e-8, reference=traced.bases,
                        base_betas=DEFAULT_BETAS, premises=premises, optimizer=ADAM, **kwargs)
    model = GraphModel(traced.graph, d, rules, Shape(traced.base_sizes, ratios, traced.graph.base_depths))

    def graph_groups(**kwargs):
        return graph_param_groups(model, 1e-3, 1e-8, ADAM, base_betas=DEFAULT_BETAS, **kwargs)
    for groups in (lambda **kw: generated(**kw).groups, graph_groups):
        rendered = groups()
        (down,) = (g for g in rendered if g["name"].startswith("down.weight"))
        assert down["transfer"]["lr"]["stated"] == SAFE_END.name
        with pytest.raises(OpenBranchConstants) as refused:
            groups(strict=True)
        transferred = {f"{g['name'].split('__')[0]}.{c} = " for g in rendered for c in g.get("transfer", {})}
        assert any(what in str(refused.value) for what in transferred), (refused.value, transferred)


def test_a_declared_p_eff_places_the_builds_on_a_side_of_the_meeting():
    """`finite_width.report` on the narrow MLP's down-projection: at P_eff 16 both builds sit after its sign-coherence
    meeting, at 1000 before it, and at 30 they straddle it."""
    _, _, d, _ = _narrow()
    sides = {p_eff: {w.side for r in finite_width.report(d, ADAM, declared(p_eff, "a test's declared P_eff"), "width",
                                                       (1, 2), damping=0.0) if r.param == "down.weight"
                     for w in r.widths} for p_eff in (16.0, 30.0, 1000.0)}
    assert sides == {16.0: {finite_width.AFTER}, 30.0: {finite_width.BEFORE, finite_width.AFTER},
                     1000.0: {finite_width.BEFORE}}


def test_a_module_conformance_result_pickles():
    """A width run's result, its `CheckReading`s (read-only mappings) and safe-end transfers included, round-trips
    through pickle, as the replica's shared measurement (`tests.coverage_replica`) stores it."""
    import pickle
    example, traced, d, rules = _narrow()
    result = module_conformance(_Narrow, example, traced, d, rules, ADAM, seeds=2, allow_unobservable=True,
                                axes=("width",))
    assert ("down.weight", "lr") in result.transfers["width"]
    loaded = pickle.loads(pickle.dumps(result))
    assert repr(loaded) == repr(result)       # its checks hold NaN (no exponent), unequal to itself
    assert loaded.alignment == result.alignment and loaded.transfers == result.transfers


def test_a_row_across_an_undeclared_reads_crossover_names_it():
    """P_eff declared on the down-projection's read alone (`finite_width.declare`): the other sign reads' step-one
    crossovers are unlocated, and a row measured across one is undetermined, naming the read whose P_eff is
    undeclared (`finite_width.unlocated`)."""
    example, traced, d, rules = _narrow()
    (down,) = (op.output.name for op in d.graph.ops if op.param is not None and op.param.name == "down.weight")
    declared_d = finite_width.declare(d, ADAM, {down: declared(16.0, "a test's declared P_eff")}, damping=0.0)
    result = module_conformance(_Narrow, example, traced, declared_d, rules, ADAM, seeds=2, allow_unobservable=True,
                                axes=("width",))
    named = {name for c in result["width"] if isinstance(c, Check) and c.undetermined for name in rules
             if f"rests on {name}'s lr across its sign-coherence crossover, which is unlocated: P_eff undeclared"
             in c.undetermined}
    unlocated = {c.tensor for cs in declared_d.crossovers.values() for c in cs if finite_width.UNDECLARED in c.under}
    assert named == {op.param.name for op in d.graph.ops if op.output.name in unlocated} and down not in unlocated


def _narrow_declared(**p_eff):
    """`_narrow`'s derivation with a P_eff declared for the reads of the given parameters only (by stem)."""
    _, traced, d, _ = _narrow()
    uses = {op.output.name: stem for op in d.graph.ops if op.param is not None
            for stem, positions in p_eff.items() if op.param.name == f"{stem}.weight"}
    found = {use: declared(p_eff[stem], "a test's declared P_eff") for use, stem in uses.items()}
    return traced, finite_width.declare(d, ADAM, found, damping=0.0)


def _crossed(d, ratios) -> list:
    """One crossed row per crossover ``ratios`` cross along width (`Check.crossings`, as `_checks` emits them)."""
    from tensor_engine.validate import SMALL_SIZES
    found = {c for cs in d.crossovers.values() for c in cs if c.axis == "width" and c.applies(1)
             and c.crossed_by(min(ratios), max(ratios), SMALL_SIZES)}
    return [Check("delta", c.tensor, math.nan, math.nan, undetermined="crossed", crossings=(c,)) for c in found]


def test_the_second_sweep_starts_past_every_meeting_its_first_crosses():
    """With the up-projection's and head's reads declared at a P_eff whose meetings (fan-in 64, ~3.1x) sit past the
    down-projection's (fan-in 32 at P_eff 30, ~1.5x), the first sweep (1 .. 4) crosses all three; today's second sweep,
    past the open lr's meeting only, would still cross up's and head's. Planned from the rows' crossings
    (`Check.crossings`), the second starts past the last (`_past_sweep`), reports every meeting, and its rows cross
    none (`_unplaced`); a widest build the caller cannot make refuses it. An unknown crossing beside a finite one of
    the same op and claim leaves the finite end placed; with no placeable meeting there is no second sweep."""
    from tensor_engine.validate import DEFAULT_RATIOS, _past_ratios, _past_sweep, _unplaced
    traced, d = _narrow_declared(up=128.0, head=128.0, down=30.0)
    base, rows = traced.bases["width"], _crossed(d, DEFAULT_RATIOS)
    sweep = _past_sweep(rows, "width", DEFAULT_RATIOS, base, None)
    ends = {op: end for op, _, end in sweep.meetings}
    up, head, down = (next(end for op, end in ends.items() if op.split(".")[0] == stem)
                      for stem in ("up", "head", "down"))
    today = _past_ratios(DEFAULT_RATIOS, base, down)
    assert today[0] < max(up, head) <= DEFAULT_RATIOS[-1] and _unplaced(_crossed(d, today))
    assert sweep.ratios[0] >= max(ends.values()) > sweep.ratios[0] / 2 and not _crossed(d, sweep.ratios)
    assert "up" in _unplaced(rows) and str(sweep).startswith(f"ratios {sweep.ratios}")
    capped = _past_sweep(rows, "width", DEFAULT_RATIOS, base, sweep.ratios[-1] / 2)
    assert capped.ratios is None and "exceeds" in capped.refused
    unknown = [replace(check, crossings=tuple(c.unlocated() for c in check.crossings)) for check in rows]
    both = _past_sweep(rows + unknown[:1], "width", DEFAULT_RATIOS, base, None)
    assert both.ratios == sweep.ratios and None in {end for *_, end in both.meetings}
    assert _past_sweep(unknown, "width", DEFAULT_RATIOS, base, None) is None
    assert _past_sweep([], "width", DEFAULT_RATIOS, base, None) is None


def _routed():
    """`test_routing`'s tied router at top 1 (its expert's eps operand leaves a selection tail), measured at batch 1."""
    from tests.test_routing import _tied_router
    graph = validate.at_measurement(_tied_router(cut=False, top=1), {"d": 16, "experts": 8, "top": 1}, {}, batch=1,
                                    seq=8)
    return derive_for(graph, ADAM)


def test_the_held_build_decides_a_routed_damped_rows_selection_tail():
    """A routed member's eps tail is located from its counts (c = P k / N, `route.SelectionTail`): along experts, the
    damped row's crossings (`damped_crossings`, what its row reads) hold the batch at the build's held ratio. At the
    base batch the sweep leaves the tail's region; at a batch held far past it the run stays inside, so the row is
    not crossed there. A crossover located from a count moving along a held axis is unknown there
    (`_held_located`), kept at its base."""
    from tensor_engine.primitives.route import SelectionTail
    from tensor_engine.validate import _held_located, damped_crossings
    d = _routed()
    tails = {b: [c for c in damped_crossings(d, "expert", ADAM, "experts", (1.0, 2.0), 1, {"batch": b, "tokens": b})
                 if isinstance(c, SelectionTail)] for b in (1.0, 2.0 ** 14)}
    assert len(tails[1.0]) == 1 and tails[2.0 ** 14] == [], tails
    _, declared_d = _narrow_declared(up=128.0, head=128.0, down=30.0)
    c = next(c for cs in declared_d.crossovers.values() for c in cs if c.crossover is not None and c.base)
    moving = replace(c, base=(replace(c.base[0], size=c.base[0].size + Mono.of(depth=1)), *c.base[1:]))
    assert _held_located(moving, {"depth": 2.0}).crossover is None
    assert _held_located(moving, {"depth": 1.0}) is moving and _held_located(c, {"depth": 2.0}) is c
    count = replace(c.base[0], size=c.base[0].size + Mono.of(width=1, depth=1))     # moving along the swept axis too
    assert _held_located(replace(c, others=(count,)), {"depth": 2.0}).crossover is None


class _TwoLatents(nn.Module):
    """`test_norm_eps_dominance._LatentModule` with a second fixed latent norm (``latent2``) read through a width
    projection of the first: its region is where ``latent``'s reading holds."""

    def __init__(self, width: int = 32):
        super().__init__()
        self.embed, self.w = nn.Embedding(64, width), nn.Linear(width, width, bias=False)
        self.h, self.kv, self.latent = nn.RMSNorm(width), nn.Linear(width, 16, bias=False), nn.RMSNorm(16)
        self.up, self.g = nn.Linear(16, width, bias=False), nn.RMSNorm(width)
        self.kv2, self.latent2, self.u = nn.Linear(width, 16, bias=False), nn.RMSNorm(16), nn.Linear(16, 64)

    def forward(self, idx):
        x = self.embed(idx)
        x = x + self.w(F.gelu(x))
        y = self.latent(self.kv(self.h(x)))
        return self.u(self.latent2(self.kv2(self.g(x + self.up(y)))))


def test_a_floored_divisors_location_is_unlocated_by_its_own_or_an_upstream_moment_moving_along_a_held_axis():
    """A floored divisor's crossover (`solve._eps_crossovers`) is located from its moment and, through the region it is
    read over, its upstream divisors' moments: both are in `Crossover.others`. Placed at 2x, it stays located with the
    depth held off its base while neither moves along depth, and is unknown there once either does (planted)."""
    from tensor_engine.crossover import FLOORED_DIVISOR
    from tensor_engine.validate import _held_located
    traced = trace(_TwoLatents, lambda m: (torch.randint(0, 64, (4, 8)),), None, {"idx": "BT"},
                   axes={"width": (32, 64)})
    (c,) = {c for cs in derive_for(traced.graph, ADAM).crossovers.values() for c in cs
            if c.claim == FLOORED_DIVISOR and c.tensor == "latent2.weight"}
    assert [b.what for b in c.others] == ["latent2.weight's eps moment", "latent.weight's eps moment"]
    located = replace(c, crossover=2.0)
    assert _held_located(located, {"depth": 2.0}) is located
    for index in (0, 1):
        moved = replace(located, others=tuple(replace(b, size=b.size + Mono.of(depth=1)) if i == index else b
                                              for i, b in enumerate(located.others)))
        assert _held_located(moved, {"depth": 2.0}).crossover is None, index
        assert _held_located(moved, {"depth": 1.0}) is moved


def test_a_selection_tail_is_an_unplaceable_crossing():
    """A routed damped row's selection tail (no claim, no single axis, no meeting) is carried by the planner as a
    meeting of unknown end (`_past_sweep`: alone, no second sweep) and named by the report (`_unplaced`)."""
    from tensor_engine.primitives.route import SelectionTail
    from tensor_engine.validate import DEFAULT_RATIOS, _past_sweep, _unplaced, damped_crossings
    (tail,) = (c for c in damped_crossings(_routed(), "expert", ADAM, "experts", (1.0, 2.0), 1)
               if isinstance(c, SelectionTail))
    row = Check("damped", "expert", math.nan, math.nan, undetermined="crossed", crossings=(tail,))
    assert _past_sweep([row], "experts", DEFAULT_RATIOS, 8.0, None) is None
    traced, d = _narrow_declared(up=128.0, head=128.0, down=30.0)
    rows = [*_crossed(d, DEFAULT_RATIOS), row]
    sweep = _past_sweep(rows, "width", DEFAULT_RATIOS, traced.bases["width"], None)
    assert sweep.ratios is not None and ("expert", "selection tail", None) in sweep.meetings
    assert "selection tail of expert along " in _unplaced([row]) and "at an unknown ratio" in _unplaced([row])


def test_a_depth_stack_measured_along_width_reads_its_locations_at_the_held_depth(monkeypatch):
    """End to end: traced at one block, a depth stack is measured along width at two (a one-block stack has no
    in-stack update), the depth held off its base (`Executed.held`), so each depth read's width split, located from
    its sources (a count along depth), is unknown there (`_held_located`): its base location is not the build's."""
    from tests.test_attnres_residual_reading import BATCH, SEQ, VOCAB, Net
    seen = []
    original = validate._held_located

    def spy(c, held):
        out = original(c, held)
        seen.append((c.tensor, c.claim, c.axis, dict(held), out.crossover))
        return out
    monkeypatch.setattr(validate, "_held_located", spy)

    def build(width, depth):
        return Net(width, depth, True)

    def example(m):
        return (torch.randint(0, VOCAB, (BATCH, SEQ)),)
    torch.manual_seed(0)
    traced = trace(build, example, None, {"idx": "BT"}, axes={"width": (32, 64), "depth": (1, 2)})
    d = derive_for(traced.graph, ADAM)
    validate.module_conformance(build, example, traced, d, parameterize(d, ADAM), ADAM, seeds=2, axes=("width",),
                                ratios={"width": validate.DEFAULT_RATIOS, "depth": (2.0, 4.0, 8.0)},
                                allow_unobservable=True)
    split = {(held.get("depth"), at) for tensor, claim, axis, held, at in seen
             if tensor.startswith("depth_read") and claim == "propagation_split" and axis == "width"}
    assert split == {(2.0, None)}, split
    assert 0.0625 in {c.crossover for cs in d.crossovers.values() for c in cs if c.tensor.startswith("depth_read")
                      and c.claim == "propagation_split" and c.axis == "width"}          # located at the base


def test_a_meeting_located_from_a_count_moving_along_the_held_depth_leaves_its_rows_crossed_at_an_unknown_ratio():
    """End to end: the depth stack's declared derivation (`finite_width.declare`), its w2 sign read's fan-in (a count
    moving along width, `Crossover.others`) given a depth factor as a fan-in of n L would have (planted: the frontend
    refuses a size along depth beside a depth stack, so no traced model has one), measured along width
    at depth 2 (`Executed.held`). Its P_eff base moves along no axis, so at the base its meeting sits before the sweep,
    crossing no row; its fan-in at the held build is not the base's, so the rows reading it are crossed at an unknown
    ratio (`_held_located` over `Crossover.located_by`)."""
    from tests.test_attnres_residual_reading import BATCH, SEQ, VOCAB, Net
    w2 = "blocks.0.mlp.w2.weight"

    def build(width, depth):
        return Net(width, depth, True)

    def example(m):
        return (torch.randint(0, VOCAB, (BATCH, SEQ)),)

    def deep(c):
        return replace(c, others=tuple(replace(b, size=b.size + Mono.of(depth=1)) for b in c.others)) if (
            c.tensor == w2) else c
    torch.manual_seed(0)
    traced = trace(build, example, None, {"idx": "BT"}, axes={"width": (32, 64), "depth": (1, 2)})
    d = derive_for(traced.graph, ADAM)
    declared_d = finite_width.declare(d, ADAM, finite_width.counted(d), damping=0.0)
    moved = replace(declared_d, crossovers={k: tuple(map(deep, cs)) for k, cs in declared_d.crossovers.items()})
    (read,) = {c for cs in moved.crossovers.values() for c in cs
               if c.tensor == w2 and c.claim == "sign_update_coherence" and c.regime == "step one"}
    (fan_in,) = (b for b in read.others if b.input == "fan_in")
    assert not any(b.size.axes & {"depth"} for b in read.base) and {"depth", "width"} <= fan_in.size.axes
    assert read.crossover < 1 and not read.crossed_by(1.0, validate.DEFAULT_RATIOS[-1], validate.SMALL_SIZES)
    result = validate.module_conformance(build, example, traced, moved, parameterize(d, ADAM), ADAM, seeds=2,
                                         axes=("width",), ratios={"width": validate.DEFAULT_RATIOS,
                                                                  "depth": (2.0, 4.0, 8.0)}, allow_unobservable=True)
    rows = [c for c in result["width"] if isinstance(c, Check) and any(x.tensor == w2 for x in c.crossings)]
    assert {(c.quantity, c.name) for c in rows} >= {("step", w2), ("own", w2), ("delta", w2)}, rows
    for row in rows:
        assert row.undetermined is not None and validate.Unresolved.CROSSOVER in row.unresolved, row
        assert {x.crossover for x in row.crossings if x.tensor == w2} == {None}, row.crossings


def test_a_row_no_open_lr_reaches_is_read_from_the_second_sweep(monkeypatch):
    """End to end: the up-projection's delta and step rows, crossed by its own meeting in the first sweep and reached by
    no open lr, are read from the second sweep, which `module_conformance` chose past every meeting and reports (the
    same cells with the two sweeps' shifts sharing their readings, `_Shifts.at`, or not)."""
    example, *_ = _narrow()
    traced, d = _narrow_declared(up=128.0, head=128.0, down=30.0)
    rules = parameterize(_narrow()[2], ADAM)
    result = module_conformance(_Narrow, example, traced, d, rules, ADAM, seeds=2, allow_unobservable=True,
                                axes=("width",), past=True)
    sweep = result.sweeps["width"]
    assert sweep.ratios == result.past["width"].ratios["width"] and sweep.unplaced is None
    cells = coverage(d, rules, result, ("width",))
    monkeypatch.setattr(_Shifts, "at", lambda self, ratios: _Shifts(self.d, self.rules, self.axis, ratios))
    assert coverage(d, rules, result, ("width",)) == cells
    cell = cells["up.weight"]["lr"]["width"]
    assert cell.reason.startswith(f"rows delta up.weight, step up.weight measured at width ratios {sweep.ratios}, "
                                  "past every meeting")


def test_an_envelope_is_read_off_the_sign_crossover_only_as_its_two_branches():
    """`finite_width.sign_branches`: the down-projection's lr is the min of its sign-coherence crossover's two branches,
    the coherent one binding as width grows; a max of the same two power laws is not. The table says every lr
    envelope renders at its interval's safe end."""
    _, _, d, rules = _narrow()
    lr = rules["down.weight"].lr
    coherent, incoherent = finite_width.sign_branches(d, "down.weight", lr)
    grow, shrink = {"width": Fraction(1)}, {"width": Fraction(-1)}
    assert lr == mono_min([coherent, incoherent])
    assert lr.at(grow) == coherent.at(grow) != incoherent.at(grow) and lr.at(shrink) == incoherent.at(shrink)
    assert finite_width.sign_branches(d, "down.weight", mono_max([coherent, incoherent])) is None
    assert is_envelope(rules["norm.weight"].lr)
    table = format_table(rules)
    assert all(f"{name}: its lr's branch depends on the build's sizes; rendering returns the safe end of its interval"
               in table for name in ("down.weight", "norm.weight")), table

def test_the_past_sweep_replaces_only_the_rows_it_resolves_and_every_failure_stays():
    """`coverage._merged_rows`: a row undetermined or unread in the base sweep and decided in the past sweep is read
    from it, whatever reaches it (an open lr's row or not); a base failure stays, and so does a past failure on a row
    the base sweep decided: the cell fails on both. A past row measured but not read (`Check.unresolved`) beside a
    decided base row is returned beside it, the base row judged. A past row failing with units unread replaces
    nothing: its failure sits beside the crossed base row, whose loss stays. One the base sweep lacks is kept, unread."""
    def check(quantity, measured, undetermined=None, unresolved=frozenset()):
        return Check(quantity, "w", -1.0, measured, 0.01, 8, undetermined=undetermined, unresolved=unresolved)
    keys = [("update", "w"), ("delta", "w"), ("own", "w"), ("step", "w"), ("damped", "w"), ("decay", "w"),
            ("grad", "w"), ("param", "w"), ("eps", "w"), ("forward", "w")]
    refuted = Check("grad", "w", math.nan, -0.3, 0.01, 8, undetermined="refuted alignment", refuted="refuted alignment")
    base = {keys[0]: check("update", 0.0, "w's lr is open"), keys[1]: check("delta", 0.0), keys[2]: check("own", -1.0),
            keys[4]: check("damped", -1.0), keys[5]: check("decay", 0.0, "measured across a crossover"),
            keys[6]: refuted, keys[7]: check("param", 0.0, "measured across a crossover"),
            keys[8]: check("eps", math.nan, "measured across a crossover", frozenset({validate.Unresolved.CROSSOVER}))}
    later = {keys[0]: check("update", -1.0), keys[1]: check("delta", -1.0), keys[2]: check("own", 0.0),
             keys[3]: check("step", 0.0, "w's lr is open"),
             keys[4]: check("damped", math.nan, "mixed at roundoff", frozenset({validate.Unresolved.MIXED_ROUNDOFF})),
             keys[5]: check("decay", -1.0), keys[6]: check("grad", -1.0),
             keys[7]: replace(check("param", -1.0), unmeasured="units unread"),
             keys[8]: replace(check("eps", 0.0), unmeasured="some units unread"),
             keys[9]: replace(check("forward", -1.0), unmeasured="units unread")}
    here, there = object(), object()        # each row's `_Shifts`, at its sweep's ratios
    found, moved, lost = _merged_rows(keys, base, here, (later, there), ERROR_RATE)
    # decay: no open lr reaches it; grad: refuted in the first sweep, kept; param: the second's verdict unmeasured;
    # eps: the second fails with units unread, beside the crossed first
    assert moved == [keys[0], keys[5]] and lost == [later[keys[4]]]
    assert _outcome(later[keys[8]], ERROR_RATE) is Outcome.FAILED
    assert [(k, c, s) for k, c, s in found] == [(keys[0], later[keys[0]], there), (keys[1], base[keys[1]], here),
                                                (keys[2], base[keys[2]], here), (keys[2], later[keys[2]], there),
                                                (keys[3], later[keys[3]], there), (keys[4], base[keys[4]], here), (keys[5], later[keys[5]], there),
                                                (keys[6], refuted, here), (keys[7], base[keys[7]], here),
                                                (keys[8], base[keys[8]], here), (keys[8], later[keys[8]], there),
                                                (keys[9], later[keys[9]], there)]
    cell = _cell("w", "lr", keys[:4], found[:4], ERROR_RATE, {keys[3]: "its step is unread"})
    assert cell.status is Outcome.FAILED and str(base[keys[1]]) in cell.reason and str(later[keys[2]]) in cell.reason
    assert _merged_rows(keys, base, here, None, ERROR_RATE) == (
        [(k, base[k], here) for k in (*keys[:3], *keys[4:9])], [], [])


def test_a_row_refuting_its_premise_fails_its_cell():
    """A row whose run refutes the premise its derived exponent rests on (`Check.refuted`, e.g. a first step's
    alignment) fails its coverage cell, as `validate.gate` fails it, though its exponent is left undetermined."""
    refuted = Check("own", "w", math.nan, -0.3, 0.01, 8, undetermined="the first steps refute alignment",
                    refuted="the first steps refute alignment")
    cell = _cell("w", "lr", [("own", "w")], [(("own", "w"), refuted, object())], ERROR_RATE, {})
    assert cell.status is Outcome.FAILED and str(refuted) in cell.reason


class _Dense(nn.Module):
    """A dense projection from width / granularity features to width under a random readout: fed i.i.d. Gaussian
    inputs, with the probe loss's cotangent independent of them, its first sign step meets the routed positions law's
    premises at full exposure (P_eff its uses per step), and its lr is the sign envelope (`_Narrow`'s down-projection's)."""

    def __init__(self, width=64, granularity=1):
        super().__init__()
        self.w = nn.Linear(width // granularity, width, bias=False)
        self.head = nn.Linear(width, 8, bias=False)

    def forward(self, x):
        return self.head(self.w(x))


@cache
def _dense(batch: int, seq: int):
    """(example, traced, derivation, rules, P_eff = the read's uses per step, the derivation declared at it)."""
    example = lambda model: (torch.randn(batch, seq, model.w.in_features),)  # noqa: E731
    traced = trace(_Dense, example, None, {"x": "BTF"}, axes={"width": (64, 128), "granularity": (1, 2)})
    d = derive_for(traced.graph, ADAM)
    (use,) = (op.output.name for op in param_uses(d.graph, "w.weight"))
    positions = finite_width.counted(d)[use]
    assert positions.inverse == routed(batch * seq, 1.0).inverse        # its uses per step, a dense read's exposure
    return example, traced, d, parameterize(d, ADAM), positions, finite_width.declare(d, ADAM, positions, damping=0.0)



def _dense_run(batch: int, seq: int, side: str):
    """A width run of `_Dense` at ``batch`` x ``seq`` uses per step, every build on ``side`` of the meeting: whatever
    the side, its lr executes its interval's safe end; the rows its update acts on read at the branch the declared
    P_eff places (`finite_width.placed`), stating it, and its update row reads its rule's lr: both pass, and the
    update row identifies the lr both ways."""
    example, traced, d, rules, positions, declared_d = _dense(batch, seq)
    (read,) = (r for r in finite_width.report(d, ADAM, positions, "width", (1, 2, 4), damping=0.0)
               if r.param == "w.weight")
    assert {w.side for w in read.widths} == {side}
    result = module_conformance(_Dense, example, traced, declared_d, rules, ADAM, seeds=3, allow_unobservable=True,
                                axes=("width",))
    note = result.transfers["width"][("w.weight", "lr")]
    assert note == coefficient_interval.why(_safe_end(rules["w.weight"], "w.weight", max(result.ratios["width"])),
                                            "w.weight.lr")
    checks = {(c.quantity, c.name): c for c in result["width"] if isinstance(c, Check)}
    own, update = checks["own", "w.weight"], checks["update", "w.weight"]
    # after the meeting the coherent branch executed holds (no spread); before it the incoherent one, above it
    assert (own.spread == (0.0, 0.0)) == (side == finite_width.AFTER) and own.spread[0] <= 0, own
    assert update.spread == (0.0, 0.0), update      # the safe end is the rule's own lr (the envelope's min)
    assert update.undetermined is None and update.failure(SMALL_SIZES, result.level) is None, update
    _assert_safe_end_rows(declared_d, result, checks, ("w.weight",))
    cell = coverage(declared_d, rules, result, ("width",))["w.weight"]["lr"]["width"]
    assert cell.status is Outcome.ONSET and note in cell.reason, cell


def test_before_its_meeting_a_dense_reads_lr_executes_its_safe_end():
    """At P_eff = 512 uses per step every build sits before the meeting; the declared P_eff sets no coefficient."""
    _dense_run(4, 128, finite_width.BEFORE)


def test_after_its_meeting_a_dense_reads_lr_executes_its_safe_end():
    """At P_eff = 16 uses per step every build's fan-in sits after the meeting."""
    _dense_run(2, 8, finite_width.AFTER)


def test_an_lr_executed_below_its_interval_fails_its_update_row_and_lr_cell():
    """An emitted lr envelope shifted by width^-1 executes below its derived interval by more than its width: the
    update row, read at the branch the declared P_eff places (no spread), fails, and so does its lr cell."""
    example, traced, _, rules, _, declared_d = _dense(2, 8)
    rule = rules["w.weight"]
    shifted = {**rules, "w.weight": replace(rule, lr=rule.lr - Mono.of(width=1))}
    result = module_conformance(_Dense, example, traced, declared_d, shifted, ADAM, seeds=3, allow_unobservable=True,
                                axes=("width",))
    update = {(c.quantity, c.name): c for c in result["width"] if isinstance(c, Check)}["update", "w.weight"]
    assert update.undetermined is None and update.spread == (0.0, 0.0), update
    assert update.error < update.band(SMALL_SIZES)[0] and update.failure(SMALL_SIZES, result.level) is not None, update
    cell = coverage(declared_d, shifted, result, ("width",))["w.weight"]["lr"]["width"]
    assert cell.status is Outcome.FAILED, cell


def test_an_lr_executed_at_its_unsafe_end_fails_its_update_row(monkeypatch):
    """The dense read's lr executed at its interval's high end (`torch_bridge.render` patched) moves its update row
    above the derived slope, the side its spread does not widen: the row fails."""
    from tensor_engine import torch_bridge
    example, traced, _, rules, _, declared_d = _dense(2, 8)
    real = torch_bridge.render

    def high(rule, coefficient, *args):
        found = real(rule, coefficient, *args)
        return replace(found, value=found.high) if (rule.param, coefficient) == ("w.weight", "lr") else found
    monkeypatch.setattr(torch_bridge, "render", high)
    result = module_conformance(_Dense, example, traced, declared_d, rules, ADAM, seeds=3, allow_unobservable=True,
                                axes=("width",))
    update = {(c.quantity, c.name): c for c in result["width"] if isinstance(c, Check)}["update", "w.weight"]
    assert update.undetermined is None and update.spread[1] == pytest.approx(0.0, abs=1e-12), update
    assert update.error > update.band(SMALL_SIZES)[1] and update.failure(SMALL_SIZES, result.level) is not None, update


def test_a_modules_damped_row_dropping_different_units_at_roundoff_is_undetermined(monkeypatch):
    """`module_conformance`, each damped parameter given a second unit at roundoff (unread: a user module has no float64
    rebuild) at the first width ratio only: its limiting unit would switch between the ratios, so every damped row is
    undetermined, naming the units dropped per ratio and seed."""
    example, traced, _, rules, _, declared_d = _dense(2, 8)
    real, widths = validate.smallest_damped, []

    def build(*args, **kwargs):
        model = _Dense(*args, **kwargs)
        widths.append(model.w.out_features)
        return model

    def smallest(steps, blocks):
        sizes, _ = real(steps, blocks)
        drop = widths[-1] == widths[0]
        return ({name: units + [math.inf if drop else units[0] / 2] for name, units in sizes.items()},
                {name: {len(units): {0: validate.AtRoundoff(1e-7)}} if drop else {} for name, units in sizes.items()})
    monkeypatch.setattr(validate, "smallest_damped", smallest)
    result = module_conformance(build, example, traced, declared_d, rules, ADAM, seeds=2, allow_unobservable=True,
                                axes=("width",))
    damped = [c for c in result["width"] if isinstance(c, Check) and c.quantity == "damped"]
    assert {c.name for c in damped} == {"w.weight", "head.weight"}
    assert all("its units unread at roundoff differ across the ratios or seeds (ratio 1: [1], ratio 1: [1], ratio 2: []"
               in c.undetermined and validate.Unresolved.MIXED_ROUNDOFF in c.unresolved for c in damped), damped
