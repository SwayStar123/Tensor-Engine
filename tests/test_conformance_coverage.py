"""Module conformance's class checks (a class's own step, its decay, its eps against the measured gradient) and the
coverage map of every emitted coefficient (`tensor_engine.coverage`, `verification.conformed`)."""
from dataclasses import replace
from functools import cache

import pytest
import torch
from torch import nn

from tensor_engine import ADAM, Mono, derive_for, parameterize
from tensor_engine import calculus
from tensor_engine.bounds import UPPER, Bound
from tensor_engine.calculus import SOAP
from tensor_engine.coverage import ALTERNATIVE, coverage, identified
from tensor_engine.frontend import canonical_graph, trace
from tensor_engine.parameterization import COEFFICIENTS
from tensor_engine.validate import (DEPARTURE, ERROR_RATE, SIGNAL_FLOOR, SMALL_SIZES, Check, HeldSelection,
                                    _gradient_signal, _node_positions, engine_slope, fired, module_conformance,
                                    n_tests, own_bounded, own_change, param_uses)
from tensor_engine.validate import measured as quantities
from tensor_engine.verification import Level, Outcome, conformed, summary
from tests.known_misses import listed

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


def test_class_checks_fire_on_pre_norm_blocks_nowhere_and_on_post_norm_ones_only_where_listed(post, measured):
    """The null: on the pre-norm stack no class's own step or decay outgrows the whole step's change, and every eps
    tracks its measured gradient. The post-norm stack's are known misses (P420 B1)."""
    expected = set(listed("post-norm stack class checks")) if post else set()
    assert _fired(measured, CLASS_CHECKS) == expected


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


def test_coverage_names_every_coefficient_and_conformed_rules_list_the_unpassed(post, measured):
    """Every emitted coefficient gets a cell; a failed one is a miss on every coefficient (`verification.failed`), each
    keeping its own cell; the summary names the cells not passed."""
    _, traced, derivation, rules = _case(post)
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
    assert bool(failed) == post
    text = summary(out)
    for name, by_coef in cells.items():
        for c, by_axis in by_coef.items():
            cell = by_axis["depth"]
            assert (f"{name} {c} (depth)" in text) == (cell.status is not Outcome.PASSED or bool(cell.reason))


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


class MergedBatchNorm(nn.Module):
    """A conv bias, positions merged by ``flatten``, then BatchNorm: the norm centres the bias away exactly, but the
    derivation stops the invariance at the merge (findings 2026-11-21) and keeps the bias's step coefficients."""

    def __init__(self, width):
        super().__init__()
        self.conv, self.bn, self.fc = nn.Conv2d(3, width, 3, padding=1), nn.BatchNorm1d(width), nn.Linear(width, 10)

    def forward(self, x):
        return self.fc(torch.relu(self.bn(self.conv(x).flatten(2))).mean(-1))


def test_a_loss_invariant_class_fails_its_step_coefficients_through_the_gate():
    """P157's bug class (a bias before a centring norm given coefficients): its gradient is rounding residue (about
    eps64 / eps32, far below `SIGNAL_FLOOR`), so its finding fails the gate and its lr, eps and decay cells; its
    gradient's slopes are not fitted; every other class's ratio is about 1."""
    example = lambda model: (torch.randn(4, 3, 6, 6),)  # noqa: E731
    traced = trace(MergedBatchNorm, example, (16, 32), {"x": "BCHW"})
    derivation = derive_for(traced.graph, ADAM)
    rules = parameterize(derivation, ADAM)
    assert rules["conv.bias"].lr is not None
    result = module_conformance(MergedBatchNorm, example, traced, derivation, rules, ADAM, seeds=3)
    signal = dict(result.signal["width"])
    assert max(signal.pop("conv.bias")) < SIGNAL_FLOOR / 1e3, result.signal
    assert all(abs(r - 1) < 1e-3 for ratios in signal.values() for r in ratios), signal
    assert [line.split()[:2] for line in fired(result["width"], SMALL_SIZES)] == [["signal", "conv.bias"]]
    assert not {("param", "conv.bias"), ("step", "conv.bias"), ("own", "conv.bias")} & quantities(result["width"])
    cells = coverage(derivation, rules, result, traced.build_axes)
    assert {(name, c) for name, by_coef in cells.items() for c, by_axis in by_coef.items()
            if by_axis["width"].status is Outcome.FAILED} == {("conv.bias", c) for c in ("lr", "eps", "weight_decay")}


class _Stub:
    """The traced attributes `_gradient_signal` reads, for a plain module (no stacks, names as the module's)."""
    stack_outside = {}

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
                                 {"w"})
    return None if found is None else found["w"]


def test_the_signal_reads_values_that_cancel_under_a_sum_as_real():
    """Logits (z, -z) sum to zero, so the measured loss (their sum) reads residue; the cross entropy depends on z. The
    random cotangent reads the real gradient: the outputs depend on it, only the summed loss's slopes are not read."""
    outputs, loss = _signal(lambda z: torch.cat([z, -z], -1))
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
    upper bound closes only the larger side."""
    two_sided, upper = Check("forward", "y", 0.0, 0.0, 0.05, 8), Check("own", "w", 0.0, 0.0, 0.05, 8, Bound(UPPER, ""))
    assert identified(two_sided, {1: ALTERNATIVE, -1: -3 / 16}) == {"larger"}
    assert identified(two_sided, {1: ALTERNATIVE, -1: -ALTERNATIVE}) == {"larger", "smaller"}
    assert identified(upper, {1: ALTERNATIVE, -1: -ALTERNATIVE}) == {"larger"}
    # a one-for-one move read off fitted slopes (`engine_slope`) can round just below 1/2, as here or at that rounding
    fitted = engine_slope(Mono.of(width=1.5), "width", (1, 2, 4)) - engine_slope(Mono.of(width=1), "width", (1, 2, 4))
    for move in (fitted, ALTERNATIVE - 1e-12):
        assert identified(two_sided, {1: move, -1: -move}) == {"larger", "smaller"}, move


def test_own_carries_its_leading_uses_bound(monkeypatch):
    """A one-sided change at fc2's use (here a planted upper bound, as an unattained claim or a first step's rank-one
    lift gives) makes fc2's own change one-sided too."""
    import tensor_engine.validate as validate
    traced, derivation, rules = _mlp()
    (use,) = [op.output.name for op in param_uses(derivation.graph, "fc2.weight")]
    real = validate.bounds
    monkeypatch.setattr(validate, "bounds", lambda d, grads, axis, first: {**real(d, grads, axis, first),
                                                                           ("delta", use): Bound(UPPER, "planted")})
    m, bound = own_bounded(derivation, "fc2.weight", "width", (1, 2, 4), None)
    assert m == own_change(derivation, "fc2.weight", "width", [use]) and bound.side == UPPER and "planted" in bound.why


def test_own_is_two_sided_where_an_unbounded_use_ties_its_lead(monkeypatch):
    """A layer applied twice (the same weight's two uses lead together): one use's change one-sided, the other's
    two-sided, so its own change is attained two-sided."""
    import tensor_engine.validate as validate
    traced = trace(Twice, MLP_EXAMPLE, (16, 32), {"x": "BF"})
    derivation = derive_for(traced.graph, ADAM)
    first, second = [op.output.name for op in param_uses(derivation.graph, "fc.weight")]
    real = validate.bounds
    monkeypatch.setattr(validate, "bounds", lambda d, grads, axis, step: {**real(d, grads, axis, step),
                                                                          ("delta", first): Bound(UPPER, "planted")})
    slopes = [engine_slope(own_change(derivation, "fc.weight", "width", [use]), "width", (1, 2, 4))
              for use in (first, second)]
    assert abs(slopes[0] - slopes[1]) < 1e-9, slopes
    assert own_bounded(derivation, "fc.weight", "width", (1, 2, 4), None)[1] is None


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


def test_a_wrong_rank_in_soaps_singular_value_eps_is_at_best_consistent(monkeypatch):
    """SOAP's eps on the singular values (`calculus._singular`) with its counted rank planted one power of width too
    large: fc2's emitted eps moves (its rank grows with width), and its cell is not passed or bounded (the eps check
    reads the planted law too)."""
    traced = trace(BiasedMLP, MLP_EXAMPLE, (16, 32), {"x": "BF"})
    right = parameterize(derive_for(traced.graph, SOAP), SOAP)
    singular = calculus._singular
    monkeypatch.setattr(calculus, "_singular", lambda g, b_in, b_out, rank: singular(g, b_in, b_out,
                                                                                    rank + Mono.of(width=1)))
    derivation = derive_for(traced.graph, SOAP)
    rules = parameterize(derivation, SOAP)
    assert rules["fc2.weight"].eps != right["fc2.weight"].eps
    result = module_conformance(BiasedMLP, MLP_EXAMPLE, traced, derivation, rules, SOAP, seeds=MLP_SEEDS)
    cell = coverage(derivation, rules, result, traced.build_axes)["fc2.weight"]["eps"]["width"]
    assert cell.status in (Outcome.FAILED, Outcome.CONSISTENT), cell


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
    predicted = Check("forward", "x", 0.0, 0.0, se, seeds).power(DEPARTURE, level)
    noise = 3 * (predicted * (1 - predicted) / runs) ** 0.5 + 0.01      # plus the plug-in se's own spread
    assert abs(beyond - predicted) < noise and null < level / 2 + 3 * (level / 2 / runs) ** 0.5, (beyond, predicted,
                                                                                                 null)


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


@pytest.mark.parametrize("pilot, cap", [(1, 12), (13, 12)])
def test_verify_refuses_a_pilot_outside_two_to_the_seed_cap(pilot, cap):
    import tensor_engine.validate as validate
    with pytest.raises(ValueError, match="pilot seeds"):
        validate.verify(BiasedMLP, MLP_EXAMPLE, {"x": "BF"}, ADAM, {"width": (16, 32)}, pilot_seeds=pilot,
                        max_seeds=cap)
