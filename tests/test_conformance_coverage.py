"""Module conformance's class checks (a class's own step, its decay, its eps against the measured gradient) and the
coverage map of every emitted coefficient (`tensor_engine.coverage`, `verification.conformed`)."""
from dataclasses import replace
from functools import cache

import pytest
import torch
import torch.nn.functional as F
from torch import nn

from tensor_engine import ADAM, Mono, derive_for, parameterize
from tensor_engine.bounds import LOWER
from tensor_engine.coverage import (FIRST_STEP, INIT, STEP_COEFFICIENTS, TRAINED_UNCHECKED, TRAINING_READING,
                                    coverage)
from tensor_engine.frontend import trace
from tensor_engine.parameterization import PRODUCT_COEFFICIENTS
from tensor_engine.model_zoo import torch_models as zoo
from tensor_engine.validate import (ERROR_RATE, SMALL_SIZES, Check, _eps_checks, engine_slope, fired,
                                    module_conformance, n_tests)
from tensor_engine.verification import Level, Outcome, conformed, summary
from tests.known_misses import listed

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


CLASS_CHECKS = ("step", "eps", "decay")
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


def test_a_too_small_decay_is_never_reported_passed():
    """The decay check is one-sided: a decay L^2 too small does not fail it, and its coverage cell says bounded (or
    underpowered), never passed. (A too-small lr is not caught either where upstream changes dominate its use's.)"""
    _, traced, derivation, _ = _case(False)
    planted = _planted("weight_decay", -2)
    cell = coverage(derivation, planted, _measure(False, planted), traced.build_axes)[PLANTED]["weight_decay"]["depth"]
    assert cell.status in (Outcome.BOUNDED, Outcome.UNDERPOWERED), cell


def test_coverage_names_every_coefficient_and_conformed_rules_list_the_unpassed(post, measured):
    """Every emitted coefficient gets a cell; a failed one fails its verification; the summary names the rest."""
    _, traced, derivation, rules = _case(post)
    cells = coverage(derivation, rules, measured, traced.build_axes)
    assert {name: set(by_coef) for name, by_coef in cells.items()} == {
        name: {c for c in PRODUCT_COEFFICIENTS if getattr(rule, c) is not None}
        for name, rule in rules.items()}
    out = conformed(rules, cells)
    failed = {(name, c) for name, by_coef in cells.items() for c, by_axis in by_coef.items()
              if by_axis["depth"].status is Outcome.FAILED}
    assert failed == {(name, c) for name, rule in out.items() for c, v in rule.verification.items()
                      if v.level is Level.CONFORMANCE_FAILED}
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


# Null and fault of the gradient-signal check (`validate._gradient_signal`): a real gradient's float64 RMS sits ~1e6
# above the float32 rounding error, that of a class the loss ignores ~1e-9 below; the threshold 1 sits deep in the gap.
NULL_FLOOR, FAULT_CEILING = 1e3, 1e-3


def test_every_stepped_class_has_its_gradient_far_above_float_rounding(post, measured):
    signal = measured.signal["depth"]
    assert set(signal) == {name for name, rule in _case(post)[3].items() if rule.lr is not None}
    assert min(signal.values()) > NULL_FLOOR, signal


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


def test_a_class_the_loss_ignores_fails_its_step_coefficients():
    """The gradient-signal check's fault: a stepped class the loss does not depend on has a gradient below its float
    rounding, so its lr, eps and decay cells fail; every other class sits above the null floor."""
    example = lambda model: (torch.randn(16, 8), torch.randn(1, 5).repeat(16, 1))  # noqa: E731
    traced = trace(SharedInput, example, (16, 32), {"x": "BF", "z": "BF"})
    derivation = derive_for(traced.graph, ADAM)
    rules = parameterize(derivation, ADAM)
    assert rules["side.weight"].lr is not None
    result = module_conformance(SharedInput, example, traced, derivation, rules, ADAM, seeds=3)
    signal = dict(result.signal["width"])
    assert signal.pop("side.weight") < FAULT_CEILING and min(signal.values()) > NULL_FLOOR, result.signal
    cells = coverage(derivation, rules, result, traced.build_axes)
    assert {c for c, by_axis in cells["side.weight"].items() if by_axis["width"].status is Outcome.FAILED} == \
        {"lr", "eps", "weight_decay"}
    assert not [(name, c) for name, by_coef in cells.items() if name != "side.weight"
                for c, by_axis in by_coef.items() if by_axis["width"].status is Outcome.FAILED]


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
        (sound,), _ = _eps_checks(derivation, rules, ADAM, axis, RATIOS, gradient, trained)
        (fault,), _ = _eps_checks(derivation, planted, ADAM, axis, RATIOS, gradient, trained)
        sides[axis] = sound.side
        assert sound.failure(SMALL_SIZES, ERROR_RATE) is None, sound
        assert (fault.failure(SMALL_SIZES, ERROR_RATE) is not None) == (axis == "depth"), fault
    assert sides == {"width": LOWER, "depth": None}


def test_the_replica_fails_along_width_only_its_listed_cells():
    """The DeepSeek-V4.1 replica's coverage along width at 8 seeds: the failed cells are the listed misses (the seven
    mHC alpha lrs and the decoder router's), no other."""
    from experiments.models.frontier import REPLICAS
    replica = REPLICAS["deepseek_v41"]
    example = lambda model: (torch.randint(0, 256, (2, replica.seq)),)  # noqa: E731
    traced = trace(replica.build, example, None, {"idx": "BT"}, axes=replica.trace_axes)
    derivation = derive_for(traced.graph, ADAM)
    rules = parameterize(derivation, ADAM)
    result = module_conformance(replica.build, example, traced, derivation, rules, ADAM, ratios=DEPTH, seeds=8,
                                allow_unobservable=True, axes=("width",))
    cells = coverage(derivation, rules, result, ("width",))
    assert {(name, coefficient) for name, by_coefficient in cells.items() for coefficient, by_axis in
            by_coefficient.items() if by_axis["width"].status is Outcome.FAILED} == \
        set(listed("deepseek_v41 replica width coverage"))

