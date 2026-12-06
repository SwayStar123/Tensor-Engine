"""A step coefficient's interval and safe end (`coefficient_interval`) on the zoo MoE block."""
import math
from dataclasses import replace
from fractions import Fraction
from functools import cache

import pytest
import torch
from torch import nn

from tensor_engine import ADAM, derive_for, parameterize, torch_model
from tensor_engine.assumptions import DECAY_STEP_STATIONARITY, SAFE_END
from tensor_engine.coefficient_interval import Builds, Count, CountLaw, Factor, render
from tensor_engine.errors import OpenBranchConstants
from tensor_engine.exponents import AxisRatios, Mono
from tensor_engine.frontend import trace
from tensor_engine.model_zoo.models import deep_transformer
from tensor_engine.primitives.route import MOE_BASE, moe_block
from tensor_engine.torch_model import GraphModel, Shape
from tests.test_frontend_moe import TOKENS, _MoE

BASE = {"width": 1, "experts": 1, "granularity": 1}


@cache
def _derived():
    d = derive_for(moe_block(), ADAM)
    return d, parameterize(d, ADAM)


def _rules():
    return _derived()[1]


@pytest.mark.parametrize("experts", [2, 32])
def test_a_routed_members_lr_along_experts_renders_its_count_laws_low_end(experts):
    """Regression: a routed member's lr is one monomial with no experts power, yet its constant rests on P_eff = 1 + n q
    whose tokens per expert move by (1 + n q / e) / (1 + n q), in [1/e, 1]: its coherent branch (lr ~ P_eff^1/2) moves
    by a factor in [e^-1/2, 1], rendered at e^-1/2 (it rendered 1: 1.11x too large at x2, 2.9x at x32 by the law)."""
    rule = _rules()["W_up"]
    ratios = {**BASE, "experts": experts}
    found = render(rule, "lr", ratios, "W_up.lr")
    assert found.stated == (SAFE_END,) and not found.limit
    assert found.bounds(ratios) == pytest.approx((experts ** -0.5, 1.0))
    assert found.value.value(ratios) == pytest.approx(experts ** -0.5)
    decay = render(rule, "weight_decay", ratios, "W_up.weight_decay", lr=found)
    assert found.value.value(ratios) * decay.value.value(ratios) == pytest.approx(
        rule.lr.value(ratios) * rule.weight_decay.value(ratios))       # lr wd keeps its rule's exponent
    with pytest.raises(OpenBranchConstants, match="W_up.lr"):
        render(rule, "lr", ratios, "W_up.lr", strict=True)


@pytest.mark.parametrize("positions", [1, 32])
def test_a_routed_members_interval_holds_its_count_law_at_the_executed_counts(positions):
    """Regression: along granularity x1.2 the build rounds (N, k) = (4, 2) to (5, 2) (`Shape.size`), so q = k / N
    moves by 4/5 though its exponent reading stays: the routed member's M = 1 + n q at n other positions moves by
    (1 + n 2/5) / (1 + n 2/4), its lr by that to the 1/2 (sqrt(134/165) at 32 positions). The rendered interval holds
    it at every n: [(4/5)^1/2, 1], its ends q's move and none (it was [1, 1])."""
    d, rules = _derived()
    ratios = {**BASE, "granularity": Fraction(6, 5)}
    (k, n_members), (k0, n0) = sizes = [[Shape(MOE_BASE, build, {}).size(d.graph, dim) for dim in ("topk", "experts")]
                                        for build in (ratios, BASE)]
    assert sizes == [[2, 5], [2, 4]]
    law = math.sqrt((1 + (positions - 1) * k / n_members) / (1 + (positions - 1) * k0 / n0))
    low, high = render(rules["W_up"], "lr", ratios, "W_up.lr").bounds(ratios)
    assert (low, high) == pytest.approx((math.sqrt(4 / 5), 1.0), rel=1e-12) and low <= law <= high


def test_an_lr_envelope_renders_its_smaller_branch_and_says_when_it_is_not_the_limits():
    """W_down's lr min(g^1/2 n^-1/2, g n^-1): along width x4 its branches move by 1/2 and 1/4, so it executes 1/4, the
    branch the min selects in the limit; along experts x4 both stay, but its coherent branch's count law moves it by
    1/2: it executes 1/2, not the limit's 1."""
    rule = _rules()["W_down"]
    wide = {**BASE, "width": 4}
    found = render(rule, "lr", wide, "W_down.lr")
    assert found.bounds(wide) == pytest.approx((0.25, 0.5)) and found.limit and found.stated == (SAFE_END,)
    assert found.value == Factor(Mono.of(granularity=1, width=-1))
    routed = {**BASE, "experts": 4}
    found = render(rule, "lr", routed, "W_down.lr")
    assert found.bounds(routed) == pytest.approx((0.5, 1.0)) and not found.limit
    assert found.value.mono == Mono.of(granularity=1, width=-1) and found.value.value(routed) == pytest.approx(0.5)


def test_a_coefficient_moving_as_one_monomial_has_no_interval():
    """A shared expert's lr n^-1 reads no count: one point, nothing stated."""
    ratios = {**BASE, "width": 8, "experts": 32}
    found = render(_rules()["W_shared_up"], "lr", ratios, "W_shared_up.lr")
    assert found.stated == () and found.low == found.high and found.value.value(ratios) == pytest.approx(1 / 8)


def test_a_decay_off_its_step_stationary_equilibrium_does_not_follow_the_lr():
    """Without `DECAY_STEP_STATIONARITY` (e.g. gradient-coupled L2) W_up's decay moves as its own rule, not as lr wd
    kept: along experts x4 its factor stays 1 while its lr executes 1/2."""
    rule = _rules()["W_up"]
    free = replace(rule, assumes=tuple(a for a in rule.assumes if a is not DECAY_STEP_STATIONARITY))
    ratios = {**BASE, "experts": 4}
    assert render(free, "lr", ratios, "W_up.lr").value.value(ratios) == pytest.approx(0.5)
    decay = render(free, "weight_decay", ratios, "W_up.weight_decay")
    assert decay.value == Factor(free.weight_decay) and decay.stated == ()
    assert render(rule, "weight_decay", ratios, "W_up.weight_decay").value.value(ratios) == pytest.approx(2.0)


def test_an_init_radius_decay_follows_its_rule_at_the_lr_executed():
    """Regression: under the init radius wd = 2 (mu - sigma) - lr with the step read at mu, linear in the lr
    (`weight_decay_equilibrium`), so W_q's decay is lr - 2 sigma (slope +1). Along width x4 at fixed positions its lr
    min(positions^1/2 n^-1, n^-1/2) executes 1/4, so its decay is (1/4) / (1/2)^2 = 1: matching the decay's branches
    to the lr's as an unordered inverse pair rendered 2. Under the update radius (wd = -lr) it is 4."""
    d = derive_for(deep_transformer(modern=True, positions=Mono.of(positions=1)), ADAM)
    sigma = d.params["W_q"].sigma
    wide = {"width": Fraction(4), "positions": Fraction(1), "depth": Fraction(1)}
    for radius, slope in (("init", 1), ("update", -1)):
        rule = parameterize(d, ADAM, decay_radius=radius)["W_q"]
        lr = render(rule, "lr", wide, "W_q.lr")
        decay = render(rule, "weight_decay", wide, "W_q.weight_decay", lr=lr)
        executed = lr.value.value(wide)
        assert rule.decay_slope == slope and executed == pytest.approx(0.25) and lr.stated == (SAFE_END,)
        expected = executed / sigma.value(wide) ** 2 if radius == "init" else 1 / executed
        assert decay.value.value(wide) == pytest.approx(expected) and decay.stated == lr.stated, radius


def _routed(base_positions: int, members: int):
    """W_up with one routed count law of P positions (base ``base_positions``, along `positions`) and k = 2 of N
    (base ``members``, along `experts`): its lr branch n^-1 times its reading's P^1/2."""
    count = (Count("positions", Mono.of(positions=1), base_positions, None), Count("top", Mono(), 2, None),
             Count("members", Mono.of(experts=1), members, None))
    branch = Mono.of(width=-1, positions=Fraction(1, 2))
    law = CountLaw(branch, Fraction(1, 2), (("routed_effective_positions", Mono.of(positions=1), count),))
    return replace(_rules()["W_up"], lr=branch, count_laws=(law,))


def test_a_routed_count_moves_by_its_claims_exact_count():
    """Regression: from (P, N, k) = (2, 8, 2) to (1, 4, 2) P q stays 1/2, but the count M = 1 + (P - 1) q falls from
    5/4 to 1, so the coherent lr moves by (4/5)^1/2: one point (it rendered [1, 1], reading n = P)."""
    rule, ratios = _routed(2, 8), {**BASE, "experts": Fraction(1, 2), "positions": Fraction(1, 2)}
    found = render(rule, "lr", ratios, "W_up.lr")
    assert found.stated == () and found.bounds(ratios) == pytest.approx((math.sqrt(4 / 5),) * 2, rel=1e-12)


def test_strict_keeps_the_count_correction_of_a_point():
    """Regression: along positions x6/5 from one position both builds execute one, so M stays 1 and the lr's nominal
    (6/5)^1/2 cancels: strict renders the same corrected point as the default (it rendered (6/5)^1/2)."""
    rule, ratios = _routed(1, 4), {**BASE, "positions": Fraction(6, 5)}
    default, strict = (render(rule, "lr", ratios, "W_up.lr", strict=s) for s in (False, True))
    assert default == strict and strict.value.value(ratios) == pytest.approx(1.0, rel=1e-12)


def test_a_routed_members_interval_reads_the_sizes_its_shape_executes(monkeypatch):
    """Regression: rules derived at (N, k) = (4, 2) on a `Shape` based at (5, 3) execute (6, 4) along granularity x6/5,
    so q = k / N rises by 10/9 and the coherent lr by up to (10/9)^1/2: the interval its `Shape.executed` sizes give is
    [1, (10/9)^1/2] (the derivation's base counts gave [(4/5)^1/2, 1]); the `GraphModel` groups, measuring ones too,
    pass those sizes."""
    d, rules = _derived()
    ratios = {**BASE, "granularity": Fraction(6, 5)}
    shape = Shape({**MOE_BASE, "experts": 5, "topk": 3}, ratios, {})
    assert [shape.size(d.graph, dim) for dim in ("topk", "experts")] == [4, 6]
    found = render(rules["W_up"], "lr", ratios, "W_up.lr", builds=Builds(ratios, AxisRatios(),
                                                                          *shape.executed(d.graph)))
    assert found.bounds(ratios) == pytest.approx((1.0, math.sqrt(10 / 9)), rel=1e-12)
    for groups in (torch_model.param_groups, torch_model._measuring_param_groups):
        passed = {}
        monkeypatch.setattr(torch_model, "bridge_param_groups", lambda *args, **kwargs: passed.update(kwargs))
        groups(GraphModel(d.graph, d, rules, shape), 1.0, 1e-8, ADAM, base_betas=(0.9, 0.95))
        assert passed["sizes"] == shape.executed(d.graph), groups


def test_a_use_cap_is_no_effective_count():
    """Regression: W_up's 32 hard uses per step only cap its effective positions P_eff, which may be 1. From 2 of 4 to
    2 of 8 members, the coherent lr moves by sqrt(35/66) at P_eff = 32 and by 1 at P_eff = 1: the interval spans both
    (the cap was read as P_eff, a point at sqrt(35/66))."""
    graph = moe_block()
    for op in graph.ops:
        if op.param is not None and op.param.name == "W_up":
            graph.base_uses[op.output.name] = 32
    rule = parameterize(derive_for(graph, ADAM), ADAM)["W_up"]
    ratios = {**BASE, "experts": Fraction(2)}
    low, high = render(rule, "lr", ratios, "W_up.lr").bounds(ratios)
    assert low <= math.sqrt(35 / 66) < 1 <= high, (low, high)


class _Diverging(_MoE):
    """A top-k MoE whose k = ceil(2 g) of N = ceil(4 g) members shares its traced dim with a side MLP's width floor(2 g):
    the two agree at every probe (g = 1, 2) and part at g = 6/5 (k 3, width 2)."""

    def __init__(self, width=8, granularity=1):
        super().__init__(width, members=math.ceil(4 * granularity), k=math.ceil(2 * granularity), gated=False)
        self.side = nn.Linear(width, int(2 * granularity), bias=False)
        self.back = nn.Linear(int(2 * granularity), width, bias=False)

    def forward(self, tokens):
        return super().forward(tokens) + self.head(self.back(torch.relu(self.side(self.embed(tokens)))))


def test_a_traced_route_counts_are_the_k_and_n_it_executes():
    """Regression: at g = 6/5 the route executes 3 of 5 members while the side width sharing k's dim is built at 2: the
    builds read k = 3 (they read the stored 2), so the experts' coherent lr may rise by up to (3/5 / (2/4))^1/2 =
    (6/5)^1/2, the interval's high end (it capped the factor at 1)."""
    traced = trace(_Diverging, TOKENS, None, {"tokens": "BT"}, axes={"width": (8, 16), "granularity": (1, 2)})
    (routed,) = [op for op in traced.graph.ops if op.kind == "route"]
    top, members = routed.attrs["top_dim"].name, routed.inputs[0].dims[0].name
    assert traced.graph.params["side.weight"].shape[0].name == top        # the shared dim
    scale = {"width": 8, "granularity": 1.2}
    builds = traced.builds(_Diverging(**scale), scale, traced.bases)
    assert (builds.target_sizes[top], builds.target_sizes[members]) == ({3}, {5})
    rules = parameterize(derive_for(traced.graph, ADAM), ADAM)
    for name in ("up", "down"):
        low, high = render(rules[name], "lr", builds.target, name, builds=builds).bounds(builds.target)
        assert (low, high) == pytest.approx((1.0, math.sqrt(6 / 5)), rel=1e-12), name
