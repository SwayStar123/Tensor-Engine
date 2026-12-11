"""A softmax over an explicit feature dim (`primitives.feature_softmax`): its rules are the n-slot softmax claims read
with n the dim's size, the executed op and its predicted moments, the order-statistic deviation of a top-k selection of
its weights (the conformance case's expected entries), and the frontend's rejection of an axis it cannot execute."""
import math
import re
from collections.abc import Callable
from dataclasses import replace
from fractions import Fraction as F
from typing import NamedTuple

import numpy as np
import pytest
import torch
from torch import nn

from tensor_engine import ADAM, MUON, Graph, Mono, Sphere, derive_for, parameterize, rules, torch_ops
from tensor_engine.claims import BLOCK_SOFTMAX_DERIVATIVE, BLOCK_SOFTMAX_WEIGHTS
from tensor_engine.errors import DerivationError, FrontendError
from tensor_engine.frontend import trace
from tensor_engine.primitives import of
from tensor_engine.parameterization import factor_branches, require_factor_branch
from tensor_engine.primitives.delta_rule import _rounds_to_unit
from tensor_engine.primitives.feature_softmax import (WEIGHTS_CHANGE, FeatureSoftmax, sharpness_deviation)
from tensor_engine.primitives.route import MOE_BASE, moe_block
from tensor_engine.torch_model import GraphModel, Shape
from tensor_engine.objectives import CROSS_ENTROPY, MSE, Objective, seed as objective_seed
from tensor_engine.rules_data import export_rules, load_rules
from tensor_engine.sde import Undetermined
from tensor_engine.solve import ExcludedDemand, _certificate_applies, _growth_limits, _row_domains, check_ray_domain
from tensor_engine.validate import (SMALL_SIZES, Check, Deviation, Executed, _checks, _eps_checks, compare, conformance, expect, fired, gate, measure, off,
                                    seed_mean)
from tensor_engine.assumptions import Assumptions, GradientScale
from tensor_engine.bounds import LOWER, UPPER
from tests import bands
from tests import softmax_change_audit as audit
from tests.cached import cache
from tests.softmax_change_audit import SETTINGS, frozen_input_router, joint_router, tied_router, with_independent_linear

from .slope_checks import slope_check

N = Mono.of(experts=1)       # a growing member count


class _Ctx:
    channel = "shared"
    assumptions = rules.Assumptions()

    def factor(self, op):
        return Mono()

    def require_le(self, *args):
        pass

    def regime(self, *args):
        pass


def _router() -> Graph:
    g = Graph()
    d, out = g.dim("d", width=1), g.dim("out")
    members = g.dim("members", experts=1)
    probs = g.feature_softmax(g.linear(g.input("x", d, encoding="dense"), members, "W_router"), members, "probs")
    g.loss(g.linear(probs, out, "W_out"))
    return g


def test_rules_read_the_n_slot_softmax_claims_at_the_dims_size():
    op = next(op for op in _router().ops if op.kind == "feature_softmax")
    dx, g = Mono.of(width=F(-1, 2)), Mono.of(width=-1)
    assert rules.forward(op, [Mono()], None, _Ctx()) == BLOCK_SOFTMAX_WEIGHTS.exponent(size=N) == [-N]
    assert rules.delta(op, [Mono()], [dx], None, _Ctx()) == BLOCK_SOFTMAX_DERIVATIVE.exponent(v=dx, size=N) == [dx - N]
    assert rules.delta(op, [Mono()], [None], None, _Ctx()) == []
    assert rules.backward(op, [Mono()], g, None, None, rules.Assumptions()) == [g - N]


def test_the_executed_map_is_the_claims_softmax():
    """torch's softmax along the last axis, and its backward the claimed map p (v - <p, v>)."""
    op = next(op for op in _router().ops if op.kind == "feature_softmax")
    x = torch.randn(2, 3, 5, dtype=torch.float64, requires_grad=True)
    p = of(op).run(op, [x], None, None)
    assert torch.allclose(p, x.exp() / x.exp().sum(-1, keepdim=True))
    v = torch.randn_like(p)
    (dx,) = torch.autograd.grad(p, x, v)
    assert torch.allclose(dx, p * (v - (p * v).sum(-1, keepdim=True)))


def test_predicted_moments_match_the_executed_probabilities():
    """The weights' RMS and cross-position correlation at init from the logits' (independent positions: the shared
    1/N mean makes the correlation 1 / (N E sum p^2))."""
    g = Graph()
    d, members = g.dim("d", width=1), g.dim("members")
    probs = g.feature_softmax(g.linear(g.input("x", d, encoding="dense"), members, "W_router"), members, "probs")
    g.loss(g.linear(probs, g.dim("out"), "W_out"))
    derivation = derive_for(g, ADAM)
    measured = []
    for seed in range(32):          # the weights' moments average over the router's draws: one independent draw per seed
        torch.manual_seed(seed)
        model = GraphModel(g, derivation, parameterize(derivation, ADAM),
                           Shape({"d": 64, "members": 8, "out": 4}, {"width": 1.0}, {}))
        with torch.no_grad():
            _, rec = model(None, record=True, inputs={"x": torch.randn(64, 32, 64)})
        p = rec["probs"][0].double()
        gram = torch.einsum("bte,bse->ts", p, p) / p.shape[0]
        measured.append((p.pow(2).mean().item(), gram[~torch.eye(32, dtype=torch.bool)].mean().item(),
                         gram.diagonal().mean().item()))
    ms, cross, same = np.mean(measured, axis=0)
    seeds_ms, seeds_cross, seeds_same = np.array(measured).T
    rms, rho = model.predicted_rms(32, with_rho=True)["probs"][0]
    assert ms ** 0.5 == pytest.approx(rms, rel=bands.mean_rel(seeds_ms, rms ** 2, tests=2) / 2)      # the square root halves it
    assert cross / same == pytest.approx(rho, rel=bands.ratio_rel(seeds_cross, seeds_same, rho, tests=2))
    assert rho < 0.9                     # the logits' spread is resolved (uniform weights would give 1)


RATIOS = (1, 2, 4)
COUNTS = [MOE_BASE["experts"] * r for r in RATIOS]


# Finite-size allowances (`validate.off`) on the slopes over the experts 8..32: the order-statistic law's gap to a
# quantity, and the stated deviation's, which must lie beyond it. 12 seeds give every check k se within them
LAW_SIZES, DEVIATION_SIZES = 0.1, 0.3
RAW_SEEDS = 12
ORDER_STATISTIC = ("at O(1) logits the rules omit e^{sigma sqrt(2 ln N)} on the largest weights (`SPREAD_MEMBERS`, "
                   "docs/research/feature_softmax_joint_growth.md): the selected weights' slope is above the engine's")


@pytest.fixture(scope="module")
def raw_router():
    """The conformance case's MoE block (softmax router read raw, logit RMS ~1) measured along the experts at 256
    positions (the case's 32 give the same slopes within 0.1: routed output -0.54 there, -0.52 here): {(quantity,
    name): its `Check`}, the measured logit RMS, and the router's parameter gradient over its logit gradient per seed
    with its reading (`validate.seed_slopes`)."""
    graph = moe_block("softmax", shared_act="softplus", normalize=False)
    d, rules_, data, executed = measure(graph, ADAM, "experts", RATIOS, MOE_BASE, {}, seq=64, batch=4, seeds=RAW_SEEDS)
    checks = {(c.quantity, c.name): c for c in _checks(d.graph, d, rules_, "experts", RATIOS, data,
                                                       GradientScale.TRAINING, executed, step=1)}
    sigma = seed_mean("forward", data[1][("forward", "W_router")])
    over = [[param ** 0.5 / grad for param, grad in zip(data[r][("param", "W_router")], data[r][("grad", "W_router")])]
            for r in RATIOS]
    return checks, sigma, (over, bool({("param", "W_router"), ("grad", "W_router")} & executed.varying))


def _predicted(sigma: float) -> dict[str, float]:
    """Slopes over N of fixed-seed draws of the stated Gaussian logit law at RMS ``sigma``, with the top-k selection:
    the selected weights' RMS (the routed output), their RMS over all N members (the values' gradient c p_e g) and the
    logits' gradient p (dp - <p, dp>) for a gradient dp i.i.d. on the selected members (its (1 - p_max) factor
    included)."""
    rng, k = np.random.default_rng(0), MOE_BASE["topk"]
    out = {"selected": [], "values": [], "logits": []}
    for n in COUNTS:
        s = rng.standard_normal((100000, n)) * sigma
        p = np.exp(s - s.max(1, keepdims=True))
        p /= p.sum(1, keepdims=True)
        chosen = np.zeros_like(p, dtype=bool)
        np.put_along_axis(chosen, np.argsort(-p, 1)[:, :k], True, 1)
        dp = rng.standard_normal(p.shape) * chosen
        out["selected"].append(np.sqrt((p ** 2 * chosen).sum(1).mean()))
        out["values"].append(np.sqrt((p ** 2 * chosen).mean()))
        out["logits"].append(np.sqrt(((p * (dp - (p * dp).sum(1, keepdims=True))) ** 2).mean()))
    return {key: np.polyfit(np.log(COUNTS), np.log(v), 1)[0] for key, v in out.items()}


@pytest.mark.parametrize(("quantity", "law"), [
    (("forward", "routed"), "selected"),
    *(((q, name), "values") for q in ("grad", "param") for name in ("W_gate", "W_up", "W_down")),
    (("grad", "gate"), "values"), (("grad", "glu"), "values"),
    (("grad", "W_router"), "logits")], ids=str)
def test_a_raw_top_k_of_the_weights_carries_the_order_statistic_factor(raw_router, quantity, law):
    """A stated deviation, not a tolerance (`ORDER_STATISTIC`; the conformance case's expected entries cite this
    test): read without renormalising, each quantity carrying the selected weights follows its slope under the stated
    Gaussian logit law at the measured logit RMS, not the engine's exponent."""
    checks, sigma, _ = raw_router
    check = checks[quantity]
    assert off([replace(check, engine=_predicted(round(sigma, 2))[law], bound=None)], LAW_SIZES) == []
    deviation = Deviation(*quantity, LOWER, ORDER_STATISTIC)
    assert str(check) in fired(list(checks.values()), DEVIATION_SIZES)
    assert off([replace(check, expected=deviation)], DEVIATION_SIZES) == []


def test_the_routers_parameter_gradient_sums_its_logit_gradient_over_independent_positions(raw_router):
    """The router's parameter gradient at init is its logit gradient summed over independent positions (CLT, the
    gradient scale the conformance case reads), so it carries the logit gradient's stated deviation (tested above): its
    slope is the logit gradient's, to the engine's difference of the two exponents. Measured: 0.06 above the logit
    gradient's slope, 0.13 above the law's (not separately explained)."""
    checks, _, (over, varying) = raw_router
    engine = checks[("param", "W_router")].engine - checks[("grad", "W_router")].engine
    assert off([slope_check("param / grad", "W_router", engine, RATIOS, over, varying=varying)], LAW_SIZES) == []


def test_a_softmax_over_a_feature_axis_not_executed_last_is_rejected():
    class Heads(nn.Module):
        def __init__(self, width):
            super().__init__()
            self.proj, self.out = nn.Linear(width, 8), nn.Linear(8, 4)

        def forward(self, x):
            h = self.proj(x).view(*x.shape[:2], 2, 4)
            return self.out(h.softmax(2).flatten(2))

    with pytest.raises(FrontendError, match="softmax over a feature axis that is not executed last"):
        trace(Heads, lambda m: (torch.randn(2, 3, m.proj.in_features),), (16, 32), {"x": "BTF"})


JOINT = ("a softmax over {0} is not validated: a sum of {2} terms computing its logits ({3}'s {4}) grows along {1}, on "
         "which its size changes")
WIDE = JOINT.format("n16", "width", "n", "linear router.weight", "forward")        # a router over the width it reads


def test_the_builder_refuses_a_dim_not_executed_last_or_growing_with_the_logits_source():
    """N growing alone (the experts) is validated; N growing along an axis on which a contraction computing the logits
    adds growing terms is refused, whatever the axis is called."""
    g = Graph()
    a, b = g.dim("a"), g.dim("b")
    with pytest.raises(ValueError) as error:
        g.feature_softmax(g.input("x", (a, b), encoding="dense"), a, "p")
    assert str(error.value) == "feature_softmax p: x's last dim must be a, not b"
    outer, mid = g.dim("outer", width_outer=1), g.dim("mid", width_mid=1)
    cases = ((outer, g.dim("m1", width_outer=1), True), (outer, g.dim("m2", width_mid=1), False),
             (mid, g.dim("m3", width_outer=1, width_mid=1), True))
    for source, members, refused in cases:
        logits = g.linear(g.input(f"in_{members.name}", source, encoding="dense"), members, f"W_{members.name}")
        if not refused:
            g.feature_softmax(logits, members, f"p_{members.name}")
            continue
        with pytest.raises(DerivationError) as error:
            g.feature_softmax(logits, members, f"p_{members.name}")
        axis = next(axis for axis, _ in members.size.powers if source.size.get(axis))
        assert str(error.value) == (f"feature_softmax p_{members.name}: "
                                    + JOINT.format(members, axis, source.size, f"linear W_{members.name}", "forward"))


def test_a_softmax_over_a_dim_growing_with_the_width_is_refused_by_the_frontend():
    class Wide(nn.Module):
        def __init__(self, width):
            super().__init__()
            self.router, self.out = nn.Linear(width, width), nn.Linear(width, 3)

        def forward(self, x):
            return self.out(self.router(x).softmax(-1))

    with pytest.raises(FrontendError) as error:
        trace(Wide, lambda m: (torch.randn(2, 3, m.router.in_features),), (16, 32), {"x": "BTF"})
    assert str(error.value) == "softmax (over axis 2): feature_softmax softmax: " + WIDE


class _Router(nn.Module):
    """A biased router whose logits go through an optional softcap before the softmax."""

    def __init__(self, width, experts, softcap=False):
        super().__init__()
        self.router, self.out, self.softcap = nn.Linear(width, experts, bias=True), nn.Linear(experts, 3), softcap

    def forward(self, x):
        logits = self.router(x)
        return self.out((30 * torch.tanh(logits / 30) if self.softcap else logits).softmax(-1))


@pytest.mark.parametrize("softcap", [False, True])
def test_a_biased_or_softcapped_router_traces_along_the_experts(softcap):
    """The logits' source dims are those of the contraction, looking through the bias and the cap: `over` is not one."""
    traced = trace(lambda width, experts: _Router(width, experts, softcap),
                   lambda m: (torch.randn(2, 3, m.router.in_features),), None, {"x": "BTF"},
                   axes={"width": (8, 16), "experts": (4, 8)})
    assert [op.kind for op in traced.graph.ops].count("feature_softmax") == 1


def test_a_biased_softmax_over_a_dim_growing_with_the_width_is_still_refused():
    with pytest.raises(FrontendError) as error:
        trace(lambda width: _Router(width, width), lambda m: (torch.randn(2, 3, m.router.in_features),), (16, 32),
              {"x": "BTF"})
    assert str(error.value) == "softmax (over axis 2): feature_softmax softmax: " + WIDE


class _Logits(nn.Module):
    def __init__(self, width, table=False, dim=-1):
        super().__init__()
        self.router, self.out, self.dim = nn.Linear(width, 4), nn.Linear(4, 3), dim
        self.register_buffer("table", torch.linspace(-20, 20, 4) if table else torch.zeros(4))

    def forward(self, x):
        return self.out((self.router(x) + self.table).softmax(self.dim))


def _trace_logits(**kwargs):
    return trace(lambda width: _Logits(width, **kwargs), lambda m: (torch.randn(2, 3, m.router.in_features),),
                 (16, 32), {"x": "BTF"})


def test_a_fixed_table_added_to_the_logits_is_refused():
    with pytest.raises(FrontendError) as error:
        _trace_logits(table=True)
    assert str(error.value) == ("softmax: softmax of scores with a fixed table 'table' added (an additive mask or "
                                "position bias) is not modelled")


def test_a_softmax_over_the_batch_axis_is_refused():
    with pytest.raises(FrontendError) as error:
        _trace_logits(dim=0)
    assert str(error.value) == "softmax: softmax over the batch axis is not supported"


def test_a_logit_source_growing_with_n_two_maps_up_is_refused():
    """The logits read a fixed-size hidden layer itself read from a dim growing with N: the contraction two maps up adds
    growing terms, and is found (`joint_growth` walks every op upstream, not only the first map)."""
    g = Graph()
    outer, fixed, members = g.dim("outer", width_outer=1), g.dim("fixed"), g.dim("members", width_outer=1)
    hidden = g.linear(g.input("x", outer, encoding="dense"), fixed, "W_hidden")
    with pytest.raises(DerivationError) as error:
        g.feature_softmax(g.linear(hidden, members, "W_logits"), members, "p")
    assert str(error.value) == "feature_softmax p: " + JOINT.format(members, "width_outer", outer.size,
                                                                    "linear W_hidden", "forward")


# ----- stacked routers: a dim present upstream is no joint growth (docs/research/feature_softmax_joint_growth.md) ------
STACKED_SEEDS = 24
STACKED_ROWS = {(q, name) for name in ("scores", "scores1") for q in ("forward", "grad", "delta")}
# the rows the engine leaves undetermined, by optimizer: under Muon the second router's change rests on W_up1's use
# count, which a routed member's step does not verify
STACKED_UNDETERMINED = {"adam": set(), "muon": {("delta", "scores1")}}


@cache
def _stacked_rows(optimizer):
    """The two softmax routers' forward, backward and weights' change rows of two MoE blocks (k fixed) along the experts
    at the conformance case's settings, but the ones left undetermined, against their derived exponents: the first's
    change carries the case's deviation (`WEIGHTS_CHANGE`) above its derived upper bound, the second's is its derived
    upper bound, closed above."""
    case = FeatureSoftmax().conformance_case()
    graph = moe_block("softmax", shared_act="softplus", normalize=False, layers=2, fixed_top=True)
    checks = conformance(graph, optimizer, "experts", allowance=case.allowance,
                         **{**dict(case.kwargs), "seeds": STACKED_SEEDS})
    rows = {(c.quantity, c.name): c for c in expect(checks, [Deviation("delta", "scores", LOWER, WEIGHTS_CHANGE,
                                                                       axis="experts")], "experts")
            if (c.quantity, c.name) in STACKED_ROWS}
    undetermined = {key for key, c in rows.items() if c.undetermined is not None}
    assert undetermined == STACKED_UNDETERMINED[optimizer.name], undetermined
    return [c for key, c in rows.items() if key not in undetermined]


def _closed_below(check) -> bool:
    """Whether the gate tests ``check`` from below: unless its one-sided reading (`Check.side`, a deviation's before a
    bound's) is upper. The first router's change is gated on its deviation, not its bound."""
    return check.side != UPPER


def _closed_above(check) -> bool:
    return check.side != LOWER


@pytest.mark.parametrize("optimizer", [ADAM, MUON], ids=["adam", "muon"])
def test_a_second_softmax_router_conforms_along_the_experts_as_the_first(optimizer):
    """The second router reads the first block's route (k of the members), experts and softmax over the growing
    members, none a sum whose terms grow with them, so it derives (`joint_growth`), and every determined row of both
    routers passes the gate against its derived exponent. Each router's change rests on an unattained claim (an upper
    bound); the first's is gated on the case's deviation above it (measured above the bound: `WEIGHTS_CHANGE`)."""
    rows = {(c.quantity, c.name): c for c in _stacked_rows(optimizer)}
    assert set(rows) == STACKED_ROWS - STACKED_UNDETERMINED[optimizer.name]
    first, second = rows["delta", "scores"], rows.get(("delta", "scores1"))
    assert first.bound.side == UPPER and first.expected.side == first.side == LOWER, first
    assert second is None or second.bound.side == second.side == UPPER and second.expected is None, second
    assert gate(list(rows.values()), FeatureSoftmax().conformance_case().allowance) == ([], [])


@pytest.mark.parametrize("optimizer", [ADAM, MUON], ids=["adam", "muon"])
def test_the_second_routers_gate_fires_on_a_derived_exponent_half_off_its_measured_slope(optimizer):
    """Planted fault: each row's derived exponent moved to 1/2 beyond its measured slope on each closed side (the
    second router's change: its upper bound below the slope) fails the gate. An upper bound too loose (the second's
    change derived above its slope) passes by construction: only its closed side is checkable. Its pass rests on
    0.20 +- 0.05 against the 0.25 allowance (research note)."""
    allowance = FeatureSoftmax().conformance_case().allowance
    for check in _stacked_rows(optimizer):
        for closed, shift in ((_closed_below, 0.5), (_closed_above, -0.5)):
            if closed(check):
                assert gate([replace(check, engine=check.measured + shift)], allowance)[0], (check, shift)


def test_a_second_router_reading_a_route_whose_k_grows_with_the_members_is_refused():
    """k growing with the members (granularity): the first block's route adds k terms, a sum growing with the second
    router's softmax, which is refused (with the check bypassed its change is compatible with its derived bound: the
    research note)."""
    with pytest.raises(DerivationError) as error:
        moe_block("softmax", shared_act="softplus", normalize=False, layers=2)
    assert str(error.value) == "feature_softmax scores1: " + JOINT.format("experts", "granularity", "granularity",
                                                                          "route routed", "forward")


# ----- sums no link shows, an uncertified horizon, a coupled axis, a concentrating normaliser, a grouped fan-in ------
def stream_start(axis: str):
    """A router inside a block reading the stream start (the stream at a typical layer: its blocks' writes,
    `Stream.forward_sums`), its softmax over members growing along ``axis``."""
    g = Graph()
    d, members = g.dim("d_model", width=1), g.dim("members", **{axis: 1})
    h = g.stream(g.linear(g.input("x", g.dim("in"), encoding="dense"), d, "W_e"), "stream", depth=Mono.of(depth=1))
    return g.feature_softmax(g.linear(g.norm(h, "ln"), members, "W_logits"), members, "p")


def mapped_stream(axis: str):
    """A stream continued by its post-norm map (no residual), read by a softmax over members growing along ``axis``:
    the map's writes' changes add over the blocks (`StreamMap.forward_sums`)."""
    g = Graph()
    d, members = g.dim("d_model", width=1), g.dim("members", **{axis: 1})
    start = g.stream(g.linear(g.input("x", g.dim("in"), encoding="dense"), d, "W_e"), "stream", depth=Mono.of(depth=1))
    h = g.stream_map(start, g.norm(start, "post"), "map")
    return g.feature_softmax(g.linear(h, members, "W_logits"), members, "p")


def gated_scan(gate: str, erase: bool = False, unit_keys: bool = False, beta: str | None = None,
               streamed: str | None = None):
    """Gated linear attention (a fixed key width) over positions growing with the width, its read routed over members
    growing with it too. A fixed memory is certified only where the whole transition contracts: a gate with a
    contraction gap ("bounded_decay") and, ``erase``, an erasure of norm at most 1 (unit-L2 keys if ``unit_keys``, a
    write strength ``beta`` within [0, 1]: "sigmoid", or none). A gate without one ("sigmoid") may sit at 1, and an
    erasure of unnormalised keys or of an unbounded write strength ("relu6") can amplify: the scan keeps every write
    (`DeltaRule.forward_sums`). ``streamed`` ("k" or "beta"): that input is a residual stream started from its
    normalised or bounded value, which each block's write replaces (a one-channel key 1 -> 2 at beta 1, decay 1/2:
    the state times -1.5 per step), so certifies nothing."""
    g = Graph(seq=Mono.of(width=1))
    d, heads, dk, dv, hv = g.dim("d"), g.dim("heads"), g.dim("dk"), g.dim("dv"), g.dim("hv")
    members = g.dim("members", width=1)
    h = g.linear(g.input("x", g.dim("in"), encoding="dense"), d, "W_in")
    q, k, v = (g.linear(h, (heads, size), f"W_{c}") for c, size in (("q", dk), ("k", dk), ("v", dv)))
    if unit_keys:
        k = g.norm(k, "k_unit", gain=False, over=(dk,), kind="l2")
    if beta is not None:
        beta = g.act(g.linear(h, (heads,), "W_beta"), beta, "beta")
    decay = g.act(g.linear(h, (heads, dk), "W_decay"), gate, "decay")
    held = {"k": k, "beta": beta}
    if streamed is not None:
        held[streamed] = g.stream(held[streamed], "stream", depth=Mono.of(depth=1))
    o = g.reshape(g.delta_rule(q, held["k"], v, decay, held["beta"], "o", erase=erase), (hv,), "merge")
    if streamed is not None:
        g.residual(held[streamed], g.linear(o, held[streamed].dims, "W_write"), "write")
    return g.feature_softmax(g.linear(o, members, "W_logits"), members, "p")


@pytest.mark.parametrize(("dtype", "key", "forms"), [
    (torch.float16, [2.0 ** -(13 + i) for i in range(8)], (False,)),            # every square underflows (added eps)
    (torch.float32, [(1.49 * 2.0 ** -149) ** 0.5] + [(0.49 * 2.0 ** -149) ** 0.5] * 7, (False, True))],  # 1 up, 7 to 0
    ids=["float16", "float32"])
def test_a_key_norm_rounding_above_the_erasures_bound_is_refused_at_execution(dtype, key, forms):
    """The executed L2 norm at eps 0 can round a key to ||k||^2 > 2 (the erasure then amplifies; ``forms``: added eps,
    clamped), so the certified scan refuses it in that dtype (`_rounds_to_unit`), and keeps it at the dtype's default
    eps."""
    norm = _producer(gated_scan("bounded_decay", True, True, "sigmoid"), "k_unit")
    x = torch.tensor(key, dtype=dtype)
    for clamp in forms:
        assert float((torch_ops.norm(x, (0,), eps=0.0, kind="l2", clamp=clamp).double() ** 2).sum()) > 2
    assert not _rounds_to_unit(norm, len(key), dtype, 0.0)
    assert _rounds_to_unit(norm, len(key), dtype, torch.finfo(dtype).eps)


def _producer(t, name: str):
    """The op producing the tensor ``name`` upstream of ``t``."""
    found = [t.producer]
    while found:
        op = found.pop()
        if op.output.name == name:
            return op
        found += [x.producer for x in op.inputs if x.producer is not None]
    raise KeyError(name)


def coupled_logits(coupled: bool) -> Graph:
    """Logits over a head dim read from a sum over the heads: the head dim grows with the width and, if ``coupled``,
    shrinks as the heads grow. No axis alone grows both; a ray mixing width and heads (faster than 1 : 1 if coupled)
    does."""
    g = Graph()
    heads = g.dim("heads", heads=1)
    head_dim = g.dim("head_dim", width=1, **({"heads": -1} if coupled else {}))
    logits = g.linear(g.linear(g.input("x", g.dim("in"), encoding="dense"), heads, "W_heads"), head_dim, "W_logits")
    g.loss(g.linear(g.feature_softmax(logits, head_dim, "p"), g.dim("out"), "W_out"))
    return g


def grouped_logits(inp_grows: bool):
    """A grouped convolution's one output per group, read by a softmax over the groups as they grow: its merged input
    channels grow with them, each group's fan-in only if ``inp_grows``."""
    g = Graph()
    groups, out, kernel = g.dim("groups", groups=1), g.dim("out", base_size=1), g.dim("kernel")
    inp = g.dim("inp", **({"groups": 1} if inp_grows else {}))
    channels = g.dim("channels", groups=2 if inp_grows else 1)
    y = g.grouped_conv(g.input("x", (channels,), encoding="dense"), groups, out, inp, kernel, "W_conv")
    return g.feature_softmax(g.reshape(y, (groups,), "logits"), groups, "p")


def sparse_logits(normalised: bool):
    """A growing one-hot row joined to an equally wide zero row, gain-free RMS-normalised at eps 0 if ``normalised``:
    the norm raises the one entry to sqrt(N), so the softmax over the joined N concentrates (its RMS ~ N^-1/2, not the
    rules' N^-1); its statistic is an unbounded normaliser, a growing sum."""
    g = Graph()
    half, joined = g.dim("half", width=1), g.dim("joined", width=1)
    x = g.input("ids", half, encoding="one_hot")
    c = g.concat([x, g.zero(x, "pad")], (joined,), "c")
    return g.feature_softmax(g.norm(c, "norm", gain=False, eps=0.0) if normalised else c, joined, "p")


@pytest.mark.parametrize(("build", "refused", "derived", "sum_of"), [
    (stream_start, ("depth",), ("experts",), ("members", "depth", "L", "stream stream", "depth")),
    (mapped_stream, ("depth",), ("experts",), ("members", "depth", "L", "stream_map map", "depth")),
    (gated_scan, ("sigmoid",), ("bounded_decay",), ("members", "width", "n", "delta_rule o", "memory")),
    (gated_scan, ("sigmoid", True, True, "sigmoid"), ("bounded_decay", True, True, "sigmoid"),
     ("members", "width", "n", "delta_rule o", "memory")),
    (gated_scan, ("bounded_decay", True), ("bounded_decay", True, True),
     ("members", "width", "n", "delta_rule o", "memory")),
    (gated_scan, ("bounded_decay", True, True, "relu6"), ("bounded_decay", True, True, "sigmoid"),
     ("members", "width", "n", "delta_rule o", "memory")),
    (gated_scan, ("bounded_decay", True, True, "sigmoid", "k"), ("bounded_decay", True, True, "sigmoid"),
     ("members", "width", "n", "delta_rule o", "memory")),
    (gated_scan, ("bounded_decay", True, True, "sigmoid", "beta"), ("bounded_decay", True, True, "sigmoid"),
     ("members", "width", "n", "delta_rule o", "memory")),
    (coupled_logits, (True,), (False,), ("head_dim", "heads", "heads", "linear W_logits", "forward")),
    (grouped_logits, (True,), (False,), ("groups", "groups", "groups", "grouped W_conv", "forward")),
    (sparse_logits, (True,), (False,), ("joined", "width", "n", "norm norm", "mean square"))],
    ids=lambda v: getattr(v, "__name__", None))
def test_a_growing_sum_is_refused_where_it_computes_the_logits(build, refused, derived, sum_of):
    """Each growing sum is refused, naming it, and its control derives: the stream start's and a stream map's depth
    (beside a fixed count), a scan that may keep every write, erasing or not, or whose erasure's keys or write strength
    are unbounded or bounded only at a stream's start (beside a certified transition), a sum on an axis the softmax's
    size shrinks on (beside separate axes), a grouped fan-in (beside groups growing alone), an RMS norm's statistic
    (beside the bare join)."""
    with pytest.raises(DerivationError) as error:
        build(*refused)
    assert str(error.value) == "feature_softmax p: " + JOINT.format(*sum_of)
    build(*derived)


def fixed_router(axis: str) -> Graph:
    """A router reading a fixed-size input (no axis grows its sums), its softmax over members growing along ``axis``."""
    g = Graph()
    x = g.norm(g.linear(g.input("x", g.dim("in"), encoding="dense"), g.dim("d"), "W_e"), "ln")
    members = g.dim("members", **{axis: 1})
    g.loss(g.linear(g.feature_softmax(g.linear(x, members, "W_logits"), members, "p"), g.dim("out"), "W_out"))
    return g


def stacked_routers() -> Graph:
    return moe_block("softmax", shared_act="softplus", normalize=False, layers=2, fixed_top=True)


@pytest.mark.parametrize(("build", "output", "rates"), [
    (stacked_routers, "scores", {"width": F(1), "experts": F(1)}),
    (lambda: coupled_logits(False), "p", {"width": F(1), "heads": F(1)}),
    (lambda: fixed_router("experts"), None, {"width": F(1), "experts": F(1)}),
    (lambda: joint_router(-1), None, {"width": F(1), "experts": F(1)}),
    (lambda: joint_router(-1), "p", {"width": F(2), "experts": F(1)}),
], ids=["stacked", "separate", "fixed", "cancels", "grows"])
def test_a_mixed_ray_is_refused_only_where_the_count_and_an_upstream_sum_grow(build, output, rates):
    graph = build()
    limits = _growth_limits(graph)
    refused = check_ray_domain(limits, rates)
    projected = check_ray_domain(_growth_limits(graph.along(rates)), {"t": F(1)})
    assert {limit.output for limit in refused} == {limit.output for limit in projected}
    if output is not None:
        assert output in {limit.output for limit in refused}
    else:
        assert not refused
    assert all(not check_ray_domain(limits, {axis: F(1)}) for axis in rates)


def test_bounded_key_scores_keep_their_reading_when_both_counts_grow():
    g = Graph(seq=Mono.of(seq=1))
    hd, heads = g.dim("hd", width=1), g.dim("heads")
    query, key, values = (g.input(name, (heads, hd), encoding="dense") for name in ("query", "key", "values"))
    q = g.norm(query, "q", gain=False, over=(hd,), kind="l2")
    k = g.norm(key, "k", gain=False, over=(hd,), kind="l2")
    weights = g.softmax(g.contract(q, k, hd, "cos"), "p", mask="none")
    g.loss(g.attend(weights, values, "attend"), MSE)
    d = derive_for(g, ADAM)
    ray = {"seq": F(1), "width": F(1)}
    assert d.exponent_at("forward", weights.name, ray) == d.forward[weights.name].at(ray)


def test_an_excluded_projected_factor_is_refused_when_applied():

    projected = derive_for(joint_router(free=True).along(audit.EMPIRICAL_RAY), MUON)
    branches = factor_branches(projected)
    assert isinstance(branches["free"], Undetermined)
    with pytest.raises(DerivationError, match="undetermined"):
        require_factor_branch(branches, ("free",), {"t": 2})


def _with_depth(graph):
    return with_independent_linear(graph, graph.dim("other_in", depth=1), graph.dims["vocab"])


def test_the_derivation_leaves_the_joint_ray_undetermined():
    source = _with_depth(joint_router())
    ray = audit.EMPIRICAL_RAY
    d = derive_for(source, MUON)
    assert isinstance(d.exponent_at("delta", "p", ray), Undetermined)
    assert ("forward", "embed") in d.ray_refusals(ray)  # reads its excluded coefficient
    assert ("forward", "unrelated") not in d.ray_refusals(ray)
    rendered = parameterize(d, MUON)
    table = export_rules(d, rendered, optimizer=MUON, base_sizes={"width": 32, "experts": 32, "depth": 2})
    assert any(s["name"] == "excluded rule directions" for s in table["parameters"]["W_logits"]["rests_on"])
    assert not rendered["W_logits"].refused
    assert table["parameters"]["W_logits"]["entries"]["lr"]["status"] == "restricted"
    assert not any(s["name"] == "excluded rule directions" for s in table["parameters"]["unrelated"]["rests_on"])
    # Graph.along freezes unnamed axes; keep a live independent depth axis beside the projected router.
    projected = derive_for(_with_depth(joint_router().along(ray)), MUON)
    assert {"t", "depth"} <= projected.graph.scaling_axes
    along = {"t": F(1)}
    assert isinstance(projected.exponent_at("forward", "p", along), Undetermined)
    assert isinstance(projected.exponent_at("delta", "p", along), Undetermined)
    projected_rules = parameterize(projected, MUON)
    refused = projected_rules["W_logits"]
    assert refused.refused and isinstance(refused.init_std, Undetermined) and isinstance(refused.lr, Undetermined)
    exported = export_rules(projected, projected_rules, optimizer=MUON, base_sizes={"t": 32, "depth": 2})
    loaded = load_rules(exported)
    assert isinstance(loaded.rules["W_logits"].multiplier, Undetermined)
    assert isinstance(loaded.rules["W_logits"].init_std, Undetermined)
    assert not projected_rules["unrelated"].refused
    ratios = (1, 2, 4)
    rows = (("forward", "unrelated"), ("forward", "p"), ("signal", "W_logits"), ("eps", "W_logits"))
    data = {r: {row: [float(r)] * 4 for row in rows} for r in ratios}
    found = {(c.quantity, c.name): c for c in compare(projected.graph, projected, "t", ratios, data)}
    assert all(found[row].undetermined and math.isnan(found[row].engine) for row in rows[1:])
    assert found[rows[0]].undetermined is None and fired([found[rows[0]]], SMALL_SIZES)


@pytest.mark.parametrize("optimizer", [ADAM, MUON], ids=["adam", "muon"])
def test_refused_coefficients_leave_rows_undetermined_on_the_other_axis(optimizer):
    g = _with_depth(joint_router().along(audit.EMPIRICAL_RAY))
    d = derive_for(g, optimizer)
    rules = parameterize(d, optimizer)
    axis, ratios = "depth", (1, 2, 4)
    assert ("rule", "W_logits") not in d.ray_refusals({axis: F(1)})
    assert isinstance(rules["W_logits"].multiplier, Undetermined)
    quantities = ("update", "signal", "eps", "param", "init")
    rows = {(q, "W_logits") for q in quantities} | {("forward", "unrelated")}
    if optimizer is ADAM:  # Muon's clean first update would also need a declared rank/count reading
        rows.add(("update", "unrelated"))
    data = {r: {row: [float(r)] * 4 for row in rows} for r in ratios}
    found = {(c.quantity, c.name): c for c in compare(
        d.graph, d, axis, ratios, data, rules, executed=Executed(tuple(map(math.log, ratios)), optimizer, True))}
    assert all(found[q, "W_logits"].undetermined == rules["W_logits"].multiplier.reason for q in quantities)
    if optimizer is ADAM:
        assert found["update", "unrelated"].undetermined is None
    assert fired([found["forward", "unrelated"]], SMALL_SIZES)

    # The module's eps diagnostic must gate its multiplier even if its gradient comparison was admitted.
    gradient = Check("param", "W_logits", 0.0, 0.0, 0.0, 4)
    eps, skipped = _eps_checks(d, rules, optimizer, axis, ratios, (gradient,), d.params)
    assert not eps and skipped["eps", "W_logits"] == rules["W_logits"].multiplier.reason


@pytest.mark.parametrize("scale_scores", [False, True])
def test_an_imposed_scale_does_not_read_an_excluded_softmax_exponent(scale_scores):
    g = Graph()
    fan, members = g.dim("fan", width=1), g.dim("members", experts=1)
    z = g.linear(g.input("x", fan, encoding="dense"), members, "scores")
    p = g.feature_softmax(z, members, "p")
    branch = g.scale(p, Mono.of(experts="1/2"), "branch") if scale_scores else p
    stream = g.stream(g.input("base", members, encoding="dense"), "stream", depth=Mono())
    g.loss(g.residual(stream, branch, "write", scale=Mono.of(width=-1)), MSE)
    with_independent_linear(g, fan, g.dim("out"), name="other_weight", loss=MSE)
    ray = audit.EMPIRICAL_RAY
    d = derive_for(g, ADAM)
    projected = derive_for(g.along(ray), ADAM)
    for result, rates in ((d, ray), (projected, {"t": F(1)})):
        assert isinstance(result.exponent_at("forward", p.name, rates), Undetermined)
        assert not parameterize(result, ADAM)["other_weight"].refused
        assert any(isinstance(issue, ExcludedDemand) for issue in result.issues)
        assert not result.desiderata_conflicts
    assert projected.exponent_at("forward", "other_weight", {"t": F(1)}) == d.exponent_at(
        "forward", "other_weight", ray)


def test_an_independent_imposed_scale_still_conflicts_on_the_projected_ray():
    g = joint_router().along(audit.EMPIRICAL_RAY)
    size = g.dim("unrelated_d")
    u = g.input("other", size, encoding="dense")
    h = g.stream(g.input("other_base", size, encoding="dense"), "other_stream", depth=Mono())
    small = g.scale(u, Mono.of(t=-1), "small")
    g.loss(g.residual(h, small, "unrelated_write", scale=Mono.of(t=-1)), MSE)
    with pytest.raises(DerivationError, match="unrelated_write.*imposed scale cannot be honoured"):
        derive_for(g, ADAM)


def test_router_domain_follows_change_but_not_gradient_through_detach():
    g = Graph()
    fan, hd = g.dim("fan", width=1), g.dim("hidden", width=1)
    members = g.dim("members", experts=1)
    h = g.linear(g.input("in", fan, encoding="dense"), hd, "W")
    g.loss(h, MSE)
    control = derive_for(g, ADAM).grad[h.name]
    held = g.stop_gradient(h, "held")
    scores = g.linear(held, members, "logits")
    weights = g.feature_softmax(scores, members, "p")
    g.loss(weights, MSE)
    d = derive_for(g, ADAM)
    ray = audit.EMPIRICAL_RAY
    assert isinstance(d.exponent_at("delta", weights.name, ray), Undetermined)
    assert d.exponent_at("delta", held.name, ray) == d.exponent_at("delta", h.name, ray)
    assert d.exponent_at("grad", h.name, ray) == control.at(ray)
    assert ("param", "W") not in d.ray_refusals(ray)
    assert _certificate_applies(d, "grad[W]", ray)


def test_router_domain_does_not_cross_a_provably_zero_vjp():
    g = Graph()
    fan, hd = g.dim("fan", width=1), g.dim("hidden", width=1)
    members = g.dim("members", experts=1)
    h = g.linear(g.input("in", fan, encoding="dense"), hd, "W")
    g.loss(h, MSE)
    control = derive_for(g, ADAM).grad[h.name]
    logits = g.linear(h, members, "logits")
    g.freeze("logits")
    p = g.feature_softmax(logits, members, "p")
    zero = g.zero(g.input("dummy", members, encoding="dense"), "zero")
    g.loss(g.mul(p, zero, "null_use"), MSE)
    d = derive_for(g, ADAM)
    ray = audit.EMPIRICAL_RAY
    assert isinstance(d.exponent_at("forward", p.name, ray), Undetermined)
    assert d.exponent_at("grad", h.name, ray) == control.at(ray)
    assert _certificate_applies(d, "grad[W]", ray)


def test_class_step_gate_uses_only_the_losses_the_class_moves():
    _, (reference,) = audit.class_step_probe(Graph(), 0)
    d, (row,) = audit.class_step_probe(joint_router().along(audit.EMPIRICAL_RAY), 0)
    ray = {"t": F(1)}
    assert isinstance(d.exponent_at("delta", "unembed", ray), Undetermined)
    assert row.engine == reference.engine == d.exponent_at("delta", "clean_out", ray)
    assert gate([reference], SMALL_SIZES) == ([str(reference)], [])
    assert gate([row], SMALL_SIZES) == ([str(row)], [])

    # A supplied rule cannot make a loss's excluded reading into an admissible comparison bound.
    rules = parameterize(d, ADAM)
    trial = replace(d, ray_limits=d.ray_limits | {("delta", "clean_out"): d.ray_limits["delta", "unembed"]})
    ratios = (1, 2, 4)
    data = {r: {("step", "clean"): [1.0] * 4} for r in ratios}
    refused, = compare(trial.graph, trial, "t", ratios, data, rules)
    assert refused.undetermined and math.isnan(refused.engine)


@pytest.mark.parametrize("law", ["value", "mse"])
def test_constant_vjp_carries_only_the_objectives_reads(law):
    def linear():
        g = Graph()
        members = g.dim("members", experts=1)
        w = g.linear(g.input("other", g.dim("h"), encoding="dense"), members, "W")
        return g, members, w

    objective = Objective(law, "mean", "mean", "mean")
    control_graph, _, control_w = linear()
    control_graph.loss(control_w, objective)
    control = derive_for(control_graph, ADAM).grad[control_w.name]

    g, members, w = linear()
    fan = g.dim("fan", width=1)
    z = g.linear(g.input("in", fan, encoding="dense"), members, "logits")
    p = g.feature_softmax(z, members, "p")
    out = g.add(p, w, "out")
    g.loss(out, objective)
    d = derive_for(g, ADAM)
    ray = audit.EMPIRICAL_RAY
    assert isinstance(d.exponent_at("forward", out.name, ray), Undetermined)
    assert isinstance(d.exponent_at("delta", out.name, ray), Undetermined)
    assert isinstance(d.exponent_at("grad", z.name, ray), Undetermined)  # its own softmax VJP is outside the domain
    if law == "value":
        assert d.exponent_at("grad", w.name, ray) == control.at(ray)
        assert _certificate_applies(d, "grad[W]", ray)
    else:
        assert isinstance(d.exponent_at("grad", w.name, ray), Undetermined)
        assert not _certificate_applies(d, "grad[W]", ray)


@pytest.mark.parametrize("projected", [False, True])
@pytest.mark.parametrize("free", [False, True], ids=["fixed", "free"])
def test_forward_reads_the_domain_of_its_multiplier(projected, free):
    if projected:
        d, checks = audit.forward_coefficient_probe(free, clean_slope=1)
        rows = {c.name: c for c in checks}
        assert rows["clean"].undetermined is None and fired([rows["clean"]], SMALL_SIZES)
        if free:
            assert isinstance(factor_branches(d)["free"], Undetermined)
            assert rows["free"].undetermined and math.isnan(rows["free"].engine)
        else:
            assert rows["free"].engine == d.graph.tensors["free"].producer.factor.get("t")
            assert gate([rows["free"]], SMALL_SIZES) == ([], [])
    else:
        d = derive_for(audit.forward_coefficient_router(free), ADAM)
    ray = {"t": F(1)} if projected else audit.EMPIRICAL_RAY
    assert (("rule", "free") in d.ray_refusals(ray)) is free
    assert d.exponent_at("forward", "clean", ray) == 0
    reading = d.exponent_at("forward", "free", ray)
    change = d.exponent_at("delta", "free", ray)
    if free:
        assert isinstance(reading, Undetermined)
        assert isinstance(change, Undetermined)
    else:
        assert reading == d.graph.tensors["free"].producer.factor.at(ray)
        assert change is None


@pytest.mark.parametrize("projected", [False, True])
@pytest.mark.parametrize("free", [False, True], ids=["fixed", "free"])
def test_backward_domain_includes_a_free_coefficient_it_reads(projected, free):
    d = derive_for(audit.coefficient_router(projected, free), ADAM)
    ray = {"t": F(1)} if projected else audit.EMPIRICAL_RAY
    assert isinstance(d.exponent_at("forward", "mixed", ray), Undetermined)
    if free:
        assert ("rule", "free") in d.ray_refusals(ray)
        if projected:
            assert isinstance(factor_branches(d)["free"], Undetermined)
        assert isinstance(d.exponent_at("grad", "W", ray), Undetermined)
        assert not _certificate_applies(d, "grad[W]", ray)
    else:
        expected = objective_seed(d.graph, d.graph.tensors["free"]) + d.graph.tensors["small"].producer.factor
        assert d.exponent_at("grad", "W", ray) == expected.at(ray)
        assert _certificate_applies(d, "grad[W]", ray)


@pytest.mark.parametrize("free", [False, True], ids=["fixed", "free"])
def test_parameter_activation_reads_its_own_free_coefficient(free):
    graph = audit.coefficient_router(projected=False, free=free, on_weight=True)
    domains = _row_domains(graph, Assumptions())
    ray = audit.EMPIRICAL_RAY
    # The addition's VJP is admitted, but W's parameter activation multiplies it by the coefficient.
    assert not check_ray_domain(domains.get(("grad", "W"), ()), ray)
    assert bool(check_ray_domain(domains.get(("param", "W"), ()), ray)) is free


JOINT_RAY_SEEDS = 24
JOINT_ROWS = (("forward", "p"), ("delta", "p"))


@cache
def _joint_router_rows(optimizer, ratios: tuple) -> dict:
    """Width-only router readings, with the derived forward offset."""
    graph = joint_router()
    kwargs = {"ratios": ratios, **SETTINGS}
    checks = [c for c in conformance(graph, optimizer, "width", seeds=JOINT_RAY_SEEDS, gradient_scale="init", **kwargs)
              if (c.quantity, c.name) in JOINT_ROWS]
    checks = expect(checks, sharpness_deviation(graph, optimizer, "p", "width", **kwargs), "width")
    return {(c.quantity, c.name): c for c in checks}


@pytest.mark.parametrize("ratios", [(1, 2, 4), (16, 32, 64)], ids=["near", "far"])
@pytest.mark.parametrize("optimizer", [ADAM, MUON], ids=["adam", "muon"])
def test_the_routers_sharp_base_moves_its_weights_along_the_width(optimizer, ratios):
    """The logits' RMS is 1 over 32 members at the base (`SPREAD_MEMBERS` reads them spread; 1 / sqrt(ln 32) = 0.54
    for scale) and falls as width^-1/2, so the factors the rules read at 1 move: over (1, 2, 4) the forward's derived
    offset is -0.22. Both rows conform, the forward at its derived offset two-sided, the change (no offset: its step
    includes the input's) at its upper bound; an exponent 1/2 off fires on either toward a row's closed side (the
    bound's: 1/2 below its measured slope)."""
    rows = _joint_router_rows(optimizer, ratios)
    assert rows["forward", "p"].engine == rows["delta", "p"].engine == 0, rows
    checks = [rows["forward", "p"], rows["delta", "p"]]
    if ratios == (1, 2, 4):
        assert checks[0].expected.offset == pytest.approx(-0.22, abs=0.005), checks
    assert checks[0].expected.derived and checks[0].side is None, checks
    assert checks[1].expected is None and checks[1].side == UPPER, checks
    assert gate(checks, SMALL_SIZES) == ([], []), checks
    for c in checks:     # the upper bound's exponent 1/2 below its measured slope
        for shift in (0.5, -0.5) if c.side is None else (c.error - 0.5,):
            assert fired([replace(c, engine=c.engine + shift)], SMALL_SIZES), (c, shift)


@pytest.mark.parametrize("axis", ["width", "ray"])
@pytest.mark.parametrize("optimizer", [ADAM, MUON], ids=["adam", "muon"])
def test_the_change_factor_under_the_logits_own_step_matches_its_conditional_model(optimizer, axis):
    """An empirical comparison (`softmax_change_audit`): one step of the logits' weight alone moves `joint_router`'s
    change factor along the width and on the mixed ray by the conditional model's slope, within the band of the seeds'
    spread and the quadrature's SE, no finite-size allowance (its plants: the self term dropped, a step not following
    its gradient). The model's cotangent premise is assumed (the readout's cross-entropy breaks it)."""
    assert not audit.own_change_misses(optimizer, axis), audit.measured(optimizer, axis)


def fed_router(logits_input: bool, members) -> Graph:
    """A softmax over ``members`` whose logits are a dense graph input or a matrix use of one."""
    g = Graph()
    m = g.dim("members", **members)
    x = g.input("x", m if logits_input else g.dim("source", width=1), encoding="dense")
    g.loss(g.linear(g.feature_softmax(x if logits_input else g.linear(x, m, "W"), m, "p"), g.dim("vocab"), "out"),
           CROSS_ENTROPY)
    return g


def test_sharpness_deviation_is_empty_where_its_correction_is_fixed_and_reads_an_input_fed_softmax():
    """One member fixed along the width: its weight is 1 at every size, so no offset; logits a graph input or of a
    frozen weight: no own step, so the forward's offset only, and the members growing with their logits fixed give
    one."""
    settings = {"ratios": (1, 2, 4), "batch": 2, "seq": 4}
    assert sharpness_deviation(fed_router(False, {}), ADAM, "p", "width",
                               base={"members": 1, "source": 8, "vocab": 16}, **settings) == ()
    (found,) = sharpness_deviation(fed_router(True, {"experts": 1}), ADAM, "p", "experts",
                                   base={"members": 8, "vocab": 16}, **settings)
    assert found.quantity == "forward" and found.derived, found
    frozen = joint_router()
    frozen.freeze("W_logits")
    assert [d.quantity for d in sharpness_deviation(frozen, ADAM, "p", "width", ratios=(1, 2, 4), **SETTINGS)] == [
        "forward"]
    with pytest.raises(DerivationError, match="rounds the counts of"):     # 2 members at 1.25: still 2
        sharpness_deviation(fed_router(True, {"experts": 1}), ADAM, "p", "experts",
                            base={"members": 2, "vocab": 16}, **{**settings, "ratios": (1, 1.25, 2)})
    zero = Graph()      # zero logits never reach it: the derivation refuses a softmax of a zero-init map's entries
    m = zero.dim("members", experts=1)
    logits = zero.linear(zero.input("x", zero.dim("source"), encoding="dense"), m, "W", zero_init=True)
    zero.loss(zero.linear(zero.feature_softmax(logits, m, "p"), zero.dim("vocab"), "out"), CROSS_ENTROPY)
    with pytest.raises(DerivationError, match="uncorrelated at init"):
        sharpness_deviation(zero, ADAM, "p", "experts", base={"members": 2, "source": 8, "vocab": 16}, **settings)


def own_step_router(logits, also=None) -> Graph:
    """A softmax over members (growing with the experts) of ``logits(g, x, members)``, x a normalised token embedding
    over the width, read out by a vocab head; ``also(g, out, logits)`` adds a second reader of the logits."""
    g = Graph()
    vocab, members = g.dim("vocab"), g.dim("members", experts=1)
    x = g.norm(g.linear(g.input("tokens", vocab), g.dim("source", width=1), "embed"), "ln")
    scores = logits(g, x, members)
    out = g.linear(g.feature_softmax(scores, members, "p"), vocab, "unembed")
    g.loss(out if also is None else also(g, out, scores, vocab), CROSS_ENTROPY)
    return g


def _tied_square() -> Graph:
    """The logits' weight a square matrix read transposed, its other use a detached read (as the frontend marks a
    stopped tie)."""
    g = Graph()
    vocab, members = g.dim("vocab"), g.dim("members")
    tie = g.linear(g.input("m", members, encoding="dense"), members, "E")
    tie.producer.attrs["parameter_detached"] = True
    x = g.norm(g.linear(g.input("tokens", vocab), members, "embed"), "ln")
    logits = g.linear(x, members, "Wt", shared="E", parameter_transpose=True)
    g.loss(g.add(g.linear(g.feature_softmax(logits, members, "p"), vocab, "unembed"), g.linear(tie, vocab, "u2"), "s"),
           CROSS_ENTROPY)
    return g


def _read_by_linear(g, out, scores, vocab):
    return g.add(out, g.linear(scores, vocab, "aux"), "sum")


def _on_the_loss(g, out, scores, vocab):
    g.loss(scores, CROSS_ENTROPY)
    return out


def _weights_on_the_loss(grows: bool = True) -> Graph:
    """A softmax over members of a matrix use of a token embedding, its weights p read by the loss itself; unless
    ``grows``, members and fan-in fixed (only the ids grow, with the width)."""
    g = Graph()
    members = g.dim("members", **{"experts": 1} if grows else {})
    vocab, source = g.dim("vocab", **{} if grows else {"width": 1}), g.dim("source", **{"width": 1} if grows else {})
    x = g.norm(g.linear(g.input("tokens", vocab), source, "embed"), "ln")
    g.loss(g.feature_softmax(g.linear(x, members, "W"), members, "p"), CROSS_ENTROPY)
    return g


def _second_softmax(g, out, scores, vocab):
    return g.add(out, g.linear(g.feature_softmax(scores, scores.dims[-1], "p2"), vocab, "aux"), "sum")


def _linear(g, x, members):
    return g.linear(x, members, "W")


REFUSAL_BASE = {"vocab": 64, "source": 32, "members": 32, "h": 2, "a": 4, "b": 4, "grp": 2}


class Refusal(NamedTuple):
    """A graph, the message it is refused with, and `change_factor`'s settings."""
    graph: Callable
    message: str
    optimizer: object = ADAM
    axis: str = "width"
    base: dict = REFUSAL_BASE
    ratios: tuple = (1, 2, 4)
    softmax: str = "p"


OWN_STEP_REFUSALS = {
    "one member at some sizes": Refusal(lambda: own_step_router(_linear), "one member at 1 of its sizes",
                                        axis="experts", base={**REFUSAL_BASE, "members": 2}, ratios=(0.5, 1, 2)),
    "logits not one matrix use": Refusal(
        lambda: own_step_router(lambda g, x, m: g.bias(g.linear(x, m, "W"), "b")), "bias b is not one matrix use W x"),
    "logits not one matrix use, one member at some sizes": Refusal(
        lambda: own_step_router(lambda g, x, m: g.bias(g.linear(x, m, "W"), "b")), "bias b is not one matrix use W x",
        axis="experts", base={**REFUSAL_BASE, "members": 2}, ratios=(0.5, 1, 2)),
    "logits read by a second softmax": Refusal(lambda: own_step_router(_linear, _second_softmax),
                                               "logits W are also read by feature_softmax p2"),
    "logits read by a linear": Refusal(lambda: own_step_router(_linear, _read_by_linear),
                                       "logits W are also read by linear aux"),
    "logits on the loss": Refusal(lambda: own_step_router(_linear, _on_the_loss), "logits W are also read by the loss"),
    "weight tied": Refusal(tied_router, "its weight W_logits is read by 2 uses", base=SETTINGS["base"]),
    "weights on the loss": Refusal(_weights_on_the_loss, "its weights are read by the loss"),
    "weights on the loss, sizes fixed": Refusal(lambda: _weights_on_the_loss(False),
                                                "its weights are read by the loss"),
    "input not Gaussian": Refusal(lambda: own_step_router(lambda g, x, m: g.linear(g.act(x, "tanh"), m, "W")),
                                  "its input is not Gaussian at init"),
    "weights selected on by a route": Refusal(lambda: moe_block("softmax", normalize=False),
                                              "its weights are read by route routed", axis="experts", base=MOE_BASE,
                                              softmax="scores"),
    "weight with out dims": Refusal(lambda: own_step_router(lambda g, x, m: g.linear(x, (g.dim("h"), m), "W")),
                                    "its weight W is not stored"),
    "weight with two in dims": Refusal(
        lambda: own_step_router(lambda g, x, m: g.linear(g.linear(x, (g.dim("a"), g.dim("b")), "W0"), m, "W")),
        "its weight W is not stored"),
    "weight in groups": Refusal(lambda: own_step_router(lambda g, x, m: g.grouped(x, g.dim("grp"), m, "W")),
                                "its weight W is not stored"),
    "weight transposed": Refusal(_tied_square, "its weight E is not stored"),
    "input not a lookup": Refusal(lambda: fed_router(False, {}), "its input is not a function of a one-hot",
                                  base={"members": 8, "source": 8, "vocab": 16}),
    "uses per step growing": Refusal(
        lambda: own_step_router(lambda g, x, m: g.linear(x, m, "W", uses=Mono.of(width=1))),
        r"its uses per step \(n\) grow along width"),
    "step normalised on a sphere": Refusal(joint_router, "its step is normalized, on a sphere, not its transform's raw "
                                           "step", optimizer=Sphere(ADAM), base=SETTINGS["base"]),
    "step raw on a sphere": Refusal(joint_router, "its step is raw, on a sphere, not its transform's raw step",
                                    optimizer=Sphere(ADAM, per="row", step="raw"), base=SETTINGS["base"]),
}


def _own_step_refusal(case: Refusal) -> str | None:
    """`softmax_change_audit.change_factor`'s refusal of ``case``'s softmax, None where it returns."""
    try:
        audit.change_factor(case.graph(), case.optimizer, case.softmax, case.axis, base=case.base, ratios=case.ratios,
                            batch=2, seq=16)
    except DerivationError as e:
        return str(e)
    return None


@pytest.mark.parametrize("case", OWN_STEP_REFUSALS.values(), ids=OWN_STEP_REFUSALS)
def test_the_own_step_change_is_refused_where_a_premise_of_its_model_fails(case):
    """`softmax_change_audit.change_factor` refuses each premise of its model that `_refusal` reads, on the smallest
    graph breaking only it, the structural premises before any size: logits read by anything but their softmax (their
    gradient is no longer its backward), a weight another use reads, weights a route, the loss or any non-matrix use
    reads, a weight not stored as members x one fan-in dim, a use count growing with the axis, a step on a sphere, an
    input not Gaussian at init; a stepped bias (also at one member) or a fixed-size sweep is refused too
    (`tests/plants/refusals_9.py`)."""
    assert re.search(case.message, _own_step_refusal(case) or ""), _own_step_refusal(case)


def test_the_own_step_change_is_refused_above_its_quadrature_error_bound(monkeypatch):
    """A slope whose quadrature SE exceeds `CHANGE_SE_BOUND` is refused: four draws leave it above."""
    kwargs = {"ratios": (1, 2, 4), **SETTINGS}
    assert audit.change_factor(joint_router(), ADAM, "p", "width", **kwargs)[0] < 0
    monkeypatch.setattr(audit, "CHANGE_DRAWS", 4)
    with pytest.raises(DerivationError, match=r"quadrature SE \d\.\d{3} exceeds 0\.01"):
        audit.change_factor(joint_router(), ADAM, "p", "width", **kwargs)


def test_no_change_offset_reaches_a_gate_even_where_the_own_step_is_the_whole_step():
    """`frozen_input_router`'s own step is its whole step, but its readout's cross-entropy makes the weights' cotangent
    depend on p: `sharpness_deviation` attaches no change offset there (its forward is fixed, so nothing), nor on
    `joint_router` (the forward's alone)."""
    kwargs = {"ratios": (1, 2, 4), **SETTINGS}
    assert sharpness_deviation(frozen_input_router(), ADAM, "p", "width", **kwargs) == ()
    assert [d.quantity for d in sharpness_deviation(joint_router(), ADAM, "p", "width", **kwargs)] == ["forward"]


def test_a_normalised_one_hot_row_concentrates_the_softmax():
    """The refusal's ground (`sparse_logits`), on the shipped ops (`torch_ops.norm`, the softmax's own run): the RMS
    norm raises the one entry to sqrt(N), and the softmax puts all but N e^-sqrt(N) of its mass there."""
    op = sparse_logits(False).producer         # the same softmax, built: the normalised graph is refused
    for half in (32, 128, 512):
        row = torch.zeros(2 * half, dtype=torch.float64)
        row[0] = 1.0
        logits = torch_ops.norm(row, (-1,), eps=0.0)
        assert logits[0] == math.sqrt(2 * half)
        p = of(op).run(op, [logits], None, None)
        assert 1 - p[0] <= (2 * half) * math.exp(-math.sqrt(2 * half))
