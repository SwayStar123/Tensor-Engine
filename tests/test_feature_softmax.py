"""A softmax over an explicit feature dim (`primitives.feature_softmax`): its rules are the n-slot softmax claims read
with n the dim's size, the executed op and its predicted moments, the order-statistic deviation of a top-k selection of
its weights (the conformance case's expected entries), and the frontend's rejection of an axis it cannot execute."""
import itertools
import math
from dataclasses import replace
from fractions import Fraction as F

import numpy as np
import pytest
import torch
from torch import nn

from tensor_engine import ADAM, MUON, Graph, Mono, derive_for, parameterize, rules
from tensor_engine.claims import BLOCK_SOFTMAX_DERIVATIVE, BLOCK_SOFTMAX_WEIGHTS
from tensor_engine.errors import DerivationError, FrontendError
from tensor_engine.frontend import trace
from tensor_engine.primitives import of
from tensor_engine.primitives.feature_softmax import (JOINT_RAY_READING, WEIGHTS_CHANGE, FeatureSoftmax,
                                                     joint_growth, joint_ray, sharpness_bracket,
                                                     sharpness_deviation, sharpness_factors)
from tensor_engine.primitives.route import MOE_BASE, moe_block
from tensor_engine.primitives.softmax import softmax_draws
from tensor_engine.torch_model import GraphModel, Shape
from tensor_engine.objectives import CROSS_ENTROPY
from tensor_engine.validate import (SMALL_SIZES, Deviation, _checks, _ratios, _unrefused, at_measurement, conformance,
                                  expect, fired, gate, measure, off, seed_mean)
from tensor_engine.assumptions import GradientScale
from tensor_engine.bounds import LOWER, UPPER
from tests import bands
from tests.cached import cache
from tests.known_misses import listed
from tests.slope_null import expected_miss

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
ORDER_STATISTIC = ("at O(1) logits the rules omit e^{sigma sqrt(2 ln N)} on the largest weights (`SPREAD_MEMBERS`): the "
                   "selected weights' slope is above the engine's")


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
    """A stated deviation, not a tolerance (`SPREAD_MEMBERS`: at O(1) logits the rules omit e^{sigma sqrt(2 ln N)} on
    the largest weights; the conformance case's expected entries cite this test): read without renormalising, each
    quantity carrying the selected weights follows its slope under the stated Gaussian logit law at the measured logit
    RMS, not the engine's exponent."""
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
    change carries the case's deviation (`WEIGHTS_CHANGE`) above its derived exponent, the second's is its derived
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
    routers passes the gate against its derived exponent. The first's change is two-sided (the block softmax's
    derivative under `SPREAD_MEMBERS`), gated on the case's deviation above it (`WEIGHTS_CHANGE`); the second's rests
    on an unattained part (an upper bound)."""
    rows = {(c.quantity, c.name): c for c in _stacked_rows(optimizer)}
    assert set(rows) == STACKED_ROWS - STACKED_UNDETERMINED[optimizer.name]
    first, second = rows["delta", "scores"], rows.get(("delta", "scores1"))
    assert first.bound is None and first.expected.side == first.side == LOWER, first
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
    from tensor_engine import torch_ops
    from tensor_engine.primitives.delta_rule import _rounds_to_unit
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


@pytest.mark.parametrize(("build", "softmax", "ray_axes"), [
    (stacked_routers, "scores1", {"width", "experts"}), (lambda: coupled_logits(False), "p", {"width", "heads"}),
    (lambda: fixed_router("experts"), "p", None)], ids=["stacked", "separate", "fixed"])
def test_a_ray_mixing_axes_that_grows_a_sum_with_the_softmax_is_stated(build, softmax, ray_axes):
    """Where no axis alone grows a sum with N but a ray mixing axes does (the second router's experts with its fan-in's
    width, a head dim on the width read from a sum over the heads), the softmax derives and states `JOINT_RAY_READING`;
    on that ray
    projected to one axis (`Graph.along`, as the derivation reads it) the guard refuses. A router of a fixed-size
    input states nothing."""
    graph = build()
    op = graph.tensors[softmax].producer
    ray = joint_ray(op.inputs[0], op.attrs["over"])
    assert (JOINT_RAY_READING in of(op).own_stated(op)) is (ray_axes is not None)
    if ray_axes is None:
        assert ray is None
        return
    assert set(ray) == ray_axes
    projected = graph.along(ray).tensors[softmax].producer
    assert joint_growth(projected.inputs[0], projected.attrs["over"]) is not None


def test_the_derivation_states_the_joint_ray_it_reads(monkeypatch):
    """The stacked routers' derivation reads rays growing both width and experts (`solve`'s sampled directions,
    recorded) and states `JOINT_RAY_READING`; a fixed-size router's states nothing."""
    from tensor_engine import solve
    read, along = [], solve.along_graph
    monkeypatch.setattr(solve, "along_graph", lambda graph, rates: read.append(rates) or along(graph, rates))
    assert JOINT_RAY_READING in derive_for(stacked_routers(), ADAM).stated
    assert any(rates.get("width", 0) > 0 and rates.get("experts", 0) > 0 for rates in read)
    assert JOINT_RAY_READING not in derive_for(fixed_router("experts"), ADAM).stated


def joint_router() -> Graph:
    """A router whose fan-in grows with the width and members with the experts, read by a vocab readout: its softmax
    derives on the mixed ray only by `JOINT_RAY_READING`."""
    g = Graph()
    vocab, members = g.dim("vocab"), g.dim("members", experts=1)
    x = g.norm(g.linear(g.input("tokens", vocab), g.dim("source", width=1), "embed"), "ln")
    g.loss(g.linear(g.feature_softmax(g.linear(x, members, "W_logits"), members, "p"), vocab, "unembed"), CROSS_ENTROPY)
    return g


JOINT_RAY_MISSES = listed("feature softmax joint ray")     # (optimizer, axis) -> None: the weights' change row
JOINT_RAY_SEEDS = 24
JOINT_BASE = {"vocab": 64, "source": 32, "members": 32}
JOINT_ROWS = (("forward", "p"), ("delta", "p"))
SHARP_CHANGE = ("the weights' change's sharpness factor over the members at the logits' predicted RMS: its slope down to "
                "`sharpness_bracket`'s low end (a model without the self term), not derived")


def _change_sharpness(graph, optimizer, axis: str, *, base: dict, ratios, batch: int, seq: int) -> tuple:
    """Where the change's factor (`sharpness_bracket` over the members and the logits' predicted RMS at each ratio) can
    fall beyond the allowance, the change's lower side opens, capped at the bracket's low end."""
    d = derive_for(at_measurement(graph, base, {}, batch=batch, seq=seq), optimizer, init_independent_of=("depth",))
    rules, op = _unrefused(parameterize(d, optimizer)), d.graph.tensors["p"].producer
    sizes, rms = [], []
    for r in ratios:
        model = GraphModel(d.graph, d, rules, Shape(base, _ratios(axis, r), {}))
        sizes.append(model.ctx.size(op.attrs["over"]))
        rms.append(math.sqrt(np.mean(np.square(model.predicted_rms(seq, batch=batch)[op.inputs[0].name]))))
    low = sharpness_bracket(sizes, rms, ratios)[0]
    return (Deviation("delta", "p", UPPER, SHARP_CHANGE, axis=axis, cap=-low),) if low < -SMALL_SIZES else ()


@cache
def _joint_router_rows(optimizer, axis: str, ratios: tuple) -> dict:
    """`joint_router`'s weights' forward and change along ``axis`` ("ray": the mixed ray, as
    `solve` samples it, fastest axis at 1) over ``ratios``, by (quantity, name), the forward with its derived
    `sharpness_deviation` attached, the change with `_change_sharpness`."""
    graph = joint_router()
    if axis == "ray":
        op = graph.tensors["p"].producer
        ray = joint_ray(op.inputs[0], op.attrs["over"])
        graph, axis = graph.along({a: rate / max(ray.values()) for a, rate in ray.items()}), "t"
    kwargs = {"ratios": ratios, "base": JOINT_BASE, "batch": 2, "seq": 16}
    checks = [c for c in conformance(graph, optimizer, axis, seeds=JOINT_RAY_SEEDS, gradient_scale="init", **kwargs)
              if (c.quantity, c.name) in JOINT_ROWS]
    deviations = (*sharpness_deviation(graph, optimizer, "p", axis, **kwargs),
                  *_change_sharpness(graph, optimizer, axis, **kwargs))
    return {(c.quantity, c.name): c for c in expect(checks, deviations, axis)}


@pytest.mark.parametrize("axis", ["ray", "width"])
@pytest.mark.parametrize("optimizer", [ADAM, MUON], ids=["adam", "muon"])
def test_the_joint_routers_weights_conform_or_their_change_is_a_listed_miss(optimizer, axis):
    """`joint_router`'s weights on the mixed ray (width and experts: -1, each axis's added) and along the width alone
    (0). The forward, with its derived sharpness offset attached, must pass; the change is gated alone (its lower side
    open where its sharpness factor can leave the band: `_change_sharpness`), a listed miss xfailing strictly. The ray's rows rest on `JOINT_RAY_READING`, so they fail once it is no longer stated (O29)."""
    if axis == "ray":
        assert JOINT_RAY_READING in derive_for(joint_router(), optimizer).stated, "the reading is fixed: drop its misses"
    rows = _joint_router_rows(optimizer, axis, (1, 2, 4))
    forward, change = rows["forward", "p"], rows["delta", "p"]
    assert forward.engine == change.engine == (-1 if axis == "ray" else 0), rows
    assert forward.expected is not None and forward.expected.derived, forward
    assert gate([forward], SMALL_SIZES) == ([], []), forward
    failing, unresolved = gate([change], SMALL_SIZES)
    assert unresolved == []
    if (optimizer.name, axis) in JOINT_RAY_MISSES:
        expected_miss(failing, f"listed miss {(optimizer.name, axis)}")
    assert failing == []


@pytest.mark.parametrize("optimizer", [ADAM, MUON], ids=["adam", "muon"])
def test_the_routers_sharp_base_moves_its_weights_along_the_width(optimizer):
    """The logits' RMS is 1 over 32 members at the base (`SPREAD_MEMBERS` reads them spread; 1 / sqrt(ln 32) = 0.54
    for scale) and falls as width^-1/2, so the factors the rules read at 1 move: over (1, 2, 4) the forward's derived
    offset is -0.22. Over (16, 32, 64) both rows conform to their exponents, the forward with its derived offset
    attached, the change two-sided (its sharpness bracket within the allowance there), and an exponent 1/2 off fires on
    either toward a row's closed side."""
    near = _joint_router_rows(optimizer, "width", (1, 2, 4))
    assert near["forward", "p"].expected.offset == pytest.approx(-0.22, abs=0.005), near
    far = _joint_router_rows(optimizer, "width", (16, 32, 64))
    rows = [far["forward", "p"], far["delta", "p"]]
    assert rows[0].expected is not None and rows[0].expected.derived, rows
    assert gate(rows, SMALL_SIZES) == ([], []), rows
    assert rows[1].side is None and rows[1].bound is None, rows
    for c in rows:
        for shift in (0.5, -0.5) if c.side is None else (-0.5,) if c.side == UPPER else (0.5,):
            assert gate([replace(c, engine=c.engine + shift)], SMALL_SIZES)[0], (c, shift)


def test_sharpness_deviation_is_empty_where_its_correction_is_fixed_and_reads_an_input_fed_softmax():
    """One member fixed along the width: its weight is 1 at every size, so no offset; logits a graph input: the
    offset reads the weights' prediction only, and the members growing with their logits fixed give one."""
    def router(logits_input: bool, members) -> Graph:
        g = Graph()
        m = g.dim("members", **members)
        x = g.input("x", m if logits_input else g.dim("source", width=1), encoding="dense")
        g.loss(g.linear(g.feature_softmax(x if logits_input else g.linear(x, m, "W"), m, "p"), g.dim("vocab"), "out"),
               CROSS_ENTROPY)
        return g
    settings = {"ratios": (1, 2, 4), "batch": 2, "seq": 4}
    assert sharpness_deviation(router(False, {}), ADAM, "p", "width", base={"members": 1, "source": 8, "vocab": 16},
                               **settings) == ()
    (found,) = sharpness_deviation(router(True, {"experts": 1}), ADAM, "p", "experts",
                                   base={"members": 8, "vocab": 16}, **settings)
    assert found.quantity == "forward" and found.derived, found
    with pytest.raises(DerivationError, match="rounds the counts of"):     # 2 members at 1.25: still 2
        sharpness_deviation(router(True, {"experts": 1}), ADAM, "p", "experts", base={"members": 2, "vocab": 16},
                            **{**settings, "ratios": (1, 1.25, 2)})
    zero = Graph()      # zero logits never reach it: the derivation refuses a softmax of a zero-init map's entries
    m = zero.dim("members", experts=1)
    logits = zero.linear(zero.input("x", zero.dim("source"), encoding="dense"), m, "W", zero_init=True)
    zero.loss(zero.linear(zero.feature_softmax(logits, m, "p"), zero.dim("vocab"), "out"), CROSS_ENTROPY)
    with pytest.raises(DerivationError, match="uncorrelated at init"):
        sharpness_deviation(zero, ADAM, "p", "experts", base={"members": 2, "source": 8, "vocab": 16}, **settings)


def test_sharpness_brackets_extrema_are_its_boxs_corner_slopes():
    """`sharpness_bracket` equals the least and greatest least-squares slopes over every corner of its box (each size's
    log factor at either reading), here over a width run and a members run; one member, sizes or RMS not one per ratio,
    non-finite ratios or RMS and repeated ratios are refused."""
    for sizes, rms in (([32] * 3, [1.0, 0.71, 0.5]), ([8, 16, 32], [1.0] * 3)):
        ratios = (1, 2, 4)
        ends = np.log([sharpness_factors(n, r) for n, r in zip(sizes, rms)])
        slopes = [np.polyfit(np.log(ratios), [ends[k, pick] for k, pick in enumerate(corner)], 1)[0]
                  for corner in itertools.product((0, 1), repeat=3)]
        assert sharpness_bracket(sizes, rms, ratios) == pytest.approx((min(slopes), max(slopes)), abs=1e-12)
    for args, why in ((([1] * 3, [1.0] * 3, (1, 2, 4)), "one member"), (([2] * 2, [1.0] * 3, (1, 2, 4)), "per "),
                      (([2] * 3, [1.0] * 3, (1, 2, math.inf)), "per "),
                      (([2] * 3, [1.0, math.nan, 1.0], (1, 2, 4)), "per "),
                      (([2] * 3, [1.0] * 3, (1, 1, 1)), "distinct")):
        with pytest.raises(DerivationError, match=why):
            sharpness_bracket(*args)


def test_sharpness_bracket_holds_any_share_under_its_model():
    """Under the bracket's own model (ds = a + b, a i.i.d., b = p u, cross terms vanishing in |ds|^2 and |J_p ds|^2)
    the factor is sqrt((1 - w) F_iid^2 + w F_carried^2), w b's energy share: for any shares per size its slope lies in
    the bracket, the all-one-reading shares at its ends."""
    sizes, rms, ratios = [32] * 3, [r ** -0.5 for r in (1, 2, 4)], (1, 2, 4)
    low, high = sharpness_bracket(sizes, rms, ratios)
    ends = np.array([sharpness_factors(n, r) for n, r in zip(sizes, rms)]) ** 2
    shares = np.random.default_rng(3).random((256, 3))
    slopes = [np.polyfit(np.log(ratios), 0.5 * np.log((1 - w) * ends[:, 0] + w * ends[:, 1]), 1)[0] for w in shares]
    assert low <= min(slopes) and max(slopes) <= high, (low, high, min(slopes), max(slopes))
    weights = np.log(ratios) - np.mean(np.log(ratios))
    attained = [np.polyfit(np.log(ratios), 0.5 * np.log((1 - w) * ends[:, 0] + w * ends[:, 1]), 1)[0]
                for w in ((weights < 0).astype(float), (weights > 0).astype(float))]
    assert attained == pytest.approx([low, high], abs=1e-12)


@pytest.mark.parametrize("n, rms", [(4, 1.0), (32, 1.0)])
def test_sharpness_factors_match_the_softmax_change_drawn_directly(n, rms):
    """`sharpness_factors` against dp = p (ds - <p, ds>) drawn under each reading's law (ds i.i.d., ds = p u) on its
    own quadrature's weights: the contrast N^2 |dp|^2 - F^2 |ds|^2 has mean 0, gated by the band of its per-row
    residuals about each row's expectation given the weights (only the drawn ds varies)."""
    from tensor_engine.claims import SOFTMAX_BACKWARD_SECOND_MOMENT
    p = softmax_draws(n, rms)
    u = np.random.default_rng(7).standard_normal(p.shape)
    p2, p4 = (p ** 2).sum(1), (p ** 4).sum(1)
    given = ((n * n * SOFTMAX_BACKWARD_SECOND_MOMENT.formula(p), np.full(len(p), float(n))),
             (n * n * (p4 - 2 * (p ** 5).sum(1) + p2 * p4), p2))       # E[N^2 |dp|^2 | p], E[|ds|^2 | p]
    for ds, factor, (num, den) in zip((u, p * u), sharpness_factors(n, rms), given):
        dp = p * (ds - (p * ds).sum(1, keepdims=True))
        residual = (n * n * (dp ** 2).sum(1) - num) - factor ** 2 * ((ds ** 2).sum(1) - den)
        contrast = n * n * (dp ** 2).sum(1) - factor ** 2 * (ds ** 2).sum(1)
        assert abs(contrast.mean()) <= bands.mean(residual, tests=2), (contrast.mean(), residual.std())


def test_sharpness_factors_tend_to_one_slot_each_as_the_logits_vanish():
    """At vanishing logits every weight is 1/N: both change readings are sqrt(1 - 1/N)."""
    for n in (4, 32):
        assert sharpness_factors(n, 1e-6) == pytest.approx([math.sqrt(1 - 1 / n)] * 2, rel=1e-6)


def test_a_normalised_one_hot_row_concentrates_the_softmax():
    """The refusal's ground (`sparse_logits`), on the shipped ops (`torch_ops.norm`, the softmax's own run): the RMS
    norm raises the one entry to sqrt(N), and the softmax puts all but N e^-sqrt(N) of its mass there."""
    from tensor_engine import torch_ops
    op = sparse_logits(False).producer         # the same softmax, built: the normalised graph is refused
    for half in (32, 128, 512):
        row = torch.zeros(2 * half, dtype=torch.float64)
        row[0] = 1.0
        logits = torch_ops.norm(row, (-1,), eps=0.0)
        assert logits[0] == math.sqrt(2 * half)
        p = of(op).run(op, [logits], None, None)
        assert 1 - p[0] <= (2 * half) * math.exp(-math.sqrt(2 * half))
