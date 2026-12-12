"""A softmax over an explicit feature dim (`primitives.feature_softmax`): its rules are the n-slot softmax claims read
with n the dim's size, the executed op, the order-statistic deviation of a top-k selection of
its weights (the conformance case's expected entries), and the frontend's rejection of an axis it cannot execute."""
import math
import re
from collections.abc import Callable
from fractions import Fraction as F
from typing import NamedTuple

import pytest
import torch
from torch import nn

from tensor_engine import ADAM, MUON, Graph, Mono, Sphere, core, derive_for, parameterize, ray_domain, rules, torch_ops
from tensor_engine.claims import BLOCK_SOFTMAX_DERIVATIVE, BLOCK_SOFTMAX_WEIGHTS
from tensor_engine.codegen import generate
from tensor_engine.errors import CoreUnavailableWarning, DerivationError, FrontendError
from tensor_engine.frontend import trace
from tensor_engine.primitives import of
from tensor_engine.parameterization import COEFFICIENTS, factor_branches, require_branch, require_factor_branch
from tensor_engine.primitives.delta_rule import _rounds_to_unit
from tensor_engine.primitives.feature_softmax import (sharpness_deviation)
from tensor_engine.primitives.route import MOE_BASE, moe_block
from tensor_engine.torch_model import GraphModel, Shape
from tensor_engine.objectives import CROSS_ENTROPY, MSE
from tensor_engine.rules_data import export_rules, load_rules
from tensor_engine.sde import Undetermined
from tensor_engine.solve import _growth_limits
from tensor_engine.validate import (SMALL_SIZES, compare, conformance, fired, gate)
from tests import softmax_change_audit as audit
from tests.softmax_change_audit import SETTINGS, frozen_input_router, joint_router, tied_router, with_independent_linear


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
    members = g.reshape(g.input("x", (channels,), encoding="dense"), (groups, inp), "members")
    y = g.grouped_conv(members, groups, out, inp, kernel, "W_conv")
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
], ids=["stacked", "separate", "fixed"])
def test_a_mixed_ray_is_refused_only_where_the_count_and_an_upstream_sum_grow(build, output, rates):
    graph = build()
    limits = _growth_limits(graph)
    refused = ray_domain.violations(limits, rates)
    projected = ray_domain.violations(_growth_limits(graph.along(rates)), {"t": F(1)})
    assert {limit.output for limit in refused.limits} == {limit.output for limit in projected.limits}
    if output is not None:
        assert output in {limit.output for limit in refused.limits}
    else:
        assert not limits
    assert all(ray_domain.violations(limits, {axis: F(1)}).excluded is False for axis in rates)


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


def _with_depth(graph):
    return with_independent_linear(graph, graph.dim("other_in", depth=1), graph.dims["vocab"])


@pytest.mark.parametrize("extra_axis", [False, True])
def test_the_derivation_leaves_the_whole_joint_ray_undetermined(extra_axis):
    source = joint_router(free=True)
    if extra_axis:
        _with_depth(source)
    d = derive_for(source, MUON)
    ray = audit.EMPIRICAL_RAY
    assert isinstance(d.ray_refusal(ray), Undetermined)
    assert d.exponent_at("forward", "embed", ray) == d.exponent_at("delta", "p", ray) == d.ray_refusal(ray)
    assert all(not d.ray_refusal(c.weights) for c in d.certificates)
    rendered = parameterize(d, MUON)
    table = export_rules(d, rendered, optimizer=MUON, base_sizes={"width": 32, "experts": 32, "depth": 2})
    for name in source.params:
        assert not rendered[name].refused
        assert table["parameters"][name]["entries"]["lr"]["status"] == "restricted"
    assert table["factors"]["free"]["premises"]

    graph = joint_router(free=True).along(ray)
    if extra_axis:
        _with_depth(graph)  # Graph.along freezes unnamed axes; keep a live axis beside the projection.
    projected = derive_for(graph, MUON)
    assert graph.scaling_axes == ({"t", "depth"} if extra_axis else {"t"})
    assert not projected.forward and not projected.params and not projected.certificates
    assert projected.exponent_at("forward", "p", {"t": F(1)}) == projected.outside_domain
    rendered = parameterize(projected, MUON)
    assert set(rendered) == set(graph.params)
    for rule in rendered.values():
        assert rule.refused and all(isinstance(getattr(rule, field), Undetermined) for field in COEFFICIENTS)
    table = export_rules(projected, rendered, optimizer=MUON, base_sizes={"t": 32, "depth": 2})
    loaded = load_rules(table)
    assert loaded.rules == rendered and loaded.factors == projected.factors
    branches = factor_branches(projected)
    assert isinstance(branches["free"], Undetermined)
    with pytest.raises(DerivationError, match="undetermined"):
        require_factor_branch(branches, ("free",), {"t": 2})
    with pytest.raises(DerivationError, match="outside the rule domain"):
        GraphModel(graph, projected, rendered, Shape({}, {}, {}))

    ratios = (1, 2, 4)
    name = "unrelated" if extra_axis else "embed"
    rows = (("forward", name), ("forward", "p"), ("signal", "W_logits"), ("eps", "W_logits"))
    data = {r: {row: [float(r)] * 4 for row in rows} for r in ratios}
    for axis in graph.scaling_axes:
        checks = compare(graph, projected, axis, ratios, data, rendered)
        assert {(c.quantity, c.name) for c in checks} == set(rows)
        assert all(c.undetermined == projected.outside_domain.reason and math.isnan(c.engine) for c in checks)
        assert gate(checks, SMALL_SIZES) == ([], [str(c) for c in checks])
    checks = conformance(graph, MUON, "t")
    assert checks and all(c.undetermined == projected.outside_domain.reason for c in checks)


def test_concrete_graph_model_and_loaded_rules_refuse_the_mixed_ray():
    d = derive_for(joint_router(free=True), ADAM)
    rules = parameterize(d, ADAM)
    loaded = load_rules(export_rules(d, rules, optimizer=ADAM, base_sizes={"width": 32, "experts": 32}))
    assert loaded.ray_limits == d.ray_limits and loaded.rules == rules
    admitted, excluded = {"width": 2, "experts": 1}, {"width": 2, "experts": 2}
    GraphModel(d.graph, d, rules, Shape(SETTINGS["base"], admitted, {}))
    with pytest.raises(DerivationError, match="outside the rule domain"):
        GraphModel(d.graph, d, rules, Shape(SETTINGS["base"], excluded, {}))
    for branch in (factor_branches(d), loaded.factor_branches):
        require_factor_branch(branch, ("free",), admitted)
        with pytest.raises(DerivationError, match="outside the rule domain"):
            require_factor_branch(branch, ("free",), excluded)
    require_branch(loaded.rules["W_logits"], admitted, ("lr",))
    with pytest.raises(DerivationError, match="outside the rule domain"):
        require_branch(loaded.rules["W_logits"], excluded, ("lr",))
    with pytest.raises(DerivationError, match="outside the rule domain"):
        require_branch(loaded.rules["W_logits"], admitted, ("lr",), reference=excluded)
    ray = audit.EMPIRICAL_RAY
    assert d.unsound_along(ray) == d.rules_along(ray) == d.ray_refusal(ray)
    assert d.rules_along({"width": F(1)})["mu[W_logits]"] == d.exponent_at("mu", "W_logits", {"width": F(1)})


@pytest.mark.parametrize("without_core", [False, True])
def test_signed_router_growth_survives_projection_and_export(monkeypatch, without_core):
    """The fan-in grows when width shrinks. Dropping its other row would wrongly refuse fixed experts too."""
    if without_core:
        monkeypatch.setattr(core, "_LIB", None)
    graph = joint_router(fan_width=-1)
    d = derive_for(graph, ADAM)
    rules = parameterize(d, ADAM)
    loaded = load_rules(export_rules(d, rules, optimizer=ADAM, base_sizes={"width": 32, "experts": 32}))
    assert loaded.ray_limits == d.ray_limits
    grows = {"width": F(-1), "experts": F(1)}
    fixed = {"width": F(-1)}
    assert isinstance(d.exponent_at("forward", "p", grows), Undetermined)
    assert derive_for(graph.along(grows), ADAM).outside_domain is not None
    assert d.ray_refusal(fixed) is None and derive_for(graph.along(fixed), ADAM).outside_domain is None
    for branch in (rules, loaded.rules):
        with pytest.raises(DerivationError, match="outside the rule domain"):
            require_branch(branch["W_logits"], {"width": 0.5, "experts": 2}, ("lr",))
        require_branch(branch["W_logits"], {"width": 0.5, "experts": 1}, ("lr",))


def test_without_core_a_skipped_diagonal_only_blocks_readings_mixing_its_axes(monkeypatch):
    graph = _with_depth(joint_router())
    monkeypatch.setattr(core, "_LIB", None)
    with pytest.warns(CoreUnavailableWarning):
        d = derive_for(graph, ADAM)
    assert d.ray_refusal({"width": F(1), "depth": F(1)}) is None
    assert d.face_readings.skipped_refusal({"width": F(1), "experts": F(1)}) is not None


def test_certified_face_diagnostics_do_not_enter_exported_application_rules():
    from tensor_engine.exponents import Var
    from tensor_engine.solve import FaceAtlas, FaceReadings

    graph = joint_router(-1)
    d = derive_for(graph, ADAM)
    sizes = {"width": 32, "experts": 32, "z": 2}
    ordinary = parameterize(d, ADAM)
    expected = export_rules(d, ordinary, optimizer=ADAM, base_sizes=sizes)
    var = Var("mu", "W_logits")
    atlas = FaceAtlas(("width", "z"), {var: Mono.min(Mono.of(width=1), Mono.of(z=1))})
    d.face_readings = FaceReadings((frozenset(sizes),), (atlas,), lambda rates: {var: F(1)})
    assert d.rules_along({"width": F(1), "z": F(1)})[str(var)] == 1
    assert export_rules(d, parameterize(d, ADAM), optimizer=ADAM, base_sizes=sizes) == expected
    loaded = load_rules(expected)
    equal = {"width": 2, "experts": 2, "z": 2}
    require_branch(loaded.rules["W_logits"], equal, ("lr",))
    assert loaded.rules["W_logits"].lr == ordinary["W_logits"].lr



def test_frontend_and_codegen_guard_the_build_with_loaded_rules():
    traced = trace(_Router, lambda m: (torch.randn(2, 3, m.router.in_features),), None, {"x": "BTF"},
                   axes={"width": (8, 16), "experts": (4, 8)})
    d = derive_for(traced.graph, ADAM)
    rules = parameterize(d, ADAM)
    loaded = load_rules(export_rules(d, rules, optimizer=ADAM, base_sizes=traced.bases))
    admitted, excluded = {"width": 16, "experts": 4}, {"width": 16, "experts": 8}
    traced.engine_model(admitted, loaded.rules)
    with pytest.raises(DerivationError, match="outside the rule domain"):
        traced.engine_model(excluded, loaded.rules)

    def generated(scale):
        return generate(traced, _Router(**scale), loaded.rules, scale, 0.001, 1e-8, base_betas=(0.9, 0.999),
                        reference=traced.bases, premises=loaded.premises, optimizer=ADAM)
    assert generated(admitted).groups
    with pytest.raises(DerivationError, match="outside the rule domain"):
        generated(excluded)



def test_unrelated_coefficients_and_certificates_remain_on_an_admitted_axis():
    g = joint_router()
    fan, out = g.dim("other_in", depth=1), g.dim("other_out", width=1)
    control = Graph()
    with_independent_linear(control, control.dim("other_in", depth=1), control.dim("other_out", width=1))
    with_independent_linear(g, fan, out)
    d, baseline = (derive_for(graph, ADAM) for graph in (g, control))
    actual, wanted = (parameterize(result, ADAM)["unrelated"] for result in (d, baseline))
    assert all(getattr(actual, k) == getattr(wanted, k) for k in COEFFICIENTS)
    ray = {"depth": F(1)}
    assert d.exponent_at("forward", "unrelated", ray) == baseline.exponent_at("forward", "unrelated", ray)
    assert any(c.weights == ray and "mu[unrelated]" in c.names for c in d.certificates)
    ratios = (1, 2, 4)
    data = {r: {("forward", "unrelated"): [float(r)] * 4} for r in ratios}
    assert fired(compare(d.graph, d, "depth", ratios, data), SMALL_SIZES)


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
