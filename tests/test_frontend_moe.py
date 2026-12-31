"""Top-k dispatch written with index ops (transformers' gathered-matrix experts, an argsort / index_add variant) traces
as `route` over dense member evaluations (`tensor_engine.topk_dispatch`); near misses, and an op with no known
semantics on slot rows (transformers' grouped-matmul dispatch), reject with their reason. Every trace runs the
graph-equals-model check."""
import importlib
from fractions import Fraction
from dataclasses import replace
from functools import partial

import pytest
import torch
import torch.nn.functional as F
from torch import nn

from tensor_engine import ADAM, MSE, SGD, derive_for, parameterize
from tensor_engine import finite_width, topk_dispatch
from tensor_engine.assumptions import LOSS_INVARIANT_PARAMETER
from tensor_engine.dual import DUAL
from tensor_engine.errors import FrontendError, StraddledCrossover
from tensor_engine.frontend import _Recorder, _check_graph, _record, _symbolic_trace, node_block, trace
from tensor_engine.fx_ops import Recorded
from tensor_engine.primitives.grouped import grouped_linear
from tensor_engine.primitives.route import route
from tensor_engine.param_geometry import param_geometry
from tensor_engine.primitives import of
from tensor_engine.exponents import Mono, mono_min
from tensor_engine.parameterization import factor_branches
from tensor_engine.validate import _initialised
from tensor_engine.primitives.base import SCALE
from tensor_engine.topk_dispatch import canonical_routes
from tensor_engine.torch_optim import EngineOptimizer

TOKENS = lambda m: (torch.randint(0, 32, (2, 4)),)  # noqa: E731


class _MoE(nn.Module):
    """Embedding -> sigmoid (or softmax over the members) router -> top-k -> a dispatch over (members, out, in) expert
    matrices (gated: silu(gate) * up from one stacked matrix, else gelu) -> residual -> head. ``dispatch``: a method's
    name or a function of (self, x, members, weights); ``variant`` makes one near miss, ``unflattened`` selects over
    (batch, seq, members) scores, ``grouped`` selects as DeepSeek-V3 (`select_in_groups`) among ``groups``."""

    def __init__(self, width, members=4, k=2, dispatch="batched", normalize=True, gated=True, variant=None,
                 softmax=False, groups=1, eps=1e-20):
        super().__init__()
        self.embed = nn.Embedding(32, width)
        self.router = nn.Linear(width, members, bias=False)
        self.register_buffer("bias", torch.linspace(-1, 1, members) if variant == "nonzero_bias" else
                             torch.zeros(members))
        self.register_buffer("offset", torch.zeros(width))
        self.up = nn.Parameter(torch.randn(members, (2 if gated else 1) * width, width) / width ** 0.5)
        self.down = nn.Parameter(torch.randn(members, width, width) / width ** 0.5)
        self.head = nn.Linear(width, 32, bias=False)
        self.members, self.k, self.dispatch, self.normalize, self.gated = members, k, dispatch, normalize, gated
        self.variant, self.softmax, self.groups, self.eps = variant, softmax, groups, eps

    def expert(self, h):
        if not self.gated:
            return F.gelu(h)
        gate, up = h.chunk(2, dim=-1)
        return F.silu(gate) * up

    def forward(self, tokens):
        h = self.embed(tokens)
        b, t, d = h.shape
        x = h.reshape(-1, d)
        if self.variant == "grouped":           # as transformers' DeepSeek-V3 router, in float32
            logits = F.linear(x.type(torch.float32), self.router.weight.type(torch.float32))
        else:
            logits = self.router(h if self.variant == "unflattened" else x)
        scores = torch.softmax(logits, dim=-1) if self.softmax else torch.sigmoid(logits)
        if self.variant == "biased":            # select on biased scores, weigh by the unbiased ones
            members = (scores + self.bias).detach().topk(self.k, dim=-1).indices
            weights = scores.gather(-1, members)
        elif self.variant == "nonzero_bias":
            members = torch.topk(scores + self.bias, self.k, dim=-1).indices
            weights = scores.gather(-1, members)
        elif self.variant == "detached":
            members = scores.detach().topk(self.k, dim=-1).indices
            weights = scores.gather(-1, members)
        elif self.variant == "detached_weights":    # one detached tensor ranked and gathered: a gradient-free router
            ranked = scores.detach()
            members = ranked.topk(self.k, dim=-1).indices
            weights = ranked.gather(-1, members)
        elif self.variant == "detached_values":        # the detached tensor's values as weights: gradient-free too
            weights, members = scores.detach().topk(self.k, dim=-1)
        elif self.variant == "biased_values":
            weights, members = torch.topk(scores + self.bias, self.k, dim=-1)
        elif self.variant == "grouped":
            weights, members = self.select_in_groups(scores)
        elif self.variant == "keyword_topk":
            weights, members = torch.topk(input=scores, k=self.k, dim=-1)
        else:
            weights, members = torch.topk(scores, self.k, dim=-1)
        if self.normalize:
            total = weights.sum(-1, keepdim=True)
            if self.variant == "grouped":       # in place, as transformers' DeepSeek-V3 router
                weights /= total + 1e-20
            else:
                weights = weights / (total + self.eps if self.variant == "epsilon" else total)
        if self.variant == "grouped":
            weights = weights * 2.5
        dispatch = getattr(self, self.dispatch) if isinstance(self.dispatch, str) else partial(self.dispatch, self)
        return self.head(h + dispatch(x, members, weights).reshape(b, t, d))

    def select_in_groups(self, scores):
        """transformers' DeepSeek-V3 / GLM-4-MoE router: the top-k of the biased scores within the best of ``groups``
        member groups (ranked by their top two), weighed by the unbiased scores (normalised and scaled in `forward`)."""
        biased = scores + self.bias
        size = self.members // self.groups
        group_scores = biased.view(-1, self.groups, size).topk(2, dim=-1)[0].sum(dim=-1)
        chosen = torch.topk(group_scores, k=1, dim=-1, sorted=False)[1]
        group_mask = torch.zeros_like(group_scores)
        group_mask.scatter_(1, chosen, 1)
        allowed = group_mask.unsqueeze(-1).expand(-1, self.groups, size).reshape(-1, self.members)
        fill = 0.0 if self.dispatch == "scattered" else float("-inf")        # a mask false everywhere fills nothing
        members = torch.topk(biased.masked_fill(~allowed.bool(), fill), k=self.k, dim=-1, sorted=False)[1]
        return scores.gather(1, members), members

    def evaluate(self, ids, rows):
        """Each slot's member MLP: its matrices gathered by member id, applied by bmm."""
        h = self.expert(torch.bmm(self.up[ids], rows.unsqueeze(-1)).squeeze(-1))
        return torch.bmm(self.down[ids], h.unsqueeze(-1)).squeeze(-1)

    def grouped(self, x, members, weights):
        """transformers' grouped_mm dispatch: rows sorted by member, member segments from the sorted ids' histogram,
        a grouped matmul per projection, the weighted rows unsorted by the inverse permutation, summed per token."""
        k, d = members.shape[-1], x.shape[-1]
        ids, order = torch.sort(members.reshape(-1))
        rows = x[order // k]
        counts = torch.histc(ids.float(), bins=self.members, min=0, max=self.members - 1)
        offsets = torch.cumsum(counts, dim=0, dtype=torch.int32)
        grouped_mm = torch.ops.transformers.grouped_mm_fallback
        h = self.expert(grouped_mm(rows, self.up.transpose(-2, -1), offs=offsets))
        y = grouped_mm(h, self.down.transpose(-2, -1), offs=offsets) * weights.reshape(-1)[order].unsqueeze(-1)
        inverse = torch.empty_like(order)
        inverse[order] = torch.arange(order.size(0))
        return y[inverse].view(-1, k, d).sum(1)

    def batched(self, x, members, weights):
        """transformers' batched_mm dispatch: each token repeated k times, its members' matrices gathered, bmm."""
        k, d = members.shape[-1], x.shape[-1]
        ids = members.reshape(-1)
        y = self.evaluate(ids, x.repeat_interleave(k, dim=0)) * weights.reshape(-1).unsqueeze(-1)
        return y.view(-1, k, d).sum(1)

    def scattered(self, x, members, weights):
        """Slots ordered by member (argsort), gathered member matrices, each row added into its token's by index_add."""
        k, d = members.shape[-1], x.shape[-1]
        ids = members.reshape(-1)
        order = ids.argsort()
        tokens = order // (k + 1 if self.variant == "stride" else k)
        rows = x[tokens]
        if self.variant == "capacity":         # drops the last slot in member order
            rows = rows * (torch.arange(order.size(0)) < order.size(0) - 1).unsqueeze(-1)
        y = self.evaluate(ids[order], rows) * weights.reshape(-1)[order].unsqueeze(-1)
        if self.variant == "unsorted":
            return y.view(-1, k, d).sum(1)
        added = ids.argsort(stable=True) // k if self.variant == "misordered" else tokens   # another sort's order
        return torch.zeros_like(x).index_add_(0, added, y)


def _trace(**options):
    return trace(lambda width: _MoE(width, **options), TOKENS, (8, 16), {"tokens": "BT"})


CASES = [("batched", 2, True, True), ("batched", 1, False, False), ("scattered", 2, False, True),
         ("scattered", 1, True, False)]


@pytest.mark.parametrize("dispatch, k, normalize, gated", CASES)
def test_topk_dispatch_traces_as_a_route_over_grouped_members(dispatch, k, normalize, gated):
    traced = _trace(dispatch=dispatch, k=k, normalize=normalize, gated=gated)
    ops = traced.graph.ops
    (routed,) = [op for op in ops if op.kind == "route"]
    grouped = [op for op in ops if op.kind == "grouped"]
    assert [op.param.name for op in grouped] == ["up", "down"]
    assert [op.attrs["batched"] for op in grouped] == [False, True]
    assert routed.attrs["normalize"] is normalize and routed.attrs["top_dim"].base_size == k
    assert routed.inputs[0].producer.kind == "act" and routed.inputs[1] is grouped[1].output
    assert any(op.kind == "mul" for op in ops) is gated
    d = derive_for(traced.graph, ADAM)
    rules = parameterize(d, ADAM)
    assert set(rules) == set(traced.graph.params) == {"embed.weight", "router.weight", "up", "down", "head.weight"}
    # top-1 renormalised over the selection (the experts' gating aside): the weight s / s is 1, so the router gets no
    # gradient and is not stepped (`Derivation.unstepped`)
    dead = normalize and k == 1
    assert (rules["router.weight"].lr is None) is dead and rules["router.weight"].init_std is not None
    assert (d.unstepped.get("router.weight", ())[:1] == (LOSS_INVARIANT_PARAMETER,)) is dead


class _Stacked(nn.Module):
    def __init__(self):
        super().__init__()
        self.blocks = nn.ModuleList([_MoE(8)])

    def forward(self, tokens):
        return self.blocks[0](tokens)


def test_the_route_rewrite_keeps_its_nodes_in_their_block():
    """The route and grouped members replacing a dispatch keep its module path (structural positions agree across
    depths; ViT-MoE conformance once located a grouped member at another block's node)."""
    x = TOKENS(None)
    gm = _symbolic_trace(_Stacked(), x)
    canonical_routes(gm, Recorded(_record(gm, x)))
    rewritten = [n for n in gm.graph.nodes if n.target in (route, grouped_linear)]
    assert all(node_block(n, {"blocks": frozenset()}) == ("blocks", "0") for n in rewritten) and rewritten


@pytest.mark.parametrize("dispatch, normalize", [("batched", True), ("scattered", False)])
def test_softmax_router_dispatch_traces_as_a_route(dispatch, normalize):
    """A router softmax over the members (Mixtral renormalises the selected, Qwen3-MoE keeps them raw)."""
    traced = _trace(dispatch=dispatch, normalize=normalize, softmax=True)
    (routed,) = [op for op in traced.graph.ops if op.kind == "route"]
    assert routed.inputs[0].producer.kind == "feature_softmax"
    assert routed.attrs["normalize"] is normalize and routed.attrs["top_dim"].base_size == 2
    assert set(parameterize(derive_for(traced.graph, ADAM), ADAM)) == set(traced.graph.params) == \
        {"embed.weight", "router.weight", "up", "down", "head.weight"}


def test_dual_steps_each_traced_member_by_its_own_gradient():
    """DUAL on a traced dispatch: the members' stacked matrices are read per member (`grouped`), so each gets the
    spectral norm, the derivation leaves no tensor lazy, and the shipped path steps each member by its own gradient's
    step (a joint step over the stack would mix them)."""
    traced = _trace(dispatch="scattered", normalize=False, softmax=True)
    still = DUAL.with_settings(momentum=0.0)       # one momentum-free step, derived for as run
    d = derive_for(traced.graph, still)
    assert d.lazy() == {}
    rules = parameterize(d, still)
    torch.manual_seed(0)
    model = _MoE(16, dispatch="scattered", normalize=False, softmax=True).double()
    groups = {g["name"]: g for g in traced.param_groups(model, rules, {"width": 16}, 1e-3, 1e-12, optimizer=still,
                                                        base_betas=(0.9, 0.99), reference=traced.bases)}
    model(torch.randint(0, 32, (4, 16))).square().mean().backward()       # 128 slots: every member selected
    for name in ("up", "down"):
        assert param_geometry(traced.graph)[name].norm.kind == "spectral"
        group = groups[name]
        (p,) = group["params"]
        before, grad = p.detach().clone(), p.grad.clone()
        EngineOptimizer([group]).step()
        for member, g in zip((before - p.detach()) / group["lr"], grad):
            assert g.abs().sum() > 0
            torch.testing.assert_close(member, group["transform"].direction(g, group["eps"]))


@pytest.mark.corpus
def test_grouped_matmul_dispatch_rejects_at_an_op_of_unknown_semantics():
    """transformers' default dispatch: member segments from a histogram for a library grouped matmul, an op whose
    semantics on slot rows the index algebra does not know (nor could the graph check run it: torch's grouped_mm has
    no float64 kernel, transformers' fallback no double backward)."""
    importlib.import_module("transformers.integrations.moe")      # registers its grouped_mm op
    with pytest.raises(FrontendError) as error:
        _trace(dispatch="grouped")
    assert str(error.value) == "counts: top-k dispatch from topk: histc of the member ids has no known semantics in " \
                               "the index algebra"


def test_routed_members_get_their_exposure_along_the_member_count():
    traced = trace(lambda width, members: _MoE(width, members), TOKENS, None, {"tokens": "BT"},
                   axes={"width": (8, 16), "members": (4, 8)})
    rules = parameterize(derive_for(traced.graph, ADAM), ADAM)
    assert rules["down"].eps.get("members") == rules["up"].eps.get("members") == -0.5    # exposure k / N


def test_an_init_envelope_executes_the_branch_its_crossed_fans_decide():
    """k = N / 2: the router's init is its crossed-fan bound min(k^1/2 n^-1, n^-1/2) (`finite_width.crossovers`). At
    the base (n = 8 > k = 2) and 8x the width init_ executes its readout branch and states the unit constants that
    place the meeting n = k, which conformance records; at 8x the members (k = 16 > n) the builds straddle it: refused."""
    traced = trace(lambda width, members: _MoE(width, members, k=members // 2), TOKENS, None, {"tokens": "BT"},
                   axes={"width": (8, 16), "members": (4, 8)})
    d = derive_for(traced.graph, ADAM)
    rules = parameterize(d, ADAM)
    readout = Mono.of(members=Fraction(1, 2), width=-1)
    assert rules["router.weight"].init_std == mono_min([readout, Mono.of(width=Fraction(-1, 2))])
    assert rules["router.weight"].crossovers == (("init_std", finite_width.CROSSED_FANS),)

    def init(width, members):
        model, scale, branches = _MoE(width, members, k=members // 2), {"width": width, "members": members}, {}
        traced.set_multipliers(d.factors, scale, factor_branches(d))
        traced.apply_multipliers(model, rules, scale, d.factors, branches=factor_branches(d))
        plan = {name: value for name, _, value in traced.init_plan(model, rules, scale, branches=branches)}
        return plan["router.weight"], branches, traced.init_(model, rules, scale)
    base, unbranched, _ = init(8, 4)
    wide, branches, told = init(64, 4)
    assert not unbranched and branches["router.weight"].value == readout and wide / base == pytest.approx(1 / 8)
    assert [s.at for s in told if s.name == finite_width.CROSSED_FAN_CONSTANTS.name] == [("router.weight",)]
    branched = {}       # conformance records it, so its rows state the premise (`validate._premised_row`)
    _initialised(_MoE(64, 4, k=2), TOKENS, traced, d, rules, {"width": 64, "members": 4}, "cpu", "gaussian",
                 branched=branched)
    assert branched == {("router.weight", "init_std"): branches["router.weight"]}
    with pytest.raises(StraddledCrossover, match="straddle its crossed fans crossover"):
        init(8, 32)


def _transformers_block(has_bias=False, is_transposed=False):
    """A `_MoE` whose dispatch is transformers' batched_mm experts forward on an experts module with the attributes
    it reads (``is_transposed``: matrices stored (members, in, out))."""
    moe = importlib.import_module("transformers.integrations.moe")

    class Experts(nn.Module):
        def __init__(self, width, members):
            super().__init__()
            self.num_experts, self.has_gate, self.has_bias, self.is_transposed = members, True, has_bias, is_transposed
            self.has_post_expert_norm, self._is_expert_parallel, self.act_fn = False, False, F.silu
            shapes = [(2 * width, width), (width, width)]
            self.gate_up_proj, self.down_proj = (nn.Parameter(torch.randn(
                members, *(shape[::-1] if is_transposed else shape)) / width ** 0.5) for shape in shapes)
            if has_bias:
                self.gate_up_proj_bias = nn.Parameter(torch.randn(members, 2 * width))
                self.down_proj_bias = nn.Parameter(torch.randn(members, width))

        def _apply_gate(self, h):
            return moe._default_apply_gate(self, h)

    class Block(_MoE):
        def __init__(self, width, **options):
            super().__init__(width, dispatch="transformers", **options)
            self.experts = Experts(width, self.members)

        def transformers(self, x, members, weights):
            return moe.batched_mm_experts_forward(self.experts, x, members, weights)

    return Block


@pytest.mark.corpus
@pytest.mark.parametrize("normalize, softmax", [(True, False), (False, False), (True, True), (False, True)])
def test_transformers_batched_mm_dispatch_traces(normalize, softmax):
    """transformers' batched_mm dispatch behind a sigmoid or softmax router, weights renormalised (Mixtral) or raw
    (Qwen3-MoE): one route of the router's scores over the top-2 members."""
    block = _transformers_block()
    traced = trace(lambda width: block(width, normalize=normalize, softmax=softmax), TOKENS, (8, 16),
                   {"tokens": "BT"})
    (routed,) = [op for op in traced.graph.ops if op.kind == "route"]
    assert routed.attrs["top_dim"].base_size == 2 and routed.attrs["normalize"] is normalize
    assert routed.attrs["base_scale"] == 1.0
    assert routed.inputs[0].producer.kind == ("feature_softmax" if softmax else "act")
    assert [op.param.name for op in traced.graph.ops if op.kind == "grouped"] == \
        ["experts.gate_up_proj", "experts.down_proj"]
    rules = parameterize(derive_for(traced.graph, ADAM), ADAM)
    assert set(rules) == set(traced.graph.params) == {"embed.weight", "router.weight", "experts.gate_up_proj",
                                                      "experts.down_proj", "head.weight"}


@pytest.mark.parametrize("flags, message", [
    ({"has_bias": True}, "getitem_6: top-k dispatch from topk: a tensor gathered by member is not a (members, out, "
                         "in) parameter (per-member biases and computed member tensors have no grouped rule)"),
    ({"is_transposed": True}, "unsqueeze: top-k dispatch from topk: gathered member matrices applied to the rows from "
                              "the right (rows @ matrix): the experts are stored (members, in, out) (transformers' "
                              "is_transposed), which has no grouped rule"),
])
@pytest.mark.corpus
def test_transformers_experts_layouts_without_a_grouped_rule_reject(flags, message):
    block = _transformers_block(**flags)
    with pytest.raises(FrontendError) as error:
        trace(block, TOKENS, (8, 16), {"tokens": "BT"})
    assert str(error.value) == message


@pytest.mark.parametrize("variant, dispatch, message", [
    ("biased_values", "batched", "getitem_3: top-k dispatch from topk: the top-k values of scores plus a selection "
                                 "bias weigh the members (route weighs them by the scores)"),
    ("stride", "scattered", "floordiv: top-k dispatch from topk: only slot indices floor-divided by k = 2 are tokens"),
    ("unsorted", "scattered", "view: top-k dispatch from topk: slot rows in a permuted order reshaped to (tokens, k): "
                              "a missing inverse permutation"),
    ("capacity", "scattered", "mul: top-k dispatch from topk: mul broadcasts a tensor over the slot rows"),
    ("misordered", "scattered", "index_add_: top-k dispatch from topk: rows added at the tokens of another slot "
                                "order"),
])
def test_near_miss_dispatch_rejects(variant, dispatch, message):
    with pytest.raises(FrontendError) as error:
        _trace(dispatch=dispatch, variant=variant)
    assert str(error.value) == message


class _Routed(_MoE):
    """`_MoE`'s grouped selection (one group) written as the `route` call it computes, every member evaluated
    densely."""

    def forward(self, tokens):
        h = self.embed(tokens)
        b, t, d = h.shape
        x = h.reshape(-1, d)
        values = grouped_linear(x=self.expert(grouped_linear(x=x, weight=self.up)), weight=self.down, batched=True)
        scores = torch.sigmoid(F.linear(x.type(torch.float32), self.router.weight.type(torch.float32)))
        routed = route(scores=scores, values=values, k=self.k, scale=2.5, bias=self.selection_bias(), eps=1e-20)
        return self.head(h + routed.reshape(b, t, d))

    def selection_bias(self):
        return self.bias


def _structure(graph):
    """Each tensor's structural key: its op's kind, parameter, activation and slice, and its inputs' keys (the graph's
    own inputs by name). Unique per tensor, so two writings' tensors match one to one."""
    keys = {}
    for op in graph.ops:
        key = (op.kind, op.param and op.param.name, op.attrs.get("fn"), repr(op.attrs.get("select")),
               tuple(keys.get(x.name, x.name) for x in op.inputs))
        keys[op.output.name] = key
    assert len(set(keys.values())) == len(keys)
    return keys


def _derived(traced):
    """The traced graph's ops (kind, parameter; a route's attributes; in any order), its Adam rules, its stated
    assumptions by family, and its premises per member (family, structural keys of the tensors it is stated at):
    per-op premises name the trace's auto-numbered tensors (098d340925)."""
    d = derive_for(traced.graph, ADAM)
    ops = sorted((op.kind, op.param and op.param.name, op.kind == "route" and tuple(
        op.attrs[k] for k in ("normalize", "eps", "selection_bias", "base_scale", "top"))) for op in traced.graph.ops)
    rules = {name: (r.init_std, r.lr, r.eps) for name, r in parameterize(d, ADAM).items()}
    keys = _structure(traced.graph)
    members = {(s.family or s.name, tuple(sorted(repr(keys.get(t, t)) for t in s.at)) if s.family else ())
               for s in d.stated}
    return ops, rules, {s.family or s.name for s in d.stated}, members


@pytest.fixture(scope="module")
def explicit_route():
    return _derived(trace(_Routed, TOKENS, (8, 16), {"tokens": "BT"}))


@pytest.mark.parametrize("dispatch", ["batched", "scattered"])
def test_selection_within_one_group_derives_as_the_route_it_computes(dispatch, explicit_route):
    """`_MoE.select_in_groups` over one group derives as the `route` call `_Routed` writes."""
    traced = _trace(dispatch=dispatch, variant="grouped")
    derived = _derived(traced)
    assert derived == explicit_route
    (routed,) = [attrs for kind, _, attrs in derived[0] if kind == "route"]
    assert routed[:4] == (True, 1e-20, True, 2.5)          # normalised, eps, selection bias, scale
    assert {"selection bias", "normaliser eps"} <= derived[2]


def _renormalised(self, x, members, weights):
    """The batched dispatch of weights normalised once more, over an eps of 0.25."""
    return self.batched(x, members, weights / (weights.sum(-1, keepdim=True) + 0.25))


@pytest.mark.parametrize("eps, k, again, expected", [
    (0.5, 2, False, (0.5, 1.0)), (0.5, 1, False, (0.5, 1.0)),
    # w = s / (S + 0.5) over its sum plus 0.25 is 0.8 s / (S + 0.1)
    (0.5, 2, True, (0.1, 0.8))])
def test_routing_weights_over_eps_plus_their_sum_trace_with_that_eps(eps, k, again, expected):
    """The graph executes the eps (0.5 moves every weight; one selected member's is s / (s + eps), not 1) and no rule
    reads the eps-free identities: the scores keep no scale invariance, the centred change is not stated."""
    traced = _trace(variant="epsilon", eps=eps, k=k, dispatch=_renormalised if again else "batched")
    (routed,) = [op for op in traced.graph.ops if op.kind == "route"]
    assert routed.attrs["normalize"]
    assert (routed.attrs["eps"], routed.attrs["base_scale"]) == pytest.approx(expected)
    scale = frozenset({SCALE})
    assert of(routed).invariance(routed, scale, None) == [frozenset(), scale]
    stated = _derived(traced)[2]
    assert "normaliser eps" in stated and "selected-mean centering" not in stated


@pytest.mark.parametrize("factor", [0.0, -2.0])
def test_routing_weights_scaled_by_zero_or_a_negative_before_their_normaliser_with_eps_reject(factor):
    def zeroed(self, x, members, weights):
        scaled = weights * factor
        return self.batched(x, members, scaled / (scaled.sum(-1, keepdim=True) + 1e-20))
    with pytest.raises(FrontendError) as error:
        _trace(dispatch=zeroed, normalize=False)
    assert str(error.value) == "truediv: top-k dispatch from topk: routing weights scaled by zero, or by a negative " \
                               "constant under an eps, before their normaliser"


MASKED = ("a selection restricted to the members a mask allows has no route rule; a mask is read as allowing every "
          "member only where it is a top-k of literal k over an axis of that fixed extent, scattered into zeros (e.g. "
          "a group-limited top-k over every group)")


def test_selection_among_fewer_groups_than_there_are_rejects():
    with pytest.raises(FrontendError) as error:
        _trace(variant="grouped", groups=2)
    assert str(error.value) == f"masked_fill: top-k dispatch from topk_2: {MASKED}"


def _check(traced, model, inputs):
    """The graph-equals-model check of ``traced`` against ``model`` at ``inputs``."""
    gm = _symbolic_trace(model, inputs)
    recorder = _Recorder(gm)
    with torch.no_grad():
        recorder.run(*inputs)
    _check_graph(traced, model, inputs, gm, recorder.values)


def test_a_mask_over_one_fixed_group_stays_empty_at_another_input_length():
    _check(_trace(variant="grouped"), _MoE(8, variant="grouped"), (torch.randint(0, 32, (3, 9)),))


class _GroupMask(_MoE):
    """`_MoE`'s grouped selection whose group mask is written as ``mask`` says: ``int`` scatters 0.5 into integer zeros,
    ``cast`` casts the scattered 0.5 to an integer (both all zero, so every member is masked), ``grows`` has one group
    per 8 of width (one at the base build only), ``length`` one per 8 tokens (one at the traced 8 tokens only)."""

    def __init__(self, width, mask):
        super().__init__(width, members=4, k=1, variant="grouped", groups=width // 8 if mask == "grows" else 1)
        self.mask = mask

    def select_in_groups(self, scores):
        biased = scores + self.bias
        groups = scores.shape[0] // 8 if self.mask == "length" else self.groups
        size = self.members // groups
        chosen = torch.topk(biased.view(-1, groups, size).amax(-1), k=1, dim=-1)[1]
        group_mask = torch.zeros_like(chosen if self.mask == "int" else biased[:, :groups])
        group_mask.scatter_(1, chosen, 0.5 if self.mask in ("int", "cast") else 1.0)
        if self.mask == "cast":
            group_mask = group_mask.to(torch.long)
        allowed = group_mask.unsqueeze(-1).expand(-1, groups, size).reshape(-1, self.members)
        members = torch.topk(biased.masked_fill(~allowed.bool(), float("-inf")), k=self.k, dim=-1)[1]
        return scores.gather(1, members), members


@pytest.mark.parametrize("mask", ["int", "cast", "grows", "length"])
def test_group_mask_not_empty_at_every_build_and_input_shape_rejects(mask):
    """A mask is dropped only where each build's recorded mask is false everywhere and its group count is fixed: a
    constant the target's dtype or a cast zeroes, one group at the base build only, or one group at the traced input
    length only (two at twice the tokens, half the members masked), restricts the selection."""
    with pytest.raises(FrontendError) as error:
        trace(lambda width: _GroupMask(width, mask), TOKENS, (8, 16), {"tokens": "BT"})
    assert str(error.value) == f"masked_fill: top-k dispatch from topk_1: {MASKED}"


class _ParameterBias(_MoE):
    """`_MoE`'s biased selection with a zero-initialised trainable selection bias."""

    def __init__(self, width):
        super().__init__(width, variant="biased")
        del self.bias
        self.bias = nn.Parameter(torch.zeros(self.members))


def test_selection_bias_parameter_rejects():
    with pytest.raises(FrontendError) as error:
        trace(_ParameterBias, TOKENS, (8, 16), {"tokens": "BT"})
    assert str(error.value) == "add: top-k dispatch from topk: a selection bias that is a module parameter: the " \
                               "route's bias is a buffer it loads and never trains"


@pytest.mark.parametrize("variant", ["biased", "nonzero_bias"])
def test_a_selection_bias_buffer_is_loaded_from_each_target(variant):
    """The route names the bias buffer, stated; the graph executes the target's own values: a target whose bias moves
    the selection (its output differs from the zero-bias one) passes the check against the trace."""
    traced = _trace(variant=variant)
    (routed,) = [op for op in traced.graph.ops if op.kind == "route"]
    assert routed.attrs["selection_bias"] and routed.attrs["buffer"] == "bias"
    assert "selection bias" in _derived(traced)[2]
    target, tokens = _MoE(8, variant="biased"), TOKENS(None)
    unbiased = target(*tokens)
    target.bias.copy_(torch.tensor([4.0, 0.0, 0.0, -4.0]))
    assert not torch.allclose(target(*tokens), unbiased)
    _check(traced, target, tokens)


class _BroadcastBias(_MoE):
    """Scores over (batch, seq, members) selected on a (1, 1, members) buffer bias."""

    def __init__(self, width):
        super().__init__(width)
        self.bias = torch.linspace(-1, 1, self.members).view(1, 1, -1)

    def forward(self, tokens):
        h = self.embed(tokens)
        b, t, d = h.shape
        scores = torch.sigmoid(self.router(h))
        members = torch.topk(scores + self.bias, self.k, dim=-1).indices
        weights = scores.gather(-1, members)
        routed = self.batched(h.reshape(-1, d), members, weights / weights.sum(-1, keepdim=True))
        return self.head(h + routed.reshape(b, t, d))


def test_a_selection_bias_broadcast_over_unflattened_scores_traces():
    (routed,) = [op for op in trace(_BroadcastBias, TOKENS, (8, 16), {"tokens": "BT"}).graph.ops if op.kind == "route"]
    assert routed.attrs["buffer"] == "bias"


class _ComputedBias(_Routed):
    """`_Routed` with a bias computed in the forward."""

    def selection_bias(self):
        return self.offset[:self.members] * 2.0


class _TokenBias(_Routed):
    """`_Routed` with a buffer bias of a value per token and member."""

    def __init__(self, width):
        super().__init__(width)
        self.bias = torch.zeros(8, self.members)


@pytest.mark.parametrize("module", [_ComputedBias, _TokenBias])
def test_a_route_bias_that_is_no_module_buffer_of_the_members_rejects(module):
    with pytest.raises(FrontendError) as error:
        trace(module, TOKENS, (8, 16), {"tokens": "BT"})
    assert str(error.value) == "route: route's selection bias must be a module buffer of one value per member " \
                               "(read through casts and reshapes), which the graph loads from each target"


class _Selection(nn.Module):
    """A top-k with the given arguments over (tokens, members) router scores, its values summed into the output."""

    def __init__(self, width, **topk):
        super().__init__()
        self.embed = nn.Embedding(32, width)
        self.router = nn.Linear(width, 8, bias=False)
        self.head = nn.Linear(width, 32, bias=False)
        self.topk = topk

    def forward(self, tokens):
        h = self.embed(tokens)
        values, _ = torch.topk(torch.sigmoid(self.router(h.reshape(-1, h.shape[-1]))), 2, **self.topk)
        return self.head(h) + values.sum()


@pytest.mark.parametrize("topk", [{"largest": False}, {"dim": 0}, {"dim": -2}])
def test_selection_other_than_the_largest_over_the_members_rejects(topk):
    """A selection over the tokens (the router's other axis) whose values route nothing is no dispatch and no expert
    choice; the smallest members are no dispatch."""
    with pytest.raises(FrontendError) as error:
        trace(lambda width: _Selection(width, **topk), TOKENS, (8, 16), {"tokens": "BT"})
    assert str(error.value) == ("topk: a dispatch selects the largest scores over their last axis (the members)"
                                if "largest" in topk else f"topk: {topk_dispatch.NOT_ROUTING}")


def test_selection_over_unflattened_scores_traces():
    """Scores of shape (batch, seq, members): the route reads them flattened to one row per token."""
    traced = _trace(variant="unflattened")
    (routed,) = [op for op in traced.graph.ops if op.kind == "route"]
    assert routed.attrs["top_dim"].base_size == 2 and routed.attrs["normalize"] is True
    assert set(parameterize(derive_for(traced.graph, ADAM), ADAM)) == set(traced.graph.params)


@pytest.mark.parametrize("normalize", [True, False])
def test_routing_weights_divided_by_a_constant_trace_as_a_scale(normalize):
    traced = _trace(normalize=normalize, dispatch=lambda self, x, members, weights: _batched(
        self, x, members, weights / 4.0))
    (routed,) = [op for op in traced.graph.ops if op.kind == "route"]
    assert routed.attrs["base_scale"] == 0.25 and routed.attrs["normalize"] is normalize


def _keywords(moe, x, members, weights):
    """The scattered dispatch with every argument passed by keyword that torch allows."""
    k = members.shape[-1]
    ids = torch.reshape(input=members, shape=(-1,))
    order = torch.argsort(input=ids)
    tokens = torch.div(input=order, other=k, rounding_mode="floor")
    sorted_ids = torch.index_select(input=ids, dim=0, index=order)
    up = torch.index_select(input=moe.up, dim=0, index=sorted_ids)
    down = torch.index_select(input=moe.down, dim=0, index=sorted_ids)
    rows = torch.index_select(input=x, dim=0, index=tokens).unsqueeze(dim=-1)
    h = moe.expert(torch.bmm(input=up, mat2=rows).squeeze(dim=-1))
    h = F.rms_norm(input=h, normalized_shape=(x.shape[-1],))
    y = torch.bmm(input=down, mat2=h.unsqueeze(dim=-1)).squeeze(dim=-1)
    scaled = torch.mul(input=weights, other=0.5)
    ordered = torch.index_select(input=torch.reshape(input=scaled, shape=(-1,)), dim=0, index=order)
    y = torch.mul(input=y, other=ordered.unsqueeze(dim=-1))
    return torch.zeros_like(x).index_add_(dim=0, index=tokens, source=y)


def test_dispatch_written_with_keyword_arguments_traces():
    """Every op of the region read by keyword (input=, index=, source=, other=) is the same dispatch as by position."""
    traced = _trace(dispatch=_keywords, normalize=False)
    (routed,) = [op for op in traced.graph.ops if op.kind == "route"]
    assert routed.attrs["base_scale"] == 0.5 and routed.attrs["top_dim"].base_size == 2
    assert [op.param.name for op in traced.graph.ops if op.kind == "grouped"] == ["up", "down"]
    assert any(op.kind == "norm" for op in traced.graph.ops)


@pytest.mark.parametrize("dispatch", ["batched", "scattered"])
def test_selection_written_with_keyword_arguments_traces(dispatch):
    """``torch.topk(input=scores, k=2)``: the selected tensor is read by keyword like any other argument."""
    traced = _trace(dispatch=dispatch, variant="keyword_topk")
    (routed,) = [op for op in traced.graph.ops if op.kind == "route"]
    assert routed.attrs["top_dim"].base_size == 2


def test_routing_weights_divided_by_zero_reject():
    dispatch = lambda self, x, members, weights: _batched(self, x, members, weights / 0)  # noqa: E731
    with pytest.raises(FrontendError) as error:
        _trace(dispatch=dispatch)
    assert str(error.value) == "truediv_1: top-k dispatch from topk: a division of the routing weights by zero"


@pytest.mark.parametrize("variant, k, trains", [("detached", 4, True), ("detached_weights", 2, False),
                                               ("detached_values", 2, False)])
def test_a_detach_read_only_to_rank_leaves_the_router_trained(variant, k, trains):
    """Indices carry no gradient, so ``scores.detach().topk(k).indices`` then ``scores.gather`` (here every member) is
    the route of the scores; weights gathered from the detached tensor itself are not."""
    traced = _trace(variant=variant, k=k)
    (routed,) = [op for op in traced.graph.ops if op.kind == "route"]
    assert routed.attrs["top_dim"].base_size == k
    rules = parameterize(derive_for(traced.graph, ADAM), ADAM)
    assert set(rules) == set(traced.graph.params) and (rules["router.weight"].lr is not None) is trains


class _SharedExpert(_MoE):
    """A dense expert (``shared``) every token passes through, added to the routed output."""

    def __init__(self, width):
        super().__init__(width, dispatch=lambda self, x, members, weights: _batched(self, x, members, weights)
                         + self.shared(F.gelu(x)))
        self.shared = nn.Linear(width, width, bias=False)


def test_shared_dense_expert_beside_the_routed_ones_traces():
    traced = trace(_SharedExpert, TOKENS, (8, 16), {"tokens": "BT"})
    assert [op.kind for op in traced.graph.ops].count("route") == 1
    assert set(parameterize(derive_for(traced.graph, ADAM), ADAM)) == set(traced.graph.params) == \
        {"embed.weight", "router.weight", "up", "down", "shared.weight", "head.weight"}


def test_a_cast_to_the_dtype_of_a_dispatch_value_rejects():
    def dispatch(moe, x, members, weights):
        k, d = members.shape[-1], x.shape[-1]
        y = moe.evaluate(members.reshape(-1), x.repeat_interleave(k, dim=0)) * weights.reshape(-1).unsqueeze(-1)
        return y.view(-1, k, d).sum(1).type_as(weights)

    with pytest.raises(FrontendError) as error:
        _trace(dispatch=dispatch)
    assert str(error.value) == "type_as: top-k dispatch from topk: type_as reads a value of the dispatch only as its " \
                               "argument (its dtype or device), which the rewrite does not track"


def sort(ids):
    """The user's own function, named like torch's."""
    return torch.sort(ids)


torch.fx.wrap("sort")


def test_a_wrapped_user_function_named_sort_is_not_read_as_torch_sort():
    def dispatch(moe, x, members, weights):
        k = members.shape[-1]
        ids = members.reshape(-1)
        order = sort(ids)[1]
        tokens = order // k
        y = moe.evaluate(ids[order], x[tokens]) * weights.reshape(-1)[order].unsqueeze(-1)
        return torch.zeros_like(x).index_add_(0, tokens, y)

    with pytest.raises(FrontendError) as error:
        _trace(dispatch=dispatch)
    assert str(error.value) == "sort: top-k dispatch from topk: tests.test_frontend_moe.sort of the member ids has " \
                               "no known semantics in the index algebra"


def test_graph_check_rejects_a_wrong_rewrite(monkeypatch):
    """A rewrite that drops the weights' normalisation builds a different function: the check executes it."""
    transfer = topk_dispatch._Region.weight_op

    def unnormalised(self, node, key, source):
        value = transfer(self, node, key, source)
        return replace(value, quantity=topk_dispatch.Weight()) if value.quantity == topk_dispatch.Weight(True) \
            else value
    monkeypatch.setattr(topk_dispatch._Region, "weight_op", unnormalised)
    with pytest.raises(FrontendError, match="graph check output differs"):
        _trace()


def _batched(self, x, members, weights, rows=None, ids=None, sink=None):
    """The batched dispatch with its parts replaceable: the rows, the member ids, the weighted rows' sum."""
    k, d = self.k, x.shape[-1]
    ids = members.reshape(-1) if ids is None else ids
    rows = x.repeat_interleave(k, dim=0) if rows is None else rows
    y = self.evaluate(ids, rows) * weights.reshape(-1).unsqueeze(-1)
    return y.view(-1, k, d).sum(1) if sink is None else sink(y)


def _scatter_at_members(self, x, members, weights):
    ids = members.reshape(-1)
    inverse = torch.zeros_like(ids)
    inverse[ids] = torch.arange(ids.size(0))               # a permutation only when the ids are
    return _batched(self, x, members, weights, rows=x.repeat_interleave(self.k, dim=0)[inverse], ids=ids[inverse])


def _offset_target(self, x, members, weights):
    ids = members.reshape(-1)
    order = ids.argsort()
    tokens = order // self.k
    y = self.evaluate(ids[order], x[tokens]) * weights.reshape(-1)[order].unsqueeze(-1)
    out = torch.zeros_like(x)
    out.add_(self.offset)
    return out.index_add(0, tokens, y)


def _rows_as_weight(self, x, members, weights):
    h = self.evaluate(members.reshape(-1), x.repeat_interleave(self.k, dim=0))
    g = F.linear(h, h) * weights.reshape(-1).unsqueeze(-1)    # (slots, slots): mixes slots
    return g.view(-1, self.k, g.shape[-1]).sum(1)[:, :x.shape[-1]]


def _over_slots(op):
    """``op`` on each token's (k, d) rows before their weighting."""
    def dispatch(self, x, members, weights):
        h = self.evaluate(members.reshape(-1), x.repeat_interleave(self.k, dim=0)).view(-1, self.k, x.shape[-1])
        return (op(h) * weights.unsqueeze(-1)).sum(1)
    return dispatch


def _ranks_mixed(self, x, members, weights):
    h = self.evaluate(members.reshape(-1), x.repeat_interleave(self.k, dim=0))
    h = (h + h.unsqueeze(-2)).mean(-2)                  # (slots, slots, d): mixes slots
    return (h * weights.reshape(-1).unsqueeze(-1)).view(-1, self.k, x.shape[-1]).sum(1)


def _descending(self, x, members, weights):
    ids = members.reshape(-1)
    order = ids.argsort(descending=True)
    y = self.evaluate(ids[order], x[order // self.k]) * weights.reshape(-1)[order].unsqueeze(-1)
    return torch.zeros_like(x).index_add_(0, order // self.k, y)


def _cloned_target(self, x, members, weights):
    ids = members.reshape(-1)
    order = ids.argsort()
    inverse = order.clone()
    inverse[order] = torch.arange(order.size(0))
    y = self.evaluate(ids[order], x[order // self.k]) * weights.reshape(-1)[order].unsqueeze(-1)
    return y[inverse].view(-1, self.k, x.shape[-1]).sum(1)


def _rows_of_another_order(self, x, members, weights):
    ids = members.reshape(-1)
    order = ids.argsort()
    return _batched(self, x, members, weights, ids=ids[order])


def _weights_of_another_order(self, x, members, weights):
    ids = members.reshape(-1)
    order = ids.argsort()
    y = self.evaluate(ids, x.repeat_interleave(self.k, dim=0)) * weights.reshape(-1)[order].unsqueeze(-1)
    return y.view(-1, self.k, x.shape[-1]).sum(1)


def _unrouted(self, x, members, weights):
    y = x.repeat_interleave(self.k, dim=0) * weights.reshape(-1).unsqueeze(-1)
    return y.view(-1, self.k, x.shape[-1]).sum(1) + 0 * self.evaluate(members.reshape(-1), x.repeat_interleave(
        self.k, dim=0)).view(-1, self.k, x.shape[-1]).sum(1)


def _shape_read_outside(self, x, members, weights):
    rows = x.repeat_interleave(self.k, dim=0)
    return _batched(self, x, members, weights, rows=rows).reshape(-1, rows.shape[-1])


@pytest.mark.parametrize("dispatch, message", [
    (_scatter_at_members, "setitem: top-k dispatch from topk: a scatter at member indices, not a slot permutation"),
    (_offset_target, "index_add: top-k dispatch from topk: zeros_like is read before every entry is written"),
    (_rows_as_weight, "linear: top-k dispatch from topk: linear has no known per-row semantics on slot rows"),
    (_over_slots(lambda h: F.layer_norm(h, h.shape[-2:])),
     "layer_norm: top-k dispatch from topk: layer_norm has no known per-row semantics on slot rows"),
    (_over_slots(lambda h: F.rms_norm(h, h.shape[-2:])),
     "rms_norm: top-k dispatch from topk: rms_norm has no known per-row semantics on slot rows"),
    (_over_slots(lambda h: h[..., [1, 0], :]),
     "getitem_8: top-k dispatch from topk: getitem has no known per-row semantics on slot rows"),
    (_over_slots(lambda h: sum(h.chunk(2, dim=-2)).expand_as(h)),
     "chunk: top-k dispatch from topk: chunk has no known per-row semantics on slot rows"),
    (_ranks_mixed,
     "add: top-k dispatch from topk: add broadcasts slot rows of different ranks against each other"),
    (_over_slots(lambda h: h.unsqueeze(-4).squeeze(0)),
     "unsqueeze_2: top-k dispatch from topk: unsqueeze has no known per-row semantics on slot rows"),
    (_descending, "argsort: top-k dispatch from topk: a descending sort"),
    (_cloned_target, "setitem: top-k dispatch from topk: a scatter into a tensor that is not a fresh one of the "
                     "scattered shape"),
    (lambda self, x, members, weights: _batched(self, x, members, (weights * 1000).to(torch.int64)),
     "to: top-k dispatch from topk: a cast of floating slot values to integers"),
    (_rows_of_another_order, "bmm: top-k dispatch from topk: gathered member matrices applied to rows of another "
                             "slot order or rank"),
    (_weights_of_another_order, "mul: top-k dispatch from topk: routing weights multiply rows of another slot "
                                "order or layout"),
    (_unrouted, "sum_2: top-k dispatch from topk: the routed rows do not depend on the member"),
    (lambda self, x, members, weights: _batched(self, x, members, weights, sink=lambda y: y.view(
        -1, self.k, x.shape[-1]).sum(1, keepdim=True).squeeze(1)),
     "sum_2: top-k dispatch from topk: a slot sum keeping its axis"),
    (lambda self, x, members, weights: _batched(self, x, members, weights, sink=lambda y: y.view(
        -1, 1, self.k, x.shape[-1]).sum(2)),
     "sum_2: top-k dispatch from topk: a slot sum in the token layout (8, 1), neither the scores' (8,) nor flat"),
    (_shape_read_outside, "repeat_interleave: top-k dispatch from topk: repeat_interleave is also read outside the "
                          "dispatch (e.g. by a shape query), which the rewrite to a route removes"),
])
def test_dispatch_near_miss_rejects(dispatch, message):
    with pytest.raises(FrontendError) as error:
        _trace(dispatch=dispatch, gated=False)
    assert str(error.value) == message


def _offset_first(self, x, members, weights):
    y = (self.offset + self.evaluate(members.reshape(-1), x.repeat_interleave(self.k, dim=0)))
    return (y * weights.reshape(-1).unsqueeze(-1)).view(-1, self.k, x.shape[-1]).sum(1)


@pytest.mark.parametrize("dispatch", [
    lambda self, x, members, weights: 0.5 * _batched(self, x, members, weights),
    _offset_first,
])
def test_scalar_and_outside_operands_on_either_side_trace(dispatch):
    traced = _trace(dispatch=dispatch)
    assert [op.kind for op in traced.graph.ops].count("route") == 1


class _Layer(nn.Module):
    """One routed layer on token rows: router, top-k, the batched dispatch."""

    def __init__(self, width, k, members=4):
        super().__init__()
        self.router = nn.Linear(width, members, bias=False)
        self.up = nn.Parameter(torch.randn(members, width, width) / width ** 0.5)
        self.down = nn.Parameter(torch.randn(members, width, width) / width ** 0.5)
        self.k, self.gated, self.expert = k, False, F.gelu

    evaluate = _MoE.evaluate

    def forward(self, x):
        weights, members = torch.topk(torch.sigmoid(self.router(x)), self.k, dim=-1)
        return _batched(self, x, members, weights)


class _Stack(nn.Module):
    def __init__(self, width, ks, residual):
        super().__init__()
        self.embed = nn.Embedding(32, width)
        self.layers = nn.ModuleList(_Layer(width, k) for k in ks)
        self.head = nn.Linear(width, 32, bias=False)
        self.residual = residual

    def forward(self, tokens):
        h = self.embed(tokens)
        x = h.reshape(-1, h.shape[-1])
        for layer in self.layers:
            x = x + layer(x) if self.residual else layer(x)
        return self.head(x.reshape(h.shape))


@pytest.mark.parametrize("ks, residual", [((2, 2), True), ((2, 1), False)])
def test_stacked_dispatches_each_trace_as_their_route(ks, residual):
    """Each top-k claims only the rows repeated for its own selection; a dispatch reading another's routed output
    reads its route."""
    traced = trace(lambda width: _Stack(width, ks, residual), TOKENS, (8, 16), {"tokens": "BT"})
    routes = [op for op in traced.graph.ops if op.kind == "route"]
    assert [op.attrs["top_dim"].base_size for op in routes] == list(ks)
    assert set(parameterize(derive_for(traced.graph, ADAM), ADAM)) == set(traced.graph.params)


class _SharedRows(_Stack):
    """Two top-k routers over the same tokens, their dispatches reading one ``repeat_interleave`` of the rows."""

    def __init__(self, width):
        super().__init__(width, (2, 2), residual=True)

    def forward(self, tokens):
        h = self.embed(tokens)
        x = h.reshape(-1, h.shape[-1])
        rows = x.repeat_interleave(2, dim=0)
        for layer in self.layers:
            weights, members = torch.topk(torch.sigmoid(layer.router(x)), 2, dim=-1)
            x = x + _batched(layer, x, members, weights, rows=rows)
        return self.head(x.reshape(h.shape))


def test_rows_shared_by_two_dispatches_reject():
    with pytest.raises(FrontendError) as error:
        trace(_SharedRows, TOKENS, (8, 16), {"tokens": "BT"})
    assert str(error.value) == "unsqueeze_3: top-k dispatch from topk: rows repeated for this dispatch are also read " \
                               "without its selection (e.g. shared with another top-k's dispatch)"


def test_top_k_experts_leave_the_input_weight_gradient_free_of_the_expert_count():
    """Protects the rules below a top-k router: only k experts send gradient back, however many there are."""
    width, inputs, k = 16, 8, 2
    data = torch.randn(8, inputs)

    class MoE(nn.Module):
        def __init__(self, experts):
            super().__init__()
            self.W0 = nn.Linear(inputs, width, bias=False)
            self.router = nn.Linear(width, experts, bias=False)
            self.up = nn.Parameter(torch.randn(experts, 2 * width, width) / width ** 0.5)
            self.down = nn.Parameter(torch.randn(experts, width, 2 * width) / (2 * width) ** 0.5)
            self.readout = nn.Linear(width, 1, bias=False)

        def forward(self, x):
            h = torch.relu(self.W0(x))
            probs = torch.softmax(self.router(h), -1)
            values = grouped_linear(torch.relu(grouped_linear(h, self.up)), self.down, batched=True)
            return self.readout(h + route(probs, values, k))

    traced = trace(MoE, lambda m: (data,), None, {"x": "BF"}, axes={"experts": (4, 8)}, objective=MSE)
    derivation = derive_for(traced.graph, SGD)
    assert derivation.grad["W0.weight"].get("experts") == 0
    assert parameterize(derivation, SGD)["W0.weight"].lr.get("experts") == 0
