"""Top-k dispatch written with index ops (transformers' gathered-matrix experts, an argsort / index_add variant) traces
as `route` over dense member evaluations (`tensor_engine.topk_dispatch`); near misses, and an op with no known
semantics on slot rows (transformers' grouped-matmul dispatch), reject with their reason. Every trace runs the
graph-equals-model check."""
import importlib
import math
from dataclasses import replace
from functools import partial

import pytest
import torch
import torch.nn.functional as F
from torch import nn

from tensor_engine import ADAM, ConstantBias, derive_for, lint, parameterize
from tensor_engine import topk_dispatch, torch_ops
from tensor_engine.assumptions import LOSS_INVARIANT_PARAMETER
from tensor_engine.dual import DUAL
from tensor_engine.errors import FrontendError
from tensor_engine.frontend import trace
from tensor_engine.graph import Graph
from tensor_engine.param_geometry import param_geometry
from tensor_engine.primitives.grouped import grouped_linear
from tensor_engine.primitives.reshape import Reshape
from tensor_engine.primitives.route import NORMALIZER_GUARD, route
from tensor_engine.torch_optim import EngineOptimizer

TOKENS = lambda m: (torch.randint(0, 32, (2, 4)),)  # noqa: E731


class _MoE(nn.Module):
    """Embedding -> sigmoid (or softmax over the members) router -> top-k -> a dispatch over (members, out, in) expert
    matrices (gated: silu(gate) * up from one stacked matrix, else gelu) -> residual -> head. ``dispatch``: a method's
    name or a function of (self, x, members, weights); ``variant`` makes one near miss, or ``unflattened`` selects over
    (batch, seq, members) scores; ``groups``: (groups, kept) of a group-limited selection (`limited`)."""

    def __init__(self, width, members=4, k=2, dispatch="batched", normalize=True, gated=True, variant=None,
                 softmax=False, groups=None):
        super().__init__()
        self.embed = nn.Embedding(32, width)
        self.router = nn.Linear(width, members, bias=False)
        self.register_buffer("bias", torch.linspace(-1, 1, members))
        self.register_buffer("offset", torch.zeros(width))
        self.up = nn.Parameter(torch.randn(members, (2 if gated else 1) * width, width) / width ** 0.5)
        self.down = nn.Parameter(torch.randn(members, width, width) / width ** 0.5)
        self.head = nn.Linear(width, 32, bias=False)
        self.members, self.k, self.dispatch, self.normalize, self.gated = members, k, dispatch, normalize, gated
        self.variant, self.softmax, self.groups = variant, softmax, groups

    def expert(self, h):
        if not self.gated:
            return F.gelu(h)
        gate, up = h.chunk(2, dim=-1)
        return F.silu(gate) * up

    def forward(self, tokens):
        h = self.embed(tokens)
        b, t, d = h.shape
        x = h.reshape(-1, d)
        if self.variant == "typed":            # DeepSeek-V3's router: its input and weight cast with ``type``
            logits = F.linear(x.type(torch.float32), self.router.weight.type(torch.float32))
        elif self.variant == "cast":
            logits = F.linear(x.to(torch.float32), self.router.weight.to(torch.float32))
        else:
            logits = self.router(h if self.variant == "unflattened" else x)
        scores = torch.softmax(logits, dim=-1) if self.softmax else torch.sigmoid(logits)
        ranked = scores + self.bias if self.variant in ("biased", "rescored") else scores
        if self.groups is not None:
            ranked = self.limited(ranked)
        if self.variant in MASKS:
            ranked = ranked.masked_fill(MASKS[self.variant](scores), float("-inf"))
        if ranked is not scores:               # select on the ranked scores, weigh by the unbiased ones
            members = torch.topk(ranked, self.k, dim=-1).indices
            weights = (logits if self.variant == "rescored" else scores).gather(-1, members)
        elif self.variant == "keyword_topk":
            weights, members = torch.topk(input=scores, k=self.k, dim=-1)
        else:
            weights, members = torch.topk(scores, self.k, dim=-1)
        if self.variant in SCALES:
            weights = weights * SCALES[self.variant]
        if self.normalize:
            total = weights.sum(-1, keepdim=True)
            weights = weights / (total + EPSILONS[self.variant] if self.variant in EPSILONS else total)
        for eps in REPEATS.get(self.variant, ()):
            total = weights.sum(-1, keepdim=True)
            weights = weights / (total + eps if eps else total)
        dispatch = getattr(self, self.dispatch) if isinstance(self.dispatch, str) else partial(self.dispatch, self)
        return self.head(h + dispatch(x, members, weights).reshape(b, t, d))

    def limited(self, scores):
        """DeepSeek-V3's group-limited selection: the members outside the ``kept`` groups with the largest top-2 score
        sums masked to -inf (``early_mask``: by the mask read before it is written; ``first_group``: by the first
        group's; `STORED`: a mask whose dtype stores the scattered number as 0, masking every member)."""
        groups, kept = self.groups
        group_scores = scores.view(-1, groups, self.members // groups).topk(2, dim=-1)[0].sum(dim=-1)
        group_idx = torch.topk(group_scores, k=kept, dim=-1, sorted=False)[1]
        dtype, number = STORED.get(self.variant, (None, 1))
        group_mask = torch.zeros_like(group_scores, dtype=dtype)
        early = group_mask.bool() if self.variant == "early_mask" else None
        if self.variant == "first_group":
            group_mask[:, 0] = 1
        else:
            group_mask.scatter_(1, group_idx, number)
        kept_groups = group_mask.bool() if early is None else early
        score_mask = kept_groups.unsqueeze(-1).expand(-1, groups, self.members // groups).reshape(-1, self.members)
        return scores.masked_fill(~score_mask, float("-inf"))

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


# large: the graph check sees it
EPSILONS = {"epsilon": 0.25, "scaled_epsilon": 0.25, "negated_epsilon": 0.25, "negative_epsilon": -0.25,
            "infinite_epsilon": math.inf}
SCALES = {"scaled_epsilon": 2.0, "negated_epsilon": -2.0, "zeroed": 0.0}       # of the weights, before their normaliser
# mask dtype, the number scattered
STORED = {"half_mask": (torch.float16, 1e-10), "long_mask": (torch.long, 0.5), "double_mask": (torch.float64, 1e-46)}
# the guards (0: none) of a first and a second normalisation
REPEATS = {"twice": (0.0, 0.0), "guarded_twice": (0.25, 0.25), "guarded_then_plain": (0.25, 0.0),
           "plain_then_guarded": (0.0, 0.25)}
MASKS = {"masked": lambda scores: scores < 0.5, "unmasked": lambda scores: ~torch.ones_like(scores).bool()}


def _trace(**options):
    return trace(lambda width: _MoE(width, **options), TOKENS, (8, 16), {"tokens": "BT"})


CASES = [("batched", 2, True, True), ("batched", 1, False, False), ("batched", 2, False, False),
         ("scattered", 2, False, True), ("scattered", 1, True, False), ("batched", 1, True, True)]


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


@pytest.mark.parametrize("dispatch", ["batched", "scattered"])
@pytest.mark.parametrize("normalize", [True, False])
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
    d = derive_for(traced.graph, DUAL)
    assert d.lazy() == {}
    rules = parameterize(d, DUAL)
    torch.manual_seed(0)
    model = _MoE(16, dispatch="scattered", normalize=False, softmax=True).double()
    groups = {g["name"]: g for g in traced.param_groups(model, rules, {"width": 16}, 1e-3, 1e-12, optimizer=DUAL,
                                                        base_betas=(0.9, 0.99))}
    model(torch.randint(0, 32, (4, 16))).square().mean().backward()       # 128 slots: every member selected
    for name in ("up", "down"):
        assert param_geometry(traced.graph)[name].norm.kind == "spectral"
        group = groups[name]
        (p,) = group["params"]
        before, grad = p.detach().clone(), p.grad.clone()
        EngineOptimizer([group], momentum=0.0).step()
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
    ("rescored", "batched", "gather: top-k dispatch from topk: routing weights gathered from a tensor other than the "
                            "scores top-k selected from, or those scores before a module buffer of one entry per "
                            "member is added (a selection bias)"),
    ("negative_epsilon", "batched", "add: top-k dispatch from topk: the routing weights' sum plus something other "
                                    "than a finite non-negative constant"),
    ("infinite_epsilon", "batched", "add: top-k dispatch from topk: the routing weights' sum plus something other "
                                    "than a finite non-negative constant"),
    ("negated_epsilon", "batched", "truediv: top-k dispatch from topk: routing weights scaled by -2.0 before a guarded "
                                   "normalisation: the guard would subtract from the selected values' sum"),
    ("zeroed", "batched", "truediv: top-k dispatch from topk: routing weights scaled by 0.0 before their "
                          "normalisation (0 / 0)"),
    ("masked", "batched", "topk: top-k dispatch selects on scores masked by lt, which structure does not certify as "
                          "nowhere set: a masked selection has no route rule"),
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
    with pytest.raises(FrontendError) as error:
        trace(lambda width: _Selection(width, **topk), TOKENS, (8, 16), {"tokens": "BT"})
    assert str(error.value) == "topk: a dispatch selects the largest scores over their last axis (the members)"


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


def test_every_member_selected_traces():
    traced = _trace(k=4)
    (routed,) = [op for op in traced.graph.ops if op.kind == "route"]
    assert routed.attrs["top_dim"].base_size == 4
    assert set(parameterize(derive_for(traced.graph, ADAM), ADAM)) == set(traced.graph.params)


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


def test_slice_locality_along_a_dim():
    """A feature slice keeps the coordinates of a dim it leaves whole (True), not of one it regroups away or moves
    (False); of a dim it selects from, locality is not determined (None)."""
    g = Graph()
    group, inner = g.dim("group", base_size=4), g.dim("inner", base_size=6)
    half, flat = g.dim("half", base_size=3), g.dim("flat", base_size=12)
    x = g.input("x", (group, inner), encoding="dense")
    kept = g.slice(x, (group, half), "kept", select={1: (0, 0.5)}).producer
    merged = g.slice(x, (flat,), "merged", select={1: (0, 0.5)}).producer
    moved = g.slice(x, (half, group), "moved", select={1: (0, 0.5)}).producer
    sliced = g.slice(x, (group, half), "sliced", select={0: (0, 0.5)}).producer
    assert Reshape.slice_local_along(kept, group) is True
    assert Reshape.slice_local_along(merged, group) is False
    assert Reshape.slice_local_along(moved, group) is False           # kept, but a different extent follows it
    assert Reshape.slice_local_along(sliced, group) is None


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


def test_type_casts_of_the_router_input_and_weight_are_identities():
    """``x.type(dtype)`` is ``x.to(dtype)``: one graph, one derivation (a parameter read through either cast is a
    mapped parameter, `parameter_map`, so the uncast router is not the reference)."""
    plain, typed = _trace(variant="cast"), _trace(variant="typed")
    assert [op.attrs for op in typed.graph.ops] == [op.attrs for op in plain.graph.ops]
    assert [op.kind for op in typed.graph.ops] == [op.kind for op in plain.graph.ops]
    assert _coefficients(typed) == _coefficients(plain)


def _coefficients(traced, optimizer=ADAM):
    rules = parameterize(derive_for(traced.graph, optimizer), optimizer)
    return {name: (rule.init_std, rule.multiplier, rule.lr, rule.eps, rule.weight_decay, rule.exposure, rule.assumes)
            for name, rule in rules.items()}


def test_selection_on_biased_scores_traces_as_a_route_with_its_bias_buffer():
    """topk(scores + buffer) with the weights gathered from the scores: route's selection bias, loaded from the buffer
    (linspace(-1, 1): it changes the selection, which the graph check executes)."""
    traced = _trace(variant="biased")
    (routed,) = [op for op in traced.graph.ops if op.kind == "route"]
    assert routed.attrs["selection_bias"] and routed.attrs["bias_buffer"] == "bias"
    assert routed.inputs[0].producer.kind == "act"          # the unbiased scores: no offset op
    assert "selection bias" in {s.name for s in derive_for(traced.graph, ADAM).stated}


@pytest.mark.parametrize("variant, eps", [("epsilon", 0.25), ("scaled_epsilon", 0.125)])
def test_a_constant_guarding_the_normaliser_traces_as_the_route_eps(variant, eps):
    """weights / (sum + eps), and (2 w) / (2 sum + eps) = w / (sum + eps / 2): executed, read as w / sum, stated."""
    traced = _trace(variant=variant)
    (routed,) = [op for op in traced.graph.ops if op.kind == "route"]
    assert routed.attrs["normalize"] and routed.attrs["normalizer_eps"] == eps and routed.attrs["base_scale"] == 1.0
    assert NORMALIZER_GUARD in derive_for(traced.graph, ADAM).stated
    guarded, plain = _coefficients(traced), _coefficients(_trace())
    assert {name: c[:6] for name, c in guarded.items()} == {name: c[:6] for name, c in plain.items()}


@pytest.mark.parametrize("variant, dropped", [("biased", {"bias": None}), ("epsilon", {"eps": 0.0})])
def test_graph_check_rejects_a_route_executed_without_its_bias_or_eps(monkeypatch, variant, dropped):
    route = torch_ops.route
    monkeypatch.setattr(torch_ops, "route", lambda *args, **options: route(*args, **{**options, **dropped}))
    with pytest.raises(FrontendError, match="graph check output differs"):
        _trace(variant=variant)


@pytest.mark.parametrize("variant", ["guarded_twice", "guarded_then_plain", "plain_then_guarded"])
def test_a_second_normalisation_around_a_guard_rejects(variant):
    """(w / (S + e)) / (S / (S + e) + e') is no w / (S + e''), in any order with a guard."""
    with pytest.raises(FrontendError) as error:
        _trace(variant=variant, normalize=False)
    assert str(error.value) == "truediv_1: top-k dispatch from topk: a second normalisation of routing weights " \
                               "whose normaliser has a guard"


def test_a_second_unguarded_normalisation_is_the_first():
    """(w / S) / sum(w / S) is w / S: one normalised route, the module's second division exact up to rounding."""
    once, twice = _trace(), _trace(variant="twice", normalize=False)
    (a,), (b,) = ([op for op in t.graph.ops if op.kind == "route"] for t in (once, twice))
    assert a.attrs == b.attrs and b.attrs["normalize"] and "normalizer_eps" not in b.attrs


@pytest.mark.parametrize("options", [{"groups": (1, 1)}, {"groups": (2, 2)}, {"variant": "unmasked"},
                                     {"groups": (2, 2), "variant": "double_mask"}])
@pytest.mark.parametrize("biased", [False, True])
def test_a_selection_mask_nowhere_set_by_structure_is_the_identity(options, biased):
    """Every group kept (a top-k of all the groups scattered into the mask; ``double_mask``: 1e-46, nonzero in the
    mask's float64), or a mask of fresh ones negated: the masked_fill is removed, and the graph is the unmasked one's."""
    base = {"variant": "biased"} if biased and "variant" not in options else {}
    plain, masked = _trace(**base), _trace(**base, **options)
    assert [op.kind for op in masked.graph.ops] == [op.kind for op in plain.graph.ops]
    assert _coefficients(masked) == _coefficients(plain)


UNCERTIFIED = ("topk_2: top-k dispatch selects on scores masked by invert, which structure does not certify as "
               "nowhere set: a masked selection has no route rule")


@pytest.mark.parametrize("options, message", [
    ({"groups": (2, 1)}, "topk_2: top-k dispatch selects among the members the mask invert leaves, set from topk_1's "
                         "1 of 2 (e.g. DeepSeek-V3's group-limited routing with topk_group < n_group): a hierarchical "
                         "selection, which route does not model (docs/todo.md)"),
    ({"groups": (2, 2), "variant": "early_mask"}, UNCERTIFIED),
    ({"groups": (2, 2), "variant": "first_group"}, UNCERTIFIED),
    # every group "kept", but 1e-10 in float16 and 0.5 in int64 are stored as 0: every member is masked
    ({"groups": (2, 2), "variant": "half_mask"}, UNCERTIFIED),
    ({"groups": (2, 2), "variant": "long_mask"}, UNCERTIFIED),
])
def test_a_selection_limited_by_a_mask_rejects(options, message):
    with pytest.raises(FrontendError) as error:
        _trace(**options)
    assert str(error.value) == message


class _RouteBias(nn.Module):
    """`route` selecting on its scores plus ``bias`` (a buffer, or with ``trained`` a parameter)."""

    def __init__(self, width, bias, trained=False, family=None):
        super().__init__()
        if family is not None:
            self.tensor_engine_buffer_families = {"bias": family}
        self.embed = nn.Embedding(32, width)
        self.router = nn.Linear(width, 4, bias=False)
        self.up = nn.Parameter(torch.randn(4, width, width) / width ** 0.5)
        self.head = nn.Linear(width, 32, bias=False)
        if trained:
            self.bias = nn.Parameter(bias)
        else:
            self.register_buffer("bias", bias)

    def forward(self, tokens):
        h = self.embed(tokens)
        return self.head(h + route(torch.sigmoid(self.router(h)), grouped_linear(h, self.up), 2, bias=self.bias))


def _route_bias(bias, **options):
    return trace(lambda width: _RouteBias(width, bias, **options), TOKENS, (8, 16), {"tokens": "BT"})


def test_liveness_does_not_read_the_selection_bias():
    """The demand through a route does not read which members it selects (k = 2 of 4): the live entries are the same
    at zeros, at a bias under which members 2 and 3 are never selected, and at a random one."""
    from tensor_engine.liveness import executed, liveness
    traced = _route_bias(torch.zeros(4))
    masks = []
    for bias in (torch.zeros(4), torch.tensor([100.0, 100.0, -100.0, -100.0]), torch.randn(4)):
        model, inputs = executed(traced.graph, traced.base_sizes)
        for storage in model._fixed_buffer_names.values():
            setattr(model, storage, bias.double())
        masks.append(liveness(model, inputs=inputs).params)
    assert all(m.keys() == masks[0].keys() and all(torch.equal(m[key], masks[0][key]) for key in m) for m in masks)
    assert all(mask.all() for mask in masks[0].values())


class _Nested(nn.Module):
    """A `_RouteBias` child declaring its own bias family; ``root``: one the root declares for the same buffer."""

    def __init__(self, width, root=None):
        super().__init__()
        self.inner = _RouteBias(width, torch.zeros(4), family=ConstantBias())
        if root is not None:
            self.tensor_engine_buffer_families = {"inner.bias": root}

    def forward(self, tokens):
        return self.inner(tokens)


def test_a_child_declares_its_buffer_family_by_its_own_name_and_a_second_declaration_rejects():
    traced = trace(_Nested, TOKENS, (8, 16), {"tokens": "BT"})
    (routed,) = [op for op in traced.graph.ops if op.kind == "route"]
    assert routed.attrs["bias_buffer"] == "inner.bias" and routed.attrs["buffer_family"] == ConstantBias()
    with pytest.raises(FrontendError) as error:
        trace(lambda width: _Nested(width, ConstantBias()), TOKENS, (8, 16), {"tokens": "BT"})
    assert str(error.value) == "buffer 'inner.bias': its family is declared twice, by module '' and by module " \
                               "'inner' ('' is the root)"


def test_a_constant_bias_must_be_finite():
    with pytest.raises(ValueError, match="a constant selection bias must be finite"):
        ConstantBias(float("nan"))


class _Writes(nn.Module):
    """A fresh tensor written twice in place and read by one unused node; ``fresh=False``: the writes go into a value
    the output also reads."""

    def __init__(self, fresh):
        super().__init__()
        self.fresh = fresh

    def forward(self, x):
        target = torch.zeros_like(x) if self.fresh else x * 2
        target.add_(1)
        target.mul_(3)
        unused = target + 0     # noqa: F841 (the node the erasure starts from)
        return x + 1 if self.fresh else target


@pytest.mark.parametrize("fresh", [True, False])
def test_an_in_place_write_is_erased_only_with_the_fresh_tensor_it_alone_writes(fresh):
    from tensor_engine.frontend import _Recorder, _symbolic_trace
    x = torch.randn(2, 3)
    gm = _symbolic_trace(_Writes(fresh), (x,))
    recorder = _Recorder(gm)
    recorder.run(x)
    start = next(node for node in gm.graph.nodes if not node.users and node.op == "call_function"
                 and not node.meta.get("writes"))
    topk_dispatch._erase_unread(gm, recorder.values, [start])
    left = [str(node.target) for node in gm.graph.nodes if node.op != "placeholder" and node.op != "output"]
    assert start not in gm.graph.nodes
    assert ("add_" in left and "mul_" in left) is not fresh         # both writers go with the fresh tensor, or stay
    assert any("zeros_like" in target for target in left) is False
    gm.recompile()
    torch.testing.assert_close(gm(x), x + 1 if fresh else (x * 2 + 1) * 3)


def test_a_bias_buffer_is_carried_whatever_its_values_and_another_bias_rejects():
    """Zeros (a balancing bias's init) and a spread bias give one graph and one lint: the structure decides."""
    zeros, spread = _route_bias(torch.zeros(4)), _route_bias(torch.linspace(-1, 1, 4))
    (a,), (b,) = ([op for op in t.graph.ops if op.kind == "route"] for t in (zeros, spread))
    assert a.attrs == b.attrs and a.attrs["selection_bias"] and a.attrs["bias_buffer"] == "bias"
    assert "buffer" not in a.attrs and "buffer_family" not in a.attrs      # not a fixed table (`roles`, `linting`)
    found = [[(f.kind, f.params) for f in lint(t)] for t in (zeros, spread)]
    assert found[0] == found[1] and "unchecked" not in {kind for kind, _ in found[0]}
    with pytest.raises(FrontendError) as error:
        trace(lambda width: _RouteBias(width, torch.linspace(-1, 1, 4), trained=True), TOKENS, (8, 16),
              {"tokens": "BT"})
    assert str(error.value) == "route: route's selection bias must be a module buffer, which the graph loads at " \
                               "each scale"


def test_the_executor_loads_the_bias_or_samples_its_declared_family():
    """Without a declared family the graph's executor has no bias until one is loaded; a declared `ConstantBias` is
    checked against the buffer at every traced size, then sampled at any size."""
    def executor(traced):
        rules = parameterize(derive_for(traced.graph, ADAM), ADAM)
        return traced.engine_model({"width": 32}, rules)

    with pytest.raises(ValueError, match="fixed graph buffer 'bias' at layer 0 has not been loaded"):
        executor(_route_bias(torch.zeros(4))).fixed_buffer("bias", 0)
    declared = _route_bias(torch.full((4,), 0.5), family=ConstantBias(0.5))
    (routed,) = [op for op in declared.graph.ops if op.kind == "route"]
    assert routed.attrs["buffer_family"] == ConstantBias(0.5)
    assert executor(declared).fixed_buffer("bias", 0).tolist() == [0.5] * 4
    with pytest.raises(FrontendError, match="buffer 'bias': it differs from its declared family in build 0"):
        _route_bias(torch.linspace(-1, 1, 4), family=ConstantBias())
