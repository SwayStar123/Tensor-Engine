"""Top-k dispatch written with index ops (transformers' sort / grouped-matmul and gathered-matrix experts, an argsort /
index_add variant) traces as `route` over dense member evaluations (`tensor_engine.topk_dispatch`); near misses reject
with their reason. Every trace runs the graph-equals-model check; transformers' grouped matmul has no float64 kernel and
no double backward, so the check cannot execute it and its rewrite is compared with the module directly."""
from dataclasses import replace

import pytest
import torch
import torch.nn.functional as F
from torch import nn

from tensor_engine import ADAM, derive, parameterize
from tensor_engine import topk_dispatch
from tensor_engine.frontend import FrontendError, _record, _symbolic_trace, trace
from tensor_engine.primitives.grouped import grouped_linear
from tensor_engine.primitives.route import route

TOKENS = lambda m: (torch.randint(0, 32, (2, 4)),)  # noqa: E731


@pytest.fixture
def grouped_mm():
    """transformers' registered grouped matmul, the op its default experts dispatch exports."""
    pytest.importorskip("transformers.integrations.moe", reason="the grouped dispatch needs transformers' grouped mm")
    return torch.ops.transformers.grouped_mm_fallback


class _MoE(nn.Module):
    """Embedding -> sigmoid router -> top-k -> a dispatch over (members, out, in) expert matrices (gated: silu(gate) *
    up from one stacked matrix, else gelu) -> residual -> head. ``variant`` makes one near miss."""

    def __init__(self, width, members=4, k=2, dispatch="grouped", normalize=True, gated=True, variant=None):
        super().__init__()
        self.embed = nn.Embedding(32, width)
        self.router = nn.Linear(width, members, bias=False)
        self.register_buffer("bias", torch.linspace(-1, 1, members))
        self.up = nn.Parameter(torch.randn(members, (2 if gated else 1) * width, width) / width ** 0.5)
        self.down = nn.Parameter(torch.randn(members, width, width) / width ** 0.5)
        self.head = nn.Linear(width, 32, bias=False)
        self.members, self.k, self.dispatch, self.normalize, self.gated = members, k, dispatch, normalize, gated
        self.variant = variant

    def expert(self, h):
        if not self.gated:
            return F.gelu(h)
        gate, up = h.chunk(2, dim=-1)
        return F.silu(gate) * up

    def forward(self, tokens):
        h = self.embed(tokens)
        b, t, d = h.shape
        x = h.reshape(-1, d)
        scores = torch.sigmoid(self.router(x))
        if self.variant == "biased":           # select on biased scores, weigh by the unbiased ones
            members = torch.topk(scores + self.bias, self.k, dim=-1).indices
            weights = scores.gather(-1, members)
        else:
            weights, members = torch.topk(scores, self.k, dim=-1)
        if self.normalize:
            total = weights.sum(-1, keepdim=True)
            weights = weights / (total + 1e-20 if self.variant == "epsilon" else total)
        y = getattr(self, self.dispatch)(x, members, weights)
        return self.head(h + y.reshape(b, t, d))

    def grouped(self, x, members, weights):
        """transformers' grouped_mm dispatch: rows sorted by member, member segments from the sorted ids' histogram,
        a grouped matmul per projection, the weighted rows unsorted by the inverse permutation, summed per token."""
        k, d = members.shape[-1], x.shape[-1]
        ids, order = torch.sort(members.reshape(-1))
        rows = x[order // (k + 1 if self.variant == "stride" else k)]
        if self.variant == "capacity":         # drops the last slot in member order
            rows = rows * (torch.arange(order.size(0)) < order.size(0) - 1).unsqueeze(-1)
        counts = torch.histc(ids.float(), bins=self.members, min=0, max=self.members - 1)
        offsets = torch.cumsum(counts, dim=0, dtype=torch.int32)
        grouped_mm = torch.ops.transformers.grouped_mm_fallback
        h = self.expert(grouped_mm(rows, self.up.transpose(-2, -1), offs=offsets))
        y = grouped_mm(h, self.down.transpose(-2, -1), offs=offsets) * weights.reshape(-1)[order].unsqueeze(-1)
        if self.variant == "unsorted":
            return y.view(-1, k, d).sum(1)
        inverse = torch.empty_like(order)
        inverse[order] = torch.arange(order.size(0))
        return y[inverse].view(-1, k, d).sum(1)

    def batched(self, x, members, weights):
        """transformers' batched_mm dispatch: each token repeated k times, its members' matrices gathered, bmm."""
        k, d = members.shape[-1], x.shape[-1]
        ids = members.reshape(-1)
        rows = x.repeat_interleave(k, dim=0)
        h = self.expert(torch.bmm(self.up[ids], rows.unsqueeze(-1)).squeeze(-1))
        y = torch.bmm(self.down[ids], h.unsqueeze(-1)).squeeze(-1) * weights.reshape(-1).unsqueeze(-1)
        return y.view(-1, k, d).sum(1)

    def scattered(self, x, members, weights):
        """Slots ordered by member (argsort), gathered member matrices, each row added into its token's by index_add."""
        k = members.shape[-1]
        ids = members.reshape(-1)
        order = ids.argsort()
        tokens = order // k
        h = self.expert(torch.bmm(self.up[ids[order]], x[tokens].unsqueeze(-1)).squeeze(-1))
        y = torch.bmm(self.down[ids[order]], h.unsqueeze(-1)).squeeze(-1) * weights.reshape(-1)[order].unsqueeze(-1)
        added = ids.argsort(stable=True) // k if self.variant == "misordered" else tokens   # another sort's order
        return torch.zeros_like(x).index_add_(0, added, y)


def _trace(**options):
    return trace(lambda width: _MoE(width, **options), TOKENS, (8, 16), {"tokens": "BT"})


CASES = [("batched", 2, True, True), ("batched", 1, False, False), ("batched", 2, False, False),
         ("scattered", 2, False, True), ("scattered", 1, True, False)]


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
    rules = parameterize(derive(traced.graph), ADAM)
    assert set(rules) == set(traced.graph.params) == {"embed.weight", "router.weight", "up", "down", "head.weight"}


@pytest.mark.parametrize("k, normalize, gated", [(2, True, True), (1, False, False)])
def test_grouped_dispatch_rewrites_to_the_module_function(grouped_mm, k, normalize, gated):
    model = _MoE(8, k=k, normalize=normalize, gated=gated)
    example = TOKENS(model)
    gm = _symbolic_trace(model, example)
    assert topk_dispatch.canonical_routes(gm, _record(gm, example))
    targets = [node.target for node in gm.graph.nodes]
    assert targets.count(route) == 1 and targets.count(grouped_linear) == 2
    assert not {torch.topk, torch.sort, torch.histc, grouped_mm} & set(targets)
    projection = torch.randn(2, 4, 32)
    parameters = list(model.parameters())
    expected, actual = ((function(*example) * projection).sum() for function in (model, gm))
    torch.testing.assert_close(actual, expected)
    for want, got in zip(torch.autograd.grad(expected, parameters), torch.autograd.grad(actual, parameters)):
        torch.testing.assert_close(got, want)


def test_grouped_dispatch_stops_at_the_graph_check(grouped_mm):
    with pytest.raises(FrontendError, match=r"^graph check could not differentiate the module's gradients: mm\(\): "
                                            r"functions with out=\.\.\. arguments don't support automatic"):
        _trace(dispatch="grouped")


def test_routed_members_get_their_exposure_along_the_member_count():
    traced = trace(lambda width, members: _MoE(width, members, dispatch="batched"), TOKENS, None, {"tokens": "BT"},
                   axes={"width": (8, 16), "members": (4, 8)})
    rules = parameterize(derive(traced.graph), ADAM)
    assert rules["down"].eps.get("members") == rules["up"].eps.get("members") == -0.5    # exposure k / N


def test_transformers_batched_mm_dispatch_traces():
    moe = pytest.importorskip("transformers.integrations.moe")

    class Experts(nn.Module):           # the attributes transformers' experts dispatch reads
        def __init__(self, width, members):
            super().__init__()
            self.num_experts, self.has_gate, self.has_bias, self.is_transposed = members, True, False, False
            self.has_post_expert_norm, self._is_expert_parallel, self.act_fn = False, False, F.silu
            self.gate_up_proj = nn.Parameter(torch.randn(members, 2 * width, width) / width ** 0.5)
            self.down_proj = nn.Parameter(torch.randn(members, width, width) / width ** 0.5)

        def _apply_gate(self, h):
            return moe._default_apply_gate(self, h)

    class Block(_MoE):
        def __init__(self, width):
            super().__init__(width, dispatch="transformers")
            self.experts = Experts(width, self.members)

        def transformers(self, x, members, weights):
            return moe.batched_mm_experts_forward(self.experts, x, members, weights)

    traced = trace(Block, TOKENS, (8, 16), {"tokens": "BT"})
    assert [op.kind for op in traced.graph.ops].count("route") == 1
    assert set(parameterize(derive(traced.graph), ADAM)) == set(traced.graph.params)


@pytest.mark.parametrize("variant, dispatch, message", [
    ("biased", "batched", "gather: top-k dispatch from topk: routing weights gathered from a tensor other than the "
                          "scores top-k selected from (a selection bias has no traced rule)"),
    ("epsilon", "batched", "add: top-k dispatch from topk: add of the weight_sum is not certified by the index "
                           "algebra"),
    ("stride", "grouped", "floordiv: top-k dispatch from topk: only slot indices floor-divided by k = 2 are tokens"),
    ("unsorted", "grouped", "view: top-k dispatch from topk: slot rows in a permuted order reshaped to (tokens, k): "
                            "a missing inverse permutation"),
    ("capacity", "grouped", "rows_1: top-k dispatch from topk: mul broadcasts a tensor over the slot rows"),
    ("misordered", "scattered", "index_add_: top-k dispatch from topk: rows added at the tokens of another slot "
                                "order"),
])
def test_near_miss_dispatch_rejects(variant, dispatch, message, request):
    if dispatch == "grouped":
        request.getfixturevalue("grouped_mm")
    with pytest.raises(FrontendError) as error:
        _trace(dispatch=dispatch, variant=variant)
    assert str(error.value) == message


def test_graph_check_rejects_a_wrong_rewrite(monkeypatch):
    """A rewrite that drops the weights' normalisation builds a different function: the check executes it."""
    transfer = topk_dispatch._Region.weight_op

    def unnormalised(self, node, key, source):
        value = transfer(self, node, key, source)
        return replace(value, quantity=topk_dispatch.Weight()) if value.quantity == topk_dispatch.Weight(True) \
            else value
    monkeypatch.setattr(topk_dispatch._Region, "weight_op", unnormalised)
    with pytest.raises(FrontendError, match="graph check output differs"):
        _trace(dispatch="batched")
