"""Held-out liveness checks on real architecture patterns, written as ``nn.Module`` and traced as a user would.

Each expectation is stated from the architecture alone, and the same traced graph also runs through the autograd
harness of tests/test_liveness.py (`check`), so what liveness says is confirmed numerically. The graph executes at its
traced base sizes (a trace names each dim by its base size) with 5 positions per input."""
import os
from functools import partial

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from tensor_engine import trace
from tensor_engine.primitives.route import route
from tensor_engine.primitives.grouped import grouped_linear

from tensor_engine.liveness import liveness
from tests.cached import cache
from tests.test_liveness import SEQ, autograd_support, check, generic_model, random_roots

pytestmark = pytest.mark.usefixtures("one_thread")

SEEDS = [0, 1]
HEADS = 2


class Block(nn.Module):
    """A pre-norm transformer block: q / k / v / out projections, softmax attention, GELU MLP."""

    def __init__(self, width, causal=False):
        super().__init__()
        self.n1, self.n2 = nn.LayerNorm(width), nn.LayerNorm(width)
        self.q, self.k, self.v, self.o = (nn.Linear(width, width, bias=False) for _ in range(4))
        self.f1, self.f2 = nn.Linear(width, 2 * width, bias=False), nn.Linear(2 * width, width, bias=False)
        self.causal = causal

    def forward(self, x):
        B, T, C = x.shape
        y = self.n1(x)
        heads = lambda t: t.view(B, T, HEADS, C // HEADS).transpose(1, 2)  # noqa: E731
        a = F.scaled_dot_product_attention(heads(self.q(y)), heads(self.k(y)), heads(self.v(y)),
                                           is_causal=self.causal)
        x = x + self.o(a.transpose(1, 2).reshape(B, T, C))
        return x + self.f2(F.gelu(self.f1(self.n2(x))))


@cache
def _trace_case(build, example, layouts=(("x", "BTF"),), options=()):
    traced = trace(partial(build, **dict(options)), example, (8, 16), dict(layouts))
    return traced.graph, traced.base_sizes


def analyse(case, seed, exact=True, points=96):
    """Liveness of the loss reading every entry, and ``confirm()`` against autograd under both root selections.

    For value-selecting ops, confirmation unions the support over ``points`` generic points.
    """
    graph, sizes = case
    model, inputs = generic_model(graph, seed, sizes=sizes)
    live = liveness(model, inputs=inputs)
    roots = {name: torch.ones_like(mask) for name, mask in random_roots(model, inputs, seed).items()}

    def confirm():
        check(graph, seed, exact, sizes=sizes)
        support, nonzero = {}, {}
        for point in range(1 if exact else points):
            # The liveness and root forwards above already built point zero at this seed in eval mode.
            current = generic_model(graph, seed + 100 * point, sizes=sizes) if point else (model, inputs)
            more, grads = autograd_support(*current, roots, seed + 100 * point)
            support = {k: m | support.get(k, m) for k, m in more.items()}
            nonzero = {k: (g != 0) | nonzero.get(k, g != 0) for k, g in grads.items()}
        for key, seen in support.items():
            assert torch.equal(live.tensors[key], seen), key
        for key, seen in nonzero.items():
            assert torch.equal(live.params[key], seen), key

    return live, confirm


def tokens(live, name):
    """The (batch, positions) mask of a tensor's demanded entries (any feature)."""
    mask = live.tensors[(name, 0)]
    return mask.flatten(2).any(-1) if mask.dim() > 2 else mask


def positions(live, name):
    """The positions at which a tensor is demanded for some batch row, and that every row agrees on it."""
    mask = tokens(live, name)
    assert (mask == mask[:1]).all(), name
    return mask[0].nonzero().flatten().tolist()


def every(live, name, count):
    return positions(live, name) == list(range(count))


# ----- 1. MMDiT: joint attention, image-only readout ----------------------------------------------------------------

class JointBlock(nn.Module):
    """SD3's joint block: per-stream norm, q / k / v, out projection and MLP; one attention over [text, image]."""

    def __init__(self, width):
        super().__init__()
        self.streams = nn.ModuleDict({s: nn.ModuleDict({
            "n1": nn.LayerNorm(width), "n2": nn.LayerNorm(width),
            "q": nn.Linear(width, width, bias=False), "k": nn.Linear(width, width, bias=False),
            "v": nn.Linear(width, width, bias=False), "o": nn.Linear(width, width, bias=False),
            "f1": nn.Linear(width, 2 * width, bias=False), "f2": nn.Linear(2 * width, width, bias=False)})
            for s in ("text", "image")})

    def forward(self, text, image):
        B, T, C = text.shape
        n = {"text": text, "image": image}
        y = {s: m["n1"](n[s]) for s, m in self.streams.items()}
        joint = {p: torch.cat([self.streams[s][p](y[s]) for s in ("text", "image")], dim=1) for p in "qkv"}
        heads = lambda t: t.view(B, 2 * T, HEADS, C // HEADS).transpose(1, 2)  # noqa: E731
        a = F.scaled_dot_product_attention(heads(joint["q"]), heads(joint["k"]), heads(joint["v"]))
        a = a.transpose(1, 2).reshape(B, 2 * T, C)
        out = {}
        for s, part in (("text", a[:, :SEQ]), ("image", a[:, SEQ:])):
            m = self.streams[s]
            x = n[s] + m["o"](part)
            out[s] = x + m["f2"](F.gelu(m["f1"](m["n2"](x))))
        return out["text"], out["image"]


class MMDiT(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.blocks = nn.ModuleList([JointBlock(width), JointBlock(width)])
        self.head = nn.Linear(width, 3, bias=False)

    def forward(self, text, image):
        for block in self.blocks:
            text, image = block(text, image)
        return self.head(image)


def mmdit_example(m):
    return tuple(torch.randn(2, SEQ, m.head.in_features) for _ in range(2))


@pytest.mark.parametrize("seed", SEEDS)
def test_mmdit_last_block_text_queries_dead(seed):
    """Only image tokens are read out of the last block: the text queries, out projection and MLP there are dead;
    the text keys and values (read by the image queries) are live, and so is everything in the first block."""
    live, confirm = analyse(_trace_case(MMDiT, mmdit_example, (("text", "BTF"), ("image", "BTF"))), seed)
    last = {k for k in live.params if ".1." in k}
    dead_text = {k for k in last if "text" in k and any(f".{p}." in k for p in ("q", "o", "f1", "f2", "n2"))}
    assert set(live.dead) == dead_text
    assert {"blocks.1.streams.text.q.weight__0", "blocks.1.streams.text.o.weight__0",
            "blocks.1.streams.text.f1.weight__0", "blocks.1.streams.text.f2.weight__0"} <= dead_text
    for p in ("k", "v", "n1"):
        assert live.params[f"blocks.1.streams.text.{p}.weight__0"].all()
    assert all(live.params[k].all() for k in live.params if ".0." in k or "image" in k or k.startswith("head"))
    confirm()


# ----- 2. ViT with a CLS token ------------------------------------------------------------------------------------

class ViT(nn.Module):
    """A learned CLS token prepended along positions; the readout is the CLS position (or the mean over positions)."""

    def __init__(self, width, pool="cls"):
        super().__init__()
        self.cls = nn.Parameter(torch.randn(1, 1, width))
        self.blocks = nn.ModuleList([Block(width), Block(width)])
        self.head = nn.Linear(width, 3, bias=False)
        self.pool = pool

    def forward(self, x):
        x = torch.cat([self.cls.expand(x.shape[0], -1, -1), x], dim=1)
        for block in self.blocks:
            x = block(x)
        return self.head(x[:, 0] if self.pool == "cls" else x.mean(dim=1))


def vit_example(m):
    return (torch.randn(2, SEQ, m.cls.shape[-1]),)


@pytest.mark.parametrize("seed", SEEDS)
def test_vit_cls_readout_demands_only_the_cls_position_after_attention(seed):
    """The final block's attention keys and values are read at every position, everything after it (and the final
    queries) only at the CLS position; the CLS token and every weight are live."""
    live, confirm = analyse(_trace_case(ViT, vit_example), seed)
    assert live.dead == []
    # the generated CLS ids input executes at its own extent (1 position), not the default SEQ: SEQ + 1 positions
    for name in ("blocks.1.k.weight", "blocks.1.v.weight", "blocks.0.q.weight", "blocks.0.f2.weight"):
        assert every(live, name, SEQ + 1), name
    for name in ("blocks.1.q.weight", "blocks.1.f1.weight", "gelu_1", "blocks.1.f2.weight", "add_2", "add_3"):
        assert positions(live, name) == [0], name
    confirm()


@pytest.mark.parametrize("seed", SEEDS)
def test_vit_mean_pool_readout_demands_every_position(seed):
    live, confirm = analyse(_trace_case(ViT, vit_example, options=(("pool", "mean"),)), seed)
    assert live.dead == []
    # one CLS position joins the SEQ input positions
    for name in ("blocks.1.q.weight", "blocks.1.k.weight", "blocks.1.f1.weight", "add_3"):
        assert every(live, name, SEQ + 1), name
    confirm()


# ----- 3. causal LM, last-position readout -------------------------------------------------------------------------

class CausalLM(nn.Module):
    def __init__(self, width, vocab=16):
        super().__init__()
        self.embed = nn.Embedding(vocab, width)
        self.blocks = nn.ModuleList([Block(width, causal=True), Block(width, causal=True)])
        self.head = nn.Linear(width, vocab, bias=False)

    def forward(self, idx):
        x = self.embed(idx)
        for block in self.blocks:
            x = block(x)
        return self.head(x[:, -1])


def lm_example(m):
    return (torch.randint(0, 16, (2, SEQ)),)


@pytest.mark.parametrize("seed", SEEDS)
def test_causal_lm_last_position_readout(seed):
    """Reading the last position of a causal LM: the final block's queries and everything after attention are needed
    at the last position only, its keys and values (and the first block's) at every position."""
    live, confirm = analyse(_trace_case(CausalLM, lm_example, (("idx", "BT"),)), seed)
    assert live.dead == []
    for name in ("blocks.1.k.weight", "blocks.1.v.weight", "blocks.0.f2.weight"):
        assert every(live, name, SEQ), name
    for name in ("blocks.1.q.weight", "blocks.1.f1.weight", "gelu_1", "blocks.1.f2.weight", "add_2", "add_3"):
        assert positions(live, name) == [SEQ - 1], name
    # the first position attends to itself alone, so its output is its value whatever its query is
    assert positions(live, "blocks.0.q.weight") == list(range(1, SEQ))
    confirm()


# ----- 4. register tokens -----------------------------------------------------------------------------------------

class RegisterViT(nn.Module):
    """Learned registers appended along positions, dropped before a per-token readout (Darcet et al.)."""

    def __init__(self, width):
        super().__init__()
        self.registers = nn.Parameter(torch.randn(1, 4, width))
        self.blocks = nn.ModuleList([Block(width), Block(width)])
        self.head = nn.Linear(width, 3, bias=False)

    def forward(self, x):
        x = torch.cat([x, self.registers.expand(x.shape[0], -1, -1)], dim=1)
        for block in self.blocks:
            x = block(x)
        return self.head(x[:, :SEQ])


def head_example(m):
    return (torch.randn(2, SEQ, m.head.in_features),)


@pytest.mark.parametrize("seed", SEEDS)
def test_registers_are_read_as_keys_but_not_read_out(seed):
    """The registers' parameter is live (they are keys and values); in the final block their own post-attention
    tensors are undemanded, while keys and values cover every position."""
    live, confirm = analyse(_trace_case(RegisterViT, head_example), seed)
    assert live.dead == [] and live.params["registers__0"].all()
    # the 4 registers join the SEQ input positions
    for name in ("blocks.1.k.weight", "blocks.1.v.weight", "blocks.0.f2.weight", "blocks.0.q.weight"):
        assert every(live, name, SEQ + 4), name
    for name in ("blocks.1.q.weight", "blocks.1.f1.weight", "gelu_1", "blocks.1.f2.weight", "add_2", "add_3"):
        assert positions(live, name) == list(range(SEQ)), name
    confirm()


# ----- 5. an expert whose weight is the constant zero -----------------------------------------------------------------

class MoE(nn.Module):
    """A top-k MoE over a grouped expert bank whose router logit is multiplied by a fixed availability mask that
    switches the last expert off: routed or not, its weight is 0. (A positive router, sigmoid(logit) * mask, never
    routes to it; that its score is then never selected rests on positivity, which liveness does not derive.) (A
    router with fewer outputs than the bank, padded with constant zeros, does not trace: torch.zeros / zeros_like /
    new_zeros / expand / F.pad on features and an identically zero buffer product are all refused by the frontend.)"""

    def __init__(self, width, experts=4, k=2):
        super().__init__()
        self.router = nn.Linear(width, experts, bias=False)
        self.w_up = nn.Parameter(torch.randn(experts, width, width))
        self.w_down = nn.Parameter(torch.randn(experts, width, width))
        self.head = nn.Linear(width, 3, bias=False)
        self.register_buffer("available", torch.tensor([1.0] * (experts - 1) + [0.0]))
        self.k = k

    def forward(self, x):
        scores = self.router(x) * self.available
        values = grouped_linear(F.gelu(grouped_linear(x, self.w_up)), self.w_down, batched=True)
        return self.head(x + route(scores, values, self.k))


@pytest.mark.parametrize("seed", SEEDS)
def test_unrouted_expert_slice_dead(seed):
    """The expert whose score is a constant zero gets weight 0 whenever routed: its members of both grouped weights are
    dead and so is its router row, the others live (a selection by value: the autograd confirmation is a union over
    generic points)."""
    live, confirm = analyse(_trace_case(MoE, head_example), seed, exact=False)
    assert live.dead == []
    for name in ("w_up__0", "w_down__0"):
        experts = live.dims[name][0]                    # the group dim (a trace names dims by their size)
        assert live.dead_slices(name) == {experts: [3]}, name
    assert list(live.dead_slices("router.weight__0").values()) == [[3]]
    confirm()


# ----- 6. norms over executed axes ------------------------------------------------------------------------------------

class ChannelNorm(nn.Module):
    """A channel-first sequence normalised over its channels (BatchNorm1d: with the batch and positions; or
    F.normalize(dim=1): per position), read out at the first position."""

    def __init__(self, width, batch_norm):
        super().__init__()
        self.batch_norm = batch_norm
        self.p, self.bn, self.head = nn.Linear(3, width, bias=False), nn.BatchNorm1d(width), nn.Linear(width, 2, bias=False)

    def forward(self, x):
        h = self.p(x).transpose(1, 2)
        h = self.bn(h) if self.batch_norm else F.normalize(h, dim=1)
        return self.head(h.transpose(1, 2)[:, 0])


def channel_example(m):
    return (torch.randn(2, SEQ, 3),)


@pytest.mark.parametrize("seed", SEEDS)
@pytest.mark.parametrize("batch_norm", [True, False], ids=["batch_norm", "l2"])
def test_a_norm_over_executed_axes_demands_what_its_statistic_reads(batch_norm, seed):
    """Batch statistics read every position, so the projection is needed at all of them; a per-position l2 norm over the
    channels keeps the read-out position alone."""
    case = _trace_case(ChannelNorm, channel_example, options=(("batch_norm", batch_norm),))
    live, confirm = analyse(case, seed)
    assert live.dead == []
    assert positions(live, "p.weight") == (list(range(SEQ)) if batch_norm else [0])
    confirm()
