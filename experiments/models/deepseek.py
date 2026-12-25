"""Miniature DeepSeek-V4 (Flash) and DeepSeek-V4.1-Flash replicas (docs/research/frontier_deepseek_v4.md,
frontier_deepseek_v41_flash.md), in plain PyTorch calling the engine's torch-level primitives so they trace through
`tensor_engine.frontend` along width, depth and experts.

Kept from the published models (shapes scaled down; sizes fixed in the real models stay fixed here: head dim, the
single shared K = V head, compression ratios, window, top-k counts, n = 4 streams, k = 2 active experts of N):
* attention: queries from a low-rank latent (RMSNorm) with a parameter-free per-head RMSNorm; ONE shared K = V head
  (RMSNorm); a causal sliding window over the raw keys; compressed keys by learned per-channel softmax pooling over
  blocks (`pool`); one joint softmax over both key sets with a learned per-head sink (`sink_softmax`); scale
  head_dim^-1/2; a grouped low-rank output projection (`grouped_linear` per group, then a dense projection);
  - V4 CSA: ratio 4 with overlap and a positional bias, top-k compressed entries chosen by a lightning indexer
    (ReLU scores over indexer heads summed with token-dependent weights, `mix`; its input detached and its scores fed
    to an objective of their own, `keymask.objective`, as V3.2's KL warm-up / training signal);
  - V4 HCA: ratio 16, no overlap, every visible compressed entry (dense);
  - V4.1 CSA2: ratio 2 (encoder) / 1 (decoder), no overlap, no positional bias, the indexer's keys a projection of the
    main compressed KV; the decoder's global KV projected ONCE from the final encoder state and reused by every
    decoder layer (cross-layer reuse), each decoder layer with its own indexer query over it ("Reindex");
    `headwise_muon`: the queries (the indexer's too, reading the paper's "Query" literally) as per-head stacks; every
    key projection has one head, so its split is the whole matrix;
* MoE in every layer: router -> sqrt(softplus) scores -> top-k (normalised, x route_scale 1.5) over SwiGLU experts
  (`grouped_linear` stacks, `route`) plus one shared expert of the same width; a non-gradient balancing bias buffer
  on the selection;
* MoE balancing (``balancer=True``, a training-side mechanism outside the traced graph; docs/papers/deepseek_v3.md
  §3-4, noaux_tc.md, with V4's and V4.1's constants): the auxiliary-loss-free bias update after each step, b_i +=
  `BIAS_SPEED` sign(mean load - load_i) over the step's tokens (`MoE.rebalance`, called by the trainer), and the
  sequence-wise balance loss `BALANCE_WEIGHT` sum_i f_i P_i (`MoE.balance_loss`, a term of the training loss). The
  replica's own choices, where the sources say nothing: the loss is averaged over a batch's sequences, and one bias
  set (text only). Without ``balancer`` the bias stays zero and nothing balances;
* mHC: the embedding copied into 4 streams; every sublayer reads A X (`mix`), writes C (x) F and mixes the streams by
  a Sinkhorn matrix B (`sinkhorn`, `hyper_residual`); A, B, C from one projection of RMSNorm(vec X) with gates alpha
  (0.01) and static biases; the streams collapsed by a sigmoid-weighted mix before the final norm and the head.

Left out: the SwiGLU clamp at +-10, hash routing, MTP / DSpark, Engram, vision, FP4/FP8, anticipatory routing, and
single-pass mHC.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from tensor_engine.activations import sqrt_softplus
from tensor_engine.primitives.grouped import grouped_linear
from tensor_engine.primitives.keymask import keymask, objective
from tensor_engine.primitives.mix import mix
from tensor_engine.primitives.pool import pool
from tensor_engine.primitives.route import route
from tensor_engine.primitives.sink_softmax import sink_softmax
from tensor_engine.primitives.rope import rotary
from tensor_engine.torch_ops import hyper_residual, sinkhorn

STREAMS = 4
BIAS_SPEED = 0.001          # the bias update speed (docs/papers/deepseek_v4.md §4, deepseek_v41_flash.md §4b)
BALANCE_WEIGHT = 1e-4       # the sequence-wise balance loss's weight (the same anchors)


@dataclass(frozen=True)
class Dims:
    head_dim: int = 16
    rotary_dim: int = 2
    index_dim: int = 8
    index_heads: int = 2
    window: int = 8
    groups: int = 2
    topk_encoder: int = 4
    topk_decoder: int = 8


class HyperConnection(nn.Module):
    """One mHC sublayer's read A = sigmoid(.) + eps, write C = 2 sigmoid(.) and Sinkhorn mixing B (V4 §2.2)."""

    def __init__(self, n: int, d: int):
        super().__init__()
        self.n, self.nd = n, n * d
        self.fn = nn.Linear(n * d, (2 + n) * n, bias=False)
        self.alpha_pre, self.alpha_post, self.alpha_res = (nn.Parameter(torch.full((1,), 0.01)) for _ in range(3))
        self.base_pre, self.base_post = nn.Parameter(torch.zeros(n)), nn.Parameter(torch.zeros(n))
        self.base_res = nn.Parameter(torch.zeros(n, n))
        self.eps = 1e-6         # the Sinkhorn's

    def forward(self, X):
        B, T, n = X.shape[0], X.shape[1], self.n
        mixes = self.fn(F.rms_norm(X.flatten(-2), (self.nd,)))
        pre = torch.sigmoid(mixes[..., :n] * self.alpha_pre + self.base_pre) + 1e-6
        post = 2 * torch.sigmoid(mixes[..., n:2 * n] * self.alpha_post + self.base_post)
        res = mixes[..., 2 * n:].reshape(B, T, n, n) * self.alpha_res + self.base_res
        return pre, post, sinkhorn(res, 20, self.eps)


@torch.compiler.disable
def sparse_swiglu_route(x, scores, k, w_gate, w_up, w_down, scale=1.0, bias=None):
    """`route` (normalised) over SwiGLU experts w_down silu(w_gate x) * (w_up x), computing only the selected ones."""
    selected = (scores if bias is None else scores + bias).detach().topk(k, dim=-1).indices
    weights = scores.gather(-1, selected)
    weights = (weights / weights.sum(-1, keepdim=True) * scale).reshape(-1, k)
    flat, selected = x.reshape(-1, x.shape[-1]), selected.reshape(-1, k)
    out = torch.zeros_like(flat)
    for expert in range(w_gate.shape[0]):
        token, slot = torch.where(selected == expert)
        member = flat.index_select(0, token)
        value = F.linear(F.silu(F.linear(member, w_gate[expert])) * F.linear(member, w_up[expert]), w_down[expert])
        out.index_add_(0, token, (value * weights[token, slot, None]).to(out.dtype))
    return out.view_as(x)


class MoE(nn.Module):
    """DeepSeekMoE: sqrt(softplus) router, top-k normalised x route_scale, SwiGLU experts, one shared expert."""

    def __init__(self, d: int, experts: int, granularity: int = 1, k: int = 2, scale: float = 1.5,
                 sparse_moe: bool = False, balancer: bool = False):
        super().__init__()
        active_width = d // 2
        if isinstance(granularity, bool) or not isinstance(granularity, int) or granularity <= 0:
            raise ValueError(f"DeepSeek MoE: granularity must be a positive integer, got {granularity!r}")
        if active_width == 0 or active_width % granularity:
            raise ValueError(
                f"DeepSeek MoE: granularity {granularity} must exactly divide active width {active_width}")
        routed_ff = active_width // granularity
        shared_ff = d // 2
        experts, k = experts * granularity, k * granularity
        self.router = nn.Linear(d, experts, bias=False)
        self.w_gate = nn.Parameter(torch.randn(experts, routed_ff, d) / d ** 0.5)
        self.w_up = nn.Parameter(torch.randn(experts, routed_ff, d) / d ** 0.5)
        self.w_down = nn.Parameter(torch.randn(experts, d, routed_ff) / routed_ff ** 0.5)
        self.register_buffer("balance", torch.zeros(experts))
        self.shared_gate = nn.Linear(d, shared_ff, bias=False)
        self.shared_up = nn.Linear(d, shared_ff, bias=False)
        self.shared_down = nn.Linear(shared_ff, d, bias=False)
        self.k, self.scale = k, scale
        self.sparse_moe = sparse_moe
        self.balancer = balancer
        self.load = None            # each expert's tokens since the last `rebalance`
        self.balance_loss = None

    def _chosen(self, ranked):
        """(..., N) 0 / 1: the top-k members of ``ranked``."""
        return F.one_hot(ranked.detach().topk(self.k, dim=-1).indices, ranked.shape[-1]).sum(-2)

    def _observe(self, scores):
        """A training forward's part of the balancing (scores (B, T, N)): the expert loads of the executed selection
        (top-k of scores + bias) added to `load`, and the sequence-wise balance loss alpha sum_i f_i P_i with f_i =
        N / (k T) sum_t 1[i in the top-k of the unbiased scores at t] (as docs/papers/deepseek_v3.md §4 writes it)
        and P_i = (1 / T) sum_t s_it / sum_j s_jt, averaged over the sequences (the replica's choice)."""
        experts = scores.shape[-1]
        counts = self._chosen(scores + self.balance).sum((0, 1))
        self.load = counts if self.load is None else self.load + counts
        frequency = self._chosen(scores).float().mean(1) * (experts / self.k)
        share = (scores.float() / scores.float().sum(-1, keepdim=True)).mean(1)
        self.balance_loss = BALANCE_WEIGHT * (frequency * share).sum(-1).mean()

    @torch.no_grad()
    def rebalance(self):
        """The auxiliary-loss-free bias update, after an optimizer step (docs/papers/noaux_tc.md §2): b_i +=
        `BIAS_SPEED` sign(e_i), e_i = the mean load of the step's tokens minus expert i's."""
        load = self.load.to(self.balance.dtype)
        self.balance += BIAS_SPEED * torch.sign(load.mean() - load)
        self.load = None

    def forward(self, x):
        scores = sqrt_softplus(self.router(x))
        if self.balancer and self.training:
            self._observe(scores)
        if self.sparse_moe:
            routed = sparse_swiglu_route(x, scores, self.k, self.w_gate, self.w_up, self.w_down, self.scale,
                                         self.balance)
            return routed + self.shared_down(F.silu(self.shared_gate(x)) * self.shared_up(x))
        hidden = F.silu(grouped_linear(x, self.w_gate)) * grouped_linear(x, self.w_up)
        routed = route(scores, grouped_linear(hidden, self.w_down, batched=True), self.k, normalize=True,
                       scale=self.scale, bias=self.balance)
        return routed + self.shared_down(F.silu(self.shared_gate(x)) * self.shared_up(x))



class GroupedOutput(nn.Module):
    """V4's grouped output projection: the heads split into groups, each group's concatenated head outputs projected
    by its own matrix to rank r (no nonlinearity), the groups concatenated and projected to the model width."""

    def __init__(self, heads: int, d: int, dims: Dims):
        super().__init__()
        self.groups, per = dims.groups, heads * dims.head_dim // dims.groups
        rank = d // 4                       # a power law in width (a clamp would be refused by the trace's third build)
        self.wo_a = nn.Parameter(torch.randn(self.groups, rank, per) / per ** 0.5)
        self.wo_b = nn.Linear(self.groups * rank, d, bias=False)

    def forward(self, y):                   # y: (B, T, heads * HEAD_DIM)
        B, T = y.shape[0], y.shape[1]
        z = grouped_linear(y.view(B, T, self.groups, -1), self.wo_a, batched=True)
        return self.wo_b(z.reshape(B, T, -1))


class Indexer(nn.Module):
    """The lightning indexer: I_ts = sum_h w_th ReLU(q_th . k_s), its keys the compressed entries of its own pooled
    projection (V4) or a projection of the main compressed KV (V4.1); input detached, scores restricted to complete
    earlier blocks (floor(t / r) > i at every ratio: at ratio 1 the earlier positions, the current one the near
    window's) and fed to an objective of their own."""

    def __init__(self, latent: int, d: int, own_keys: bool, ratio: int, dims: Dims, headwise_muon: bool):
        super().__init__()
        self.dims = dims
        self.headwise_muon = headwise_muon
        self.wq = (nn.Parameter(torch.randn(dims.index_heads, dims.index_dim, latent) / latent ** 0.5) if headwise_muon
                   else nn.Linear(latent, dims.index_heads * dims.index_dim, bias=False))
        self.weights = nn.Linear(d, dims.index_heads, bias=False)
        self.ratio, self.own_keys = ratio, own_keys
        if own_keys:
            self.wk = nn.Linear(d, dims.index_dim, bias=False)
            self.wgate = nn.Linear(d, dims.index_dim, bias=False)
        else:
            self.wk = nn.Linear(dims.head_dim, dims.index_dim, bias=False)

    def forward(self, qr, x, kv_c):
        B, T = x.shape[0], x.shape[1]
        di = self.dims
        qr = qr.detach()
        q = (grouped_linear(qr, self.wq) if self.headwise_muon
             else self.wq(qr).view(B, T, di.index_heads, di.index_dim))
        q = F.rms_norm(q, (di.index_dim,)).transpose(1, 2)
        if self.own_keys:
            xd = x.detach()
            k = F.rms_norm(pool(self.wk(xd), self.wgate(xd), self.ratio), (di.index_dim,))
        else:
            k = F.rms_norm(self.wk(kv_c.detach()), (di.index_dim,))
        scores = (q @ k[:, None].transpose(-1, -2) * di.index_dim ** -0.5).relu()        # (B, H_I, T, T_c)
        w = self.weights(x.detach())                                                   # (B, T, H_I)
        index = mix(w[:, :, None, :], scores.permute(0, 2, 3, 1))                      # (B, T, T_c)
        return objective(keymask(index, "blocks", block=self.ratio))


class CompressedAttention(nn.Module):
    """One attention sublayer (see the module docstring). ``ratio``: compression ratio (1: the raw positions);
    ``topk``: the number of compressed entries the indexer selects (None: all visible ones, HCA); ``overlap`` and
    ``bias``: V4 CSA's overlapped pooling and positional bias; ``index_own_keys``: V4's indexer with its own pooled
    keys (else V4.1's projection of the main compressed KV); ``external_kv``: the compressed KV is given (V4.1's
    decoder: projected once from the encoder's final state)."""

    def __init__(self, d: int, ratio: int, topk: int | None, overlap: bool = False, bias: bool = False,
                 index_own_keys: bool = True, external_kv: bool = False, dims: Dims = Dims(),
                 indexer_loss: bool = False, headwise_muon: bool = False):
        super().__init__()
        self.dims = dims
        self.heads = d // dims.head_dim
        latent = d // 2
        self.ratio, self.topk, self.overlap, self.external = ratio, topk, overlap, external_kv
        self.compute_indexer_loss = indexer_loss
        self.indexer_kl = None
        self.wq_a, self.q_norm = nn.Linear(d, latent, bias=False), nn.RMSNorm(latent)
        self.headwise_muon = headwise_muon
        self.wq_b = (nn.Parameter(torch.randn(self.heads, dims.head_dim, latent) / latent ** 0.5) if headwise_muon
                     else nn.Linear(latent, self.heads * dims.head_dim, bias=False))
        self.wkv, self.kv_norm = nn.Linear(d, dims.head_dim, bias=False), nn.RMSNorm(dims.head_dim)
        if not external_kv:
            coff = 2 if overlap else 1
            self.wkv_c = nn.Linear(d, coff * dims.head_dim, bias=False)
            self.wgate_c = nn.Linear(d, coff * dims.head_dim, bias=False)
            self.ape = nn.Parameter(torch.zeros(ratio, coff * dims.head_dim)) if bias else None
            self.c_norm = nn.RMSNorm(dims.head_dim)
        self.indexer = Indexer(latent, d, index_own_keys, ratio, dims, headwise_muon) if topk is not None else None
        self.sink = nn.Parameter(torch.zeros(self.heads))
        self.out = GroupedOutput(self.heads, d, dims)

    def forward(self, x, kv_c=None):
        B, T, _ = x.shape
        qr = self.q_norm(self.wq_a(x))
        d = self.dims
        q = (grouped_linear(qr, self.wq_b) if self.headwise_muon
             else self.wq_b(qr).view(B, T, self.heads, d.head_dim))
        q = F.rms_norm(q, (d.head_dim,))
        q_nope, q_rope = q.split([d.head_dim - d.rotary_dim, d.rotary_dim], dim=-1)
        q = torch.cat([q_nope, rotary(q_rope)], dim=-1).transpose(1, 2)
        kv = self.kv_norm(self.wkv(x))
        kv_nope, kv_rope = kv.split([d.head_dim - d.rotary_dim, d.rotary_dim], dim=-1)
        kv = torch.cat([kv_nope, rotary(kv_rope)], dim=-1)
        if not self.external:
            kv_c = self.c_norm(pool(self.wkv_c(x), self.wgate_c(x), self.ratio, self.ape, overlap=self.overlap))
            kv_c_nope, kv_c_rope = kv_c.split([d.head_dim - d.rotary_dim, d.rotary_dim], dim=-1)
            kv_c = torch.cat([kv_c_nope, rotary(kv_c_rope, position_scale=self.ratio)], dim=-1)
        scale = d.head_dim ** -0.5
        near = keymask(q @ kv[:, None].transpose(-1, -2) * scale, "window", count=d.window)
        far = q @ kv_c[:, None].transpose(-1, -2) * scale
        if self.indexer is not None:
            index = self.indexer(qr, x, kv_c)
            far = keymask(far, "topk", count=self.topk, selector=index)
        else:
            far = keymask(far, "blocks", block=self.ratio)
        probs = sink_softmax(torch.cat([near, far], dim=-1), self.sink)
        if self.compute_indexer_loss and self.indexer is not None:
            selected = torch.isfinite(far[:, 0])
            valid = selected.any(dim=-1)
            p = probs[..., near.shape[-1]:].sum(dim=1).detach()
            p = p / p.sum(dim=-1, keepdim=True).clamp_min(torch.finfo(p.dtype).tiny)
            q = torch.softmax(index.masked_fill(~selected, -torch.inf), dim=-1)
            tiny = torch.finfo(p.dtype).tiny
            terms = torch.where(
                selected,
                p * (p.clamp_min(tiny).log() - q.clamp_min(tiny).log()),
                torch.zeros_like(p),
            ).sum(-1)
            self.indexer_kl = terms[valid].sum() / valid.sum().clamp_min(1)     # no valid row: 0, not NaN
        values = torch.cat([kv, kv_c], dim=1)[:, None]
        y = (probs @ values).transpose(1, 2)
        y_nope, y_rope = y.split([d.head_dim - d.rotary_dim, d.rotary_dim], dim=-1)
        y = torch.cat([y_nope, rotary(y_rope, inverse=True)], dim=-1).reshape(B, T, -1)
        return self.out(y)


class Sublayer(nn.Module):
    """One mHC sublayer: X' = B X + C (x) F(norm(A X))."""

    def __init__(self, d: int, body: nn.Module):
        super().__init__()
        self.hc, self.norm, self.body = HyperConnection(STREAMS, d), nn.RMSNorm(d), body

    def forward(self, X, *extra):
        pre, post, comb = self.hc(X)
        return hyper_residual(X, comb, post, self.body(self.norm(mix(pre, X)), *extra))


class V4Block(nn.Module):
    """A CSA layer and an HCA layer (V4 alternates them), each an attention and a MoE mHC sublayer; without
    ``hca_moe`` the HCA layer has no MoE (the reduced replica: moe2 repeats moe1's sublayer kind)."""

    def __init__(self, d: int, experts: int, granularity: int, dims: Dims, sparse_moe: bool,
                 indexer_loss: bool, hca_moe: bool = True, balancer: bool = False):
        super().__init__()
        self.csa = Sublayer(d, CompressedAttention(d, ratio=4, topk=2, overlap=True, bias=True, dims=dims,
                                                   indexer_loss=indexer_loss))
        self.moe1 = Sublayer(d, MoE(d, experts, granularity, sparse_moe=sparse_moe, balancer=balancer))
        self.hca = Sublayer(d, CompressedAttention(d, ratio=16, topk=None, bias=True, dims=dims))
        self.moe2 = (Sublayer(d, MoE(d, experts, granularity, sparse_moe=sparse_moe, balancer=balancer))
                     if hca_moe else None)

    def forward(self, X):
        X = self.hca(self.moe1(self.csa(X)))
        return X if self.moe2 is None else self.moe2(X)


class Collapse(nn.Module):
    """The streams collapsed by a sigmoid-weighted mix (V4's hc_head)."""

    def __init__(self, d: int):
        super().__init__()
        self.nd = STREAMS * d
        self.fn = nn.Linear(STREAMS * d, STREAMS, bias=False)
        self.alpha = nn.Parameter(torch.full((1,), 0.01))
        self.base = nn.Parameter(torch.zeros(STREAMS))

    def forward(self, X):
        pre = torch.sigmoid(self.fn(F.rms_norm(X.flatten(-2), (self.nd,))) * self.alpha + self.base) + 1e-6
        return mix(pre, X)


class DeepSeekV4(nn.Module):
    def __init__(self, width: int = 64, depth: int = 1, experts: int = 4, granularity: int = 1, vocab: int = 256,
                 dims: Dims = Dims(), sparse_moe: bool = False, indexer_loss: bool = False, hca_moe: bool = True,
                 balancer: bool = False):
        super().__init__()
        self.embed = nn.Embedding(vocab, width)
        self.blocks = nn.ModuleList([V4Block(width, experts, granularity, dims, sparse_moe, indexer_loss, hca_moe,
                                             balancer)
                                     for _ in range(depth)])
        self.collapse, self.norm = Collapse(width), nn.RMSNorm(width)
        self.head = nn.Linear(width, vocab, bias=False)

    def forward(self, idx):
        X = self.embed(idx).unsqueeze(2).expand(-1, -1, STREAMS, -1)
        for block in self.blocks:
            X = block(X)
        return self.head(self.norm(self.collapse(X)))


# ----- DeepSeek-V4.1-Flash: causal encoder-decoder with CSA2 and cross-layer KV reuse --------------------------------

class V41EncoderBlock(nn.Module):
    def __init__(self, d: int, experts: int, granularity: int, dims: Dims, sparse_moe: bool,
                 indexer_loss: bool, headwise_muon: bool = False, balancer: bool = False):
        super().__init__()
        self.attn = Sublayer(d, CompressedAttention(d, ratio=2, topk=dims.topk_encoder, index_own_keys=False,
                                                    dims=dims, indexer_loss=indexer_loss, headwise_muon=headwise_muon))
        self.moe = Sublayer(d, MoE(d, experts, granularity, sparse_moe=sparse_moe, balancer=balancer))

    def forward(self, X):
        return self.moe(self.attn(X))


class V41DecoderBlock(nn.Module):
    """A decoder layer: its own window over its own KV, and the top-k of the shared global KV (projected once from the
    final encoder state) chosen by its own indexer query (CSA2 "Reindex")."""

    def __init__(self, d: int, experts: int, granularity: int, dims: Dims, sparse_moe: bool,
                 indexer_loss: bool, headwise_muon: bool = False, balancer: bool = False):
        super().__init__()
        self.attn = Sublayer(d, CompressedAttention(d, ratio=1, topk=dims.topk_decoder, index_own_keys=False,
                                                    external_kv=True, dims=dims, indexer_loss=indexer_loss,
                                                    headwise_muon=headwise_muon))
        self.moe = Sublayer(d, MoE(d, experts, granularity, sparse_moe=sparse_moe, balancer=balancer))

    def forward(self, X, kv_global):
        return self.moe(self.attn(X, kv_global))


class DeepSeekV41(nn.Module):
    def __init__(self, width: int = 64, depth: int = 1, experts: int = 4, granularity: int = 1, vocab: int = 256,
                 dims: Dims = Dims(), sparse_moe: bool = False, indexer_loss: bool = False,
                 headwise_muon: bool = False, balancer: bool = False):
        super().__init__()
        self.embed = nn.Embedding(vocab, width)
        self.dims = dims
        self.enc = nn.ModuleList([V41EncoderBlock(width, experts, granularity, dims, sparse_moe, indexer_loss,
                                                  headwise_muon=headwise_muon, balancer=balancer)
                                  for _ in range(depth)])
        self.enc_collapse, self.enc_norm = Collapse(width), nn.RMSNorm(width)
        self.wkv_global = nn.Linear(width, dims.head_dim, bias=False)
        self.kv_global_norm = nn.RMSNorm(dims.head_dim)
        self.dec = nn.ModuleList([V41DecoderBlock(width, experts, granularity, dims, sparse_moe, indexer_loss,
                                                  headwise_muon=headwise_muon, balancer=balancer)
                                  for _ in range(depth)])
        self.collapse, self.norm = Collapse(width), nn.RMSNorm(width)
        self.head = nn.Linear(width, vocab, bias=False)

    def forward(self, idx):
        X = self.embed(idx).unsqueeze(2).expand(-1, -1, STREAMS, -1)
        for block in self.enc:
            X = block(X)
        kv_global = self.kv_global_norm(self.wkv_global(self.enc_norm(self.enc_collapse(X))))
        kv_global_nope, kv_global_rope = kv_global.split(
            [self.dims.head_dim - self.dims.rotary_dim, self.dims.rotary_dim], dim=-1)
        kv_global = torch.cat([kv_global_nope, rotary(kv_global_rope)], dim=-1)
        for block in self.dec:
            X = block(X, kv_global)
        return self.head(self.norm(self.collapse(X)))
