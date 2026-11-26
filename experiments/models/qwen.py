"""Miniature Qwen3.8-Flash-Next replica (docs/papers/qwen38_flash_next.md), in plain PyTorch calling the engine's
torch-level primitives so it traces through `tensor_engine.frontend` along width, depth and experts.

Kept from the released model (HF ``qwen4_exp`` and the technical report; shapes scaled down, sizes fixed in the real
model stay fixed: head dims, the indexer's heads, block size and token budget, n_r = 4 branches, top-k):
* the 3 : 1 hybrid: a block is 3 Gated DeltaNet layers and 1 attention layer, each followed by a MoE (report Fig. 1);
* Gated DeltaNet (report Eqs. 6-11): per-head q / k / v projections (Muon splits the GDN input projection per head,
  report Section 3.1), 3 value heads per key head, short causal convolutions + SiLU, L2-normalised q / k,
  beta = sigmoid(W_b x), a decay per value head, the delta rule, a head-wise RMSNorm (gain initialised to 1) times a
  sigmoid output gate, the output projection;
* attention (HF `Qwen4ExpTextAttention`): per-head queries with their sigmoid output gate, GQA keys and values,
  zero-centred per-head q / k RMSNorm, partial RoPE (a quarter of the head); ``qsa=False`` dense, as in pre-training;
  ``qsa=True`` adds QSA (report Eqs. 12-16): an indexer (an MQA of fixed heads and one key head, zero-centred RMSNorm,
  keys pooled over blocks of r, ReLU scores summed over heads over sqrt(d_I), fed to `objective` as its KL
  distillation) whose block scores pick the top K / r blocks, expanded to their K tokens (`keymask`'s grouped top-k),
  joined by a causal window of r keys for the incomplete block's tail;
* MoE in every layer: softmax router, top-k renormalised, SwiGLU experts of width d / 4, one shared SwiGLU expert of
  width d / 4 scaled by a sigmoid scalar gate;
* Gated Residual (report Eqs. 30-34): the embedding repeated into 4 branches; per sublayer a per-branch RMSNorm with a
  zero-centred gain, an elementwise read gate sigmoid(W_u SiLU(W_d vec R / n_r)) of rank d / 8, the mean of the gated
  branches as the sublayer's input (no pre-norm), a write 2 sigmoid(W_w vec R / n_r) per branch; a final read without
  a write before the head (no final norm).

Stand-ins, each for a frontend refusal (docs/todo.md P0.10.3): `bounded_decay(W_a x + b)` (b = -4, as
`experiments.models.llama`) for GDN's exp(-e^A softplus(W_a x + b)) (A dropped, b = 1 in HF); the window's keys may repeat
selected ones (QSA attends to each once), and a block is selectable once the next begins (QSA: once complete). Head
counts grow with width at fixed head dims (KV heads half the query heads); inits are the engine's to derive, not HF's
N(0, 0.02). The q / k / v projections the source fuses but splits per head before Muon (report Section 3.1) are
per-head stacks, the structure the engine reads that split from (`param_geometry`); GR's W_u, the output gates and
the indexer's key are plain linears as in the source. The n-gram embedding (HF `Qwen4ExpTextNGramEmbedding` /
`PLELayer`, report Section 2.3.1): bigram and trigram heads hashing the EOS-padded shifted ids into one table, the key /
value projections and the sigmoid gate, applied to the branches before the first block (HF: before layer 2; the blocks
are the depth stack); stand-ins: no reset of the shift at each EOS (data-dependent), the gate without its signed square
root (clamp_min is refused), no dilated conv of the gated value (zero init: exact at init; its layout is refused).
Left out: MTP (not in the released code), vision.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from experiments.models.llama import DECAY_BIAS
from tensor_engine.activations import bounded_decay
from tensor_engine.primitives.grouped import grouped_linear
from tensor_engine.primitives.keymask import keymask, objective
from tensor_engine.primitives.pool import pool
from tensor_engine.primitives.rope import rotary
from tensor_engine.primitives.route import route
from tensor_engine.primitives.shortconv import short_conv
from tensor_engine.torch_ops import delta_rule

BRANCHES = 4
HEAD_DIM = 16           # attention head dim (real: 256)
ROTARY_DIM = 4          # partial RoPE, a quarter of the head (real: 64 of 256)
KV_GROUP = 2            # query heads per KV head (real: 12)
LINEAR_DIM = 16         # GDN key / value head dim (real: 128)
LINEAR_KEY_WIDTH = 32   # model width per GDN key head (real: 2560 / 16 = 160)
V_PER_K = 3             # GDN value heads per key head (real: 48 / 16)
KERNEL = 4              # GDN short-conv kernel
INDEX_HEADS = 2         # indexer query heads (real: 4)
INDEX_DIM = 8           # indexer head dim (real: 128)
INDEX_ROTARY = 4        # indexer partial RoPE (real: 64 of 128)
BLOCK = 4               # indexer compression ratio r
BUDGET = 16             # token budget K (real: 2048): K / r selected blocks
TOP_K = 2               # active routed experts (real: 10 of 512)
NGRAM = 3               # n-gram order: bigram and trigram heads (real: 3)
NGRAM_HEADS = 2         # hashed heads per order (real: 8)
NGRAM_TABLE = 64        # the heads' table sizes: the primes after it (real: after 2e7)
EOS = 1                 # the pad id of the shifted ids (HF: eos_token_id)
# odd multipliers of the ids at shifts 0, 1, 2 (HF: `_build_layer_multipliers`'s splitmix64 draws)
NGRAM_MULTIPLIERS = (24857437343745483, 5635546349693731, 15363441739855483)


def per_head(d_in: int, heads: int, dim: int) -> nn.Parameter:
    """A stack of per-head (dim x d_in) matrices (Muon orthogonalises each head's block on its own)."""
    return nn.Parameter(torch.randn(heads, dim, d_in) / d_in ** 0.5)


def zero_centred(x: torch.Tensor, gain: torch.Tensor) -> torch.Tensor:
    """RMSNorm over the last dim times (1 + gain), the gain initialised to 0 (report Section 2.1.1); ``gain`` has the
    normed dim last (a group RMSNorm with a gain per group when it has more dims)."""
    return F.rms_norm(x, (x.shape[-1],)) * (1 + gain)


class GatedDeltaNet(nn.Module):
    def __init__(self, d: int):
        super().__init__()
        self.k_heads = d // LINEAR_KEY_WIDTH
        self.v_heads = V_PER_K * self.k_heads
        hk, hv = self.k_heads, self.v_heads
        self.wq, self.wk, self.wv = per_head(d, hk, LINEAR_DIM), per_head(d, hk, LINEAR_DIM), per_head(d, hv, LINEAR_DIM)
        self.q_conv, self.k_conv = (nn.Parameter(torch.randn(hk, LINEAR_DIM, KERNEL) / KERNEL ** 0.5) for _ in range(2))
        self.v_conv = nn.Parameter(torch.randn(hv, LINEAR_DIM, KERNEL) / KERNEL ** 0.5)
        self.b_proj, self.a_proj = nn.Linear(d, hv, bias=False), nn.Linear(d, hv, bias=False)
        self.decay_bias = nn.Parameter(torch.full((hv,), DECAY_BIAS))
        self.wz = nn.Linear(d, hv * LINEAR_DIM, bias=False)
        self.norm = nn.Parameter(torch.ones(LINEAR_DIM))
        self.o_proj = nn.Linear(hv * LINEAR_DIM, d, bias=False)

    def forward(self, x):
        B, T, _ = x.shape
        q = F.normalize(F.silu(short_conv(grouped_linear(x, self.wq), self.q_conv)), dim=-1)
        k = F.normalize(F.silu(short_conv(grouped_linear(x, self.wk), self.k_conv)), dim=-1)
        v = F.silu(short_conv(grouped_linear(x, self.wv), self.v_conv))
        q, k = q.repeat_interleave(V_PER_K, dim=2), k.repeat_interleave(V_PER_K, dim=2)
        beta = torch.sigmoid(self.b_proj(x))
        decay = bounded_decay(self.a_proj(x) + self.decay_bias)        # stands in for exp(-e^A softplus(.))
        y = F.rms_norm(delta_rule(q, k, v, decay, beta), (LINEAR_DIM,)) * self.norm
        gate = torch.sigmoid(self.wz(x).view(B, T, self.v_heads, LINEAR_DIM))
        return self.o_proj((gate * y).reshape(B, T, self.v_heads * LINEAR_DIM))


def partial_rope(x: torch.Tensor, rotary_dim: int, position_scale: float = 1) -> torch.Tensor:
    """RoPE on the first ``rotary_dim`` features of the last dim (HF `apply_rotary_pos_emb`)."""
    rope, rest = x.split([rotary_dim, x.shape[-1] - rotary_dim], dim=-1)
    return torch.cat([rotary(rope, position_scale=position_scale), rest], dim=-1)


class Indexer(nn.Module):
    """QSA's compressed lightweight indexer: I_tb = sum_h ReLU(q_th . k_b) / sqrt(d_I) over the complete blocks b of
    r keys (average-pooled raw keys, RMSNorm, RoPE at the block's start); scores fed to an objective of their own."""

    def __init__(self, d: int):
        super().__init__()
        self.wq = per_head(d, INDEX_HEADS, INDEX_DIM)
        self.wk = nn.Linear(d, INDEX_DIM, bias=False)
        self.q_norm, self.k_norm = nn.Parameter(torch.zeros(INDEX_DIM)), nn.Parameter(torch.zeros(INDEX_DIM))

    def forward(self, x):
        q = zero_centred(grouped_linear(x, self.wq), self.q_norm)
        q = partial_rope(q, INDEX_ROTARY).transpose(1, 2)                             # (B, H_I, T, d_I)
        k = self.wk(x)
        k = pool(k, torch.zeros_like(k), BLOCK)                     # the block average (B, T / r, d_I)
        k = partial_rope(zero_centred(k, self.k_norm), INDEX_ROTARY, position_scale=BLOCK)
        scores = (q @ k[:, None].transpose(-1, -2)).relu().sum(dim=1) * INDEX_DIM ** -0.5     # (B, T, T / r)
        return objective(keymask(scores, "blocks", block=BLOCK))


class Attention(nn.Module):
    def __init__(self, d: int, qsa: bool):
        super().__init__()
        self.heads = d // HEAD_DIM
        self.kv_heads = self.heads // KV_GROUP
        self.wq, self.wg = per_head(d, self.heads, HEAD_DIM), nn.Linear(d, self.heads * HEAD_DIM, bias=False)
        self.wk, self.wv = per_head(d, self.kv_heads, HEAD_DIM), per_head(d, self.kv_heads, HEAD_DIM)
        self.q_norm, self.k_norm = nn.Parameter(torch.zeros(HEAD_DIM)), nn.Parameter(torch.zeros(HEAD_DIM))
        self.o_proj = nn.Linear(self.heads * HEAD_DIM, d, bias=False)
        self.indexer = Indexer(d) if qsa else None

    def forward(self, x):
        B, T, _ = x.shape
        q = partial_rope(zero_centred(grouped_linear(x, self.wq), self.q_norm), ROTARY_DIM).transpose(1, 2)
        k = partial_rope(zero_centred(grouped_linear(x, self.wk), self.k_norm), ROTARY_DIM)
        k = k.repeat_interleave(KV_GROUP, dim=2).transpose(1, 2)
        v = grouped_linear(x, self.wv).repeat_interleave(KV_GROUP, dim=2).transpose(1, 2)
        if self.indexer is None:
            y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        else:
            scores = q @ k.transpose(-1, -2) * HEAD_DIM ** -0.5
            near = keymask(scores, "window", count=BLOCK)
            far = keymask(scores, "topk", count=BUDGET // BLOCK, block=BLOCK, selector=self.indexer(x))
            y = torch.softmax(torch.cat([near, far], dim=-1), dim=-1) @ torch.cat([v, v], dim=-2)
        gate = torch.sigmoid(self.wg(x).view(B, T, self.heads, HEAD_DIM))
        return self.o_proj((gate * y.transpose(1, 2)).reshape(B, T, self.heads * HEAD_DIM))


class MoE(nn.Module):
    """Softmax router, top-k renormalised, SwiGLU experts; one shared expert behind a sigmoid scalar gate."""

    def __init__(self, d: int, experts: int, k: int = TOP_K):
        super().__init__()
        ff, self.k = d // 4, k
        self.router = nn.Linear(d, experts, bias=False)
        self.w_gate = nn.Parameter(torch.randn(experts, ff, d) / d ** 0.5)
        self.w_up = nn.Parameter(torch.randn(experts, ff, d) / d ** 0.5)
        self.w_down = nn.Parameter(torch.randn(experts, d, ff) / ff ** 0.5)
        self.shared_gate = nn.Linear(d, d // 4, bias=False)
        self.shared_up = nn.Linear(d, d // 4, bias=False)
        self.shared_down = nn.Linear(d // 4, d, bias=False)
        self.shared_scale = nn.Linear(d, 1, bias=False)

    def forward(self, x):
        scores = torch.softmax(self.router(x), dim=-1)
        hidden = F.silu(grouped_linear(x, self.w_gate)) * grouped_linear(x, self.w_up)
        routed = route(scores, grouped_linear(hidden, self.w_down, batched=True), self.k, normalize=True)
        shared = self.shared_down(F.silu(self.shared_gate(x)) * self.shared_up(x))
        return routed + torch.sigmoid(self.shared_scale(x)) * shared


class GatedResidual(nn.Module):
    """GR's read x = mean_i G_i * RMSNorm(R_i) and, with ``write``, its per-branch write scalars s = 2 sigmoid(.)."""

    def __init__(self, d: int, write: bool = True):
        super().__init__()
        nd = BRANCHES * d
        self.gain = nn.Parameter(torch.zeros(BRANCHES, d))
        self.down = nn.Linear(nd, d // 8, bias=False)
        self.up = nn.Linear(d // 8, nd, bias=False)
        self.write = nn.Linear(nd, BRANCHES, bias=False) if write else None

    def forward(self, R):
        normed = zero_centred(R, self.gain)
        flat = normed.flatten(-2)
        gate = torch.sigmoid(self.up(F.silu(self.down(flat) / BRANCHES))).unflatten(-1, R.shape[-2:])
        x = (gate * normed).mean(dim=-2)
        return x if self.write is None else (x, 2 * torch.sigmoid(self.write(flat) / BRANCHES))


class Sublayer(nn.Module):
    """R'_i = R_i + s_i F(x), reading and writing through its own GR."""

    def __init__(self, d: int, body: nn.Module):
        super().__init__()
        self.gr, self.body = GatedResidual(d), body

    def forward(self, R):
        x, s = self.gr(R)
        return R + s.unsqueeze(-1) * self.body(x).unsqueeze(-2)


class Layer(nn.Module):
    def __init__(self, d: int, mixer: nn.Module, experts: int):
        super().__init__()
        self.mixer, self.moe = Sublayer(d, mixer), Sublayer(d, MoE(d, experts))

    def forward(self, R):
        return self.moe(self.mixer(R))


class Block(nn.Module):
    """``gdn_layers`` Gated DeltaNet layers and one attention layer (real: 3 : 1)."""

    def __init__(self, d: int, experts: int, qsa: bool, gdn_layers: int = 3):
        super().__init__()
        self.layers = nn.ModuleList([Layer(d, GatedDeltaNet(d), experts) for _ in range(gdn_layers)]
                                    + [Layer(d, Attention(d, qsa), experts)])

    def forward(self, R):
        for layer in self.layers:
            R = layer(R)
        return R


def _primes_after(start: int, count: int) -> list[int]:
    primes, k = [], start
    while len(primes) < count:
        k += 1
        if all(k % p for p in range(2, int(k ** 0.5) + 1)):
            primes.append(k)
    return primes


class NGramEmbedding(nn.Module):
    """HF `Qwen4ExpTextNGramEmbedding`: per order n, the XOR of the ids at shifts 0..n-1 (EOS-padded) times odd
    multipliers, modulo each head's prime table size and offset into one table; the heads' rows concatenated."""

    def __init__(self, d: int):
        super().__init__()
        self.sizes = _primes_after(NGRAM_TABLE - 1, (NGRAM - 1) * NGRAM_HEADS)
        self.offsets = [sum(self.sizes[:k]) for k in range(len(self.sizes))]
        self.register_buffer("multipliers", torch.tensor(NGRAM_MULTIPLIERS))
        self.table = nn.Embedding(sum(self.sizes), d // len(self.sizes))

    def forward(self, idx):
        shifted = [idx] + [F.pad(idx, (s, 0), value=EOS)[:, :-s] for s in range(1, NGRAM)]
        heads = []
        for n in range(2, NGRAM + 1):
            mixed = shifted[0] * self.multipliers[0]
            for s in range(1, n):
                mixed = mixed ^ shifted[s] * self.multipliers[s]
            for h in range(NGRAM_HEADS):
                k = (n - 2) * NGRAM_HEADS + h
                heads.append(self.table(mixed % self.sizes[k] + self.offsets[k]))
        return torch.cat(heads, dim=-1)


class NGramInjection(nn.Module):
    """HF `Qwen4ExpTextPLELayer`: the n-gram lookups projected to one value and one key per branch; each branch's
    normalised key against its normalised state, over sqrt(d), gates the value by a sigmoid; added to the branches."""

    def __init__(self, d: int):
        super().__init__()
        self.ngram = NGramEmbedding(d)
        self.key = per_head(d, BRANCHES, d)
        self.value = nn.Linear(d, d, bias=False)
        self.key_norm, self.query_norm = nn.Parameter(torch.zeros(BRANCHES, d)), nn.Parameter(torch.zeros(BRANCHES, d))

    def forward(self, R, idx):
        e = self.ngram(idx)
        key = zero_centred(grouped_linear(e, self.key), self.key_norm)
        gate = (key * zero_centred(R, self.query_norm)).sum(-1, keepdim=True) / R.shape[-1] ** 0.5
        return R + torch.sigmoid(gate) * self.value(e).unsqueeze(-2)


class QwenFlashNext(nn.Module):
    """``depth`` blocks of ``gdn_layers`` GDN layers and one attention layer (QSA with ``qsa``, else dense)."""

    def __init__(self, width: int = 64, depth: int = 1, experts: int = 4, vocab: int = 256, qsa: bool = False,
                 gdn_layers: int = 3, ngram: bool = False):
        super().__init__()
        self.embed = nn.Embedding(vocab, width)
        self.ngram = NGramInjection(width) if ngram else None
        self.blocks = nn.ModuleList([Block(width, experts, qsa, gdn_layers) for _ in range(depth)])
        self.read = GatedResidual(width, write=False)
        self.head = nn.Linear(width, vocab, bias=False)

    def forward(self, idx):
        R = self.embed(idx).unsqueeze(2).expand(-1, -1, BRANCHES, -1)
        if self.ngram is not None:
            R = self.ngram(R, idx)
        for block in self.blocks:
            R = block(R)
        return self.head(self.read(R))
