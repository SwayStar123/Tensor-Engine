"""The release Llama replica and the demos' hybrids (experiments/demos/PROTOCOL.md): one pre-norm skeleton whose blocks'
token mixers follow a layer pattern (GQA attention, Gated DeltaNet or Kimi Delta Attention, cycled over the depth);
embeddings, norms, the SwiGLU FFN, head and depth are shared.

``fast`` swaps in the training executor `chunked_delta_rule` for the torch-level `delta_rule` the frontend traces;
`experiments.release.arms.assert_fast_matches_reference` checks they agree.
"""
from functools import reduce
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from tensor_engine.activations import DECAY_LOG_FLOOR, bounded_decay
from tensor_engine.primitives.rope import rotary
from tensor_engine.primitives.shortconv import short_conv
from tensor_engine.torch_ops import delta_rule

MIXERS = ("attention", "gdn", "kda")
KERNEL = 4               # the delta mixers' short-convolution taps
DECAY_BIAS = -4.0        # the decay logit's constant init: retention exp(-5 sigmoid(-4)) ~ 0.91 per position
SCAN_CHUNK = 16          # `chunked_delta_rule`'s tile
# the delta mixers' output norm: a fixed eps, since o = β (q·k) v can vanish (position 0) and the default eps (the
# dtype's) would make float32 / bf16 training and the float64 check different functions, with gradients ∝ 1/rms(o)
OUTPUT_NORM_EPS = 1e-6
if SCAN_CHUNK * -DECAY_LOG_FLOOR >= math.log(torch.finfo(torch.float32).max):
    raise ValueError("a tile's inverse cumulative decay exp(-log Γ) would overflow float32")


class Attention(nn.Module):
    """Causal GQA attention (kv heads = heads / 4) with RoPE, optionally RMS-normalising queries and keys per head."""

    def __init__(self, width: int, head_dim: int, qk_norm: bool):
        super().__init__()
        self.heads = width // head_dim
        self.kv_heads = max(1, self.heads // 4)
        self.head_dim = head_dim
        self.qk_norm = qk_norm
        self.wq = nn.Linear(width, self.heads * head_dim, bias=False)
        self.wk = nn.Linear(width, self.kv_heads * head_dim, bias=False)
        self.wv = nn.Linear(width, self.kv_heads * head_dim, bias=False)
        self.wo = nn.Linear(self.heads * head_dim, width, bias=False)

    def forward(self, z):
        batch, seq, _ = z.shape
        q = self.wq(z).view(batch, seq, self.heads, self.head_dim)
        k = self.wk(z).view(batch, seq, self.kv_heads, self.head_dim)
        v = self.wv(z).view(batch, seq, self.kv_heads, self.head_dim)
        if self.qk_norm:
            q = F.rms_norm(q, (self.head_dim,))
            k = F.rms_norm(k, (self.head_dim,))
        q, k = rotary(q), rotary(k)
        y = F.scaled_dot_product_attention(
            q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2),
            is_causal=True, enable_gqa=True,
        )
        return self.wo(y.transpose(1, 2).reshape(batch, seq, -1))


class DeltaMixer(nn.Module):
    """Gated DeltaNet (``mixer="gdn"``: one decay per head) or Kimi Delta Attention (``"kda"``: a decay per key channel
    through a fixed rank-``head_dim`` bottleneck), otherwise identical (PROTOCOL.md "Model"). The decay bias is a
    constant 1-D parameter, an init the SP / μP arms read as constructed."""

    def __init__(self, width: int, head_dim: int, mixer: str, fast: bool):
        super().__init__()
        self.heads, self.head_dim, self.fast = width // head_dim, head_dim, fast
        inner = self.heads * head_dim
        self.wq, self.wk, self.wv = (nn.Linear(width, inner, bias=False) for _ in range(3))
        self.q_conv, self.k_conv, self.v_conv = (nn.Parameter(torch.randn(self.heads, head_dim, KERNEL) / KERNEL**0.5)
                                                 for _ in range(3))
        self.b_proj = nn.Linear(width, self.heads, bias=False)
        self.channel = mixer == "kda"
        if self.channel:
            self.f_down, self.f_up = nn.Linear(width, head_dim, bias=False), nn.Linear(head_dim, inner, bias=False)
        else:
            self.a_proj = nn.Linear(width, self.heads, bias=False)
        self.decay_bias = nn.Parameter(torch.full((inner if self.channel else self.heads,), DECAY_BIAS))
        self.g_proj = nn.Linear(width, inner, bias=False)
        self.wo = nn.Linear(inner, width, bias=False)

    def forward(self, z):
        batch, seq, _ = z.shape
        shape = (batch, seq, self.heads, self.head_dim)
        q = F.normalize(F.silu(short_conv(self.wq(z).view(shape), self.q_conv)), dim=-1)
        k = F.normalize(F.silu(short_conv(self.wk(z).view(shape), self.k_conv)), dim=-1)
        v = F.silu(short_conv(self.wv(z).view(shape), self.v_conv))
        beta = torch.sigmoid(self.b_proj(z))
        if self.channel:
            decay = bounded_decay(self.f_up(self.f_down(z)) + self.decay_bias).view(shape)
        else:
            decay = bounded_decay(self.a_proj(z) + self.decay_bias)
        o = F.rms_norm((chunked_delta_rule if self.fast else delta_rule)(q, k, v, decay, beta), (self.head_dim,),
                       eps=OUTPUT_NORM_EPS)
        gate = torch.sigmoid(self.g_proj(z)).view(shape)
        return self.wo((gate * o).reshape(batch, seq, -1))


def chunked_delta_rule(q, k, v, decay, beta):
    """`torch_ops.delta_rule` (erasing, decay and beta given) by tiles of SCAN_CHUNK positions: in a tile the writes
    solve one unit lower-triangular system (the WY form, from the tile's cumulative decay Γ), across tiles the state
    recurs. Computed in float32 at least, outside autocast; decay at least e^DECAY_LOG_FLOOR (`bounded_decay`), so
    Γ^-1 stays finite (the backward's largest term, a tile's sum of Γ^-1-scaled products, keeps ~400x headroom)."""
    batch, seq, heads, _ = q.shape
    chunk, out_dtype = SCAN_CHUNK, v.dtype
    if seq % chunk:
        raise ValueError(f"chunked_delta_rule: sequence {seq} is not a multiple of the tile {chunk}")
    tiles = seq // chunk
    dtype = reduce(torch.promote_types, (x.dtype for x in (q, k, v, decay, beta)), torch.float32)

    def tiled(x):    # (B, T, H, c) -> (B, H, tiles, chunk, c)
        return x.to(dtype).reshape(batch, tiles, chunk, heads, x.shape[-1]).permute(0, 3, 1, 2, 4)

    with torch.autocast(q.device.type, enabled=False):
        q, k, v, b = tiled(q), tiled(k), tiled(v), tiled(beta.unsqueeze(-1))
        log = tiled(decay.reshape(batch, seq, heads, -1)).log().cumsum(-2)          # log Γ_t within its tile
        up, down = log.exp(), (-log).exp()
        kd, ki, qd = k * up, k * down, q * up                                       # Γ_t k_t, Γ_t^-1 k_t, Γ_t q_t
        causal = torch.ones(chunk, chunk, dtype=torch.bool, device=q.device).tril()
        strict = causal.tril(-1)
        writes = b * (kd @ ki.transpose(-1, -2)).masked_fill(~strict, 0)            # β_t Γ_t k_t . Γ_s^-1 k_s, s < t
        system = torch.eye(chunk, dtype=dtype, device=q.device) + writes
        w = torch.linalg.solve_triangular(system, b * kd, upper=False, unitriangular=True)
        u0 = torch.linalg.solve_triangular(system, b * v, upper=False, unitriangular=True)
        reads = (qd @ ki.transpose(-1, -2)).masked_fill(~causal, 0)
        end = up[..., -1:, :]                                                        # Γ at the tile's last position
        carried = (ki * end).transpose(-1, -2)                                       # (Γ_end Γ_s^-1 k_s)^T
        state = torch.zeros(batch, heads, q.shape[-1], v.shape[-1], dtype=dtype, device=q.device)
        outs = []
        for i in range(tiles):
            u = u0[:, :, i] - w[:, :, i] @ state                                     # the tile's writes
            outs.append(qd[:, :, i] @ state + reads[:, :, i] @ u)
            state = end[:, :, i].transpose(-1, -2) * state + carried[:, :, i] @ u
        out = torch.stack(outs, 2).permute(0, 2, 3, 1, 4).reshape(batch, seq, heads, -1)
    return out.to(out_dtype)


class SwiGLU(nn.Module):
    def __init__(self, width: int):
        super().__init__()
        hidden = 11 * width // 4      # ~Llama's 8/3, exactly proportional to width so it traces as a power law
        self.w1 = nn.Linear(width, hidden, bias=False)
        self.w3 = nn.Linear(width, hidden, bias=False)
        self.w2 = nn.Linear(hidden, width, bias=False)

    def forward(self, z):
        return self.w2(F.silu(self.w1(z)) * self.w3(z))


class LlamaBlock(nn.Module):
    """``qk_norm`` applies to an attention mixer (the delta mixers L2-normalise q and k)."""

    def __init__(self, width: int, head_dim: int, qk_norm: bool, mixer: str = "attention", fast: bool = False):
        super().__init__()
        if width // head_dim == 0 or width % head_dim or width % 4:
            raise ValueError(f"Llama width {width} must be divisible by head_dim {head_dim} and by 4")
        if mixer not in MIXERS:
            raise ValueError(f"Llama mixer must be one of {MIXERS}, got {mixer!r}")
        self.attn_norm = nn.RMSNorm(width)
        self.mixer = (Attention(width, head_dim, qk_norm) if mixer == "attention"
                      else DeltaMixer(width, head_dim, mixer, fast))
        self.mlp_norm = nn.RMSNorm(width)
        self.mlp = SwiGLU(width)

    def forward(self, x):
        x = x + self.mixer(self.attn_norm(x))
        return x + self.mlp(self.mlp_norm(x))


def layer_mixers(mixers, depth):
    """Block i's mixer: the pattern ``mixers`` cycled over ``depth`` blocks, which must hold whole patterns."""
    if not mixers or depth % len(mixers):
        raise ValueError(f"Llama depth {depth} must be a positive multiple of the layer pattern {mixers!r}")
    return [mixers[i % len(mixers)] for i in range(depth)]


class Llama(nn.Module):
    """``mixers``: the layer pattern (`layer_mixers`); ("attention",) is the dense Llama."""

    def __init__(self, width: int, depth: int, vocab: int, seq: int, head_dim: int = 64, qk_norm: bool = True,
                 mixers: tuple = ("attention",), fast: bool = False):
        super().__init__()
        self.tok = nn.Embedding(vocab, width)
        self.blocks = nn.ModuleList([LlamaBlock(width, head_dim, qk_norm, mixer, fast)
                                     for mixer in layer_mixers(tuple(mixers), depth)])
        self.norm = nn.RMSNorm(width)
        self.out = nn.Linear(width, vocab, bias=False)

    def forward(self, idx):
        x = self.tok(idx)
        for block in self.blocks:
            x = block(x)
        return self.out(self.norm(x))
