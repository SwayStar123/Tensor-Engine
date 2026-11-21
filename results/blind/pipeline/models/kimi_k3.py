"""A miniature Kimi K3-style language model (scaled down; fixed sizes stay fixed: head dim, KV latent rank, decay rank,
short-conv kernel, top-k per granularity):
* the 3 : 1 hybrid: a block is 3 KDA layers and 1 Gated-MLA layer;
* KDA: per-head q / k / v projections (stacks of independent per-head matrices), short causal convolutions + SiLU,
  L2-normalised q / k, a sigmoid write strength, a low-rank decay logit plus a per-head bias scaled by A (A = 1 at
  init) through the bounded decay exp(-5 sigmoid(.)), the gated delta-rule scan, a head-wise RMSNorm and a full-rank
  sigmoid output gate;
* Gated MLA: low-rank query latent, a fixed-rank KV latent, no positional encoding, per-head query / key / value
  up-projections, a full-rank channel-wise sigmoid output gate;
* LatentMoE: a down-projection to a latent of half the width, sigmoid router scores on the full width renormalised over
  the top-k, SiTU-GLU experts in the latent, an RMSNorm on the routed sum, the up-projection, plus 2 shared full-width
  SiTU-GLU experts; a non-gradient bias buffer for the selection (set outside the gradient by load balancing);
* SiTU-GLU everywhere (beta1 = 4, beta2 = 25);
* depth: Block Attention Residuals. Every sublayer reads a softmax mix over the depth stack (the embedding and each
  finished block's sum) and the current block's partial sum, with a zero-initialised pseudo-query per read; each block
  pushes its sum onto the stack; a final read feeds the output norm.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

HEAD_DIM = 16
KV_RANK = 16
DECAY_RANK = 8
KERNEL = 4
DECAY_LOG_FLOOR = -5.0          # the smallest log retention per position
DECAY_CAP = 1.0 - 2.0 ** -24    # the retention stays strictly below one in float32
KEY_EPS = 1e-12                 # the depth read's key RMS normalisation


# ----- functional pieces ----------------------------------------------------------------------------------------------

def situ(a, b, beta1: float = 4.0, beta2: float = 25.0):
    """SiTU-GLU's gate and up combined."""
    return (beta1 * torch.tanh(a / beta1) * torch.sigmoid(a)) * (beta2 * torch.tanh(b / beta2))


def per_head(d_in: int, heads: int, dim: int) -> nn.Parameter:
    """A stack of independent per-head (dim x d_in) matrices."""
    return nn.Parameter(torch.randn(heads, dim, d_in) / d_in ** 0.5)


def grouped_linear(x, weight, batched: bool = False):
    """A stack of independent matrices weight (G, out, in): y[..., g, :] = weight[g] @ x[..., :] (every member reads the
    same x) or, with ``batched``, weight[g] @ x[..., g, :] (each member reads its own input). Output (..., G, out)."""
    if batched:
        return torch.einsum("...gi,goi->...go", x, weight)
    return torch.einsum("...i,goi->...go", x, weight)


def bounded_decay(x):
    """Per-position retention in [e^-5, 1): exp(-5 sigmoid(x)), capped just below one."""
    return torch.minimum(torch.exp(DECAY_LOG_FLOOR * torch.sigmoid(x)), torch.tensor(DECAY_CAP, dtype=x.dtype))


def short_conv(x, weight):
    """Causal depthwise convolution: y_t[c] = sum_{j<K} weight[c, j] x_{t-j}[c], zero padding before the first
    position. x (B, T, *C), weight (*C, K) (tap j multiplies the input j positions back). Returns (B, T, *C)."""
    B, T = x.shape[:2]
    channels, K = tuple(weight.shape[:-1]), weight.shape[-1]
    C = math.prod(channels)
    xf = x.reshape(B, T, C).transpose(1, 2)                                     # (B, C, T)
    y = F.conv1d(F.pad(xf, (K - 1, 0)), weight.reshape(C, 1, K).flip(-1), groups=C)
    return y.transpose(1, 2).reshape(B, T, *channels)


def delta_rule(q, k, v, decay, beta):
    """The gated delta-rule scan, per head: S <- a_t S (a_t per key channel), then
    S <- S - beta_t k_t (k_t^T S) + beta_t k_t v_t^T, output o_t = S^T q_t. q, k (B, T, H, dk), v (B, T, H, dv),
    decay (B, T, H, dk), beta (B, T, H). Computed in at least float32."""
    B, T, H, dk, dv = q.shape[0], q.shape[1], q.shape[2], q.shape[-1], v.shape[-1]
    dtype = torch.float32
    for x in (q, k, v, decay, beta):
        dtype = torch.promote_types(dtype, x.dtype)
    qf, kf, vf = q.to(dtype), k.to(dtype), v.to(dtype)
    af = decay.reshape(B, T, H, -1).to(dtype)
    bf = beta.reshape(B, T, H, 1, 1).to(dtype)
    state = torch.zeros(B, H, dk, dv, dtype=dtype, device=q.device)
    outs = []
    for t in range(T):
        state = af[:, t].unsqueeze(-1) * state
        write = bf[:, t] * kf[:, t].unsqueeze(-1)
        state = state - write * torch.einsum("bhk,bhkv->bhv", kf[:, t], state).unsqueeze(-2)
        state = state + write * vf[:, t].unsqueeze(-2)
        outs.append(torch.einsum("bhk,bhkv->bhv", qf[:, t], state))
    return torch.stack(outs, 1).to(v.dtype)


def route(scores, values, k: int, bias):
    """Top-k routing: per position the k experts with the largest ``scores + bias`` (the bias changes the selection only
    and gets no gradient); weights the selected scores divided by their sum; the weighted sum of their values.
    scores (..., N), values (..., N, d) -> (..., d)."""
    lead = scores.dim() - 1
    index = (scores + bias.detach()).detach().topk(k, dim=-1).indices          # (..., k)
    weights = scores.gather(-1, index)
    weights = weights / weights.sum(-1, keepdim=True)
    chosen = values.gather(lead, index.unsqueeze(-1).expand(*index.shape, values.shape[-1]))   # (..., k, d)
    return (weights.unsqueeze(-1) * chosen).sum(lead)


def depth_stack(x):
    """A depth stack holding x (batch, positions, features) as its first entry: (batch, positions, 1, features)."""
    return x.unsqueeze(2)


def depth_push(stack, entry):
    """Append ``entry`` (batch, positions, features) to the depth ``stack`` (batch, positions, entries, features)."""
    return torch.cat([stack, entry.unsqueeze(2)], dim=2)


def depth_read(stack, query, partial=None):
    """sum_s softmax_s(query . RMSNorm(v_s)) v_s over the stack's entries v_s and, if given, the partial sum as one more
    source; ``query`` (features,)."""
    values = stack if partial is None else torch.cat([stack, partial.unsqueeze(2)], dim=2)
    keys = values * torch.rsqrt(values.pow(2).mean(3, keepdim=True) + KEY_EPS)
    logits = (keys * query).sum(3)                                              # (batch, positions, sources)
    alpha = torch.softmax(logits, dim=2)
    return (alpha.unsqueeze(-1) * values).sum(2)


# ----- modules --------------------------------------------------------------------------------------------------------

class KDA(nn.Module):
    def __init__(self, d: int):
        super().__init__()
        self.heads = d // HEAD_DIM
        h = self.heads
        self.wq, self.wk, self.wv = per_head(d, h, HEAD_DIM), per_head(d, h, HEAD_DIM), per_head(d, h, HEAD_DIM)
        self.q_conv, self.k_conv, self.v_conv = (nn.Parameter(torch.randn(h, HEAD_DIM, KERNEL) / KERNEL ** 0.5)
                                                 for _ in range(3))
        self.b_proj = nn.Linear(d, h, bias=False)
        self.f_down, self.f_up = nn.Linear(d, DECAY_RANK, bias=False), nn.Linear(DECAY_RANK, h * HEAD_DIM, bias=False)
        self.f_bias = nn.Parameter(torch.randn(h, HEAD_DIM))
        self.A = nn.Parameter(torch.ones(h, 1))
        self.g_proj = nn.Linear(d, h * HEAD_DIM, bias=False)
        self.o_proj = nn.Linear(h * HEAD_DIM, d, bias=False)

    def forward(self, x):
        B, T, _ = x.shape
        shape = (B, T, self.heads, HEAD_DIM)
        q = F.normalize(F.silu(short_conv(grouped_linear(x, self.wq), self.q_conv)), dim=-1)
        k = F.normalize(F.silu(short_conv(grouped_linear(x, self.wk), self.k_conv)), dim=-1)
        v = F.silu(short_conv(grouped_linear(x, self.wv), self.v_conv))
        beta = torch.sigmoid(self.b_proj(x))
        decay = bounded_decay((self.f_up(self.f_down(x)).view(shape) + self.f_bias) * self.A)
        o = F.rms_norm(delta_rule(q, k, v, decay, beta), (HEAD_DIM,))
        gate = torch.sigmoid(self.g_proj(x)).view(shape)
        return self.o_proj((gate * o).reshape(B, T, self.heads * HEAD_DIM))


class GatedMLA(nn.Module):
    def __init__(self, d: int):
        super().__init__()
        self.heads = d // HEAD_DIM
        latent = d // 2
        self.wq_a, self.q_norm = nn.Linear(d, latent, bias=False), nn.RMSNorm(latent)
        self.wq_b = per_head(latent, self.heads, HEAD_DIM)
        self.wkv_a, self.kv_norm = nn.Linear(d, KV_RANK, bias=False), nn.RMSNorm(KV_RANK)
        self.wk_b, self.wv_b = per_head(KV_RANK, self.heads, HEAD_DIM), per_head(KV_RANK, self.heads, HEAD_DIM)
        self.gate = nn.Linear(d, self.heads * HEAD_DIM, bias=False)
        self.wo = nn.Linear(self.heads * HEAD_DIM, d, bias=False)

    def forward(self, x):
        B, T, _ = x.shape
        q = grouped_linear(self.q_norm(self.wq_a(x)), self.wq_b)            # (B, T, H, hd)
        c = self.kv_norm(self.wkv_a(x))
        k, v = grouped_linear(c, self.wk_b), grouped_linear(c, self.wv_b)
        y = F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), is_causal=True)
        y = y.transpose(1, 2).reshape(B, T, self.heads * HEAD_DIM)
        return self.wo(y * torch.sigmoid(self.gate(x)))


class SiTUGLU(nn.Module):
    def __init__(self, d: int, hidden: int):
        super().__init__()
        self.w1, self.w3 = nn.Linear(d, hidden, bias=False), nn.Linear(d, hidden, bias=False)
        self.w2 = nn.Linear(hidden, d, bias=False)

    def forward(self, x):
        return self.w2(situ(self.w1(x), self.w3(x)))


class LatentMoE(nn.Module):
    def __init__(self, d: int, experts: int, granularity: int = 1, k: int = 2):
        super().__init__()
        latent = d // 2
        if latent == 0 or latent % granularity:
            raise ValueError(f"LatentMoE: granularity {granularity} must exactly divide latent width {latent}")
        ff = latent // granularity
        experts, k = experts * granularity, k * granularity
        self.w_down, self.w_up = nn.Linear(d, latent, bias=False), nn.Linear(latent, d, bias=False)
        self.router = nn.Linear(d, experts, bias=False)
        self.w_gate = nn.Parameter(torch.randn(experts, ff, latent) / latent ** 0.5)
        self.w_in = nn.Parameter(torch.randn(experts, ff, latent) / latent ** 0.5)
        self.w_out = nn.Parameter(torch.randn(experts, latent, ff) / ff ** 0.5)
        self.register_buffer("balance", torch.zeros(experts))
        self.norm = nn.RMSNorm(latent)
        self.shared = nn.ModuleList([SiTUGLU(d, d // 2) for _ in range(2)])
        self.k = k

    def forward(self, x):
        z = self.w_down(x)
        scores = torch.sigmoid(self.router(x))
        hidden = situ(grouped_linear(z, self.w_gate), grouped_linear(z, self.w_in))
        routed = route(scores, grouped_linear(hidden, self.w_out, batched=True), self.k, self.balance)
        out = self.w_up(self.norm(routed))
        for expert in self.shared:
            out = out + expert(x)
        return out


class AttnResLayer(nn.Module):
    """A layer whose two sublayers each read the depth stack and the block's partial sum (a zero-initialised
    pseudo-query per read, softmax over RMSNorm'd sources, values the raw sums)."""

    def __init__(self, d: int, mixer: nn.Module, experts: int, granularity: int):
        super().__init__()
        self.q_mixer, self.q_moe = nn.Parameter(torch.zeros(d)), nn.Parameter(torch.zeros(d))
        self.norm1, self.mixer, self.norm2 = nn.RMSNorm(d), mixer, nn.RMSNorm(d)
        self.moe = LatentMoE(d, experts, granularity)

    def forward(self, stack, partial):
        y = self.mixer(self.norm1(depth_read(stack, self.q_mixer, partial)))
        partial = y if partial is None else partial + y
        return partial + self.moe(self.norm2(depth_read(stack, self.q_moe, partial)))


class K3AttnResBlock(nn.Module):
    """One block: ``kda_layers`` KDA layers and a Gated-MLA layer adding into the block's partial sum, pushed at the
    end."""

    def __init__(self, d: int, experts: int, granularity: int, kda_layers: int = 3):
        super().__init__()
        self.layers = nn.ModuleList([AttnResLayer(d, KDA(d), experts, granularity) for _ in range(kda_layers)]
                                    + [AttnResLayer(d, GatedMLA(d), experts, granularity)])

    def forward(self, stack):
        partial = None
        for layer in self.layers:
            partial = layer(stack, partial)
        return depth_push(stack, partial)


class KimiK3(nn.Module):
    def __init__(self, width: int = 64, depth: int = 1, experts: int = 4, vocab: int = 256, granularity: int = 1,
                 kda_layers: int = 3):
        super().__init__()
        self.embed = nn.Embedding(vocab, width)
        self.blocks = nn.ModuleList([K3AttnResBlock(width, experts, granularity, kda_layers) for _ in range(depth)])
        self.q_out = nn.Parameter(torch.zeros(width))
        self.norm = nn.RMSNorm(width)
        self.head = nn.Linear(width, vocab, bias=False)

    def forward(self, idx):
        stack = depth_stack(self.embed(idx))
        for block in self.blocks:
            stack = block(stack)
        return self.head(self.norm(depth_read(stack, self.q_out, None)))
