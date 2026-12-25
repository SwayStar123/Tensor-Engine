"""Round 2: spellings the first round's refusals pointed to (constants kept at the same place, eps floors given)."""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn

from tensor_engine import MSE
from spellings import Attn, B, D_OUT, EMBED_SPEC, Embed, SEQ, T, VEC, VOCAB, Seq, Vec, family, vec_example, weight

EPS = 1e-5
mid = lambda s, h: F.linear(h, s.w_mid)     # noqa: E731


def centred(h):
    return h - h.mean(-1, keepdim=True)


RMSNORM_EPS = family(Vec, {
    "F_rms_norm": lambda s, h: mid(s, F.rms_norm(h, (s.width,), eps=EPS)),
    "div_sqrt": lambda s, h: mid(s, h / (h.pow(2).mean(-1, keepdim=True) + EPS).sqrt()),
    "mul_rsqrt": lambda s, h: mid(s, h * torch.rsqrt(h.square().mean(-1, keepdim=True) + EPS)),
    "pow_half": lambda s, h: mid(s, h / (h.square().mean(-1, keepdim=True) + EPS) ** 0.5),
    "sum_over_n": lambda s, h: mid(s, h / ((h * h).sum(-1, keepdim=True) / s.width + EPS).sqrt()),
    "torch_sqrt": lambda s, h: mid(s, h / torch.sqrt(torch.mean(h * h, dim=-1, keepdim=True) + EPS)),
    "eps_first": lambda s, h: mid(s, h / (EPS + (h ** 2).mean(-1, keepdim=True)).sqrt()),
    "mean_dim1": lambda s, h: mid(s, h / (h.pow(2).mean(1, keepdim=True) + EPS).sqrt()),
})

LAYERNORM_EPS = family(Vec, {
    "F_layer_norm": lambda s, h: mid(s, F.layer_norm(h, (s.width,), eps=EPS)),
    "manual_var": lambda s, h: mid(s, centred(h) / (h.var(-1, keepdim=True, unbiased=False) + EPS).sqrt()),
    "manual_sq": lambda s, h: mid(s, centred(h) / (centred(h).pow(2).mean(-1, keepdim=True) + EPS).sqrt()),
    "center_rms": lambda s, h: mid(s, F.rms_norm(centred(h), (s.width,), eps=EPS)),
    "group_norm_1": lambda s, h: mid(s, F.group_norm(h, 1, eps=EPS)),
    "mul_rsqrt": lambda s, h: mid(s, centred(h) * torch.rsqrt(centred(h).square().mean(-1, keepdim=True) + EPS)),
    "var_correction0": lambda s, h: mid(s, centred(h) / (h.var(-1, keepdim=True, correction=0) + EPS).sqrt()),
    "e2_minus_mean2": lambda s, h: mid(s, centred(h) / (
        h.pow(2).mean(-1, keepdim=True) - h.mean(-1, keepdim=True).pow(2) + EPS).sqrt()),
})

RELU = family(Vec, {
    "F_relu": lambda s, h: F.relu(mid(s, h)),
    "torch_relu": lambda s, h: torch.relu(mid(s, h)),
    "method": lambda s, h: mid(s, h).relu(),
    "clamp_min": lambda s, h: mid(s, h).clamp(min=0),
    "clamp_min_method": lambda s, h: mid(s, h).clamp_min(0.0),
    "maximum_zero": lambda s, h: torch.maximum(mid(s, h), torch.zeros(())),
    "half_plus_abs": lambda s, h: 0.5 * (mid(s, h) + mid(s, h).abs()),
    "mask_mul": lambda s, h: mid(s, h) * (mid(s, h) > 0),
    "leaky_zero": lambda s, h: F.leaky_relu(mid(s, h), 0.0),
    "where": lambda s, h: torch.where(mid(s, h) > 0, mid(s, h), 0.0),
})


class Probs(Vec):
    """Softmax over the fixed output classes."""
    def forward(self, x):
        return self.op(F.linear(torch.tanh(F.linear(torch.tanh(F.linear(x, self.w_in)), self.w_mid)), self.w_out))


SOFTMAX_FIXED = family(Probs, {
    "F_softmax": lambda s, z: F.softmax(z, dim=-1),
    "method": lambda s, z: z.softmax(-1),
    "dim1": lambda s, z: torch.softmax(z, 1),
    "shift_mean": lambda s, z: F.softmax(z - z.mean(-1, keepdim=True), dim=-1),
    "shift_const": lambda s, z: F.softmax(z + 3.0, dim=-1),
    "exp_over_sum": lambda s, z: z.exp() / z.exp().sum(-1, keepdim=True),
    "shift_first": lambda s, z: F.softmax(z - z[:, :1], dim=-1),
    "temperature_one": lambda s, z: F.softmax(z / 1.0, dim=-1),
    "double_half": lambda s, z: F.softmax((z + z) * 0.5, dim=-1),
})


class MseLoss(Vec):
    def __init__(self, width):
        super().__init__(width)
        self.register_buffer("t", torch.randn(B, D_OUT))

    def forward(self, x):
        return self.op(F.linear(torch.tanh(F.linear(torch.tanh(F.linear(x, self.w_in)), self.w_mid)), self.w_out))


MSE_TRACED = family(MseLoss, {
    "F_mse_loss": lambda s, y: F.mse_loss(y, s.t),
    "pow_mean": lambda s, y: (y - s.t).pow(2).mean(),
    "square_mean": lambda s, y: (y - s.t).square().mean(),
    "starstar_mean": lambda s, y: ((y - s.t) ** 2).mean(),
    "mul_mean": lambda s, y: torch.mean((y - s.t) * (y - s.t)),
    "mean_mean": lambda s, y: (y - s.t).square().mean(-1).mean(),
    "sum_div": lambda s, y: (y - s.t).square().sum() / (B * D_OUT),
    "sum_mean": lambda s, y: (y - s.t).square().sum(-1).mean() / D_OUT,
    "swapped": lambda s, y: (s.t - y).square().mean(),
    "norm_sq": lambda s, y: torch.linalg.vector_norm(y - s.t) ** 2 / (B * D_OUT),
})

POOL2 = family(Seq, {
    "mean": lambda s, h: mid(s, h).mean(1),
    "mean_tuple": lambda s, h: mid(s, h).mean(dim=(1,)),
    "mean_neg2": lambda s, h: mid(s, h).mean(-2),
    "sum_div_const": lambda s, h: mid(s, h).sum(1) / T,
    "sum_mul_const": lambda s, h: mid(s, h).sum(1) * (1.0 / T),
    "div_then_sum": lambda s, h: (mid(s, h) / T).sum(1),
    "sum_before_linear": lambda s, h: mid(s, h.sum(1) / T),
    "nanmean": lambda s, h: mid(s, h).nanmean(1),
    "mean_of_two_halves": lambda s, h: 0.5 * (mid(s, h)[:, :T // 2].mean(1) + mid(s, h)[:, T // 2:].mean(1)),
})

branch = lambda s, h: torch.tanh(F.linear(h, s.w_mid))    # noqa: E731
RESIDUAL2 = family(Vec, {
    "plus": lambda s, h: h + branch(s, h),
    "stack_mean_twice": lambda s, h: torch.stack([h, branch(s, h)]).mean(0) * 2.0,
    "double_halve": lambda s, h: (2.0 * h + 2.0 * branch(s, h)) / 2.0,
    "times_one": lambda s, h: h + 1.0 * branch(s, h),
    "cat_sum": lambda s, h: torch.cat([h.unsqueeze(0), branch(s, h).unsqueeze(0)]).sum(0),
    "sum_list": lambda s, h: sum([h, branch(s, h)]),
    "half_half_double": lambda s, h: 2.0 * (0.5 * h + 0.5 * branch(s, h)),
    "stack_dim_last": lambda s, h: torch.stack([h, branch(s, h)], dim=-1).sum(-1),
    "plus_zero": lambda s, h: h + branch(s, h) + 0.0,
})

EMBED2 = {label: type(f"Embed_{label}", (Embed,), {"lookup": fn}) for label, fn in {
    "F_embedding": lambda s, i: F.embedding(i, s.table),
    "index": lambda s, i: s.table[i],
    "flat_index_view": lambda s, i: s.table[i.flatten()].view(i.shape[0], i.shape[1], s.width),
    "flat_embedding_view": lambda s, i: F.embedding(i.reshape(-1), s.table).reshape(B, T, s.width),
    "embedding_kwargs": lambda s, i: F.embedding(i, s.table, padding_idx=None, max_norm=None),
    "index_long": lambda s, i: s.table[i.long()],
    "embedding_bag_free": lambda s, i: F.embedding(i.unsqueeze(-1), s.table).squeeze(2),
    "index_ellipsis": lambda s, i: s.table[i, ...],
}.items()}

root = lambda s: math.sqrt(s.width)     # noqa: E731


def attn(scores, read=lambda p, v: p @ v):
    return lambda s, q, k, v: read(scores(s, q, k), v)


SCORES2 = {label: type(f"Attn_{label}", (Attn,), {"attend": fn}) for label, fn in {
    "div_sqrt": attn(lambda s, q, k: F.softmax(q @ k.transpose(-1, -2) / root(s), dim=-1)),
    "mul_inverse": attn(lambda s, q, k: F.softmax(q @ k.transpose(-1, -2) * (1 / root(s)), dim=-1)),
    "const_first": attn(lambda s, q, k: F.softmax((1 / root(s)) * (q @ k.transpose(-1, -2)), dim=-1)),
    "torch_div": attn(lambda s, q, k: F.softmax(torch.div(torch.matmul(q, k.transpose(1, 2)), root(s)), dim=2)),
    "transposed_scores": attn(lambda s, q, k: F.softmax((k @ q.transpose(-1, -2)).transpose(-1, -2) / root(s), dim=-1)),
    "softmax_dim1_T": attn(lambda s, q, k: F.softmax(k @ q.transpose(-1, -2) / root(s), dim=1).transpose(1, 2)),
    "shift_mean": attn(lambda s, q, k: F.softmax(
        q @ k.transpose(-1, -2) / root(s) - (q @ k.transpose(-1, -2) / root(s)).mean(-1, keepdim=True), dim=-1)),
    "read_einsum": attn(lambda s, q, k: F.softmax(q @ k.transpose(-1, -2) / root(s), dim=-1),
                        lambda p, v: torch.einsum("bts,bsd->btd", p, v)),
    "read_broadcast_sum": attn(lambda s, q, k: F.softmax(q @ k.transpose(-1, -2) / root(s), dim=-1),
                               lambda p, v: (p.unsqueeze(-1) * v.unsqueeze(1)).sum(2)),
    "read_transposed": attn(lambda s, q, k: F.softmax(q @ k.transpose(-1, -2) / root(s), dim=-1),
                            lambda p, v: (v.transpose(1, 2) @ p.transpose(1, 2)).transpose(1, 2)),
}.items()}

HEADS = 2


def heads(s, t):
    return t.view(t.shape[0], t.shape[1], HEADS, s.width // HEADS).transpose(1, 2)


def merge(s, t):
    return t.transpose(1, 2).reshape(t.shape[0], t.shape[2], s.width)


def per_head(fn):
    return lambda s, q, k, v: merge(s, fn(s, heads(s, q), heads(s, k), heads(s, v)))


hroot = lambda s: math.sqrt(s.width // HEADS)     # noqa: E731
MULTIHEAD = {label: type(f"Attn_{label}", (Attn,), {"attend": fn}) for label, fn in {
    "F_sdpa": per_head(lambda s, q, k, v: F.scaled_dot_product_attention(q, k, v)),
    "manual": per_head(lambda s, q, k, v: F.softmax(q @ k.transpose(-1, -2) / hroot(s), dim=-1) @ v),
    "einsum": per_head(lambda s, q, k, v: torch.einsum(
        "bhts,bhsd->bhtd", (torch.einsum("bhtd,bhsd->bhts", q, k) / hroot(s)).softmax(-1), v)),
    "permute": lambda s, q, k, v: (
        F.softmax(q.view(B, T, HEADS, -1).permute(0, 2, 1, 3) @ k.view(B, T, HEADS, -1).permute(0, 2, 3, 1) / hroot(s),
                  dim=-1) @ v.view(B, T, HEADS, -1).permute(0, 2, 1, 3)).permute(0, 2, 1, 3).reshape(B, T, s.width),
    "unflatten": lambda s, q, k, v: F.scaled_dot_product_attention(
        q.unflatten(-1, (HEADS, -1)).transpose(1, 2), k.unflatten(-1, (HEADS, -1)).transpose(1, 2),
        v.unflatten(-1, (HEADS, -1)).transpose(1, 2)).transpose(1, 2).flatten(-2),
    "chunk_heads": lambda s, q, k, v: torch.cat([
        F.softmax(qh @ kh.transpose(-1, -2) / hroot(s), dim=-1) @ vh
        for qh, kh, vh in ((q[..., :s.width // 2], k[..., :s.width // 2], v[..., :s.width // 2]),
                           (q[..., s.width // 2:], k[..., s.width // 2:], v[..., s.width // 2:]))], dim=-1),
    "sdpa_scale_kw": per_head(lambda s, q, k, v: F.scaled_dot_product_attention(q, k, v, scale=1 / hroot(s))),
}.items()}

FAMILIES = {
    "rmsnorm_eps": dict(spellings=RMSNORM_EPS, **VEC),
    "layernorm_eps": dict(spellings=LAYERNORM_EPS, **VEC),
    "relu": dict(spellings=RELU, **VEC),
    "softmax_fixed_classes": dict(spellings=SOFTMAX_FIXED, **VEC),
    "mse_traced": dict(spellings=MSE_TRACED, example=vec_example, layouts={"x": "BF"}, objective=None),
    "mean_pool2": dict(spellings=POOL2, **SEQ),
    "residual2": dict(spellings=RESIDUAL2, **VEC),
    "embedding2": dict(spellings=EMBED2, **EMBED_SPEC),
    "attention_scores2": dict(spellings=SCORES2, **SEQ),
    "multihead_sdpa": dict(spellings=MULTIHEAD, **SEQ),
}
