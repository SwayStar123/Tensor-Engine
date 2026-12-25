"""Numerically equivalent spellings per function. Every spelling of a family holds the same parameters (names, shapes,
init), so tables compare by name."""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn

from tensor_engine import CROSS_ENTROPY, MSE

B, T, D_IN, D_OUT, VOCAB = 16, 6, 8, 4, 12


def weight(out, inp):
    return nn.Parameter(torch.randn(out, inp) / math.sqrt(inp))


class Vec(nn.Module):
    """x (B, F) -> w_in -> tanh -> op -> w_out."""
    def __init__(self, width):
        super().__init__()
        self.width = width
        self.w_in = weight(width, D_IN)
        self.w_mid = weight(width, width)
        self.w_out = weight(D_OUT, width)

    def forward(self, x):
        return F.linear(self.op(torch.tanh(F.linear(x, self.w_in))), self.w_out)


class Seq(Vec):
    """x (B, T, F): the same skeleton on a sequence."""


def family(base, ops):
    return {label: type(f"{base.__name__}_{label}", (base,), {"op": op}) for label, op in ops.items()}


vec_example = lambda model: (torch.randn(B, D_IN),)        # noqa: E731
seq_example = lambda model: (torch.randn(B, T, D_IN),)     # noqa: E731
VEC = dict(example=vec_example, layouts={"x": "BF"}, objective=MSE)
SEQ = dict(example=seq_example, layouts={"x": "BTF"}, objective=MSE)

# 1. linear
LINEAR = family(Vec, {
    "F_linear": lambda s, h: F.linear(h, s.w_mid),
    "matmul_T": lambda s, h: h @ s.w_mid.T,
    "torch_matmul_t": lambda s, h: torch.matmul(h, s.w_mid.t()),
    "mm": lambda s, h: h.mm(s.w_mid.transpose(0, 1)),
    "einsum": lambda s, h: torch.einsum("bi,oi->bo", h, s.w_mid),
    "matvec_unsqueeze": lambda s, h: (s.w_mid @ h.unsqueeze(-1)).squeeze(-1),
    "tensordot": lambda s, h: torch.tensordot(h, s.w_mid.T, dims=1),
    "broadcast_sum": lambda s, h: (h.unsqueeze(1) * s.w_mid).sum(-1),
    "addmm_free": lambda s, h: F.linear(h, s.w_mid, None),
    "T_double": lambda s, h: (s.w_mid @ h.T).T,
})

# 15. einsum vs matmul on a sequence
EINSUM = family(Seq, {
    "F_linear": lambda s, h: F.linear(h, s.w_mid),
    "matmul": lambda s, h: h @ s.w_mid.T,
    "einsum": lambda s, h: torch.einsum("bti,oi->bto", h, s.w_mid),
    "einsum_ellipsis": lambda s, h: torch.einsum("...i,oi->...o", h, s.w_mid),
    "flatten_mm": lambda s, h: (h.reshape(-1, h.shape[-1]) @ s.w_mid.T).reshape(h.shape[0], h.shape[1], -1),
    "bmm_expand": lambda s, h: torch.bmm(h, s.w_mid.T.expand(h.shape[0], -1, -1)),
    "tensordot": lambda s, h: torch.tensordot(h, s.w_mid, dims=([2], [1])),
    "matvec": lambda s, h: (s.w_mid @ h.unsqueeze(-1)).squeeze(-1),
})

# 3. softmax over features
SOFTMAX = family(Vec, {
    "F_softmax": lambda s, h: F.softmax(F.linear(h, s.w_mid), dim=-1),
    "method": lambda s, h: F.linear(h, s.w_mid).softmax(-1),
    "torch_softmax": lambda s, h: torch.softmax(F.linear(h, s.w_mid), -1),
    "exp_over_sum": lambda s, h: F.linear(h, s.w_mid).exp() / F.linear(h, s.w_mid).exp().sum(-1, keepdim=True),
    "minus_logsumexp": lambda s, h: (F.linear(h, s.w_mid) - F.linear(h, s.w_mid).logsumexp(-1, keepdim=True)).exp(),
    "log_softmax_exp": lambda s, h: F.log_softmax(F.linear(h, s.w_mid), dim=-1).exp(),
    "shift_max": lambda s, h: F.softmax(F.linear(h, s.w_mid) - F.linear(h, s.w_mid).amax(-1, keepdim=True), dim=-1),
    "shift_mean": lambda s, h: F.softmax(F.linear(h, s.w_mid) - F.linear(h, s.w_mid).mean(-1, keepdim=True), dim=-1),
    "module": lambda s, h: nn.Softmax(dim=-1)(F.linear(h, s.w_mid)),
})

# 4. RMSNorm (no gain, eps 0)
RMSNORM = family(Vec, {
    "F_rms_norm": lambda s, h: F.linear(F.rms_norm(h, (s.width,), eps=0.0), s.w_mid),
    "div_sqrt_mean_sq": lambda s, h: F.linear(h / h.pow(2).mean(-1, keepdim=True).sqrt(), s.w_mid),
    "mul_rsqrt": lambda s, h: F.linear(h * torch.rsqrt(h.square().mean(-1, keepdim=True)), s.w_mid),
    "norm_over_sqrt_n": lambda s, h: F.linear(h / (h.norm(dim=-1, keepdim=True) / math.sqrt(s.width)), s.w_mid),
    "F_normalize": lambda s, h: F.linear(F.normalize(h, dim=-1, eps=0.0) * math.sqrt(s.width), s.w_mid),
    "vector_norm": lambda s, h: F.linear(h / torch.linalg.vector_norm(h, dim=-1, keepdim=True) * s.width ** 0.5,
                                         s.w_mid),
    "sq_sum_over_n": lambda s, h: F.linear(h / ((h * h).sum(-1, keepdim=True) / s.width).sqrt(), s.w_mid),
    "pow_neg_half": lambda s, h: F.linear(h * (h * h).mean(-1, keepdim=True).pow(-0.5), s.w_mid),
})

# 5. layer norm (no affine, eps 0)
LAYERNORM = family(Vec, {
    "F_layer_norm": lambda s, h: F.linear(F.layer_norm(h, (s.width,), eps=0.0), s.w_mid),
    "manual_var": lambda s, h: F.linear((h - h.mean(-1, keepdim=True)) / h.var(-1, keepdim=True, unbiased=False).sqrt(),
                                        s.w_mid),
    "manual_std": lambda s, h: F.linear((h - h.mean(-1, keepdim=True)) / h.std(-1, keepdim=True, unbiased=False),
                                        s.w_mid),
    "center_rms": lambda s, h: F.linear(F.rms_norm(h - h.mean(-1, keepdim=True), (s.width,), eps=0.0), s.w_mid),
    "center_manual_rms": lambda s, h: F.linear(
        (h - h.mean(-1, keepdim=True)) / (h - h.mean(-1, keepdim=True)).pow(2).mean(-1, keepdim=True).sqrt(), s.w_mid),
    "center_normalize": lambda s, h: F.linear(
        F.normalize(h - h.mean(-1, keepdim=True), dim=-1, eps=0.0) * math.sqrt(s.width), s.w_mid),
    "group_norm_1": lambda s, h: F.linear(F.group_norm(h, 1, eps=0.0), s.w_mid),
})

SQRT2 = math.sqrt(2.0)
# 6. GELU MLP
GELU = family(Vec, {
    "F_gelu": lambda s, h: F.gelu(F.linear(h, s.w_mid)),
    "module": lambda s, h: nn.GELU()(F.linear(h, s.w_mid)),
    "erf": lambda s, h: F.linear(h, s.w_mid) * 0.5 * (1.0 + torch.erf(F.linear(h, s.w_mid) / SQRT2)),
    "ndtr": lambda s, h: F.linear(h, s.w_mid) * torch.special.ndtr(F.linear(h, s.w_mid)),
    "half_plus_half_erf": lambda s, h: 0.5 * F.linear(h, s.w_mid)
    + 0.5 * F.linear(h, s.w_mid) * torch.special.erf(F.linear(h, s.w_mid) * (1 / SQRT2)),
    "erfc": lambda s, h: F.linear(h, s.w_mid) * 0.5 * torch.erfc(-F.linear(h, s.w_mid) / SQRT2),
    "gelu_none": lambda s, h: F.gelu(F.linear(h, s.w_mid), approximate="none"),
})

# 7. residual add
RESIDUAL = family(Vec, {
    "plus": lambda s, h: h + torch.tanh(F.linear(h, s.w_mid)),
    "plus_swapped": lambda s, h: torch.tanh(F.linear(h, s.w_mid)) + h,
    "torch_add": lambda s, h: torch.add(h, torch.tanh(F.linear(h, s.w_mid))),
    "method_add": lambda s, h: h.add(torch.tanh(F.linear(h, s.w_mid))),
    "minus_neg": lambda s, h: h - (-torch.tanh(F.linear(h, s.w_mid))),
    "stack_sum": lambda s, h: torch.stack([h, torch.tanh(F.linear(h, s.w_mid))]).sum(0),
    "add_alpha": lambda s, h: torch.add(h, torch.tanh(F.linear(h, s.w_mid)), alpha=1.0),
    "sub_alpha": lambda s, h: torch.sub(h, torch.tanh(F.linear(h, s.w_mid)), alpha=-1.0),
    "two_lerp": lambda s, h: 2.0 * torch.lerp(h, torch.tanh(F.linear(h, s.w_mid)), 0.5),
    "addcmul": lambda s, h: torch.addcmul(h, torch.tanh(F.linear(h, s.w_mid)), torch.ones_like(h)),
})

# 8. mean pooling over positions
POOL = family(Seq, {
    "mean": lambda s, h: F.linear(h, s.w_mid).mean(1),
    "torch_mean": lambda s, h: torch.mean(F.linear(h, s.w_mid), dim=1),
    "sum_div": lambda s, h: F.linear(h, s.w_mid).sum(1) / h.shape[1],
    "scaled_sum": lambda s, h: (F.linear(h, s.w_mid) * (1.0 / h.shape[1])).sum(1),
    "adaptive_avg_pool1d": lambda s, h: F.adaptive_avg_pool1d(F.linear(h, s.w_mid).transpose(1, 2), 1).squeeze(-1),
    "avg_pool1d": lambda s, h: F.avg_pool1d(F.linear(h, s.w_mid).transpose(1, 2), h.shape[1]).squeeze(-1),
    "transpose_mean": lambda s, h: F.linear(h, s.w_mid).transpose(1, 2).mean(-1),
    "keepdim_squeeze": lambda s, h: F.linear(h, s.w_mid).mean(1, keepdim=True).squeeze(1),
    "einsum": lambda s, h: torch.einsum("btf->bf", F.linear(h, s.w_mid)) / h.shape[1],
    "pool_then_linear": lambda s, h: F.linear(h.mean(1), s.w_mid),
})

# 11. matmul chain (two hidden matrices)
class Chain(Vec):
    def __init__(self, width):
        super().__init__(width)
        self.w_mid2 = weight(width, width)


CHAIN = family(Chain, {
    "left_assoc": lambda s, h: (h @ s.w_mid.T) @ s.w_mid2.T,
    "right_assoc": lambda s, h: h @ (s.w_mid.T @ s.w_mid2.T),
    "F_linear_twice": lambda s, h: F.linear(F.linear(h, s.w_mid), s.w_mid2),
    "product_weight": lambda s, h: F.linear(h, s.w_mid2 @ s.w_mid),
    "multi_dot": lambda s, h: torch.linalg.multi_dot([h, s.w_mid.T, s.w_mid2.T]),
    "einsum3": lambda s, h: torch.einsum("bi,ji,kj->bk", h, s.w_mid, s.w_mid2),
    "mm_chain": lambda s, h: h.mm(s.w_mid.T).mm(s.w_mid2.T),
})

# 12. reshape / permute pairs that cancel
RESHAPE = family(Seq, {
    "identity": lambda s, h: F.linear(h, s.w_mid),
    "transpose_twice": lambda s, h: F.linear(h.transpose(1, 2).transpose(1, 2), s.w_mid),
    "permute_twice": lambda s, h: F.linear(h.permute(1, 0, 2).permute(1, 0, 2), s.w_mid),
    "flatten_unflatten": lambda s, h: F.linear(h.flatten(0, 1).unflatten(0, (h.shape[0], h.shape[1])), s.w_mid),
    "reshape_back": lambda s, h: F.linear(h.reshape(-1, s.width).reshape(h.shape[0], h.shape[1], s.width), s.w_mid),
    "unsqueeze_squeeze": lambda s, h: F.linear(h.unsqueeze(1).squeeze(1), s.w_mid),
    "split_heads_back": lambda s, h: F.linear(
        h.view(h.shape[0], h.shape[1], 2, s.width // 2).transpose(1, 2).transpose(1, 2).reshape(
            h.shape[0], h.shape[1], s.width), s.w_mid),
    "feature_first_linear": lambda s, h: (s.w_mid @ h.transpose(1, 2)).transpose(1, 2),
    "movedim": lambda s, h: F.linear(h.movedim(-1, 0).movedim(0, -1), s.w_mid),
    "contiguous_view": lambda s, h: F.linear(h.contiguous().view(h.shape), s.w_mid),
})

# 13. split / cat that cancel
SPLITCAT = family(Vec, {
    "identity": lambda s, h: F.linear(h, s.w_mid),
    "split_cat": lambda s, h: F.linear(torch.cat(h.split(s.width // 2, dim=-1), dim=-1), s.w_mid),
    "chunk_cat": lambda s, h: F.linear(torch.cat(h.chunk(2, dim=-1), dim=-1), s.w_mid),
    "slice_cat": lambda s, h: F.linear(torch.cat([h[..., :s.width // 2], h[..., s.width // 2:]], -1), s.w_mid),
    "narrow_cat": lambda s, h: F.linear(
        torch.cat([h.narrow(-1, 0, s.width // 2), h.narrow(-1, s.width // 2, s.width // 2)], -1), s.w_mid),
    "tensor_split_hstack": lambda s, h: F.linear(torch.hstack(torch.tensor_split(h, 2, dim=-1)), s.w_mid),
    "unflatten_flatten": lambda s, h: F.linear(h.unflatten(-1, (2, s.width // 2)).flatten(-2), s.w_mid),
    "unbind_stack": lambda s, h: F.linear(torch.stack(h.unbind(0), 0), s.w_mid),
    "split_weight_sum": lambda s, h: F.linear(h[..., :s.width // 2], s.w_mid[:, :s.width // 2])
    + F.linear(h[..., s.width // 2:], s.w_mid[:, s.width // 2:]),
    "quarter_split_cat": lambda s, h: F.linear(torch.cat(h.split(s.width // 4, dim=-1), dim=-1), s.w_mid),
})


# 2 / 14. attention
class Attn(nn.Module):
    """x (B, T, F) -> w_in -> single-head self-attention (wq, wk, wv) -> w_out."""
    def __init__(self, width):
        super().__init__()
        self.width = width
        self.w_in = weight(width, D_IN)
        self.wq = weight(width, width)
        self.wk = weight(width, width)
        self.wv = weight(width, width)
        self.w_out = weight(D_OUT, width)

    def forward(self, x):
        h = F.linear(x, self.w_in)
        q, k, v = F.linear(h, self.wq), F.linear(h, self.wk), F.linear(h, self.wv)
        return F.linear(self.attend(q, k, v), self.w_out)


def scores_then(scores):
    return lambda s, q, k, v: F.softmax(scores(s, q, k), dim=-1) @ v


# 2. attention scores (softmax and value read fixed)
SCORES = {label: type(f"Attn_{label}", (Attn,), {"attend": scores_then(fn)}) for label, fn in {
    "matmul_div_sqrt": lambda s, q, k: q @ k.transpose(-1, -2) / math.sqrt(s.width),
    "matmul_mul_rsqrt": lambda s, q, k: (q @ k.transpose(-2, -1)) * s.width ** -0.5,
    "bmm": lambda s, q, k: torch.bmm(q, k.transpose(1, 2)) / math.sqrt(s.width),
    "einsum": lambda s, q, k: torch.einsum("btd,bsd->bts", q, k) / math.sqrt(s.width),
    "scale_q": lambda s, q, k: (q / math.sqrt(s.width)) @ k.transpose(-1, -2),
    "scale_k": lambda s, q, k: q @ (k / math.sqrt(s.width)).transpose(-1, -2),
    "scale_both": lambda s, q, k: (q * s.width ** -0.25) @ (k * s.width ** -0.25).transpose(-1, -2),
    "broadcast_sum": lambda s, q, k: (q.unsqueeze(2) * k.unsqueeze(1)).sum(-1) / math.sqrt(s.width),
    "mT": lambda s, q, k: torch.matmul(q, k.mT) / math.sqrt(s.width),
    "baddbmm": lambda s, q, k: torch.baddbmm(torch.zeros(q.shape[0], q.shape[1], q.shape[1]), q,
                                             k.transpose(1, 2), alpha=1 / math.sqrt(s.width)),
}.items()}

# 14. scaled dot-product attention vs manual
SDPA = {label: type(f"Attn_{label}", (Attn,), {"attend": fn}) for label, fn in {
    "F_sdpa": lambda s, q, k, v: F.scaled_dot_product_attention(q, k, v),
    "F_sdpa_scale": lambda s, q, k, v: F.scaled_dot_product_attention(q, k, v, scale=1 / math.sqrt(s.width)),
    "manual": lambda s, q, k, v: F.softmax(q @ k.transpose(-1, -2) / math.sqrt(s.width), dim=-1) @ v,
    "manual_einsum": lambda s, q, k, v: torch.einsum(
        "bts,bsd->btd", torch.einsum("btd,bsd->bts", q, k).div(math.sqrt(s.width)).softmax(-1), v),
    "manual_bmm": lambda s, q, k, v: torch.bmm(torch.softmax(torch.bmm(q, k.transpose(1, 2)) / s.width ** 0.5, -1), v),
    "one_head_view": lambda s, q, k, v: F.scaled_dot_product_attention(
        q.unsqueeze(1), k.unsqueeze(1), v.unsqueeze(1)).squeeze(1),
    "exp_normalised": lambda s, q, k, v: (
        (q @ k.transpose(-1, -2) / math.sqrt(s.width)).exp()
        / (q @ k.transpose(-1, -2) / math.sqrt(s.width)).exp().sum(-1, keepdim=True)) @ v,
    "sdpa_zero_mask": lambda s, q, k, v: F.scaled_dot_product_attention(
        q, k, v, attn_mask=torch.zeros(q.shape[1], q.shape[1])),
    "sdpa_no_dropout": lambda s, q, k, v: F.scaled_dot_product_attention(q, k, v, dropout_p=0.0, is_causal=False),
}.items()}


# 9. embedding lookup
class Embed(nn.Module):
    """ids (B, T) -> table -> w_mid -> tanh -> w_out."""
    def __init__(self, width):
        super().__init__()
        self.width = width
        self.table = nn.Parameter(torch.randn(VOCAB, width))
        self.w_mid = weight(width, width)
        self.w_out = weight(D_OUT, width)

    def forward(self, idx):
        return F.linear(torch.tanh(F.linear(self.lookup(idx), self.w_mid)), self.w_out)


EMBED = {label: type(f"Embed_{label}", (Embed,), {"lookup": fn}) for label, fn in {
    "F_embedding": lambda s, i: F.embedding(i, s.table),
    "index": lambda s, i: s.table[i],
    "index_select": lambda s, i: s.table.index_select(0, i.reshape(-1)).view(i.shape[0], i.shape[1], s.width),
    "one_hot_matmul": lambda s, i: F.one_hot(i, VOCAB).float() @ s.table,
    "one_hot_linear": lambda s, i: F.linear(F.one_hot(i, VOCAB).to(s.table.dtype), s.table.T),
    "one_hot_einsum": lambda s, i: torch.einsum("btv,vd->btd", F.one_hot(i, VOCAB).float(), s.table),
    "take": lambda s, i: torch.take_along_dim(s.table, i.reshape(-1, 1), 0).view(i.shape[0], i.shape[1], s.width),
    "gather": lambda s, i: s.table.gather(0, i.reshape(-1, 1).expand(-1, s.width)).view(
        i.shape[0], i.shape[1], s.width),
    "index_colon": lambda s, i: s.table[i, :],
}.items()}
EMBED_SPEC = dict(example=lambda model: (torch.randint(0, VOCAB, (B, T)),), layouts={"idx": "BT"}, objective=MSE)


# 10. cross-entropy (the module returns its loss; targets are a buffer)
class Classifier(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.width = width
        self.w_in = weight(width, D_IN)
        self.w_mid = weight(width, width)
        self.w_out = weight(D_OUT, width)
        self.register_buffer("y", torch.arange(B) % D_OUT)

    def forward(self, x):
        logits = F.linear(torch.tanh(F.linear(torch.tanh(F.linear(x, self.w_in)), self.w_mid)), self.w_out)
        return self.loss(logits)


XENT = {label: type(f"Classifier_{label}", (Classifier,), {"loss": fn}) for label, fn in {
    "F_cross_entropy": lambda s, z: F.cross_entropy(z, s.y),
    "module": lambda s, z: nn.CrossEntropyLoss()(z, s.y),
    "nll_log_softmax": lambda s, z: F.nll_loss(F.log_softmax(z, dim=-1), s.y),
    "gather_log_softmax": lambda s, z: -F.log_softmax(z, dim=-1).gather(1, s.y[:, None]).mean(),
    "logsumexp_minus_gather": lambda s, z: (z.logsumexp(-1) - z.gather(1, s.y[:, None]).squeeze(1)).mean(),
    "one_hot_sum": lambda s, z: -(F.one_hot(s.y, D_OUT) * F.log_softmax(z, dim=-1)).sum(-1).mean(),
    "soft_targets": lambda s, z: F.cross_entropy(z, F.one_hot(s.y, D_OUT).float()),
    "sum_over_batch": lambda s, z: F.cross_entropy(z, s.y, reduction="sum") / z.shape[0],
    "log_of_softmax": lambda s, z: -F.softmax(z, dim=-1).log().gather(1, s.y[:, None]).mean(),
    "none_mean": lambda s, z: F.cross_entropy(z, s.y, reduction="none").mean(),
}.items()}
XENT_SPEC = dict(example=vec_example, layouts={"x": "BF"}, objective=None)


# 10b. cross-entropy outside the module (declared objective), logits returned: the declared twin
class Logits(Classifier):
    def forward(self, x):
        return F.linear(torch.tanh(F.linear(torch.tanh(F.linear(x, self.w_in)), self.w_mid)), self.w_out)


FAMILIES = {
    "linear": dict(spellings=LINEAR, **VEC),
    "einsum_vs_matmul": dict(spellings=EINSUM, **SEQ),
    "softmax": dict(spellings=SOFTMAX, **VEC),
    "rmsnorm": dict(spellings=RMSNORM, **VEC),
    "layernorm": dict(spellings=LAYERNORM, **VEC),
    "gelu": dict(spellings=GELU, **VEC),
    "residual": dict(spellings=RESIDUAL, **VEC),
    "mean_pool": dict(spellings=POOL, **SEQ),
    "matmul_chain": dict(spellings=CHAIN, **VEC),
    "reshape_permute": dict(spellings=RESHAPE, **SEQ),
    "split_cat": dict(spellings=SPLITCAT, **VEC),
    "attention_scores": dict(spellings=SCORES, **SEQ),
    "sdpa": dict(spellings=SDPA, **SEQ),
    "embedding": dict(spellings=EMBED, **EMBED_SPEC),
    "cross_entropy": dict(spellings=XENT, **XENT_SPEC),
    "cross_entropy_declared": dict(spellings={"declared": Logits}, example=vec_example, layouts={"x": "BF"},
                                   objective=CROSS_ENTROPY),
}
