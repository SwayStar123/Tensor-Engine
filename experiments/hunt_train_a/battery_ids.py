"""Token models: embedding options, masks and counts computed from ids, gathers by ids, attention spellings."""
import math

import torch
import torch.nn.functional as F
from torch import nn

V = 32


class Tok(nn.Module):
    def __init__(self, width, body, emb=None, heads=2):
        super().__init__()
        self.body, self.heads = body, heads
        self.emb = nn.Embedding(V, width, **(emb or {}))
        used = set(body.__code__.co_names)
        attention = used & {"sdpa", "manual", "qkv", "plain", "split"} and not used & {"q", "k", "v"}
        for name in ("q", "k", "v"):      # only the projections the body reads: an unread parameter has no rule
            if attention or name in used:
                setattr(self, name, nn.Linear(width, width, bias=False))
        self.out = nn.Linear(width, V)

    def forward(self, idx):
        return self.out(self.body(self, self.emb(idx), idx))


def tok(body, emb=None, shapes=((2, 5), (5, 5), (3, 9), (3, 5)), reference=None, example=None):
    case = dict(build=lambda width: Tok(width, body, emb), layouts={"idx": "BT"},
                example=example or (lambda m: (torch.randint(0, V, (3, 5)),)),
                shapes=shapes, make=lambda *shape: torch.randint(0, V, shape))
    if reference:
        case["reference"] = dict(tok(*reference) if isinstance(reference, tuple) else tok(reference), shapes=())
    return case


def split(m, x):
    b, t, n = x.shape
    return x.view(b, t, m.heads, n // m.heads).transpose(1, 2)


def merge(x):
    return x.transpose(1, 2).flatten(2)


def qkv(m, h):
    return split(m, m.q(h)), split(m, m.k(h)), split(m, m.v(h))


def sdpa(m, h, **kw):
    return merge(F.scaled_dot_product_attention(*qkv(m, h), **kw))


def manual(m, h, scale=None, mask=None, fill=float("-inf"), post=None, dim=-1):
    q, k, v = qkv(m, h)
    s = q @ k.transpose(-1, -2) * (scale(q) if scale else q.shape[-1] ** -0.5)
    if mask is not None:
        s = s.masked_fill(mask(h, s), fill)
    p = F.softmax(s, dim)
    return merge((post(p) if post else p) @ v)


def causal(h, s):
    t = s.shape[-1]
    return torch.triu(torch.ones(t, t, dtype=torch.bool), 1)


plain = lambda m, h, idx: sdpa(m, h)  # noqa: E731
CASES = {
    "emb_plain": tok(lambda m, h, idx: h),
    "emb_max_norm": tok(lambda m, h, idx: h, emb={"max_norm": 1.0}, reference=lambda m, h, idx: h),
    "emb_scale_grad": tok(lambda m, h, idx: h, emb={"scale_grad_by_freq": True}, reference=lambda m, h, idx: h),
    "emb_padding_idx": tok(lambda m, h, idx: h, emb={"padding_idx": 0}, reference=lambda m, h, idx: h),
    "emb_sqrt_d": tok(lambda m, h, idx: h * math.sqrt(h.shape[-1])),
    "emb_functional_max_norm": tok(lambda m, h, idx: F.embedding(idx, m.emb.weight, max_norm=1.0),
                                   reference=lambda m, h, idx: F.embedding(idx, m.emb.weight)),
    "emb_bag_mean": tok(lambda m, h, idx: h + F.embedding_bag(idx, m.emb.weight, mode="mean").unsqueeze(1)),
    "emb_bag_sum": tok(lambda m, h, idx: h + F.embedding_bag(idx, m.emb.weight, mode="sum").unsqueeze(1)),
    "emb_onehot_matmul": tok(lambda m, h, idx: F.one_hot(idx, V).float() @ m.emb.weight,
                             reference=lambda m, h, idx: h),
    "emb_onehot_infer": tok(lambda m, h, idx: h + (F.one_hot(idx).float().sum(-1, keepdim=True))),
    "emb_index": tok(lambda m, h, idx: m.emb.weight[idx], reference=lambda m, h, idx: h),
    "emb_index_select": tok(lambda m, h, idx: m.emb.weight.index_select(0, idx.reshape(-1)).view(*idx.shape, -1),
                            reference=lambda m, h, idx: h),
    "emb_twice": tok(lambda m, h, idx: h + m.emb(idx.flip(1))),
    "emb_shift": tok(lambda m, h, idx: h + m.emb((idx + 1) % V)),
    "emb_clamped": tok(lambda m, h, idx: h + m.emb(idx.clamp(max=3))),
    "emb_const_id": tok(lambda m, h, idx: h + m.emb(torch.zeros_like(idx))),
    "emb_const_id_sum": tok(lambda m, h, idx: h + m.emb(torch.zeros_like(idx)).sum(1, keepdim=True)),
    "emb_all_rows_mean": tok(lambda m, h, idx: h + m.emb.weight.mean(0)),
    "emb_all_rows_sum": tok(lambda m, h, idx: h + m.emb.weight.sum(0)),
    "emb_arange_V_sum": tok(lambda m, h, idx: h + m.emb(torch.arange(V)).sum(0)),
    "emb_tied_scaled": tok(lambda m, h, idx: h, emb=None),
    "pad_mask_mul": tok(lambda m, h, idx: h * (idx != 0).unsqueeze(-1)),
    "pad_mask_float": tok(lambda m, h, idx: h * (idx != 0).float().unsqueeze(-1)),
    "pad_mean_pool": tok(lambda m, h, idx: h + (h * (idx != 0).unsqueeze(-1)).sum(1, keepdim=True)
                         / (idx != 0).sum(1, keepdim=True).unsqueeze(-1)),
    "pad_count_scale": tok(lambda m, h, idx: h * (idx != 0).sum(1, keepdim=True).unsqueeze(-1)),
    "pad_count_all": tok(lambda m, h, idx: h / (idx != 0).sum()),
    "id_as_scale": tok(lambda m, h, idx: h * idx.unsqueeze(-1)),
    "id_float_scale": tok(lambda m, h, idx: h * idx.float().unsqueeze(-1) / V),
    "id_max_scale": tok(lambda m, h, idx: h * idx.max()),
    "id_mean_scale": tok(lambda m, h, idx: h * idx.float().mean()),
    "id_row_mean_scale": tok(lambda m, h, idx: h * idx.float().mean(1)[:, None, None]),
    "id_parity_mask": tok(lambda m, h, idx: h * (idx % 2 == 0).unsqueeze(-1)),
    "id_eq_first": tok(lambda m, h, idx: h * (idx == idx[:, :1]).unsqueeze(-1)),
    "id_unique_count": tok(lambda m, h, idx: h * idx.unique().numel()),
    "id_bincount": tok(lambda m, h, idx: h * torch.bincount(idx.reshape(-1), minlength=V)[idx].unsqueeze(-1)),
    "id_shape_scale": tok(lambda m, h, idx: h * idx.shape[1]),
    "id_numel_scale": tok(lambda m, h, idx: h / idx.numel()),
    "id_cumsum_pos": tok(lambda m, h, idx: h * torch.ones_like(idx).cumsum(1).unsqueeze(-1)),
    "id_cumsum_div": tok(lambda m, h, idx: h.cumsum(1) / torch.ones_like(idx).cumsum(1).unsqueeze(-1)),
    "id_cumsum_div_arange": tok(lambda m, h, idx: h.cumsum(1) / torch.arange(1, idx.shape[1] + 1)[None, :, None]),
    "gather_last": tok(lambda m, h, idx: h + h[:, -1:]),
    "gather_by_len": tok(lambda m, h, idx: h + h[torch.arange(h.shape[0]), (idx != 0).sum(1) - 1].unsqueeze(1)),
    "gather_argmax_id": tok(lambda m, h, idx: h + h[torch.arange(h.shape[0]), idx.argmax(1)].unsqueeze(1)),
    "gather_pos_fixed": tok(lambda m, h, idx: h + h[:, [0, 2]].sum(1, keepdim=True)),
    "gather_dim1": tok(lambda m, h, idx: h + h.gather(1, (idx % h.shape[1]).unsqueeze(-1).expand_as(h))),
    "bool_index": tok(lambda m, h, idx: h + h[idx != 0].sum(0)),
    "mean_pool": tok(lambda m, h, idx: h + h.mean(1, keepdim=True)),
    "sum_pool": tok(lambda m, h, idx: h + h.sum(1, keepdim=True)),
    "sum_pool_sqrtT": tok(lambda m, h, idx: h + h.sum(1, keepdim=True) / h.shape[1] ** 0.5),
    "sum_pool_div_T": tok(lambda m, h, idx: h + h.sum(1, keepdim=True) / h.shape[1],
                          reference=lambda m, h, idx: h + h.mean(1, keepdim=True)),
    "sum_pool_div_5": tok(lambda m, h, idx: h + h.sum(1, keepdim=True) / 5),
    "attn_sdpa": tok(plain),
    "attn_sdpa_causal": tok(lambda m, h, idx: sdpa(m, h, is_causal=True)),
    "attn_sdpa_scale_1": tok(lambda m, h, idx: sdpa(m, h, scale=1.0)),
    "attn_sdpa_scale_big": tok(lambda m, h, idx: sdpa(m, h, scale=100.0)),
    "attn_sdpa_scale_d": tok(lambda m, h, idx: sdpa(m, h, scale=2.0 / h.shape[-1])),
    "attn_sdpa_bool_mask": tok(lambda m, h, idx: sdpa(m, h, attn_mask=~causal(h, h[..., 0, None].expand(-1, -1, h.shape[1])))),
    "attn_sdpa_float_mask": tok(lambda m, h, idx: sdpa(m, h, attn_mask=torch.zeros(h.shape[1], h.shape[1]).masked_fill(causal(h, h[..., 0, None].expand(-1, -1, h.shape[1])), float("-inf")))),
    "attn_sdpa_float_bias": tok(lambda m, h, idx: sdpa(m, h, attn_mask=torch.full((h.shape[1], h.shape[1]), 3.0).tril())),
    "attn_sdpa_pad_mask": tok(lambda m, h, idx: sdpa(m, h, attn_mask=(idx != 0)[:, None, None, :])),
    "attn_sdpa_dropout": tok(lambda m, h, idx: sdpa(m, h, dropout_p=0.5)),
    "attn_manual": tok(lambda m, h, idx: manual(m, h), reference=plain),
    "attn_manual_div_d": tok(lambda m, h, idx: manual(m, h, scale=lambda q: 1.0 / q.shape[-1])),
    "attn_manual_no_scale": tok(lambda m, h, idx: manual(m, h, scale=lambda q: 1.0)),
    "attn_manual_times_d": tok(lambda m, h, idx: manual(m, h, scale=lambda q: float(q.shape[-1]))),
    "attn_manual_causal": tok(lambda m, h, idx: manual(m, h, mask=causal),
                              reference=lambda m, h, idx: sdpa(m, h, is_causal=True)),
    "attn_manual_fill_1e9": tok(lambda m, h, idx: manual(m, h, mask=causal, fill=-1e9),
                                reference=lambda m, h, idx: sdpa(m, h, is_causal=True)),
    "attn_manual_fill_1e4": tok(lambda m, h, idx: manual(m, h, mask=causal, fill=-1e4)),
    "attn_manual_fill_m10": tok(lambda m, h, idx: manual(m, h, mask=causal, fill=-10.0)),
    "attn_manual_fill_m1": tok(lambda m, h, idx: manual(m, h, mask=causal, fill=-1.0)),
    "attn_manual_fill_0": tok(lambda m, h, idx: manual(m, h, mask=causal, fill=0.0)),
    "attn_manual_fill_finfo": tok(lambda m, h, idx: manual(m, h, mask=causal, fill=torch.finfo(torch.float32).min)),
    "attn_manual_fill_pos": tok(lambda m, h, idx: manual(m, h, mask=causal, fill=50.0)),
    "attn_manual_pad_mask": tok(lambda m, h, idx: manual(m, h, mask=lambda hh, s: (idx == 0)[:, None, None, :])),
    "attn_manual_content_mask": tok(lambda m, h, idx: manual(m, h, mask=lambda hh, s: s < 0)),
    "attn_manual_topk_mask": tok(lambda m, h, idx: manual(m, h, mask=lambda hh, s: s < s.topk(2, -1).values[..., -1:])),
    "attn_softmax_dim_m2": tok(lambda m, h, idx: manual(m, h, dim=-2)),
    "attn_softmax_dim_heads": tok(lambda m, h, idx: manual(m, h, dim=1)),
    "attn_softmax_dim_3": tok(lambda m, h, idx: manual(m, h, dim=3), reference=plain),
    "attn_post_times_T": tok(lambda m, h, idx: manual(m, h, post=lambda p: p * p.shape[-1])),
    "attn_post_renorm": tok(lambda m, h, idx: manual(m, h, post=lambda p: p / p.sum(-1, keepdim=True)), reference=plain),
    "attn_post_square": tok(lambda m, h, idx: manual(m, h, post=lambda p: p * p)),
    "attn_post_sqrt": tok(lambda m, h, idx: manual(m, h, post=lambda p: p.sqrt())),
    "attn_post_max": tok(lambda m, h, idx: manual(m, h, post=lambda p: p / p.amax(-1, keepdim=True))),
    "attn_post_threshold": tok(lambda m, h, idx: manual(m, h, post=lambda p: p * (p > 0.1))),
    "attn_post_log": tok(lambda m, h, idx: manual(m, h, post=lambda p: -p * p.log())),
    "attn_post_diag": tok(lambda m, h, idx: manual(m, h, post=lambda p: p - torch.eye(p.shape[-1]))),
    "attn_post_transpose": tok(lambda m, h, idx: manual(m, h, post=lambda p: p.transpose(-1, -2))),
    "attn_post_sym": tok(lambda m, h, idx: manual(m, h, post=lambda p: (p + p.transpose(-1, -2)) / 2)),
    "attn_post_cumsum": tok(lambda m, h, idx: manual(m, h, post=lambda p: p.cumsum(-1))),
    "attn_post_head_mean": tok(lambda m, h, idx: manual(m, h, post=lambda p: p.mean(1, keepdim=True).expand_as(p))),
    "attn_post_head_sum": tok(lambda m, h, idx: manual(m, h, post=lambda p: p.sum(1, keepdim=True).expand_as(p))),
    "attn_sigmoid": tok(lambda m, h, idx: merge(torch.sigmoid(split(m, m.q(h)) @ split(m, m.k(h)).transpose(-1, -2) / h.shape[-1]) @ split(m, m.v(h)))),
    "attn_no_softmax": tok(lambda m, h, idx: merge(split(m, m.q(h)) @ split(m, m.k(h)).transpose(-1, -2) @ split(m, m.v(h)))),
    "attn_exp_norm": tok(lambda m, h, idx: merge((lambda s: torch.exp(s) / torch.exp(s).sum(-1, keepdim=True))(split(m, m.q(h)) @ split(m, m.k(h)).transpose(-1, -2) / h.shape[-1]) @ split(m, m.v(h))), reference=lambda m, h, idx: manual(m, h, scale=lambda q: 0.5 / q.shape[-1])),
    "attn_logsoftmax_exp": tok(lambda m, h, idx: merge(F.log_softmax(split(m, m.q(h)) @ split(m, m.k(h)).transpose(-1, -2) / 4, -1).exp() @ split(m, m.v(h)))),
    "attn_softmin": tok(lambda m, h, idx: merge(F.softmin(split(m, m.q(h)) @ split(m, m.k(h)).transpose(-1, -2) / 4, -1) @ split(m, m.v(h)))),
    "attn_cosine": tok(lambda m, h, idx: merge(F.softmax(F.normalize(split(m, m.q(h)), dim=-1) @ F.normalize(split(m, m.k(h)), dim=-1).transpose(-1, -2) * 10.0, -1) @ split(m, m.v(h)))),
    "attn_cosine_scale_d": tok(lambda m, h, idx: merge(F.softmax(F.normalize(split(m, m.q(h)), dim=-1) @ F.normalize(split(m, m.k(h)), dim=-1).transpose(-1, -2) * h.shape[-1], -1) @ split(m, m.v(h)))),
    "attn_feature_softmax": tok(lambda m, h, idx: h * F.softmax(m.q(h), -1)),
    "attn_feature_softmax_n": tok(lambda m, h, idx: h * F.softmax(m.q(h), -1) * h.shape[-1]),
    "attn_feature_softmax_temp_n": tok(lambda m, h, idx: h * F.softmax(m.q(h) * h.shape[-1], -1)),
    "attn_feature_softmax_groups": tok(lambda m, h, idx: (h.view(*h.shape[:2], -1, 4) * F.softmax(m.q(h).view(*h.shape[:2], -1, 4), -1)).flatten(2)),
    "attn_feature_softmax_groups2": tok(lambda m, h, idx: (h.view(*h.shape[:2], 4, -1) * F.softmax(m.q(h).view(*h.shape[:2], 4, -1), -2)).flatten(2)),
    "attn_feature_softmax_groups_wrong_axis": tok(lambda m, h, idx: (h.view(*h.shape[:2], 4, -1) * F.softmax(m.q(h).view(*h.shape[:2], 4, -1), -1)).flatten(2)),
    "attn_pos_softmax_pool": tok(lambda m, h, idx: h + (F.softmax(m.q(h), 1) * h).sum(1, keepdim=True)),
    "attn_pos_softmax_score": tok(lambda m, h, idx: h + (F.softmax(m.q(h).mean(-1, keepdim=True), 1) * h).sum(1, keepdim=True)),
    "attn_pos_softmax_score_sum": tok(lambda m, h, idx: h + (F.softmax(m.q(h).sum(-1, keepdim=True), 1) * h).sum(1, keepdim=True)),
    "mha": tok(lambda m, h, idx: nn.functional.multi_head_attention_forward(
        h.transpose(0, 1), h.transpose(0, 1), h.transpose(0, 1), h.shape[-1], 2, None, None, None, None, False, 0.0,
        m.v.weight, None, use_separate_proj_weight=True, q_proj_weight=m.q.weight, k_proj_weight=m.k.weight,
        v_proj_weight=m.v.weight, need_weights=False)[0].transpose(0, 1)),
}
