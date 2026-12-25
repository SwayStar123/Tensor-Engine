"""Parameters read through maps and lowered calls (learned thresholds, gates, gains at degenerate inits), batch
tables and batch copies, lowered position reductions."""
import math

import torch
import torch.nn.functional as F
from torch import nn

from battery_state import net


def with_param(make, forward):
    """A probe whose extra parameter ``p`` is ``make(width)``."""
    def init(m, width):
        m.p = nn.Parameter(make(width))
    return net(lambda self, x: self.out(forward(torch.relu(self.a(x)) if forward.__code__.co_argcount == 2
                                                 else self.a(x), self.p, *([x] * (forward.__code__.co_argcount - 2)))), init)


ones = lambda n: torch.ones(n)  # noqa: E731
zeros = lambda n: torch.zeros(n)  # noqa: E731
scalar = lambda v: (lambda n: torch.full((), float(v)))  # noqa: E731
ATEN = torch.ops.aten
CASES = {
    "gain_ones": with_param(ones, lambda h, p: h * p),
    "gain_zeros": with_param(zeros, lambda h, p: h * p),
    "gain_1e-5": with_param(lambda n: torch.full((n,), 1e-5), lambda h, p: h * p),
    "gain_sq_zero": with_param(zeros, lambda h, p: h * p ** 2),
    "gain_sq_one": with_param(ones, lambda h, p: h * p ** 2),
    "gain_abs_zero": with_param(zeros, lambda h, p: h * p.abs()),
    "gain_relu_zero": with_param(zeros, lambda h, p: h * torch.relu(p)),
    "gain_relu_neg": with_param(lambda n: -torch.ones(n), lambda h, p: h * torch.relu(p)),
    "gain_exp": with_param(zeros, lambda h, p: h * p.exp()),
    "gain_exp_big": with_param(lambda n: torch.full((n,), 5.0), lambda h, p: h * p.exp()),
    "gain_sigmoid_sat": with_param(lambda n: torch.full((n,), -20.0), lambda h, p: h * torch.sigmoid(p)),
    "gain_sigmoid": with_param(zeros, lambda h, p: h * torch.sigmoid(p)),
    "gain_tanh_n": with_param(zeros, lambda h, p: h * torch.tanh(p) * h.shape[-1]),
    "gain_softplus": with_param(zeros, lambda h, p: h * F.softplus(p)),
    "gain_detach": with_param(ones, lambda h, p: h * p.detach()),
    "gain_round": with_param(ones, lambda h, p: h * torch.round(p)),
    "gain_sign": with_param(ones, lambda h, p: h * torch.sign(p)),
    "gain_gt": with_param(ones, lambda h, p: h * (p > 0)),
    "gain_clamp": with_param(ones, lambda h, p: h * p.clamp(0, 1)),
    "gain_clamp_min": with_param(ones, lambda h, p: h * p.clamp_min(2.0)),
    "gain_div": with_param(ones, lambda h, p: h / p),
    "gain_div_zero_eps": with_param(zeros, lambda h, p: h / (p + 1e-3)),
    "gain_rsqrt": with_param(ones, lambda h, p: h * torch.rsqrt(p)),
    "gain_normalised": with_param(ones, lambda h, p: h * p / p.norm()),
    "gain_softmax": with_param(zeros, lambda h, p: h * torch.softmax(p, 0)),
    "gain_softmax_n": with_param(zeros, lambda h, p: h * torch.softmax(p, 0) * h.shape[-1]),
    "gain_mean": with_param(ones, lambda h, p: h * p.mean()),
    "gain_sum": with_param(ones, lambda h, p: h * p.sum()),
    "gain_item": with_param(ones, lambda h, p: h * p / p[0].item()),
    "gain_scalar": with_param(scalar(1), lambda h, p: h * p),
    "gain_scalar_zero": with_param(scalar(0), lambda h, p: h * p),
    "gain_scalar_exp": with_param(scalar(math.log(1 / 0.07)), lambda h, p: h * p.exp()),
    "gain_scalar_clamped_exp": with_param(scalar(math.log(1 / 0.07)), lambda h, p: h * p.exp().clamp(max=100)),
    "gain_scalar_item": with_param(scalar(3), lambda h, p: h * p / p.item()),
    "gain_scalar_times_n": with_param(scalar(1), lambda h, p: h * p * h.shape[-1]),
    "bias_ones": with_param(ones, lambda h, p: h + p),
    "bias_times_n": with_param(ones, lambda h, p: h + p * h.shape[-1]),
    "bias_sum": with_param(ones, lambda h, p: h + (h * p).sum(-1, keepdim=True)),
    "threshold_param": with_param(zeros, lambda a, p, x: a * (a > p)),
    "threshold_param_where": with_param(zeros, lambda a, p, x: torch.where(a > p, a, p)),
    "threshold_param_max": with_param(zeros, lambda a, p, x: torch.maximum(a, p)),
    "threshold_param_relu": with_param(zeros, lambda a, p, x: torch.relu(a - p) + p),
    "threshold_param_scalar": with_param(scalar(0), lambda a, p, x: torch.maximum(a, p)),
    "threshold_param_clamp": with_param(scalar(1), lambda a, p, x: torch.minimum(torch.maximum(a, -p), p)),
    "prelu_param": with_param(lambda n: torch.full((n,), 0.25), lambda a, p, x: F.prelu(a.transpose(1, 2), p).transpose(1, 2)),
    "prelu_scalar": with_param(lambda n: torch.full((1,), 0.25), lambda a, p, x: F.prelu(a, p)),
    "prelu_manual": with_param(lambda n: torch.full((n,), 0.25), lambda a, p, x: torch.relu(a) - p * torch.relu(-a)),
    "lsq_quant": with_param(scalar(0.1), lambda a, p, x: (a / p + (torch.round(a / p) - a / p).detach()) * p),
    "lsq_quant_ste": with_param(scalar(0.1), lambda a, p, x: a + (torch.round(a / p.detach()) * p.detach() - a).detach()),
    "temp_softmax_groups": with_param(scalar(0), lambda a, p, x: F.softmax(a.view(*a.shape[:2], -1, 4) * p.exp(), -1).flatten(2)),
    # batch tables and batch copies
    "batch_index_table": net(lambda self, x: self.out(torch.relu(self.a(x)) * torch.ones_like(x[..., :1]).cumsum(0))),
    "batch_count_table": net(lambda self, x: self.out(torch.relu(self.a(x)) * torch.ones_like(x[..., :1]).sum(0, keepdim=True))),
    "batch_arange_table": net(lambda self, x: self.out(torch.relu(self.a(x)) * torch.arange(x.shape[0])[:, None, None])),
    "batch_parity_mask": net(lambda self, x: self.out(torch.relu(self.a(x)) * (torch.arange(x.shape[0]) % 2 == 0)[:, None, None])),
    "batch_first_only": net(lambda self, x: self.out(torch.relu(self.a(x)) * (torch.arange(x.shape[0]) == 0)[:, None, None])),
    "batch_first_only_cumsum": net(lambda self, x: self.out(torch.relu(self.a(x)) * (torch.ones_like(x[..., :1]).cumsum(0) == 1))),
    "batch_first_expand": net(lambda self, x: self.out(torch.relu(self.a(x))[:1].expand(x.shape[0], -1, -1))),
    "batch_first_expand_as": net(lambda self, x: self.out((lambda h: h[:1].expand_as(h))(torch.relu(self.a(x))))),
    "batch_first_repeat": net(lambda self, x: self.out(torch.relu(self.a(x))[:1].repeat(x.shape[0], 1, 1))),
    "batch_first_broadcast": net(lambda self, x: self.out((lambda h: h * 0 + h[:1])(torch.relu(self.a(x))))),
    "batch_first_plus": net(lambda self, x: self.out((lambda h: h + h[:1])(torch.relu(self.a(x))))),
    "batch_input_first": net(lambda self, x: self.out(torch.relu(self.a(x[:1])).expand(x.shape[0], -1, -1))),
    "batch_input_first_broadcast": net(lambda self, x: self.out(torch.relu(self.a(x[:1] + 0 * x)))),
    "batch_cat_dup": net(lambda self, x: self.out((lambda h: torch.cat([h, h], 0))(torch.relu(self.a(x))))),
    "batch_cat_first": net(lambda self, x: self.out((lambda h: torch.cat([h[:1], h[:1]], 0))(torch.relu(self.a(x))))),
    "batch_stride": net(lambda self, x: self.out(torch.relu(self.a(x))[::2])),
    "batch_half": net(lambda self, x: self.out(torch.relu(self.a(x))[: x.shape[0] // 2 + 1])),
    "batch_drop_first": net(lambda self, x: self.out(torch.relu(self.a(x))[1:])),
    "batch_index_zeros": net(lambda self, x: self.out(torch.relu(self.a(x))[torch.zeros(x.shape[0], dtype=torch.long)])),
    "batch_index_list": net(lambda self, x: self.out(torch.relu(self.a(x))[[0, 0, 1]])),
    "batch_index_select": net(lambda self, x: self.out(torch.relu(self.a(x)).index_select(0, torch.tensor([0, 1])))),
    "batch_narrow": net(lambda self, x: self.out(torch.relu(self.a(x)).narrow(0, 0, 2))),
    "batch_split": net(lambda self, x: self.out(torch.relu(self.a(x)).split(2, 0)[0])),
    "batch_chunk": net(lambda self, x: self.out(torch.relu(self.a(x)).chunk(2, 0)[0])),
    "batch_unbind": net(lambda self, x: self.out(torch.relu(self.a(x)).unbind(0)[0].unsqueeze(0))),
    "batch_select0": net(lambda self, x: self.out(torch.relu(self.a(x))[0].unsqueeze(0))),
    "batch_input_slice": net(lambda self, x: self.out(torch.relu(self.a(x[:2])))),
    # position reductions through the lowering against the shipped arms
    "pos_sum_aten": dict(net(lambda self, x: self.out(ATEN.sum.dim_IntList(torch.relu(self.a(x)), [1]))),
                         reference=net(lambda self, x: self.out(torch.relu(self.a(x)).sum(1)))),
    "pos_mean_aten": dict(net(lambda self, x: self.out(ATEN.mean.dim(torch.relu(self.a(x)), [1]))),
                          reference=net(lambda self, x: self.out(torch.relu(self.a(x)).mean(1)))),
    "pos_feat_mean_aten": dict(net(lambda self, x: self.out(torch.relu(self.a(x)) * ATEN.mean.dim(self.a(x) ** 2, [1, 2], True))),
                               reference=net(lambda self, x: self.out(torch.relu(self.a(x)) * (self.a(x) ** 2).mean((1, 2), keepdim=True)))),
    "pos_any": net(lambda self, x: self.out(torch.relu(self.a(x)) * (self.a(x) > 1).any(1, keepdim=True))),
    "pos_slice3_fixed": net(lambda self, x: self.out(torch.relu(self.a(x))[:, :3])),
    "pos_first_expand": net(lambda self, x: self.out((lambda h: h[:, :1].expand_as(h))(torch.relu(self.a(x))))),
}
