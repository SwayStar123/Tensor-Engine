"""Modules returning their own loss, under SGD (where a feature mean against a sum moves lr by the width): spellings
of the reductions, each against a reference spelling."""
import torch
import torch.nn.functional as F
from torch import nn

from tensor_engine.calculus import SGD
from tensor_engine.objectives import MSE


class Auto(nn.Module):
    """h = relu(a x); r = out(h) of width n against the constant target 0.5: the loss reduces a width-scaling
    feature axis."""

    def __init__(self, width, loss):
        super().__init__()
        self.loss = loss
        self.a, self.out = nn.Linear(8, width), nn.Linear(width, width)

    def forward(self, x):
        return self.loss(self.out(torch.relu(self.a(x))), 0.5)


def auto(loss, reference=None, optimizer=SGD, shapes=((2, 5, 8), (5, 5, 8), (3, 9, 8), (3, 5, 8))):
    case = dict(build=lambda width: Auto(width, loss), optimizer=optimizer, objective=None, shapes=shapes)
    if reference:
        case["reference"] = dict(auto(reference, optimizer=optimizer), shapes=())
    return case


mean = lambda r, y: ((r - y) ** 2).mean()  # noqa: E731
total = lambda r, y: ((r - y) ** 2).sum()  # noqa: E731
feature_sum = lambda r, y: ((r - y) ** 2).sum(-1).mean()  # noqa: E731
CASES = {
    "mean": auto(mean),
    "sum": auto(total),
    "feature_sum_mean": auto(feature_sum),
    "mse_loss": auto(lambda r, y: F.mse_loss(r, y), mean),
    "mse_loss_sum": auto(lambda r, y: F.mse_loss(r, y, reduction="sum"), total),
    "mse_none_mean": auto(lambda r, y: F.mse_loss(r, y, reduction="none").mean(), mean),
    "mse_none_sum_mean": auto(lambda r, y: F.mse_loss(r, y, reduction="none").sum(-1).mean(), feature_sum),
    "sum_div_numel": auto(lambda r, y: ((r - y) ** 2).sum() / r.numel(), mean),
    "sum_div_batch": auto(lambda r, y: ((r - y) ** 2).sum() / r.shape[0]),
    "sum_div_bt": auto(lambda r, y: ((r - y) ** 2).sum() / (r.shape[0] * r.shape[1]), feature_sum),
    "sum_div_n": auto(lambda r, y: ((r - y) ** 2).sum() / r.shape[-1]),
    "sum_div_15": auto(lambda r, y: ((r - y) ** 2).sum() / 15, feature_sum),
    "mean_times_n": auto(lambda r, y: ((r - y) ** 2).mean() * r.shape[-1], feature_sum),
    "mean_times_8": auto(lambda r, y: ((r - y) ** 2).mean() * 8, mean),
    "mean_mean": auto(lambda r, y: ((r - y) ** 2).mean(-1).mean(), mean),
    "mean_dims": auto(lambda r, y: ((r - y) ** 2).mean((0, 1, 2)), mean),
    "mean_flat": auto(lambda r, y: ((r - y) ** 2).flatten().mean(), mean),
    "mean_view": auto(lambda r, y: ((r - y) ** 2).view(-1, r.shape[-1]).mean(), mean),
    "mean_view_sum": auto(lambda r, y: ((r - y) ** 2).view(-1, r.shape[-1]).sum(-1).mean(), feature_sum),
    "mean_feat_sum_rest": auto(lambda r, y: ((r - y) ** 2).mean(-1).sum()),
    "sum_feat_mean_pos_sum_batch": auto(lambda r, y: ((r - y) ** 2).sum(-1).mean(-1).sum()),
    "pow_mean": auto(lambda r, y: (r - y).pow(2).mean(), mean),
    "square_mean": auto(lambda r, y: (r - y).square().mean(), mean),
    "mul_mean": auto(lambda r, y: ((r - y) * (r - y)).mean(), mean),
    "norm_sq": auto(lambda r, y: (r - y).norm() ** 2, total),
    "norm": auto(lambda r, y: (r - y).norm()),
    "linalg_norm_feat_mean": auto(lambda r, y: torch.linalg.vector_norm(r - y, dim=-1).mean()),
    "norm_feat_sq_mean": auto(lambda r, y: (torch.linalg.vector_norm(r - y, dim=-1) ** 2).mean(), feature_sum),
    "half_mean": auto(lambda r, y: 0.5 * ((r - y) ** 2).mean(), mean),
    "var": auto(lambda r, y: (r - y).var()),
    "l1": auto(lambda r, y: (r - y).abs().mean()),
    "l1_loss": auto(lambda r, y: F.l1_loss(r, y), lambda r, y: (r - y).abs().mean()),
    "smooth_l1": auto(lambda r, y: F.smooth_l1_loss(r, y)),
    "huber": auto(lambda r, y: F.huber_loss(r, y)),
    "cosine": auto(lambda r, y: 1 - F.cosine_similarity(r, torch.ones_like(r), -1).mean()),
    "dot": auto(lambda r, y: -(r * y).sum(-1).mean()),
    "dot_mean": auto(lambda r, y: -(r * y).mean()),
    "ce_feature": auto(lambda r, y: F.cross_entropy(r.flatten(0, 1), torch.zeros(r.shape[0] * r.shape[1], dtype=torch.long))),
    "ce_feature_sum": auto(lambda r, y: F.cross_entropy(r.flatten(0, 1), torch.zeros(r.shape[0] * r.shape[1], dtype=torch.long), reduction="sum")),
    "ce_soft": auto(lambda r, y: F.cross_entropy(r.flatten(0, 1), torch.full_like(r.flatten(0, 1), 1.0).softmax(-1))),
    "ce_smooth": auto(lambda r, y: F.cross_entropy(r.flatten(0, 1), torch.zeros(r.shape[0] * r.shape[1], dtype=torch.long), label_smoothing=0.1)),
    "ce_manual": auto(lambda r, y: -(F.log_softmax(r, -1) * F.one_hot(torch.zeros(r.shape[:2], dtype=torch.long), r.shape[-1])).sum(-1).mean(),
                      lambda r, y: F.cross_entropy(r.flatten(0, 1), torch.zeros(r.shape[0] * r.shape[1], dtype=torch.long))),
    "ce_manual_mean": auto(lambda r, y: -(F.log_softmax(r, -1) * F.one_hot(torch.zeros(r.shape[:2], dtype=torch.long), r.shape[-1])).mean()),
    "nll": auto(lambda r, y: F.nll_loss(F.log_softmax(r, -1).flatten(0, 1), torch.zeros(r.shape[0] * r.shape[1], dtype=torch.long)),
                lambda r, y: F.cross_entropy(r.flatten(0, 1), torch.zeros(r.shape[0] * r.shape[1], dtype=torch.long))),
    "bce_logits": auto(lambda r, y: F.binary_cross_entropy_with_logits(r, torch.ones_like(r))),
    "bce_logits_sum_feat": auto(lambda r, y: F.binary_cross_entropy_with_logits(r, torch.ones_like(r), reduction="none").sum(-1).mean()),
    "kl": auto(lambda r, y: F.kl_div(F.log_softmax(r, -1), torch.ones_like(r).softmax(-1), reduction="batchmean")),
    "logsumexp": auto(lambda r, y: torch.logsumexp(r, -1).mean()),
    "plus_reg": auto(lambda r, y: ((r - y) ** 2).mean() + 1e-2 * r.pow(2).sum(-1).mean()),
    "plus_reg_mean": auto(lambda r, y: ((r - y) ** 2).mean() + 1e-2 * r.pow(2).mean()),
    "two_losses": auto(lambda r, y: ((r - y) ** 2).mean() + ((r - y) ** 2).sum(-1).mean()),
    "mean_adam": auto(mean, optimizer=__import__("tensor_engine").ADAM),
    "feature_sum_adam": auto(feature_sum, optimizer=__import__("tensor_engine").ADAM),
    "outside_mse_mean": dict(build=lambda width: Auto(width, lambda r, y: r), optimizer=SGD, objective=MSE),
}
