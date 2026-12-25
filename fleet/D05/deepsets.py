"""DeepSets phi -> pool over the set axis -> rho, the pool spelled many ways."""
import sys
import torch
from torch import nn
from harness import N, B, FIN, compare, SGD, ADAM

ONES = torch.ones(N)
POOLS = {
    "sum": lambda h: h.sum(1),
    "sum_keepdim_squeeze": lambda h: h.sum(1, keepdim=True).squeeze(1),
    "torch.sum": lambda h: torch.sum(h, dim=1),
    "einsum_sum": lambda h: torch.einsum("bnf->bf", h),
    "matmul_ones": lambda h: (h.transpose(1, 2) @ torch.ones(h.shape[1])),
    "einsum_ones": lambda h: torch.einsum("bnf,n->bf", h, torch.ones(h.shape[1])),
    "ones_bmm": lambda h: (torch.ones(h.shape[0], 1, h.shape[1]) @ h).squeeze(1),
    "loop_add": lambda h: sum(h[:, i] for i in range(h.shape[1])),
    "unbind_stack_sum": lambda h: torch.stack(h.unbind(1), 0).sum(0),
    "cumsum_last": lambda h: h.cumsum(1)[:, -1],
    "mean_times_n": lambda h: h.mean(1) * h.shape[1],
    "index_add": lambda h: torch.zeros(h.shape[0], 1, h.shape[2]).index_add_(1, torch.zeros(h.shape[1], dtype=torch.long), h).squeeze(1),
    "scatter_add": lambda h: torch.zeros(h.shape[0], 1, h.shape[2]).scatter_add(1, torch.zeros_like(h, dtype=torch.long), h).squeeze(1),
    "mean": lambda h: h.mean(1),
    "sum_div_n": lambda h: h.sum(1) / h.shape[1],
    "sum_div_literal": lambda h: h.sum(1) / 6,
    "einsum_ones_over_n": lambda h: torch.einsum("bnf,n->bf", h, torch.ones(h.shape[1]) / h.shape[1]),
    "adaptive_avg_pool1d": lambda h: torch.nn.functional.adaptive_avg_pool1d(h.transpose(1, 2), 1).squeeze(-1),
    "avg_pool1d": lambda h: torch.nn.functional.avg_pool1d(h.transpose(1, 2), h.shape[1]).squeeze(-1),
    "amax": lambda h: h.amax(1),
    "max_values": lambda h: h.max(1).values,
    "max_tuple": lambda h: h.max(1)[0],
    "torch.max": lambda h: torch.max(h, dim=1)[0],
    "adaptive_max_pool1d": lambda h: torch.nn.functional.adaptive_max_pool1d(h.transpose(1, 2), 1).squeeze(-1),
    "max_pool1d": lambda h: torch.nn.functional.max_pool1d(h.transpose(1, 2), h.shape[1]).squeeze(-1),
    "neg_amin_neg": lambda h: -((-h).amin(1)),
    "sort_last": lambda h: h.sort(1).values[:, -1],
    "topk1": lambda h: h.topk(1, dim=1).values.squeeze(1),
    "gather_argmax": lambda h: h.gather(1, h.argmax(1, keepdim=True)).squeeze(1),
    "logsumexp": lambda h: h.logsumexp(1),
    "log_sum_exp": lambda h: h.exp().sum(1).log(),
    "logsumexp_minus_logn": lambda h: h.logsumexp(1) - torch.log(torch.tensor(float(h.shape[1]))),
    "softmax_weighted": lambda h: (h.softmax(1) * h).sum(1),
    "scatter_reduce_amax": lambda h: torch.zeros(h.shape[0], 1, h.shape[2]).scatter_reduce(1, torch.zeros_like(h, dtype=torch.long), h, "amax", include_self=False).squeeze(1),
    "scatter_reduce_sum": lambda h: torch.zeros(h.shape[0], 1, h.shape[2]).scatter_reduce(1, torch.zeros_like(h, dtype=torch.long), h, "sum").squeeze(1),
    "scatter_reduce_mean": lambda h: torch.zeros(h.shape[0], 1, h.shape[2]).scatter_reduce(1, torch.zeros_like(h, dtype=torch.long), h, "mean", include_self=False).squeeze(1),
}


def make(pool, act=torch.relu):
    class DeepSets(nn.Module):
        def __init__(self, width):
            super().__init__()
            self.phi1 = nn.Linear(FIN, width, bias=False)
            self.phi2 = nn.Linear(width, width, bias=False)
            self.rho1 = nn.Linear(width, width, bias=False)
            self.head = nn.Linear(width, 2, bias=False)

        def forward(self, x):
            h = act(self.phi2(act(self.phi1(x))))
            return self.head(act(self.rho1(pool(h))))
    return DeepSets


if __name__ == "__main__":
    torch.manual_seed(0)
    x = torch.randn(B, N, FIN)
    opt = {"adam": ADAM, "sgd": SGD}[sys.argv[1] if len(sys.argv) > 1 else "adam"]
    only = sys.argv[2:]
    cases = {k: (make(p), lambda m: (x,), {"x": "BTF"}) for k, p in POOLS.items() if not only or k in only}
    compare(cases, opt=opt)
