"""GNN on a fixed graph: message passing spelled many ways, with and without degree normalisation."""
import sys
import torch
from torch import nn
from harness import B, FIN, compare, SGD, ADAM

NODES = 6
SRC = torch.tensor([0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 0, 0, 3])
DST = torch.tensor([1, 0, 2, 1, 3, 2, 4, 3, 5, 4, 0, 5, 3, 0])
ADJ = torch.zeros(NODES, NODES).index_put_((DST, SRC), torch.tensor(1.0), accumulate=True)
DEG = ADJ.sum(1)

AGG = {
    # --- sum aggregation
    "index_add": lambda h: torch.zeros_like(h).index_add_(1, DST, h[:, SRC]),
    "index_add_fn": lambda h: torch.index_add(torch.zeros_like(h), 1, DST, h[:, SRC]),
    "index_select_index_add": lambda h: torch.zeros_like(h).index_add(1, DST, h.index_select(1, SRC)),
    "scatter_add": lambda h: torch.zeros_like(h).scatter_add(1, DST[None, :, None].expand(h.shape[0], -1, h.shape[2]), h[:, SRC]),
    "scatter_reduce_sum": lambda h: torch.zeros_like(h).scatter_reduce(1, DST[None, :, None].expand(h.shape[0], -1, h.shape[2]), h[:, SRC], "sum"),
    "index_put_acc": lambda h: torch.zeros_like(h).index_put((slice(None), DST), h[:, SRC], accumulate=True),
    "adj_matmul": lambda h: ADJ @ h,
    "adj_einsum": lambda h: torch.einsum("ij,bjf->bif", ADJ, h),
    "adj_bmm": lambda h: torch.bmm(ADJ.expand(h.shape[0], -1, -1), h),
    "sparse_mm": lambda h: torch.stack([torch.sparse.mm(ADJ.to_sparse(), g) for g in h]),
    "onehot_matmul": lambda h: torch.nn.functional.one_hot(DST, NODES).float().T @ h[:, SRC],
    # --- mean (degree-normalised) aggregation
    "index_add_div_deg": lambda h: torch.zeros_like(h).index_add_(1, DST, h[:, SRC]) / DEG[None, :, None],
    "index_add_mul_invdeg": lambda h: torch.zeros_like(h).index_add_(1, DST, h[:, SRC]) * (1 / DEG)[None, :, None],
    "adj_rownorm_matmul": lambda h: (ADJ / DEG[:, None]) @ h,
    "adj_matmul_div_deg": lambda h: (ADJ @ h) / DEG[None, :, None],
    "scatter_reduce_mean": lambda h: torch.zeros_like(h).scatter_reduce(1, DST[None, :, None].expand(h.shape[0], -1, h.shape[2]), h[:, SRC], "mean", include_self=False),
    "index_add_alpha_then_deg": lambda h: torch.zeros_like(h).index_add_(1, DST, h[:, SRC] / DEG[DST][None, :, None]),
    "deg_computed_by_scatter": lambda h: torch.zeros_like(h).index_add_(1, DST, h[:, SRC]) / torch.zeros(NODES).index_add_(0, DST, torch.ones(len(DST)))[None, :, None],
    # --- symmetric GCN normalisation D^-1/2 A D^-1/2
    "gcn_dense": lambda h: (ADJ / (DEG[:, None] * DEG[None, :]).sqrt()) @ h,
    "gcn_scatter": lambda h: torch.zeros_like(h).index_add_(1, DST, h[:, SRC] * (DEG[SRC] * DEG[DST]).rsqrt()[None, :, None]),
    "gcn_two_sided": lambda h: DEG.rsqrt()[None, :, None] * (ADJ @ (DEG.rsqrt()[None, :, None] * h)),
    # --- max aggregation
    "scatter_reduce_amax": lambda h: torch.zeros_like(h).scatter_reduce(1, DST[None, :, None].expand(h.shape[0], -1, h.shape[2]), h[:, SRC], "amax", include_self=False),
    "masked_amax": lambda h: h[:, None].masked_fill(ADJ[None, :, :, None] == 0, float("-inf")).amax(2),
}


def make(agg, readout="mean"):
    class GNN(nn.Module):
        def __init__(self, width):
            super().__init__()
            self.enc = nn.Linear(FIN, width, bias=False)
            self.msg = nn.Linear(width, width, bias=False)
            self.upd = nn.Linear(width, width, bias=False)
            self.head = nn.Linear(width, 2, bias=False)

        def forward(self, x):
            h = torch.relu(self.enc(x))
            h = torch.relu(self.upd(agg(self.msg(h))))
            h = h.mean(1) if readout == "mean" else h.sum(1)
            return self.head(h)
    return GNN


if __name__ == "__main__":
    torch.manual_seed(0)
    x = torch.randn(B, NODES, FIN)
    opt = {"adam": ADAM, "sgd": SGD}[sys.argv[1] if len(sys.argv) > 1 else "adam"]
    only = sys.argv[2:]
    cases = {k: (make(a), lambda m: (x,), {"x": "BTF"}) for k, a in AGG.items() if not only or k in only}
    compare(cases, opt=opt)
